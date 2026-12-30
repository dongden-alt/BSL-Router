"""Triple adversarial regression tests: AnyIO disconnect & PEP-525 cleanup
propagation across BSL Router streaming wrappers (`_afz_registry_only_guard`,
`_deadline_stall_pump`, `_tee_codex_response_source`, `_close_agen_shielded`,
and `antifreeze.stream_deadline`)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import anyio

ROUTER_ROOT = Path(__file__).resolve().parents[1]
if str(ROUTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ROUTER_ROOT))

import app.antifreeze as afz
import app.main as router_main


def _make_inner(flag: dict):
    async def _inner():
        try:
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            await asyncio.sleep(30.0)
            yield b"data: [DONE]\n\n"
        finally:
            await asyncio.sleep(0.02)
            flag["closed"] = True

    return _inner()


def test_afz_registry_only_guard_closes_and_unregisters_under_cancelled_anyio_scope():
    flag = {"closed": False}
    sid = afz.next_stream_id()

    async def run():
        gen = router_main._afz_registry_only_guard(_make_inner(flag), sid)
        first = await gen.__anext__()
        assert b"hi" in first
        assert sid in afz.ACTIVE_STREAMS
        with anyio.CancelScope() as cs:
            cs.cancel()
            await gen.aclose()

    asyncio.run(run())
    assert flag["closed"] is True
    assert sid not in afz.ACTIVE_STREAMS


def test_deadline_stall_pump_closes_inner_under_cancelled_anyio_scope():
    class _Emit:
        emitted = False

    async def _check(deadline_s: float):
        flag = {"closed": False}
        gen = router_main._deadline_stall_pump(
            _make_inner(flag),
            attempt=0,
            deadline_s=deadline_s,
            emit=_Emit(),
            stats={"status": 200, "error": None, "out": 0},
        )
        first = await gen.__anext__()
        assert b"hi" in first
        with anyio.CancelScope() as cs:
            cs.cancel()
            await gen.aclose()
        assert flag["closed"] is True, f"deadline_s={deadline_s} leaked inner generator"

    async def run_all():
        await _check(0.0)
        await _check(30.0)

    asyncio.run(run_all())


def test_tee_codex_response_source_closes_inner_under_cancelled_anyio_scope():
    flag = {"closed": False}

    async def run():
        gen = router_main._tee_codex_response_source(_make_inner(flag), "gemini", "gpt-5")
        first = await gen.__anext__()
        assert b"hi" in first
        with anyio.CancelScope() as cs:
            cs.cancel()
            await gen.aclose()

    asyncio.run(run())
    assert flag["closed"] is True


def test_stream_deadline_closes_inner_under_cancelled_anyio_scope():
    async def _check(deadline_s: float):
        flag = {"closed": False}
        sid = afz.next_stream_id()
        gen = afz.stream_deadline(_make_inner(flag), sid, deadline_s=deadline_s)
        first = await gen.__anext__()
        assert b"hi" in first
        with anyio.CancelScope() as cs:
            cs.cancel()
            await gen.aclose()
        assert flag["closed"] is True, f"stream_deadline(deadline_s={deadline_s}) leaked inner"

    async def run_all():
        await _check(0.0)
        await _check(30.0)

    asyncio.run(run_all())


def test_bounded_shielded_teardown_never_deadlocks_on_wedged_aclose(monkeypatch):
    """REQ-2 regression: a wedged socket/aclose() inside CancelScope(shield=True)
    must hit the finite timeout cap and return promptly rather than deadlocking
    uvicorn worker shutdown or pre-warmed handover."""
    import time
    from app.compat import stream_normalizer as sn

    monkeypatch.setattr(router_main, "_SHIELDED_CLOSE_TIMEOUT_S", 0.12)
    monkeypatch.setattr(router_main, "DRAIN_CLEANUP_TIMEOUT_S", 0.12)
    monkeypatch.setattr(afz, "_AFZ_CLEANUP_TIMEOUT_S", 0.12)
    monkeypatch.setattr(sn, "_DEFAULT_STREAM_CLOSE_TIMEOUT_S", 0.12)

    class _WedgedStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'

        async def aclose(self):
            await asyncio.sleep(60.0)

    async def run_all():
        # 1. _close_agen_shielded
        t0 = time.monotonic()
        await router_main._close_agen_shielded(_WedgedStream())
        assert time.monotonic() - t0 < 1.0

        # 2. _close_stream_shielded (default timeout must be finite, never None)
        t0 = time.monotonic()
        await sn._close_stream_shielded(_WedgedStream())
        assert time.monotonic() - t0 < 1.0

        # 3. _afz_registry_only_guard unregisters even if raw_agen.aclose() wedges
        sid = afz.next_stream_id()
        gen = router_main._afz_registry_only_guard(_WedgedStream(), sid)
        _ = await gen.__anext__()
        t0 = time.monotonic()
        with anyio.CancelScope() as cs:
            cs.cancel()
            await gen.aclose()
        assert time.monotonic() - t0 < 1.0
        assert sid not in afz.ACTIVE_STREAMS

        # 4. afz_guard + stream_deadline unregisters even when inner aclose() wedges
        sid2 = afz.next_stream_id()
        gen2 = afz.afz_guard(_WedgedStream(), sid2, protocol="openai", deadline_s=0)
        _ = await gen2.__anext__()
        t0 = time.monotonic()
        with anyio.CancelScope() as cs:
            cs.cancel()
            await gen2.aclose()
        assert time.monotonic() - t0 < 1.0
        assert sid2 not in afz.ACTIVE_STREAMS

    asyncio.run(run_all())

