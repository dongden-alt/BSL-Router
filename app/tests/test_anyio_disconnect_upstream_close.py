"""Regression tests for anyio.CancelScope(shield=True) upstream teardown on client disconnect."""
from __future__ import annotations

import asyncio
import anyio

from app import antifreeze, main as router_main
from app.compat.stream_normalizer import StreamNormalizer


def test_anyio_task_group_cancel_closes_sanitized_upstream_and_unregisters_stream():
    """When Starlette cancels StreamingResponse's anyio task group after `: keepalive`,
    every wrapper (`_guard_observe_stream -> _fel_observe_stream -> _sse_keepalive_pre_first_chunk
    -> afz_guard -> sanitize_openai_sse_stream -> _bounded_drain_cleanup`) must still run
    `resp.aclose()` to completion and unregister from `ACTIVE_STREAMS`."""
    events: list[str] = []
    upstream_entered = asyncio.Event()

    class _FakeResp:
        async def aclose(self) -> None:
            # Multi-tick await: without CancelScope(shield=True), anyio cancels this on tick 1!
            await asyncio.sleep(0.04)
            events.append("resp.aclose_completed")

    fake_resp = _FakeResp()

    async def fake_raw_upstream_guarded():
        upstream_entered.set()
        try:
            yield b": keepalive\n\n"
            await asyncio.sleep(30.0)
            yield b'data: {"choices":[{"delta":{"content":"never"}}]}\n\n'
        finally:
            await router_main._bounded_drain_cleanup(None, None, fake_resp, force_close_resp=True)
            events.append("raw_upstream_finally_completed")

    async def run() -> None:
        sid = antifreeze.next_stream_id()
        s = fake_raw_upstream_guarded()
        s = StreamNormalizer.sanitize_openai_sse_stream(s, tools_in_request=True, model_name="gemini-4-carbon")
        s = antifreeze.afz_guard(s, sid, protocol="openai", deadline_s=0)
        s = router_main._sse_keepalive_pre_first_chunk(s, interval_s=0.05, fmt="openai")
        s = router_main._fel_observe_stream(s, model="gemini-4-carbon", provider="bslforge", request_id="req-test")
        s = router_main._guard_observe_stream(s, model="gemini-4-carbon", provider="bslforge")

        async with anyio.create_task_group() as tg:
            async def reader() -> None:
                async for _ in s:
                    pass

            async def canceller() -> None:
                await asyncio.wait_for(upstream_entered.wait(), timeout=2.0)
                await asyncio.sleep(0.06)
                tg.cancel_scope.cancel()

            tg.start_soon(reader)
            tg.start_soon(canceller)

        assert sid not in antifreeze.ACTIVE_STREAMS

    asyncio.run(run())
    assert "resp.aclose_completed" in events
    assert "raw_upstream_finally_completed" in events


def test_anyio_cancel_closes_all_stream_normalizer_converters():
    """Verify BOTH disconnect shapes across all StreamNormalizer wrappers:
    (A) PEP-525 GeneratorExit under a cancelled AnyIO scope with an UNSHIELDED
        upstream generator — proves StreamNormalizer itself shields aclose().
    (B) Active mid-await task-group cancellation through StreamNormalizer +
        production `_bounded_drain_cleanup` — proves multi-tick `resp.aclose()`
        completes end-to-end."""
    cases = (
        (("openai_sse", "anthropic_sse"), "convert_openai_to_anthropic", b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'),
        (
            ("anthropic_sse", "openai_sse"),
            "convert_anthropic_to_openai",
            (
                b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
            ),
        ),
        (("gemini_sse", "openai_sse"), "convert_gemini_to_openai", b'data: {"candidates":[{"content":{"parts":[{"text":"hi"}]}}]}\n\n'),
    )

    # Part A: UNSHIELDED upstream generator closed via GeneratorExit under cancelled AnyIO scope
    for dialect_pair, method_name, first_frame in cases:
        closed_unshielded: list[str] = []
        entered_a = asyncio.Event()

        async def unshielded_upstream(frame: bytes = first_frame, tag: str = method_name, ev=entered_a):
            ev.set()
            try:
                yield frame
                await asyncio.sleep(30.0)
            finally:
                # Deliberately UNSHIELDED: passes ONLY if StreamNormalizer itself shields aclose()!
                await asyncio.sleep(0.03)
                closed_unshielded.append(tag)

        async def run_part_a() -> None:
            norm = StreamNormalizer(dialect_pair[0], dialect_pair[1], model_name="gemini-4-carbon")
            gen = getattr(norm, method_name)(unshielded_upstream())
            # Pull past any synthetic header frames (e.g. Anthropic `message_start`)
            # until the upstream generator has actually been entered and yielded.
            for _ in range(5):
                chunk = await gen.__anext__()
                assert chunk
                if entered_a.is_set():
                    break
            assert entered_a.is_set(), f"{method_name} never pulled from upstream"
            with anyio.CancelScope() as cs:
                cs.cancel()
                await gen.aclose()

        asyncio.run(run_part_a())
        assert closed_unshielded == [method_name], (
            f"{method_name} failed to shield unshielded upstream aclose(): {closed_unshielded}"
        )

    # Part B: Active mid-await task-group cancel unwinding into production _bounded_drain_cleanup
    for dialect_pair, method_name, first_frame in cases:
        closed_active: list[str] = []
        entered = asyncio.Event()

        class _FakeResp:
            async def aclose(self, tag: str = method_name) -> None:
                await asyncio.sleep(0.03)
                closed_active.append(tag)

        fake_resp = _FakeResp()

        async def prod_cleanup_upstream(frame: bytes = first_frame, resp=_FakeResp()):
            entered.set()
            try:
                yield frame
                await asyncio.sleep(30.0)
            finally:
                await router_main._bounded_drain_cleanup(None, None, resp, force_close_resp=True)

        async def run_part_b() -> None:
            norm = StreamNormalizer(dialect_pair[0], dialect_pair[1], model_name="gemini-4-carbon")
            gen = getattr(norm, method_name)(prod_cleanup_upstream(resp=fake_resp))
            async with anyio.create_task_group() as tg:
                async def reader() -> None:
                    try:
                        async for _ in gen:
                            pass
                    finally:
                        await router_main._close_agen_shielded(gen)

                async def canceller() -> None:
                    await asyncio.wait_for(entered.wait(), timeout=2.0)
                    await asyncio.sleep(0.03)
                    tg.cancel_scope.cancel()

                tg.start_soon(reader)
                tg.start_soon(canceller)

        asyncio.run(run_part_b())
        assert closed_active == [method_name], (
            f"{method_name} failed active task-group cancel cleanup: {closed_active}"
        )
