"""Regression tests for Gemini-4-Hydrogen error-spam amplification fixes."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import pathlib
import types

import pytest
from fastapi.responses import StreamingResponse

from app import main


def _load_studio_bridge():
    path = (
        pathlib.Path(__file__).parents[2]
        / ".."
        / "Studio Setup"
        / "packages"
        / "skills-hub"
        / "hooks"
        / "bsl-studio-runtime-bridge.py"
    )
    if not path.is_file():
        pytest.skip("Optional Studio runtime bridge checkout is not installed")
    spec = importlib.util.spec_from_file_location("bsl_studio_bridge_hydrogen_test", path.resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_is_terminal_bslforge_pool_exhaustion_matches_429_saturation():
    assert main._is_terminal_bslforge_pool_exhaustion(
        429,
        '{"error":{"message":"Gemini quota/rate limit (429): all gemini-paid accounts busy for >120s — retry shortly"}}',
    ) is True
    assert main._is_terminal_bslforge_pool_exhaustion(
        429,
        '{"error":"lane concurrency limit reached","type":"rate_limit_error","lane":"gemini-paid"}',
    ) is True
    assert main._is_terminal_bslforge_pool_exhaustion(429, "generic rate limit") is False


def test_header_wait_timeout_extends_for_queued_bslforge_gemini_paid():
    assert main._header_wait_timeout_for("bslforge", "gemini-paid/gemini-4-hydrogen") == 900.0
    assert main._header_wait_timeout_for("bslforge", "gemini-web/gemini-4-neon") == 900.0
    assert main._header_wait_timeout_for("bslforge", "qwen-web/qwen3.8-max") == main.HEADER_WAIT_TIMEOUT
    assert main._header_wait_timeout_for("openai", "gpt-5.4") == main.HEADER_WAIT_TIMEOUT


def test_shield_14c_does_not_retry_combo_exhausted_or_bslforge_hydrogen():
    bridge = _load_studio_bridge()

    # 1. Generic combo-exhausted & Forge terminal SSE error chunks must NEVER match pre-token retry.
    for msg in (
        "All combo chain entries failed for 'Gemini-4-Hydrogen'. Last: upstream 502",
        "All combo chain entries failed for 'Gemini-4-Hydrogen'. Last: upstream 429 (all gemini-paid accounts busy)",
        '{"error":{"message":"Gemini upstream (session_unavailable): dispatch identity inspection unavailable; request stopped without replay","code":502}}',
        '{"error":{"message":"lane concurrency limit reached","code":429}}',
    ):
        chunk = f'data: {json.dumps({"error": {"message": msg, "type": "proxy_error", "code": 502}})}\n\n'.encode("utf-8")
        assert bridge._is_pre_token_retryable_error_chunk(chunk) is False, f"unexpected retry match for: {msg}"

    # 2. Shield 14C wrapper on a bslforge-backed combo must NOT multiply a stream error 3x.
    calls = {"n": 0}
    fake_mod = types.SimpleNamespace()
    fake_mod.cs_get_config = lambda: {
        "combos": [
            {
                "alias": "Gemini-4-Hydrogen",
                "chain": [{"provider": "bslforge", "model": "gemini-paid/gemini-4-hydrogen"}],
                "strategy": "fallback",
            }
        ]
    }

    async def fake_process_cc(internal_request, *args, **kwargs):
        calls["n"] += 1

        async def _err_stream():
            yield b'data: {"error":{"message":"upstream error 502","code":502}}\n\n'
            yield b"data: [DONE]\n\n"

        return StreamingResponse(_err_stream(), media_type="text/event-stream")

    fake_mod._process_chat_completion = fake_process_cc
    # Apply the exact Shield 14C wrapper via patch_router_module or direct check:
    # Verify via _is_non_retryable_bridge_error_text AND real Shield 14C execution.
    bridge.patch_app_main_module(fake_mod)

    async def run():
        resp = await fake_mod._process_chat_completion({"model": "Gemini-4-Hydrogen", "messages": [{"role": "user", "content": "hi"}]})
        out = [c async for c in resp.body_iterator]
        return out

    chunks = asyncio.run(run())
    assert calls["n"] == 1
    assert any(b"upstream error 502" in c for c in chunks)


def test_connect_error_restart_backoff_floor_preserves_normal_ladder():
    # Normal pass-1 wrap stays at 2s
    b_norm, _ = main._combo_restart_or_give_up(
        "Gemini-4-Carbon",
        None,
        ["bslforge/gemini-paid/gemini-4-carbon"],
        "Gemini-4-Carbon",
        {},
        None,
        reason="probe_exhausted",
    )
    assert b_norm == 2

    # Daemon-restarting ConnectError ("All connection attempts failed") enforces >=5s backoff on pass 1
    b_conn, _ = main._combo_restart_or_give_up(
        "Gemini-4-Carbon",
        None,
        ["bslforge/gemini-paid/gemini-4-carbon"],
        "Gemini-4-Carbon",
        {},
        None,
        reason="probe_network_exhausted",
        status_code=502,
        err_text="All connection attempts failed",
    )
    assert b_conn >= 5


def test_expanded_duplicate_chain_tuple_skip_and_distinct_fallback():
    expanded_single = [
        ("gemini-paid/gemini-4-carbon", "bslforge", None),
        ("gemini-paid/gemini-4-carbon", "bslforge", None),
    ]
    assert main._has_distinct_chain_fallback(expanded_single, 0, "bslforge", "gemini-paid/gemini-4-carbon") is False
    assert main._has_distinct_chain_fallback(expanded_single, 1, "bslforge", "gemini-paid/gemini-4-carbon") is False
    assert main._skip_duplicate_chain_entries_on_connect_error(
        expanded_single, 1, "bslforge", "gemini-paid/gemini-4-carbon"
    ) == 2

    mixed_chain = [
        ("gemini-paid/gemini-4-carbon", "bsl-forge", None),
        ("gemini-paid/gemini-4-carbon", "bsl-forge", None),
        ("gemini-4-carbon", "antigravity", None),
    ]
    assert main._has_distinct_chain_fallback(mixed_chain, 1, "bsl-forge", "gemini-paid/gemini-4-carbon") is True
    assert main._skip_duplicate_chain_entries_on_connect_error(
        mixed_chain, 1, "bsl-forge", "gemini-paid/gemini-4-carbon"
    ) == 2


