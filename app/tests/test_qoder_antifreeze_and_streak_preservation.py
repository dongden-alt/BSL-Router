from __future__ import annotations

import asyncio
import httpx

from app.antifreeze import _terminal_frames, afz_guard
from app.compat.adapters.gemini import SSE_DONE
from app.error_prevention import ErrorPreventionManager, record_outcome


def test_gemini_terminal_frames_include_sse_done_flush_sentinel() -> None:
    """When an upstream stream drops mid-flight with httpx.ReadError on a Gemini
    protocol lane, antifreeze must emit both the parser-valid terminal_error_frame
    AND SSE_DONE (b': [DONE]\\n\\n') so ASGI flushes the final chunk cleanly."""
    frames = _terminal_frames("gemini", httpx.ReadError(""), emitted=True)
    assert len(frames) == 2
    assert b'"finishReason": "STOP"' in frames[0] or b'"finishReason":"STOP"' in frames[0]
    assert b"upstream connection dropped mid-stream" in frames[0]
    assert frames[1] == SSE_DONE


def test_afz_guard_gemini_midstream_readerror_flushes_sse_done() -> None:
    async def _broken_gemini_stream():
        yield b'data: {"response":{"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]}}]}}\n\n'
        raise httpx.ReadError("")

    async def _collect():
        out = []
        async for chunk in afz_guard(_broken_gemini_stream(), "test-gem-afz", protocol="gemini"):
            out.append(chunk)
        return out

    chunks = asyncio.run(_collect())
    assert len(chunks) == 3
    assert chunks[-1] == SSE_DONE


def test_record_outcome_midstream_502_with_partial_tokens_preserves_streak(monkeypatch) -> None:
    """A mid-stream 502 ReadError after partial tokens must NOT penalize the call,
    AND must NOT call record_success() (which previously wiped consecutive 502 streaks
    and prevented flaky Qoder accounts/models from ever reaching softban)."""
    monkeypatch.setenv("BSL_TEST_ISOLATION", "1")
    cfg = {
        "error_prevention": {
            "enabled": True,
            "rules": {
                "server_error": {"softban_after": 3, "softban_minutes": 5},
            },
        },
        "error_prevention_state": {},
    }

    # Two consecutive pre-token 502 failures build a streak of 2
    record_outcome(cfg, "bsl-forge-qoder-paid", "kimi-k3.1", 502, "Qoder stream failed: ReadError", out_tokens=0)
    record_outcome(cfg, "bsl-forge-qoder-paid", "kimi-k3.1", 502, "Qoder stream failed: ReadError", out_tokens=0)

    mgr = ErrorPreventionManager(cfg)
    key = mgr.get_state_key("bsl-forge-qoder-paid", "kimi-k3.1", "server_error")
    assert cfg["error_prevention_state"][key]["streak"] == 2

    # A mid-stream 502 that delivered partial tokens on an already-softbanned leaf
    # must NOT call record_success() (which would lift the active 90s softban and
    # wipe streak=2 back to 0).
    record_outcome(cfg, "bsl-forge-qoder-paid", "kimi-k3.1", 502, "Qoder stream failed: ReadError", out_tokens=42)
    assert cfg["error_prevention_state"][key]["streak"] == 2
    banned, _, _ = ErrorPreventionManager(cfg).is_banned("bsl-forge-qoder-paid", "kimi-k3.1")
    assert banned is True

    # Conversely, on a healthy unbanned leaf, a single mid-stream 502 with partial
    # tokens does NOT penalize/softban the healthy leaf.
    record_outcome(cfg, "bsl-forge-qoder-paid", "qwen4-max", 502, "Qoder stream failed: ReadError", out_tokens=42)
    banned_healthy, _, _ = ErrorPreventionManager(cfg).is_banned("bsl-forge-qoder-paid", "qwen4-max")
    assert banned_healthy is False

    # A clean HTTP 200 DOES clear the streak back to 0 and lift softban.
    record_outcome(cfg, "bsl-forge-qoder-paid", "kimi-k3.1", 200, None, out_tokens=120)
    assert cfg["error_prevention_state"][key]["streak"] == 0
    banned_after_200, _, _ = ErrorPreventionManager(cfg).is_banned("bsl-forge-qoder-paid", "kimi-k3.1")
    assert banned_after_200 is False
