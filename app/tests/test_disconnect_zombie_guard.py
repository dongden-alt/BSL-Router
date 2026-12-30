"""Regression tests for client-disconnect -> 504 zombie_empty_response cascade fix.

Verifies:
1. _accumulate_sse_stream tags `_client_disconnected: True` on client disconnect
   both per-chunk and while waiting on a slow upstream chunk (polling disconnect).
2. CircuitBreaker._classify_for_breaker unconditionally treats status 499 as
   `non_penalizing` even if error_msg is empty or custom.
3. _process_chat_completion aborts immediately with 499 on nested fallback
   (`_retry_state is not None`) when the client is disconnected, without
   entering _process_chat_completion_pass or dialing another provider.
4. End-to-end non-stream StreamBuffer request where the client disconnects
   mid-accumulation returns HTTP 499, logs status=499 (never 504
   zombie_empty_response), does NOT trip CircuitBreaker, and does NOT advance
   to fallback entry #2.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from app import circuit_breaker as cb_mod
from app import main as main_mod
from app.services import stream_pipeline as sp_mod


class _SlowSSEResponse:
    def __init__(self, chunks: list[bytes], delay_s: float = 0.0):
        self._chunks = chunks
        self._delay_s = delay_s
        self.closed = False
        self.status_code = 200
        self.headers = {"content-type": "text/event-stream"}

    async def aiter_bytes(self):
        for chunk in self._chunks:
            if self._delay_s > 0:
                await asyncio.sleep(self._delay_s)
            yield chunk

    async def aclose(self):
        self.closed = True


class _ControllableRequest:
    def __init__(self, disconnect_on_call: int = 1):
        self._disconnect_on_call = disconnect_on_call
        self.calls = 0
        self.headers = {}
        self.state = SimpleNamespace()

    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self.calls >= self._disconnect_on_call


def test_accumulate_sse_stream_marks_client_disconnected_flag():
    chunk = f"data: {json.dumps({'choices': [{'delta': {'content': 'hi'}}]})}\n\n".encode()
    resp = _SlowSSEResponse([chunk, b"data: [DONE]\n\n"])
    req = _ControllableRequest(disconnect_on_call=1)

    out = asyncio.run(
        sp_mod._accumulate_sse_stream(
            resp,
            _is_anthropic_fmt=False,
            _target_model="deepseek-v4.1-flash",
            _request=req,
            _label="buf",
        )
    )
    assert out.get("_client_disconnected") is True
    assert resp.closed is True


def test_accumulate_sse_stream_aborts_slow_upstream_on_disconnect():
    """Even when upstream stalls before sending any bytes, disconnect polling
    cancels the read and returns _client_disconnected=True quickly."""
    chunk = f"data: {json.dumps({'choices': [{'delta': {'content': 'late'}}]})}\n\n".encode()
    resp = _SlowSSEResponse([chunk], delay_s=10.0)
    req = _ControllableRequest(disconnect_on_call=1)

    t0 = asyncio.get_event_loop().time() if False else None
    import time

    start = time.monotonic()
    out = asyncio.run(
        sp_mod._accumulate_sse_stream(
            resp,
            _is_anthropic_fmt=False,
            _target_model="deepseek-v4.1-flash",
            _request=req,
            _label="buf",
        )
    )
    elapsed = time.monotonic() - start
    assert out.get("_client_disconnected") is True
    assert resp.closed is True
    assert elapsed < 3.5, f"Expected quick disconnect abort, took {elapsed:.2f}s"


def test_circuit_breaker_classifies_499_as_non_penalizing():
    assert cb_mod._classify_for_breaker(499, None) == "non_penalizing"
    assert cb_mod._classify_for_breaker(499, "") == "non_penalizing"
    assert cb_mod._classify_for_breaker(499, "custom_abort") == "non_penalizing"
    assert cb_mod._classify_for_breaker(499, "client_disconnected") == "non_penalizing"

    breaker = cb_mod.CircuitBreaker(
        {"settings": {"circuit_breaker": {"enabled": True, "failure_threshold": 1, "recovery_timeout": 30}}}
    )
    breaker.record_outcome("bslforge", "deepseek-v4.1-flash", 0, 499, "")
    is_open, _ = breaker.is_open("bslforge", "deepseek-v4.1-flash", 0)
    assert is_open is False


def test_nested_process_chat_completion_aborts_immediately_on_disconnect(monkeypatch):
    called = []

    async def _should_not_run(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("_process_chat_completion_pass must not run on disconnected nested fallback")

    monkeypatch.setattr(main_mod, "_process_chat_completion_pass", _should_not_run)
    req = _ControllableRequest(disconnect_on_call=1)

    resp = asyncio.run(
        main_mod._process_chat_completion(
            {"model": "Deepseek-V4.1-Flash", "messages": [{"role": "user", "content": "hi"}]},
            _retry_state={"chain": ["a/b", "c/d"], "idx": 1, "original_model": "Deepseek-V4.1-Flash"},
            request=req,
        )
    )
    assert resp.status_code == 499
    assert called == []


def test_nonstream_stream_buffer_disconnect_no_zombie_no_fallback_no_breaker(monkeypatch):
    """End-to-end: client disconnects during StreamBuffer SSE accumulation on
    entry #1 of a 2-entry combo chain -> returns 499, never logs 504
    zombie_empty_response, never trips breaker, never dials entry #2."""
    dialed_urls: list[str] = []
    logged_events: list[dict] = []

    fake_config = {
        "providers": {
            "prov_a": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "a0", "enabled": True, "base_url": "https://prov-a.test/v1", "api_key": "k-a"}
                ],
                "models": [{"id": "m1", "enabled": True, "thinking": "auto"}],
            },
            "prov_b": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "b0", "enabled": True, "base_url": "https://prov-b.test/v1", "api_key": "k-b"}
                ],
                "models": [{"id": "m2", "enabled": True, "thinking": "auto"}],
            },
        },
        "combos": [
            {
                "alias": "Test-Combo-DC",
                "strategy": "fallback",
                "chain": ["prov_a/m1", "prov_b/m2"],
            }
        ],
        "settings": {
            "upstream_stream_buffer": True,
            "caching_enabled": False,
            "circuit_breaker": {"enabled": True, "failure_threshold": 1, "recovery_timeout": 30},
        },
    }

    breaker = cb_mod.CircuitBreaker(fake_config)

    class _FakeClient:
        def build_request(self, method, url, headers=None, content=None, json=None, **kwargs):
            return SimpleNamespace(method=method, url=str(url), headers=headers or {}, content=content)

        async def send(self, req, stream=False, **kwargs):
            dialed_urls.append(str(req.url))
            chunk = f"data: {json.dumps({'choices': [{'delta': {'role': 'assistant'}}]})}\n\n".encode()
            return _SlowSSEResponse([chunk, b"data: [DONE]\n\n"])

    class _FakeObs:
        def log_request(self, **kwargs):
            logged_events.append(kwargs)
            breaker.record_outcome(
                kwargs.get("provider", ""),
                kwargs.get("model", ""),
                kwargs.get("conn_index", 0) or 0,
                kwargs.get("status", 200),
                kwargs.get("error_msg"),
            )

        def __getattr__(self, _name):
            return lambda *a, **kw: None

    # Disconnect triggers right when _accumulate_sse_stream probes the first chunk
    # (call 1 = root entry check -> False, call 2 = after headers -> False,
    # call 3 = inside _accumulate_sse_stream -> True).
    req = _ControllableRequest(disconnect_on_call=3)

    monkeypatch.setattr(main_mod, "cs_get_config", lambda: fake_config)
    monkeypatch.setattr(main_mod, "http_client", _FakeClient())
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *a, **kw: _FakeClient())
    monkeypatch.setattr(main_mod, "get_breaker", lambda *a, **kw: breaker)
    monkeypatch.setattr(main_mod, "obs", _FakeObs())

    resp = asyncio.run(
        main_mod._process_chat_completion(
            {
                "model": "Test-Combo-DC",
                "stream": False,
                "messages": [{"role": "user", "content": "hello"}],
            },
            request=req,
        )
    )

    assert resp.status_code == 499
    assert len(dialed_urls) == 1, f"Must not advance to fallback entry #2; dialed={dialed_urls}"
    assert "prov-a.test" in dialed_urls[0]
    assert all(ev.get("status") == 499 for ev in logged_events), f"Unexpected logged statuses: {logged_events}"
    assert all("zombie_empty_response" not in str(ev.get("error_msg") or "") for ev in logged_events)
    is_open, _ = breaker.is_open("prov_a", "m1", 0)
    assert is_open is False


def test_disconnect_telemetry_records_nested_499_and_remaps_upstream_499(monkeypatch):
    """1) Genuine client disconnect on nested fallback records structured telemetry.
    2) Upstream HTTP 499 while downstream client is STILL connected remaps to 502
       and advances the combo chain instead of surfacing a bogus 499."""
    from app.core import loop_watchdog as lw_mod

    lw_mod.disconnect_telemetry.reset()

    async def _should_not_run(*args, **kwargs):
        raise AssertionError("must not run on disconnected nested fallback")

    monkeypatch.setattr(main_mod, "_process_chat_completion_pass", _should_not_run)
    req_dc = _ControllableRequest(disconnect_on_call=1)
    resp_dc = asyncio.run(
        main_mod._process_chat_completion(
            {"model": "Combo-A", "messages": [{"role": "user", "content": "hi"}]},
            _retry_state={"chain": ["a/b", "c/d"], "idx": 1, "original_model": "Combo-A"},
            request=req_dc,
        )
    )
    assert resp_dc.status_code == 499
    snap1 = lw_mod.disconnect_telemetry.snapshot()
    assert snap1["counts"].get("client_disconnect_nested_fallback", 0) == 1
    monkeypatch.undo()

    # Now test upstream 499 while downstream client stays connected (disconnect_on_call=999)
    lw_mod.disconnect_telemetry.reset()
    dialed: list[str] = []

    fake_config = {
        "providers": {
            "prov_a": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "a0", "enabled": True, "base_url": "https://prov-a.test/v1", "api_key": "k-a"}
                ],
                "models": [{"id": "m1", "enabled": True, "thinking": "auto"}],
            },
            "prov_b": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "b0", "enabled": True, "base_url": "https://prov-b.test/v1", "api_key": "k-b"}
                ],
                "models": [{"id": "m2", "enabled": True, "thinking": "auto"}],
            },
        },
        "combos": [
            {
                "alias": "Combo-Upstream-499",
                "strategy": "fallback",
                "chain": ["prov_a/m1", "prov_b/m2"],
            }
        ],
        "tools": {"upstream_stream_buffer": False},
        "settings": {"upstream_stream_buffer": False, "caching_enabled": False},
    }

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)
            self.content = self.text.encode("utf-8")
            self.headers = {"content-type": "application/json"}

        def json(self):
            return self._payload

        async def aiter_bytes(self):
            yield b'data: {"choices":[{"index":0,"delta":{"content":"recovered"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}\n\n'
            yield b"data: [DONE]\n\n"

        async def aread(self):
            return self.content

        async def aclose(self):
            return None

    class _FakeClient499:
        def build_request(self, method, url, headers=None, content=None, json=None, **kwargs):
            return SimpleNamespace(method=method, url=str(url), headers=headers or {}, content=content)

        async def send(self, req, stream=False, **kwargs):
            dialed.append(str(req.url))
            if "prov-a.test" in str(req.url):
                return _FakeResp(499, {"error": "upstream relay 499"})
            return _FakeResp(
                200,
                {
                    "id": "chatcmpl-ok",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                },
            )

    class _NoopObs:
        def __getattr__(self, _name):
            return lambda *a, **kw: None

    monkeypatch.setattr(main_mod, "cs_get_config", lambda: fake_config)
    monkeypatch.setattr(main_mod, "http_client", _FakeClient499())
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *a, **kw: _FakeClient499())
    monkeypatch.setattr(main_mod, "obs", _NoopObs())

    req_connected = _ControllableRequest(disconnect_on_call=999)
    resp_ok = asyncio.run(
        main_mod._process_chat_completion(
            {
                "model": "Combo-Upstream-499",
                "stream": False,
                "messages": [{"role": "user", "content": "hello"}],
            },
            request=req_connected,
        )
    )
    assert resp_ok.status_code == 200
    assert len(dialed) == 2
    snap2 = lw_mod.disconnect_telemetry.snapshot()
    assert snap2["counts"].get("upstream_499_remapped", 0) >= 1


def test_bslforge_combo_stream_skips_blocking_pre_probe_and_emits_keepalive(monkeypatch):
    """bslforge streaming leaves (even inside multi-leaf combos) must return
    StreamingResponse immediately BEFORE upstream headers arrive so pre-TTFT
    SSE keepalives keep the client alive during Forge pre-commit priming, while
    still failing over to leaf #2 if Forge returns 502."""
    dialed: list[str] = []
    header_gate = asyncio.Event()

    fake_config = {
        "providers": {
            "bslforge": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "f0", "enabled": True, "base_url": "http://127.0.0.1:6970/v1", "api_key": "k-f"}
                ],
                "models": [{"id": "deepai-theos/claude-opus-5-5", "enabled": True, "thinking": "auto"}],
            },
            "prov_b": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "b0", "enabled": True, "base_url": "https://prov-b.test/v1", "api_key": "k-b"}
                ],
                "models": [{"id": "m2", "enabled": True, "thinking": "auto"}],
            },
        },
        "combos": [
            {
                "alias": "Opus-Forge-Combo",
                "strategy": "fallback",
                "chain": ["bslforge/deepai-theos/claude-opus-5-5", "prov_b/m2"],
            }
        ],
        "tools": {"sse_keepalive": {"enabled": True, "interval_s": 0.03}},
        "settings": {"caching_enabled": False},
    }

    class _Err502StreamResp:
        status_code = 502
        headers = {"content-type": "application/json"}

        async def aread(self):
            return b'{"error":"forge busy"}'

        async def aclose(self):
            return None

    class _OkStreamResp:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        async def aiter_raw(self):
            yield b'data: {"choices":[{"index":0,"delta":{"content":"fallback-ok"},"finish_reason":"stop"}]}\n\n'
            yield b"data: [DONE]\n\n"

        async def aclose(self):
            return None

    class _FakeClientForge:
        def build_request(self, method, url, headers=None, content=None, json=None, **kwargs):
            return SimpleNamespace(method=method, url=str(url), headers=headers or {}, content=content)

        async def send(self, req, stream=False, **kwargs):
            dialed.append(str(req.url))
            if "6970" in str(req.url):
                await header_gate.wait()
                return _Err502StreamResp()
            return _OkStreamResp()

    class _NoopObs:
        def __getattr__(self, _name):
            return lambda *a, **kw: None

    monkeypatch.setattr(main_mod, "cs_get_config", lambda: fake_config)
    monkeypatch.setattr(main_mod, "http_client", _FakeClientForge())
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *a, **kw: _FakeClientForge())
    monkeypatch.setattr(main_mod, "obs", _NoopObs())

    async def _exercise():
        # Must return StreamingResponse IMMEDIATELY even while header_gate is closed!
        resp = await asyncio.wait_for(
            main_mod._process_chat_completion(
                {
                    "model": "Opus-Forge-Combo",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hello"}],
                },
                request=_ControllableRequest(disconnect_on_call=999),
            ),
            timeout=0.5,
        )
        assert dialed == [], "Must not block in pre-response header probe before StreamingResponse returns"
        chunks: list[bytes] = []
        it = resp.body_iterator.__aiter__()
        first_chunk = await asyncio.wait_for(it.__anext__(), timeout=0.5)
        chunks.append(first_chunk)
        assert b": keepalive" in first_chunk
        # Release Forge header wait -> 502 -> must fail over seamlessly to prov_b!
        header_gate.set()
        async for ch in it:
            chunks.append(ch)
        return b"".join(chunks)

    joined = asyncio.run(_exercise())
    assert b"fallback-ok" in joined
    assert len(dialed) == 2


def test_send_with_disconnect_watch_cancels_inflight_send_on_client_drop():
    """In-flight client.send() is cancelled promptly when the downstream client
    drops instead of burning upstream until timeout_s."""
    import time

    cancelled = False

    class _HangingClient:
        async def send(self, req, stream=False):
            nonlocal cancelled
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled = True
                raise

    # Call 1 (pre-send) -> False; Call 2 (first poll tick) -> True
    req = _ControllableRequest(disconnect_on_call=2)
    t0 = time.monotonic()
    with pytest.raises(sp_mod._ClientDisconnectedDuringSend):
        asyncio.run(
            sp_mod._send_with_disconnect_watch(
                _HangingClient(),
                SimpleNamespace(url="https://slow.test/v1"),
                stream=False,
                timeout_s=30.0,
                request=req,
                poll_s=0.05,
            )
        )
    elapsed = time.monotonic() - t0
    assert cancelled is True, "Upstream send coroutine must be cancelled on client disconnect"
    assert elapsed < 1.0, f"Expected fast cancel, took {elapsed:.2f}s"


def test_nonstream_inflight_send_disconnect_cancels_upstream_and_returns_499(monkeypatch):
    """End-to-end: non-stream request whose upstream hangs in client.send()
    cancels upstream promptly on client disconnect, returns 499, logs 499,
    does not trip circuit breaker, and does not advance to fallback entry #2."""
    import time

    dialed_urls: list[str] = []
    logged_events: list[dict] = []
    upstream_cancelled = False

    fake_config = {
        "providers": {
            "prov_a": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "a0", "enabled": True, "base_url": "https://prov-a.test/v1", "api_key": "k-a"}
                ],
                "models": [{"id": "m1", "enabled": True, "thinking": "auto"}],
            },
            "prov_b": {
                "type": "custom",
                "format": "openai",
                "enabled": True,
                "connections": [
                    {"name": "b0", "enabled": True, "base_url": "https://prov-b.test/v1", "api_key": "k-b"}
                ],
                "models": [{"id": "m2", "enabled": True, "thinking": "auto"}],
            },
        },
        "combos": [
            {
                "alias": "Test-Combo-NonStream-DC",
                "strategy": "fallback",
                "chain": ["prov_a/m1", "prov_b/m2"],
            }
        ],
        "settings": {
            "upstream_stream_buffer": False,
            "caching_enabled": False,
            "circuit_breaker": {"enabled": True, "failure_threshold": 1, "recovery_timeout": 30},
        },
    }

    breaker = cb_mod.CircuitBreaker(fake_config)

    class _HangingSendClient:
        def build_request(self, method, url, headers=None, content=None, json=None, **kwargs):
            return SimpleNamespace(method=method, url=str(url), headers=headers or {}, content=content)

        async def send(self, req, stream=False, **kwargs):
            nonlocal upstream_cancelled
            dialed_urls.append(str(req.url))
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                upstream_cancelled = True
                raise

    class _FakeObs:
        def log_request(self, **kwargs):
            logged_events.append(kwargs)
            breaker.record_outcome(
                kwargs.get("provider", ""),
                kwargs.get("model", ""),
                kwargs.get("conn_index", 0) or 0,
                kwargs.get("status", 200),
                kwargs.get("error_msg"),
            )

        def __getattr__(self, _name):
            return lambda *a, **kw: None

    # Call 1 = root entry check -> False; Call 2 = pre-send check -> False; Call 3 = first in-flight poll -> True
    req = _ControllableRequest(disconnect_on_call=3)

    monkeypatch.setattr(main_mod, "cs_get_config", lambda: fake_config)
    monkeypatch.setattr(main_mod, "http_client", _HangingSendClient())
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *a, **kw: _HangingSendClient())
    monkeypatch.setattr(main_mod, "get_breaker", lambda *a, **kw: breaker)
    monkeypatch.setattr(main_mod, "obs", _FakeObs())

    t0 = time.monotonic()
    resp = asyncio.run(
        main_mod._process_chat_completion(
            {
                "model": "Test-Combo-NonStream-DC",
                "stream": False,
                "messages": [{"role": "user", "content": "hello"}],
            },
            request=req,
        )
    )
    elapsed = time.monotonic() - t0

    assert resp.status_code == 499
    assert upstream_cancelled is True, "Hanging upstream send must be cancelled promptly"
    assert elapsed < 2.5, f"Expected prompt cancel (<2.5s), took {elapsed:.2f}s"
    assert len(dialed_urls) == 1, f"Must not advance to fallback entry #2; dialed={dialed_urls}"
    assert all(ev.get("status") == 499 for ev in logged_events), f"Unexpected statuses: {logged_events}"
    is_open, _ = breaker.is_open("prov_a", "m1", 0)
    assert is_open is False


