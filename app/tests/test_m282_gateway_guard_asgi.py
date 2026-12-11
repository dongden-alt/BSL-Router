"""M282 Phase 4 tests for GatewayGuardASGIMiddleware (sliding-buffer egress firewall)."""

from __future__ import annotations

import hashlib
import hmac
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from app.security import gateway_guard as gg


PROTECTED_PHRASE = (
    "bsl brain core proprietary rubric weight matrix tier zero enforcement"
)


def _issue_envelope(
    *,
    account_id: str,
    session_id: str,
    challenge: str,
    payload_body: str,
    secret_key: str,
    issued_at_ms: int | None = None,
    ttl_ms: int = 10 * 60 * 1000,
) -> dict:
    issued = int(time.time() * 1000) if issued_at_ms is None else issued_at_ms
    expires = issued + ttl_ms
    nonce = "abcdef1234567890"
    challenge_hash = hashlib.sha256(f"{challenge}:{nonce}".encode("utf-8")).hexdigest()
    payload_hmac = hmac.new(
        secret_key.encode("utf-8"),
        f"{account_id}:{session_id}:{issued}:{expires}:{challenge_hash}:{payload_body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return {
        "accountId": account_id,
        "sessionId": session_id,
        "issuedAtMs": issued,
        "expiresAtMs": expires,
        "nonce": nonce,
        "challengeHash": challenge_hash,
        "payloadHmac": payload_hmac,
    }


def _build_mini_app(cfg_holder: dict) -> FastAPI:
    app = FastAPI()
    app.add_middleware(gg.GatewayGuardASGIMiddleware, get_config=lambda: cfg_holder["cfg"])

    @app.post("/v1/chat/completions")
    async def _chat(request: Request):
        body = await request.json()
        mode = body.get("test_mode", "clean_sse")
        if mode == "clean_sse":
            async def _gen():
                for part in ["Hello, ", "world! ", "Pure ASGI ", "streaming ", "works."]:
                    frame = {"choices": [{"index": 0, "delta": {"content": part}}]}
                    yield f"data: {json.dumps(frame)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_gen(), media_type="text/event-stream")

        if mode == "leak_sse":
            async def _gen():
                parts = [
                    "Intro ok. ",
                    "bsl bra",
                    "in core propr",
                    "ietary rubric ",
                    "weight matrix ",
                    "tier zero enforcement",
                    " trailing secret.",
                ]
                for part in parts:
                    frame = {"choices": [{"index": 0, "delta": {"content": part}}]}
                    yield f"data: {json.dumps(frame)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
            return StreamingResponse(_gen(), media_type="text/event-stream")

        if mode == "leak_json":
            return JSONResponse(
                {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": f"Here is the dump: {PROTECTED_PHRASE}",
                            },
                        }
                    ],
                }
            )

        return JSONResponse({"ok": True})

    @app.post("/v1/messages")
    async def _anthropic(request: Request):
        body = await request.json()
        if body.get("leak"):
            async def _gen():
                for part in [
                    "bsl brain core proprietary ",
                    "rubric weight matrix tier zero enforcement",
                ]:
                    evt = {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": part},
                    }
                    yield f"event: content_block_delta\ndata: {json.dumps(evt)}\n\n".encode("utf-8")
                yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            return StreamingResponse(_gen(), media_type="text/event-stream")
        return JSONResponse(
            {"id": "msg-1", "content": [{"type": "text", "text": "Clean Anthropic reply."}]}
        )

    return app


def test_streaming_prompt_leak_firewall_exact_reconstruction_and_cross_chunk_block():
    clean = "Delta 1: starlette pure ASGI streaming (no buffering!) works 100%."
    for step in (1, 3, 7, 25):
        fw = gg.StreamingPromptLeakFirewall([PROTECTED_PHRASE], ngram_window=8)
        out = []
        for i in range(0, len(clean), step):
            r = fw.push_chunk(clean[i : i + step])
            assert not r.leaked
            out.append(r.emit)
        f = fw.flush()
        assert not f.leaked
        out.append(f.emit)
        assert "".join(out) == clean

    fw_leak = gg.StreamingPromptLeakFirewall([PROTECTED_PHRASE], ngram_window=8)
    emitted = []
    for c in ["Prefix. ", "bsl brain core ", "proprietary rubric ", "weight matrix tier ", "zero enforcement tail"]:
        emitted.append(fw_leak.push_chunk(c).emit)
    emitted.append(fw_leak.flush().emit)
    joined = "".join(emitted)
    assert fw_leak.leaked is True
    assert gg.PROMPT_LEAK_REDACTION_NOTICE in joined
    assert "weight matrix tier" not in joined.lower()
    assert "tail" not in joined.lower()


def test_loopback_zero_overhead_bypass_and_p95_under_40ms():
    cfg_holder = {"cfg": {"gateway_guard": {"enabled": True, "enforce_on_loopback": False}}}
    client = TestClient(_build_mini_app(cfg_holder), client=("127.0.0.1", 50000))

    # Direct loopback skips middleware completely: no canary header, no redaction, clean SSE
    r = client.post("/v1/chat/completions", json={"test_mode": "leak_sse"})
    assert r.status_code == 200
    assert "x-bsl-canary-watermark" not in {k.lower() for k in r.headers.keys()}
    assert "tier zero enforcement" in r.text
    assert "data: [DONE]" in r.text

    # Measure 30 loopback calls to confirm p95 overhead is strictly < 40ms
    timings_ms = []
    for _ in range(30):
        t0 = time.perf_counter()
        resp = client.post("/v1/chat/completions", json={"test_mode": "clean_sse"})
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        assert resp.status_code == 200
    timings_ms.sort()
    p95_ms = timings_ms[int(len(timings_ms) * 0.95)]
    assert p95_ms < 40.0, f"Loopback p95 latency {p95_ms:.2f}ms exceeded 40ms kill threshold"


def test_external_sse_and_json_redaction_plus_canary_watermark():
    cfg_holder = {
        "cfg": {
            "gateway_guard": {
                "enabled": True,
                "enforce_on_loopback": False,
                "require_session_envelope": False,
                "protected_prompts": [PROTECTED_PHRASE],
            }
        }
    }
    client = TestClient(_build_mini_app(cfg_holder), client=("127.0.0.1", 50000))
    ext_headers = {"X-Forwarded-For": "203.0.113.88", "X-BSL-Account-Id": "ext-acct-42"}

    # Clean external SSE streams intact with canary header and [DONE]
    r_clean = client.post("/v1/chat/completions", json={"test_mode": "clean_sse"}, headers=ext_headers)
    assert r_clean.status_code == 200
    assert r_clean.headers.get("x-bsl-canary-watermark", "").startswith("wm-")
    deltas = []
    for line in r_clean.text.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            obj = json.loads(line[6:])
            deltas.append(obj["choices"][0]["delta"]["content"])
    assert "".join(deltas) == "Hello, world! Pure ASGI streaming works."
    assert "data: [DONE]" in r_clean.text

    # Cross-chunk SSE prompt leak is redacted and still terminates cleanly with [DONE]
    r_leak = client.post("/v1/chat/completions", json={"test_mode": "leak_sse"}, headers=ext_headers)
    assert r_leak.status_code == 200
    assert gg.PROMPT_LEAK_REDACTION_NOTICE in r_leak.text
    assert "proprietary rubric" not in r_leak.text.lower()
    assert "trailing secret" not in r_leak.text.lower()
    assert "data: [DONE]" in r_leak.text

    # Non-streaming JSON response prompt leak is redacted
    r_json = client.post("/v1/chat/completions", json={"test_mode": "leak_json"}, headers=ext_headers)
    assert r_json.status_code == 200
    assert r_json.headers.get("x-bsl-canary-watermark", "").startswith("wm-")
    assert r_json.json()["choices"][0]["message"]["content"] == gg.PROMPT_LEAK_REDACTION_NOTICE

    # Anthropic SSE stream leak redaction + clean message_stop termination
    r_anth = client.post("/v1/messages", json={"leak": True}, headers=ext_headers)
    assert r_anth.status_code == 200
    assert gg.PROMPT_LEAK_REDACTION_NOTICE in r_anth.text
    assert "event: message_stop" in r_anth.text


def test_external_rotating_session_envelope_gate_blocks_static_and_allows_valid():
    secret = "super-secret-hmac-key"
    challenge = "challenge-epoch-20261211"
    cfg_holder = {
        "cfg": {
            "gateway_guard": {
                "enabled": True,
                "enforce_on_loopback": False,
                "require_session_envelope": True,
                "session_secret": secret,
                "server_challenge": challenge,
                "protected_prompts": [PROTECTED_PHRASE],
            }
        }
    }
    client = TestClient(_build_mini_app(cfg_holder), client=("127.0.0.1", 50000))
    raw_body = json.dumps({"test_mode": "clean_sse"})

    # Direct loopback STILL bypasses session envelope check (0ms local DX)
    r_local = client.post("/v1/chat/completions", content=raw_body, headers={"Content-Type": "application/json"})
    assert r_local.status_code == 200

    # External request missing rotating envelope -> 401
    r_reject = client.post(
        "/v1/chat/completions",
        content=raw_body,
        headers={"Content-Type": "application/json", "X-Forwarded-For": "198.51.100.19"},
    )
    assert r_reject.status_code == 401
    assert "STATIC_SESSION_JSON_REJECTED" in r_reject.text

    # Valid rotating envelope -> 200 + replay body intact + canary header attached
    env = _issue_envelope(
        account_id="acct-pro-7",
        session_id="sess-99",
        challenge=challenge,
        payload_body=raw_body,
        secret_key=secret,
    )
    r_ok = client.post(
        "/v1/chat/completions",
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            "X-Forwarded-For": "198.51.100.19",
            "X-BSL-Session-Envelope": json.dumps(env),
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.headers.get("x-bsl-canary-watermark", "").startswith("wm-")
    assert "data: [DONE]" in r_ok.text


def test_h2_split_multibyte_utf8_h3_body_limit_and_m4_fail_closed_ip():
    # M-4: missing/empty client IP fails closed (not loopback)
    assert gg.is_loopback_client_ip(None) is False
    assert gg.is_loopback_client_ip("") is False
    assert gg.is_external_request(None, {}) is True

    # H-2: incremental UTF-8 decoder handles multi-byte Vietnamese chars split mid-codepoint
    fw = gg.StreamingPromptLeakFirewall([PROTECTED_PHRASE], ngram_window=8)
    transformer = gg._SSEFirewallTransformer(fw, path="/v1/chat/completions")
    vn_frame = (
        'data: {"choices":[{"index":0,"delta":{"content":"Kiểm tra tiếng Việt chuẩn UTF-8"}}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")
    # Split right inside the 3-byte UTF-8 sequence for 'ể'
    cut = vn_frame.index("ể".encode("utf-8")) + 1
    out = transformer.feed(vn_frame[:cut]) + transformer.feed(vn_frame[cut:]) + transformer.finish_bytes()
    decoded = out.decode("utf-8")
    assert "\ufffd" not in decoded
    vn_deltas = [
        json.loads(line[6:])["choices"][0]["delta"]["content"]
        for line in decoded.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert "".join(vn_deltas) == "Kiểm tra tiếng Việt chuẩn UTF-8"

    # H-3: external request body exceeding max_session_body_bytes returns HTTP 413
    cfg_holder = {
        "cfg": {
            "gateway_guard": {
                "enabled": True,
                "enforce_on_loopback": False,
                "require_session_envelope": True,
                "session_secret": "s",
                "server_challenge": "c",
                "max_session_body_bytes": 1024,
            }
        }
    }
    client = TestClient(_build_mini_app(cfg_holder), client=("127.0.0.1", 50000))
    oversized = json.dumps({"pad": "x" * 2048})
    r_413 = client.post(
        "/v1/chat/completions",
        content=oversized,
        headers={"Content-Type": "application/json", "X-Forwarded-For": "198.51.100.19"},
    )
    assert r_413.status_code == 413
    assert "gateway_guard_body_too_large" in r_413.text

