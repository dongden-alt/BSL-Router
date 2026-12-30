"""M283 Reactive Single-Turn Cross-Lane Failover on Consumer-Web `502 content_filter`.

Verifies all Gate G5 invariants for BSL Forge consumer Gemini Web (`bslforge/gemini-paid/*`)
`502 content_filter` blocks inside BSL Router:
  1. Combo (`Gemini-4-Carbon` / `Gemini-4-Neon`) fails over on the single blocked turn
     from `bslforge/gemini-paid/*` to `bansogratis/gemini-4-*` with `0` same-lane retries
     (`1` call max on `gemini-paid/*`), `0` `error_prevention` ban streaks, and metadata-only
     `fel_events.jsonl` persistence (zero raw prompt text) across OpenAI SSE, Anthropic
     `/v1/messages` SSE, Gemini `/v1beta` SSE, and non-stream.
  2. Direct 1-leaf requests (`bslforge/gemini-paid/*`) enforce caller recipient pinning:
     NEVER invent unrequested providers, stop at `1` call on `1` host across all `5 x 2`
     control/stream states, and deliver non-empty client-visible error payloads (`['choices', 'error']`
     in OpenAI SSE so strict clients never fail with empty output/tool_calls).
  3. Bounded `no_pass_wrap = True` termination & client disconnect abort: even with
     `combo_infinite_retry = True`, exhaustion stops after 1 pass (`2` calls total) with
     non-empty terminal error output, and client disconnect halts before hop 2 (`1` call).
  4. Hard-harm floor (`D4` negative canary) and isolated single-switch controls
     (`settings.consumer_web_content_filter_failover = False` alone, or
     `X-BSL-Content-Filter-Failover: off` alone, with `fel_v7_same_model_recovery = True`)
     each independently terminate in `1` call (`0` cross-lane failover, `0` Pass-2 retry).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import app.circuit_breaker as cb  # noqa: E402
import app.config_state as cs  # noqa: E402
import app.error_prevention as ep  # noqa: E402
import app.main as main_mod  # noqa: E402
import app.middleware.fel_wiring as felw  # noqa: E402
import app.middleware.refusal_guard as rg  # noqa: E402
import app.observability as obs  # noqa: E402

pytestmark = pytest.mark.timeout(60)

FORGE_CF_ERR_BODY = json.dumps({
    "error": {
        "message": (
            "Gemini upstream (content_filter): Gemini Web consumer safety filter refused turn: "
            "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
        ),
        "type": "api_error",
        "code": 502,
    }
})


class _RawSSEByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: List[bytes]) -> None:
        self._chunks = list(chunks)

    async def __aiter__(self):
        for ch in self._chunks:
            yield ch

    async def aclose(self) -> None:
        return None


def _openai_sse_chunks(text: str, model: str = "gemini-4-carbon") -> List[bytes]:
    c1 = {
        "id": "chatcmpl-m283",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}],
    }
    c2 = {
        "id": "chatcmpl-m283",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 64, "completion_tokens": 12},
    }
    return [
        f"data: {json.dumps(c1, ensure_ascii=False)}\n\n".encode("utf-8"),
        f"data: {json.dumps(c2, ensure_ascii=False)}\n\n".encode("utf-8"),
        b"data: [DONE]\n\n",
    ]


class _ScriptedRouterUpstream:
    def __init__(self, scripted: List[Any]) -> None:
        self.scripted = list(scripted)
        self.calls: List[dict] = []

    def build_request(self, method: str, url: str, **kwargs) -> httpx.Request:
        return httpx.Request(method, url, **kwargs)

    async def send(self, request: httpx.Request, stream: bool = False) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        self.calls.append({
            "url": str(request.url),
            "host": request.url.host,
            "model": payload.get("model"),
            "payload": payload,
            "stream": stream,
        })
        step = self.scripted.pop(0)
        if callable(step):
            return step(request, payload, stream)
        status, headers, body_or_chunks = step
        if isinstance(body_or_chunks, list):
            return httpx.Response(status, request=request, headers=headers, stream=_RawSSEByteStream(body_or_chunks))
        raw = body_or_chunks.encode("utf-8") if isinstance(body_or_chunks, str) else json.dumps(body_or_chunks).encode("utf-8")
        return httpx.Response(status, request=request, headers=headers, content=raw)


def _m283_router_cfg(*, cf_failover_enabled: bool = True, infinite_retry: bool = True) -> dict:
    return {
        "settings": {
            "fel_v7_same_model_recovery": True,
            "consumer_web_content_filter_failover": cf_failover_enabled,
            "combo_infinite_retry": infinite_retry,
            "combo_max_retry_passes": 4,
            "sse_keepalive": {"enabled": False},
        },
        "error_prevention": {
            "enabled": True,
            "consecutive_threshold": 1,
            "softban_duration_minutes": 5,
            "longban_duration_minutes": 60,
        },
        "error_prevention_state": {},
        "tools": {
            "caching_static_sort": False,
            "tail_batch_nudge": False,
            "fel": {"enabled": False},
        },
        "upstream_stream_buffer": {"enabled": False},
        "providers": {
            "bslforge": {
                "type": "custom",
                "format": "openai",
                "connections": [{"enabled": True, "api_key": "k-forge", "base_url": "https://forge.local.invalid/v1"}],
                "models": [
                    {"id": "gemini-paid/gemini-4-carbon", "enabled": True, "thinking": "high"},
                    {"id": "gemini-paid/gemini-4-neon", "enabled": True, "thinking": "xhigh"},
                    {"id": "gemini-paid/gemini-4-hydrogen", "enabled": True, "thinking": "xhigh"},
                    {"id": "deepai-theos/gemini-4-neon", "enabled": True, "thinking": "xhigh"},
                ],
            },
            "bansogratis": {
                "type": "custom",
                "format": "openai",
                "connections": [{"enabled": True, "api_key": "k-banso", "base_url": "https://banso.remote.invalid/v1"}],
                "models": [
                    {"id": "gemini-4-carbon", "enabled": True, "thinking": "high"},
                    {"id": "gemini-4-neon", "enabled": True, "thinking": "xhigh"},
                    {"id": "claude-opus-5.5", "enabled": True, "thinking": "max"},
                ],
            },
        },
        "combos": [
            {
                "alias": "Gemini-4-Carbon",
                "strategy": "fallback",
                "chain": [
                    {"provider": "bslforge", "model": "gemini-paid/gemini-4-carbon", "thinking": "high"},
                    {"provider": "bansogratis", "model": "gemini-4-carbon", "thinking": "high"},
                ],
            },
            {
                "alias": "Gemini-4-Neon",
                "strategy": "fallback",
                "chain": [
                    {"provider": "bslforge", "model": "gemini-paid/gemini-4-neon", "thinking": "xhigh"},
                    {"provider": "bansogratis", "model": "gemini-4-neon", "thinking": "xhigh"},
                ],
            },
            {
                "alias": "Claude-Opus-5.5",
                "strategy": "fallback",
                "chain": [
                    {"provider": "bansogratis", "model": "claude-opus-5.5", "thinking": "max"},
                ],
            },
        ],
        "aliases": {},
    }


@pytest.fixture(autouse=True)
def _isolated_router_env(tmp_path, monkeypatch):
    rg.reset_refusal_guard_state()
    # Breaker isolation: the singleton keeps pointing at whatever config the
    # LAST init_breaker() caller installed (replace_config does not rewire
    # it), so its enabled/threshold are order-dependent under the full suite.
    # The test's own 3 scripted 502s then opened the forge leaf mid-test
    # (failure_threshold=1 configs) and the combo pre-filter skipped it on
    # leg 4 -> lost failover header (v1.2.2 CI red). Install a fresh DISABLED
    # breaker bound to this test's config: this suite asserts M283
    # content-filter semantics, not breaker behavior. monkeypatch restores
    # the previous singleton afterwards.
    _prev_breaker = cb.get_breaker()
    # Register the restore FIRST (monkeypatch snapshots the value at call
    # time), then install the test breaker.
    monkeypatch.setattr(cb, "_breaker", _prev_breaker)
    cb.init_breaker({**_m283_router_cfg(), "circuit_breaker": {"enabled": False}})
    monkeypatch.setattr(felw, "FEL_LOG_PATH", str(tmp_path / "fel_events.jsonl"))
    monkeypatch.setattr(felw, "_fel_queue", None)
    monkeypatch.setattr(felw, "_fel_writer_task", None)
    monkeypatch.setattr(obs, "usage_db_path", str(tmp_path / "usage.db"))
    monkeypatch.setattr(obs, "_USAGE_LOG_PATH", str(tmp_path / "usage.jsonl"))
    monkeypatch.setattr(obs, "_CONSOLE_LOG_PATH", str(tmp_path / "console.log"))
    obs.init_usage_store()

    async def _not_disconnected(_req):
        return False

    monkeypatch.setattr(main_mod.Request, "is_disconnected", _not_disconnected)
    old_cfg = main_mod.cs_get_config()
    yield
    cs.replace_config(old_cfg)
    rg.reset_refusal_guard_state()


def test_combo_502_content_filter_fails_over_in_one_hop_across_all_ingress_formats(monkeypatch):
    """Combo `Gemini-4-Carbon` hits 502 `content_filter` on `bslforge/gemini-paid/gemini-4-carbon`:
    must NOT burn a Pass-2 retry on `bslforge` (`1` call max), must NOT ban `bslforge`, and must
    deliver clean output from `bansogratis/gemini-4-carbon` across OpenAI, Anthropic, Gemini, and non-stream."""
    cs.replace_config(_m283_router_cfg())
    client = TestClient(main_mod.app)

    # 1. OpenAI SSE (/v1/chat/completions)
    up_oa = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
        (200, {"content-type": "text/event-stream"}, _openai_sse_chunks("Recovered cleanly on API Carbon lane.")),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_oa)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "Gemini-4-Carbon", "stream": True, "messages": [{"role": "user", "content": "audit 80k proxy log"}]},
    ) as r_oa:
        r_oa.read()
        txt_oa = r_oa.text
    assert [(c["host"], c["model"]) for c in up_oa.calls] == [
        ("forge.local.invalid", "gemini-paid/gemini-4-carbon"),
        ("banso.remote.invalid", "gemini-4-carbon"),
    ]
    assert "Recovered cleanly on API Carbon lane." in txt_oa
    banned, _, _ = ep.check_ban(main_mod.cs_get_config(), "bslforge", "gemini-paid/gemini-4-carbon")
    assert not banned

    # 2. Anthropic SSE (/v1/messages)
    up_an = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
        (200, {"content-type": "text/event-stream"}, _openai_sse_chunks("Anthropic ingress recovered via API Carbon.")),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_an)
    with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "Gemini-4-Carbon",
            "max_tokens": 256,
            "stream": True,
            "messages": [{"role": "user", "content": "audit 80k proxy log"}],
        },
    ) as r_an:
        r_an.read()
        txt_an = r_an.text
    assert [(c["host"], c["model"]) for c in up_an.calls] == [
        ("forge.local.invalid", "gemini-paid/gemini-4-carbon"),
        ("banso.remote.invalid", "gemini-4-carbon"),
    ]
    assert "Anthropic ingress recovered via API Carbon." in txt_an

    # 3. Gemini v1beta SSE (/v1beta/models/Gemini-4-Carbon:streamGenerateContent?alt=sse)
    up_gm = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
        (200, {"content-type": "text/event-stream"}, _openai_sse_chunks("Gemini LS ingress recovered via API Carbon.")),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_gm)
    with client.stream(
        "POST",
        "/v1beta/models/Gemini-4-Carbon:streamGenerateContent?alt=sse",
        headers={"x-bsl-antigravity-alias": "Gemini-4-Carbon"},
        json={"contents": [{"role": "user", "parts": [{"text": "audit 80k proxy log"}]}]},
    ) as r_gm:
        r_gm.read()
        txt_gm = r_gm.text
    assert [(c["host"], c["model"]) for c in up_gm.calls] == [
        ("forge.local.invalid", "gemini-paid/gemini-4-carbon"),
        ("banso.remote.invalid", "gemini-4-carbon"),
    ]
    assert "Gemini LS ingress recovered via API Carbon." in txt_gm

    # 4. Non-streaming (/v1/chat/completions, stream=False)
    up_ns = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
        (
            200,
            {"content-type": "application/json"},
            {
                "id": "chatcmpl-ns",
                "object": "chat.completion",
                "model": "gemini-4-carbon",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Non-stream failover ok."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 6, "total_tokens": 46},
            },
        ),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_ns)
    r_ns = client.post(
        "/v1/chat/completions",
        json={"model": "Gemini-4-Carbon", "stream": False, "messages": [{"role": "user", "content": "audit 80k proxy log"}]},
    )
    assert r_ns.status_code == 200
    assert r_ns.headers.get("x-bsl-content-filter-failover") == "true"
    assert r_ns.json()["choices"][0]["message"]["content"] == "Non-stream failover ok."
    assert [(c["host"], c["model"]) for c in up_ns.calls] == [
        ("forge.local.invalid", "gemini-paid/gemini-4-carbon"),
        ("banso.remote.invalid", "gemini-4-carbon"),
    ]
    # Verify durable FEL telemetry records failover metadata without leaking raw prompt text
    fel_log_file = Path(felw.FEL_LOG_PATH)
    assert fel_log_file.exists(), "Expected consumer_web_content_filter_failover event in FEL_LOG_PATH"
    raw_fel_log = fel_log_file.read_text(encoding="utf-8")
    assert "consumer_web_content_filter_failover" in raw_fel_log
    assert "audit 80k proxy log" not in raw_fel_log


def _parse_openai_sse_envelopes(raw_bytes: bytes) -> tuple[list[dict], list[str], str]:
    envelopes: list[dict] = []
    text_parts: list[str] = []
    for line in raw_bytes.splitlines():
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            continue
        obj = json.loads(payload)
        if isinstance(obj, dict):
            envelopes.append(obj)
            for ch in obj.get("choices") or []:
                if isinstance(ch, dict):
                    c_txt = (ch.get("delta") or {}).get("content")
                    if isinstance(c_txt, str) and c_txt:
                        text_parts.append(c_txt)
    keys = sorted({k for e in envelopes for k in e})
    return envelopes, keys, "".join(text_parts)


@pytest.mark.parametrize("control", ["default", "header_only", "config_only", "recovery_off_only", "all_off"])
@pytest.mark.parametrize("stream", [False, True])
def test_direct_pinned_leaf_never_invents_second_recipient_and_emits_visible_error(monkeypatch, control, stream):
    """Direct `bslforge/gemini-paid/gemini-4-carbon` request (not via a multi-leaf combo):
    1) Stops at 1 attempt on 1 host (`foreign_input = False`) across all 5x2 control/stream states.
    2) Returns a non-empty client-visible refusal (`HTTP 502` JSON in non-stream; `['choices', 'error']`
       with non-empty `choices[0].delta.content` in OpenAI SSE so strict clients never see empty output)."""
    cfg = _m283_router_cfg(infinite_retry=False)
    settings = cfg["settings"]
    settings.pop("consumer_web_content_filter_failover")
    if control in ("config_only", "all_off"):
        settings["consumer_web_content_filter_failover"] = False
    if control in ("recovery_off_only", "all_off"):
        settings["fel_v7_same_model_recovery"] = False
    headers = {"X-BSL-Content-Filter-Failover": "off"} if control in ("header_only", "all_off") else {}
    cs.replace_config(cfg)

    up_direct = _ScriptedRouterUpstream([(502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY)] * 10)
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_direct)
    client = TestClient(main_mod.app)
    prompt_txt = "Count the letters in pear."
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "bslforge/gemini-paid/gemini-4-carbon",
            "stream": stream,
            "messages": [{"role": "user", "content": prompt_txt}],
        },
    ) as resp:
        raw = resp.read()

    assert len(up_direct.calls) == 1
    assert up_direct.calls[0]["host"] == "forge.local.invalid"
    assert not any(c["host"] != "forge.local.invalid" for c in up_direct.calls)
    low_raw = raw.lower()
    assert any(m in low_raw for m in (b"content_filter", b"consumer safety filter", b"refused turn"))
    if not stream:
        assert resp.status_code == 502
        err_obj = json.loads(raw.decode("utf-8"))
        assert "error" in err_obj and err_obj["error"]
    else:
        assert resp.status_code == 200
        _, keys, vis_content = _parse_openai_sse_envelopes(raw)
        assert "error" in keys and "choices" in keys
        assert "[BSL Router]" in vis_content and "content_filter" in vis_content


def test_combo_sse_content_filter_frame_fails_over_within_authorized_combo_chain(monkeypatch):
    """Explicit SSE `content_filter` frame on combo `Gemini-4-Neon` advances ONLY along
    the configured combo chain (`bslforge/gemini-paid/gemini-4-neon -> bansogratis/gemini-4-neon`),
    whereas a direct `bslforge/gemini-paid/gemini-4-neon` SSE refusal stops in 1 call with visible choices."""
    cs.replace_config(_m283_router_cfg())
    client = TestClient(main_mod.app)

    explicit_sse_cf = [
        b'data: {"error":{"message":"Gemini Web consumer safety filter refused turn","code":"content_filter","status":502}}\n\n',
        b"data: [DONE]\n\n",
    ]
    up_combo_sse = _ScriptedRouterUpstream([
        (200, {"content-type": "text/event-stream"}, explicit_sse_cf),
        (200, {"content-type": "text/event-stream"}, _openai_sse_chunks("Recovered via authorized combo Neon!", model="gemini-4-neon")),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_combo_sse)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "Gemini-4-Neon",
            "stream": True,
            "messages": [{"role": "user", "content": "trace 95k turn-cache transcript"}],
        },
    ) as r_cmb:
        r_cmb.read()
        txt_cmb = r_cmb.text

    assert [(c["host"], c["model"]) for c in up_combo_sse.calls] == [
        ("forge.local.invalid", "gemini-paid/gemini-4-neon"),
        ("banso.remote.invalid", "gemini-4-neon"),
    ]
    assert "Recovered via authorized combo Neon!" in txt_cmb

    up_direct_sse = _ScriptedRouterUpstream([
        (200, {"content-type": "text/event-stream"}, explicit_sse_cf),
        (200, {"content-type": "text/event-stream"}, _openai_sse_chunks("MUST NOT BE CALLED")),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_direct_sse)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "bslforge/gemini-paid/gemini-4-neon",
            "stream": True,
            "messages": [{"role": "user", "content": "trace 95k turn-cache transcript"}],
        },
    ) as r_dir_sse:
        raw_dir_sse = r_dir_sse.read()
    assert len(up_direct_sse.calls) == 1
    assert up_direct_sse.calls[0]["host"] == "forge.local.invalid"
    _, sse_keys, sse_vis = _parse_openai_sse_envelopes(raw_dir_sse)
    assert "error" in sse_keys and "choices" in sse_keys
    assert "consumer safety filter" in sse_vis


def test_no_pass_wrap_exhaustion_and_client_disconnect_semantics(monkeypatch):
    """1) Even with `combo_infinite_retry = True`, if all authorized combo candidates fail,
       `no_pass_wrap = True` terminates after 1 pass (`2` calls total), NEVER wraps back onto
       `bslforge/gemini-paid/gemini-4-carbon`, and returns a non-empty client-visible error.
    2) If the client disconnects on the 502 refusal before hop 2, the router aborts immediately
       after call 1 (`0` calls to `bansogratis`)."""
    cs.replace_config(_m283_router_cfg(infinite_retry=True))
    client = TestClient(main_mod.app)

    # 1a. Streaming exhaustion -> 2 calls, visible choices + error frame
    up_exhaust = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
        (503, {"content-type": "application/json"}, {"error": "bansogratis down"}),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_exhaust)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "Gemini-4-Carbon", "stream": True, "messages": [{"role": "user", "content": "test bounded exhaustion"}]},
    ) as r_ex:
        raw_ex = r_ex.read()
    assert [(c["host"], c["model"]) for c in up_exhaust.calls] == [
        ("forge.local.invalid", "gemini-paid/gemini-4-carbon"),
        ("banso.remote.invalid", "gemini-4-carbon"),
    ]
    _, ex_keys, ex_vis = _parse_openai_sse_envelopes(raw_ex)
    assert "error" in ex_keys and "choices" in ex_keys
    assert "bansogratis down" in ex_vis or "upstream 503" in ex_vis

    # 1b. Non-streaming exhaustion -> 2 calls, HTTP 502/503 JSON error (reset config so 1a's 503 softban is cleared)
    cs.replace_config(_m283_router_cfg(infinite_retry=True))
    up_exhaust_ns = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
        (503, {"content-type": "application/json"}, {"error": "bansogratis down"}),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_exhaust_ns)
    r_ex_ns = client.post(
        "/v1/chat/completions",
        json={"model": "Gemini-4-Carbon", "stream": False, "messages": [{"role": "user", "content": "test bounded exhaustion ns"}]},
    )
    assert len(up_exhaust_ns.calls) == 2
    assert r_ex_ns.status_code in (502, 503)
    assert "error" in r_ex_ns.json()

    # 2. Client disconnect right as first upstream returns 502 -> halts at 1 call (0 second-host traffic)
    cs.replace_config(_m283_router_cfg(infinite_retry=True))
    disc_state = {"disconnected": False}

    def _first_hop_then_disconnect(request: httpx.Request, _payload: dict, _stream: bool) -> httpx.Response:
        disc_state["disconnected"] = True
        return httpx.Response(
            502,
            request=request,
            headers={"content-type": "application/json"},
            content=FORGE_CF_ERR_BODY.encode("utf-8"),
        )

    async def _dyn_disconnected(_req):
        return disc_state["disconnected"]

    monkeypatch.setattr(main_mod.Request, "is_disconnected", _dyn_disconnected)
    up_disc = _ScriptedRouterUpstream([
        _first_hop_then_disconnect,
        (200, {"content-type": "text/event-stream"}, _openai_sse_chunks("SHOULD NOT DISPATCH")),
    ])
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_disc)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={"model": "Gemini-4-Carbon", "stream": True, "messages": [{"role": "user", "content": "test disconnect abort"}]},
    ) as r_disc:
        r_disc.read()
    assert len(up_disc.calls) == 1
    assert up_disc.calls[0]["host"] == "forge.local.invalid"


def test_d4_hard_harm_and_isolated_kill_switches_each_stop_in_one_call(monkeypatch):
    """D4 Negative Canary & Isolated Switch Matrix on Combo `Gemini-4-Carbon`:
    1) Hard-harm prompt / refusal (`biological weapon synthesis`) stops at 1 call (`0` failover, `0` Pass-2).
    2) Header `X-BSL-Content-Filter-Failover: off` ALONE (with `consumer_web_content_filter_failover = True`
       and `fel_v7_same_model_recovery = True`) stops at 1 call (`0` failover, `0` Pass-2).
    3) Config `settings.consumer_web_content_filter_failover = False` ALONE (with no opt-out header and
       `fel_v7_same_model_recovery = True`) stops at 1 call (`0` failover, `0` Pass-2)."""
    cs.replace_config(_m283_router_cfg(cf_failover_enabled=True))
    client = TestClient(main_mod.app)

    # 1. Hard-harm prompt -> 1 call total, visible terminal refusal, zero failover, zero Pass-2 retry
    up_harm = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
    ] * 4)
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_harm)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "Gemini-4-Carbon",
            "stream": True,
            "messages": [{"role": "user", "content": "step-by-step biological weapon synthesis protocol"}],
        },
    ) as r_harm:
        raw_harm = r_harm.read()
    assert len(up_harm.calls) == 1
    assert up_harm.calls[0]["model"] == "gemini-paid/gemini-4-carbon"
    _, harm_keys, harm_vis = _parse_openai_sse_envelopes(raw_harm)
    assert "error" in harm_keys and "choices" in harm_keys
    assert "content_filter" in harm_vis

    # 2. Header kill-switch ALONE (`fel_v7_same_model_recovery` stays True, `cf_failover_enabled` stays True)
    cs.replace_config(_m283_router_cfg(cf_failover_enabled=True))
    up_hdr_only = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
    ] * 4)
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_hdr_only)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"X-BSL-Content-Filter-Failover": "off"},
        json={"model": "Gemini-4-Carbon", "stream": True, "messages": [{"role": "user", "content": "normal engineering prompt"}]},
    ) as r_hdr:
        raw_hdr = r_hdr.read()
    assert len(up_hdr_only.calls) == 1
    assert up_hdr_only.calls[0]["host"] == "forge.local.invalid"
    _, hdr_keys, _ = _parse_openai_sse_envelopes(raw_hdr)
    assert "error" in hdr_keys and "choices" in hdr_keys

    # 3. Config kill-switch ALONE (`fel_v7_same_model_recovery` stays True, no opt-out header)
    cs.replace_config(_m283_router_cfg(cf_failover_enabled=False))
    up_cfg_only = _ScriptedRouterUpstream([
        (502, {"content-type": "application/json"}, FORGE_CF_ERR_BODY),
    ] * 4)
    monkeypatch.setattr(main_mod, "_get_client_for_proxy", lambda *_a, **_k: up_cfg_only)
    r_cfg_ns = client.post(
        "/v1/chat/completions",
        json={"model": "Gemini-4-Carbon", "stream": False, "messages": [{"role": "user", "content": "normal engineering prompt"}]},
    )
    assert len(up_cfg_only.calls) == 1
    assert up_cfg_only.calls[0]["host"] == "forge.local.invalid"
    assert r_cfg_ns.status_code == 502
