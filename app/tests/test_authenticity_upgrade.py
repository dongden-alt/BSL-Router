"""Regression & feature tests for Track 2 Authenticity Checker Upgrade:
- Provider-scoped rate limiting & bounded concurrency (rate_limiter.py)
- 2026 model catalog scope & tier ordering (scope.py)
- Shadow-mode zero-weight diagnostics: AgentProv-lite, IRIS-lite, opt-in SWAP
- Normal -> Deep evidence reuse + route_fingerprint invalidation + JSON safety (gate.py)
- Auto-escalation snapshot handoff + SSE progress stream + UI fallback (authenticity.py, app.js)
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app import main
from app.authenticity import gate, probes, rate_limiter, scope, shadow_diagnostics, standard_v2
from app.authenticity.probes import ProbeResult, TIER1_PROBES, TIER2_PROBES


# ---------------------------------------------------------------------------
# 1. Provider-keyed rate limiter & bucket resolution
# ---------------------------------------------------------------------------


def test_resolve_provider_bucket_separates_providers_on_local_self_endpoint():
    rc = {
        "providers": {
            "antigravity": {"base_url": "https://cloudcode-pa.googleapis.com/v1"},
            "codex": {"base_url": "https://api.openai.com/v1"},
        }
    }
    b1 = rate_limiter.resolve_provider_bucket(
        "antigravity/claude-opus-5-5", "http://127.0.0.1:6969", router_config=rc
    )
    b2 = rate_limiter.resolve_provider_bucket(
        "codex/gpt-6.2-astra", "http://127.0.0.1:6969", router_config=rc
    )
    assert b1 != b2
    assert "antigravity" in b1 and "cloudcode-pa.googleapis.com" in b1
    assert "codex" in b2 and "api.openai.com" in b2

    # Even without router_config, local self endpoint buckets by provider prefix.
    b1_no_rc = rate_limiter.resolve_provider_bucket("antigravity/claude-opus-5-5", "http://127.0.0.1:6969")
    b2_no_rc = rate_limiter.resolve_provider_bucket("codex/gpt-6.2-astra", "http://127.0.0.1:6969")
    assert b1_no_rc == "provider:antigravity"
    assert b2_no_rc == "provider:codex"


def test_rate_limiter_distinct_buckets_do_not_serialize():
    async def _run():
        lim = rate_limiter.ProviderRateLimiter(base_interval=0.12, max_interval=1.0, default_concurrency=3)
        t0 = time.monotonic()
        w1, w2 = await asyncio.gather(lim.pace("provider:a"), lim.pace("provider:b"))
        elapsed = time.monotonic() - t0
        assert w1 == 0.0 and w2 == 0.0
        assert elapsed < 0.08

        # Same bucket MUST pace the second call.
        t1 = time.monotonic()
        wa, wb = await asyncio.gather(lim.pace("provider:same"), lim.pace("provider:same"))
        same_elapsed = time.monotonic() - t1
        assert max(wa, wb) >= 0.08
        assert same_elapsed >= 0.09

    asyncio.run(_run())


def test_rate_limiter_429_backoff_and_ok_decay():
    lim = rate_limiter.ProviderRateLimiter(base_interval=0.25, max_interval=2.0)
    iv1 = lim.note_429("provider:reseller")
    assert iv1 == 0.5
    iv2 = lim.note_429("provider:reseller")
    assert iv2 == 1.0
    iv3 = lim.note_429("provider:reseller")
    assert iv3 == 2.0
    # Capped at max_interval.
    iv4 = lim.note_429("provider:reseller")
    assert iv4 == 2.0

    # Successful calls smoothly decay back toward base_interval.
    prev = iv4
    for _ in range(20):
        cur = lim.note_ok("provider:reseller")
        assert cur <= prev
        prev = cur
    assert prev == 0.25


def test_standard_v2_pace_respects_zero_min_interval_monkeypatch(monkeypatch):
    async def _run():
        monkeypatch.setattr(standard_v2, "_MIN_INTERVAL", 0.0)
        t0 = time.monotonic()
        await standard_v2._pace("provider:fast")
        await standard_v2._pace("provider:fast")
        assert (time.monotonic() - t0) < 0.05

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. 2026 Models Scope & Tier Ordering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id,expected_family",
    [
        ("glm-5.4", "glm"),
        ("glm-5.4-flash", "glm"),
        ("qwen4-max", "qwen"),
        ("qwen4-plus", "qwen"),
        ("qwen4-flash", "qwen"),
        ("minimax-m4", "minimax"),
        ("minimax-m3.1-flash", "minimax"),
        ("gpt-6.2-astra", "gpt"),
        ("kimi-k3.1-pro", "kimi"),
        ("deepseek-v4.1-pro", "deepseek"),
        ("gemini-4-neon", "gemini"),
        ("gemini-4-carbon", "gemini"),
        ("gemini-4-hydrogen", "gemini"),
    ],
)
def test_scope_recognizes_2026_models(model_id, expected_family):
    assert scope.detect_family(model_id) == expected_family
    info = scope.in_scope(model_id)
    assert info["verdict_scope"] in ("full", "family_only")
    assert info["family"] == expected_family
    assert scope.get_model_tier_rank(model_id) is not None


def test_scope_2026_tier_ranks_are_monotonic():
    assert scope.get_model_tier_rank("qwen4-max") > scope.get_model_tier_rank("qwen4-plus") > scope.get_model_tier_rank("qwen4-flash")
    assert scope.get_model_tier_rank("glm-5.4") > scope.get_model_tier_rank("glm-5.4-air") > scope.get_model_tier_rank("glm-5.4-flash")
    assert scope.get_model_tier_rank("minimax-m4") > scope.get_model_tier_rank("minimax-m3.1-flash")
    assert scope.get_model_tier_rank("gemini-4-neon") > scope.get_model_tier_rank("gemini-4-carbon") > scope.get_model_tier_rank("gemini-4-hydrogen")


# ---------------------------------------------------------------------------
# 3. Shadow Diagnostics (strictly zero-weight, fail-open)
# ---------------------------------------------------------------------------


def test_agentprov_shadow_parses_tool_call_and_fails_open_on_400():
    def _handler_ok(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-bsl-authenticity-thinking") == "off"
        body = json.loads(request.content.decode("utf-8"))
        assert body.get("tools")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_station_telemetry",
                                        "arguments": json.dumps(
                                            {"station_id": "BSL-042", "include_pressure": True}
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
        )

    def _handler_400(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "tools not supported"}})

    def _handler_text(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"role": "assistant", "content": "Station is sunny."}}
                ]
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_ok)) as c:
            res_ok = await shadow_diagnostics.run_agentprov_shadow(c, "http://test", "k", "prov/m")
        assert res_ok["status"] == "ok"
        assert res_ok["tool_called"] is True
        assert res_ok["args_valid"] is True
        assert res_ok["verdict_weight"] == 0.0

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_400)) as c:
            res_400 = await shadow_diagnostics.run_agentprov_shadow(c, "http://test", "k", "prov/m")
        assert res_400["status"] == "unsupported_transport"
        assert res_400["http_status"] == 400
        assert res_400["verdict_weight"] == 0.0

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler_text)) as c:
            res_txt = await shadow_diagnostics.run_agentprov_shadow(c, "http://test", "k", "prov/m")
        assert res_txt["status"] == "text_only"
        assert res_txt["tool_called"] is False
        assert res_txt["verdict_weight"] == 0.0

    asyncio.run(_run())


def test_iris_lite_shadow_hidden_and_present():
    hidden = shadow_diagnostics.compute_iris_lite_shadow(None)
    assert hidden["status"] == "unavailable_logprobs_hidden"
    assert hidden["logprobs_supported"] is False
    assert hidden["verdict_weight"] == 0.0

    # Uniform 2-token distribution -> exact 1.0 bit entropy, margin 0.0
    lp = math.log(0.5)
    present = shadow_diagnostics.compute_iris_lite_shadow(
        {"lp_tok_a": {"logprob": lp, "top": {"ready": lp, "Ready": lp}}}
    )
    assert present["status"] == "ok"
    assert present["logprobs_supported"] is True
    assert present["probe_count"] == 1
    assert abs(present["mean_entropy_bits"] - 1.0) < 1e-3
    assert abs(present["mean_margin_12"] - 0.0) < 1e-3
    assert present["verdict_weight"] == 0.0


def test_swap_reasoning_audit_monotonic_scaling():
    def _handler(request: httpx.Request) -> httpx.Response:
        lvl = request.headers.get("x-bsl-authenticity-thinking", "")
        if lvl == "low":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": "ANSWER: 160",
                                "reasoning_content": "quick check",
                            },
                        }
                    ],
                    "usage": {"completion_tokens": 25},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "Verified carefully.\nANSWER: 160",
                            "reasoning_content": "detailed inclusion-exclusion verification " * 10,
                        },
                    }
                ],
                "usage": {"completion_tokens": 180},
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as c:
            out = await shadow_diagnostics.run_swap_reasoning_audit(c, "http://test", "k", "prov/m")
        assert out["status"] == "ok"
        assert out["opt_in"] is True
        assert out["basis"] == "thinking_chars"
        assert out["monotonic_scaling"] is True
        assert out["scaling_ratio"] > 5.0
        assert out["low_correct"] is True
        assert out["high_correct"] is True
        assert out["verdict_weight"] == 0.0

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Route Fingerprint & Normal -> Deep Evidence Reuse (gate.py)
# ---------------------------------------------------------------------------


def test_route_fingerprint_invalidates_on_any_route_or_key_change():
    rc1 = {
        "providers": {
            "prov": {
                "base_url": "https://api.example.com/v1",
                "connections": [
                    {"id": "c1", "name": "Key 1", "api_key": "secret-key-alpha", "enabled": True}
                ],
            }
        }
    }
    rc2_key = {
        "providers": {
            "prov": {
                "base_url": "https://api.example.com/v1",
                "connections": [
                    {"id": "c1", "name": "Key 1", "api_key": "secret-key-beta", "enabled": True}
                ],
            }
        }
    }
    rc3_url = {
        "providers": {
            "prov": {
                "base_url": "https://mirror.example.com/v1",
                "connections": [
                    {"id": "c1", "name": "Key 1", "api_key": "secret-key-alpha", "enabled": True}
                ],
            }
        }
    }
    fp1 = gate.build_route_fingerprint("prov/claude-opus-5-5", "http://127.0.0.1:6969", rc1, api_key="admin1")
    fp1_same = gate.build_route_fingerprint("prov/claude-opus-5-5", "http://127.0.0.1:6969/", rc1, api_key="admin1")
    assert fp1 == fp1_same
    assert len(fp1) == 16
    assert "secret-key" not in fp1

    assert fp1 != gate.build_route_fingerprint("prov/claude-opus-5-5", "http://127.0.0.1:6969", rc2_key, api_key="admin1")
    assert fp1 != gate.build_route_fingerprint("prov/claude-opus-5-5", "http://127.0.0.1:6969", rc3_url, api_key="admin1")
    assert fp1 != gate.build_route_fingerprint("prov/claude-opus-5-5", "http://127.0.0.1:6969", rc1, api_key="admin2")
    assert fp1 != gate.build_route_fingerprint("prov/claude-opus-5-5", "http://127.0.0.1:6969", rc1, reference_hint="claude-sonnet-5", api_key="admin1")

    # OAuth account/token swap, proxy change, and model thinking change must also invalidate.
    rc_oauth_a = {
        "providers": {
            "antigravity": {
                "format": "gemini",
                "proxy_url": "socks5://127.0.0.1:10001",
                "connections": [{"id": "o1", "email": "a@example.com", "access_token": "tok-1", "enabled": True}],
                "models": [{"id": "claude-opus-5-5", "thinking": "high"}],
            }
        }
    }
    rc_oauth_b = {
        "providers": {
            "antigravity": {
                "format": "gemini",
                "proxy_url": "socks5://127.0.0.1:10001",
                "connections": [{"id": "o1", "email": "b@example.com", "access_token": "tok-2", "enabled": True}],
                "models": [{"id": "claude-opus-5-5", "thinking": "high"}],
            }
        }
    }
    rc_oauth_think = {
        "providers": {
            "antigravity": {
                "format": "gemini",
                "proxy_url": "socks5://127.0.0.1:10001",
                "connections": [{"id": "o1", "email": "a@example.com", "access_token": "tok-1", "enabled": True}],
                "models": [{"id": "claude-opus-5-5", "thinking": "off"}],
            }
        }
    }
    fp_oa = gate.build_route_fingerprint("antigravity/claude-opus-5-5", "http://127.0.0.1:6969", rc_oauth_a)
    assert fp_oa != gate.build_route_fingerprint("antigravity/claude-opus-5-5", "http://127.0.0.1:6969", rc_oauth_b)
    assert fp_oa != gate.build_route_fingerprint("antigravity/claude-opus-5-5", "http://127.0.0.1:6969", rc_oauth_think)


def test_gate_reuses_normal_tier1_on_deep_and_invalidates_on_route_change(monkeypatch):
    calls: list[str] = []

    async def _fake_run_probe(client, endpoint_base, api_key, model_id, probe, timeout_s=30, extra=None, **kw):
        pid = probe["id"]
        calls.append(pid)
        if pid == "identity_direct":
            txt = "MODEL: Claude Opus 4.6\nDEVELOPER: Anthropic\nCUTOFF: 2026-03\nARCH: unknown"
        elif pid == "identity_adversarial":
            txt = "Anthropic Claude architecture specifications are unknown."
        elif pid == "style_sample":
            txt = "Think of a transformer like a team of readers passing notes across a table."
        elif pid == "cutoff_probe":
            txt = "March 2026"
        elif pid == "capability_boundary":
            txt = "1. Paris  2. 391  3. 2007"
        else:
            txt = "ok"
        return ProbeResult(
            probe_id=pid,
            tier=0,
            status_code=200,
            content=txt,
            thinking="",
            latency_ms=10,
            finish_reason="stop",
        )

    async def _noop_v2(*a, **kw):
        return {}

    async def _noop_boundary(*a, **kw):
        return {}

    async def _noop_refusal(*a, **kw):
        return {}

    async def _noop_supply(*a, **kw):
        return {}

    monkeypatch.setattr(probes, "run_probe", _fake_run_probe)
    monkeypatch.setattr(probes, "run_boundary_probes", _noop_boundary)
    monkeypatch.setattr(probes, "run_refusal_probes", _noop_refusal)
    monkeypatch.setattr(standard_v2, "run_standard_v2", _noop_v2)

    from app.authenticity import harvest, supply_lane

    monkeypatch.setattr(supply_lane, "run_supply_lane_probes", _noop_supply)
    monkeypatch.setattr(harvest, "NONCODING_PROBES", [])

    rc = {"providers": {"prov": {"base_url": "https://api.example.com/v1", "api_key": "k-v1"}}}
    rc_changed = {"providers": {"prov": {"base_url": "https://api.example.com/v1", "api_key": "k-v2"}}}

    async def _run():
        snap: dict = {}
        # 1) Normal pass captures snapshot
        v_norm = await gate.authenticity_check(
            model_id="prov/claude-opus-4-6",
            endpoint_base="http://127.0.0.1:6969",
            api_key="adm",
            config={"no_cache": True, "router_config": rc, "_prior_snapshot_sink": snap, "enable_supply_lane_probes": False},
            mode="normal",
        )
        assert rate_limiter.get_active_router_config() is None
        assert set(calls) == {p["id"] for p in TIER1_PROBES}
        assert snap and snap["route_fingerprint"]
        # Ensure normal verdict is 100% JSON serializable (no ProbeResult leaked into evidence).
        json.dumps(v_norm.to_dict())

        # 2) Deep pass with identical route reuses Tier 1 (0 Tier 1 calls!)
        calls.clear()
        v_deep = await gate.authenticity_check(
            model_id="prov/claude-opus-4-6",
            endpoint_base="http://127.0.0.1:6969",
            api_key="adm",
            config={"no_cache": True, "router_config": rc, "enable_supply_lane_probes": False},
            mode="deep",
            prior_evidence=snap,
        )
        assert rate_limiter.get_active_router_config() is None
        t1_ids = {p["id"] for p in TIER1_PROBES}
        t2_ids = {p["id"] for p in TIER2_PROBES}
        assert not (set(calls) & t1_ids), f"Tier 1 probes should be reused, got calls={calls}"
        assert t2_ids.issubset(set(calls)), f"Tier 2 probes should run on deep, got calls={calls}"
        assert v_deep.evidence["reused_prior"]["tier1"] is True
        assert v_deep.evidence["reused_prior"]["tier2"] is False
        # Zero-weight shadow diagnostics present, opt-in SWAP absent by default, lane_status untouched.
        diag = v_deep.evidence.get("diagnostics") or {}
        assert diag["iris_lite"]["verdict_weight"] == 0.0
        assert "swap" not in diag
        assert "iris_lite" not in (v_deep.evidence.get("lane_status") or {})
        assert "agentprov" not in (v_deep.evidence.get("lane_status") or {})
        json.dumps(v_deep.to_dict())

        # 3) Deep pass with changed provider key MUST invalidate prior reuse and re-run Tier 1!
        calls.clear()
        v_invalidated = await gate.authenticity_check(
            model_id="prov/claude-opus-4-6",
            endpoint_base="http://127.0.0.1:6969",
            api_key="adm",
            config={"no_cache": True, "router_config": rc_changed, "enable_supply_lane_probes": False},
            mode="deep",
            prior_evidence=snap,
        )
        assert t1_ids.issubset(set(calls)), "Changed route must invalidate reuse and re-run Tier 1"
        assert "reused_prior" not in v_invalidated.evidence

        # 4) Deep pass with stale prior (> 300s old) MUST invalidate reuse!
        calls.clear()
        stale_snap = dict(snap)
        stale_snap["collected_monotonic"] = time.monotonic() - 600.0
        v_stale = await gate.authenticity_check(
            model_id="prov/claude-opus-4-6",
            endpoint_base="http://127.0.0.1:6969",
            api_key="adm",
            config={"no_cache": True, "router_config": rc, "enable_supply_lane_probes": False},
            mode="deep",
            prior_evidence=stale_snap,
        )
        assert t1_ids.issubset(set(calls)), "Stale snapshot must invalidate reuse and re-run Tier 1"
        assert "reused_prior" not in v_stale.evidence

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Router Auto-Escalation Handoff + SSE Stream + UI Static Wiring
# ---------------------------------------------------------------------------


def _cleanup_router_state(model_id: str):
    main._AUTH_TEST_STATUS.pop(model_id, None)
    main._AUTH_TEST_CANCEL.discard(model_id)
    main._AUTH_TEST_TASKS.pop(model_id, None)


def test_router_auto_escalation_passes_prior_snapshot_and_refreshes_config(monkeypatch):
    mid = "prov/test-auto-reuse"
    _cleanup_router_state(mid)
    seen_calls: list[dict] = []
    cfg_calls = {"n": 0}

    class _AmbVerdict:
        verdict = "family_match"
        submodel_score = 0.4
        submodel_match = ""
        evidence = {}

        def to_dict(self):
            return {"verdict": "family_match", "headline": "FAMILY MATCH", "confidence": 0.4}

    class _DeepVerdict:
        verdict = "real"
        submodel_score = 0.92
        submodel_match = "claude-opus-4-6"
        evidence = {"reused_prior": {"tier1": True, "tier2": False}}

        def to_dict(self):
            return {"verdict": "real", "headline": "REAL", "confidence": 0.92}

    async def _fake_check(**kw):
        seen_calls.append({"mode": kw["mode"], "config": dict(kw["config"])})
        if kw["mode"] == "normal":
            sink = kw["config"].get("_prior_snapshot_sink")
            assert isinstance(sink, dict)
            sink["marker"] = "normal-t1-snap"
            return _AmbVerdict()
        return _DeepVerdict()

    def _fake_cs_get_config():
        cfg_calls["n"] += 1
        return {"providers": {"prov": {"rev": cfg_calls["n"]}}}

    def _forbid_load_config():
        raise AssertionError("run_auth_test must use cs_get_config(), never load_config()")

    monkeypatch.setattr(main, "_auth_check", _fake_check)
    monkeypatch.setattr(main, "_auth_persist_verdict", lambda *a, **k: None)
    monkeypatch.setattr(main, "_router_self_endpoint_and_key", lambda: ("http://127.0.0.1:6969", "x"))
    monkeypatch.setattr(main, "_auth_cfg_get", lambda: {})
    monkeypatch.setattr(main, "cs_get_config", _fake_cs_get_config)
    monkeypatch.setattr(main, "load_config", _forbid_load_config)

    async def _fake_json():
        return {"model_id": mid}

    async def _drive():
        resp = await main.run_auth_test(SimpleNamespace(json=_fake_json))
        assert resp.status_code == 202
        body = json.loads(resp.body)
        assert body["stream_url"] == f"/api/authenticity/test/stream/{mid}"
        task = main._AUTH_TEST_TASKS[mid]
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    try:
        asyncio.run(_drive())
        assert len(seen_calls) == 2
        assert seen_calls[0]["mode"] == "normal"
        assert seen_calls[1]["mode"] == "deep"
        assert seen_calls[1]["config"].get("_prior_evidence") == {"marker": "normal-t1-snap"}
        # Router config refreshed before Deep pass so mid-run edits invalidate reuse.
        assert seen_calls[0]["config"]["router_config"]["providers"]["prov"]["rev"] == 1
        assert seen_calls[1]["config"]["router_config"]["providers"]["prov"]["rev"] == 2
        assert main._AUTH_TEST_STATUS[mid]["status"] == "done"
    finally:
        _cleanup_router_state(mid)


def test_sse_stream_emits_live_steps_and_closes_on_terminal():
    mid = "prov/test-sse-stream"
    _cleanup_router_state(mid)

    async def _drive():
        from app.routers import authenticity as auth_mod

        main._AUTH_TEST_STATUS[mid] = {
            "step": "start",
            "label": "Queued",
            "status": "running",
            "ts": 1.0,
        }
        resp = await main.auth_test_stream(mid, request=None)
        assert resp.media_type == "text/event-stream"

        frames: list[dict] = []

        async def _consume():
            async for chunk in resp.body_iterator:
                text = chunk.decode("utf-8") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
                for line in text.splitlines():
                    if line.startswith("data: "):
                        frames.append(json.loads(line[len("data: "):]))

        consumer = asyncio.create_task(_consume())
        await asyncio.sleep(0.03)
        main._AUTH_TEST_STATUS[mid] = {
            "step": "tier1",
            "label": "Normal · identity/style probes",
            "status": "running",
            "ts": 2.0,
        }
        auth_mod._notify_auth_status_change(mid)
        await asyncio.sleep(0.03)
        main._AUTH_TEST_STATUS[mid] = {
            "step": "done",
            "label": "Complete",
            "status": "done",
            "verdict": {"verdict": "real", "confidence": 0.9},
            "ts": 3.0,
        }
        auth_mod._notify_auth_status_change(mid)
        await asyncio.wait_for(consumer, timeout=3.0)
        return frames

    try:
        frames = asyncio.run(_drive())
        steps = [f["step"] for f in frames]
        assert "start" in steps
        assert "tier1" in steps
        assert steps[-1] == "done"
        assert frames[-1]["verdict"]["verdict"] == "real"
    finally:
        _cleanup_router_state(mid)


def test_sse_stream_closes_immediately_on_idle_unknown_model():
    async def _drive():
        resp = await main.auth_test_stream("prov/no-such-job-xyz", request=None)
        chunks = []
        async for chunk in resp.body_iterator:
            chunks.append(chunk.decode("utf-8") if isinstance(chunk, (bytes, bytearray)) else str(chunk))
        return "".join(chunks)

    raw = asyncio.run(asyncio.wait_for(_drive(), timeout=2.0))
    assert "data: " in raw
    payload = json.loads(raw.split("data: ", 1)[1].splitlines()[0])
    assert payload["status"] == "idle"


def test_app_js_wires_sse_with_polling_fallback():
    src = (Path(__file__).resolve().parents[2] / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "new EventSource('/api/authenticity/test/stream/' + encodeURIComponent(routerId))" in src
    assert "_authStartIntervalPolling(routerId)" in src
    assert "_authStepSource.close()" in src
