"""Phase 3 Step 3.1 regression & contract suite:
- EventLoopWatchdog + DisconnectTelemetry + GET /api/system/diagnostics
- Strangler-Fig extraction parity (app.core.middleware, app.routers.auth,
  app.routers.system, app.routers.mitm) and app.main compatibility re-exports.
"""
from __future__ import annotations

import asyncio
import time

import httpx
import pytest

import app.core.loop_watchdog as lw_mod
import app.core.middleware as mw_mod
import app.main as main
import app.routers.auth as auth_mod
import app.routers.mitm as mitm_mod
import app.routers.system as sys_mod


def test_step31_reexports_share_identical_mutable_objects():
    """Compatibility re-exports on app.main must reference the EXACT same
    mutable containers and middleware classes as the extracted modules."""
    assert main.AdminAuthASGIMiddleware is mw_mod.AdminAuthASGIMiddleware
    assert main._admin_sessions is mw_mod._admin_sessions
    assert main._PUBLIC_PATHS is mw_mod._PUBLIC_PATHS
    assert main._VERSION_CHECK_CACHE is sys_mod._VERSION_CHECK_CACHE
    assert main._update_state is sys_mod._update_state
    assert main._HANDOVER_READY_EVENT is sys_mod._HANDOVER_READY_EVENT
    assert main._HANDOVER_SPAWN_LOCK is sys_mod._HANDOVER_SPAWN_LOCK
    assert main._MITM_SUPERVISOR is mitm_mod._MITM_SUPERVISOR
    assert main._MITM_SUPERVISOR_LOCK is mitm_mod._MITM_SUPERVISOR_LOCK
    assert main._MITM_LIFECYCLE_LOCK is mitm_mod._MITM_LIFECYCLE_LOCK
    assert main.auth_login is auth_mod.auth_login
    assert main.mitm_start is mitm_mod.mitm_start
    assert main.health is sys_mod.health


def test_step31_all_extracted_routes_registered_without_duplicates():
    """Every extracted route must remain mounted on main.app with zero duplicate
    (method, path) registrations."""
    seen = set()
    dupes = []
    for r in main.app.routes:
        methods = getattr(r, "methods", None)
        path = getattr(r, "path", None)
        if not methods or not path:
            continue
        for method in methods:
            if method in ("HEAD", "OPTIONS"):
                continue
            key = (method, path)
            if key in seen:
                dupes.append(key)
            seen.add(key)

    expected = {
        ("GET", "/favicon.ico"),
        ("GET", "/health"),
        ("GET", "/api/system/diagnostics"),
        ("POST", "/api/auth/login"),
        ("POST", "/api/auth/logout"),
        ("GET", "/api/auth/status"),
        ("GET", "/api/version"),
        ("GET", "/api/version/check"),
        ("POST", "/api/version/update"),
        ("GET", "/api/version/update/status"),
        ("POST", "/api/version/restart"),
        ("GET", "/api/check-update"),
        ("POST", "/api/trigger-update"),
        ("POST", "/api/system/handover-exit"),
        ("POST", "/api/system/restart"),
        ("POST", "/api/system/shutdown"),
        ("GET", "/api/mitm/status"),
        ("POST", "/api/mitm/hosts"),
        ("POST", "/api/mitm/start"),
        ("POST", "/api/mitm/stop"),
        ("POST", "/api/tunnel/cloudflare/start"),
        ("POST", "/api/tunnel/cloudflare/stop"),
        ("GET", "/api/tunnel/cloudflare/status"),
        ("GET", "/api/tunnel/tailscale/status"),
    }
    missing = expected - seen
    assert not missing, f"Extracted routes missing from main.app: {sorted(missing)}"
    extracted_dupes = [k for k in dupes if k in expected]
    assert not extracted_dupes, f"Duplicate extracted routes registered: {extracted_dupes}"


def test_event_loop_watchdog_records_samples_and_detects_stalls(monkeypatch):
    """EventLoopWatchdog samples real async loop ticks and records stalls into
    DisconnectTelemetry when lag crosses warn_threshold_ms."""
    monkeypatch.setenv("BSL_LOOP_WATCHDOG_INTERVAL_S", "0.05")
    monkeypatch.setenv("BSL_LOOP_WATCHDOG_WARN_MS", "30.0")

    tel = lw_mod.DisconnectTelemetry(maxlen=20)
    wd = lw_mod.EventLoopWatchdog(telemetry=tel, sample_window=32, stall_window=10)

    async def _exercise():
        wd.start()
        try:
            await asyncio.sleep(0.08)
            # Induce a synthetic deterministic stall sample
            assert wd.record_sample(45.5, active_tasks=3, top_tasks=["stream-1"]) is True
            assert wd.record_sample(4.2) is False
        finally:
            await wd.stop()

    asyncio.run(_exercise())

    snap = wd.snapshot()
    assert snap["running"] is False
    assert snap["samples"] >= 3
    assert snap["max_ms"] >= 45.5
    assert snap["stall_count"] >= 1
    assert snap["recent_stalls"][-1]["lag_ms"] >= 45.5

    tel_snap = tel.snapshot()
    assert tel_snap["counts"].get("loop_stall", 0) >= 1


def test_disconnect_telemetry_ring_buffer_is_bounded():
    """DisconnectTelemetry keeps counts accurate while bounding retained events."""
    tel = lw_mod.DisconnectTelemetry(maxlen=10)
    for idx in range(25):
        tel.record("client_disconnect" if idx % 2 == 0 else "upstream_eof", path=f"/v1/test/{idx}")

    snap = tel.snapshot(limit=50)
    assert snap["total"] == 25
    assert snap["counts"]["client_disconnect"] == 13
    assert snap["counts"]["upstream_eof"] == 12
    assert len(snap["recent"]) == 10
    assert snap["recent"][-1]["path"] == "/v1/test/24"


def test_health_diagnostics_and_auth_monkeypatch_parity(monkeypatch):
    """/health exposes loop_lag_ms + loop_stalls; /api/system/diagnostics returns
    full runtime diagnostics and honors main._is_admin_auth_enabled monkeypatches."""
    lw_mod.disconnect_telemetry.reset()
    lw_mod.record_disconnect("client_disconnect", path="/v1/chat/completions", status=499, detail="unit-test")

    async def _run():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            # 1) /health stays public and carries loop lag summary
            monkeypatch.setattr(main, "_is_admin_auth_enabled", lambda: True)
            h_resp = await client.get("/health")
            assert h_resp.status_code == 200
            h_data = h_resp.json()
            assert h_data["status"] == "ok"
            assert isinstance(h_data["pid"], int)
            assert "loop_lag_ms" in h_data
            assert "loop_stalls" in h_data

            # 2) /api/system/diagnostics is gated by AdminAuthASGIMiddleware when enabled
            unauth = await client.get("/api/system/diagnostics")
            assert unauth.status_code == 401

            # 3) Authenticated admin session accesses /api/system/diagnostics
            tok = main._create_admin_session()
            try:
                diag = await client.get(
                    "/api/system/diagnostics",
                    cookies={"bsl_admin_session": tok},
                )
                assert diag.status_code == 200
                body = diag.json()
                assert body["pid"] == h_data["pid"]
                assert "event_loop" in body and "p95_ms" in body["event_loop"]
                assert body["disconnects"]["counts"].get("client_disconnect", 0) >= 1
                assert "storage" in body and body["storage"]["backend"] in ("sqlite", "yaml")
                assert "http_pool" in body
            finally:
                main._invalidate_admin_session(tok)

            # 4) Monkeypatching main._is_admin_auth_enabled -> False immediately opens /api/auth/status & diagnostics
            monkeypatch.setattr(main, "_is_admin_auth_enabled", lambda: False)
            st = await client.get("/api/auth/status")
            assert st.status_code == 200
            assert st.json() == {"auth_required": False, "authenticated": True}
            diag_open = await client.get("/api/system/diagnostics")
            assert diag_open.status_code == 200

    asyncio.run(_run())


def test_phase3_full_strangler_fig_decomposition_contract():
    """Verify full Phase 3 Steps 3.1-3.5 decomposition invariants:
    1. app/main.py stays thin (< 1,500 lines; down from 22,974 lines).
    2. All 13 extracted routers + inference routes are mounted on main.app.
    3. Core compatibility re-exports on app.main point to canonical extracted symbols.
    """
    from pathlib import Path
    import app.core.capture_logger as cap_mod
    import app.core.http_pool as pool_mod
    import app.routers.authenticity as authz_mod
    import app.routers.inference_anthropic as inf_anth_mod
    import app.routers.inference_gemini as inf_gem_mod
    import app.routers.inference_openai as inf_oai_mod
    import app.routers.integrations as integ_mod
    import app.routers.observability as obs_mod
    import app.routers.providers as prov_mod
    import app.routers.quota as quota_mod
    import app.services.antigravity_native as ag_mod
    import app.services.bsl_matrix_dispatch as bsl_mod
    import app.services.inference_dispatch as disp_mod
    import app.services.integrations_sync as sync_mod
    import app.services.model_catalog as cat_mod
    import app.services.quota_service as qsvc_mod
    import app.services.stream_pipeline as sp_mod
    import app.services.upstream_headers as hdr_mod
    import app.storage.guards as guards_mod

    main_lines = Path(main.__file__).read_text(encoding="utf-8").splitlines()
    assert len(main_lines) < 1500, f"app/main.py regrew to {len(main_lines)} lines"

    # Canonical symbol identity checks across Steps 3.1-3.5
    assert main._process_chat_completion is disp_mod._process_chat_completion
    assert main._process_chat_completion_pass is disp_mod._process_chat_completion_pass
    assert main.chat_completions is inf_oai_mod.chat_completions
    assert main.anthropic_messages is inf_anth_mod.anthropic_messages
    assert main.antigravity_generate is inf_gem_mod.antigravity_generate
    assert main._apply_fel_to_antigravity_native_body is ag_mod._apply_fel_to_antigravity_native_body
    assert main._wrap_egress_stream is sp_mod._wrap_egress_stream
    assert main._is_terminal_relay_wall is sp_mod._is_terminal_relay_wall
    assert main._probe_oauth_quota is qsvc_mod._probe_oauth_quota
    assert main._auth_headers_for_key is hdr_mod._auth_headers_for_key
    assert main._get_client_for_proxy is pool_mod._get_client_for_proxy
    assert main._capture_line is cap_mod._capture_line
    assert main._rotate_capped_file is cap_mod._rotate_capped_file
    assert main._bsl_agentic_max_dispatch is bsl_mod._bsl_agentic_max_dispatch
    assert main._dedup_connection_rows is guards_mod._dedup_connection_rows
    assert main.list_models is inf_oai_mod.list_models
    assert main._test_antigravity_model is cat_mod._test_antigravity_model
    assert main.antigravity_callback is prov_mod.antigravity_callback
    assert main.get_artifacts is obs_mod.get_artifacts
    assert main.ANTIGRAVITY_INTEGRATION_SLOTS is sync_mod.ANTIGRAVITY_INTEGRATION_SLOTS
    assert hasattr(authz_mod, "authenticity_router")
    assert hasattr(integ_mod, "integrations_router")
    assert hasattr(quota_mod, "router")

    # Critical mounted routes across all 13 routers
    mounted = {
        (method, getattr(r, "path", None))
        for r in main.app.routes
        for method in (getattr(r, "methods", None) or ())
        if method not in ("HEAD", "OPTIONS")
    }
    must_exist = {
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/messages"),
        ("POST", "/anthropic/v1/messages"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/images/generations"),
        ("POST", "/v1/videos/generations"),
        ("POST", "/v1internal:generateContent"),
        ("POST", "/v1internal:streamGenerateContent"),
        ("GET", "/v1/models"),
        ("GET", "/callback"),
        ("GET", "/api/config"),
        ("GET", "/api/quota/status"),
        ("GET", "/api/observability/artifacts"),
        ("GET", "/api/system/diagnostics"),
    }
    assert not (must_exist - mounted), f"Missing core routes: {sorted(must_exist - mounted)}"
