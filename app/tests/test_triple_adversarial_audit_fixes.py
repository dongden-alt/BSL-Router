"""Regression tests for Phase 1–3 Triple Adversarial Audit fixes (Tracks 1–3 + N-01..N-04 + hygiene).

Covers:
  - Track 1 (T1-01..T1-03): MITM force-stop admin guard, integrations copy-on-write
    isolation & input validation, start-full/stop-full rollback & HTTP 500 ok:False parity.
  - Track 2 (T2-01..T2-04): Frontend _providerRevEpoch monotonic merge, SQLite sibling
    proxy-lane rebalance persistence, bsl_matrix_apply deepcopy isolation.
  - Track 3 (T3-01..T3-04): _parse_reset_ts <= 0 sentinel guard, evicted HTTP client
    aclose(), _auto_register_probe fallback client, _route_text single-bind guard.
  - N-01: _guard_observe_stream uses read-only cs_get_config() on the hot path
          (zero get_mutable_config deepcopy per stream open) while honoring
          unit-test monkeypatches of main.get_mutable_config.
  - N-02: SQLiteConfigStore canonical decrypted connection/meta/admin digests
          prevent Fernet-IV rewrite storms, preserve per-connection rev across
          save_full_config (warm & cold stores), bump providers.rev on full-save
          connection/model edits (protecting expected_rev), and keep digests
          rollback-safe on failed transactions (full & granular).
  - N-03: Unlocked async I/O + locked fresh-read-modify-write in
          _auto_register_probe, apply_discovered_models_endpoint,
          bsl_matrix_apply, and proxy_hub_allocate_provider so concurrent edits
          landing during I/O are never clobbered.
  - N-04a: _replace_runtime_config fails closed (does not swap live RAM) when
           [CONFIG-GUARD] rejects empty-provider, >50% provider-drop, or >=50%
           secret-drop snapshots under live SQLite mode.
  - N-04b: clear-bans and lift-all-bans persist cleared state even when
           models_reenabled == 0 and prune the ephemeral ban sidecar.
  - Hygiene: stop-full returns HTTP 500 with ok=False on restore failure;
             http_pool recreates closed singleton egress clients.
"""
from __future__ import annotations

import asyncio
import copy
import json
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import app.config_state as config_state
import app.error_prevention as ep
import app.main as main
from app.core import http_pool
from app.routers import integrations as integrations_router_mod
from app.routers import providers as providers_router_mod
from app.routers import providers_patch as providers_patch_mod
from app.services import antigravity_native, quota_service, stream_pipeline
from app.storage.sqlite_store import (
    RevisionConflictError,
    SQLiteConfigStore,
    close_state_stores_under,
)


def _json_request(payload_bytes: bytes, path: str = "/test") -> Request:
    async def receive():
        return {"type": "http.request", "body": payload_bytes, "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [(b"content-type", b"application/json")],
    }
    return Request(scope, receive)


def _make_rich_config(num_providers: int = 12) -> dict:
    provs = {}
    for i in range(num_providers):
        pid = f"prov_{i:02d}"
        provs[pid] = {
            "name": f"Provider {i}",
            "format": "openai",
            "base_url": f"https://api{i}.example.test/v1",
            "connections": [
                {
                    "id": f"conn-{i}-a",
                    "name": f"Key {i} A",
                    "api_key": f"sk-test-secret-{i:02d}-alpha",
                    "enabled": True,
                }
            ],
            "models": [
                {
                    "id": f"model-{i}",
                    "name": f"Model {i}",
                    "enabled": True,
                    "connection_indexes": [0],
                }
            ],
        }
    return {
        "server": {"port": 6969},
        "admin": {"username": "admin", "password": "super-secret-password"},
        "tools": {"auto_register_models": True},
        "error_prevention": {"enabled": True, "consecutive_threshold": 3},
        "error_prevention_state": {},
        "providers": provs,
    }


@pytest.fixture()
def isolated_runtime(tmp_path, monkeypatch):
    """Isolate config.yaml, SQLite store, sidecar, and live config_state for one test."""
    orig_cfg = copy.deepcopy(config_state.get_config())
    cfg_file = tmp_path / "config.yaml"
    sidecar_file = tmp_path / "aep_runtime.json"
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", str(cfg_file))
    monkeypatch.setattr(ep, "_AEP_SIDECAR_PATH", str(sidecar_file))
    monkeypatch.setenv("BSL_CONFIG_PATH", str(cfg_file))
    monkeypatch.setenv("BSL_STATE_DB_PATH", str(tmp_path / "bsl_state.db"))
    try:
        yield cfg_file, sidecar_file
    finally:
        close_state_stores_under(str(tmp_path))
        config_state.replace_config(orig_cfg)


# ── Tracks 1–3: Triple Adversarial Audit Regressions ─────────────────────────


def test_mitm_force_stop_requires_admin_before_killing_port(monkeypatch):
    """Track 1: mitm_stop(force=True) must reject non-admin callers BEFORE force_kill_mitm_port."""
    from app.utils import mitm_kill

    killed = []
    monkeypatch.setattr(main, "_mitm_is_admin", lambda: False)
    monkeypatch.setattr(
        main,
        "_mitm_runtime_status",
        lambda: {
            "port": 443,
            "port_occupied": True,
            "conflict": True,
            "server": False,
            "owners": [{"pid": 9999}],
        },
    )
    monkeypatch.setattr(
        mitm_kill,
        "force_kill_mitm_port",
        lambda: killed.append(True) or (True, "killed"),
    )

    resp = asyncio.run(main.mitm_stop(force=True))
    assert resp.status_code == 403
    assert killed == [], "force_kill_mitm_port must NEVER execute when caller is not admin"


def test_integrations_endpoints_do_not_mutate_shared_config_and_validate_inputs(monkeypatch):
    """Track 1: quota-saver, ls-components, patch, and start-full guard shared config & error states."""
    live_cfg = {
        "server": {"port": 6969},
        "antigravity_integration": {
            "enabled": False,
            "mappings": {},
            "quota_saver": {"enabled": False, "threshold_pct": 10, "fallback_models": []},
        },
        "providers": {},
    }
    frozen_snapshot = copy.deepcopy(live_cfg)
    replaced = []

    monkeypatch.setattr(main, "cs_get_config", lambda: live_cfg)
    monkeypatch.setattr(main, "_replace_runtime_config", lambda cfg: replaced.append(cfg))
    monkeypatch.setattr(
        integrations_router_mod,
        "_sync_persistent_quota_saver_state",
        lambda qs: qs,
    )
    monkeypatch.setattr(
        main,
        "_sync_persistent_quota_saver_state",
        lambda qs: qs,
        raising=False,
    )

    req_qs = _json_request(b'{"enabled": true}', "/api/app-integration/antigravity/quota-saver")
    resp_qs = asyncio.run(integrations_router_mod.app_integration_antigravity_quota_saver(req_qs))
    assert resp_qs.status_code == 200
    assert live_cfg == frozen_snapshot, "cs_get_config() live dict must never be mutated in-place"
    assert len(replaced) == 1 and replaced[0]["antigravity_integration"]["quota_saver"]["enabled"] is True

    # Non-dict JSON body on /api/app-integration/antigravity/patch returns 400 (not 500 AttributeError)
    req_bad_patch = _json_request(b'["not-an-object"]', "/api/app-integration/antigravity/patch")
    resp_bad = asyncio.run(integrations_router_mod.app_integration_antigravity_patch(req_bad_patch))
    assert resp_bad.status_code == 400

    # start-full rolls back enabled=False and returns 500 with ok=False when patch_antigravity fails
    toggle_calls = []

    async def _fake_set_enabled(flag: bool):
        toggle_calls.append(flag)
        from fastapi.responses import JSONResponse
        return JSONResponse({"ok": True, "enabled": flag})

    monkeypatch.setattr(main, "_set_antigravity_integration_enabled", _fake_set_enabled)
    from app import antigravity_patcher
    monkeypatch.setattr(
        antigravity_patcher,
        "patch_antigravity",
        lambda port=6969, restore=False: {"ok": False, "message": "asar locked"},
    )
    resp_sf = asyncio.run(integrations_router_mod.antigravity_integration_start_full())
    assert resp_sf.status_code == 500
    assert json.loads(resp_sf.body)["ok"] is False
    assert toggle_calls == [True, False], "failed start-full must roll back enabled flag"


def test_bsl_matrix_apply_does_not_mutate_live_tools_dict_in_place(monkeypatch):
    """Track 2: bsl_matrix_apply must deep-copy config before updating tools flags."""
    live_cfg = {
        "tools": {"conn_trace": False, "bsl_lite_router": False},
        "bsl_models": {},
        "providers": {},
    }
    before = copy.deepcopy(live_cfg)
    saved = []
    monkeypatch.setattr(main, "cs_get_config", lambda: live_cfg)
    monkeypatch.setattr(main, "_replace_runtime_config", lambda cfg: saved.append(cfg))

    req = _json_request(
        b'{"bsl_models": {"bsl_lite": {"enabled": true}}, "tools": {"conn_trace": true}}',
        "/api/bsl-matrix/apply",
    )
    resp = asyncio.run(providers_router_mod.bsl_matrix_apply(req))
    assert resp.status_code == 200
    assert live_cfg == before, "live cs_get_config()['tools'] must not be mutated before _replace_runtime_config"
    assert saved and saved[0]["tools"]["bsl_lite_router"] is True


def test_add_connection_sqlite_persists_sibling_proxy_lane_rebalance(tmp_path, monkeypatch):
    """Track 2: add_connection_endpoint must persist sibling proxy_lane_meta updates in SQLite mode."""
    db_path = tmp_path / "state.db"
    store = SQLiteConfigStore(str(db_path))
    try:
        seed = {
            "providers": {
                "openai": {
                    "type": "custom",
                    "format": "openai",
                    "auto_proxy_hub": True,
                    "connections": [
                        {"id": "conn-sibling", "name": "Key 1", "api_key": "sk-test-1", "enabled": True},
                    ],
                    "models": [{"id": "gpt-4o", "enabled": True, "connection_indexes": [0]}],
                }
            }
        }
        store.save_full_config(seed)

        monkeypatch.setattr(providers_patch_mod, "is_sqlite_enabled", lambda: True)
        monkeypatch.setattr(providers_patch_mod, "_ensure_sqlite_seeded", lambda: None)
        monkeypatch.setattr(providers_patch_mod, "_store", lambda: store)
        monkeypatch.setattr(
            providers_patch_mod,
            "_sync_single_provider_after_sqlite",
            lambda pid, **kw: store.get_provider(pid, include_models=True, decrypt=True),
        )

        def _fake_rebalance(pid, prov_dict):
            for idx, c in enumerate(prov_dict.get("connections") or []):
                c["proxy_url"] = f"http://127.0.0.1:{10001 + idx}"
                c["proxy_lane_meta"] = {"lane": idx + 1}
            return True

        monkeypatch.setattr(providers_patch_mod, "_maybe_allocate_proxy_hub_for_provider", _fake_rebalance)

        req = _json_request(
            b'{"id": "conn-new", "name": "Key 2", "api_key": "sk-test-2", "enabled": true}',
            "/api/providers/openai/connections",
        )
        resp = asyncio.run(providers_patch_mod.add_connection_endpoint("openai", req))
        assert resp.status_code == 201

        persisted, _ = store.get_provider("openai", include_models=False, decrypt=True)
        by_id = {c["id"]: c for c in persisted["connections"]}
        assert by_id["conn-sibling"]["proxy_url"] == "http://127.0.0.1:10001"
        assert by_id["conn-sibling"]["proxy_lane_meta"] == {"lane": 1}
        assert by_id["conn-new"]["proxy_url"] == "http://127.0.0.1:10002"
        assert by_id["conn-new"]["proxy_lane_meta"] == {"lane": 2}
    finally:
        store.close()


def test_quota_service_negative_sentinel_and_corrupt_passive_cache_guards():
    """Track 3: _parse_reset_ts rejects <= 0 sentinels; _probe_oauth_quota survives bad passive cache."""
    assert quota_service._parse_reset_ts(0, now_ts=1700000000.0) == (None, None)
    assert quota_service._parse_reset_ts(-1, now_ts=1700000000.0) == (None, None)
    assert quota_service._parse_reset_ts("-5", now_ts=1700000000.0) == (None, None)
    iso, rem = quota_service._parse_reset_ts(60, now_ts=1700000000.0)
    assert iso is not None and rem == 60

    blocked_res = quota_service._probe_oauth_quota(
        "codex",
        0,
        {"access_token": "tok", "enabled": True},
        force=True,
        prov_cfg={"enabled": False},
    )
    assert blocked_res["error"] == "disabled"


def test_http_pool_closes_evicted_async_clients():
    """Track 3: evicting cached httpx.AsyncClient instances schedules aclose()."""
    closed_ids = []

    class _FakeClient:
        def __init__(self, cid: int):
            self.cid = cid
            self.is_closed = False

        async def aclose(self):
            self.is_closed = True
            closed_ids.append(self.cid)

    async def _run():
        cache = {}
        counter = [0]

        def _builder(proxy_url=None, verify=True):
            counter[0] += 1
            return _FakeClient(counter[0])

        with patch.object(http_pool, "_proxy_clients", cache), patch.object(
            http_pool, "_build_hardened_client", _builder
        ), patch.object(main, "_proxy_clients", cache, create=True), patch.object(
            main, "_build_hardened_client", _builder, create=True
        ):
            for i in range(66):
                http_pool._get_client_for_proxy(f"http://127.0.0.1:{20000 + i}")
            await asyncio.sleep(0)

        assert len(cache) == 64
        assert closed_ids == [1, 2]

    asyncio.run(_run())


def test_antigravity_auto_register_probe_falls_back_when_http_client_none(monkeypatch):
    """Track 3: _auto_register_probe does not crash when app.main.http_client is None."""
    seen_clients = []

    async def _fake_discover(provider_name, provider_cfg, client):
        seen_clients.append(client)
        return {"models": []}

    monkeypatch.setattr(main, "http_client", None, raising=False)
    monkeypatch.setattr(main, "discover_models", _fake_discover, raising=False)
    monkeypatch.setattr(
        main,
        "get_mutable_config",
        lambda: {"providers": {"openai": {"connections": [], "models": []}}},
        raising=False,
    )
    monkeypatch.setattr(antigravity_native, "_auto_register_log", lambda ev: None)

    asyncio.run(antigravity_native._auto_register_probe("openai", "gpt-5-unknown"))
    assert len(seen_clients) == 1 and seen_clients[0] is not None


def test_frontend_provider_rev_epoch_and_lifecycle_route_guard():
    """Track 2 & 3: app.js uses _providerRevEpoch monotonic merge and single-bind _route_text."""
    app_js = Path("app/static/app.js").read_text(encoding="utf-8")
    assert "let _providerRevEpoch = 0;" in app_js
    assert "if (epoch !== _providerRevEpoch) return;" in app_js
    assert "rev > (_providerRevs[pid] || 0)" in app_js
    assert "if (start._route_text) return false;" in app_js


# ── N-01: _guard_observe_stream hot-path deepcopy elimination ────────────────


def test_n01_guard_observe_stream_avoids_mutable_deepcopy(monkeypatch):
    """Unpatched main.get_mutable_config must NOT be invoked per SSE stream."""
    cs_calls = {"n": 0}

    def _counting_cs_get():
        cs_calls["n"] += 1
        return {"tools": {"response_guard": False}}

    def _forbid_deepcopy(obj, *args, **kwargs):
        raise AssertionError("get_mutable_config deepcopy must not run on stream hot path")

    monkeypatch.setattr(main, "cs_get_config", _counting_cs_get)
    monkeypatch.setattr(main, "get_mutable_config", config_state.get_mutable_config)
    monkeypatch.setattr(copy, "deepcopy", _forbid_deepcopy)

    async def _gen():
        yield b"data: hello\n\n"
        yield b"data: [DONE]\n\n"

    async def _collect():
        out = []
        async for ch in stream_pipeline._guard_observe_stream(_gen(), model="m", provider="p"):
            out.append(ch)
        return out

    chunks = asyncio.run(_collect())
    assert chunks == [b"data: hello\n\n", b"data: [DONE]\n\n"]
    assert cs_calls["n"] == 1


def test_n01_guard_observe_stream_honors_monkeypatched_get_mutable_config(monkeypatch):
    """Tests that monkeypatch main.get_mutable_config still observe their fixture."""
    seen_tools = {}

    def _fake_resolve(tools):
        seen_tools.update(tools or {})
        return None

    monkeypatch.setattr(
        main,
        "get_mutable_config",
        lambda: {"tools": {"response_guard": {"mode": "log_only", "sentinel": 42}}},
    )
    monkeypatch.setattr(main, "resolve_guard", _fake_resolve)

    async def _gen():
        yield b"chunk"

    async def _collect():
        return [c async for c in stream_pipeline._guard_observe_stream(_gen())]

    assert asyncio.run(_collect()) == [b"chunk"]
    assert seen_tools.get("response_guard", {}).get("sentinel") == 42


# ── N-02: SQLiteConfigStore canonical digests & revision integrity ──────────


def test_n02_save_full_config_canonical_digest_preserves_revs_across_fernet_ivs(tmp_path):
    db_path = tmp_path / "state.db"
    store = SQLiteConfigStore(str(db_path))
    try:
        cfg = _make_rich_config(num_providers=2)
        cfg["providers"]["prov_00"]["connections"].append(
            {"id": "conn-0-b", "name": "Key 0 B", "api_key": "sk-test-secret-00-beta", "enabled": True}
        )
        store.save_full_config(cfg)

        # Bump conn-0-a rev via granular patch_connection
        _, rev_after_patch = store.patch_connection("prov_00", "conn-0-a", {"name": "Key 0 A v2"})
        assert rev_after_patch == 2
        cfg = store.load_full_config(decrypt=True)

        conn = store._connect()
        before_conns = {
            r["conn_id"]: (int(r["seq"]), int(r["rev"]))
            for r in conn.execute(
                "SELECT seq, conn_id, rev FROM provider_connections WHERE provider_id = 'prov_00'"
            ).fetchall()
        }
        before_prov_rev = int(
            conn.execute("SELECT rev FROM providers WHERE id = 'prov_00'").fetchone()["rev"]
        )
        before_admin_rev = int(
            conn.execute("SELECT rev FROM settings_sections WHERE section = 'admin'").fetchone()["rev"]
        )
        assert before_conns["conn-0-a"][1] == 2
        assert before_conns["conn-0-b"][1] == 1

        # Warm full re-save with identical plaintext (re-encrypts with fresh Fernet IVs)
        store.save_full_config(copy.deepcopy(cfg))
        after_warm = {
            r["conn_id"]: (int(r["seq"]), int(r["rev"]))
            for r in conn.execute(
                "SELECT seq, conn_id, rev FROM provider_connections WHERE provider_id = 'prov_00'"
            ).fetchall()
        }
        assert after_warm == before_conns, "Unchanged connections must not be rewritten on fresh Fernet IVs"
        assert int(conn.execute("SELECT rev FROM providers WHERE id = 'prov_00'").fetchone()["rev"]) == before_prov_rev
        assert int(conn.execute("SELECT rev FROM settings_sections WHERE section = 'admin'").fetchone()["rev"]) == before_admin_rev

        # Cold store (empty in-memory digest cache, simulates restart) must also skip rewrite
        store.close()
        cold_store = SQLiteConfigStore(str(db_path))
        try:
            cold_store.save_full_config(copy.deepcopy(cfg))
            cconn = cold_store._connect()
            after_cold = {
                r["conn_id"]: (int(r["seq"]), int(r["rev"]))
                for r in cconn.execute(
                    "SELECT seq, conn_id, rev FROM provider_connections WHERE provider_id = 'prov_00'"
                ).fetchall()
            }
            assert after_cold == before_conns
            assert int(cconn.execute("SELECT rev FROM providers WHERE id = 'prov_00'").fetchone()["rev"]) == before_prov_rev

            # Modifying ONE connection via save_full_config preserves sibling rev, bumps modified conn rev AND providers.rev
            mut_cfg = copy.deepcopy(cfg)
            mut_cfg["providers"]["prov_00"]["connections"][1]["name"] = "Key 0 B edited"
            cold_store.save_full_config(mut_cfg)

            after_edit = {
                r["conn_id"]: int(r["rev"])
                for r in cconn.execute(
                    "SELECT conn_id, rev FROM provider_connections WHERE provider_id = 'prov_00'"
                ).fetchall()
            }
            assert after_edit["conn-0-a"] == 2  # untouched sibling rev preserved!
            assert after_edit["conn-0-b"] == 2  # modified connection rev bumped 1 -> 2!
            new_prov_rev = int(cconn.execute("SELECT rev FROM providers WHERE id = 'prov_00'").fetchone()["rev"])
            assert new_prov_rev == before_prov_rev + 1

            # Optimistic concurrency guard must reject stale expected_rev after full-save edit
            with pytest.raises(RevisionConflictError):
                cold_store.patch_provider("prov_00", {"name": "stale"}, expected_rev=before_prov_rev)

            # Modifying ONLY models via save_full_config must also bump providers.rev
            mut_cfg["providers"]["prov_00"]["models"].append({"id": "model-extra", "enabled": True})
            cold_store.save_full_config(mut_cfg)
            assert int(cconn.execute("SELECT rev FROM providers WHERE id = 'prov_00'").fetchone()["rev"]) == new_prov_rev + 1
        finally:
            cold_store.close()
    finally:
        store.close()


def test_n02_create_provider_digest_symmetric_and_rollback_safe(tmp_path):
    db_path = tmp_path / "state2.db"
    store = SQLiteConfigStore(str(db_path))
    try:
        store.save_full_config(_make_rich_config(num_providers=1))
        store.create_provider(
            "created_p",
            {
                "name": "Created",
                "format": "openai",
                "connections": [{"id": "c-new", "api_key": "sk-created-secret", "enabled": True}],
                "models": [{"id": "m-new", "enabled": True, "connection_indexes": [0]}],
            },
        )
        conn = store._connect()
        seq_before = int(
            conn.execute(
                "SELECT seq FROM provider_connections WHERE provider_id = 'created_p'"
            ).fetchone()["seq"]
        )
        full_cfg = store.load_full_config(decrypt=True)
        store.save_full_config(full_cfg)
        seq_after = int(
            conn.execute(
                "SELECT seq FROM provider_connections WHERE provider_id = 'created_p'"
            ).fetchone()["seq"]
        )
        assert seq_after == seq_before, "create_provider digest must match save_full_config canonical digest"

        # Rollback in BOTH save_full_config AND granular add_connection must not poison cached digests
        before_conns_dig = dict(store._conns_digest)
        before_models_dig = dict(store._models_digest)

        class _BoomError(RuntimeError):
            pass

        orig_bump = store._bump_config_rev

        def _fail_bump(c, **kw):
            raise _BoomError("simulated failure before COMMIT")

        store._bump_config_rev = _fail_bump  # type: ignore[method-assign]
        try:
            mut = copy.deepcopy(full_cfg)
            mut["providers"]["created_p"]["connections"][0]["name"] = "should-rollback"
            mut["providers"]["created_p"]["models"].append({"id": "ghost-model", "enabled": True})
            with pytest.raises(_BoomError):
                store.save_full_config(mut)
            assert store._conns_digest == before_conns_dig
            assert store._models_digest == before_models_dig

            with pytest.raises(_BoomError):
                store.add_connection("created_p", {"id": "c-ghost", "api_key": "sk-ghost", "enabled": True})
            assert store._conns_digest == before_conns_dig
            assert store._models_digest == before_models_dig
        finally:
            store._bump_config_rev = orig_bump  # type: ignore[method-assign]
    finally:
        store.close()


# ── N-03: Unlocked I/O + locked fresh-read-modify-write ─────────────────────


def test_n03_auto_register_probe_preserves_concurrent_edit(isolated_runtime, tmp_path, monkeypatch):
    cfg = _make_rich_config(num_providers=2)
    config_state.replace_config(cfg)
    monkeypatch.setattr(main, "_AUTO_REGISTER_LEDGER", str(tmp_path / "ar.jsonl"))

    async def _slow_discover(name, pcfg, client):
        # Simulate a concurrent user edit landing while upstream discovery is in flight
        live = config_state.get_mutable_config()
        live["providers"]["prov_00"]["proxy_url"] = "http://127.0.0.1:18888"
        live["providers"]["prov_01"]["name"] = "Edited Concurrently"
        config_state.replace_config(live)
        return {"models": [{"id": "gpt-5.9-turbo"}]}

    monkeypatch.setattr(main, "discover_models", _slow_discover)

    asyncio.run(antigravity_native._auto_register_probe("prov_00", "gpt59 turbo"))

    final_cfg = config_state.get_config()
    model_ids = [m["id"] for m in final_cfg["providers"]["prov_00"]["models"]]
    assert "gpt-5.9-turbo" in model_ids
    assert final_cfg["providers"]["prov_00"]["proxy_url"] == "http://127.0.0.1:18888"
    assert final_cfg["providers"]["prov_01"]["name"] == "Edited Concurrently"


def test_n03_apply_discovered_models_preserves_concurrent_edit(isolated_runtime, monkeypatch):
    cfg = _make_rich_config(num_providers=2)
    config_state.replace_config(cfg)

    async def _slow_discover(name, pcfg, client):
        live = config_state.get_mutable_config()
        live["providers"]["prov_00"]["proxy_url"] = "socks5://127.0.0.1:10001"
        live["providers"]["prov_01"]["name"] = "Sibling Edit Survived"
        config_state.replace_config(live)
        return {"discovered": True, "source": "upstream", "models": [{"id": "newly-discovered-model"}]}

    monkeypatch.setattr(main, "discover_models", _slow_discover)

    client = TestClient(main.app)
    resp = client.post("/api/providers/prov_00/apply-discovered-models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["added"] == ["newly-discovered-model"]

    final_cfg = config_state.get_config()
    assert any(m["id"] == "newly-discovered-model" for m in final_cfg["providers"]["prov_00"]["models"])
    assert final_cfg["providers"]["prov_00"]["proxy_url"] == "socks5://127.0.0.1:10001"
    assert final_cfg["providers"]["prov_01"]["name"] == "Sibling Edit Survived"


def test_n03_bsl_matrix_apply_and_proxy_hub_allocate_locked(isolated_runtime, monkeypatch):
    cfg = _make_rich_config(num_providers=2)
    config_state.replace_config(cfg)

    client = TestClient(main.app)
    r_matrix = client.post(
        "/api/bsl-matrix/apply",
        json={"bsl_models": {"bsl_lite": {"enabled": True, "tiers": {}}}, "tools": {"custom_flag": True}},
    )
    assert r_matrix.status_code == 200
    after_matrix = config_state.get_config()
    assert after_matrix["tools"]["bsl_lite_router"] is True
    assert after_matrix["tools"]["custom_flag"] is True

    # proxy-hub allocate updates provider proxy_url + auto_proxy_hub atomically under cs_write_lock
    r_alloc = client.post(
        "/api/proxy-hub/allocate/prov_00",
        json={"overwrite_existing": True},
    )
    assert r_alloc.status_code == 200
    assert r_alloc.json()["status"] == "success"
    after_alloc = config_state.get_config()
    assert after_alloc["providers"]["prov_00"]["auto_proxy_hub"] is True
    assert after_alloc["providers"]["prov_00"]["proxy_url"].startswith("proxyhub://")


# ── N-04a: Fail-closed [CONFIG-GUARD] prevents RAM/DB split-brain ───────────


def test_n04a_replace_runtime_config_refuses_ram_swap_on_guard_rejection(
    isolated_runtime, monkeypatch, capsys
):
    """All three live SQLite [CONFIG-GUARD] rejections MUST abort BEFORE replace_config()."""
    # Enable the live SQLite async-mirror guard path against our isolated tmp_path DB
    monkeypatch.setenv("BSL_TEST_ISOLATION", "0")
    monkeypatch.delenv("BSL_YAML_MIRROR_SYNC", raising=False)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", "sqlite")

    # Case 1 & 2: providers without connections bypass the keyed-only stale-view restore,
    # directly exercising the empty-providers and >50% provider-count guards.
    unkeyed_cfg = _make_rich_config(num_providers=12)
    for pdata in unkeyed_cfg["providers"].values():
        pdata["connections"] = []
    config_state.replace_config(unkeyed_cfg)
    main._replace_runtime_config(unkeyed_cfg)
    assert len(config_state.get_config()["providers"]) == 12
    capsys.readouterr()

    # 1. Empty providers snapshot MUST hit guard and preserve live RAM (12 providers)
    main._replace_runtime_config({"server": {"port": 6969}, "providers": {}})
    out_empty = capsys.readouterr().out
    assert "refused to persist degenerate empty-providers snapshot" in out_empty
    assert len(config_state.get_config()["providers"]) == 12

    # 2. >50% provider-count drop (12 -> 1) MUST hit guard and preserve live RAM (12 providers)
    one_prov = copy.deepcopy(unkeyed_cfg)
    one_prov["providers"] = {"prov_00": one_prov["providers"]["prov_00"]}
    main._replace_runtime_config(one_prov)
    out_drop = capsys.readouterr().out
    assert "refused to persist provider-count regression" in out_drop
    assert len(config_state.get_config()["providers"]) == 12

    # 3. >=50% secret-count drop (12 keyed connections -> empty connections lists across all
    #    12 providers, bypassing per-provider restore because all 12 provider keys are present)
    rich_cfg = _make_rich_config(num_providers=12)
    config_state.replace_config(rich_cfg)
    main._replace_runtime_config(rich_cfg)
    capsys.readouterr()

    wiped_conns = copy.deepcopy(rich_cfg)
    for pdata in wiped_conns["providers"].values():
        pdata["connections"] = []
    main._replace_runtime_config(wiped_conns)
    out_sec = capsys.readouterr().out
    assert "refused to persist secret-count regression" in out_sec
    live_after = config_state.get_config()
    assert len(live_after["providers"]) == 12
    assert live_after["providers"]["prov_00"]["connections"][0]["api_key"] == "sk-test-secret-00-alpha"


# ── N-04b: clear-bans & lift-all-bans durability + sidecar prune ────────────


def test_n04b_lift_all_bans_persists_temp_bans_and_prunes_sidecar(isolated_runtime):
    _, sidecar_file = isolated_runtime
    future = time.time() + 600.0
    ban_key = "prov_00/model-0/rate_limit"
    ban_entry = {
        "streak": 1,
        "last_error_time": time.time(),
        "ban_state": "softban",
        "ban_until": future,
        "ban_escalation_count": 1,
        "error_type": "rate_limit",
        "provider": "prov_00",
        "model": "model-0",
    }
    cfg = _make_rich_config(num_providers=2)
    cfg["error_prevention_state"] = {ban_key: dict(ban_entry)}
    config_state.replace_config(cfg)
    main._replace_runtime_config(cfg)
    sidecar_file.write_text(json.dumps({ban_key: ban_entry}), encoding="utf-8")

    client = TestClient(main.app)
    r_before = client.get("/api/error-prevention/bans")
    assert r_before.status_code == 200
    assert len(r_before.json()) == 1

    # models_reenabled == 0 because only a softban is present; MUST still persist & clear!
    r_lift = client.post("/api/error-prevention/lift-all-bans")
    assert r_lift.status_code == 200
    data = r_lift.json()
    assert data["ok"] is True
    assert data["temp_bans_lifted"] == 1
    assert data["models_reenabled"] == 0

    # Live RAM must reflect lifted ban immediately
    r_after = client.get("/api/error-prevention/bans")
    assert r_after.status_code == 200
    assert r_after.json() == []

    # Sidecar must be pruned so restart cannot resurrect the ban
    assert json.loads(sidecar_file.read_text(encoding="utf-8")) == {}
    fresh_cfg = _make_rich_config(num_providers=2)
    assert ep.load_runtime_bans(fresh_cfg) == 0


def test_n04b_clear_bans_persists_and_preserves_disabled_state(isolated_runtime):
    _, sidecar_file = isolated_runtime
    future = time.time() + 600.0
    soft_key = "prov_00/model-0/timeout"
    disabled_key = "prov_01/model-1/auth"
    soft_entry = {
        "streak": 3,
        "last_error_time": time.time(),
        "ban_state": "softban",
        "ban_until": future,
        "ban_escalation_count": 1,
        "error_type": "timeout",
        "provider": "prov_00",
        "model": "model-0",
    }
    disabled_entry = {
        "streak": 0,
        "last_error_time": time.time(),
        "ban_state": "disabled",
        "ban_until": None,
        "ban_escalation_count": 2,
        "error_type": "auth",
        "provider": "prov_01",
        "model": "model-1",
    }
    cfg = _make_rich_config(num_providers=2)
    cfg["providers"]["prov_01"]["models"][0]["enabled"] = False
    cfg["error_prevention_state"] = {
        soft_key: dict(soft_entry),
        disabled_key: dict(disabled_entry),
    }
    config_state.replace_config(cfg)
    main._replace_runtime_config(cfg)
    sidecar_file.write_text(json.dumps({soft_key: soft_entry}), encoding="utf-8")

    client = TestClient(main.app)
    r_clear = client.post("/api/error-prevention/clear-bans")
    assert r_clear.status_code == 200
    assert r_clear.json()["lifted_count"] == 1

    # Softban must be gone from both live RAM and sidecar; disabled entry stays intact
    state_after = config_state.get_config()["error_prevention_state"]
    assert state_after[soft_key]["ban_state"] is None
    assert state_after[disabled_key]["ban_state"] == "disabled"
    assert soft_key not in json.loads(sidecar_file.read_text(encoding="utf-8"))


# ── Hygiene: stop-full error parity & http_pool closed singleton recovery ────


def test_hygiene_antigravity_stop_full_returns_500_on_restore_failure(monkeypatch):
    from app import antigravity_patcher

    monkeypatch.setattr(
        antigravity_patcher,
        "patch_antigravity",
        lambda port=6969, restore=False: {"ok": False, "message": "restore permission denied"},
    )

    async def _noop_set_enabled(val: bool):
        return None

    monkeypatch.setattr(main, "_set_antigravity_integration_enabled", _noop_set_enabled)

    client = TestClient(main.app)
    resp = client.post("/api/antigravity-integration/stop-full")
    assert resp.status_code == 500
    payload = resp.json()
    assert payload["ok"] is False
    assert "restore permission denied" in payload["error"]


def test_hygiene_http_pool_recreates_closed_singleton_clients(monkeypatch):
    async def _exercise():
        http_pool._reset_all_antigravity_egress_clients()
        c1 = http_pool._get_antigravity_egress_client()
        rc1 = http_pool._get_router_antigravity_egress_client()
        assert isinstance(c1, httpx.AsyncClient) and not c1.is_closed
        assert isinstance(rc1, httpx.AsyncClient) and not rc1.is_closed

        await c1.aclose()
        await rc1.aclose()
        assert c1.is_closed and rc1.is_closed

        # Calling getters after close must transparently allocate fresh open clients
        c2 = http_pool._get_antigravity_egress_client()
        rc2 = http_pool._get_router_antigravity_egress_client()
        assert c2 is not c1 and not c2.is_closed
        assert rc2 is not rc1 and not rc2.is_closed

        await c2.aclose()
        await rc2.aclose()
        http_pool._reset_all_antigravity_egress_clients()

    asyncio.run(_exercise())
