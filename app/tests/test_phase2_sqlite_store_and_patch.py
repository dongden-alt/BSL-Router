"""Phase 2 regression tests: SQLite WAL state store, catalog isolation,
granular PATCH API, optimistic revision conflicts, and YAML fallback parity.
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import yaml

import app.config_state as cs
import app.crypto as crypto
import app.main as main
from app.storage.sqlite_store import (
    RevisionConflictError,
    SQLiteConfigStore,
    get_state_store,
    reset_state_store_cache,
    resolve_state_db_path,
)
from app.storage.yaml_mirror import yaml_mirror


def _sample_config() -> dict:
    return {
        "providers": {
            "prov-alpha": {
                "type": "apikey",
                "format": "openai",
                "base_url": "https://api.alpha.example/v1",
                "enabled": True,
                "connections": [
                    {"id": "c-a1", "name": "Shared Name", "api_key": "sk-alpha-key-1", "enabled": True},
                    # Class B duplicate name with DIFFERENT valid key — must round-trip losslessly
                    {"id": "c-a2", "name": "Shared Name", "api_key": "sk-alpha-key-2", "enabled": True},
                ],
                "models": [
                    {"id": "alpha-1", "enabled": True, "context_length": 128000},
                    {"id": "anthropic/claude-opus-4-6", "enabled": True, "vision": True},
                ],
            },
            "prov-beta": {
                "type": "oauth",
                "format": "anthropic",
                "connections": [
                    {
                        "id": "c-b1",
                        "name": "user@example.com",
                        "email": "user@example.com",
                        "api_key": "at-beta-1",
                        "refresh_token": "rt-beta-1",
                        "enabled": True,
                    }
                ],
                "models": [{"id": f"beta-m-{i}", "enabled": True} for i in range(40)],
            },
        },
        "combos": [{"name": "fast", "strategy": "priority", "chain": ["prov-alpha/alpha-1"]}],
        "aliases": {"default": "prov-alpha/alpha-1"},
        "tools": {"web_search": {"enabled": True}},
        "server": {"port": 6969, "api_keys": ["sk-local-test"]},
        "admin": {"password_enabled": False, "password": "plain-admin-password"},
        "error_prevention": {"enabled": True},
        "error_prevention_state": {"prov-alpha/alpha-1/timeout": {"streak": 1}},
    }


def test_sqlite_store_wal_mode_and_lossless_roundtrip(tmp_path):
    """SQLite store runs in WAL mode, encrypts secrets at rest, and round-trips losslessly."""
    db_path = str(tmp_path / "bsl_state.db")
    store = SQLiteConfigStore(db_path)
    try:
        # Verify WAL journal mode
        raw_conn = sqlite3.connect(db_path)
        try:
            mode = raw_conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            raw_conn.close()

        cfg = _sample_config()
        rev = store.save_full_config(cfg)
        assert rev >= 1

        # Secrets MUST be encrypted at rest in SQLite
        enc_loaded = store.load_full_config(decrypt=False)
        assert crypto.is_encrypted(enc_loaded["providers"]["prov-alpha"]["connections"][0]["api_key"])
        assert crypto.is_encrypted(enc_loaded["providers"]["prov-beta"]["connections"][0]["refresh_token"])
        assert crypto.is_encrypted(enc_loaded["admin"]["password"])

        # Decrypted round-trip preserves Class B duplicates, models, and all sections
        dec_loaded = store.load_full_config(decrypt=True)
        alpha_conns = dec_loaded["providers"]["prov-alpha"]["connections"]
        assert len(alpha_conns) == 2
        assert alpha_conns[0]["name"] == "Shared Name"
        assert alpha_conns[1]["name"] == "Shared Name"
        assert alpha_conns[0]["api_key"] == "sk-alpha-key-1"
        assert alpha_conns[1]["api_key"] == "sk-alpha-key-2"
        assert len(dec_loaded["providers"]["prov-beta"]["models"]) == 40
        assert dec_loaded["admin"]["password"] == "plain-admin-password"
        assert dec_loaded["error_prevention_state"] == cfg["error_prevention_state"]
        assert dec_loaded["combos"] == cfg["combos"]
    finally:
        store.close()


def test_sqlite_vs_yaml_freshness_hand_edit_vs_crash_durability(tmp_path):
    """Hand-edited YAML re-imports cleanly; unflushed SQLite crash-durability wins over stale YAML."""
    yaml_path = str(tmp_path / "config.yaml")
    db_path = str(tmp_path / "bsl_state.db")
    cfg = _sample_config()
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh, Dumper=cs._YAML_DUMPER, sort_keys=False)

    store = SQLiteConfigStore(db_path)
    try:
        assert store.should_import_yaml(yaml_path) is True
        store.save_full_config(cfg, yaml_sync_path=yaml_path)
        assert store.should_import_yaml(yaml_path) is False

        # Crash scenario: SQLite updated, YAML not yet mirrored -> SQLite stays authoritative
        store.patch_provider("prov-alpha", {"base_url": "https://new.alpha.example/v1"})
        assert store.should_import_yaml(yaml_path) is False

        # Hand-edit scenario: user modifies config.yaml AFTER last SQLite write -> re-import!
        time.sleep(0.02)
        cfg["providers"]["prov-alpha"]["base_url"] = "https://hand-edited.example/v1"
        with open(yaml_path, "w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh, Dumper=cs._YAML_DUMPER, sort_keys=False)
        # Ensure mtime_ns is strictly greater than last_db_write_ns even on coarse filesystems
        future_ns = time.time_ns() + 2_000_000_000
        os.utime(yaml_path, ns=(future_ns, future_ns))
        assert store.should_import_yaml(yaml_path) is True
    finally:
        store.close()


def test_sqlite_high_concurrency_mixed_writes_zero_lost_updates(tmp_path):
    """20 concurrent workers mutating providers, connections, models, and AEP state lose zero writes."""
    db_path = str(tmp_path / "bsl_state.db")
    store = SQLiteConfigStore(db_path)
    try:
        store.save_full_config(_sample_config())

        def _worker(i: int):
            if i % 4 == 0:
                store.add_connection(
                    "prov-alpha",
                    {"id": f"c-conc-{i}", "name": f"Conc {i}", "api_key": f"sk-conc-{i}"},
                )
            elif i % 4 == 1:
                store.patch_model("prov-beta", f"beta-m-{i}", {"enabled": False, "tag": f"w-{i}"})
            elif i % 4 == 2:
                store.upsert_error_prevention_entry(f"prov-beta/beta-m-{i}/429", {"streak": i})
            else:
                store.patch_provider("prov-alpha", {f"custom_flag_{i}": True})

        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(_worker, i) for i in range(20)]
            for f in futs:
                f.result()

        loaded = store.load_full_config(decrypt=True)
        conn_ids = {c["id"] for c in loaded["providers"]["prov-alpha"]["connections"]}
        for i in range(0, 20, 4):
            assert f"c-conc-{i}" in conn_ids
        beta_by_id = {m["id"]: m for m in loaded["providers"]["prov-beta"]["models"]}
        for i in range(1, 20, 4):
            assert beta_by_id[f"beta-m-{i}"]["enabled"] is False
            assert beta_by_id[f"beta-m-{i}"]["tag"] == f"w-{i}"
        ep_state = loaded["error_prevention_state"]
        for i in range(2, 20, 4):
            assert ep_state[f"prov-beta/beta-m-{i}/429"] == {"streak": i}
        for i in range(3, 20, 4):
            assert loaded["providers"]["prov-alpha"][f"custom_flag_{i}"] is True
    finally:
        store.close()


def test_granular_patch_rest_endpoints_full_lifecycle(tmp_path, monkeypatch):
    """End-to-end HTTP verification of all Phase 2 granular provider/connection/model/settings routes."""
    cfg_path = str(tmp_path / "config.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    saved = cs.get_config()
    reset_state_store_cache()

    async def _run():
        cfg = _sample_config()
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)
        get_state_store(cfg_path).save_full_config(cfg, yaml_sync_path=cfg_path)

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55560))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            # 1. Storage status
            st = await client.get("/api/storage/status")
            assert st.status_code == 200
            st_data = st.json()
            assert st_data["backend"] == "sqlite"
            assert st_data["counts"]["providers"] == 2
            assert st_data["counts"]["models"] == 42

            # 2. Get provider without models + lazy models endpoint
            p_light = await client.get("/api/providers/prov-alpha?include_models=0")
            assert p_light.status_code == 200
            rev1 = p_light.json()["rev"]
            assert "models" not in p_light.json()["provider"]

            p_mods = await client.get("/api/providers/prov-alpha/models")
            assert p_mods.status_code == 200
            assert len(p_mods.json()["models"]) == 2

            # 3. PATCH provider with valid expected_rev -> 200; stale expected_rev -> 409
            r_ok = await client.patch(
                "/api/providers/prov-alpha",
                json={"base_url": "https://fast.alpha.example/v1", "expected_rev": rev1},
            )
            assert r_ok.status_code == 200
            rev2 = r_ok.json()["rev"]
            assert rev2 == rev1 + 1
            assert cs.get_config()["providers"]["prov-alpha"]["base_url"] == "https://fast.alpha.example/v1"

            r_conflict = await client.patch(
                "/api/providers/prov-alpha",
                json={"base_url": "https://stale.example/v1", "expected_rev": rev1},
            )
            assert r_conflict.status_code == 409
            assert r_conflict.json()["conflict"] is True
            assert r_conflict.json()["current_rev"] == rev2

            # 4. Connection CRUD + blank-key protection + reorder
            r_add = await client.post(
                "/api/providers/prov-alpha/connections",
                json={"name": "Key 3", "api_key": "sk-alpha-key-3", "enabled": True},
            )
            assert r_add.status_code == 201
            new_cid = r_add.json()["connection"]["id"]
            assert len(cs.get_config()["providers"]["prov-alpha"]["connections"]) == 3

            # Blank api_key must NOT wipe existing key
            r_patch_c = await client.patch(
                f"/api/providers/prov-alpha/connections/{new_cid}",
                json={"name": "Key 3 Renamed", "api_key": ""},
            )
            assert r_patch_c.status_code == 200
            assert r_patch_c.json()["connection"]["name"] == "Key 3 Renamed"
            assert r_patch_c.json()["connection"]["api_key"] == "sk-alpha-key-3"

            r_reord = await client.post(
                "/api/providers/prov-alpha/connections/reorder",
                json={"order": [new_cid, "c-a2", "c-a1"]},
            )
            assert r_reord.status_code == 200
            assert [c["id"] for c in r_reord.json()["connections"]] == [new_cid, "c-a2", "c-a1"]

            r_del_c = await client.delete(f"/api/providers/prov-alpha/connections/{new_cid}")
            assert r_del_c.status_code == 200
            assert len(cs.get_config()["providers"]["prov-alpha"]["connections"]) == 2

            # 5. Model toggle with slash in model ID (both body & path routes)
            r_m_body = await client.patch(
                "/api/providers/prov-alpha/model",
                json={"id": "anthropic/claude-opus-4-6", "enabled": False},
            )
            assert r_m_body.status_code == 200
            assert r_m_body.json()["model"]["enabled"] is False

            r_m_path = await client.patch(
                "/api/providers/prov-alpha/models/anthropic/claude-opus-4-6",
                json={"enabled": True},
            )
            assert r_m_path.status_code == 200
            assert r_m_path.json()["model"]["enabled"] is True

            # Upsert + delete model
            r_m_up = await client.post(
                "/api/providers/prov-alpha/models",
                json={"id": "vendor/new-model-v1", "enabled": True},
            )
            assert r_m_up.status_code == 200
            r_m_del = await client.delete("/api/providers/prov-alpha/model?id=vendor/new-model-v1")
            assert r_m_del.status_code == 200

            # 6. Create + delete new provider
            r_new_p = await client.post(
                "/api/providers",
                json={"id": "prov-gamma", "type": "apikey", "format": "openai", "base_url": "https://gamma.example/v1"},
            )
            assert r_new_p.status_code == 201
            assert "prov-gamma" in cs.get_config()["providers"]
            r_del_p = await client.delete("/api/providers/prov-gamma")
            assert r_del_p.status_code == 200
            assert "prov-gamma" not in cs.get_config()["providers"]

            # 7. Settings section PATCH + YAML mirror flush + export
            r_sec = await client.patch("/api/settings/tools", json={"web_search": {"enabled": False}})
            assert r_sec.status_code == 200
            assert cs.get_config()["tools"]["web_search"]["enabled"] is False

            r_flush = await client.post("/api/storage/flush-yaml")
            assert r_flush.status_code == 200
            assert r_flush.json()["ok"] is True

            r_exp = await client.get("/api/config/export.yaml")
            assert r_exp.status_code == 200
            exported = yaml.load(r_exp.text, Loader=cs._YAML_LOADER)
            assert exported["providers"]["prov-alpha"]["base_url"] == "https://fast.alpha.example/v1"
            assert exported["tools"]["web_search"]["enabled"] is False

    try:
        asyncio.run(_run())
    finally:
        yaml_mirror.cancel()
        reset_state_store_cache()
        cs.replace_config(saved)


def test_yaml_rollback_mode_keeps_patch_endpoints_working(tmp_path, monkeypatch):
    """With BSL_STORAGE_BACKEND=yaml, granular PATCH endpoints fall back cleanly to YAML."""
    cfg_path = str(tmp_path / "config.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", "yaml")
    saved = cs.get_config()

    async def _run():
        cfg = _sample_config()
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55561))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            st = await client.get("/api/storage/status")
            assert st.json()["backend"] == "yaml"

            r = await client.patch("/api/providers/prov-alpha", json={"base_url": "https://yaml-fallback.example/v1"})
            assert r.status_code == 200
            assert cs.get_config()["providers"]["prov-alpha"]["base_url"] == "https://yaml-fallback.example/v1"

            r_m = await client.patch(
                "/api/providers/prov-alpha/model",
                json={"id": "alpha-1", "enabled": False},
            )
            assert r_m.status_code == 200
            alpha_models = {m["id"]: m for m in cs.get_config()["providers"]["prov-alpha"]["models"]}
            assert alpha_models["alpha-1"]["enabled"] is False

    try:
        asyncio.run(_run())
    finally:
        cs.replace_config(saved)


@pytest.mark.parametrize("backend", ["sqlite", "yaml"])
def test_connection_indexes_kept_in_sync_on_add_reorder_delete(tmp_path, monkeypatch, backend):
    """Adding, reordering, and deleting connections keeps model.connection_indexes accurate."""
    cfg_path = str(tmp_path / f"config_{backend}.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", backend)
    saved = cs.get_config()
    reset_state_store_cache()

    async def _run():
        cfg = _sample_config()
        cfg["providers"]["prov-alpha"]["models"][0]["connection_indexes"] = [0]
        cfg["providers"]["prov-alpha"]["models"][1]["connection_indexes"] = [0, 1]
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)
        if backend == "sqlite":
            get_state_store(cfg_path).save_full_config(cfg, yaml_sync_path=cfg_path)

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55562))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            # Add 3rd connection (index 2) -> both models extend allow-list with 2
            r_add = await client.post(
                "/api/providers/prov-alpha/connections",
                json={"id": "c-a3", "name": "Key 3", "api_key": "sk-alpha-key-3", "enabled": True},
            )
            assert r_add.status_code == 201
            m_by_id = {m["id"]: m for m in cs.get_config()["providers"]["prov-alpha"]["models"]}
            assert m_by_id["alpha-1"]["connection_indexes"] == [0, 2]
            assert m_by_id["anthropic/claude-opus-4-6"]["connection_indexes"] == [0, 1, 2]

            # Reorder [c-a3 (2), c-a1 (0), c-a2 (1)] -> old 0->1, old 1->2, old 2->0
            r_re = await client.post(
                "/api/providers/prov-alpha/connections/reorder",
                json={"order": ["c-a3", "c-a1", "c-a2"]},
            )
            assert r_re.status_code == 200
            m_by_id = {m["id"]: m for m in cs.get_config()["providers"]["prov-alpha"]["models"]}
            assert m_by_id["alpha-1"]["connection_indexes"] == [1, 0]
            assert m_by_id["anthropic/claude-opus-4-6"]["connection_indexes"] == [1, 2, 0]

            # Delete index 1 (c-a1) -> index 1 dropped, index 2 decremented to 1
            r_del = await client.delete("/api/providers/prov-alpha/connections/c-a1")
            assert r_del.status_code == 200
            m_by_id = {m["id"]: m for m in cs.get_config()["providers"]["prov-alpha"]["models"]}
            assert m_by_id["alpha-1"]["connection_indexes"] == [0]
            assert m_by_id["anthropic/claude-opus-4-6"]["connection_indexes"] == [1, 0]

    try:
        asyncio.run(_run())
    finally:
        yaml_mirror.cancel()
        reset_state_store_cache()
        cs.replace_config(saved)


def test_patch_provider_proxy_propagation_and_nullable_fields(tmp_path, monkeypatch):
    """PATCH /api/providers/{id} propagates proxy_url to connections and clears nullable fields."""
    cfg_path = str(tmp_path / "config_proxy.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", "sqlite")
    saved = cs.get_config()
    reset_state_store_cache()

    async def _run():
        cfg = _sample_config()
        cfg["providers"]["prov-alpha"]["header_profile"] = "custom"
        cfg["providers"]["prov-alpha"]["header_custom"] = {"X-Test": "1"}
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)
        get_state_store(cfg_path).save_full_config(cfg, yaml_sync_path=cfg_path)

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55563))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            r_set = await client.patch(
                "/api/providers/prov-alpha",
                json={
                    "proxy_url": "http://127.0.0.1:8888",
                    "header_profile": "default",
                    "header_custom": None,
                    "_propagate_proxy": True,
                },
            )
            assert r_set.status_code == 200
            prov = cs.get_config()["providers"]["prov-alpha"]
            assert prov["proxy_url"] == "http://127.0.0.1:8888"
            assert "header_custom" not in prov
            assert "_propagate_proxy" not in prov
            assert all(c.get("proxy_url") == "http://127.0.0.1:8888" for c in prov["connections"])

            r_clr = await client.patch(
                "/api/providers/prov-alpha",
                json={"proxy_url": None, "auto_proxy_hub": None, "_propagate_proxy": True},
            )
            assert r_clr.status_code == 200
            prov2 = cs.get_config()["providers"]["prov-alpha"]
            assert "proxy_url" not in prov2
            assert all("proxy_url" not in c for c in prov2["connections"])

    try:
        asyncio.run(_run())
    finally:
        yaml_mirror.cancel()
        reset_state_store_cache()
        cs.replace_config(saved)


def test_frontend_app_js_uses_granular_patch_endpoints_and_guards_autosave():
    """Verify app/static/app.js wires provider/connection/model mutations to Phase 2 PATCH API."""
    app_js_path = os.path.join(main._REPO_ROOT, "app", "static", "app.js")
    with open(app_js_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    assert "function _granularRequest(" in src
    assert "function _enqueueSaveTask(" in src
    assert "function _extractProviderIdForExpectedRev(" in src
    assert "async function _patchProviderModel(" in src
    assert "/api/providers/${pid}/model" in src
    assert "/api/providers/${encodeURIComponent(providerId)}/models/bulk" in src
    assert "/api/providers/${encodeURIComponent(providerId)}/connections/reorder" in src
    assert "/api/settings/tools" in src
    assert "e.target.closest('[data-granular-save], [data-no-autosave]')" in src


@pytest.mark.parametrize("backend", ["sqlite", "yaml"])
def test_numeric_conn_ref_proxy_patch_null_secret_guard_and_slash_id(tmp_path, monkeypatch, backend):
    """Audit regressions B1, B8, B9: numeric conn_ref proxy_url targets exact index,
    null api_key never wipes existing secret, and conn_ref with '/' routes cleanly."""
    import app.proxy_hub_bridge as phb

    cfg_path = str(tmp_path / f"config_b1_{backend}.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", backend)
    saved = cs.get_config()
    reset_state_store_cache()

    def _fake_alloc(provider_id, conns, config=None, auto_assign_unconfigured=False):
        for idx, c in enumerate(conns):
            if isinstance(c, dict) and str(c.get("proxy_url") or "").startswith("proxyhub://"):
                c["proxy_lane_meta"] = {"lane_id": f"lane-{idx}"}
        return True

    monkeypatch.setattr(phb, "allocate_provider_lanes", _fake_alloc)

    async def _run():
        cfg = _sample_config()
        # 3 legacy id-less connections + 1 slash-id connection
        cfg["providers"]["prov-alpha"]["connections"] = [
            {"name": "Legacy 0", "api_key": "sk-leg-0", "proxy_url": "http://127.0.0.1:8000", "enabled": True},
            {"name": "Legacy 1", "api_key": "sk-leg-1", "proxy_url": "http://127.0.0.1:8001", "enabled": True},
            {"name": "Legacy 2", "api_key": "sk-leg-2", "proxy_url": "http://127.0.0.1:8002", "enabled": True},
            {"id": "team/conn-slash-3", "name": "Slash ID", "api_key": "sk-slash-3", "enabled": True},
        ]
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)
        if backend == "sqlite":
            get_state_store(cfg_path).save_full_config(cfg, yaml_sync_path=cfg_path)

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55564))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            # B1: Patch connection index "2" with unified proxyhub://auto -> must NOT copy conn[0]'s proxy!
            r_p2 = await client.patch(
                "/api/providers/prov-alpha/connections/2",
                json={"proxy_url": "proxyhub://auto", "api_key": None},
            )
            assert r_p2.status_code == 200
            conns = cs.get_config()["providers"]["prov-alpha"]["connections"]
            assert conns[0]["proxy_url"] == "http://127.0.0.1:8000"
            assert conns[1]["proxy_url"] == "http://127.0.0.1:8001"
            assert conns[2]["proxy_url"] == "proxyhub://auto"
            assert conns[2]["proxy_lane_meta"] == {"lane_id": "lane-2"}
            # B8: api_key=None must NOT wipe sk-leg-2
            assert conns[2]["api_key"] == "sk-leg-2"

            # B9: Slash in conn_ref works for both PATCH and DELETE
            r_sl = await client.patch(
                "/api/providers/prov-alpha/connections/team/conn-slash-3",
                json={"name": "Slash Updated", "api_key": None},
            )
            assert r_sl.status_code == 200
            assert r_sl.json()["connection"]["name"] == "Slash Updated"
            assert r_sl.json()["connection"]["api_key"] == "sk-slash-3"

            r_del_sl = await client.delete("/api/providers/prov-alpha/connections/team/conn-slash-3")
            assert r_del_sl.status_code == 200
            assert len(cs.get_config()["providers"]["prov-alpha"]["connections"]) == 3

    try:
        asyncio.run(_run())
    finally:
        yaml_mirror.cancel()
        reset_state_store_cache()
        cs.replace_config(saved)


def test_patch_settings_combos_reconciles_aliases_and_prevents_cache_aliasing(tmp_path, monkeypatch):
    """Audit regressions B2 & B4: PATCH /api/settings/combos persists reconciled aliases
    to SQLite without mutating _decrypted_cache prematurely; key 'value' in aliases is not misparsed."""
    cfg_path = str(tmp_path / "config_b2.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", "sqlite")
    saved = cs.get_config()
    reset_state_store_cache()

    async def _run():
        cfg = _sample_config()
        cfg["combos"] = [{"alias": "combo-old", "strategy": "priority", "chain": ["prov-alpha/alpha-1"]}]
        cfg["aliases"] = {"default": "combo-old"}
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)
        store = get_state_store(cfg_path)
        store.save_full_config(cfg, yaml_sync_path=cfg_path)

        # Verify cache isolation on patch_section_cached / patch_provider_cached
        ext_tools = {"web_search": {"enabled": True}}
        cs.patch_section_cached("tools", ext_tools)
        ext_tools["web_search"]["enabled"] = False
        assert cs.get_config()["tools"]["web_search"]["enabled"] is True

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55565))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            # B2: Rename combo 'combo-old' -> 'combo-new' (same length 1 -> auto-detected rename)
            r_c = await client.patch(
                "/api/settings/combos",
                json={"value": [{"alias": "combo-new", "strategy": "priority", "chain": ["prov-alpha/alpha-1"]}]},
            )
            assert r_c.status_code == 200
            assert cs.get_config()["aliases"]["default"] == "combo-new"
            # Must ALSO be persisted in SQLite, not just in memory!
            db_reloaded = store.load_full_config(decrypt=True)
            assert db_reloaded["aliases"]["default"] == "combo-new"

            # B4: Key literally named "value" in a dict section (aliases) must NOT unwrap as envelope
            r_al = await client.patch(
                "/api/settings/aliases",
                json={"value": "prov-alpha/alpha-1"},
            )
            assert r_al.status_code == 200
            assert isinstance(cs.get_config()["aliases"], dict)
            assert cs.get_config()["aliases"]["value"] == "prov-alpha/alpha-1"
            assert cs.get_config()["aliases"]["default"] == "combo-new"

    try:
        asyncio.run(_run())
    finally:
        yaml_mirror.cancel()
        reset_state_store_cache()
        cs.replace_config(saved)


def test_error_prevention_runtime_writes_do_not_shadow_external_yaml_edits(tmp_path):
    """Audit regression B3: volatile error_prevention_state writes must NOT advance
    last_db_write_ns and shadow an operator's external hand-edit to config.yaml."""
    yaml_path = str(tmp_path / "config_b3.yaml")
    db_path = str(tmp_path / "bsl_state_b3.db")
    cfg = _sample_config()
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.dump(cfg, fh, Dumper=cs._YAML_DUMPER, sort_keys=False)

    store = SQLiteConfigStore(db_path)
    try:
        store.save_full_config(cfg, yaml_sync_path=yaml_path)
        assert store.should_import_yaml(yaml_path) is False

        # Operator hand-edits config.yaml on disk (strictly newer than initial sync)
        cfg["providers"]["prov-alpha"]["base_url"] = "https://operator-edited.example/v1"
        with open(yaml_path, "w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh, Dumper=cs._YAML_DUMPER, sort_keys=False)
        edit_ns = time.time_ns() + 50_000_000
        os.utime(yaml_path, ns=(edit_ns, edit_ns))

        # Wait past edit_ns and fire volatile runtime AEP writes
        time.sleep(0.08)
        store.upsert_error_prevention_entry("prov-beta/beta-m-1/429", {"streak": 3})
        store.clear_error_prevention_state()

        # SQLite MUST still detect the external config.yaml hand-edit on restart!
        assert store.should_import_yaml(yaml_path) is True
    finally:
        store.close()


def test_yaml_mirror_debounced_timer_and_empty_providers_flush(tmp_path, monkeypatch):
    """Audit regression B5 + timer coverage: YamlMirrorCoordinator coalesces rapid schedule()
    calls via real threading.Timer and flushes cleanly even when providers dict is empty."""
    from app.storage.yaml_mirror import YamlMirrorCoordinator

    target_yaml = tmp_path / "debounced_mirror.yaml"
    monkeypatch.setenv("BSL_YAML_MIRROR_ALLOW_TIMER_IN_TESTS", "1")
    monkeypatch.setenv("BSL_YAML_MIRROR_DEBOUNCE_S", "0.12")

    persisted_snapshots = []
    current_snap = {"providers": {"p1": {"type": "apikey"}}}

    def _persist(snap):
        persisted_snapshots.append(dict(snap))
        target_yaml.write_text(yaml.dump(snap, sort_keys=False), encoding="utf-8")

    coord = YamlMirrorCoordinator()
    coord.configure(
        persist_fn=_persist,
        get_config_fn=lambda: current_snap,
        yaml_path_fn=lambda: str(target_yaml),
    )
    try:
        # 4 rapid schedule() calls within debounce window -> coalesced into 1 write
        for _ in range(4):
            coord.schedule()
            time.sleep(0.02)
        assert coord.status()["pending"] is True

        deadline = time.time() + 2.0
        while coord.status()["pending"] and time.time() < deadline:
            time.sleep(0.03)

        assert coord.status()["pending"] is False
        assert len(persisted_snapshots) == 1
        assert target_yaml.exists()

        # Deleting the last provider (providers == {}) still flushes and clears _dirty
        current_snap = {"providers": {}}
        coord.schedule()
        assert coord.flush_now() is True
        assert coord.status()["pending"] is False
        assert len(persisted_snapshots) == 2
        assert persisted_snapshots[-1]["providers"] == {}
    finally:
        coord.cancel()


@pytest.mark.parametrize("backend", ["sqlite", "yaml"])
def test_delete_connection_shifts_oauth_quota_and_duplicate_id_reorder_preserves_rows(tmp_path, monkeypatch, backend):
    """Audit regressions B6 & B7: deleting a connection shifts/evicts _OAUTH_QUOTA indices
    in both SQLite & YAML modes, and reorder_connections never drops duplicate conn_ids."""
    cfg_path = str(tmp_path / f"config_b6_{backend}.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", backend)
    saved = cs.get_config()
    saved_quota = dict(main._OAUTH_QUOTA)
    reset_state_store_cache()

    async def _run():
        cfg = _sample_config()
        cfg["providers"]["prov-beta"]["connections"] = [
            {"id": "dup-id", "name": "Acct 0", "email": "a0@example.com", "api_key": "k0", "enabled": True},
            {"id": "mid-id", "name": "Acct 1", "email": "a1@example.com", "api_key": "k1", "enabled": True},
            {"id": "dup-id", "name": "Acct 2", "email": "a2@example.com", "api_key": "k2", "enabled": True},
        ]
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)
        if backend == "sqlite":
            get_state_store(cfg_path).save_full_config(cfg, yaml_sync_path=cfg_path)

        main._OAUTH_QUOTA["prov-beta"] = {0: {"pct": 90}, 1: {"pct": 10}, 2: {"pct": 75}}

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55566))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            # B7: Reorder with duplicate 'dup-id' preserves all 3 distinct rows
            r_re = await client.post(
                "/api/providers/prov-beta/connections/reorder",
                json={"order": ["dup-id", "dup-id", "mid-id"]},
            )
            assert r_re.status_code == 200
            names = [c["name"] for c in r_re.json()["connections"]]
            assert names == ["Acct 0", "Acct 2", "Acct 1"]
            # Quota followed Acct 0->0 (90), Acct 2->1 (75), Acct 1->2 (10)
            assert main._OAUTH_QUOTA["prov-beta"] == {0: {"pct": 90}, 1: {"pct": 75}, 2: {"pct": 10}}

            # B6: Delete index 1 (Acct 2, currently at idx 1) -> idx 2 (Acct 1, pct 10) shifts to idx 1!
            r_del = await client.delete("/api/providers/prov-beta/connections/1")
            assert r_del.status_code == 200
            rem_names = [c["name"] for c in cs.get_config()["providers"]["prov-beta"]["connections"]]
            assert rem_names == ["Acct 0", "Acct 1"]
            assert main._OAUTH_QUOTA["prov-beta"] == {0: {"pct": 90}, 1: {"pct": 10}}

    try:
        asyncio.run(_run())
    finally:
        yaml_mirror.cancel()
        reset_state_store_cache()
        main._OAUTH_QUOTA.clear()
        main._OAUTH_QUOTA.update(saved_quota)
        cs.replace_config(saved)


def test_admin_auth_enforced_across_all_phase2_routes(tmp_path, monkeypatch):
    """Audit REQ-4 security gate: when admin.password_enabled is True, every Phase 2
    route rejects unauthenticated calls with 401 and accepts valid bsl_admin_session."""
    cfg_path = str(tmp_path / "config_auth.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    monkeypatch.setenv("BSL_STORAGE_BACKEND", "sqlite")
    saved = cs.get_config()
    reset_state_store_cache()

    async def _run():
        cfg = _sample_config()
        cfg["admin"] = {"password_enabled": True, "password": "audit-secret-password"}
        cs.replace_config(cfg)
        main._persist_config_snapshot(cfg)
        get_state_store(cfg_path).save_full_config(cfg, yaml_sync_path=cfg_path)

        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55567))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            protected_calls = [
                ("GET", "/api/storage/status", None),
                ("POST", "/api/storage/flush-yaml", {}),
                ("GET", "/api/config/export.yaml", None),
                ("GET", "/api/providers/prov-alpha", None),
                ("GET", "/api/providers/prov-alpha/models", None),
                ("POST", "/api/providers", {"id": "p-unauth"}),
                ("PATCH", "/api/providers/prov-alpha", {"enabled": False}),
                ("DELETE", "/api/providers/prov-alpha", None),
                ("POST", "/api/providers/prov-alpha/connections", {"api_key": "k"}),
                ("PATCH", "/api/providers/prov-alpha/connections/c-a1", {"enabled": False}),
                ("DELETE", "/api/providers/prov-alpha/connections/c-a1", None),
                ("POST", "/api/providers/prov-alpha/connections/reorder", {"order": []}),
                ("PATCH", "/api/providers/prov-alpha/model", {"id": "alpha-1", "enabled": False}),
                ("PATCH", "/api/settings/tools", {"web_search": {"enabled": False}}),
            ]
            for method, path, payload in protected_calls:
                resp = await client.request(method, path, json=payload) if payload is not None else await client.request(method, path)
                assert resp.status_code == 401, f"{method} {path} returned {resp.status_code} without auth!"

            # Issue valid admin session and verify access succeeds
            token = main._create_admin_session()
            try:
                authed_resp = await client.get(
                    "/api/storage/status",
                    cookies={"bsl_admin_session": token},
                )
                assert authed_resp.status_code == 200
                assert "provider_revs" in authed_resp.json()
            finally:
                main._invalidate_admin_session(token)

    try:
        asyncio.run(_run())
    finally:
        yaml_mirror.cancel()
        reset_state_store_cache()
        cs.replace_config(saved)


def test_audit_init_config_fresh_bootstrap_and_missing_explicit_path_no_orphan_db(tmp_path, monkeypatch):
    """Audit regression:
    1) After an earlier SQLite store is initialized, overriding BSL_CONFIG_PATH to a fresh
       directory and calling init_config(None) still bootstraps config.yaml + sibling bsl_state.db.
    2) Calling init_config(explicit_missing_path) raises FileNotFoundError WITHOUT creating
       an orphan bsl_state.db or directory on disk.
    """
    saved = cs.get_config()
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    seed_cfg = seed_dir / "config.yaml"
    seed_cfg.write_text("admin:\n  password_enabled: false\n  password: seed-pw\nproviders: {}\n", encoding="utf-8")

    try:
        # Warm up an initialized SQLite store first (simulating earlier tests in a suite).
        cs.init_config(str(seed_cfg))
        assert (seed_dir / "bsl_state.db").exists()

        # 1) Fresh BSL_CONFIG_PATH bootstrap must create missing_cfg + its own bsl_state.db.
        fresh_cfg = tmp_path / "fresh_subdir" / "config.yaml"
        monkeypatch.setenv("BSL_CONFIG_PATH", str(fresh_cfg))
        cs.init_config(None)
        assert fresh_cfg.exists()
        assert (tmp_path / "fresh_subdir" / "bsl_state.db").exists()
        assert cs.get_config()["admin"]["password"] == "123456"

        # 2) Explicit missing path must fail cleanly with zero orphan DB / directory created.
        missing_explicit_dir = tmp_path / "never_created_dir"
        with pytest.raises(FileNotFoundError):
            cs.init_config(str(missing_explicit_dir / "missing.yaml"))
        assert not missing_explicit_dir.exists()
    finally:
        reset_state_store_cache()
        cs.replace_config(saved)

