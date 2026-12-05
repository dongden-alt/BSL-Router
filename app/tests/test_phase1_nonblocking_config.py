"""Phase 1 regression tests: non-blocking config persistence, C-accelerated YAML,
pure ASGI middleware stack, and concurrent write serialization.

Verifies the root-cause fixes for:
  1. Frequent connection resets during SSE/streaming (event loop blocked by
     multi-second pure-Python YAML dumps + BaseHTTPMiddleware stream buffering).
  2. Slow and frequently failing provider-settings saves (triple pure-Python
     YAML parse/dump, full-config deepcopy, concurrent unlocked writes).
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx
import pytest
import yaml
from starlette.middleware.base import BaseHTTPMiddleware

import app.config_state as cs
import app.crypto as crypto
import app.main as main
import app.oauth as oauth


def test_clone_config_for_encryption_isolates_secrets_without_deep_copying_models():
    """clone_config_for_encryption must copy secret branches without deepcopying models."""
    models = [{"id": f"m-{i}", "enabled": True} for i in range(50)]
    orig = {
        "providers": {
            "p1": {
                "api_key": "sk-legacy-secret",
                "connections": [
                    {
                        "id": "c1",
                        "name": "Conn 1",
                        "api_key": "sk-conn-secret",
                        "refresh_token": "rt-secret",
                        "access_token": "at-secret",
                    }
                ],
                "models": models,
            }
        },
        "admin": {"password_enabled": True, "password": "plain-password"},
        "combos": [{"name": "c", "chain": ["p1/m-0"]}],
    }

    cloned = crypto.clone_config_for_encryption(orig)
    assert cloned["providers"]["p1"]["models"] is models
    assert cloned["combos"] is orig["combos"]

    encrypted = crypto.encrypt_config_secrets(cloned)
    # Encrypted copy has enc: values
    assert crypto.is_encrypted(encrypted["providers"]["p1"]["api_key"])
    assert crypto.is_encrypted(encrypted["providers"]["p1"]["connections"][0]["api_key"])
    assert crypto.is_encrypted(encrypted["providers"]["p1"]["connections"][0]["refresh_token"])
    assert crypto.is_encrypted(encrypted["providers"]["p1"]["connections"][0]["access_token"])
    assert crypto.is_encrypted(encrypted["admin"]["password"])

    # Original caller dict remains untouched plaintext
    assert orig["providers"]["p1"]["api_key"] == "sk-legacy-secret"
    assert orig["providers"]["p1"]["connections"][0]["api_key"] == "sk-conn-secret"
    assert orig["providers"]["p1"]["connections"][0]["refresh_token"] == "rt-secret"
    assert orig["providers"]["p1"]["connections"][0]["access_token"] == "at-secret"
    assert orig["admin"]["password"] == "plain-password"


def test_app_middleware_stack_has_no_base_http_middleware():
    """Live ASGI stack must not use Starlette BaseHTTPMiddleware (stream disconnect crash vector)."""
    offenders = [
        m for m in main.app.user_middleware
        if m.cls is BaseHTTPMiddleware or (isinstance(m.cls, type) and issubclass(m.cls, BaseHTTPMiddleware))
    ]
    assert not offenders, f"Found BaseHTTPMiddleware in app.user_middleware: {offenders}"

    cls_names = [getattr(m.cls, "__name__", str(m.cls)) for m in main.app.user_middleware]
    assert "AdminAuthASGIMiddleware" in cls_names
    assert "PoolAuthASGIMiddleware" in cls_names


def test_yaml_c_accelerators_selected_when_available():
    """config_state must pick CSafeLoader/CSafeDumper whenever libyaml is installed."""
    if hasattr(yaml, "CSafeLoader"):
        assert cs._YAML_LOADER is yaml.CSafeLoader
    if hasattr(yaml, "CSafeDumper"):
        assert cs._YAML_DUMPER is yaml.CSafeDumper


def test_admin_auth_asgi_middleware_gates_api_and_sets_loopback_close():
    """Pure ASGI AdminAuthASGIMiddleware enforces auth on /api/* and sets Connection: close on loopback."""
    async def _run():
        saved = cs.get_config()
        try:
            cs.replace_config({
                "providers": {"p1": {"connections": [{"id": "c1", "name": "k", "api_key": "sk-1"}]}},
                "admin": {"password_enabled": True, "password": "secret"},
            })
            transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55555))
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
                r_health = await client.get("/health")
                assert r_health.status_code == 200
                assert r_health.headers.get("connection", "").lower() == "close"

                r_api = await client.get("/api/config")
                assert r_api.status_code == 401
                assert r_api.json().get("auth_required") is True
        finally:
            cs.replace_config(saved)

    asyncio.run(_run())


def test_post_api_config_does_not_block_event_loop_health_probes(tmp_path, monkeypatch):
    """While POST /api/config is persisting to disk, /health must remain responsive on the event loop."""
    cfg_path = str(tmp_path / "config.yaml")
    saved = cs.get_config()
    base_cfg = {
        "providers": {
            "p1": {
                "type": "apikey",
                "connections": [{"id": "c1", "name": "Conn 1", "api_key": "sk-test-1"}],
                "models": [{"id": "m1", "enabled": True}],
            }
        },
        "admin": {"password_enabled": False, "password": ""},
    }
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    orig_persist = main._persist_config_snapshot

    persist_entered = threading.Event()

    def _slow_persist(updated_config: dict) -> None:
        persist_entered.set()
        time.sleep(0.25)
        orig_persist(updated_config)

    monkeypatch.setattr(main, "_persist_config_snapshot", _slow_persist)

    async def _run():
        cs.replace_config(base_cfg)
        orig_persist(base_cfg)
        transport = httpx.ASGITransport(app=main.app, client=("127.0.0.1", 55556))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:6969") as client:
            save_task = asyncio.create_task(client.post("/api/config", json=base_cfg))
            # Wait until worker thread actually enters the slow persist
            deadline = time.perf_counter() + 2.0
            while not persist_entered.is_set() and time.perf_counter() < deadline:
                await asyncio.sleep(0.005)
            assert persist_entered.is_set(), "POST /api/config never reached _persist_config_snapshot"

            # Fire /health while the persist thread is sleeping 250ms
            t0 = time.perf_counter()
            health_resp = await client.get("/health")
            health_ms = (time.perf_counter() - t0) * 1000.0

            save_resp = await save_task
            assert health_resp.status_code == 200
            assert save_resp.status_code == 200
            assert health_ms < 120.0, f"/health was blocked by config save ({health_ms:.1f}ms)"

    try:
        asyncio.run(_run())
    finally:
        cs.replace_config(saved)


def test_concurrent_config_writes_serialized_without_corruption(tmp_path, monkeypatch):
    """Concurrent _replace_runtime_config + OAuth _save_connection must serialize cleanly."""
    cfg_path = str(tmp_path / "config.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    saved = cs.get_config()

    initial = {
        "providers": {
            f"prov-{i}": {
                "type": "apikey",
                "connections": [{"id": f"c-{i}", "name": f"Conn {i}", "api_key": f"sk-key-{i}"}],
                "models": [{"id": f"m-{i}", "enabled": True}],
            }
            for i in range(12)
        },
        "admin": {"password_enabled": False, "password": ""},
    }

    try:
        main._replace_runtime_config(initial)

        def _worker(idx: int):
            if idx % 2 == 0:
                oauth._save_connection(
                    "oauth-test",
                    "device_code",
                    f"at-{idx}",
                    f"rt-{idx}",
                    "2027-01-01T00:00:00+00:00",
                    f"user-{idx}@example.com",
                    f"User {idx}",
                    {},
                )
            else:
                with cs._CONFIG_WRITE_LOCK:
                    snap = cs.get_mutable_config()
                    snap["providers"][f"prov-{idx}"]["models"][0]["enabled"] = (idx % 3 == 0)
                    main._replace_runtime_config(snap)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_worker, i) for i in range(6)]
            for f in futs:
                f.result()

        with open(cfg_path, "r", encoding="utf-8") as fh:
            on_disk = yaml.load(fh, Loader=cs._YAML_LOADER)
        assert isinstance(on_disk, dict)
        assert len(on_disk["providers"]) >= 13
        oauth_emails = {
            c.get("email") for c in on_disk["providers"]["oauth-test"]["connections"]
        }
        assert {"user-0@example.com", "user-2@example.com", "user-4@example.com"} <= oauth_emails
    finally:
        cs.replace_config(saved)


def test_persist_stat_cache_updates_and_still_blocks_50pct_secret_drop(tmp_path, monkeypatch):
    """Stat cache must not allow stale counts to bypass the >=50% secret-loss guard."""
    cfg_path = str(tmp_path / "config.yaml")
    monkeypatch.setattr(main, "_CONFIG_YAML_PATH", cfg_path)
    main._PERSIST_DISK_COUNTS_CACHE.clear()

    rich_cfg = {
        "providers": {
            f"p{i}": {
                "connections": [{"id": f"c{i}", "name": f"K{i}", "api_key": f"sk-secret-{i}"}]
            }
            for i in range(12)
        }
    }
    main._persist_config_snapshot(rich_cfg)

    # Second save with all 12 keys intact hits cache and succeeds
    rich_cfg["providers"]["p0"]["models"] = [{"id": "m0", "enabled": True}]
    main._persist_config_snapshot(rich_cfg)

    # Third save attempting to wipe 10 of 12 keys MUST still be refused
    wiped_cfg = {
        "providers": {
            f"p{i}": {
                "connections": [{"id": f"c{i}", "name": f"K{i}", "api_key": f"sk-secret-{i}" if i < 2 else ""}]
            }
            for i in range(12)
        }
    }
    main._persist_config_snapshot(wiped_cfg)

    with open(cfg_path, "r", encoding="utf-8") as fh:
        on_disk = yaml.load(fh, Loader=cs._YAML_LOADER)
    nonblank = sum(
        1
        for p in on_disk["providers"].values()
        for c in p.get("connections", [])
        if c.get("api_key")
    )
    assert nonblank == 12, f"Expected secret-loss guard to preserve all 12 keys, got {nonblank}"
