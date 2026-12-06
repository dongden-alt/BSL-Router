"""Quota status and OAuth force-refresh router (Phase 3 Step 3.3).

Extracted from ``app/main.py`` with full monkeypatch compatibility via ``_hook()``
against ``app.main``.

Routes:
- ``POST /api/oauth/{provider_id}/force-refresh``
- ``GET  /api/quota/status``
"""
from __future__ import annotations

import copy
import sys
import time
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import oauth_antiban as _oauth_antiban
from app.config_state import get_config as cs_get_config
from app.oauth import ensure_fresh_token
from app.services.quota_service import (
    _NATIVE_IDE_INFERENCE_STATS,
    _NATIVE_IDE_QUOTA_OBSERVATIONS,
    _OAUTH_PASSIVE_BY_ACCOUNT,
    _OAUTH_PROBE_CACHE,
    _OAUTH_QUOTA,
    _QUOTA_CACHE,
    _QUOTA_LIVE_CACHE,
    _ensure_and_probe_oauth_quota,
    _merge_oauth_windows,
    _probe_oneapi_billing,
    _quota_account_key,
    _quota_blocked,
    _quota_failure,
)

router = APIRouter()


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


@router.post("/api/oauth/{provider_id}/force-refresh")
async def force_refresh_oauth_provider(provider_id: str):
    """Force-refresh all OAuth connection tokens and quota windows for a provider."""
    try:
        from app import oauth as _oauth_mod

        cfg = _hook("cs_get_config", cs_get_config)()
        p = (cfg.get("providers") or {}).get(provider_id)
        if not isinstance(p, dict):
            return JSONResponse(
                {"ok": False, "error": f"Unknown provider: {provider_id}"}, status_code=404
            )
        conns = p.get("connections") or []
        refreshed = 0
        errors = []
        ensure_fn = _hook("ensure_fresh_token", ensure_fresh_token)
        for idx, c in enumerate(conns):
            if not isinstance(c, dict):
                continue
            if (
                c.get("enabled") is False
                or (c.get("provider_data") or {}).get("tos_banned") is True
            ):
                continue
            if c.get("refresh_token"):
                try:
                    _oauth_mod._last_refresh_at.pop(provider_id, None)
                    await ensure_fn(provider_id, c, p, force=True)
                    refreshed += 1
                except Exception as exc:
                    errors.append(
                        {
                            "index": idx,
                            "name": c.get("name") or f"#{idx + 1}",
                            "error": str(exc)[:200],
                        }
                    )
        probe_cache = _hook("_OAUTH_PROBE_CACHE", _OAUTH_PROBE_CACHE)
        for k in [
            k
            for k in list(probe_cache.keys())
            if isinstance(k, tuple) and k[0] == str(provider_id)
        ]:
            probe_cache.pop(k, None)
        quota_cache = _hook("_QUOTA_CACHE", _QUOTA_CACHE)
        quota_cache["ts"] = 0.0
        if isinstance(quota_cache.get("providers"), dict):
            quota_cache["providers"].pop(provider_id, None)
        return JSONResponse(
            {
                "ok": True,
                "provider": provider_id,
                "total": len(conns),
                "refreshed": refreshed,
                "errors": errors,
            }
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@router.get("/api/quota/status")
async def get_quota_status_endpoint(provider: Optional[str] = None, force: bool = False):
    """Cache-first: force requests refresh but respects singleflight and backoff."""
    providers = _hook("cs_get_config", cs_get_config)().get("providers") or {}
    live_cache = _hook("_QUOTA_LIVE_CACHE", _QUOTA_LIVE_CACHE)
    passive_by_acct = _hook("_OAUTH_PASSIVE_BY_ACCOUNT", _OAUTH_PASSIVE_BY_ACCOUNT)
    oauth_quota = _hook("_OAUTH_QUOTA", _OAUTH_QUOTA)
    native_obs = _hook("_NATIVE_IDE_QUOTA_OBSERVATIONS", _NATIVE_IDE_QUOTA_OBSERVATIONS)
    native_stats = _hook("_NATIVE_IDE_INFERENCE_STATS", _NATIVE_IDE_INFERENCE_STATS)
    ensure_probe = _hook("_ensure_and_probe_oauth_quota", _ensure_and_probe_oauth_quota)
    oneapi_probe = _hook("_probe_oneapi_billing", _probe_oneapi_billing)
    merge_windows = _hook("_merge_oauth_windows", _merge_oauth_windows)
    blocked_fn = _hook("_quota_blocked", _quota_blocked)
    failure_fn = _hook("_quota_failure", _quota_failure)

    output = {}
    for pid, p in providers.items():
        if provider is None and isinstance(p, dict) and p.get("hidden"):
            continue
        if provider is not None and pid != provider:
            continue
        rows = []
        for idx, conn in enumerate(p.get("connections") or []):
            is_oauth = (
                conn.get("refresh_token")
                or conn.get("access_token")
                or conn.get("token_type") == "oauth"
                or p.get("auth_type") == "oauth"
                or p.get("type") == "oauth"
                or pid in _oauth_antiban.OAUTH_AFFINITY_PROVIDERS
            )

            async def probe(pid=pid, idx=idx, conn=conn, p=p, is_oauth=is_oauth):
                if is_oauth:
                    return await ensure_probe(pid, idx, conn, p, force)
                base = str(conn.get("base_url") or p.get("base_url") or "").rstrip("/")
                value = (
                    await oneapi_probe(base, conn.get("api_key", ""))
                    if base and conn.get("api_key")
                    else None
                )
                if value is None:
                    return failure_fn({}, "unsupported_or_unavailable")
                value.update(source="billing_api", observed_at=time.time(), stale=False)
                return value

            cache_key = (pid, _quota_account_key(conn, idx))
            passive = passive_by_acct.get((str(pid), cache_key[1])) or oauth_quota.get(
                pid, {}
            ).get(idx, {})
            if passive.get("account_key") == cache_key[1] and passive.get(
                "updated_at", 0
            ) > (live_cache.rows.get(cache_key, {}).get("observed_at") or 0):
                prior = copy.deepcopy(live_cache.rows.get(cache_key) or {})
                for _k in (
                    "error",
                    "status",
                    "last_good_source",
                    "throttled",
                    "next_refresh_in_s",
                ):
                    prior.pop(_k, None)
                prior["account_key"] = cache_key[1]
                snapshot = merge_windows(pid, idx, prior)
                snapshot.update(observed_at=passive["updated_at"], stale=False)
                live_cache.rows[cache_key] = snapshot
            rows.append(
                live_cache.read(
                    pid,
                    conn,
                    idx,
                    probe,
                    blocked_fn(pid, idx, conn, p),
                    force,
                )
            )
        output[pid] = rows
    if provider is not None:
        output.setdefault(provider, [])
    payload = {
        "cached": True,
        "refreshing": any(r.get("refreshing") for rows in output.values() for r in rows),
        "providers": output,
    }
    if provider in (None, "antigravity"):
        payload["native_ide_passthrough"] = [
            dict(entry, **native_stats.get(cred_id, {}))
            for cred_id, entry in native_obs.items()
        ]
    return JSONResponse(payload)
