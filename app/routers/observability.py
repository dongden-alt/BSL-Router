"""Observability, antifreeze, error-prevention, circuit-breaker, security, pricing, and FEL preview routes (Phase 3 Step 3.2).

Extracted from ``app/main.py`` with full monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import asyncio
import importlib.util as _importlib_util
import json
import os
import sys
import time as _time
from typing import Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

import app.error_prevention as ep
import app.observability as obs
from app.antifreeze import active_stream_count, force_stop_all
from app.circuit_breaker import get_breaker
from app.config_state import (
    _CONFIG_WRITE_LOCK as cs_write_lock,
    get_config as cs_get_config,
    get_mutable_config,
)
from app.storage.guards import _replace_runtime_config
from app.middleware.faithful_execution import build_directives
from app.middleware.fel_wiring import (
    clarity_preprocess,
    detect_family,
    reframe_text,
    resolve_fel,
    select_profile,
)
from app.middleware.response_guard import (
    clear_guard_events,
    read_guard_events_summary,
)

observability_router = APIRouter()

_REPO_ROOT_FALLBACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Usage-store-specific param clamping: hard max 500 for usage queries.
_USAGE_LIMIT_MAX = 500
_USAGE_LIMIT_DEFAULT = 500

_PRICING_REGISTRY_PATH = "data/model_pricing_registry.json"
_PRICING_DETECTED_PATH = "data/model_pricing_detected.json"


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


# ── Antifreeze Routes ─────────────────────────────────────────────────────────


@observability_router.post("/api/antifreeze/force-stop")
async def antifreeze_force_stop():
    """Absolute anti-freeze: cancel every active SSE stream task.

    Each cancelled wrapper emits a terminal error + [DONE] frame while
    unwinding, so the Antigravity IDE client unblocks immediately instead of
    waiting forever on a stalled 400/503/504 stream. Safe to call repeatedly;
    returns the number of streams cancelled.
    """
    cancelled = await _hook("force_stop_all", force_stop_all)()
    return JSONResponse({
        "ok": True,
        "cancelled": cancelled,
        "message": f"Cancelled {cancelled} active stream(s).",
    })


@observability_router.get("/api/antifreeze/status")
async def antifreeze_status():
    return JSONResponse({
        "ok": True,
        "active_streams": _hook("active_stream_count", active_stream_count)(),
    })


# ── Pagination Helpers ────────────────────────────────────────────────────────


def _obs_pagination_params(limit, offset):
    """Clamp observability pagination params to safe defaults (fail-open).

    Returns (limit, offset) with limit in 1..2000 (default 500) and
    offset >= 0 (default 0). Non-numeric / negative values fall back to
    defaults rather than raising — these are read-only GET endpoints.
    """
    try:
        _limit = int(limit) if limit is not None else 500
    except (TypeError, ValueError):
        _limit = 500
    try:
        _offset = int(offset) if offset is not None else 0
    except (TypeError, ValueError):
        _offset = 0
    if _limit < 1:
        _limit = 500
    if _limit > 2000:
        _limit = 2000
    if _offset < 0:
        _offset = 0
    return _limit, _offset


def _usage_pagination_params(limit, before_id, before_ts):
    """Clamp usage-paginated query params. Clamp limit to 1..500."""
    try:
        _limit = int(limit) if limit is not None else _USAGE_LIMIT_DEFAULT
    except (TypeError, ValueError):
        _limit = _USAGE_LIMIT_DEFAULT
    if _limit < 1:
        _limit = _USAGE_LIMIT_DEFAULT
    if _limit > _USAGE_LIMIT_MAX:
        _limit = _USAGE_LIMIT_MAX
    if before_ts is not None:
        try:
            _ts = float(before_ts)
        except (TypeError, ValueError):
            _ts = None
    else:
        _ts = None
    return _limit, str(before_id) if before_id is not None else None, _ts


# ── FEL Admin Preview ─────────────────────────────────────────────────────────


@observability_router.post("/admin/fel/preview")
async def admin_fel_preview(request: Request):
    """Dry-run FEL preview for the admin dashboard."""
    try:
        payload = await request.json()
    except Exception:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    text = str(payload.get("text") or "")
    model = str(payload.get("model") or "glm-5.1")
    provider = str(payload.get("provider") or "")
    profile_name = str(payload.get("profile") or "")

    cfg = _hook("get_mutable_config", get_mutable_config)()
    _resolve_fel = _hook("resolve_fel", resolve_fel)
    _detect_family = _hook("detect_family", detect_family)
    _resolve_preflight = _hook("_resolve_preflight_fel_family", lambda m, c: _detect_family(m, ""))
    _fam_enabled_fn = _hook("_fel_family_enabled", lambda c, f: True)

    fel = _resolve_fel(cfg.get("tools", {}))
    family = (
        _detect_family(model, provider)
        if provider
        else _resolve_preflight(model, cfg)
    )
    family_enabled = _fam_enabled_fn(cfg, family)
    fel_enabled = fel is not None
    if fel is None:
        tools_cfg = cfg.get("tools") or {}
        raw_fel = tools_cfg.get("fel") or {} if isinstance(tools_cfg, dict) else None
        if isinstance(raw_fel, dict):
            fel = _resolve_fel({**tools_cfg, "fel": {**raw_fel, "enabled": True}})

    if fel is None:
        return {
            "enabled": False,
            "family": family,
            "family_enabled": family_enabled,
            "original_text": text,
            "clarity_text": text,
            "reframed_text": text,
            "clarity_changes": [],
            "clarity_flagged": False,
            "reframe_rewrites": [],
            "directive_preview": "",
        }

    clarity_text, clarity_changes, clarity_flagged = _hook("clarity_preprocess", clarity_preprocess)(
        text, fel, profile_name
    )
    reframed_text, reframe_rewrites, _ = _hook("reframe_text", reframe_text)(
        clarity_text, fel, profile_name
    )
    _hook("select_profile", select_profile)(fel, profile_name)
    directive_preview = (
        _hook("build_directives", build_directives)(
            model,
            provider,
            fel.directive_lang,
            research_content=bool(getattr(fel, "research_content", False)),
            research_coding=bool(getattr(fel, "research_coding", False)),
        )
        if family_enabled
        else ""
    )
    return {
        "enabled": fel_enabled,
        "family": family,
        "family_enabled": family_enabled,
        "original_text": text,
        "clarity_text": clarity_text,
        "reframed_text": reframed_text,
        "clarity_changes": clarity_changes,
        "clarity_flagged": clarity_flagged,
        "reframe_rewrites": reframe_rewrites,
        "directive_preview": directive_preview,
    }


# ── Observability Usage, Logs & Artifacts ─────────────────────────────────────


@observability_router.get("/api/observability/usage")
async def get_usage(
    start: str = None,
    end: str = None,
    provider: str = None,
    model: str = None,
    q: str = None,
    limit: int = _USAGE_LIMIT_DEFAULT,
    before_id: str = None,
    before_ts: str = None,
    offset: int = 0,
):
    """Usage-events page via SQLite keyset cursor. Newest-first.

    Always returns {entries, total, has_more, next_before_id, next_before_ts}.
    Never triggers a full-history recompute.
    """
    _hook("cs_get_config", cs_get_config)()
    _obs = _hook("obs", obs)
    _limit, bid, bts = _usage_pagination_params(limit, before_id, before_ts)

    if before_id is None and before_ts is None and offset <= 2000:
        result = _obs.query_usage_events(
            start=start, end=end, provider=provider, model=model, q=q,
            limit=_limit, offset=offset,
        )
        return JSONResponse(result)
    elif before_id is not None or before_ts is not None:
        result = _obs.query_usage_events(
            start=start, end=end, provider=provider, model=model, q=q,
            limit=_limit, before_id=bid, before_ts=bts,
        )
        return JSONResponse(result)
    else:
        result = _obs.query_usage_events(
            start=start, end=end, provider=provider, model=model, q=q,
            limit=_limit,
        )
        return JSONResponse(result)


@observability_router.get("/api/observability/usage/summary")
async def get_usage_summary(
    start: str = None,
    end: str = None,
    provider: str = None,
    model: str = None,
    q: str = None,
    timeframe: str = "1D",
):
    """Server-side aggregate summary. No raw rows returned."""
    _allowed_tf = {"today", "1D", "7D", "1M", "3M", "6M"}
    tf = timeframe if timeframe in _allowed_tf else "1D"
    result = _hook("obs", obs).query_usage_summary(
        start=start, end=end, provider=provider, model=model, q=q, timeframe=tf,
    )
    return JSONResponse(result)


@observability_router.get("/api/observability/usage/inflight")
async def get_usage_inflight():
    """Live in-flight request strip."""
    return JSONResponse({"inflight": _hook("obs", obs).inflight_snapshot()})


@observability_router.get("/api/observability/logs")
async def get_logs(limit: int = 500, offset: int = 0):
    _obs = _hook("obs", obs)
    _limit, _offset = _hook("_obs_pagination_params", _obs_pagination_params)(limit, offset)
    total = len(_obs.console_logs)
    _start = max(0, total - _offset - _limit)
    _end = max(0, total - _offset)
    entries = list(reversed(_obs.console_logs[_start:_end]))
    return JSONResponse(
        {"total": total, "entries": entries, "has_more": (_offset + _limit) < total},
        headers={"X-Total-Count": str(total)},
    )


@observability_router.get("/api/observability/artifacts")
async def get_artifacts():
    obs = _hook("obs", globals()["obs"])
    return JSONResponse(getattr(obs, "error_reports", []))


@observability_router.get("/api/observability/artifact/{filename}")
async def get_artifact(filename: str):
    safe_dir = os.path.realpath("artifacts/error_reports")
    filepath = os.path.realpath(os.path.join(safe_dir, filename))
    if not filepath.startswith(safe_dir + os.sep) and filepath != safe_dir:
        return JSONResponse({"error": "Invalid filename"}, status_code=400)
    if not os.path.exists(filepath):
        return JSONResponse({"error": "Artifact not found"}, status_code=404)
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    return Response(content=content, media_type="text/markdown")


@observability_router.post("/api/observability/analyze_errors")
async def trigger_error_analysis():
    config = _hook("cs_get_config", cs_get_config)()
    _obs = _hook("obs", obs)
    _client = _hook("http_client", None)
    asyncio.create_task(_obs.run_error_analysis(_client, config))
    return JSONResponse({"status": "Analysis started"})


@observability_router.post("/api/observability/clear_logs")
async def clear_logs():
    _obs = _hook("obs", obs)
    _cleared_console = len(_obs.console_logs)
    _obs.console_logs.clear()
    try:
        with open(_obs._CONSOLE_LOG_PATH, "w", encoding="utf-8"):
            pass
    except Exception as _e:
        print(f"[Observability] clear_logs disk truncate failed: {_e}", flush=True)
    return JSONResponse({"status": "Logs cleared", "cleared": {"console": _cleared_console}})


# ── Auto Error Prevention ─────────────────────────────────────────────────────


@observability_router.get("/api/error-prevention/notifications")
async def get_notifications():
    """Active (non-dismissed) dashboard notifications, newest first."""
    _ep = _hook("ep", ep)
    active = [n for n in _ep.notifications if not n.get("dismissed")]
    return JSONResponse(list(reversed(active)))


@observability_router.post("/api/error-prevention/notifications/{notif_id}/dismiss")
async def dismiss_notification(notif_id: int):
    _ep = _hook("ep", ep)
    for n in _ep.notifications:
        if n["id"] == notif_id:
            n["dismissed"] = True
    return JSONResponse({"status": "dismissed"})


@observability_router.post("/api/error-prevention/notifications/dismiss-all")
async def dismiss_all_notifications():
    _ep = _hook("ep", ep)
    for n in _ep.notifications:
        n["dismissed"] = True
    return JSONResponse({"status": "all dismissed"})


@observability_router.get("/api/error-prevention/bans")
async def get_active_bans():
    """List models currently under soft/long-ban or disabled by self-heal."""
    config = _hook("cs_get_config", cs_get_config)()
    mgr = _hook("ep", ep).ErrorPreventionManager(config)
    return JSONResponse(mgr.get_active_bans())


@observability_router.post("/api/error-prevention/clear-bans")
async def clear_bans():
    """Lift active soft/long bans ONLY (does NOT re-enable disabled models) and persist."""
    _ep = _hook("ep", ep)
    _cs_get_fn = _hook("cs_get_config", cs_get_config)
    _get_mut_fn = _hook("get_mutable_config", get_mutable_config)
    _replace_fn = _hook("_replace_runtime_config", _replace_runtime_config)

    if _cs_get_fn is not cs_get_config and _get_mut_fn is get_mutable_config:
        # Compatibility path for unit tests that stub only main.cs_get_config
        config = _cs_get_fn()
        mgr = _ep.ErrorPreventionManager(config)
        cleared_keys = [
            k for k, entry in mgr.state.items()
            if isinstance(entry, dict) and entry.get("ban_state") in ("softban", "longban")
        ]
        lifted = mgr.clear_temp_bans_with_count()
        if lifted > 0 and hasattr(_ep, "clear_ephemeral_bans_sidecar"):
            _ep.clear_ephemeral_bans_sidecar(cleared_keys)
    else:
        def _clear_and_persist() -> int:
            with cs_write_lock:
                config = _get_mut_fn()
                mgr = _ep.ErrorPreventionManager(config)
                cleared_keys = [
                    k for k, entry in mgr.state.items()
                    if isinstance(entry, dict) and entry.get("ban_state") in ("softban", "longban")
                ]
                lifted_cnt = mgr.clear_temp_bans_with_count()
                if lifted_cnt > 0:
                    if _replace_fn is not None:
                        try:
                            _replace_fn(config)
                        except Exception as save_err:
                            print(f"[ErrorPrevention] clear-bans config save failed: {save_err}")
                    if hasattr(_ep, "clear_ephemeral_bans_sidecar"):
                        _ep.clear_ephemeral_bans_sidecar(cleared_keys)
                return lifted_cnt

        lifted = await asyncio.to_thread(_clear_and_persist)

    return JSONResponse({
        "status": "temporary bans lifted",
        "lifted_count": lifted,
        "disabled_models_unchanged": True,
        "note": "Disabled models are NOT re-enabled by this endpoint. Use /api/error-prevention/lift-all-bans to also re-enable disabled models.",
    })


@observability_router.post("/api/error-prevention/lift-all-bans")
async def lift_all_bans():
    """Full ban lift: clear temp/soft/long bans and re-enable models that were
    disabled by Error Prevention/self-heal. Manually disabled catalog models
    stay disabled. Does NOT alter provider connections or API keys.
    Persists config + prunes ephemeral sidecar whenever any ban state is cleared.
    """
    _ep = _hook("ep", ep)
    _get_mut_fn = _hook("get_mutable_config", get_mutable_config)
    _replace_fn = _hook("_replace_runtime_config", _replace_runtime_config)

    def _lift_and_persist():
        with cs_write_lock:
            config = _get_mut_fn()
            mgr = _ep.ErrorPreventionManager(config)
            temp_lifted = mgr.clear_temp_bans_with_count()

            disabled_pairs = set()
            for entry in mgr.state.values():
                if isinstance(entry, dict) and entry.get("ban_state") == "disabled":
                    provider = entry.get("provider")
                    model = entry.get("model")
                    if provider and model:
                        disabled_pairs.add((provider, model))

            disabled_state_cleared = 0
            for entry in mgr.state.values():
                if isinstance(entry, dict) and entry.get("ban_state") == "disabled":
                    entry["ban_state"] = None
                    entry["ban_until"] = None
                    entry["streak"] = 0
                    entry["ban_escalation_count"] = 0
                    disabled_state_cleared += 1

            models_reenabled = 0
            for provider_id, prov_data in config.get("providers", {}).items():
                if not isinstance(prov_data, dict):
                    continue
                for m in prov_data.get("models", []):
                    if not isinstance(m, dict):
                        continue
                    model_id = m.get("id")
                    if (provider_id, model_id) in disabled_pairs and m.get("enabled") is False:
                        m["enabled"] = True
                        models_reenabled += 1

            disabled_remaining = 0
            for provider_id, model_id in disabled_pairs:
                prov_data = config.get("providers", {}).get(provider_id, {})
                if not isinstance(prov_data, dict):
                    disabled_remaining += 1
                    continue
                match = next(
                    (m for m in prov_data.get("models", []) if isinstance(m, dict) and m.get("id") == model_id),
                    None,
                )
                if not match or match.get("enabled") is False:
                    disabled_remaining += 1

            if temp_lifted > 0 or disabled_state_cleared > 0 or models_reenabled > 0:
                try:
                    if _replace_fn is not None:
                        _replace_fn(config)
                except Exception as save_err:
                    print(f"[ErrorPrevention] lift-all-bans config save failed: {save_err}")
                if hasattr(_ep, "clear_ephemeral_bans_sidecar"):
                    _ep.clear_ephemeral_bans_sidecar(None)

            return {
                "ok": True,
                "temp_bans_lifted": temp_lifted,
                "disabled_state_cleared": disabled_state_cleared,
                "models_reenabled": models_reenabled,
                "disabled_remaining": disabled_remaining,
            }

    try:
        payload = await asyncio.to_thread(_lift_and_persist)
        return JSONResponse(payload)
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@observability_router.post("/api/error-prevention/enable-model")
async def enable_model(request: Request):
    """Re-enable a disabled model and persist the config change."""
    _ep = _hook("ep", ep)
    _get_mut_fn = _hook("get_mutable_config", get_mutable_config)
    try:
        body = await request.json()
        model = body.get("model")
        provider = body.get("provider")
        if not model or not provider:
            return JSONResponse({"error": "model and provider required"}, status_code=400)

        def _enable_and_persist():
            with cs_write_lock:
                config = _get_mut_fn()
                mgr = _ep.ErrorPreventionManager(config)
                mgr.manually_enable_model(provider, model)

        await asyncio.to_thread(_enable_and_persist)
        return JSONResponse({"status": "enabled", "model": model})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── Circuit Breaker Routes ────────────────────────────────────────────────────


@observability_router.get("/api/circuit-breaker/health")
async def get_breaker_health():
    """List all tracked connections with their current breaker state."""
    _breaker = _hook("get_breaker", get_breaker)()
    if not _breaker:
        return JSONResponse({"enabled": False, "connections": []})
    return JSONResponse({
        "enabled": _breaker.enabled,
        "settings": {
            "failure_threshold": _breaker.failure_threshold,
            "recovery_timeout": _breaker.recovery_timeout,
            "stream_stall_timeout": _breaker.stream_stall_timeout,
        },
        "connections": _breaker.get_health_summary(),
    })


@observability_router.post("/api/circuit-breaker/reset")
async def reset_breaker():
    """Reset all connections to CLOSED state (admin action)."""
    _breaker = _hook("get_breaker", get_breaker)()
    if not _breaker:
        return JSONResponse({"ok": False, "error": "breaker not initialized"})
    _breaker.reset_all()
    return JSONResponse({"ok": True, "status": "all connections reset to CLOSED"})


@observability_router.get("/api/breaker/status")
async def get_breaker_status_endpoint():
    """Per-connection (per-key) circuit breaker states for UI visibility."""
    try:
        _b = _hook("get_breaker", get_breaker)()
        entries = []
        if _b is not None and _b.enabled:
            _now = _time.time()
            for _key, _st in (_b.state or {}).items():
                try:
                    _parts = _key.rsplit("/", 2)
                    if len(_parts) != 3:
                        continue
                    _state = _st.get("state", "CLOSED")
                    _remaining = max(0.0, float(_st.get("open_until", 0.0)) - _now)
                    entries.append({
                        "provider": _parts[0],
                        "model": _parts[1],
                        "conn_index": int(_parts[2]) if str(_parts[2]).lstrip("-").isdigit() else _parts[2],
                        "state": _state,
                        "cooldown_remaining_seconds": round(_remaining, 1) if _state == "OPEN" else 0.0,
                        "last_error_type": _st.get("last_error_type"),
                        "consecutive_failures": _st.get("consecutive_failures", 0),
                        "total_failures": _st.get("total_failures", 0),
                        "total_successes": _st.get("total_successes", 0),
                    })
                except Exception:
                    continue
        return JSONResponse({
            "enabled": bool(_b is not None and _b.enabled),
            "connections": entries,
            **(_b.status_extras() if _b is not None else {"dimmed": [], "last_used": []}),
        })
    except Exception as _e:
        return JSONResponse({"enabled": False, "connections": [], "error": str(_e)})


@observability_router.post("/api/breaker/reset")
async def post_breaker_reset_endpoint(request: Request):
    """Clear breaker state + UI dim for one connection (admin key toggle off→on)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    provider = body.get("provider")
    conn_index = body.get("conn_index")
    try:
        _b = _hook("get_breaker", get_breaker)()
        if _b is None or provider is None or conn_index is None:
            return JSONResponse({"reset": False})
        _b.reset_connection(str(provider), conn_index)
        return JSONResponse({"reset": True, "provider": str(provider), "conn_index": conn_index})
    except Exception as _e:
        return JSONResponse({"reset": False, "error": str(_e)})


# ── Security Scanner & Response Guard ─────────────────────────────────────────


@observability_router.get("/api/scan-keys")
async def scan_keys_endpoint():
    """Run security scan on all provider configurations. Returns findings."""
    config = _hook("cs_get_config", cs_get_config)()
    from app.security.key_scanner import scan_provider_config
    result = scan_provider_config(config)
    return JSONResponse(result.to_dict())


@observability_router.post("/api/scan-keys")
async def scan_keys_snapshot_endpoint(request: Request):
    """Run security scan on a config snapshot (before saving). Returns findings."""
    try:
        snapshot = await request.json()
        from app.security.key_scanner import scan_provider_config
        result = scan_provider_config(snapshot)
        return JSONResponse(result.to_dict())
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@observability_router.get("/api/security/response-guard")
async def response_guard_summary_endpoint(limit: int = 50):
    """Return live Response Guard configuration and aggregated scan telemetry."""
    config = _hook("cs_get_config", cs_get_config)()
    rg_cfg = (config.get("tools") or {}).get("response_guard") if isinstance(config.get("tools"), dict) else {}
    if not isinstance(rg_cfg, dict):
        rg_cfg = {}
    _read_fn = _hook("read_guard_events_summary", read_guard_events_summary)
    summary = await asyncio.to_thread(_read_fn, limit)
    return JSONResponse({
        "config": {
            "enabled": bool(rg_cfg.get("enabled", False)),
            "mode": str(rg_cfg.get("mode") or "log_only"),
            "max_chars": int(rg_cfg.get("max_chars") or 16384),
        },
        **summary,
    })


@observability_router.post("/api/security/response-guard/clear")
async def response_guard_clear_endpoint():
    """Clear Response Guard JSONL event logs."""
    _clear_fn = _hook("clear_guard_events", clear_guard_events)
    ok = await asyncio.to_thread(_clear_fn)
    return JSONResponse({"ok": bool(ok)})


# ── Canonical Model Pricing ───────────────────────────────────────────────────


def _load_pricing_detector():
    """Load scripts/detect_model_pricing.py as a module (scripts/ is not a
    package). Cached on first use."""
    mod = getattr(_load_pricing_detector, "_mod", None)
    if mod is not None:
        return mod
    repo_root = _hook("_REPO_ROOT", _REPO_ROOT_FALLBACK)
    script = os.path.join(repo_root, "scripts", "detect_model_pricing.py")
    spec = _importlib_util.spec_from_file_location("bsl_detect_model_pricing", script)
    mod = _importlib_util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _load_pricing_detector._mod = mod
    return mod


def _merge_pricing_payload() -> dict:
    """Layer detected config variants over the seeded official registry."""
    _hook("_load_pricing_detector", _load_pricing_detector)()
    reg_path = _hook("_PRICING_REGISTRY_PATH", _PRICING_REGISTRY_PATH)
    det_path = _hook("_PRICING_DETECTED_PATH", _PRICING_DETECTED_PATH)
    registry = {}
    if os.path.exists(reg_path):
        try:
            with open(reg_path, "r", encoding="utf-8") as f:
                registry = (json.load(f) or {}).get("canonical_models", {})
        except Exception as _e:
            print(f"[pricing] failed to read registry: {_e}")
    detected = {}
    if os.path.exists(det_path):
        try:
            with open(det_path, "r", encoding="utf-8") as f:
                detected = (json.load(f) or {}).get("canonical_models", {})
        except Exception as _e:
            print(f"[pricing] failed to read detected: {_e}")

    merged = {}
    for key, entry in registry.items():
        merged[key] = dict(entry)
    for key, entry in detected.items():
        cur = dict(entry)
        reg_entry = registry.get(key)
        if reg_entry:
            if cur.get("input_per_1m") is None and reg_entry.get("input_per_1m") is not None:
                for fld in ("input_per_1m", "output_per_1m", "cache_hit_per_1m", "cache_write_per_1m", "source_url"):
                    if cur.get(fld) is None:
                        cur[fld] = reg_entry.get(fld)
            if reg_entry.get("source_status") == "official" and cur.get("source_status") != "official":
                cur["source_status"] = "official"
        merged[key] = cur

    return {
        "canonical_models": merged,
        "detected_path": det_path if os.path.exists(det_path) else None,
        "registry_path": reg_path if os.path.exists(reg_path) else None,
    }


@observability_router.get("/api/pricing/registry")
async def pricing_registry():
    """Return the merged canonical pricing registry (seeded + detected)."""
    return JSONResponse(_hook("_merge_pricing_payload", _merge_pricing_payload)())


@observability_router.post("/api/pricing/detect")
async def pricing_detect():
    """Re-run the offline detector over config.yaml and persist the result."""
    try:
        detector = _hook("_load_pricing_detector", _load_pricing_detector)()
        cfg_yaml = _hook("_CONFIG_YAML_PATH", os.path.join(_REPO_ROOT_FALLBACK, "config.yaml"))
        det_path = _hook("_PRICING_DETECTED_PATH", _PRICING_DETECTED_PATH)
        payload = detector.run_detection(cfg_yaml, det_path)
        merged = _hook("_merge_pricing_payload", _merge_pricing_payload)()
        merged["generated_at"] = payload.get("generated_at")
        merged["detected_count"] = len(payload.get("canonical_models", {}))
        return JSONResponse(merged)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
