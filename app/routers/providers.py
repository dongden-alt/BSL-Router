"""Provider config, Proxy Hub, BSL Matrix, key verification, model test & discovery router (Phase 3 Step 3.3).

Extracted from ``app/main.py`` with full monkeypatch compatibility via ``_hook()``
against ``app.main``.

Routes:
- ``GET  /callback``
- ``GET  /api/config``
- ``POST /api/config``
- ``GET  /api/proxy-hub/status``
- ``POST /api/proxy-hub/allocate/{provider_id}``
- ``GET  /api/bsl-matrix/state``
- ``POST /api/bsl-matrix/auto-select-preview``
- ``POST /api/bsl-lite-matrix/auto-select-preview``
- ``POST /api/bsl-agentic-matrix/auto-select-preview``
- ``POST /api/bsl-matrix/apply``
- ``POST /api/verify-key``
- ``POST /api/test-model``
- ``POST /api/providers/{provider_id}/discover-models``
- ``POST /api/providers/{provider_id}/apply-discovered-models``
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
from typing import Optional

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse

from app import oauth_antiban as _oauth_antiban
from app.config_state import (
    _CONFIG_WRITE_LOCK as cs_write_lock,
    get_config as cs_get_config,
    get_mutable_config,
)
from app.model_discovery import clear_discovery_cache, discover_models
from app.oauth import (
    OAUTH_PROVIDERS,
    OAuthStateError,
    _complete_connection,
    _exchange_authorization_code,
    _loopback_callback_page,
    consume_oauth_state,
)
from app.services.integrations_sync import (
    _sync_claude_code_settings,
    _validate_antigravity_integration_config,
    _validate_claude_code_integration_config,
)
from app.services.model_catalog import _test_antigravity_model
from app.services.quota_service import _OAUTH_QUOTA, _QUOTA_CACHE
from app.services.upstream_headers import _STEALTH_USER_AGENTS, _inject_provider_headers
from app.storage.guards import (
    _apply_connections_stale_save_guard,
    _apply_models_stale_save_guard,
    _connection_identity,
    _reconcile_combo_alias_changes,
    _replace_runtime_config,
)
from app.storage.sqlite_store import (
    get_state_store as _get_state_store,
    is_sqlite_enabled as _is_sqlite_enabled,
)
from app.utils.model_resolver import reset_provider_round_robin_state
from app.utils.url_normalization import (
    build_custom_models_probe_url,
    normalize_custom_text_provider_urls,
)

router = APIRouter()


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


# ── Antigravity OAuth Callback (root-level, for Google redirect) ──────────────

_COOP_HEADERS = {"Cross-Origin-Opener-Policy": "unsafe-none"}


def _callback_page(success: bool, message: str) -> HTMLResponse:
    """Return HTMLResponse with COOP header to allow popup.close()."""
    loopback_fn = _hook("_loopback_callback_page", _loopback_callback_page)
    return HTMLResponse(loopback_fn(success, message), headers=_COOP_HEADERS)


@router.get("/callback")
async def antigravity_callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
):
    """Handle Google/Standard OAuth redirects at root level."""
    from app.oauth import OAUTH_PROVIDERS as _OAUTH_PROVIDERS_LIVE, _oauth_completions

    providers_map = _hook("OAUTH_PROVIDERS", _OAUTH_PROVIDERS_LIVE)
    consume_fn = _hook("consume_oauth_state", consume_oauth_state)
    oauth_state_err = _hook("OAuthStateError", OAuthStateError)
    exchange_fn = _hook("_exchange_authorization_code", _exchange_authorization_code)
    complete_fn = _hook("_complete_connection", _complete_connection)
    page_fn = _hook("_callback_page", _callback_page)

    if error:
        if state:
            _oauth_completions[state] = {
                "status": "error",
                "error": error_description or error,
                "category": "provider_error",
            }
        return page_fn(False, error_description or error)
    if not code:
        return page_fn(False, "No authorization code received.")
    try:
        entry = consume_fn(
            state,
            require_provider_match=False,
            require_redirect_match=False,
            require_verifier_match=False,
        )
    except oauth_state_err as exc:
        if state:
            _oauth_completions[state] = {
                "status": "error",
                "error": exc.message,
                "category": exc.category,
            }
        return page_fn(False, exc.message)
    provider = entry.get("provider")
    try:
        provider_entry = providers_map[provider]
        tokens = await exchange_fn(
            provider,
            provider_entry,
            code,
            entry["redirect_uri"],
            entry.get("code_verifier"),
        )
        connection = await complete_fn(provider, provider_entry, tokens)
        _oauth_completions[state] = {"status": "done", "connection": connection}
        return page_fn(
            True,
            f"Connected as {connection.get('email', connection.get('displayName', ''))}",
        )
    except Exception as exc:
        if state:
            _oauth_completions[state] = {
                "status": "error",
                "error": str(exc),
                "category": "exchange_error",
            }
        return page_fn(False, str(exc))


# ── Legacy Full-Config Endpoints ──────────────────────────────────────────────


@router.get("/api/config")
async def get_config():
    # WARNING: Do NOT filter out builtin/virtual providers here. The admin UI
    # uses GET->modify->POST round-trip. Any provider filtered out of the GET
    # response will be absent from the POST body and permanently removed from
    # config.yaml by _persist_config_snapshot.
    config = _hook("cs_get_config", cs_get_config)()
    return JSONResponse(config)


@router.post("/api/config")
async def update_config(request: Request):
    try:
        new_config = await request.json()

        def _commit_update_config(incoming_config: dict) -> dict:
            write_lock = _hook("cs_write_lock", cs_write_lock)
            get_cfg = _hook("cs_get_config", cs_get_config)
            apply_conn_guard = _hook(
                "_apply_connections_stale_save_guard",
                _apply_connections_stale_save_guard,
            )
            apply_models_guard = _hook(
                "_apply_models_stale_save_guard",
                _apply_models_stale_save_guard,
            )
            reconcile_combos = _hook(
                "_reconcile_combo_alias_changes",
                _reconcile_combo_alias_changes,
            )
            conn_identity = _hook("_connection_identity", _connection_identity)
            validate_ag = _hook(
                "_validate_antigravity_integration_config",
                _validate_antigravity_integration_config,
            )
            validate_cc = _hook(
                "_validate_claude_code_integration_config",
                _validate_claude_code_integration_config,
            )
            sync_cc = _hook("_sync_claude_code_settings", _sync_claude_code_settings)
            replace_runtime_cfg = _hook("_replace_runtime_config", _replace_runtime_config)
            oauth_quota = _hook("_OAUTH_QUOTA", _OAUTH_QUOTA)
            quota_cache = _hook("_QUOTA_CACHE", _QUOTA_CACHE)
            rr_state = _hook("ROUND_ROBIN_STATE", None)
            reset_rr = _hook("reset_provider_round_robin_state", reset_provider_round_robin_state)

            with write_lock:
                config = get_cfg()

                _preserve_keys = ("namespace",)
                old_providers = config.get("providers", {}) if isinstance(config, dict) else {}
                new_providers = (
                    incoming_config.get("providers", {}) if isinstance(incoming_config, dict) else {}
                )
                for prov_id, old_prov in old_providers.items():
                    if not isinstance(old_prov, dict):
                        continue
                    new_prov = new_providers.get(prov_id)
                    if not isinstance(new_prov, dict):
                        continue
                    for k in _preserve_keys:
                        if k not in new_prov and k in old_prov:
                            new_prov[k] = old_prov[k]

                if apply_conn_guard is not None:
                    apply_conn_guard(config, incoming_config)
                if apply_models_guard is not None:
                    apply_models_guard(config, incoming_config)

                if "error_prevention_state" in config:
                    incoming_config["error_prevention_state"] = config["error_prevention_state"]

                incoming_config = normalize_custom_text_provider_urls(incoming_config)
                if reconcile_combos is not None:
                    reconcile_combos(config, incoming_config)
                incoming_config = validate_ag(incoming_config)
                incoming_config = validate_cc(incoming_config)

                # Remap index-keyed quota & usage state when connections are reordered
                try:
                    if conn_identity is not None:
                        for prov_id, old_prov in old_providers.items():
                            if not isinstance(old_prov, dict):
                                continue
                            new_prov = new_providers.get(prov_id)
                            if not isinstance(new_prov, dict):
                                continue
                            old_c_list = old_prov.get("connections") or []
                            new_c_list = new_prov.get("connections") or []
                            if not isinstance(old_c_list, list) or not isinstance(new_c_list, list):
                                continue
                            old_idx_by_id = {}
                            for o_idx, oc in enumerate(old_c_list):
                                oid = conn_identity(oc)
                                if oid is not None and oid not in old_idx_by_id:
                                    old_idx_by_id[oid] = o_idx
                            idx_remap = {}
                            for n_idx, nc in enumerate(new_c_list):
                                nid = conn_identity(nc)
                                if nid is not None and nid in old_idx_by_id:
                                    idx_remap[old_idx_by_id[nid]] = n_idx
                            if idx_remap and any(k != v for k, v in idx_remap.items()):
                                if (
                                    isinstance(oauth_quota, dict)
                                    and prov_id in oauth_quota
                                    and isinstance(oauth_quota[prov_id], dict)
                                ):
                                    old_q = oauth_quota[prov_id]
                                    oauth_quota[prov_id] = {
                                        new_i: old_q[old_i]
                                        for old_i, new_i in idx_remap.items()
                                        if old_i in old_q
                                    }
                                with _oauth_antiban._CONNECTION_USAGE_LOCK:
                                    old_u = {
                                        old_i: _oauth_antiban._CONNECTION_USAGE.pop(
                                            (str(prov_id), old_i), None
                                        )
                                        for old_i in list(idx_remap.keys())
                                    }
                                    for old_i, new_i in idx_remap.items():
                                        dq = old_u.get(old_i)
                                        if dq is not None:
                                            _oauth_antiban._CONNECTION_USAGE[
                                                (str(prov_id), new_i)
                                            ] = dq
                    if isinstance(quota_cache, dict):
                        quota_cache["ts"] = 0.0
                        quota_cache["providers"] = {}
                except Exception:
                    pass

                # Auto-allocate collision-free Proxy Hub lanes for proxyhub://auto
                try:
                    from app.proxy_hub_bridge import apply_proxy_hub_allocations_to_config

                    apply_proxy_hub_allocations_to_config(incoming_config)
                except Exception as _ph_alloc_err:
                    print(f"[ProxyHub] config save allocation warning: {_ph_alloc_err}", flush=True)

                replace_runtime_cfg(incoming_config)
                if "claude_code_integration" in incoming_config:
                    sync_cc(incoming_config)

                if isinstance(rr_state, dict):
                    rr_state.clear()
                reset_rr()
                try:
                    _oauth_antiban.reset_all()
                except Exception:
                    pass
                return incoming_config

        committed = await asyncio.to_thread(_commit_update_config, new_config)
        _provider_revs = {}
        try:
            is_sqlite_fn = _hook("_is_sqlite_enabled", _is_sqlite_enabled)
            get_store_fn = _hook("_get_state_store", _get_state_store)
            cfg_path = _hook("_CONFIG_YAML_PATH", None)
            if is_sqlite_fn() and cfg_path:
                _provider_revs = get_store_fn(cfg_path).get_provider_revs()
        except Exception:
            _provider_revs = {}

        return JSONResponse(
            {
                "status": "success",
                "combos": committed.get("combos", []),
                "antigravity_integration": committed.get("antigravity_integration"),
                "claude_code_integration": committed.get("claude_code_integration"),
                "provider_revs": _provider_revs,
            }
        )
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── Proxy Hub Routes ──────────────────────────────────────────────────────────


@router.get("/api/proxy-hub/status")
async def proxy_hub_status():
    """Return Proxy Hub availability, healthy lane counts, and per-provider allocations."""
    from app.proxy_hub_bridge import get_proxy_hub_status_summary

    return JSONResponse(get_proxy_hub_status_summary(_hook("cs_get_config", cs_get_config)()))


def _current_provider_rev(provider_id: str) -> int:
    try:
        is_sqlite_fn = _hook("_is_sqlite_enabled", _is_sqlite_enabled)
        get_store_fn = _hook("_get_state_store", _get_state_store)
        cfg_path = _hook("_CONFIG_YAML_PATH", None)
        if is_sqlite_fn() and cfg_path:
            return int(get_store_fn(cfg_path).get_provider_revs().get(provider_id) or 0)
    except Exception:
        pass
    return 0


@router.post("/api/proxy-hub/allocate/{provider_id}")
async def proxy_hub_allocate_provider(provider_id: str, request: Request):
    """Auto-assign ``proxyhub://auto`` and distinct Proxy Hub lanes to all keys in ``provider_id``."""
    from app.proxy_hub_bridge import (
        UNIFIED_PROXY_HUB_URI,
        allocate_provider_lanes,
        is_unified_proxy_link,
    )

    body = {}
    try:
        raw = await request.body()
        if raw:
            body = json.loads(raw)
    except Exception:
        body = {}

    overwrite_existing = bool(body.get("overwrite_existing", True))
    unified_uri = str(body.get("proxy_url") or UNIFIED_PROXY_HUB_URI).strip()
    if not is_unified_proxy_link(unified_uri):
        unified_uri = UNIFIED_PROXY_HUB_URI

    replace_runtime_cfg = _hook("_replace_runtime_config", _replace_runtime_config)

    def _allocate_and_commit():
        with cs_write_lock:
            cfg = _hook("get_mutable_config", get_mutable_config)()
            providers = cfg.get("providers") if isinstance(cfg, dict) else None
            if not isinstance(providers, dict) or provider_id not in providers:
                return None

            prov_cfg = providers[provider_id]
            if isinstance(prov_cfg, dict):
                prov_cfg["proxy_url"] = unified_uri
                prov_cfg["auto_proxy_hub"] = True
            conns = prov_cfg.get("connections") if isinstance(prov_cfg, dict) else None
            if not isinstance(conns, list) or not conns:
                replace_runtime_cfg(cfg)
                return {
                    "status": "success",
                    "provider": provider_id,
                    "provider_id": provider_id,
                    "rev": _current_provider_rev(provider_id),
                    "proxy_url": unified_uri,
                    "allocated": 0,
                    "connections": [],
                    "_had_conns": False,
                }

            for c in conns:
                if not isinstance(c, dict):
                    continue
                cur = str(c.get("proxy_url") or "").strip()
                if overwrite_existing or not cur or is_unified_proxy_link(cur):
                    c["proxy_url"] = unified_uri
                    if overwrite_existing:
                        c.pop("proxy_lane_meta", None)

            assigned = allocate_provider_lanes(
                provider_id,
                conns,
                config=cfg,
                auto_assign_unconfigured=True,
            )
            replace_runtime_cfg(cfg)

            summary = []
            for idx, c in enumerate(conns):
                if isinstance(c, dict):
                    summary.append(
                        {
                            "index": idx,
                            "name": c.get("name") or c.get("email") or f"Connection #{idx + 1}",
                            "proxy_url": c.get("proxy_url"),
                            "proxy_lane_meta": c.get("proxy_lane_meta"),
                        }
                    )
            return {
                "status": "success",
                "provider": provider_id,
                "provider_id": provider_id,
                "rev": _current_provider_rev(provider_id),
                "allocated": len(assigned),
                "connections": summary,
                "_had_conns": True,
            }

    payload = await asyncio.to_thread(_allocate_and_commit)
    if payload is None:
        return JSONResponse({"error": f"Provider '{provider_id}' not found"}, status_code=404)
    had_conns = bool(payload.pop("_had_conns", False))
    if had_conns:
        try:
            _oauth_antiban.reset_all()
        except Exception:
            pass
    return JSONResponse(payload)


# ── BSL Matrix UI API ─────────────────────────────────────────────────────────


def _combo_primary_canonical(
    combo_alias: str,
    combos_by_alias: dict,
    visiting: Optional[set] = None,
) -> str:
    """Resolve a combo's first chain entry to its canonical model family."""
    if not combo_alias or combo_alias not in combos_by_alias:
        return ""
    visiting = set(visiting or ())
    if combo_alias in visiting:
        return ""
    visiting.add(combo_alias)

    combo = combos_by_alias[combo_alias]
    chain = combo.get("chain", []) if isinstance(combo, dict) else []
    if not isinstance(chain, list) or not chain:
        return ""
    first = chain[0]

    from app.middleware.route_registry import normalize_canonical

    if isinstance(first, dict):
        return normalize_canonical(str(first.get("model", "")))
    if not isinstance(first, str) or not first:
        return ""
    if first in combos_by_alias:
        return _combo_primary_canonical(first, combos_by_alias, visiting)
    model_id = first.split("/", 1)[1] if "/" in first else first
    return normalize_canonical(model_id)


def _preferred_combo_alias(config_data: dict, canonical_id: str) -> Optional[str]:
    """Return the most specific configured combo for a canonical family."""
    from app.middleware.route_registry import normalize_canonical

    combos = config_data.get("combos", []) if isinstance(config_data, dict) else []
    if not isinstance(combos, list) or not canonical_id:
        return None
    combos_by_alias = {
        combo["alias"]: combo
        for combo in combos
        if isinstance(combo, dict) and isinstance(combo.get("alias"), str)
    }

    for alias in combos_by_alias:
        if normalize_canonical(alias) == canonical_id:
            return alias
    for alias in combos_by_alias:
        if _combo_primary_canonical(alias, combos_by_alias) == canonical_id:
            return alias
    return None


def _scored_to_dict(scored) -> Optional[dict]:
    """Serialize a ScoredRoute, preferring combo aliases for matrix storage."""
    config = _hook("cs_get_config", cs_get_config)()
    if not scored or not scored.route:
        return None
    leaf_route_id = scored.route.route_id
    route_id = _preferred_combo_alias(config, scored.route.canonical_id) or leaf_route_id
    return {
        "route_id": route_id,
        "leaf_route_id": leaf_route_id,
        "canonical_id": scored.route.canonical_id,
        "provider_id": scored.route.provider_id,
        "model_id": scored.route.model_id,
        "quality_score": scored.quality_score,
        "total_score": round(scored.total_score, 2),
        "reason": scored.reason,
    }


def _result_to_dict(result) -> dict:
    """Serialize an AutoSelectResult to JSON-safe dict."""
    return {
        "primary": _scored_to_dict(result.primary),
        "fallback_1": _scored_to_dict(result.fallback_1),
        "fallback_2": _scored_to_dict(result.fallback_2),
        "global_last_fallback": result.global_last_fallback,
        "explanation": result.explanation,
        "warnings": result.warnings,
    }


@router.get("/api/bsl-matrix/state")
async def bsl_matrix_state():
    """Return current BSL model family config + available route families."""
    config = _hook("cs_get_config", cs_get_config)()
    from app.middleware.bsl_benchmark_sheet import (
        ALL_CATEGORIES,
        ALL_TIERS,
        GLOBAL_LAST_FALLBACK_FAMILY,
    )
    from app.middleware.route_registry import build_route_registry, list_available_families

    bsl_cfg = {}
    if isinstance(config, dict):
        bsl_models = config.get("bsl_models", {})
        if isinstance(bsl_models, dict):
            bsl_cfg = bsl_models
    registry = build_route_registry(config)
    available = list_available_families(registry, enabled_only=True)
    return JSONResponse(
        {
            "bsl_models": bsl_cfg,
            "available_families": available,
            "all_categories": list(ALL_CATEGORIES),
            "all_tiers": list(ALL_TIERS),
            "global_last_fallback": GLOBAL_LAST_FALLBACK_FAMILY,
        }
    )


@router.post("/api/bsl-matrix/auto-select-preview")
async def bsl_matrix_auto_select_preview(request: Request):
    """Run auto-select for a cell (or full matrix) without applying changes."""
    config = _hook("cs_get_config", cs_get_config)()
    from app.middleware.bsl_auto_select import auto_select_cell, auto_select_full_matrix

    try:
        body = await request.json()
        category = body.get("category")
        tier = body.get("tier")
        if category and tier:
            result = auto_select_cell(config, category, tier)
            return JSONResponse(
                {
                    "primary": _scored_to_dict(result.primary),
                    "fallback_1": _scored_to_dict(result.fallback_1),
                    "fallback_2": _scored_to_dict(result.fallback_2),
                    "global_last_fallback": result.global_last_fallback,
                    "explanation": result.explanation,
                    "warnings": result.warnings,
                }
            )
        matrix = auto_select_full_matrix(config)
        return JSONResponse(
            {
                cat: {t: _result_to_dict(matrix[cat][t]) for t in matrix[cat]}
                for cat in matrix
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/api/bsl-lite-matrix/auto-select-preview")
async def bsl_lite_matrix_auto_select_preview(request: Request):
    """Run auto-select for a BSL-Lite cell (or full matrix) without applying changes."""
    config = _hook("cs_get_config", cs_get_config)()
    from app.middleware.bsl_auto_select import auto_select_cell, auto_select_full_matrix

    try:
        body = await request.json()
        category = body.get("category")
        tier = body.get("tier")
        if category and tier:
            result = auto_select_cell(config, category, tier, target="bsl_lite")
            return JSONResponse(
                {
                    "primary": _scored_to_dict(result.primary),
                    "fallback_1": _scored_to_dict(result.fallback_1),
                    "fallback_2": _scored_to_dict(result.fallback_2),
                    "global_last_fallback": result.global_last_fallback,
                    "explanation": result.explanation,
                    "warnings": result.warnings,
                }
            )
        matrix = auto_select_full_matrix(config, target="bsl_lite")
        return JSONResponse(
            {
                cat: {t: _result_to_dict(matrix[cat][t]) for t in matrix[cat]}
                for cat in matrix
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/api/bsl-agentic-matrix/auto-select-preview")
async def bsl_agentic_matrix_auto_select_preview(request: Request):
    """Run auto-select for a BSL-Agentic agent cell (or full matrix)."""
    config = _hook("cs_get_config", cs_get_config)()
    from app.middleware.bsl_auto_select import auto_select_cell, auto_select_full_matrix

    try:
        body = await request.json()
        category = body.get("category")
        tier = body.get("tier")
        if category and tier:
            result = auto_select_cell(config, category, tier, target="bsl_agentic")
            return JSONResponse(
                {
                    "primary": _scored_to_dict(result.primary),
                    "fallback_1": _scored_to_dict(result.fallback_1),
                    "fallback_2": _scored_to_dict(result.fallback_2),
                    "global_last_fallback": result.global_last_fallback,
                    "explanation": result.explanation,
                    "warnings": result.warnings,
                }
            )
        matrix = auto_select_full_matrix(config, target="bsl_agentic")
        return JSONResponse(
            {
                cat: {t: _result_to_dict(matrix[cat][t]) for t in matrix[cat]}
                for cat in matrix
            }
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/api/bsl-matrix/apply")
async def bsl_matrix_apply(request: Request):
    """Apply BSL model config changes (bsl_models section)."""
    try:
        body = await request.json()
        bsl_models = body.get("bsl_models", {})
        tools = body.get("tools", {})
        replace_runtime_cfg = _hook("_replace_runtime_config", _replace_runtime_config)

        def _commit_matrix_apply():
            with cs_write_lock:
                config = _hook("cs_get_config", cs_get_config)()
                new_config = copy.deepcopy(config)
                new_config["bsl_models"] = copy.deepcopy(bsl_models)
                if not isinstance(new_config.get("tools"), dict):
                    new_config["tools"] = {}
                if isinstance(tools, dict):
                    new_config["tools"].update(tools)

                bsl_models_mut = new_config["bsl_models"]
                for _bsl_key in ("bsl_lite", "bsl_agentic", "bsl_agentic_ultra"):
                    _bsl_sec = bsl_models_mut.get(_bsl_key) if isinstance(bsl_models_mut, dict) else None
                    _flag_key = f"{_bsl_key}_router"
                    if isinstance(_bsl_sec, dict) and "enabled" in _bsl_sec:
                        new_config["tools"][_flag_key] = bool(_bsl_sec["enabled"])
                    elif _flag_key in new_config["tools"]:
                        if isinstance(bsl_models_mut, dict) and isinstance(bsl_models_mut.get(_bsl_key), dict):
                            bsl_models_mut[_bsl_key]["enabled"] = bool(new_config["tools"][_flag_key])

                replace_runtime_cfg(new_config)

        await asyncio.to_thread(_commit_matrix_apply)
        return JSONResponse({"status": "success"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── Key Verification, Model Smoke Test & Model Discovery ─────────────────────


@router.post("/api/verify-key")
async def verify_key(request: Request):
    """Probe a provider's models endpoint to verify an API key is valid."""
    config = _hook("cs_get_config", cs_get_config)()
    try:
        body = await request.json()
        provider_id = (body.get("provider_id") or "").strip()
        provider_format = (body.get("format") or "").strip().lower()
        api_key = body.get("api_key", "")
        base_url = (body.get("base_url") or "").rstrip("/")
        if not api_key:
            return JSONResponse({"ok": False, "error": "No API key provided"})
        if not base_url:
            return JSONResponse({"ok": False, "error": "No base URL provided"})

        provider_cfg = config.get("providers", {}).get(provider_id, {})
        effective_format = provider_format or str(provider_cfg.get("format", "")).lower()

        try:
            from app.security.key_scanner import scan_single_key

            scan_findings = scan_single_key(
                api_key, base_url, effective_format, body.get("header_custom")
            )
            blocks = [f for f in scan_findings if f.severity == "block"]
            if blocks:
                return JSONResponse(
                    {
                        "ok": False,
                        "error": "Security scan failed",
                        "scan_findings": [f.__dict__ for f in scan_findings],
                        "blocked": True,
                    }
                )
        except Exception:
            pass

        is_custom = (
            provider_cfg.get("type") in ("custom", "image_custom", "video_custom")
            or not provider_cfg
        )
        is_custom_text = (
            effective_format in {"openai", "openai-responses", "anthropic", "gemini"}
            and is_custom
        )
        is_custom_image_video = (
            effective_format in {"openai-image", "openai-video"} and is_custom
        )
        probe_url = (
            build_custom_models_probe_url(base_url)
            if (is_custom_text or is_custom_image_video)
            else f"{base_url}/models"
        )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        verify_cfg = dict(provider_cfg) if isinstance(provider_cfg, dict) else {}
        profile_override = str(body.get("header_profile") or "").strip().lower()
        if profile_override:
            verify_cfg["header_profile"] = profile_override
        if "header_custom" in body and body.get("header_custom") is not None:
            verify_cfg["header_custom"] = body.get("header_custom")
        inject_fn = _hook("_inject_provider_headers", _inject_provider_headers)
        inject_fn(
            headers,
            provider_id or "",
            {"api_key": api_key, "base_url": base_url},
            verify_cfg,
        )
        if "User-Agent" not in headers:
            stealth = _hook("_STEALTH_USER_AGENTS", _STEALTH_USER_AGENTS)
            _ua = stealth.get(provider_id or "")
            if _ua:
                headers["User-Agent"] = _ua
        try:
            client = _hook("http_client", None)
            resp = await client.get(probe_url, headers=headers, timeout=30.0)
            ok = resp.status_code in (200, 206)
            data = None
            if ok:
                try:
                    data = resp.json()
                except (ValueError, KeyError):
                    pass
            return JSONResponse({"ok": ok, "status": resp.status_code, "data": data})
        except Exception as e:
            return JSONResponse({"ok": False, "error": str(e)})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)


_MODEL_TEST_SEMAPHORE = asyncio.Semaphore(3)
_MODEL_TEST_TIMEOUT_S = 75.0


@router.post("/api/test-model")
async def test_model(request: Request):
    """Smoke-test a configured provider/model through BSL's normal routing path."""
    config = _hook("cs_get_config", cs_get_config)()
    sem = _hook("_MODEL_TEST_SEMAPHORE", _MODEL_TEST_SEMAPHORE)
    timeout_s = _hook("_MODEL_TEST_TIMEOUT_S", _MODEL_TEST_TIMEOUT_S)
    try:
        body = await request.json()
        provider = (body.get("provider") or "").strip()
        model = (body.get("model") or "").strip()
        if not provider or not model:
            return JSONResponse(
                {"ok": False, "error": "provider and model required"}, status_code=400
            )
        if provider not in config.get("providers", {}):
            return JSONResponse(
                {"ok": False, "error": f"Unknown provider: {provider}"}, status_code=404
            )

        if sem.locked():
            return JSONResponse(
                {
                    "ok": False,
                    "error": "Model tests are still running — wait a moment and retry.",
                },
                status_code=429,
            )

        async with sem:
            try:
                if provider == "antigravity":
                    test_ag_fn = _hook("_test_antigravity_model", _test_antigravity_model)
                    return await asyncio.wait_for(
                        test_ag_fn(provider, model),
                        timeout=timeout_s,
                    )

                probe_body = {
                    "model": f"{provider}/{model}",
                    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
                    "max_tokens": 8,
                    "temperature": 0,
                    "stream": False,
                    "_bsl_test_probe": True,
                }
                process_fn = _hook("_process_chat_completion", None)
                resp = await asyncio.wait_for(
                    process_fn(dict(probe_body)),
                    timeout=timeout_s,
                )
                if getattr(resp, "status_code", 200) in (502, 503, 504):
                    await asyncio.sleep(0.5)
                    resp = await asyncio.wait_for(
                        process_fn(dict(probe_body)),
                        timeout=timeout_s,
                    )
            except asyncio.TimeoutError:
                return JSONResponse(
                    {
                        "ok": False,
                        "status": 504,
                        "error": f"Test timed out after {timeout_s:.0f}s "
                        "(thinking model or slow upstream)",
                    },
                    status_code=504,
                )
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            raw = getattr(resp, "body", b"")
            try:
                detail = (
                    raw.decode("utf-8", errors="replace")
                    if isinstance(raw, (bytes, bytearray))
                    else str(raw)
                )
            except Exception:
                detail = f"HTTP {status}"
            return JSONResponse(
                {"ok": False, "status": status, "error": detail[:800]}, status_code=status
            )
        return JSONResponse({"ok": True, "status": status})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@router.post("/api/providers/{provider_id}/discover-models")
async def discover_provider_models(provider_id: str):
    """Probe upstream /v1/models and return discovered models without modifying config."""
    config = _hook("cs_get_config", cs_get_config)()
    provider_config = config.get("providers", {}).get(provider_id)
    if not provider_config:
        return JSONResponse({"error": f"Unknown provider: {provider_id}"}, status_code=404)
    _hook("clear_discovery_cache", clear_discovery_cache)(provider_id)
    result = await _hook("discover_models", discover_models)(
        provider_id, provider_config, _hook("http_client", None)
    )
    return JSONResponse(result)


@router.post("/api/providers/{provider_id}/apply-discovered-models")
async def apply_discovered_models_endpoint(provider_id: str):
    """Probe upstream and merge discovered models into config."""
    # Phase 1: unlocked read of just this provider for the upstream network probe.
    live_cfg = _hook("cs_get_config", cs_get_config)()
    cand = (live_cfg.get("providers") or {}).get(provider_id) if isinstance(live_cfg, dict) else None
    if not isinstance(cand, dict):
        fallback_cfg = _hook("get_mutable_config", get_mutable_config)()
        cand = (fallback_cfg.get("providers") or {}).get(provider_id) if isinstance(fallback_cfg, dict) else None
    if not isinstance(cand, dict):
        return JSONResponse({"error": f"Unknown provider: {provider_id}"}, status_code=404)
    probe_prov = copy.deepcopy(cand)

    _hook("clear_discovery_cache", clear_discovery_cache)(provider_id)
    result = await _hook("discover_models", discover_models)(
        provider_id, probe_prov, _hook("http_client", None)
    )
    if not result.get("discovered") and result.get("source") == "error":
        return JSONResponse(
            {"error": result.get("error", "Discovery failed")}, status_code=502
        )

    discovered_models = [
        m for m in (result.get("models") or []) if isinstance(m, dict) and m.get("id")
    ]
    discovered_ids = {m["id"] for m in discovered_models}
    replace_runtime_cfg = _hook("_replace_runtime_config", _replace_runtime_config)

    # Phase 2: re-read fresh live config under cs_write_lock and merge only new models
    # so concurrent edits during upstream discovery are never clobbered.
    def _commit_discovered_models():
        with cs_write_lock:
            fresh_cfg = _hook("get_mutable_config", get_mutable_config)()
            fresh_provs = fresh_cfg.get("providers") if isinstance(fresh_cfg, dict) else None
            if (
                not isinstance(fresh_provs, dict)
                or provider_id not in fresh_provs
                or not isinstance(fresh_provs[provider_id], dict)
            ):
                return None
            fresh_prov = fresh_provs[provider_id]
            existing_models = list(fresh_prov.get("models") or [])
            existing_ids = {m.get("id") for m in existing_models if isinstance(m, dict)}
            initial_existing_count = len(existing_ids)
            enabled_conn_indexes = [
                i
                for i, c in enumerate(fresh_prov.get("connections", []))
                if isinstance(c, dict) and c.get("enabled", True)
            ] or [0]
            added = []
            for m in discovered_models:
                mid = m["id"]
                if mid not in existing_ids:
                    existing_models.append(
                        {
                            "id": mid,
                            "name": mid,
                            "thinking": "auto",
                            "connection_indexes": list(enabled_conn_indexes),
                            "enabled": True,
                        }
                    )
                    existing_ids.add(mid)
                    added.append(mid)
            fresh_prov["models"] = existing_models
            replace_runtime_cfg(fresh_cfg)
            return {
                "provider": provider_id,
                "provider_id": provider_id,
                "rev": _current_provider_rev(provider_id),
                "discovered": len(discovered_ids),
                "added": added,
                "existing": initial_existing_count,
                "total": len(existing_models),
            }

    try:
        payload = await asyncio.to_thread(_commit_discovered_models)
    except Exception as _e:
        return JSONResponse({"error": f"Failed to persist config: {_e}"}, status_code=500)
    if payload is None:
        return JSONResponse({"error": f"Unknown provider: {provider_id}"}, status_code=404)
    return JSONResponse(payload)
