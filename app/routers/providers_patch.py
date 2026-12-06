"""Granular Provider, Connection, Model, and Settings PATCH API (Phase 2).

Replaces full-blob ~927 KB ``POST /api/config`` UI mutations with scoped,
single-row SQLite WAL transactions (< 3 ms) + incremental in-memory snapshot
updates + debounced background YAML mirroring.

Fallback contract: when ``BSL_STORAGE_BACKEND=yaml`` is set, every endpoint
falls back seamlessly to mutating a ``get_mutable_config()`` snapshot through
``main._replace_runtime_config()``.
"""
from __future__ import annotations

import asyncio
import collections
import copy
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, Response

from app.circuit_breaker import reconfigure_breaker
from app.config_state import (
    _CONFIG_WRITE_LOCK,
    _YAML_DUMPER,
    get_config as cs_get_config,
    get_mutable_config,
    patch_provider_cached,
    patch_section_cached,
    remove_provider_cached,
)
from app.crypto import clone_config_for_encryption, encrypt_config_secrets
from app.storage.sqlite_store import (
    RevisionConflictError,
    get_state_store,
    is_sqlite_enabled,
    resolve_state_db_path,
)
from app.storage.yaml_mirror import yaml_mirror
from app.utils.model_resolver import reset_provider_round_robin_state

providers_patch_router = APIRouter()

_ALLOWED_SETTINGS_SECTIONS = frozenset(
    {
        "server",
        "admin",
        "tools",
        "mitm",
        "watchdog",
        "update",
        "combos",
        "aliases",
        "keys",
        "claude_code_aliases",
        "error_prevention",
        "bsl_models",
        "antigravity_integration",
        "antigravity_oauth",
        "claude_code_integration",
    }
)


def _main():
    from app import main as main_app
    return main_app


def _store():
    return get_state_store(_main()._CONFIG_YAML_PATH)


def _reset_routing_caches(reset_antiban: bool = True) -> None:
    m = _main()
    m.ROUND_ROBIN_STATE.clear()
    reset_provider_round_robin_state()
    if reset_antiban:
        try:
            m._oauth_antiban.reset_all()
        except Exception:
            pass


def _sync_single_provider_after_sqlite(
    provider_id: str,
    *,
    reconfigure_cb: bool = False,
    reset_antiban: bool = False,
) -> tuple[Dict[str, Any], int]:
    """Read back the authoritative decrypted provider from SQLite, incrementally
    update the in-memory snapshot, and arm the debounced YAML mirror."""
    store = _store()
    res = store.get_provider(provider_id, include_models=True, decrypt=True)
    if res is None:
        raise KeyError(f"Provider '{provider_id}' not found")
    prov_dec, rev = res
    patch_provider_cached(provider_id, prov_dec)
    if reconfigure_cb:
        reconfigure_breaker(cs_get_config())
    _reset_routing_caches(reset_antiban=reset_antiban)
    yaml_mirror.schedule()
    return prov_dec, rev


def _maybe_allocate_proxy_hub_for_provider(provider_id: str, prov_dec: Dict[str, Any]) -> bool:
    """Run Proxy Hub auto-allocation if this provider/connections use unified links."""
    conns = prov_dec.get("connections")
    if not isinstance(conns, list) or not conns:
        return False
    try:
        from app.proxy_hub_bridge import (
            allocate_provider_lanes,
            is_unified_proxy_link,
        )

        prov_proxy = str(prov_dec.get("proxy_url") or "").strip()
        prov_unified = is_unified_proxy_link(prov_proxy)
        auto_all = bool(prov_dec.get("auto_proxy_hub", False)) or prov_unified
        changed = False
        if prov_unified:
            for c in conns:
                if isinstance(c, dict) and not str(c.get("proxy_url") or "").strip():
                    c["proxy_url"] = prov_proxy
                    changed = True
        has_unified = auto_all or any(
            isinstance(c, dict) and is_unified_proxy_link(c.get("proxy_url"))
            for c in conns
        )
        if not has_unified:
            return changed
        assigned = allocate_provider_lanes(
            provider_id,
            conns,
            config=cs_get_config(),
            auto_assign_unconfigured=auto_all,
        )
        return changed or bool(assigned)
    except Exception as exc:
        print(f"[ProxyHub] provider patch allocation warning for {provider_id}: {exc}", flush=True)
        return False


def _internal_error_response(exc: Exception, context: str) -> JSONResponse:
    print(f"[ProvidersPatch] {context} failed ({type(exc).__name__}): {exc}", flush=True)
    return JSONResponse({"error": "Internal server error"}, status_code=500)


def _remap_quota_and_usage_caches(
    provider_id: str,
    old_c_list: List[Any],
    new_c_list: List[Any],
) -> None:
    """Remap or evict index-keyed _OAUTH_QUOTA and _CONNECTION_USAGE entries when
    connections are reordered or deleted so no surviving connection inherits a
    sibling's quota or usage window."""
    try:
        m = _main()
        old_idx_by_id: Dict[Any, collections.deque] = collections.defaultdict(collections.deque)
        for o_idx, oc in enumerate(old_c_list or []):
            oid = m._connection_identity(oc)
            if oid is not None:
                old_idx_by_id[oid].append(o_idx)
        idx_remap: Dict[int, int] = {}
        for n_idx, nc in enumerate(new_c_list or []):
            nid = m._connection_identity(nc)
            if nid is not None and old_idx_by_id.get(nid):
                idx_remap[old_idx_by_id[nid].popleft()] = n_idx
        changed = len(new_c_list or []) != len(old_c_list or []) or any(
            k != v for k, v in idx_remap.items()
        )
        if not changed:
            return
        if provider_id in m._OAUTH_QUOTA and isinstance(m._OAUTH_QUOTA[provider_id], dict):
            old_q = m._OAUTH_QUOTA[provider_id]
            m._OAUTH_QUOTA[provider_id] = {
                new_i: old_q[old_i]
                for old_i, new_i in idx_remap.items()
                if old_i in old_q
            }
        with m._oauth_antiban._CONNECTION_USAGE_LOCK:
            old_indices_to_pop = set(range(len(old_c_list or []))) | set(idx_remap.keys())
            old_u = {
                old_i: m._oauth_antiban._CONNECTION_USAGE.pop((str(provider_id), old_i), None)
                for old_i in old_indices_to_pop
            }
            for old_i, new_i in idx_remap.items():
                dq = old_u.get(old_i)
                if dq is not None:
                    m._oauth_antiban._CONNECTION_USAGE[(str(provider_id), new_i)] = dq
        m._QUOTA_CACHE["ts"] = 0.0
        m._QUOTA_CACHE["providers"] = {}
    except Exception:
        pass


def _ensure_sqlite_seeded() -> None:
    """Ensure SQLite store contains the current in-memory config before granular ops."""
    store = _store()
    if not store.is_initialized():
        cfg = cs_get_config()
        if isinstance(cfg, dict) and cfg:
            store.save_full_config(cfg, already_encrypted=False, yaml_sync_path=_main()._CONFIG_YAML_PATH)


# ---------------------------------------------------------------------------
# Storage Diagnostics & YAML Export / Flush
# ---------------------------------------------------------------------------


@providers_patch_router.get("/api/storage/status")
async def storage_status():
    def _work():
        cfg = cs_get_config() or {}
        provs = cfg.get("providers") or {}
        n_conns = sum(len(p.get("connections") or []) for p in provs.values() if isinstance(p, dict))
        n_models = sum(len(p.get("models") or []) for p in provs.values() if isinstance(p, dict))
        yaml_path = _main()._CONFIG_YAML_PATH
        yaml_bytes = os.path.getsize(yaml_path) if os.path.exists(yaml_path) else 0
        sqlite_on = is_sqlite_enabled()
        db_path = resolve_state_db_path(yaml_path)
        db_bytes = os.path.getsize(db_path) if os.path.exists(db_path) else 0
        config_rev = _store().get_config_rev() if sqlite_on else 0
        provider_revs = _store().get_provider_revs() if sqlite_on else {}
        return {
            "backend": "sqlite" if sqlite_on else "yaml",
            "sqlite_enabled": sqlite_on,
            "db_path": db_path,
            "db_bytes": db_bytes,
            "yaml_path": yaml_path,
            "yaml_bytes": yaml_bytes,
            "config_rev": config_rev,
            "provider_revs": provider_revs,
            "counts": {
                "providers": len(provs),
                "connections": n_conns,
                "models": n_models,
            },
            "yaml_mirror": yaml_mirror.status(),
        }

    return JSONResponse(await asyncio.to_thread(_work))


@providers_patch_router.post("/api/storage/flush-yaml")
async def flush_yaml_mirror():
    def _work():
        t0 = time.perf_counter()
        flushed = yaml_mirror.flush_now(force=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        yp = _main()._CONFIG_YAML_PATH
        return {
            "ok": True,
            "flushed": flushed,
            "elapsed_ms": elapsed_ms,
            "yaml_bytes": os.path.getsize(yp) if os.path.exists(yp) else 0,
        }

    return JSONResponse(await asyncio.to_thread(_work))


@providers_patch_router.get("/api/config/export.yaml")
async def export_config_yaml():
    def _work() -> str:
        cfg = cs_get_config() or {}
        enc = encrypt_config_secrets(clone_config_for_encryption(cfg))
        return yaml.dump(enc, Dumper=_YAML_DUMPER, default_flow_style=False, sort_keys=False)

    content = await asyncio.to_thread(_work)
    return Response(
        content=content,
        media_type="application/x-yaml",
        headers={"Content-Disposition": 'attachment; filename="config.export.yaml"'},
    )


# ---------------------------------------------------------------------------
# Provider CRUD (Granular)
# ---------------------------------------------------------------------------


@providers_patch_router.get("/api/providers/{provider_id}")
async def get_single_provider(provider_id: str, include_models: bool = Query(True)):
    def _work():
        if is_sqlite_enabled():
            with _CONFIG_WRITE_LOCK:
                _ensure_sqlite_seeded()
                res = _store().get_provider(provider_id, include_models=include_models, decrypt=True)
                if res is not None:
                    prov, rev = res
                    return {"provider_id": provider_id, "provider": prov, "rev": rev}
        cfg = cs_get_config() or {}
        prov = (cfg.get("providers") or {}).get(provider_id)
        if not isinstance(prov, dict):
            return None
        out = dict(prov)
        if not include_models:
            out.pop("models", None)
        return {"provider_id": provider_id, "provider": out, "rev": 0}

    data = await asyncio.to_thread(_work)
    if data is None:
        return JSONResponse({"error": f"Provider '{provider_id}' not found"}, status_code=404)
    return JSONResponse(data)


@providers_patch_router.get("/api/providers/{provider_id}/models")
async def get_provider_models(provider_id: str):
    def _work():
        if is_sqlite_enabled():
            with _CONFIG_WRITE_LOCK:
                _ensure_sqlite_seeded()
                res = _store().get_provider(provider_id, include_models=True, decrypt=False)
                if res is not None:
                    prov, rev = res
                    return {
                        "provider_id": provider_id,
                        "models": prov.get("models") or [],
                        "rev": rev,
                    }
        cfg = cs_get_config() or {}
        prov = (cfg.get("providers") or {}).get(provider_id)
        if not isinstance(prov, dict):
            return None
        return {
            "provider_id": provider_id,
            "models": prov.get("models") or [],
            "rev": 0,
        }

    data = await asyncio.to_thread(_work)
    if data is None:
        return JSONResponse({"error": f"Provider '{provider_id}' not found"}, status_code=404)
    return JSONResponse(data)


@providers_patch_router.post("/api/providers")
async def create_provider_endpoint(request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "Body must be a JSON object"}, status_code=400)
        provider_id = str(body.get("id") or body.get("provider_id") or "").strip()
        if not provider_id:
            return JSONResponse({"error": "Provider 'id' is required"}, status_code=400)
        provider_data = body.get("provider") if isinstance(body.get("provider"), dict) else {
            k: v for k, v in body.items() if k not in ("id", "provider_id")
        }

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                normalized_wrap = m.normalize_custom_text_provider_urls(
                    {"providers": {provider_id: dict(provider_data)}}
                )
                clean_prov = normalized_wrap["providers"][provider_id]
                _maybe_allocate_proxy_hub_for_provider(provider_id, clean_prov)
                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    prov_dec, rev = _store().create_provider(provider_id, clean_prov)
                    patch_provider_cached(provider_id, prov_dec)
                    reconfigure_breaker(cs_get_config())
                    _reset_routing_caches(reset_antiban=True)
                    yaml_mirror.schedule()
                    return prov_dec, rev
                mut = get_mutable_config()
                provs = mut.setdefault("providers", {})
                if provider_id in provs:
                    raise ValueError(f"Provider '{provider_id}' already exists")
                provs[provider_id] = clean_prov
                m._replace_runtime_config(mut)
                _reset_routing_caches(reset_antiban=True)
                return clean_prov, 0

        prov_dec, rev = await asyncio.to_thread(_work)
        return JSONResponse(
            {"status": "success", "provider_id": provider_id, "provider": prov_dec, "rev": rev},
            status_code=201,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409 if "already exists" in str(exc) else 400)
    except Exception as exc:
        return _internal_error_response(exc, "create_provider")


@providers_patch_router.patch("/api/providers/{provider_id}")
async def patch_provider_endpoint(provider_id: str, request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "Body must be a JSON object"}, status_code=400)
        expected_rev = body.get("expected_rev")

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    store = _store()
                    cur_res = store.get_provider(provider_id, include_models=False, decrypt=True)
                    if cur_res is None:
                        raise KeyError(f"Provider '{provider_id}' not found")
                    cand = copy.deepcopy(cur_res[0])
                    orig_conns = copy.deepcopy(cand.get("connections") or [])
                    patch_fields = {
                        k: v for k, v in body.items()
                        if k not in ("connections", "models", "_rev", "expected_rev", "_propagate_proxy")
                    }
                    for k, v in patch_fields.items():
                        if v is None and k in ("proxy_url", "auto_proxy_hub", "header_profile", "header_custom", "namespace"):
                            cand.pop(k, None)
                        else:
                            cand[k] = v
                    if "base_url" in body or "format" in body or "type" in body:
                        norm = m.normalize_custom_text_provider_urls(
                            {"providers": {provider_id: copy.deepcopy(cand)}}
                        )["providers"][provider_id]
                        if norm.get("base_url") != cand.get("base_url"):
                            cand["base_url"] = norm.get("base_url")
                            patch_fields["base_url"] = norm.get("base_url")
                    if body.get("_propagate_proxy") and "proxy_url" in body:
                        new_proxy = body.get("proxy_url")
                        clean_p = str(new_proxy or "").strip() if new_proxy else ""
                        for c in cand.get("connections") or []:
                            if not isinstance(c, dict):
                                continue
                            if clean_p:
                                if str(c.get("proxy_url") or "").strip() != clean_p:
                                    c["proxy_url"] = clean_p
                                    c.pop("proxy_lane_meta", None)
                            else:
                                c.pop("proxy_url", None)
                                c.pop("proxy_lane_meta", None)
                    if "proxy_url" in body or "auto_proxy_hub" in body:
                        _maybe_allocate_proxy_hub_for_provider(provider_id, cand)
                    cand_conns = cand.get("connections") or []
                    conn_updates: Optional[List[Dict[str, Any]]] = None
                    if cand_conns != orig_conns:
                        conn_updates = [
                            {
                                "proxy_url": c.get("proxy_url") if isinstance(c, dict) else None,
                                "proxy_lane_meta": c.get("proxy_lane_meta") if isinstance(c, dict) else None,
                            }
                            for c in cand_conns
                        ]
                    _, rev = store.patch_provider(
                        provider_id,
                        patch_fields,
                        expected_rev=expected_rev,
                        connection_updates=conn_updates,
                    )
                    prov_dec, rev = _sync_single_provider_after_sqlite(
                        provider_id,
                        reconfigure_cb=True,
                        reset_antiban=True,
                    )
                    # Return provider without 500-model payload bloat unless requested
                    light = {k: v for k, v in prov_dec.items() if k != "models"}
                    return light, rev

                mut = get_mutable_config()
                provs = mut.get("providers") or {}
                if provider_id not in provs or not isinstance(provs[provider_id], dict):
                    raise KeyError(f"Provider '{provider_id}' not found")
                for k, v in body.items():
                    if k in ("connections", "models", "_rev", "expected_rev", "_propagate_proxy"):
                        continue
                    if v is None and k in ("proxy_url", "auto_proxy_hub", "header_profile", "header_custom", "namespace"):
                        provs[provider_id].pop(k, None)
                    else:
                        provs[provider_id][k] = v
                if body.get("_propagate_proxy") and "proxy_url" in body:
                    clean_p = str(body.get("proxy_url") or "").strip() if body.get("proxy_url") else ""
                    for c in provs[provider_id].get("connections") or []:
                        if not isinstance(c, dict):
                            continue
                        if clean_p:
                            if str(c.get("proxy_url") or "").strip() != clean_p:
                                c["proxy_url"] = clean_p
                                c.pop("proxy_lane_meta", None)
                        else:
                            c.pop("proxy_url", None)
                            c.pop("proxy_lane_meta", None)
                mut = m.normalize_custom_text_provider_urls(mut)
                _maybe_allocate_proxy_hub_for_provider(provider_id, mut["providers"][provider_id])
                m._replace_runtime_config(mut)
                _reset_routing_caches(reset_antiban=True)
                light = {k: v for k, v in mut["providers"][provider_id].items() if k != "models"}
                return light, 0

        prov_light, rev = await asyncio.to_thread(_work)
        return JSONResponse(
            {"status": "success", "provider_id": provider_id, "provider": prov_light, "rev": rev}
        )
    except RevisionConflictError as exc:
        return JSONResponse(
            {"error": str(exc), "conflict": True, "current_rev": exc.current_rev},
            status_code=409,
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return _internal_error_response(exc, "patch_provider")


@providers_patch_router.delete("/api/providers/{provider_id}")
async def delete_provider_endpoint(provider_id: str):
    def _work():
        with _CONFIG_WRITE_LOCK:
            m = _main()
            if is_sqlite_enabled():
                _ensure_sqlite_seeded()
                deleted = _store().delete_provider(provider_id)
                if not deleted:
                    return False
                remove_provider_cached(provider_id)
                reconfigure_breaker(cs_get_config())
                _reset_routing_caches(reset_antiban=True)
                yaml_mirror.schedule()
                return True
            mut = get_mutable_config()
            provs = mut.get("providers") or {}
            if provider_id not in provs:
                return False
            del provs[provider_id]
            mut["_deleted_provider"] = {"id": provider_id}
            m._replace_runtime_config(mut)
            _reset_routing_caches(reset_antiban=True)
            return True

    deleted = await asyncio.to_thread(_work)
    if not deleted:
        return JSONResponse({"error": f"Provider '{provider_id}' not found"}, status_code=404)
    return JSONResponse({"status": "success", "provider_id": provider_id, "deleted": True})


# ---------------------------------------------------------------------------
# Connection CRUD & Reorder (Granular)
# ---------------------------------------------------------------------------


@providers_patch_router.post("/api/providers/{provider_id}/connections")
async def add_connection_endpoint(provider_id: str, request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "Body must be a JSON object"}, status_code=400)

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    store = _store()
                    conn_dec, rev = store.add_connection(provider_id, body)
                    full_res = store.get_provider(provider_id, include_models=False, decrypt=True)
                    if full_res is not None:
                        before_conns = copy.deepcopy(full_res[0].get("connections") or [])
                        if _maybe_allocate_proxy_hub_for_provider(provider_id, full_res[0]):
                            target_id = str(conn_dec.get("id") or "")
                            for idx, c in enumerate(full_res[0].get("connections") or []):
                                if not isinstance(c, dict):
                                    continue
                                orig_c = (
                                    before_conns[idx]
                                    if idx < len(before_conns) and isinstance(before_conns[idx], dict)
                                    else {}
                                )
                                lane_changed = (
                                    c.get("proxy_url") != orig_c.get("proxy_url")
                                    or c.get("proxy_lane_meta") != orig_c.get("proxy_lane_meta")
                                )
                                is_target = bool(target_id) and str(c.get("id") or "") == target_id
                                if lane_changed or is_target:
                                    cref_i = c.get("id") if c.get("id") else idx
                                    updated_c, rev = store.patch_connection(
                                        provider_id,
                                        cref_i,
                                        {
                                            "proxy_url": c.get("proxy_url"),
                                            "proxy_lane_meta": c.get("proxy_lane_meta"),
                                        },
                                    )
                                    if is_target:
                                        conn_dec = updated_c
                    _, rev = _sync_single_provider_after_sqlite(
                        provider_id,
                        reconfigure_cb=True,
                        reset_antiban=True,
                    )
                    return conn_dec, rev

                import secrets as _sec
                mut = get_mutable_config()
                provs = mut.get("providers") or {}
                if provider_id not in provs or not isinstance(provs[provider_id], dict):
                    raise KeyError(f"Provider '{provider_id}' not found")
                item = dict(body)
                if not item.get("id"):
                    item["id"] = _sec.token_urlsafe(12)
                provs[provider_id].setdefault("connections", []).append(item)
                new_idx = len(provs[provider_id]["connections"]) - 1
                for mdl in provs[provider_id].get("models") or []:
                    if isinstance(mdl, dict) and isinstance(mdl.get("connection_indexes"), list):
                        if new_idx not in mdl["connection_indexes"]:
                            mdl["connection_indexes"] = sorted(set(mdl["connection_indexes"]) | {new_idx})
                _maybe_allocate_proxy_hub_for_provider(provider_id, provs[provider_id])
                m._replace_runtime_config(mut)
                _reset_routing_caches(reset_antiban=True)
                return item, 0

        conn_dec, rev = await asyncio.to_thread(_work)
        return JSONResponse(
            {"status": "success", "provider_id": provider_id, "connection": conn_dec, "rev": rev},
            status_code=201,
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "add_connection")


@providers_patch_router.post("/api/providers/{provider_id}/connections/reorder")
async def reorder_connections_endpoint(provider_id: str, request: Request):
    try:
        body = await request.json()
        order = body.get("order") if isinstance(body, dict) else None
        if not isinstance(order, list):
            return JSONResponse({"error": "'order' must be a list of connection ids or indices"}, status_code=400)

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                old_prov = (cs_get_config().get("providers") or {}).get(provider_id) or {}
                old_c_list = copy.deepcopy(list(old_prov.get("connections") or []))

                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    new_c_list, rev = _store().reorder_connections(provider_id, order)
                    _sync_single_provider_after_sqlite(
                        provider_id,
                        reconfigure_cb=False,
                        reset_antiban=True,
                    )
                else:
                    mut = get_mutable_config()
                    prov = (mut.get("providers") or {}).get(provider_id)
                    if not isinstance(prov, dict):
                        raise KeyError(f"Provider '{provider_id}' not found")
                    conns = list(prov.get("connections") or [])
                    by_id: Dict[str, collections.deque] = collections.defaultdict(collections.deque)
                    for c in conns:
                        if isinstance(c, dict) and c.get("id"):
                            by_id[str(c["id"])].append(c)
                    reordered = []
                    used = set()
                    for ref in order:
                        c = None
                        if isinstance(ref, int) and not isinstance(ref, bool):
                            if 0 <= ref < len(conns):
                                c = conns[ref]
                        else:
                            q = by_id.get(str(ref))
                            while q and id(q[0]) in used:
                                q.popleft()
                            if q:
                                c = q.popleft()
                            elif isinstance(ref, str) and ref.isdigit():
                                idx = int(ref)
                                if 0 <= idx < len(conns):
                                    c = conns[idx]
                        if c is not None and id(c) not in used:
                            reordered.append(c)
                            used.add(id(c))
                    for c in conns:
                        if id(c) not in used:
                            reordered.append(c)
                    old_idx_by_obj = {id(c): i for i, c in enumerate(conns)}
                    idx_remap_y = {old_idx_by_obj[id(c)]: ni for ni, c in enumerate(reordered) if id(c) in old_idx_by_obj}
                    prov["connections"] = reordered
                    if any(k != v for k, v in idx_remap_y.items()):
                        for mdl in prov.get("models") or []:
                            if isinstance(mdl, dict) and isinstance(mdl.get("connection_indexes"), list):
                                mdl["connection_indexes"] = [idx_remap_y.get(x, x) for x in mdl["connection_indexes"]]
                    m._replace_runtime_config(mut)
                    _reset_routing_caches(reset_antiban=True)
                    new_c_list, rev = reordered, 0

                _remap_quota_and_usage_caches(provider_id, old_c_list, new_c_list)
                return new_c_list, rev

        new_conns, rev = await asyncio.to_thread(_work)
        return JSONResponse(
            {"status": "success", "provider_id": provider_id, "connections": new_conns, "rev": rev}
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "reorder_connections")


@providers_patch_router.patch("/api/providers/{provider_id}/connections/{conn_ref:path}")
async def patch_connection_endpoint(provider_id: str, conn_ref: str, request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "Body must be a JSON object"}, status_code=400)
        expected_rev = body.get("expected_rev")

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    store = _store()
                    conn_dec, rev = store.patch_connection(
                        provider_id,
                        conn_ref,
                        body,
                        expected_rev=expected_rev,
                    )
                    if "proxy_url" in body:
                        full_res = store.get_provider(provider_id, include_models=False, decrypt=True)
                        if full_res is not None:
                            before_conns = copy.deepcopy(full_res[0].get("connections") or [])
                            if _maybe_allocate_proxy_hub_for_provider(provider_id, full_res[0]):
                                target_id = str(conn_dec.get("id") or "")
                                for idx, c in enumerate(full_res[0].get("connections") or []):
                                    if not isinstance(c, dict):
                                        continue
                                    orig_c = before_conns[idx] if idx < len(before_conns) and isinstance(before_conns[idx], dict) else {}
                                    lane_changed = (
                                        c.get("proxy_url") != orig_c.get("proxy_url")
                                        or c.get("proxy_lane_meta") != orig_c.get("proxy_lane_meta")
                                    )
                                    is_target = (
                                        (bool(target_id) and str(c.get("id") or "") == target_id)
                                        or (not target_id and str(conn_ref).isdigit() and idx == int(conn_ref))
                                    )
                                    if lane_changed or is_target:
                                        cref_i = c.get("id") if c.get("id") else idx
                                        updated_c, rev = store.patch_connection(
                                            provider_id,
                                            cref_i,
                                            {
                                                "proxy_url": c.get("proxy_url"),
                                                "proxy_lane_meta": c.get("proxy_lane_meta"),
                                            },
                                        )
                                        if is_target:
                                            conn_dec = updated_c
                    _, rev = _sync_single_provider_after_sqlite(
                        provider_id,
                        reconfigure_cb=True,
                        reset_antiban=True,
                    )
                    return conn_dec, rev

                mut = get_mutable_config()
                prov = (mut.get("providers") or {}).get(provider_id)
                if not isinstance(prov, dict):
                    raise KeyError(f"Provider '{provider_id}' not found")
                conns = prov.get("connections") or []
                target = None
                for c in conns:
                    if isinstance(c, dict) and c.get("id") and str(c.get("id")) == str(conn_ref):
                        target = c
                        break
                if target is None and str(conn_ref).isdigit():
                    idx = int(conn_ref)
                    if 0 <= idx < len(conns):
                        target = conns[idx]
                if target is None:
                    raise KeyError(f"Connection '{conn_ref}' not found in provider '{provider_id}'")
                for k, v in body.items():
                    if k in ("_rev", "expected_rev", "_allow_blank_key"):
                        continue
                    if k in ("api_key", "refresh_token", "access_token") and v in ("", None) and target.get(k) and not body.get("_allow_blank_key"):
                        continue
                    if v is None and k in ("proxy_url", "proxy_lane_meta"):
                        target.pop(k, None)
                    else:
                        target[k] = v
                _maybe_allocate_proxy_hub_for_provider(provider_id, prov)
                m._replace_runtime_config(mut)
                _reset_routing_caches(reset_antiban=True)
                return target, 0

        conn_dec, rev = await asyncio.to_thread(_work)
        return JSONResponse(
            {"status": "success", "provider_id": provider_id, "connection": conn_dec, "rev": rev}
        )
    except RevisionConflictError as exc:
        return JSONResponse(
            {"error": str(exc), "conflict": True, "current_rev": exc.current_rev},
            status_code=409,
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "patch_connection")


@providers_patch_router.delete("/api/providers/{provider_id}/connections/{conn_ref:path}")
async def delete_connection_endpoint(provider_id: str, conn_ref: str):
    try:
        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                old_prov = (cs_get_config().get("providers") or {}).get(provider_id) or {}
                old_c_list = copy.deepcopy(list(old_prov.get("connections") or []))

                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    deleted, rev = _store().delete_connection(provider_id, conn_ref)
                    if not deleted:
                        return False, rev
                    prov_dec, rev = _sync_single_provider_after_sqlite(
                        provider_id,
                        reconfigure_cb=True,
                        reset_antiban=True,
                    )
                    _remap_quota_and_usage_caches(provider_id, old_c_list, prov_dec.get("connections") or [])
                    return True, rev

                mut = get_mutable_config()
                prov = (mut.get("providers") or {}).get(provider_id)
                if not isinstance(prov, dict):
                    raise KeyError(f"Provider '{provider_id}' not found")
                conns = prov.get("connections") or []
                idx_del = None
                for i, c in enumerate(conns):
                    if isinstance(c, dict) and c.get("id") and str(c.get("id")) == str(conn_ref):
                        idx_del = i
                        break
                if idx_del is None and str(conn_ref).isdigit():
                    idx = int(conn_ref)
                    if 0 <= idx < len(conns):
                        idx_del = idx
                if idx_del is None:
                    return False, 0
                removed = conns.pop(idx_del)
                for mdl in prov.get("models") or []:
                    if isinstance(mdl, dict) and isinstance(mdl.get("connection_indexes"), list):
                        mdl["connection_indexes"] = [
                            (x - 1 if isinstance(x, int) and x > idx_del else x)
                            for x in mdl["connection_indexes"]
                            if x != idx_del
                        ]
                mut["_deleted_connection"] = {
                    "provider": provider_id,
                    "id": removed.get("id") if isinstance(removed, dict) else "",
                }
                m._replace_runtime_config(mut)
                _reset_routing_caches(reset_antiban=True)
                _remap_quota_and_usage_caches(provider_id, old_c_list, conns)
                return True, 0

        deleted, rev = await asyncio.to_thread(_work)
        if not deleted:
            return JSONResponse({"error": f"Connection '{conn_ref}' not found"}, status_code=404)
        return JSONResponse({"status": "success", "provider_id": provider_id, "deleted": True, "rev": rev})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "delete_connection")


# ---------------------------------------------------------------------------
# Model Catalog CRUD (Granular — 1 row instead of 5,114)
# ---------------------------------------------------------------------------


def _patch_model_impl(provider_id: str, model_id: str, patch: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], int]:
    with _CONFIG_WRITE_LOCK:
        m = _main()
        if is_sqlite_enabled():
            _ensure_sqlite_seeded()
            updated, rev = _store().patch_model(provider_id, model_id, patch)
            if updated is None:
                return None, rev
            _, rev = _sync_single_provider_after_sqlite(
                provider_id,
                reconfigure_cb=False,
                reset_antiban=False,
            )
            return updated, rev

        mut = get_mutable_config()
        prov = (mut.get("providers") or {}).get(provider_id)
        if not isinstance(prov, dict):
            raise KeyError(f"Provider '{provider_id}' not found")
        updated = None
        for entry in prov.get("models") or []:
            if isinstance(entry, dict) and str(entry.get("id") or "") == model_id:
                for k, v in patch.items():
                    if k not in ("_rev", "expected_rev"):
                        entry[k] = v
                updated = entry
        if updated is None:
            return None, 0
        m._replace_runtime_config(mut)
        _reset_routing_caches(reset_antiban=False)
        return updated, 0


def _delete_model_impl(provider_id: str, model_id: str) -> Tuple[bool, int]:
    with _CONFIG_WRITE_LOCK:
        m = _main()
        if is_sqlite_enabled():
            _ensure_sqlite_seeded()
            deleted, rev = _store().delete_model(provider_id, model_id)
            if not deleted:
                return False, rev
            _, rev = _sync_single_provider_after_sqlite(
                provider_id,
                reconfigure_cb=False,
                reset_antiban=False,
            )
            return True, rev

        mut = get_mutable_config()
        prov = (mut.get("providers") or {}).get(provider_id)
        if not isinstance(prov, dict):
            raise KeyError(f"Provider '{provider_id}' not found")
        models = prov.get("models") or []
        kept = [x for x in models if not (isinstance(x, dict) and str(x.get("id") or "") == model_id)]
        if len(kept) == len(models):
            return False, 0
        prov["models"] = kept
        mut["_deleted_model"] = {"provider": provider_id, "id": model_id}
        m._replace_runtime_config(mut)
        _reset_routing_caches(reset_antiban=False)
        return True, 0


@providers_patch_router.post("/api/providers/{provider_id}/models")
async def upsert_model_endpoint(provider_id: str, request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict) or not str(body.get("id") or "").strip():
            return JSONResponse({"error": "Model object with non-empty 'id' is required"}, status_code=400)

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    model_obj, rev = _store().upsert_model(provider_id, body)
                    _, rev = _sync_single_provider_after_sqlite(
                        provider_id,
                        reconfigure_cb=False,
                        reset_antiban=False,
                    )
                    return model_obj, rev
                mut = get_mutable_config()
                prov = (mut.get("providers") or {}).get(provider_id)
                if not isinstance(prov, dict):
                    raise KeyError(f"Provider '{provider_id}' not found")
                models = prov.setdefault("models", [])
                mid = str(body["id"])
                for entry in models:
                    if isinstance(entry, dict) and str(entry.get("id") or "") == mid:
                        entry.update(body)
                        m._replace_runtime_config(mut)
                        _reset_routing_caches(reset_antiban=False)
                        return entry, 0
                models.append(dict(body))
                m._replace_runtime_config(mut)
                _reset_routing_caches(reset_antiban=False)
                return dict(body), 0

        model_obj, rev = await asyncio.to_thread(_work)
        return JSONResponse(
            {"status": "success", "provider_id": provider_id, "model": model_obj, "rev": rev}
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return _internal_error_response(exc, "upsert_model")


@providers_patch_router.put("/api/providers/{provider_id}/models/bulk")
async def bulk_replace_models_endpoint(provider_id: str, request: Request):
    try:
        body = await request.json()
        models = body.get("models") if isinstance(body, dict) else body
        if not isinstance(models, list):
            return JSONResponse({"error": "'models' must be a list"}, status_code=400)

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    rev = _store().replace_provider_models(provider_id, models)
                    _, rev = _sync_single_provider_after_sqlite(
                        provider_id,
                        reconfigure_cb=False,
                        reset_antiban=False,
                    )
                    return len(models), rev
                mut = get_mutable_config()
                prov = (mut.get("providers") or {}).get(provider_id)
                if not isinstance(prov, dict):
                    raise KeyError(f"Provider '{provider_id}' not found")
                prov["models"] = list(models)
                m._replace_runtime_config(mut)
                _reset_routing_caches(reset_antiban=False)
                return len(models), 0

        count, rev = await asyncio.to_thread(_work)
        return JSONResponse({"status": "success", "provider_id": provider_id, "count": count, "rev": rev})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "bulk_replace_models")


@providers_patch_router.patch("/api/providers/{provider_id}/model")
async def patch_model_by_body_endpoint(provider_id: str, request: Request):
    """Slash-safe single-model patch endpoint (takes ``id`` inside JSON body)."""
    try:
        body = await request.json()
        if not isinstance(body, dict) or not str(body.get("id") or "").strip():
            return JSONResponse({"error": "Body must include model 'id'"}, status_code=400)
        model_id = str(body["id"])
        patch = {k: v for k, v in body.items() if k != "id"}
        updated, rev = await asyncio.to_thread(_patch_model_impl, provider_id, model_id, patch)
        if updated is None:
            return JSONResponse({"error": f"Model '{model_id}' not found"}, status_code=404)
        return JSONResponse({"status": "success", "provider_id": provider_id, "model": updated, "rev": rev})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "patch_model_by_body")


@providers_patch_router.delete("/api/providers/{provider_id}/model")
async def delete_model_by_query_endpoint(provider_id: str, id: str = Query(..., alias="id")):
    """Slash-safe single-model delete endpoint (takes ``?id=...``)."""
    try:
        deleted, rev = await asyncio.to_thread(_delete_model_impl, provider_id, id)
        if not deleted:
            return JSONResponse({"error": f"Model '{id}' not found"}, status_code=404)
        return JSONResponse({"status": "success", "provider_id": provider_id, "model_id": id, "deleted": True, "rev": rev})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "delete_model_by_query")


@providers_patch_router.patch("/api/providers/{provider_id}/models/{model_id:path}")
async def patch_model_by_path_endpoint(provider_id: str, model_id: str, request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            return JSONResponse({"error": "Body must be a JSON object"}, status_code=400)
        updated, rev = await asyncio.to_thread(_patch_model_impl, provider_id, model_id, body)
        if updated is None:
            return JSONResponse({"error": f"Model '{model_id}' not found"}, status_code=404)
        return JSONResponse({"status": "success", "provider_id": provider_id, "model": updated, "rev": rev})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "patch_model_by_path")


@providers_patch_router.delete("/api/providers/{provider_id}/models/{model_id:path}")
async def delete_model_by_path_endpoint(provider_id: str, model_id: str):
    try:
        deleted, rev = await asyncio.to_thread(_delete_model_impl, provider_id, model_id)
        if not deleted:
            return JSONResponse({"error": f"Model '{model_id}' not found"}, status_code=404)
        return JSONResponse({"status": "success", "provider_id": provider_id, "model_id": model_id, "deleted": True, "rev": rev})
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return _internal_error_response(exc, "delete_model_by_path")


# ---------------------------------------------------------------------------
# Scoped Settings Section PATCH
# ---------------------------------------------------------------------------


@providers_patch_router.patch("/api/settings/{section}")
async def patch_settings_section_endpoint(section: str, request: Request):
    if section not in _ALLOWED_SETTINGS_SECTIONS:
        return JSONResponse({"error": f"Unknown settings section '{section}'"}, status_code=400)
    try:
        body = await request.json()
        expected_rev = None
        merge = True
        value = body
        is_explicit_envelope = (
            isinstance(body, dict)
            and "value" in body
            and (
                body.get("_envelope") is True
                or (
                    set(body.keys()) <= {"value", "merge", "expected_rev"}
                    and isinstance(body["value"], (list, dict))
                    and (section in ("combos", "keys") or "merge" in body)
                )
            )
        )
        if is_explicit_envelope:
            value = body["value"]
            merge = bool(body.get("merge", isinstance(value, dict)))
            expected_rev = body.get("expected_rev")
        elif isinstance(body, dict):
            value = dict(body)
            expected_rev = value.pop("expected_rev", None)
            value.pop("_envelope", None)
            merge = True
        else:
            merge = False

        if section in ("combos",) and not isinstance(value, list):
            return JSONResponse({"error": f"Section '{section}' requires a list value"}, status_code=400)
        if section not in ("combos", "keys") and not isinstance(value, dict):
            return JSONResponse({"error": f"Section '{section}' requires a JSON object"}, status_code=400)

        def _work():
            with _CONFIG_WRITE_LOCK:
                m = _main()
                # Work on a fresh deep-copied mutable snapshot so validators and
                # combo alias reconciliation never mutate _decrypted_cache in place.
                cur_cfg = get_mutable_config()
                old_cfg_snap = copy.deepcopy(cur_cfg)
                reconciled_deps: Dict[str, Any] = {}
                candidate_value = copy.deepcopy(value)
                if section == "antigravity_integration":
                    if merge and isinstance(cur_cfg.get(section), dict) and isinstance(candidate_value, dict):
                        cur_cfg[section] = {**cur_cfg[section], **candidate_value}
                    else:
                        cur_cfg[section] = candidate_value
                    cur_cfg = m._validate_antigravity_integration_config(cur_cfg)
                    candidate_value = cur_cfg[section]
                    merge_eff = False
                elif section == "claude_code_integration":
                    if merge and isinstance(cur_cfg.get(section), dict) and isinstance(candidate_value, dict):
                        cur_cfg[section] = {**cur_cfg[section], **candidate_value}
                    else:
                        cur_cfg[section] = candidate_value
                    cur_cfg = m._validate_claude_code_integration_config(cur_cfg)
                    candidate_value = cur_cfg[section]
                    merge_eff = False
                elif section == "combos":
                    dep_keys = (
                        "aliases",
                        "claude_code_aliases",
                        "antigravity_integration",
                        "claude_code_integration",
                    )
                    before_deps = {k: copy.deepcopy(cur_cfg.get(k)) for k in dep_keys}
                    cur_cfg["combos"] = candidate_value
                    m._reconcile_combo_alias_changes(old_cfg_snap, cur_cfg)
                    candidate_value = cur_cfg["combos"]
                    for k in dep_keys:
                        if k in cur_cfg and cur_cfg.get(k) != before_deps.get(k):
                            reconciled_deps[k] = copy.deepcopy(cur_cfg[k])
                    merge_eff = False
                else:
                    merge_eff = merge

                if is_sqlite_enabled():
                    _ensure_sqlite_seeded()
                    store = _store()
                    saved_val, rev = store.patch_section(
                        section,
                        candidate_value,
                        merge=merge_eff,
                        expected_rev=expected_rev,
                    )
                    patch_section_cached(section, saved_val)
                    for dep_sec, dep_val in reconciled_deps.items():
                        saved_dep, _ = store.patch_section(dep_sec, dep_val, merge=False)
                        patch_section_cached(dep_sec, saved_dep)
                    if section in ("tools", "error_prevention"):
                        reconfigure_breaker(cs_get_config())
                    if section == "claude_code_integration" or "claude_code_integration" in reconciled_deps:
                        m._sync_claude_code_settings(cs_get_config())
                    if section in ("combos", "aliases", "bsl_models") or reconciled_deps:
                        _reset_routing_caches(reset_antiban=False)
                    yaml_mirror.schedule()
                    return saved_val, rev

                mut = cur_cfg
                if merge_eff and isinstance(mut.get(section), dict) and isinstance(candidate_value, dict):
                    mut[section].update(candidate_value)
                else:
                    mut[section] = candidate_value
                for dep_sec, dep_val in reconciled_deps.items():
                    mut[dep_sec] = dep_val
                m._replace_runtime_config(mut)
                if section == "claude_code_integration" or "claude_code_integration" in reconciled_deps:
                    m._sync_claude_code_settings(mut)
                if section in ("combos", "aliases", "bsl_models") or reconciled_deps:
                    _reset_routing_caches(reset_antiban=False)
                return mut[section], 0

        saved_val, rev = await asyncio.to_thread(_work)
        return JSONResponse({"status": "success", "section": section, "value": saved_val, "rev": rev})
    except RevisionConflictError as exc:
        return JSONResponse(
            {"error": str(exc), "conflict": True, "current_rev": exc.current_rev},
            status_code=409,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return _internal_error_response(exc, f"patch_settings_{section}")
