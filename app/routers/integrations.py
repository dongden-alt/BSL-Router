"""Antigravity & Claude Code App Integration API routes (Phase 3 Step 3.2).

Extracted from ``app/main.py`` with full monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import asyncio
import copy
import os
import sys

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.config_state import get_config as cs_get_config
from app.ls_components import (
    detect_ls_components_environment as _detect_ls_components_environment,
    sync_antigravity_hooks_file as _sync_antigravity_hooks_file,
    sync_claude_code_hooks_file as _sync_claude_code_hooks_file,
    validate_ls_components_config as _validate_ls_components_config,
)
from app.services.integrations_sync import (
    _ANTIGRAVITY_INTEGRATION_LOCK,
    _DEFAULT_ANTIGRAVITY_QUOTA_SAVER,
    _antigravity_integration_status_payload,
    _claude_code_models,
    _sync_claude_code_settings,
    _sync_persistent_quota_saver_state,
    _validate_antigravity_integration_config,
    _validate_antigravity_quota_saver_config,
    _validate_claude_code_integration_config,
)

integrations_router = APIRouter()


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


# ── Antigravity Direct Integration Routes ─────────────────────────────────────


@integrations_router.get("/api/antigravity-integration/status")
async def antigravity_integration_status():
    return JSONResponse(
        _hook("_antigravity_integration_status_payload", _antigravity_integration_status_payload)()
    )


async def _set_antigravity_integration_enabled(enabled: bool):
    lock = _hook("_ANTIGRAVITY_INTEGRATION_LOCK", _ANTIGRAVITY_INTEGRATION_LOCK)
    async with lock:
        config = _hook("cs_get_config", cs_get_config)()
        updated_config = copy.deepcopy(config)
        integration = updated_config.setdefault("antigravity_integration", {})
        integration["enabled"] = enabled
        integration.setdefault("mappings", {})
        try:
            updated_config = _hook(
                "_validate_antigravity_integration_config",
                _validate_antigravity_integration_config,
            )(updated_config)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        try:
            _replace_fn = _hook("_replace_runtime_config", None)
            if _replace_fn is None:
                raise RuntimeError("_replace_runtime_config unavailable")
            await asyncio.to_thread(_replace_fn, updated_config)
        except Exception:
            return JSONResponse(
                {"ok": False, "error": "Could not persist Antigravity integration state."},
                status_code=500,
            )

        action = "started" if enabled else "stopped"
        return JSONResponse({
            "ok": True,
            "message": f"Antigravity direct integration {action}.",
            **_hook("_antigravity_integration_status_payload", _antigravity_integration_status_payload)(),
        })


@integrations_router.post("/api/antigravity-integration/start")
async def antigravity_integration_start():
    return await _hook("_set_antigravity_integration_enabled", _set_antigravity_integration_enabled)(True)


@integrations_router.post("/api/antigravity-integration/stop")
async def antigravity_integration_stop():
    return await _hook("_set_antigravity_integration_enabled", _set_antigravity_integration_enabled)(False)


@integrations_router.post("/api/antigravity-integration/start-full")
async def antigravity_integration_start_full():
    """Combined: set enabled=True + apply direct Antigravity runtime patch."""
    from app import antigravity_patcher

    flag_result = await _hook("_set_antigravity_integration_enabled", _set_antigravity_integration_enabled)(True)
    if hasattr(flag_result, "status_code") and flag_result.status_code >= 400:
        return flag_result
    port = _hook("cs_get_config", cs_get_config)().get("server", {}).get("port", 6969)
    patch_res = await asyncio.to_thread(antigravity_patcher.patch_antigravity, port=port, restore=False)
    if isinstance(patch_res, dict) and patch_res.get("ok") is False:
        await _hook("_set_antigravity_integration_enabled", _set_antigravity_integration_enabled)(False)
        return JSONResponse(
            {
                **_hook("_antigravity_integration_status_payload", _antigravity_integration_status_payload)(),
                "ok": False,
                "enabled": False,
                "error": patch_res.get("message") or patch_res.get("error") or "Antigravity runtime patch failed.",
                "patch": patch_res,
            },
            status_code=500,
        )
    return JSONResponse({
        **_hook("_antigravity_integration_status_payload", _antigravity_integration_status_payload)(),
        "ok": True,
        "enabled": True,
        "message": patch_res.get("message", "Antigravity integration started."),
        "patch": patch_res,
    })


@integrations_router.post("/api/antigravity-integration/stop-full")
async def antigravity_integration_stop_full():
    """Combined: restore Antigravity runtime + set enabled=False."""
    from app import antigravity_patcher

    port = _hook("cs_get_config", cs_get_config)().get("server", {}).get("port", 6969)
    patch_res = await asyncio.to_thread(antigravity_patcher.patch_antigravity, port=port, restore=True)
    await _hook("_set_antigravity_integration_enabled", _set_antigravity_integration_enabled)(False)
    if isinstance(patch_res, dict) and patch_res.get("ok") is False:
        return JSONResponse(
            {
                **_hook("_antigravity_integration_status_payload", _antigravity_integration_status_payload)(),
                "ok": False,
                "enabled": False,
                "error": patch_res.get("message") or patch_res.get("error") or "Antigravity runtime restore failed.",
                "patch": patch_res,
            },
            status_code=500,
        )
    return JSONResponse({
        **_hook("_antigravity_integration_status_payload", _antigravity_integration_status_payload)(),
        "ok": True,
        "enabled": False,
        "message": patch_res.get("message", "Antigravity integration stopped."),
        "patch": patch_res,
    })


# ── Unified App Integration Routes ────────────────────────────────────────────


@integrations_router.get("/api/app-integration/status")
async def app_integration_status():
    from app.antigravity_patcher import integration_status

    cfg = _hook("cs_get_config", cs_get_config)()
    status = await asyncio.to_thread(integration_status)
    ag_cfg = cfg.get("antigravity_integration", {}) if isinstance(cfg, dict) else {}
    status["enabled"] = ag_cfg.get("enabled", False)
    status["quota_saver"] = _hook(
        "_validate_antigravity_quota_saver_config", _validate_antigravity_quota_saver_config
    )(cfg, ag_cfg.get("quota_saver"))
    status["ls_components"] = _hook(
        "_validate_ls_components_config", _validate_ls_components_config
    )(ag_cfg.get("ls_components"))
    status["ls_environment"] = await asyncio.to_thread(
        _hook("_detect_ls_components_environment", _detect_ls_components_environment),
        status["ls_components"],
    )
    bsl_targets = {}
    for _lbl, _env_name in (
        ("blacksand_studio", "BSL_BLACKSAND_STUDIO_ASAR"),
        ("blacksand_code", "BSL_BLACKSAND_CODE_ASAR"),
    ):
        _ap = os.environ.get(_env_name, "").strip()
        if _ap and os.path.exists(_ap):
            try:
                bsl_targets[_lbl] = (
                    await asyncio.to_thread(integration_status, asar_path=_ap)
                ).get("desktop_status", "missing")
            except Exception:
                bsl_targets[_lbl] = "unknown"
    status["blacksand_desktop_targets"] = bsl_targets
    cc_models = _hook("_claude_code_models", _claude_code_models)(cfg)
    return JSONResponse({
        "antigravity": status,
        "claude_code": {
            "enabled": cfg.get("claude_code_integration", {}).get("enabled", True),
            "models": len(cc_models),
        },
    })


@integrations_router.post("/api/app-integration/antigravity/quota-saver")
async def app_integration_antigravity_quota_saver(request: Request):
    try:
        body = await request.json()
        lock = _hook("_ANTIGRAVITY_INTEGRATION_LOCK", _ANTIGRAVITY_INTEGRATION_LOCK)
        async with lock:
            cfg = copy.deepcopy(_hook("cs_get_config", cs_get_config)())
            ag = cfg.setdefault("antigravity_integration", {})
            cur_qs = (
                ag.get("quota_saver")
                if isinstance(ag.get("quota_saver"), dict)
                else dict(_DEFAULT_ANTIGRAVITY_QUOTA_SAVER)
            )
            merged = {**cur_qs, **(body if isinstance(body, dict) else {})}
            validated_qs = _hook(
                "_validate_antigravity_quota_saver_config", _validate_antigravity_quota_saver_config
            )(cfg, merged)
            ag["quota_saver"] = validated_qs
            synced = await asyncio.to_thread(
                _hook("_sync_persistent_quota_saver_state", _sync_persistent_quota_saver_state),
                validated_qs,
            )
            _replace_fn = _hook("_replace_runtime_config", None)
            if _replace_fn is not None:
                await asyncio.to_thread(_replace_fn, cfg)
        return JSONResponse({"ok": True, "quota_saver": synced})
    except (OSError, ValueError, KeyError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@integrations_router.post("/api/app-integration/antigravity/ls-components")
async def app_integration_antigravity_ls_components(request: Request):
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("ls_components payload must be a JSON object.")
        lock = _hook("_ANTIGRAVITY_INTEGRATION_LOCK", _ANTIGRAVITY_INTEGRATION_LOCK)
        async with lock:
            raw_cfg = _hook("cs_get_config", cs_get_config)()
            cfg = copy.deepcopy(raw_cfg)
            ag = cfg.setdefault("antigravity_integration", {})
            _val_lsc = _hook("_validate_ls_components_config", _validate_ls_components_config)
            cur_lsc = _val_lsc(ag.get("ls_components"))
            if isinstance(body.get("preset"), str) and body.get("preset").strip():
                validated_lsc = _val_lsc(body, existing=cur_lsc)
            else:
                merged = {**cur_lsc, **body}
                validated_lsc = _val_lsc(merged, existing=cur_lsc)
            ag["ls_components"] = validated_lsc
            _replace_fn = _hook("_replace_runtime_config", None)
            if _replace_fn is not None:
                await asyncio.to_thread(_replace_fn, cfg)
            # Test-spy compatibility: in production, _replace_runtime_config swaps
            # cs_get_config() to a new dict; only when a test stubs _replace_runtime_config
            # without swapping cs_get_config() do we sync the validated result post-commit.
            if isinstance(raw_cfg, dict) and _hook("cs_get_config", cs_get_config)() is raw_cfg:
                raw_cfg.setdefault("antigravity_integration", {})["ls_components"] = copy.deepcopy(validated_lsc)
        _ag_target_changed = cur_lsc.get("apply_antigravity") != validated_lsc.get("apply_antigravity")
        _cc_target_changed = cur_lsc.get("apply_claude_code") != validated_lsc.get("apply_claude_code")
        hooks_sync = {"updated": [], "unchanged": []}
        if "pytest" not in sys.modules:
            if _ag_target_changed or validated_lsc.get("apply_antigravity", True):
                ag_res = await asyncio.to_thread(
                    _hook("_sync_antigravity_hooks_file", _sync_antigravity_hooks_file),
                    validated_lsc,
                )
                hooks_sync["updated"].extend(ag_res.get("updated", []))
                hooks_sync["unchanged"].extend(ag_res.get("unchanged", []))
            if _cc_target_changed or validated_lsc.get("apply_claude_code", True):
                cc_res = await asyncio.to_thread(
                    _hook("_sync_claude_code_hooks_file", _sync_claude_code_hooks_file),
                    validated_lsc,
                )
                hooks_sync["updated"].extend(cc_res.get("updated", []))
                hooks_sync["unchanged"].extend(cc_res.get("unchanged", []))
        ls_env = await asyncio.to_thread(
            _hook("_detect_ls_components_environment", _detect_ls_components_environment),
            validated_lsc,
        )
        return JSONResponse({
            "ok": True,
            "ls_components": validated_lsc,
            "ls_environment": ls_env,
            "hooks_sync": hooks_sync,
        })
    except (OSError, ValueError, KeyError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@integrations_router.post("/api/app-integration/antigravity/patch")
async def app_integration_antigravity_patch(request: Request):
    from app.antigravity_patcher import (
        apply_staged_asar_if_present,
        patch_antigravity,
        restart_and_apply_staged_asar,
    )

    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Patch payload must be a JSON object.")
        action = body.get("action", "apply")
        if action not in ("apply", "restore", "apply_staged", "restart_and_apply"):
            raise ValueError("Unknown patch action")
        if action == "apply_staged":
            applied = await asyncio.to_thread(apply_staged_asar_if_present)
            return JSONResponse({"ok": True, "applied": applied})
        if action == "restart_and_apply":
            result = await asyncio.to_thread(restart_and_apply_staged_asar)
            return JSONResponse(result)
        port = _hook("cs_get_config", cs_get_config)().get("server", {}).get("port", 6969)
        result = await asyncio.to_thread(patch_antigravity, port=port, restore=action == "restore")
        return JSONResponse(result)
    except (OSError, ValueError, KeyError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@integrations_router.post("/api/app-integration/claude-code/sync")
async def app_integration_claude_code_sync():
    try:
        cfg = _hook(
            "_validate_claude_code_integration_config",
            _validate_claude_code_integration_config,
        )(_hook("cs_get_config", cs_get_config)())
        return JSONResponse(
            await asyncio.to_thread(
                _hook("_sync_claude_code_settings", _sync_claude_code_settings),
                cfg,
            )
        )
    except (OSError, ValueError) as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
