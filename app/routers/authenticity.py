"""Model Authenticity standards, harvest, and testing routes (Phase 3 Step 3.2).

Extracted from ``app/main.py`` with full monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import asyncio
import glob as _glob
import json as _json
import logging as _logging
import os
import re
import subprocess
import sys
import time as _time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

import app.authenticity.harvest as auth_harvest
from app.authenticity.gate import authenticity_check as _auth_check
from app.config_state import get_config as cs_get_config

authenticity_router = APIRouter()

_APP_DIR_FALLBACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT_FALLBACK = os.path.dirname(_APP_DIR_FALLBACK)

# In-memory harvest job state (keyed by model_id). Fail-open; per-process.
_AUTH_HARVEST_STATUS: dict = {}
_AUTH_HARVEST_TASKS: dict = {}

# In-memory authenticity-test step feed: per-model rolling status + cancel set + task handles.
_AUTH_TEST_STATUS: dict = {}
_AUTH_TEST_CANCEL: set = set()
_AUTH_TEST_TASKS: dict = {}

_ROUTER_KEY_FILE = os.path.join(_REPO_ROOT_FALLBACK, ".bsl_key")


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


def _auth_test_progress(model_id: str):
    """Return an on_progress(step, label) callback feeding _AUTH_TEST_STATUS.
    Also honours cooperative cancellation: if the model_id is in
    _AUTH_TEST_CANCEL the callback raises so the gate unwinds cleanly."""
    def _cb(step: str, label: str):
        cancel_set = _hook("_AUTH_TEST_CANCEL", _AUTH_TEST_CANCEL)
        if model_id in cancel_set:
            raise RuntimeError("authenticity test cancelled by user")
        if step == "_cancel_check":
            return
        try:
            status_map = _hook("_AUTH_TEST_STATUS", _AUTH_TEST_STATUS)
            status_map[model_id] = {
                "step": str(step),
                "label": str(label),
                "status": "running",
                "ts": _time.time(),
            }
        except Exception:
            pass
    return _cb


def _auth_verdicts_dir():
    """Return on-disk directory where recent authenticity verdicts persist."""
    m = _main_mod()
    main_file = getattr(m, "__file__", None) if m is not None else None
    app_dir = os.path.dirname(os.path.abspath(main_file)) if main_file else _APP_DIR_FALLBACK
    d = os.path.join(app_dir, "authenticity", "verdicts")
    os.makedirs(d, exist_ok=True)
    return d


def _auth_persist_verdict(model_id: str, verdict) -> None:
    """Best-effort disk write of a finished verdict for the recent-results feed.
    Never raises — a failed write must not break the test path."""
    try:
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id)[:120]
        payload = {
            "model_id": model_id,
            "verdict": getattr(verdict, "verdict", ""),
            "confidence": getattr(verdict, "confidence", 0),
            "identified_as": getattr(verdict, "identified_as", ""),
            "ts": _time.time(),
        }
        verdicts_dir = _hook("_auth_verdicts_dir", _auth_verdicts_dir)()
        with open(os.path.join(verdicts_dir, slug + ".json"), "w", encoding="utf-8") as fh:
            _json.dump(payload, fh)
    except Exception:
        pass


def _auth_cfg_get():
    try:
        return _hook("cs_get_config", cs_get_config)().get("authenticity") or {}
    except Exception:
        return {}


def _router_self_endpoint_and_key() -> tuple:
    """Return (endpoint_base, api_key) for THIS router's OpenAI-compatible API.

    endpoint_base has no trailing slash and no /v1 suffix (gate/probes append it).
    The key is the router's admin key: live config admin.password wins, else the
    repo .bsl_key file. Empty key = router not configured (endpoint treated as open).
    """
    try:
        _cfg = _hook("cs_get_config", cs_get_config)()
    except Exception:
        _cfg = {}
    port = 6969
    try:
        port = int((_cfg.get("server") or {}).get("port") or 6969)
    except Exception:
        pass
    endpoint = f"http://127.0.0.1:{port}"
    key = ""
    try:
        _adm = (_cfg.get("admin") or {}).get("password")
        if isinstance(_adm, str) and _adm:
            key = _adm
    except Exception:
        pass
    if not key:
        key_file = _hook("_ROUTER_KEY_FILE", _ROUTER_KEY_FILE)
        try:
            with open(key_file, "r", encoding="utf-8") as _f:
                key = _f.read().strip()
        except Exception:
            key = ""
    return endpoint, key


@authenticity_router.get("/api/authenticity/standards")
async def list_auth_standards():
    _ah = _hook("auth_harvest", auth_harvest)
    return JSONResponse({"standards": _ah.list_standards(_ah.STANDARDS_DIR)})


@authenticity_router.get("/api/authenticity/standards/testable")
async def list_auth_testable():
    """Which models are verifiable at HIGH confidence (full judge-graded standard)."""
    _ah = _hook("auth_harvest", auth_harvest)
    return JSONResponse(_ah.list_testable_standards(_ah.STANDARDS_DIR))


@authenticity_router.get("/api/authenticity/judges")
async def list_auth_judges():
    """Judge model recommendations (generic family names — never provider ids)."""
    _ah = _hook("auth_harvest", auth_harvest)
    return JSONResponse({
        "default": _ah.JUDGE_DEFAULT,
        "by_family": _ah.JUDGE_SUGGESTIONS,
    })


@authenticity_router.post("/api/authenticity/standards/harvest")
async def start_auth_harvest(request: Request):
    body = await request.json()
    model_id = (body.get("model_id") or "").strip()
    source_tag = (body.get("source_tag") or "").strip()
    judge = body.get("judge") or {}
    include_noncoding = bool(body.get("include_noncoding", True))
    if not model_id:
        return JSONResponse({"error": "model_id is required"}, status_code=400)

    _r_ep, _r_key = _hook("_router_self_endpoint_and_key", _router_self_endpoint_and_key)()
    endpoint = _r_ep or (body.get("endpoint") or "").strip()
    api_key = _r_key or (body.get("api_key") or "").strip()

    cfg = _hook("_auth_cfg_get", _auth_cfg_get)()
    judge_endpoint = _r_ep or (judge.get("endpoint") or cfg.get("judge_endpoint") or "").strip()
    judge_key = _r_key or (judge.get("api_key") or "").strip()
    judge_model = (judge.get("model") or cfg.get("judge_model") or "").strip()

    from app.authenticity.scope import detect_family as _auth_family

    _logger = _logging.getLogger(__name__)
    try:
        _sf = _auth_family(model_id) or ""
        _jf = _auth_family(judge_model) or ""
        if _sf and judge_model and (_jf == _sf or judge_model == model_id):
            _logger.warning(
                "AUTH harvest: judge %s (family=%s) conflicts with "
                "suspect family=%s — dropping judge",
                judge_model,
                _jf,
                _sf,
            )
            judge_model = ""
    except Exception as _jg_exc:
        _logger.warning(
            "AUTH harvest: judge family guard failed: %s: %s",
            type(_jg_exc).__name__,
            _jg_exc,
        )

    _TRUSTED_SRC = ("codex", "antigravity", "mintrouter", "aibox")
    if not source_tag:
        _src = (model_id.split("/")[0] if "/" in model_id else "").strip().lower()
        if _src not in _TRUSTED_SRC:
            return JSONResponse(
                {
                    "error": f"untrusted source '{_src or model_id}' — canonical "
                             f"standards may only be harvested from: "
                             f"{', '.join(_TRUSTED_SRC)}",
                    "refused": True,
                },
                status_code=400,
            )
        from app.authenticity.lanes import lane_violation as _lane_violation
        _lv = _lane_violation(model_id)
        if _lv:
            return JSONResponse({"error": _lv, "refused": True}, status_code=400)

    harvest_status = _hook("_AUTH_HARVEST_STATUS", _AUTH_HARVEST_STATUS)
    harvest_tasks = _hook("_AUTH_HARVEST_TASKS", _AUTH_HARVEST_TASKS)
    harvest_status[model_id] = {"status": "running", "detail": ""}

    async def _job():
        _ah = _hook("auth_harvest", auth_harvest)
        _hs = _hook("_AUTH_HARVEST_STATUS", _AUTH_HARVEST_STATUS)
        try:
            tm = await _ah.harvest_model(
                endpoint,
                api_key,
                model_id,
                judge_endpoint=judge_endpoint or None,
                judge_key=judge_key or None,
                judge_model=judge_model or None,
                include_noncoding=include_noncoding,
                source_tag=source_tag,
                config=cfg,
            )
            path = _ah.save_standard(tm, _ah.STANDARDS_DIR)
            _hs[model_id] = {
                "status": "done",
                "detail": f"saved {path.name}",
                "gaps": getattr(tm.meta, "harvest_gaps", []),
            }
        except Exception as exc:
            _hs[model_id] = {"status": "error", "detail": str(exc)[:300]}

    task = asyncio.create_task(_job())
    harvest_tasks[model_id] = task
    return JSONResponse({"started": True, "model_id": model_id})


@authenticity_router.get("/api/authenticity/standards/harvest/status/{model_id:path}")
async def auth_harvest_status(model_id: str):
    harvest_status = _hook("_AUTH_HARVEST_STATUS", _AUTH_HARVEST_STATUS)
    return JSONResponse(harvest_status.get(model_id, {"status": "unknown", "detail": ""}))


@authenticity_router.delete("/api/authenticity/standards/{family}/{sub_model:path}")
async def delete_auth_standard(family: str, sub_model: str, persist: bool = False, source_tag: str = ""):
    """Delete a frozen standard. With persist=true the canonical file is also
    `git rm`'d so the public repo drops it."""
    _ah = _hook("auth_harvest", auth_harvest)
    ok = _ah.delete_standard(_ah.STANDARDS_DIR, family, sub_model, source_tag=source_tag)
    if not ok:
        return JSONResponse({"error": "standard not found"}, status_code=404)
    persisted = False
    persist_error = ""
    if persist:
        try:
            fname = _ah.standard_filename(family, sub_model, source_tag=source_tag)
            rel = f"app/authenticity/reference/standards/{fname}"
            repo_root = _hook("_REPO_ROOT", _REPO_ROOT_FALLBACK)
            proc = subprocess.run(
                ["git", "rm", "-q", "--cached", "--ignore-unmatch", rel],
                cwd=str(repo_root),
                capture_output=True,
                timeout=15,
            )
            persisted = proc.returncode == 0
            if not persisted:
                persist_error = (proc.stderr or proc.stdout or b"").decode("utf-8", "replace").strip()[:300]
        except Exception as exc:
            persisted = False
            persist_error = f"{type(exc).__name__}: {exc}"[:300]
    payload = {"deleted": True, "family": family, "sub_model": sub_model, "persisted": persisted}
    if persist_error:
        payload["persist_error"] = persist_error
    return JSONResponse(payload)


@authenticity_router.get("/api/authenticity/test/recent")
async def auth_test_recent(limit: int = 15):
    """Recent authenticity verdicts (newest first), read from the on-disk
    verdicts dir so the feed survives router restarts."""
    out = []
    try:
        d = _hook("_auth_verdicts_dir", _auth_verdicts_dir)()
        files = sorted(_glob.glob(os.path.join(d, "*.json")), key=os.path.getmtime, reverse=True)[:limit]
        for f in files:
            try:
                with open(f, encoding="utf-8") as fh:
                    rec = _json.loads(fh.read())
                rec["ts"] = _time.strftime("%Y-%m-%d %H:%M", _time.localtime(rec.get("ts", 0)))
                out.append(rec)
            except Exception:
                continue
    except Exception:
        pass
    return JSONResponse({"results": out})


@authenticity_router.post("/api/authenticity/test/cancel/{model_id:path}")
async def auth_test_cancel(model_id: str):
    """User-requested cancel: flags the model so the next on_progress callback
    raises and the gate unwinds."""
    cancel_set = _hook("_AUTH_TEST_CANCEL", _AUTH_TEST_CANCEL)
    status_map = _hook("_AUTH_TEST_STATUS", _AUTH_TEST_STATUS)
    tasks_map = _hook("_AUTH_TEST_TASKS", _AUTH_TEST_TASKS)
    cancel_set.add(model_id)
    status_map[model_id] = {
        "step": "cancelled",
        "label": "Cancelled by user",
        "status": "cancelled",
        "verdict": {
            "verdict": "cancelled",
            "headline": "Test cancelled by user",
            "confidence": 0,
        },
        "ts": _time.time(),
    }
    _t = tasks_map.get(model_id)
    if _t and not _t.done():
        _t.cancel()
    return JSONResponse({"cancelled": True, "model_id": model_id})


@authenticity_router.post("/api/authenticity/test")
async def run_auth_test(request: Request):
    """Submit an authenticity test job. Returns 202 immediately; poll
    GET /api/authenticity/test/status/{model_id} for step feed + final verdict.
    """
    body = await request.json()
    model_id = (body.get("model_id") or "").strip()
    reference_hint = (body.get("reference_hint") or "").strip()
    judge_model = (body.get("judge_model") or "").strip()
    mode = "auto"
    force_rerun = bool(body.get("force_rerun"))
    if not model_id:
        return JSONResponse({"error": "model_id is required"}, status_code=400)

    endpoint, api_key = _hook("_router_self_endpoint_and_key", _router_self_endpoint_and_key)()

    cfg = dict(_hook("_auth_cfg_get", _auth_cfg_get)())
    cfg.setdefault("probe_timeout_s", 180)
    cfg.setdefault("probe_ttft_s", 180)
    cfg.setdefault("probe_idle_s", 30)
    cfg.setdefault("probe_retries", 2)
    cfg.setdefault("total_timeout_s", 240)
    try:
        _load_cfg = _hook("load_config", None)
        if _load_cfg is not None:
            cfg["router_config"] = _load_cfg()
    except Exception:
        pass

    gate_mode = "deep" if mode == "deep" else "normal"
    if force_rerun:
        cfg["no_cache"] = True

    cancel_set = _hook("_AUTH_TEST_CANCEL", _AUTH_TEST_CANCEL)
    status_map = _hook("_AUTH_TEST_STATUS", _AUTH_TEST_STATUS)
    tasks_map = _hook("_AUTH_TEST_TASKS", _AUTH_TEST_TASKS)

    cancel_set.discard(model_id)

    _old = tasks_map.pop(model_id, None)
    if _old and not _old.done():
        _old.cancel()

    status_map[model_id] = {
        "step": "start",
        "label": "Queued",
        "status": "running",
        "ts": _time.time(),
    }

    async def _job():
        _tasks = _hook("_AUTH_TEST_TASKS", _AUTH_TEST_TASKS)
        _status = _hook("_AUTH_TEST_STATUS", _AUTH_TEST_STATUS)
        _cancel = _hook("_AUTH_TEST_CANCEL", _AUTH_TEST_CANCEL)
        _check_fn = _hook("_auth_check", _auth_check)
        _persist_fn = _hook("_auth_persist_verdict", _auth_persist_verdict)
        _progress_fn = _hook("_auth_test_progress", _auth_test_progress)
        try:
            verdict = await _check_fn(
                model_id=model_id,
                endpoint_base=endpoint,
                api_key=api_key,
                config=cfg,
                reference_hint=reference_hint,
                mode=gate_mode,
                judge_endpoint=endpoint,
                judge_key=api_key,
                judge_model=judge_model,
                on_progress=_progress_fn(model_id),
            )
            if _tasks.get(model_id) is not asyncio.current_task():
                return
            _persist_fn(model_id, verdict)
            _ev = verdict.evidence if isinstance(verdict.evidence, dict) else {}
            _strong_match = verdict.submodel_score >= 0.70 and bool(verdict.submodel_match)
            _alias = list((_ev.get("match_dimensions", {}) or {}).get("_alias_group") or [])
            _ambiguous = verdict.verdict in ("unverifiable", "family_match") and not _strong_match
            if mode == "auto" and (_ambiguous or bool(_alias)) and model_id not in _cancel:
                _status[model_id] = {
                    "step": "escalate",
                    "label": "Ambiguous — escalating to Deep",
                    "status": "running",
                    "ts": _time.time(),
                }
                _deep_cfg = dict(cfg)
                _deep_cfg["no_cache"] = True
                _deep_cfg["total_timeout_s"] = max(
                    float(cfg.get("total_timeout_s", 240) or 240),
                    float(cfg.get("deep_total_timeout_s", 900) or 900),
                )
                verdict = await _check_fn(
                    model_id=model_id,
                    endpoint_base=endpoint,
                    api_key=api_key,
                    config=_deep_cfg,
                    reference_hint=reference_hint,
                    mode="deep",
                    judge_endpoint=endpoint,
                    judge_key=api_key,
                    judge_model=judge_model,
                    on_progress=_progress_fn(model_id),
                )
                if _tasks.get(model_id) is not asyncio.current_task():
                    return
                _persist_fn(model_id, verdict)
            if model_id in _cancel:
                _status[model_id] = {
                    "step": "cancelled",
                    "label": "Cancelled by user",
                    "status": "cancelled",
                    "verdict": {
                        "verdict": "cancelled",
                        "headline": "Test cancelled by user",
                        "confidence": 0,
                    },
                    "ts": _time.time(),
                }
            else:
                _status[model_id] = {
                    "step": "done",
                    "label": "Complete",
                    "status": "done",
                    "verdict": verdict.to_dict(),
                    "ts": _time.time(),
                }
        except asyncio.CancelledError:
            if _tasks.get(model_id) is asyncio.current_task():
                _status[model_id] = {
                    "step": "cancelled",
                    "label": "Superseded by new test",
                    "status": "cancelled",
                    "verdict": {
                        "verdict": "cancelled",
                        "headline": "Test cancelled by user",
                        "confidence": 0,
                    },
                    "ts": _time.time(),
                }
        except Exception as exc:
            if _tasks.get(model_id) is not asyncio.current_task():
                return
            if "cancelled" in str(exc).lower():
                _status[model_id] = {
                    "step": "cancelled",
                    "label": "Cancelled by user",
                    "status": "cancelled",
                    "verdict": {
                        "verdict": "cancelled",
                        "headline": "Test cancelled by user",
                        "confidence": 0,
                    },
                    "ts": _time.time(),
                }
            else:
                _status[model_id] = {
                    "step": "error",
                    "label": str(exc)[:100],
                    "status": "error",
                    "verdict": {"error": str(exc)[:300], "verdict": "error"},
                    "ts": _time.time(),
                }
        finally:
            if _tasks.get(model_id) is asyncio.current_task():
                _tasks.pop(model_id, None)
                _cancel.discard(model_id)

    task = asyncio.create_task(_job())
    tasks_map[model_id] = task
    return JSONResponse(
        {
            "started": True,
            "model_id": model_id,
            "status_url": f"/api/authenticity/test/status/{model_id}",
        },
        status_code=202,
    )


@authenticity_router.get("/api/authenticity/test/status/{model_id:path}")
async def auth_test_status(model_id: str):
    """Step feed + final verdict for the async test job."""
    status_map = _hook("_AUTH_TEST_STATUS", _AUTH_TEST_STATUS)
    return JSONResponse(status_map.get(model_id, {"step": "idle", "label": "", "status": "idle"}))
