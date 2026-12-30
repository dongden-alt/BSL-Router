"""OpenAI-compatible models, chat, images, videos, and Responses API router (Phase 3 Step 3.5).

Extracted from ``app/main.py`` preserving 100% monkeypatch compatibility via late
attribute resolution against ``app.main``.

Routes:
- ``GET  /v1/models``, ``/anthropic/v1/models``, ``/gemini/v1/models``
- ``POST /v1/images/generations``
- ``POST /v1/videos/generations``
- ``POST /v1/chat/completions``, ``/gemini/v1/chat/completions``
- ``POST /v1/responses``
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect as _StarletteClientDisconnect

from app.circuit_breaker import get_breaker
from app.compat.adapters import (
    SSE_DONE as GEMINI_SSE_DONE,
    gemini_request_to_openai,
    is_antigravity as is_antigravity_request,
    sse_data as gemini_sse_data,
    unwrap_request as gemini_unwrap_request,
)
from app.compat.responses_api import ResponsesConverter
from app.config_state import get_config as cs_get_config
from app.core.http_pool import _effective_egress_proxy, _get_client_for_proxy
from app.middleware.dedup_viewfile import dedup_viewfile_pairs
from app.middleware.gemini_last_role import ensure_gemini_last_role
from app.middleware.normalizer_shadow import endpoint_dialect, shadow_run
from app.middleware.responses_thread_store import (
    capture_response as _responses_capture,
    stitch_previous_response as _responses_stitch,
    thread_store_enabled as _thread_store_enabled,
)
from app.model_discovery import discover_models
from app.routing.combo_resolver import find_provider_for_model
from app.routing.model_normalizer import maybe_fuzzy_normalize_model
from app.services.integrations_sync import (
    _claude_code_models,
    _resolve_claude_code_alias,
)
from app.services.model_catalog import (
    _detect_capabilities_lite,
    _public_model_id,
    _resolve_namespaced_model,
)
from app.services.upstream_headers import (
    _STEALTH_USER_AGENTS,
    _auth_headers_for_key,
    _strip_bsl_identity_headers,
)
from app.storage.guards import PROVIDER_DEFAULT_URLS
from app.utils.model_resolver import resolve_active_connection

router = APIRouter()


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback=None):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return globals().get(name, fallback)


async def _poll_qwen_task(
    client: httpx.AsyncClient,
    base_url: str,
    task_id: str,
    headers: dict,
    max_wait: int = 120
) -> dict:
    """Poll DashScope async task until SUCCEEDED/FAILED. Returns OpenAI-compatible image response."""
    time = _hook("time")
    poll_url = f"{base_url}/tasks/{task_id}"
    # Strip the async header — it shouldn't be sent on poll requests
    poll_headers = {k: v for k, v in headers.items() if k != "X-DashScope-Async"}
    attempts = max_wait // 3
    for _ in range(attempts):
        await asyncio.sleep(3)
        try:
            resp = await client.get(poll_url, headers=poll_headers)
            data = resp.json()
        except Exception as e:
            return {"error": f"Qwen task poll failed: {e}"}
        status = data.get("output", {}).get("task_status", "PENDING")
        if status == "SUCCEEDED":
            results = data.get("output", {}).get("results", [])
            return {
                "created": int(time.time()),
                "data": [{"url": r.get("url", "")} for r in results]
            }
        if status in ("FAILED", "CANCELED", "UNKNOWN"):
            msg = data.get("message", "") or data.get("output", {}).get("message", "Unknown error")
            return {"error": f"Qwen task {status}: {msg}"}
    return {"error": f"Qwen task timed out after {max_wait}s (task_id={task_id})"}

async def _poll_veo_lro(
    client: httpx.AsyncClient,
    base_url: str,
    operation_name: str,
    headers: dict,
    max_wait: int = 300
) -> dict:
    """Poll a Google Long-Running Operation until done=true. Returns the response payload."""
    # operation_name is relative (e.g. 'operations/xyz') or absolute path
    # The poll URL is base_url + '/' + operation_name
    poll_url = f"{base_url}/{operation_name}"
    attempts = max_wait // 5
    for _ in range(attempts):
        await asyncio.sleep(5)
        try:
            resp = await client.get(poll_url, headers=headers)
            data = resp.json()
        except Exception as e:
            return {"error": f"Veo LRO poll failed: {e}"}
        if data.get("error"):
            err = data["error"]
            return {"error": f"Veo operation error {err.get('code')}: {err.get('message', err)}"}
        if data.get("done"):
            return data.get("response", data)
    return {"error": f"Veo LRO timed out after {max_wait}s (operation={operation_name})"}



class _BSLInvalidRequestBody(Exception):
    """Raised when a request body is not valid JSON; carries a client-facing message."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class _BSLClientDisconnected(Exception):
    """Raised when the downstream HTTP client disconnects while sending the request body."""


async def _safe_request_json(request: Request) -> Any:
    """Await request.json(), mapping malformed bodies to _BSLInvalidRequestBody
    and mid-flight client disconnects to _BSLClientDisconnected (499, no 500 traceback).
    """
    try:
        return await request.json()
    except _StarletteClientDisconnect as exc:
        raise _BSLClientDisconnected() from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _BSLInvalidRequestBody(f"Request body is not valid JSON: {exc}") from exc



@router.get("/v1/models")
@router.get("/anthropic/v1/models")
@router.get("/gemini/v1/models")
async def list_models(request: Request = None, discover: bool = False):
    cs_get_config = _hook("cs_get_config")
    discover_models = _hook("discover_models")
    http_client = _hook("http_client")
    config = cs_get_config()
    cc_cfg = config.get("claude_code_integration", {})
    if (
        cc_cfg.get("enabled", True)
        and cc_cfg.get("replace_builtin", True)
        and not discover
        and request is not None
        and (
            request.headers.get("anthropic-version")
            or request.url.path.startswith("/anthropic/")
            or "limit" in request.query_params
        )
    ):
        cc_models = [
            {
                "id": custom["alias_id"],
                "display_name": custom["display_name"],
                "object": "model",
                "owned_by": "anthropic",
                "capabilities": {"vision": True, "imageInput": True, "tools": True, "reasoning": True},
            }
            for custom in _claude_code_models(config)
        ]
        return JSONResponse({"object": "list", "data": cc_models})
    models = []
    _catalog_providers = config.get("providers") or {}
    for prov_id, prov_data in (_catalog_providers.items() if isinstance(_catalog_providers, dict) else []):
        if not isinstance(prov_data, dict):
            continue
        # Hidden providers are excluded from the public catalog.
        if prov_data.get("hidden"):
            continue
        # Builtin virtual providers (e.g. "blacksand") publish their naked
        # model IDs via the dedicated BSL tools block below; skip them here
        # so the generic namespaced path does not also emit duplicates like
        # "blacksand/blacksand-chat" alongside the naked "blacksand-chat".
        if prov_data.get("builtin"):
            continue
        _catalog_models = prov_data.get("models") or []
        for m in (_catalog_models if isinstance(_catalog_models, list) else []):
            if isinstance(m, dict) and m.get("enabled", True):  # only expose enabled models
                raw_id = m.get("id")
                published_id = _public_model_id(prov_id, raw_id)
                entry = {"id": published_id, "object": "model", "owned_by": prov_id}
                # Advertise capabilities so IDEs stop stripping images from
                # vision-capable models. Uses the same heuristic as
                # route_registry._detect_capabilities, extended with prefixes
                # for modern multimodal models BSL routes.
                model_id_lower = (raw_id or "").lower()
                _vision, _tools, _reasoning = _detect_capabilities_lite(m, model_id_lower)
                entry["capabilities"] = {
                    "vision": _vision,
                    "imageInput": _vision,
                    "tools": _tools,
                    "reasoning": _reasoning,
                }
                models.append(entry)

    # Dynamic discovery: probe upstream /v1/models for eligible providers
    if discover:
        import asyncio as _asyncio
        _discovery_tasks = []
        _disc_providers = config.get("providers") or {}
        for _prov_id, _prov_data in (_disc_providers.items() if isinstance(_disc_providers, dict) else []):
            if not isinstance(_prov_data, dict):
                continue
            if _prov_data.get("hidden") or _prov_data.get("builtin"):
                continue
            _discovery_tasks.append(discover_models(_prov_id, _prov_data, http_client))
        _results = await _asyncio.gather(*_discovery_tasks, return_exceptions=True)
        _existing_ids = {m["id"] for m in models}
        for _result in _results:
            if isinstance(_result, Exception) or not isinstance(_result, dict):
                continue
            if not _result.get("discovered") and _result.get("source") == "error":
                continue
            _prov_id = _result.get("provider", "")
            _disc_models = _result.get("models") or []
            for _m in (_disc_models if isinstance(_disc_models, list) else []):
                if not isinstance(_m, dict) or not _m.get("id"):
                    continue
                _published_id = _public_model_id(_prov_id, _m["id"])
                if _published_id not in _existing_ids:
                    # Best-effort capabilities from model ID heuristic (no
                    # config entry for dynamically discovered models).
                    _mid_lower = (_m.get("id") or "").lower()
                    _vis, _tls, _rsn = _detect_capabilities_lite({}, _mid_lower)
                    models.append({
                        "id": _published_id,
                        "object": "model",
                        "owned_by": _prov_id,
                        "capabilities": {
                            "vision": _vis,
                            "imageInput": _vis,
                            "tools": _tls,
                            "reasoning": _rsn,
                        },
                    })
                    _existing_ids.add(_published_id)

    # Naked aliases stay out of the public catalog: they carry no upstream
    # model source and exist only as routing keys resolved directly on the
    # chat/completions path. Combos and namespaced provider models are the
    # real catalog entries that IDEs should discover and select.
    for combo in config.get("combos", []):
        alias = combo.get("alias")
        if alias:
            # Combos are polyfilled by the Vision Scout when
            # vision_bridge_enabled is true, so they are always vision-capable
            # from the IDE's perspective.
            models.append({
                "id": alias,
                "object": "model",
                "owned_by": "combo",
                "capabilities": {"vision": True, "imageInput": True, "tools": True, "reasoning": True},
            })
    # Expose BSL virtual routers so IDEs can discover and select them.
    # Catalog visibility is controlled solely by bsl_models.*.enabled.
    # Routing itself is ALWAYS ON (2026-08-06 directive).
    _bsl_models_cfg = config.get("bsl_models", {}) or {}
    for _bsl_key, _bsl_id in (
        ("bsl_chat", "blacksand-chat"),
        ("bsl_lite", "blacksand-lite"),
        ("bsl_agentic", "blacksand-agentic"),
        ("bsl_agentic_ultra", "blacksand-agentic-ultra"),
        ("bsl_agentic_max", "blacksand-agentic-max"),
    ):
        _bsl_sec = _bsl_models_cfg.get(_bsl_key) or {}
        if _bsl_sec.get("enabled", False):
            # BSL virtual routers are vision-capable via Vision Scout polyfill.
            models.append({
                "id": _bsl_id,
                "object": "model",
                "owned_by": "blacksand-labs",
                "capabilities": {"vision": True, "imageInput": True, "tools": True, "reasoning": True},
            })
    for custom in _claude_code_models(config):
        models.append({"id": custom["alias_id"], "display_name": custom["display_name"],
                       "object": "model", "owned_by": "anthropic",
                       "capabilities": {"vision": True, "imageInput": True, "tools": True, "reasoning": True}})
    return JSONResponse({"object": "list", "data": models})

@router.post("/v1/images/generations")
async def images_generations(request: Request):
    _get_client_for_proxy = _hook("_get_client_for_proxy")
    cs_get_config = _hook("cs_get_config")
    get_breaker = _hook("get_breaker")
    maybe_fuzzy_normalize_model = _hook("maybe_fuzzy_normalize_model")
    resolve_active_connection = _hook("resolve_active_connection")
    config = cs_get_config()
    body = await _safe_request_json(request)
    model = body.get("model", "")
    provider_name = None
    target_model = model

    # Public namespaced catalog ID (e.g. "ckey.vn/...") → internal provider + raw.
    if isinstance(model, str) and "/" in model:
        _ns_provider, _ns_model = _resolve_namespaced_model(model)
        if _ns_provider:
            provider_name = _ns_provider
            target_model = _ns_model

    if not provider_name and model in config.get("aliases", {}):
        target_model = config["aliases"][model].get("model", model)
        provider_name = config["aliases"][model].get("provider")

    if not provider_name:
        for prov_id, prov_data in config.get("providers", {}).items():
            for m in prov_data.get("models", []):
                if m.get("id") == model:
                    provider_name = prov_id
                    break
            if provider_name:
                break

    # Fuzzy dash/order normalization (see chat ladder Step -1c): exact ladder
    # above found nothing — try 'gpt-5-6-terra' -> 'gpt-5.6-terra' style keys.
    if not provider_name:
        _fz_model, _fz_note = maybe_fuzzy_normalize_model(model, config)
        if _fz_note:
            print(_fz_note, flush=True)
            model = _fz_model
            if model in config.get("aliases", {}):
                target_model = config["aliases"][model].get("model", model)
                provider_name = config["aliases"][model].get("provider")
            else:
                target_model = model
                provider_name = find_provider_for_model(model, config)

    if not provider_name:
        return JSONResponse({"error": f"Image model '{model}' not found."}, status_code=404)

    provider_config = config.get("providers", {}).get(provider_name)
    _format = provider_config.get('format', 'openai-image')
    
    # G1 (2026-08-28): image paths were breaker-blind: no selection tracking,
    # no outcome reporting, and the resolver never saw the breaker, so OPEN
    # keys kept being picked. Mirror the chat-path contract.
    _breaker = get_breaker()
    active_conn, _active_conn_index = resolve_active_connection(
        config, provider_name, target_model, breaker=_breaker,
    )
    if not active_conn:
        active_conn = {}  # preserve fallback behavior for PROVIDER_DEFAULT_URLS
        _active_conn_index = None
    # Active-key tracking: remember which key serves this request so the admin
    # UI can show the live badge (fail-open, never affects the proxy path).
    if _breaker is not None and _active_conn_index is not None:
        try:
            _breaker.record_selection(provider_name, target_model, _active_conn_index)
        except Exception:
            pass
    resolved_base_url = (active_conn.get('base_url') or PROVIDER_DEFAULT_URLS.get(provider_name, '')).rstrip('/')
    client = _get_client_for_proxy(_effective_egress_proxy(active_conn, provider_name))

    headers = {
        **_auth_headers_for_key(active_conn.get('api_key', '')),
        "Content-Type": "application/json"
    }

    # ── Anti-Detection: Spoof User-Agent for image providers ────────────────
    _stealth_ua = _STEALTH_USER_AGENTS.get(provider_name)
    if _stealth_ua:
        headers["User-Agent"] = _stealth_ua

    upstream_url = f"{resolved_base_url}/images/generations"
    upstream_payload = body.copy()
    upstream_payload["model"] = target_model
    
    if _format == "gemini-image":
        upstream_url = f"{resolved_base_url}/models/{target_model}:predict"
        prompt = body.get("prompt", "")
        n = body.get("n", 1)
        upstream_payload = {
            "instances": [{"prompt": prompt}],
            "parameters": {"sampleCount": n}
        }
        # Gemini native endpoints use x-goog-api-key, NOT Authorization: Bearer
        api_key_val = headers.pop("Authorization", "").replace("Bearer ", "")
        headers["x-goog-api-key"] = api_key_val
    elif _format == "qwen-image":
        upstream_url = f"{resolved_base_url}/services/aigc/text2image/image-synthesis"
        headers["X-DashScope-Async"] = "enable"
        upstream_payload = {
            "model": target_model,
            "input": {"prompt": body.get("prompt", "")},
            "parameters": {"n": body.get("n", 1)}
        }

    req = client.build_request("POST", upstream_url, headers=_strip_bsl_identity_headers(headers), json=upstream_payload)
    resp = await client.send(req)
    # Breaker outcome for the initial call (fail-open): rate-limited or dead
    # image keys now OPEN + dim in the admin UI instead of failing invisibly.
    if _breaker is not None and _active_conn_index is not None:
        try:
            if resp.status_code != 200:
                try:
                    _err_snip = resp.text[:400]
                except Exception:
                    _err_snip = ""
                _breaker.record_outcome(
                    provider_name, target_model, _active_conn_index,
                    resp.status_code, _err_snip,
                )
            else:
                _breaker.record_outcome(
                    provider_name, target_model, _active_conn_index, 200, "",
                )
        except Exception:
            pass
    if resp.status_code != 200:
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))

    # Qwen async: initial response is a task ID — poll until the image is ready
    if _format == "qwen-image":
        init_data = resp.json()
        task_id = init_data.get("output", {}).get("task_id")
        if not task_id:
            return JSONResponse({"error": "Qwen did not return a task_id", "raw": init_data}, status_code=502)
        result = await _poll_qwen_task(client, resolved_base_url, task_id, headers)
        if "error" in result:
            # Async task failed after a 200 initial accept: count as a real
            # failure so the key dims / cools down (fail-open).
            if _breaker is not None and _active_conn_index is not None:
                try:
                    _breaker.record_outcome(
                        provider_name, target_model, _active_conn_index, 502,
                        str(result.get("error"))[:400],
                    )
                except Exception:
                    pass
            return JSONResponse(result, status_code=502)
        return JSONResponse(result)

    return Response(content=resp.content, status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"))

@router.post("/v1/videos/generations")
async def videos_generations(request: Request):
    _get_client_for_proxy = _hook("_get_client_for_proxy")
    cs_get_config = _hook("cs_get_config")
    get_breaker = _hook("get_breaker")
    resolve_active_connection = _hook("resolve_active_connection")
    config = cs_get_config()
    body = await _safe_request_json(request)
    model = body.get("model", "")
    provider_name = None
    target_model = model

    if model in config.get("aliases", {}):
        target_model = config["aliases"][model].get("model", model)
        provider_name = config["aliases"][model].get("provider")

    if not provider_name:
        for prov_id, prov_data in config.get("providers", {}).items():
            for m in prov_data.get("models", []):
                if m.get("id") == model:
                    provider_name = prov_id
                    break
            if provider_name:
                break

    if not provider_name:
        return JSONResponse({"error": f"Video model '{model}' not found."}, status_code=404)

    provider_config = config.get("providers", {}).get(provider_name)
    _format = provider_config.get('format', 'openai-video')
    
    # G1 (2026-08-28): video paths were breaker-blind: no selection tracking,
    # no outcome reporting, and the resolver never saw the breaker, so OPEN
    # keys kept being picked. Mirror the chat-path contract.
    _breaker = get_breaker()
    active_conn, _active_conn_index = resolve_active_connection(
        config, provider_name, target_model, breaker=_breaker,
    )
    if not active_conn:
        active_conn = {}  # preserve fallback behavior for PROVIDER_DEFAULT_URLS
        _active_conn_index = None
    # Active-key tracking: remember which key serves this request so the admin
    # UI can show the live badge (fail-open, never affects the proxy path).
    if _breaker is not None and _active_conn_index is not None:
        try:
            _breaker.record_selection(provider_name, target_model, _active_conn_index)
        except Exception:
            pass
    resolved_base_url = (active_conn.get('base_url') or PROVIDER_DEFAULT_URLS.get(provider_name, '')).rstrip('/')
    client = _get_client_for_proxy(_effective_egress_proxy(active_conn, provider_name))

    headers = {
        **_auth_headers_for_key(active_conn.get('api_key', '')),
        "Content-Type": "application/json"
    }

    upstream_url = f"{resolved_base_url}/videos/generations"
    upstream_payload = body.copy()
    upstream_payload["model"] = target_model

    # ── Anti-Detection: Spoof User-Agent for video providers ────────────────
    _stealth_ua = _STEALTH_USER_AGENTS.get(provider_name)
    if _stealth_ua:
        headers["User-Agent"] = _stealth_ua

    if _format == "gemini-video":
        upstream_url = f"{resolved_base_url}/models/{target_model}:predictLongRunning"
        # Gemini native LRO endpoint uses x-goog-api-key, NOT Authorization: Bearer
        api_key_val = headers.pop("Authorization", "").replace("Bearer ", "")
        headers["x-goog-api-key"] = api_key_val

    req = client.build_request("POST", upstream_url, headers=_strip_bsl_identity_headers(headers), json=upstream_payload)
    resp = await client.send(req)
    # Breaker outcome for the initial call (fail-open): rate-limited or dead
    # video keys now OPEN + dim in the admin UI instead of failing invisibly.
    if _breaker is not None and _active_conn_index is not None:
        try:
            if resp.status_code != 200:
                try:
                    _err_snip = resp.text[:400]
                except Exception:
                    _err_snip = ""
                _breaker.record_outcome(
                    provider_name, target_model, _active_conn_index,
                    resp.status_code, _err_snip,
                )
            else:
                _breaker.record_outcome(
                    provider_name, target_model, _active_conn_index, 200, "",
                )
        except Exception:
            pass
    if resp.status_code != 200:
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))

    # Gemini Veo: LRO — initial response has operation name, must poll until done
    if _format == "gemini-video":
        init_data = resp.json()
        operation_name = init_data.get("name")
        if not operation_name:
            return JSONResponse({"error": "Veo did not return an operation name", "raw": init_data}, status_code=502)
        result = await _poll_veo_lro(client, resolved_base_url, operation_name, headers)
        if "error" in result:
            # LRO failed after a 200 initial accept: count as a real failure
            # so the key dims / cools down (fail-open).
            if _breaker is not None and _active_conn_index is not None:
                try:
                    _breaker.record_outcome(
                        provider_name, target_model, _active_conn_index, 502,
                        str(result.get("error"))[:400],
                    )
                except Exception:
                    pass
            return JSONResponse(result, status_code=502)
        return JSONResponse(result)

    return Response(content=resp.content, status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"))

@router.post("/v1/chat/completions")
@router.post("/gemini/v1/chat/completions")
async def chat_completions(request: Request):
    cs_get_config = _hook("cs_get_config")
    _process_chat_completion = _hook("_process_chat_completion")
    body = await _safe_request_json(request)
    body["model"] = _resolve_claude_code_alias(cs_get_config(), body.get("model")) or body.get("model", "")
    # ── N2 normalizer_v2 shadow (tools.normalizer_v2, default OFF) ─────────────
    _n2_dialect = endpoint_dialect(request.url.path)
    if _n2_dialect:
        _n2_rebuilt = await shadow_run(
            _n2_dialect, body, endpoint=request.url.path, config=cs_get_config(),
            provider=None, model=(body.get("model") if isinstance(body, dict) else None))
        if _n2_rebuilt is not None:
            body = _n2_rebuilt
    # ── 9router "Chain" ingress ───────────────────────────────────────────────
    # When 9router owns :443 and its chat brain is redirected to BSL via
    # MITM_ROUTER_BASE=http://localhost:6969, 9router POSTs the intercepted Cloud
    # Code / Gemini envelope HERE (its interceptor hardcodes the path to
    # /v1/chat/completions), after rewriting body.model to the aliases.json value
    # and stripping the caller's Google authorization header. Detect that envelope
    # and route it through the SAME tested adapter used by the /v1internal:* routes
    # so the reply is emitted as Gemini SSE (9router relays it verbatim to the IDE).
    #
    # Acceptance mirrors the /v1internal handler exactly (see antigravity_generate):
    #   accept  ==  is_antigravity_request(body) OR inner.contents present
    # A normal OpenAI call (top-level messages[], no request wrapper, no userAgent)
    # never matches, so this is fully fail-open for existing callers. Any detection
    # error also falls through to the standard OpenAI path rather than 500 (Rule 3).
    try:
        inner = gemini_unwrap_request(body)
        if is_antigravity_request(body) or inner.get("contents"):
            # ERE-R5: Gemini generateContent rejects a trailing model/assistant
            # turn. Guard BEFORE the OpenAI conversion so every downstream
            # egress (antigravity envelope rebuild, native fallback) ends on a
            # valid role. Fail-open: any error keeps the original contents.
            try:
                inner["contents"] = ensure_gemini_last_role(inner.get("contents"))
            except Exception:
                pass
            # In-window view_file dedup (2026-09-22): strip redundant tool pairs
            # whose path was already read earlier in THIS request while still
            # resident in the model's context window. Runs BEFORE the OpenAI
            # conversion so the gemini.py FIFO id-minter stays in sync. Paired
            # removal is atomic; fail-open returns the original on any error.
            inner, _dedup_stats = dedup_viewfile_pairs(inner)
            if _dedup_stats.get("duplicates_removed", 0) > 0:
                print(
                    f"[DEDUP] removed {_dedup_stats['duplicates_removed']} dup view_file pairs, "
                    f"~{_dedup_stats['bytes_saved_est']:,} bytes saved"
                )
            # body.model is authoritative here: 9router already rewrote it to the
            # aliases.json target, so it is handed straight to BSL's resolver.
            openai_body = gemini_request_to_openai(inner, body.get("model", ""))
            # 9router's antigravity interceptor always relays via SSE (pipeSSE) and
            # Antigravity streams by default (spec §8.12), so force a streaming egress.
            openai_body["stream"] = True
            if body.get("userAgent"):
                openai_body["x_antigravity_user_agent"] = body["userAgent"]
            response = await _hook("_process_chat_completion", _process_chat_completion)(
                openai_body, client_wants_gemini=True, request=request
            )
            if isinstance(response, JSONResponse) and response.status_code >= 400:
                try:
                    error_json = json.loads(response.body)
                    error_payload = {"error": error_json.get("error", error_json) if isinstance(error_json, dict) else error_json}
                except Exception:
                    error_payload = {"error": {"code": response.status_code, "message": response.body.decode("utf-8", errors="replace"), "status": "UNKNOWN"}}
                # FREEZE FIX (2026-08-04): bare error + [DONE] is ignored by the
                # Antigravity Gemini parser; emit a terminal candidate first.
                from app.compat.adapters.gemini import terminal_error_frame as _g_term
                _env_msg = ""
                try:
                    _e = error_payload.get("error") if isinstance(error_payload, dict) else error_payload
                    _env_msg = _e.get("message", "") if isinstance(_e, dict) else str(_e)
                except Exception:
                    _env_msg = "antigravity envelope error"
                # FREEZE FIX (2026-08-07): SOLE terminal contract; no bare error prefix.
                return Response(
                    content=(
                        gemini_sse_data(_g_term(response.status_code, _env_msg or "antigravity envelope error", ""))
                        + GEMINI_SSE_DONE
                    ),
                    status_code=200,
                    media_type="text/event-stream",
                )
            return response
    except Exception as exc:  # fail-open to the standard OpenAI path (project Rule 3)
        print(f"[Chain] antigravity envelope detection skipped: {type(exc).__name__}", flush=True)
    return await _hook("_process_chat_completion", _process_chat_completion)(body, request=request)



@router.post("/v1/responses")
async def responses_endpoint(request: Request):
    """Phase 6: OpenAI Responses API endpoint (Codex CLI, modern OpenAI clients)."""
    cs_get_config = _hook("cs_get_config")
    _process_chat_completion = _hook("_process_chat_completion")
    body = await _safe_request_json(request)
    # ── N2 normalizer_v2 shadow (tools.normalizer_v2, default OFF) ─────────────
    _n2_dialect = endpoint_dialect(request.url.path)
    if _n2_dialect:
        _n2_rebuilt = await shadow_run(
            _n2_dialect, body, endpoint=request.url.path, config=cs_get_config(),
            provider=None, model=(body.get("model") if isinstance(body, dict) else None))
        if _n2_rebuilt is not None:
            body = _n2_rebuilt
    # ── N4 thread store (tools.responses_thread_store, default OFF) ────────────
    _prev_response_id = None
    if _thread_store_enabled(cs_get_config()):
        _prev_response_id = (body.get("previous_response_id")
                             if isinstance(body, dict) else None)
        try:
            _stitched = await _responses_stitch(body)
            if _stitched is not body:
                body = _stitched
        except Exception:
            pass  # fail-open: unthreaded request is better than a failed one
    chat_body = ResponsesConverter.responses_to_chat(body)
    response = await _hook("_process_chat_completion", _process_chat_completion)(chat_body, request=request)
    if _prev_response_id is not None or _thread_store_enabled(cs_get_config()):
        return await _responses_capture(response, previous_response_id=_prev_response_id)
    return response

