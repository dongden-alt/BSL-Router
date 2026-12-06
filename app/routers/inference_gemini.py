"""Gemini & Antigravity inference + CCPA control-plane router (Phase 3 Step 3.5).

Extracted from ``app/main.py`` preserving exact route registration order (exact
``/v1internal:generateContent`` and ``/v1internal:fetchAvailableModels`` routes
precede wildcard ``/v1internal:{operation}``).
"""
from __future__ import annotations

import json
import sys

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect as _StarletteClientDisconnect

from app.compat.adapters import (
    SSE_DONE as GEMINI_SSE_DONE,
    gemini_request_to_openai,
    is_antigravity as is_antigravity_request,
    sse_data as gemini_sse_data,
    unwrap_request as gemini_unwrap_request,
)
from app.config_state import get_config as cs_get_config
from app.core.capture_logger import (
    _FULL_CAPTURE,
    _build_capture_record,
    _capture_line,
)
from app.core.http_pool import (
    _get_antigravity_egress_client,
    _reset_antigravity_egress_client,
    google_egress_client,
)
from app.ls_components import (
    apply_ls_components_to_gemini_inner as _apply_ls_components_to_gemini_inner,
    get_ls_components_from_config as _get_ls_components_from_config,
)
from app.middleware.dedup_viewfile import dedup_viewfile_pairs
from app.middleware.gemini_last_role import ensure_gemini_last_role
from app.middleware.normalizer_shadow import endpoint_dialect, shadow_run
from app.services.antigravity_native import (
    _antigravity_native_credentials_present,
    _antigravity_native_request_headers,
    _build_antigravity_ccpa_url,
    _forward_antigravity_ccpa_control,
    _forward_antigravity_native_or_error,
    _inject_custom_models_into_grpc_web_proto,
    _merge_antigravity_custom_models_catalog,
    _validated_antigravity_ccpa_base_url,
)
from app.services.integrations_sync import (
    _antigravity_integration_settings,
    _is_known_antigravity_mapping_target,
    _resolve_antigravity_custom_model,
)
from app.utils.google_cloudcode_egress import rotate_google_ip_cache

router = APIRouter()


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback=None):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return globals().get(name, fallback)


def _should_probe_stream_status(is_stream: bool, active_chain: list, client_wants_gemini: bool) -> bool:
    """Probe combo stream status before opening non-Gemini SSE responses.

    Gemini must bypass this direct await because gemini_egress_stream owns the
    bounded header task, comment keepalives, combo fallback, and terminal SSE
    error frames. Probing Gemini here would bypass its connection deadline and
    allow an upstream header wait to remain pending indefinitely.
    """
    return bool(is_stream and active_chain and len(active_chain) >= 1 and not client_wants_gemini)

# ─── Antigravity (Google Cloud Code / Gemini private API) ─────────────────────
# Phase 5B-1: `v1internal:generateContent` / `:streamGenerateContent`. The path
# uses Google's private Cloud Code RPC verb (NOT public v1beta). Detection and
# conversion live in app/compat/adapters/gemini.py; this route is a thin wrapper
# that unwraps the Cloud Code envelope, normalizes the model, converts Gemini→
# OpenAI, then dispatches to _process_chat_completion with client_wants_gemini
# so the egress converts OpenAI→Gemini on the way back. See spec §1/§2.
@router.post("/v1internal:generateContent")
@router.post("/v1internal:streamGenerateContent")
@router.post("/v1beta/models/{model}:generateContent")
@router.post("/v1beta/models/{model}:streamGenerateContent")
@router.post("/v1/models/{model}:generateContent")
@router.post("/v1/models/{model}:streamGenerateContent")
@router.post("/v1alpha/models/{model}:generateContent")
@router.post("/v1alpha/models/{model}:streamGenerateContent")
async def antigravity_generate(request: Request, model: str = None):
    cs_get_config = _hook("cs_get_config")
    _antigravity_integration_settings = _hook("_antigravity_integration_settings")
    _FULL_CAPTURE = _hook("_FULL_CAPTURE")
    _build_capture_record = _hook("_build_capture_record")
    _capture_line = _hook("_capture_line")
    _forward_antigravity_native_or_error = _hook("_forward_antigravity_native_or_error")
    _process_chat_completion = _hook("_process_chat_completion")
    config = cs_get_config()
    try:
        raw_body = await request.body()
    except _StarletteClientDisconnect:
        return Response(status_code=499)
    path = request.url.path
    is_stream = path.endswith(":streamGenerateContent")
    # MITM sets this header before forwarding an explicitly mapped model. Once present,
    # this request is BSL-only: even malformed payloads must never fall through to
    # native Google, or the mapped account's quota can be consumed.
    mitm_alias = request.headers.get("x-bsl-antigravity-alias", "").strip()
    try:
        body = json.loads(raw_body)
    except (TypeError, ValueError):
        if mitm_alias:
            _mapped_message = "Mapped BSL request body is invalid JSON."
            if is_stream:
                from app.compat.adapters.gemini import terminal_error_frame as _g_term
                return Response(
                    content=(
                        gemini_sse_data(_g_term(400, _mapped_message, mitm_alias))
                        + GEMINI_SSE_DONE
                    ),
                    status_code=200,
                    media_type="text/event-stream",
                )
            return JSONResponse(
                {"error": {"code": 400, "message": _mapped_message, "status": "BSL_MAPPING_ERROR"}},
                status_code=400,
            )
        return await _forward_antigravity_native_or_error(
            request,
            is_stream,
            raw_body,
            model or "<unknown>",
            "the request body could not be mapped",
        )

    # ── N2 normalizer_v2 shadow (tools.normalizer_v2, default OFF) ─────────────
    _n2_dialect = endpoint_dialect(path)
    if _n2_dialect:
        _n2_rebuilt = await shadow_run(
            _n2_dialect, body, endpoint=path, config=config, provider=None,
            model=((body.get("model") or model) if isinstance(body, dict) else model))
        if _n2_rebuilt is not None:
            body = _n2_rebuilt

    # 9router pipeline: MITM resolves alias and sets x-bsl-antigravity-alias header.
    # If header is present, use it directly — MITM already rewrote body.model too.
    # Fallback: look up from config mappings (direct-endpoint callers without MITM).
    # No enabled-gate: if MITM set the alias the request is already committed to BSL.
    #
    # Initialize raw_model/source_model up front so they are always bound, even on
    # the MITM branch where the body has already been rewritten to the alias and
    # cannot be used to recover the original client model. MITM also ships a trusted
    # internal x-bsl-antigravity-source-model header for exactly this attribution.
    raw_model = body.get("model") or model or ""
    source_model = raw_model if isinstance(raw_model, str) and raw_model else "<unknown>"
    integration = _antigravity_integration_settings()

    inner_selectors = body.get("request") if isinstance(body.get("request"), dict) else {}
    custom_target = _resolve_antigravity_custom_model(
        config, body.get("model"), body.get("modelId"), body.get("model_id"),
        inner_selectors.get("model"), inner_selectors.get("modelId"), inner_selectors.get("model_id"), model)
    if custom_target and not mitm_alias:
        mapping_target = custom_target
    elif mitm_alias:
        mapping_target = mitm_alias
        # MITM rewrites body.model to the alias; recover the original source from
        # the trusted internal header, bounded by the pre-rewrite payload/path model.
        source_model = request.headers.get("x-bsl-antigravity-source-model", "").strip() or source_model
        raw_model = source_model
    else:
        # IDE sends internal names (e.g. "gemini-pro-agent") but config maps
        # UI keys (e.g. "gemini-3.1-pro-high").  This synonym table is SHARED
        # with mitm.py via app.main_antigravity_synonyms — both layers must
        # resolve identically to prevent alias drift.
        from app.main_antigravity_synonyms import ANTIGRAVITY_REVERSE_SYNONYMS
        possible_keys = [source_model] + ANTIGRAVITY_REVERSE_SYNONYMS.get(source_model, [])
        mapping_target = None
        for pk in possible_keys:
            mapping_target = integration["mappings"].get(pk)
            if mapping_target:
                break
                
        if not integration["enabled"] and not mapping_target:
            return await _forward_antigravity_native_or_error(
                request,
                is_stream,
                raw_body,
                source_model,
                "direct integration is disabled",
            )

    # Unmapped slot — no MITM alias, no config mapping — native pass-through.
    if not mapping_target:
        raw_model = body.get("model") or model or ""
        source_model = raw_model if isinstance(raw_model, str) and raw_model else "<unknown>"
        return await _forward_antigravity_native_or_error(
            request,
            is_stream,
            raw_body,
            source_model,
            "unmapped",
        )

    try:
        if not _is_known_antigravity_mapping_target(config, mapping_target):
            raise ValueError("configured mapping target is unavailable")

        inner = gemini_unwrap_request(body)
        if not is_antigravity_request(body) and not inner.get("contents"):
            raise ValueError("request is not a supported Antigravity inference payload")

        # ERE-R5: Gemini generateContent rejects a trailing model/assistant
        # turn. Guard BEFORE the OpenAI conversion so every downstream egress
        # (antigravity envelope rebuild) ends on a valid role. Fail-open.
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
        # 4-Plane Modular LS Components Switchboard (0.0ms fast-path when all ON;
        # mutates `inner` in place when Plane 1/3/4 wire filters are active).
        _apply_ls_components_to_gemini_inner(inner, _get_ls_components_from_config(config))
        # The dedicated mapping is authoritative. Do not normalize this target or
        # consult global aliases before dispatching it through BSL's resolver.
        openai_body = gemini_request_to_openai(inner, mapping_target)
        openai_body["_bsl_original_model"] = source_model
        openai_body["stream"] = is_stream
        if body.get("userAgent"):
            openai_body["x_antigravity_user_agent"] = body["userAgent"]

        # 9router pipeline: inject thinking for -thinking model targets.
        # pix4k and similar providers require this param; Antigravity IDE never sends it.
        # Use 'adaptive' — lets the model choose depth, accepted by pix4k + Anthropic.
        if mapping_target.lower().endswith("-thinking") and "thinking" not in openai_body:
            openai_body["thinking"] = {"type": "adaptive"}

        # Capture only mapped BSL requests. Native fallback paths preserve caller
        # authorization but intentionally avoid payload/header diagnostic logging.
        try:
            _rec = _build_capture_record(
                path,
                str(request.url.query),
                request.headers.get("x-bsl-antigravity-alias", "").strip() or mapping_target,
                body,
                openai_body,
                request.headers,
                full=_FULL_CAPTURE,
                # raw_body is the undecoded wire payload already in scope; pass
                # its length so the record never re-serializes `body`.
                body_bytes=len(raw_body),
            )
            _capture_line(_rec)
            print(f"[AntigravityIntegration] mapped {raw_model} -> {mapping_target}", flush=True)
        except Exception as exc:
            print(f"[AntigravityIntegration] mapped capture failed ({type(exc).__name__})", flush=True)

        response = await _hook("_process_chat_completion", _process_chat_completion)(
            openai_body,
            client_wants_gemini=True,
            request=request,
        )
        # Mapped BSL route failed — return error directly as SSE.
        # Do NOT fall back to native Google: the user explicitly mapped this slot
        # to BSL, so the correct UX is a fast BSL error, not a slow/hanging Google
        # round-trip that may have no valid credential anyway.
        if isinstance(response, JSONResponse) and response.status_code >= 400:
            print(
                f"[AntigravityIntegration] BSL mapping failed for {raw_model} "
                f"(status={response.status_code}); returning SSE error (no native fallback for mapped slots)",
                flush=True,
            )
            try:
                _err_body = json.loads(response.body)
                _raw_err = _err_body.get("error", _err_body) if isinstance(_err_body, dict) else _err_body
                if isinstance(_raw_err, dict):
                    _err_payload = {"error": _raw_err}
                else:
                    _err_payload = {
                        "error": {
                            "code": response.status_code,
                            "message": str(_raw_err),
                            "status": "BSL_ERROR",
                        }
                    }
            except Exception:
                _err_payload = {"error": {"code": response.status_code, "message": response.body.decode("utf-8", errors="replace"), "status": "BSL_ERROR"}}
            if is_stream:
                # FREEZE FIX (2026-08-04): bare error + [DONE] is ignored by the
                # Antigravity Gemini parser; emit a terminal candidate first so the
                # IDE does not hang on the user's mapped-slot failure path.
                from app.compat.adapters.gemini import terminal_error_frame as _g_term
                _mapped_msg = ""
                try:
                    _me = _err_payload.get("error") if isinstance(_err_payload, dict) else _err_payload
                    _mapped_msg = _me.get("message", "") if isinstance(_me, dict) else str(_me)
                except Exception:
                    _mapped_msg = f"BSL mapping failed for {raw_model}"
                # FREEZE FIX (2026-08-07): SOLE terminal contract; no bare error prefix.
                return Response(
                    content=(
                        gemini_sse_data(_g_term(response.status_code, _mapped_msg or f"BSL mapping failed for {raw_model}", raw_model))
                        + GEMINI_SSE_DONE
                    ),
                    status_code=200,
                    media_type="text/event-stream",
                )
            return JSONResponse(_err_payload, status_code=response.status_code)
        return response
    except Exception as exc:
        print(
            f"[AntigravityIntegration] mapped routing exception for {raw_model}: {type(exc).__name__}: {exc}",
            flush=True,
        )
        _exc_payload = {"error": {"code": 500, "message": str(exc), "status": "BSL_ROUTING_ERROR"}}
        if is_stream:
            # FREEZE FIX (2026-08-07): SOLE terminal contract; no bare error prefix.
            from app.compat.adapters.gemini import terminal_error_frame as _g_term
            return Response(
                content=(
                    gemini_sse_data(_g_term(500, str(exc), raw_model))
                    + GEMINI_SSE_DONE
                ),
                status_code=200,
                media_type="text/event-stream",
            )
        return JSONResponse(_exc_payload, status_code=500)



@router.api_route("/v1internal:fetchAvailableModels", methods=["GET", "POST"])
@router.api_route("/v1internal/fetchAvailableModels", methods=["GET", "POST"])
async def antigravity_fetch_available_models(request: Request):
    cs_get_config = _hook("cs_get_config")
    _forward_antigravity_ccpa_control = _hook("_forward_antigravity_ccpa_control")
    _get_antigravity_egress_client = _hook("_get_antigravity_egress_client")
    google_egress_client = _hook("google_egress_client")
    models = [m for m in (cs_get_config().get("antigravity_integration", {}).get("custom_models") or [])
              if isinstance(m, dict) and m.get("enabled", True)]
    if not models:
        return await _forward_antigravity_ccpa_control(request, "fetchAvailableModels")
    upstream = {}
    if _antigravity_native_credentials_present(request):
        try:
            headers = {k: v for k, v in _antigravity_native_request_headers(request).items() if k.lower() != "accept-encoding"}
            raw_body = await request.body()
            for attempt in range(3):
                client = _get_antigravity_egress_client()
                native_request = client.build_request(request.method, _build_antigravity_ccpa_url(request, "fetchAvailableModels", _validated_antigravity_ccpa_base_url()), headers=headers, content=raw_body)
                try:
                    response = await client.send(native_request)
                    break
                except (httpx.ProtocolError, httpx.ReadError, httpx.WriteError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
                    if google_egress_client is not None or attempt >= 2:
                        raise
                    rotate_google_ip_cache()
                    _reset_antigravity_egress_client()
            try:
                if response.status_code == 200:
                    upstream = response.json()
            finally:
                await response.aclose()
        except Exception as exc:
            if google_egress_client is None and isinstance(exc, httpx.TransportError):
                rotate_google_ip_cache()
                _reset_antigravity_egress_client()
            upstream = {}
    return JSONResponse(_merge_antigravity_custom_models_catalog(upstream, models))


@router.post("/GetAvailableModels")
async def antigravity_get_available_models(request: Request):
    cs_get_config = _hook("cs_get_config")
    from urllib.parse import urlsplit
    target = request.query_params.get("ls", "")
    try:
        parsed = urlsplit(target)
        if parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost") or parsed.username or parsed.password or parsed.fragment or not parsed.path.endswith("LanguageServerService/GetAvailableModels"):
            raise ValueError("ls must be a local LanguageServerService/GetAvailableModels URL")
        parsed.port
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    try:
        async with httpx.AsyncClient(verify=False, timeout=30.0, trust_env=False, follow_redirects=False) as client:
            response = await client.post(target, content=await request.body(), headers={"Content-Type": "application/grpc-web+proto", "x-grpc-web": "1"})
        content = response.content
        if response.status_code == 200:
            content = _inject_custom_models_into_grpc_web_proto(content, cs_get_config().get("antigravity_integration", {}).get("custom_models", []))
        return Response(content=content, status_code=response.status_code, media_type="application/grpc-web+proto")
    except httpx.HTTPError:
        return JSONResponse({"error": "Local language server unavailable"}, status_code=502)


@router.api_route("/v1internal:{operation}", methods=["GET", "POST"])
@router.api_route("/v1internal/{operation}", methods=["GET", "POST"])
async def antigravity_ccpa_control_proxy(request: Request, operation: str):
    """Forward CCPA control-plane POSTs after exact inference routes have matched."""
    _forward_antigravity_ccpa_control = _hook("_forward_antigravity_ccpa_control")
    return await _forward_antigravity_ccpa_control(request, operation)

