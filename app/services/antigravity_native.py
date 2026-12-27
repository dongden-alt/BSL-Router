"""Native Antigravity passthrough, CCPA control proxy, auto-registration, and gRPC-web catalog injection (Phase 3 Step 3.5).

Extracted from ``app/main.py`` preserving 100% monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
from typing import Optional

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect as _StarletteClientDisconnect

from app.antifreeze import afz_guard, next_stream_id, register_stream, unregister_stream
from app.compat.adapters import SSE_DONE as GEMINI_SSE_DONE, sse_data as gemini_sse_data
from app.config_state import (
    _CONFIG_WRITE_LOCK as cs_write_lock,
    get_config as cs_get_config,
    get_mutable_config,
)
from app.core.http_pool import (
    _get_antigravity_egress_client,
    _reset_antigravity_egress_client,
    google_egress_client,
)
from app.ls_components import (
    apply_ls_components_to_raw_v1internal as _apply_ls_components_to_raw_v1internal,
    filter_list_experiments_bytes as _filter_list_experiments_bytes,
    get_ls_components_from_config as _get_ls_components_from_config,
    requires_experiment_filtering as _requires_experiment_filtering,
)
from app.middleware.fel_wiring import (
    apply_fel_directives,
    clarity_preprocess,
    extract_last_user_text,
    fel_event,
    reframe_context_wide,
    reframe_text,
    resolve_fel,
    set_last_user_text,
)
from app.middleware.gemini_last_role import ensure_gemini_last_role
from app.middleware.refusal_guard import (
    StreamRefusalPreCommitBuffer,
    body_has_hard_harm,
    is_hard_harm_refusal,
    is_http_or_sse_classifier_refusal,
    is_uncensored_abliterated_model,
    messages_have_recent_refusal,
    reproject_exchange_for_same_model_acceptance,
)
from app.model_discovery import discover_models
from app.services.integrations_sync import (
    _ANTIGRAVITY_NATIVE_BASE_URL,
    _ANTIGRAVITY_NATIVE_HOSTS,
)
from app.services.quota_service import (
    _NATIVE_IDE_INFERENCE_STATS,
    _NATIVE_IDE_QUOTA_OBSERVATIONS,
)
from app.services.stream_pipeline import (
    DRAIN_CLEANUP_TIMEOUT_S,
    _await_shielded_bounded,
    _close_agen_shielded,
    _fel_family_enabled,
    _is_fel_v7_same_model_recovery_enabled,
    _is_recoverable_content_filter_400,
    _wrap_egress_stream,
)
from app.storage.guards import _replace_runtime_config
from app.utils.google_cloudcode_egress import rotate_google_ip_cache


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback=None):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return globals().get(name, fallback)


def _bump_ccpa_ws_noise_skipped() -> None:
    global _ccpa_ledger_ws_noise_skipped
    m = _main_mod()
    cur = getattr(m, "_ccpa_ledger_ws_noise_skipped", _ccpa_ledger_ws_noise_skipped) if m is not None else _ccpa_ledger_ws_noise_skipped
    new_val = int(cur) + 1
    _ccpa_ledger_ws_noise_skipped = new_val
    if m is not None and hasattr(m, "_ccpa_ledger_ws_noise_skipped"):
        setattr(m, "_ccpa_ledger_ws_noise_skipped", new_val)


def _validated_antigravity_native_base_url(base_url: str = _ANTIGRAVITY_NATIVE_BASE_URL) -> str:
    """Return the approved Google origin; reject loopback and arbitrary proxy targets."""
    parsed = httpx.URL(base_url)
    host = (parsed.host or "").lower()
    if (
        parsed.scheme != "https"
        or host not in _ANTIGRAVITY_NATIVE_HOSTS
        or parsed.port not in (None, 443)
        or parsed.path not in ("", "/")
    ):
        raise ValueError("Native Antigravity fallback must target an approved Google Cloud Code HTTPS origin.")
    return f"https://{host}"


def _build_antigravity_native_url(request: Request, base_url: str = _ANTIGRAVITY_NATIVE_BASE_URL) -> str:
    base = _validated_antigravity_native_base_url(base_url)
    path = request.url.path
    query = str(request.url.query)
    return f"{base}{path}{'?' + query if query else ''}"


def _antigravity_native_request_headers(request: Request) -> dict:
    """Copy Google inference-safe headers without recording authorization values."""
    explicit_headers = {
        "authorization", "x-goog-api-key", "content-type", "accept",
        "accept-encoding", "accept-language", "user-agent", "x-client-data",
        "x-cloud-trace-context", "x-request-id",
    }
    headers = {}
    for name, value in request.headers.items():
        normalized = name.lower()
        if normalized in explicit_headers or normalized.startswith(("x-goog-", "x-client-")):
            headers[name] = value
    return headers


def _antigravity_native_credentials_present(request: Request) -> bool:
    """Native Google inference needs a credential forwarded by Antigravity."""
    return any(
        request.headers.get(header, "").strip()
        for header in ("authorization", "x-goog-api-key")
    )


def _antigravity_native_credentials_error(source_model: str, is_stream: bool, fallback_reason: str):
    """Return a Gemini-shaped response instead of attempting unauthenticated native inference."""
    source_model = source_model if isinstance(source_model, str) and source_model else "<unknown>"
    if fallback_reason == "unmapped":
        message = (
            f"Antigravity source model {source_model!r} is unmapped, and native Google credentials "
            "were not forwarded. Map this slot to a BSL target or configure Antigravity to forward "
            "Authorization or x-goog-api-key."
        )
    else:
        message = (
            f"Antigravity source model {source_model!r} requires native Google fallback because "
            f"{fallback_reason}, but native credentials were not forwarded. Configure Antigravity "
            "to forward Authorization or x-goog-api-key."
        )
    error = {"error": {"code": 401, "message": message, "status": "UNAUTHENTICATED"}}
    if is_stream:
        # FREEZE FIX (2026-08-07): emit the SOLE terminal contract. The previous
        # shape yielded a bare top-level {"error":...} before the finishReason
        # candidate — that poisons the Antigravity Gemini parser into an error
        # state where it stops consuming the later candidate, so the IDE hangs.
        from app.compat.adapters.gemini import terminal_error_frame as _g_term
        return Response(
            content=(
                gemini_sse_data(_g_term(401, message, source_model))
                + GEMINI_SSE_DONE
            ),
            status_code=200,
            media_type="text/event-stream",
        )
    return JSONResponse(error, status_code=401)


async def _forward_antigravity_native_or_error(
    request: Request,
    is_stream: bool,
    raw_body: bytes,
    source_model: str,
    fallback_reason: str,
):
    """Preserve credentialed native fallback; fail explicitly when it cannot authenticate."""
    _forward_antigravity_native = _hook("_forward_antigravity_native")
    if not _antigravity_native_credentials_present(request):
        return _antigravity_native_credentials_error(source_model, is_stream, fallback_reason)
    return await _forward_antigravity_native(request, is_stream, raw_body)


def _antigravity_native_response_headers(response: httpx.Response) -> dict:
    """Forward end-to-end-safe metadata without transfer framing fields."""
    excluded = {
        "connection", "content-length", "keep-alive",
        "proxy-authenticate", "proxy-authorization", "te", "trailer",
        "transfer-encoding", "upgrade",
    }
    return {name: value for name, value in response.headers.items() if name.lower() not in excluded}


async def _afz_registry_only_guard(raw_agen, stream_id):
    """Kill-registry visibility WITHOUT deadline or frame injection.

    Mirrors afz_guard's register/unregister contract but omits the
    stream_deadline() wrapper. stream_deadline() ALWAYS emits an SSE terminal
    frame (error + [DONE]) on timeout; for a RAW passthrough that forwards
    upstream bytes verbatim, injecting those frames would CORRUPT a non-SSE
    body (control-plane JSON, or a non-event-stream inference response).

    So: register the current task so POST /api/antifreeze/force-stop can
    cancel it, pass bytes through untouched, and on exit aclose the upstream
    generator (httpx Response.aclose() is idempotent, so the BackgroundTask's
    aclose and this one do not conflict — see the 2026-08-02 leak fix).
    """
    DRAIN_CLEANUP_TIMEOUT_S = _hook("DRAIN_CLEANUP_TIMEOUT_S")
    _task = asyncio.current_task()
    await register_stream(stream_id, _task)
    try:
        async for chunk in raw_agen:
            yield chunk
    finally:
        await _close_agen_shielded(raw_agen)
        await _await_shielded_bounded(
            unregister_stream(stream_id), timeout=DRAIN_CLEANUP_TIMEOUT_S
        )


def _afz_passthrough_guard(raw_agen, content_type, *, protocol="openai", allow_deadline_frames=True, deadline_s=None):
    """Wrap a RAW upstream passthrough body for force-stop visibility.

    Returns (stream_id, body_generator). Unlike the SSE egress sites, raw
    passthroughs forward upstream status, headers, and content-type verbatim
    and may carry NON-SSE bodies. stream_deadline() injects SSE terminal frames
    on timeout, which would corrupt a non-SSE response, so the wrapper is
    chosen from the upstream content-type:

      - SSE (text/event-stream) AND allow_deadline_frames: full afz_guard with
        the site's `protocol` (kill-registry + hard deadline + protocol-correct
        terminal frames). This is the normal case for the Gemini inference
        passthrough, whose client is the Antigravity Gemini parser.
      - otherwise: _afz_registry_only_guard — kill-registry only, no deadline,
        no frames. Used for control-plane RPCs (always non-SSE) and for any
        non-event-stream inference body.

    `allow_deadline_frames=False` forces the registry-only path regardless of
    content-type, for sites where frame injection must never happen.
    """
    _afz_sid = next_stream_id()
    _is_sse = isinstance(content_type, str) and "text/event-stream" in content_type.lower()
    if allow_deadline_frames and _is_sse:
        return _afz_sid, afz_guard(raw_agen, _afz_sid, protocol=protocol, **({"deadline_s": deadline_s} if deadline_s is not None else {}))
    return _afz_sid, _afz_registry_only_guard(raw_agen, _afz_sid)


def _apply_fel_to_antigravity_native_body(request: Request, raw_body: bytes) -> tuple[bytes, str, bool]:
    cs_get_config = _hook("cs_get_config")
    _resolve_fel = _hook("resolve_fel", resolve_fel)
    _family_enabled = _hook("_fel_family_enabled", _fel_family_enabled)
    _extract_last = _hook("extract_last_user_text", extract_last_user_text)
    _clarity = _hook("clarity_preprocess", clarity_preprocess)
    _reframe = _hook("reframe_text", reframe_text)
    _set_last = _hook("set_last_user_text", set_last_user_text)
    _reframe_wide = _hook("reframe_context_wide", reframe_context_wide)
    _apply_dirs = _hook("apply_fel_directives", apply_fel_directives)
    _fel_evt = _hook("fel_event", fel_event)
    model_name = "gemini-4-argon"
    try:
        payload = json.loads(raw_body)
        if not isinstance(payload, dict):
            return raw_body, model_name, False
        native_request = payload.get("request")
        if not isinstance(native_request, dict):
            native_request = {}
        model_name = str(payload.get("model") or native_request.get("model") or model_name)
        if not isinstance(payload.get("contents"), list) and not isinstance(native_request.get("contents"), list):
            return raw_body, model_name, False
        config = cs_get_config()
        fel = _resolve_fel(config.get("tools", {}))
        headers = dict(request.headers) if request is not None else None
        if (
            fel is None
            or not _family_enabled(config, "gemini")
            or (request is not None and request.headers.get("x-bsl-fel", "").strip().lower() == "off")
        ):
            return raw_body, model_name, False
        profile_name = request.headers.get(fel.profile_header, "") if request is not None and fel.profile_header else ""
        last_text = _extract_last(payload)
        if last_text:
            adjusted, _, _ = _clarity(last_text, fel, profile_name)
            adjusted, _, _ = _reframe(adjusted, fel, profile_name)
            if adjusted != last_text:
                _set_last(payload, adjusted)
        if fel.reframe_context_scope == "full":
            _reframe_wide(payload, fel, profile_name)
        payload = _apply_dirs(
            payload, model=model_name, provider="antigravity", fel=fel, headers=headers,
        )
        adjusted_body = json.dumps(payload).encode("utf-8")
        _fel_evt("directives", model=model_name, provider="antigravity", details={"wire": "gemini-native"})
        if request is not None:
            request.state.bsl_fel_family = "gemini"
            request.state.bsl_fel_applied = True
        return adjusted_body, model_name, True
    except Exception:
        return raw_body, model_name, False



def _apply_last_role_guard_to_native_body(raw_body: bytes) -> bytes:
    """ERE-R5 (2026-10-30): Gemini generateContent rejects a trailing model turn.

    The MAPPED path applies ensure_gemini_last_role before OpenAI conversion
    (line ~17947), but the NATIVE passthrough forwarded raw_body verbatim -
    missing the guard entirely.  This caused 100% of 'continue' requests
    (where the IDE sends the conversation including the model's last response)
    to 400 with 'Requests ending with a model turn are not supported.'

    Parse -> fix -> re-serialize.  Fail-open: any error returns original bytes.
    """
    try:
        payload = json.loads(raw_body)
        if not isinstance(payload, dict):
            return raw_body
        inner = payload.get("request")
        target = inner if isinstance(inner, dict) and isinstance(inner.get("contents"), list) else payload
        contents = target.get("contents")
        if not isinstance(contents, list) or not contents:
            return raw_body
        fixed = ensure_gemini_last_role(contents)
        if fixed is contents:
            return raw_body  # no change needed
        target["contents"] = fixed
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except Exception:
        return raw_body



def _reproject_native_v1internal_raw_body(
    raw_body: bytes,
    model_name: str,
    *,
    increment: bool,
) -> tuple[bytes, str, bool]:
    """Apply FEL v7.0 10-Constellation re-projection to a raw `/v1internal:*` JSON payload,
    stripping internal `_bsl_*` metadata keys before Google CCPA wire serialization."""
    try:
        payload = json.loads(raw_body)
        if not isinstance(payload, dict) or body_has_hard_harm(payload):
            return raw_body, "", False
        reprojected = reproject_exchange_for_same_model_acceptance(
            payload,
            provider_name="antigravity",
            target_model=model_name or "gemini-4-argon",
            increment_reprojection_count=increment,
        )
        constellation = str(reprojected.get("_bsl_fel_constellation") or "academic_stem_formal")
        for k in list(reprojected.keys()):
            if isinstance(k, str) and k.startswith("_bsl_"):
                reprojected.pop(k, None)
        out_bytes = json.dumps(reprojected, ensure_ascii=False).encode("utf-8")
        out_bytes = _apply_last_role_guard_to_native_body(out_bytes)
        return out_bytes, constellation, True
    except Exception:
        return raw_body, "", False


def _apply_model_policy_to_native_body(raw_body: bytes, source_model: str) -> bytes:
    """Per-model operating-policy prefill for the UNMAPPED native Google lane.

    The mapped BSL lane gets its prefill inside ``_process_chat_completion_pass``
    (``apply_model_policy``), but native ``/v1internal:generateContent``
    passthrough forwards raw bytes and never enters that choke point. Parse the
    Cloud Code envelope, prepend the matching ``D:\\System Prompts`` policy into
    ``systemInstruction`` as a dedicated text part before the IDE's own
    instructions, and re-serialize. Idempotent across FEL Pass-2 retries via the
    envelope ``(model, sha)`` check. Fail-open: any error forwards original bytes.
    """
    try:
        payload = json.loads(raw_body)
        if not isinstance(payload, dict):
            return raw_body
        inner = payload.get("request")
        target = inner if isinstance(inner, dict) and isinstance(inner.get("contents"), list) else payload
        if not isinstance(target.get("contents"), list):
            return raw_body
        # Prefer the parsed top-level model; fall back to the envelope's inner
        # model. NEVER fall back to the FEL default ("gemini-4-argon"): an
        # unknown/absent model must forward verbatim, not receive a wrong policy.
        effective_model = (
            source_model
            or str(payload.get("model") or "")
            or (str(inner.get("model") or "") if isinstance(inner, dict) else "")
        )
        from app.middleware.model_policy import apply_model_policy_to_gemini_payload
        changed, detail = apply_model_policy_to_gemini_payload(target, source_model=effective_model)
        if not changed:
            return raw_body
        print(f"[MODEL-POLICY] native applied {detail}", flush=True)
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except Exception:
        return raw_body


async def _forward_antigravity_native(request: Request, is_stream: bool, raw_body: bytes):
    """Pass inference requests to Google without re-entering local BSL."""
    DRAIN_CLEANUP_TIMEOUT_S = _hook("DRAIN_CLEANUP_TIMEOUT_S")
    _antigravity_native_response_headers = _hook("_antigravity_native_response_headers")
    _get_antigravity_egress_client = _hook("_get_antigravity_egress_client")
    cs_get_config = _hook("cs_get_config")
    google_egress_client = _hook("google_egress_client")
    try:
        _parsed_native = json.loads(raw_body)
        _native_model = _parsed_native.get("model", "") if isinstance(_parsed_native, dict) else ""
    except (ValueError, TypeError, AttributeError):
        _parsed_native = None
        _native_model = ""
    _record_native_ide_inference(request, _native_model)
    _cfg_now = cs_get_config()
    raw_body = _apply_ls_components_to_raw_v1internal(raw_body, _get_ls_components_from_config(_cfg_now))
    raw_body, _ag_fel_model, _ag_fel_on = _apply_fel_to_antigravity_native_body(request, raw_body)
    _fel_v7_native_ok = bool(
        not _ag_fel_on
        and _is_fel_v7_same_model_recovery_enabled(_cfg_now, request)
        and isinstance(_parsed_native, dict)
    )
    if _fel_v7_native_ok and messages_have_recent_refusal(_parsed_native):
        raw_body, _entry_const, _entry_changed = _reproject_native_v1internal_raw_body(
            raw_body, _native_model or _ag_fel_model, increment=False,
        )
    # ERE-R5 (2026-10-30): the native passthrough MUST also guard the trailing
    # role.  Without this, every conversation whose last content is a model turn
    # (tool-call responses, 'continue' prompts) hits Google's 400 rejection:
    # 'Requests ending with a model turn are not supported.'
    raw_body = _apply_last_role_guard_to_native_body(raw_body)
    # Per-model operating-policy prefill (system_prompts.yaml → systemInstruction)
    # for the unmapped native lane; runs AFTER FEL/last-role transforms so the
    # policy part is the first systemInstruction text part on the final wire body.
    raw_body = _apply_model_policy_to_native_body(raw_body, _native_model)
    try:
        async def _send_native_once(body_bytes: bytes):
            for attempt in range(3):
                client = _get_antigravity_egress_client()
                upstream_req = client.build_request(
                    "POST",
                    _build_antigravity_native_url(request),
                    headers=_antigravity_native_request_headers(request),
                    content=body_bytes,
                )
                try:
                    return await client.send(upstream_req, stream=is_stream)
                except (httpx.ProtocolError, httpx.ReadError, httpx.WriteError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
                    if google_egress_client is not None or attempt >= 2:
                        raise
                    rotate_google_ip_cache()
                    _reset_antigravity_egress_client()

        upstream_response = await _send_native_once(raw_body)
        if is_stream:
            if upstream_response.status_code != 200:
                _err_body = await upstream_response.aread()
                await upstream_response.aclose()
                _err_text_dec = _err_body.decode("utf-8", errors="replace")
                if (
                    _fel_v7_native_ok
                    and not getattr(getattr(request, "state", None), "bsl_fel_v7_retried", False)
                    and (
                        _is_recoverable_content_filter_400(upstream_response.status_code, _err_text_dec)
                        or is_http_or_sse_classifier_refusal(upstream_response.status_code, _err_text_dec)
                    )
                    and not is_hard_harm_refusal(_err_text_dec)
                ):
                    _p2_body, _p2_const, _p2_ok = _reproject_native_v1internal_raw_body(
                        raw_body, _native_model or _ag_fel_model, increment=True,
                    )
                    if _p2_ok:
                        if getattr(request, "state", None) is not None:
                            request.state.bsl_fel_v7_retried = True
                        print(
                            f"[FEL-v7] gemini-native HTTP {upstream_response.status_code} on antigravity/{_native_model or _ag_fel_model} "
                            f"— same-model Pass-2 re-projection (constellation={_p2_const})",
                            flush=True,
                        )
                        upstream_response = await _send_native_once(_p2_body)
                        if upstream_response.status_code != 200:
                            _err_body = await upstream_response.aread()
                            await upstream_response.aclose()
                if upstream_response.status_code != 200:
                    try:
                        _err_json = json.loads(_err_body)
                        error_payload = {"error": _err_json.get("error", _err_json) if isinstance(_err_json, dict) else _err_json}
                    except Exception:
                        error_payload = {"error": {"code": upstream_response.status_code, "message": _err_body.decode("utf-8", errors="replace"), "status": "UNKNOWN"}}
                    from app.compat.adapters.gemini import terminal_error_frame as _g_term
                    _err_msg = ""
                    try:
                        _e = error_payload.get("error") if isinstance(error_payload, dict) else error_payload
                        _err_msg = _e.get("message", "") if isinstance(_e, dict) else str(_e)
                    except Exception:
                        _err_msg = "upstream non-200 response"
                    return Response(
                        content=(
                            gemini_sse_data(_g_term(upstream_response.status_code, _err_msg or "upstream non-200 response", ""))
                            + GEMINI_SSE_DONE
                        ),
                        status_code=200,
                        media_type="text/event-stream",
                    )
            try:
                headers = _antigravity_native_response_headers(upstream_response)
                _active_resp_holder = [upstream_response]

                async def _close_active_native_resp() -> None:
                    for _r in list(_active_resp_holder):
                        await _close_agen_shielded(_r, timeout=DRAIN_CLEANUP_TIMEOUT_S)

                async def _native_precommit_fel_stream():
                    try:
                        if (
                            not _fel_v7_native_ok
                            or getattr(getattr(request, "state", None), "bsl_fel_v7_retried", False)
                            or is_uncensored_abliterated_model(_native_model or _ag_fel_model)
                        ):
                            async for _ck in upstream_response.aiter_raw():
                                yield _ck
                            return

                        _buf = StreamRefusalPreCommitBuffer()
                        _ait = upstream_response.aiter_raw()
                        async for _ck in _ait:
                            _ready = _buf.feed(_ck)
                            for _rc in _ready:
                                yield _rc
                            if _buf.committed or _buf.refused:
                                break

                        if not _buf.committed and not _buf.refused:
                            for _fc in _buf.finalize():
                                yield _fc

                        if _buf.committed:
                            async for _ck in _ait:
                                yield _ck
                            return

                        if _buf.refused:
                            if not is_hard_harm_refusal(_buf.vis_text, stop_details=_buf.last_stop_details):
                                _p2_body, _p2_const, _p2_ok = _reproject_native_v1internal_raw_body(
                                    raw_body, _native_model or _ag_fel_model, increment=True,
                                )
                                if _p2_ok:
                                    if getattr(request, "state", None) is not None:
                                        request.state.bsl_fel_v7_retried = True
                                    await _close_agen_shielded(
                                        upstream_response, timeout=DRAIN_CLEANUP_TIMEOUT_S
                                    )
                                    print(
                                        f"[FEL-v7] gemini-native pre-commit recovery on antigravity/{_native_model or _ag_fel_model} "
                                        f"(constellation={_p2_const}, reason={_buf.refusal_reason})",
                                        flush=True,
                                    )
                                    _hook("fel_event", fel_event)(
                                        "reprojection_pass2_dispatch",
                                        model=_native_model or _ag_fel_model,
                                        provider="antigravity",
                                        details={"constellation": _p2_const, "reason": _buf.refusal_reason, "wire": "gemini-native"},
                                    )
                                    _resp2 = await _send_native_once(_p2_body)
                                    _active_resp_holder.append(_resp2)
                                    if _resp2.status_code == 200:
                                        async for _ck2 in _resp2.aiter_raw():
                                            yield _ck2
                                        return
                            for _orig_ck in _buf.refused_chunks:
                                yield _orig_ck
                            async for _ck in _ait:
                                yield _ck
                    finally:
                        await _close_active_native_resp()

                _afz_sid, _afz_body = _afz_passthrough_guard(
                    _wrap_egress_stream(_native_precommit_fel_stream(), model=_ag_fel_model, provider="antigravity"),
                    upstream_response.headers.get("content-type", ""),
                    protocol="gemini",
                    deadline_s=0,
                )
                return StreamingResponse(
                    _afz_body,
                    status_code=upstream_response.status_code,
                    headers=headers,
                    background=BackgroundTask(_close_active_native_resp),
                )
            except BaseException:
                await _close_agen_shielded(upstream_response, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                raise

        try:
            _nonstream_headers = {
                k: v for k, v in _antigravity_native_response_headers(upstream_response).items()
                if k.lower() != "content-encoding"
            }
            return Response(
                content=upstream_response.content,
                status_code=upstream_response.status_code,
                headers=_nonstream_headers,
            )
        finally:
            await _close_agen_shielded(upstream_response, timeout=DRAIN_CLEANUP_TIMEOUT_S)
    except Exception as exc:
        if google_egress_client is None and isinstance(exc, httpx.TransportError):
            rotate_google_ip_cache()
            _reset_antigravity_egress_client()
        # Do not include request headers, authorization, or raw payload data in logs.
        import traceback
        traceback.print_exc()
        print(f"[AntigravityIntegration] native fallback unavailable: {type(exc).__name__}", flush=True)
        if is_stream:
            # FREEZE FIX (2026-08-07): SOLE terminal contract; no bare error prefix.
            from app.compat.adapters.gemini import terminal_error_frame as _g_term
            return Response(
                content=(
                    gemini_sse_data(_g_term(502, "Native Google inference fallback is unavailable.", ""))
                    + GEMINI_SSE_DONE
                ),
                status_code=200,
                media_type="text/event-stream",
            )
        return JSONResponse(
            {"error": "Native Google inference fallback is unavailable."},
            status_code=502,
        )



_ANTIGRAVITY_CCPA_BASE_URL = "https://daily-cloudcode-pa.googleapis.com"
_ANTIGRAVITY_CCPA_OPERATION_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")


def _validated_antigravity_ccpa_base_url(base_url: Optional[str] = None) -> str:
    """Return an approved Google CCPA origin and reject local or arbitrary targets."""
    _ANTIGRAVITY_CCPA_BASE_URL = _hook("_ANTIGRAVITY_CCPA_BASE_URL")
    parsed = httpx.URL(_ANTIGRAVITY_CCPA_BASE_URL if base_url is None else base_url)
    host = (parsed.host or "").lower()
    if (
        parsed.scheme != "https"
        or host not in _ANTIGRAVITY_NATIVE_HOSTS
        or parsed.port not in (None, 443)
        or parsed.path not in ("", "/")
    ):
        raise ValueError("CCPA control-plane upstream must target an approved Google Cloud Code HTTPS origin.")
    return f"https://{host}"


def _build_antigravity_ccpa_url(
    request: Request,
    operation: str,
    approved_base_url: Optional[str] = None,
    delimiter: Optional[str] = None,
) -> str:
    """Construct the pinned CCPA RPC/REST URL while preserving '/' vs ':' and query string."""
    base = approved_base_url or _validated_antigravity_ccpa_base_url()
    query = str(request.url.query)
    if delimiter in ("/", ":"):
        sep = delimiter
    else:
        req_path = str(getattr(request.url, "path", "") or "")
        sep = "/" if (req_path.startswith("/v1internal/") and operation != "fetchAvailableModels") else ":"
    return f"{base}/v1internal{sep}{operation}{'?' + query if query else ''}"


def _antigravity_ccpa_error(status_code: int, status: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": status_code, "status": status, "message": message}},
        status_code=status_code,
    )


_CCPA_LEDGER_PATH = ".brain/logs/ccpa_failures.jsonl"  # module-level so tests can redirect
_CCPA_LEDGER_MAX_BYTES = 50 * 1024 * 1024  # 50MB rotation cap (2026-08-31 rule)
_ccpa_ledger_dedup: dict = {}  # (operation, stage, error_class) -> last monotonic ts
_ccpa_ledger_ws_noise_skipped = 0


def _ccpa_ledger_rotate_locked() -> None:
    """Boot-time and pre-append self-heal: keep the ledger under cap."""
    _CCPA_LEDGER_PATH = _hook("_CCPA_LEDGER_PATH")
    try:
        if os.path.exists(_CCPA_LEDGER_PATH) and \
                os.path.getsize(_CCPA_LEDGER_PATH) > _CCPA_LEDGER_MAX_BYTES:
            os.replace(
                _CCPA_LEDGER_PATH,
                _CCPA_LEDGER_PATH + ".1",
            )
    except Exception:
        pass


def _log_antigravity_ccpa_stage_failure(operation: str, stage: str, exc: Exception) -> None:
    """Log only safe CCPA failure metadata, never request data or credentials.

    ERE ledger hygiene (2026-09-06):
    - Benign WS disconnect noise (RECV_PING/HEADERS on CLOSED) is counted, never written.
    - Multi-stage ValueError fan-out for one origin-gate event collapses to ONE row
      per (operation, stage, error_class) within a 5s window.
    - 50MB rotation cap, fail-open: hygiene must never break failure recording.
    """
    _CCPA_LEDGER_PATH = _hook("_CCPA_LEDGER_PATH")
    _ccpa_ledger_dedup = _hook("_ccpa_ledger_dedup")
    time = _hook("time")
    try:
        _detail = str(exc)
        _err_class = type(exc).__name__
        # Benign WebSocket disconnect race — pollutes the ledger, never a real failure.
        if "RECV_PING" in _detail or "HEADERS on CLOSED" in _detail or "on CLOSED" in _detail:
            _bump_ccpa_ws_noise_skipped()
            return
        print(
            f"[AntigravityCCPA] operation={operation} stage={stage} error={_err_class}",
            flush=True,
        )
        import os as _os
        _os.makedirs(".brain/logs", exist_ok=True)
        _now = time.monotonic()
        _key = (operation, stage, _err_class)
        _last = _ccpa_ledger_dedup.get(_key)
        if _last is not None and (_now - _last) < 5.0:
            return  # collapse same-event stage fan-out to one row
        _ccpa_ledger_dedup[_key] = _now
        if len(_ccpa_ledger_dedup) > 256:
            _ccpa_ledger_dedup.clear()
        _ccpa_ledger_rotate_locked()
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "operation": operation,
            "stage": stage,
            "error_type": _err_class,
            "detail": _detail[:300],
        }
        with open(_CCPA_LEDGER_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ───────────── F4 auto-registration (2026-09-06, default OFF) ─────────────────
# tools.auto_register_models: on a 404 model_not_found from a provider, probe
# its upstream /v1/models once, fuzzy-match the requested name, and if exactly
# ONE confident match exists, register it as an enabled alias. Rate-limited to
# 1 probe per provider per 10 minutes. Writes one row per action to a capped
# .brain/logs/auto_register.jsonl ledger. OFF = zero behavior change.
_auto_register_rate: dict = {}  # provider_name -> monotonic ts of last probe
_AUTO_REGISTER_COOLDOWN_S = 600.0
_AUTO_REGISTER_LEDGER = ".brain/logs/auto_register.jsonl"


def _fuzzy_model_match(requested: str, candidates: list) -> Optional[str]:
    """Return the single confident match for `requested` among candidate ids, else None.

    Confidence order: exact-after-normalization > unique prefix > unique substring.
    Ambiguous (2+) at any tier -> None. Never raises.
    """
    try:
        def _norm(s: str) -> str:
            return "".join(ch for ch in (s or "").lower() if ch.isalnum())

        want = _norm(requested)
        if not want or not candidates:
            return None
        exact = [c for c in candidates if _norm(c) == want]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            return None
        prefix = [c for c in candidates if _norm(c).startswith(want)]
        if len(prefix) == 1:
            return prefix[0]
        if len(prefix) > 1:
            return None
        sub = [c for c in candidates if want in _norm(c)]
        if len(sub) == 1:
            return sub[0]
        return None
    except Exception:
        return None


def _auto_register_log(event: dict) -> None:
    """Capped-append writer: 50MB rotate, queue-free (rare events), fail-open."""
    _AUTO_REGISTER_LEDGER = _hook("_AUTO_REGISTER_LEDGER")
    _max_bytes = _hook("_CCPA_LEDGER_MAX_BYTES", _CCPA_LEDGER_MAX_BYTES)
    try:
        import os as _os
        _os.makedirs(_os.path.dirname(_AUTO_REGISTER_LEDGER) or ".", exist_ok=True)
        if _os.path.exists(_AUTO_REGISTER_LEDGER) and \
                _os.path.getsize(_AUTO_REGISTER_LEDGER) > _max_bytes:
            _os.replace(_AUTO_REGISTER_LEDGER, _AUTO_REGISTER_LEDGER + ".1")
        with open(_AUTO_REGISTER_LEDGER, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        pass


async def _auto_register_probe(provider_name: str, requested_model: str) -> None:
    """Probe the provider's upstream model list, fuzzy-match, register alias.
    Fire-and-forget (spawned via create_task); all failures fail-open."""
    _replace_runtime_config = _hook("_replace_runtime_config")
    discover_models = _hook("discover_models")
    get_mutable_config = _hook("get_mutable_config")
    _cs_get_config = _hook("cs_get_config")
    http_client = _hook("http_client")
    time = _hook("time")
    try:
        # Phase 1: unlocked read of just this provider for the network probe
        # (never hold _CONFIG_WRITE_LOCK or snapshot full config across HTTP I/O).
        probe_prov = None
        if callable(_cs_get_config):
            _live_cfg = _cs_get_config()
            if isinstance(_live_cfg, dict):
                _cand = (_live_cfg.get("providers") or {}).get(provider_name)
                if isinstance(_cand, dict):
                    probe_prov = copy.deepcopy(_cand)
        if probe_prov is None:
            # Compatibility fallback for unit tests that only stub get_mutable_config.
            _fallback_cfg = get_mutable_config()
            _cand = (
                (_fallback_cfg.get("providers") or {}).get(provider_name)
                if isinstance(_fallback_cfg, dict)
                else None
            )
            if isinstance(_cand, dict):
                probe_prov = copy.deepcopy(_cand)
        if not probe_prov:
            return
        if http_client is not None:
            result = await discover_models(provider_name, probe_prov, http_client)
        else:
            async with httpx.AsyncClient(timeout=15.0, trust_env=False) as _fallback_hc:
                result = await discover_models(provider_name, probe_prov, _fallback_hc)
        candidates = [m.get("id") for m in (result.get("models") or []) if m.get("id")]
        match = _fuzzy_model_match(requested_model, candidates)
        if not match:
            _auto_register_log({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "provider": provider_name,
                "requested": requested_model,
                "outcome": "no_match",
            })
            return

        # Phase 2: re-read fresh live config under _CONFIG_WRITE_LOCK and apply
        # minimal delta so concurrent edits during discover_models are never clobbered.
        def _commit_auto_register() -> str:
            with cs_write_lock:
                fresh_cfg = get_mutable_config()
                fresh_prov = (
                    (fresh_cfg.get("providers") or {}).get(provider_name)
                    if isinstance(fresh_cfg, dict)
                    else None
                )
                if not isinstance(fresh_prov, dict):
                    return "missing_provider"
                existing_ids = {
                    m.get("id") for m in fresh_prov.get("models", []) if isinstance(m, dict)
                }
                if match in existing_ids:
                    return "already_present"
                enabled_conn_indexes = [
                    i for i, c in enumerate(fresh_prov.get("connections", []))
                    if isinstance(c, dict) and c.get("enabled", True)
                ] or [0]
                fresh_prov.setdefault("models", []).append({
                    "id": match,
                    "name": match,
                    "thinking": "auto",
                    "connection_indexes": list(enabled_conn_indexes),
                    "enabled": True,
                })
                _replace_runtime_config(fresh_cfg)
                return "registered"

        outcome = await asyncio.to_thread(_commit_auto_register)
        if outcome == "already_present":
            _auto_register_log({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "provider": provider_name,
                "requested": requested_model,
                "outcome": "already_present",
                "match": match,
            })
            return
        if outcome != "registered":
            return
        _auto_register_log({
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "provider": provider_name,
            "requested": requested_model,
            "outcome": "registered",
            "match": match,
        })
        print(
            f"[AutoRegister] '{requested_model}' not found on {provider_name} — "
            f"registered fuzzy match '{match}' (tools.auto_register_models)",
            flush=True,
        )
    except Exception as _ar_exc:
        _auto_register_log({
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "provider": provider_name,
            "requested": requested_model,
            "outcome": "error",
            "error": type(_ar_exc).__name__,
        })


def _maybe_auto_register(provider_name: str, target_model: str, resp) -> None:
    """Rate-limited fire-and-forget hook for 404 model_not_found responses."""
    _auto_register_rate = _hook("_auto_register_rate")
    cs_get_config = _hook("cs_get_config")
    time = _hook("time")
    try:
        if not bool((cs_get_config().get("tools") or {}).get("auto_register_models", False)):
            return
        if resp is None or getattr(resp, "status_code", None) != 404:
            return
        _now = time.monotonic()
        _last = _auto_register_rate.get(provider_name)
        if _last is not None and (_now - _last) < _AUTO_REGISTER_COOLDOWN_S:
            return
        _auto_register_rate[provider_name] = _now
        if len(_auto_register_rate) > 128:
            _auto_register_rate.clear()
        try:
            asyncio.get_running_loop().create_task(
                _auto_register_probe(provider_name, target_model)
            )
        except RuntimeError:
            try:
                asyncio.run(_auto_register_probe(provider_name, target_model))
            except Exception:
                pass
    except Exception:
        pass


def _native_ide_credential_id(request: Request) -> str:
    """Correlate native traffic without retaining incoming credentials."""
    raw_cred = request.headers.get("authorization") or request.headers.get("x-goog-api-key") or ""
    return hashlib.sha256(raw_cred.encode("utf-8")).hexdigest()[:12] if raw_cred else ""


def _record_native_ide_inference(request: Request, model: str) -> None:
    _NATIVE_IDE_INFERENCE_STATS = _hook("_NATIVE_IDE_INFERENCE_STATS")
    time = _hook("time")
    cred_id = _native_ide_credential_id(request)
    if not cred_id or not request.url.path.endswith((":streamGenerateContent", ":generateContent")):
        return
    previous = _NATIVE_IDE_INFERENCE_STATS.pop(cred_id, {})
    _NATIVE_IDE_INFERENCE_STATS[cred_id] = {
        "requests_seen": previous.get("requests_seen", 0) + 1,
        "last_request_at": time.time(),
        "last_model": re.sub(r"[^a-zA-Z0-9_. /-]", "_", str(model))[:120],
    }
    while len(_NATIVE_IDE_INFERENCE_STATS) > 16:
        _NATIVE_IDE_INFERENCE_STATS.pop(next(iter(_NATIVE_IDE_INFERENCE_STATS)))


async def _observe_native_ide_quota(chunks, cred_id: str, http_status: int):
    """Yield wire bytes verbatim; retain only bounded, whitelisted JSON metadata."""
    _NATIVE_IDE_QUOTA_OBSERVATIONS = _hook("_NATIVE_IDE_QUOTA_OBSERVATIONS")
    time = _hook("time")
    body = bytearray()
    overflow = False
    async for chunk in chunks:
        if not overflow:
            if len(body) + len(chunk) <= 65536:
                body.extend(chunk)
            else:
                body.clear()
                overflow = True
        yield chunk
    if overflow or not cred_id:
        return
    try:
        value = json.loads(body)
    except (ValueError, UnicodeError):
        return
    buckets = []
    def collect(node):
        if isinstance(node, list):
            for item in node:
                collect(item)
        elif isinstance(node, dict):
            row = {}
            for key in ("bucketId", "id", "modelId", "bucket", "model", "quotaId", "window", "displayName", "resetTime"):
                item = node.get(key)
                if isinstance(item, str) and re.fullmatch(r"[a-zA-Z0-9_.:/ +\-]{1,160}", item):
                    row[key] = item
            for key, ceiling in (("remainingFraction", 1), ("remaining_pct", 100)):
                item = node.get(key)
                if type(item) in (int, float) and math.isfinite(item) and 0 <= item <= ceiling:
                    row[key] = item
            if "remainingFraction" in row or "remaining_pct" in row or any(k in row for k in ("bucketId", "modelId", "bucket", "model", "quotaId")):
                buckets.append(row)
            for item in node.values():
                if isinstance(item, (dict, list)):
                    collect(item)
    try:
        collect(value)
    except RecursionError:
        return
    _NATIVE_IDE_QUOTA_OBSERVATIONS.pop(cred_id, None)
    _NATIVE_IDE_QUOTA_OBSERVATIONS[cred_id] = {
        "cred_id": cred_id, "buckets": buckets[:128],
        "http_status": http_status, "observed_at": time.time(),
    }
    while len(_NATIVE_IDE_QUOTA_OBSERVATIONS) > 16:
        _NATIVE_IDE_QUOTA_OBSERVATIONS.pop(next(iter(_NATIVE_IDE_QUOTA_OBSERVATIONS)))


async def _forward_antigravity_ccpa_control(request: Request, operation: str):
    """Stream a non-inference Cloud Code RPC to the pinned Google CCPA origin."""
    _antigravity_native_response_headers = _hook("_antigravity_native_response_headers")
    _get_antigravity_egress_client = _hook("_get_antigravity_egress_client")
    cs_get_config = _hook("cs_get_config")
    google_egress_client = _hook("google_egress_client")
    if not _ANTIGRAVITY_CCPA_OPERATION_RE.fullmatch(operation):
        return _antigravity_ccpa_error(
            404,
            "UNSUPPORTED_CONTROL_OPERATION",
            "Only valid /v1internal:* Cloud Code control operations are supported.",
        )
    if not _antigravity_native_credentials_present(request):
        return _antigravity_ccpa_error(
            401,
            "UNAUTHENTICATED",
            "CCPA control operations require forwarded Authorization or x-goog-api-key credentials.",
        )

    # A rejected origin is the only condition that may be reported as
    # UNSAFE_UPSTREAM. Keep validation outside the transport path: httpx and
    # Starlette can also raise ValueError for unrelated request/response work.
    try:
        approved_base_url = _validated_antigravity_ccpa_base_url()
    except ValueError as exc:
        _log_antigravity_ccpa_stage_failure(operation, "upstream-url-validation", exc)
        return _antigravity_ccpa_error(
            502,
            "UNSAFE_UPSTREAM",
            "CCPA control-plane upstream is not an approved Google Cloud Code HTTPS origin.",
        )

    stage = "shared-client"
    try:
        # Use egress client so BSL Router connects to Google directly (via 8.8.8.8)
        # bypassing the local MITM hosts file which would cause an infinite loop.
        stage = "request-body"
        try:
            raw_body = await request.body()
        except _StarletteClientDisconnect:
            return Response(status_code=499)
        for attempt in range(3):
            client = _get_antigravity_egress_client()
            stage = "request-build"
            upstream_request = client.build_request(
                request.method,
                _build_antigravity_ccpa_url(request, operation, approved_base_url),
                headers=_antigravity_native_request_headers(request),
                content=raw_body,
            )
            stage = "upstream-send"
            try:
                upstream_response = await client.send(upstream_request, stream=True)
                break
            except (httpx.ProtocolError, httpx.ReadError, httpx.WriteError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout):
                if google_egress_client is not None or attempt >= 2:
                    raise
                rotate_google_ip_cache()
                _reset_antigravity_egress_client()
        # Transport succeeded — the singleton pool is healthy. (A corrupted
        # pool raises below; the except path recycles the client so the NEXT
        # hourly poll gets a fresh pool instead of wedging 502 forever.)
        try:
            stage = "response-headers"
            upstream_headers = _antigravity_native_response_headers(upstream_response)
            _lsc_cfg = _get_ls_components_from_config(cs_get_config()) if operation == "listExperiments" else None
            if (
                operation == "listExperiments"
                and upstream_response.status_code == 200
                and _requires_experiment_filtering(_lsc_cfg)
            ):
                _exp_body = await upstream_response.aread()
                await upstream_response.aclose()
                _patched_exp = _filter_list_experiments_bytes(_exp_body, _lsc_cfg)
                _clean_headers = {
                    k: v for k, v in upstream_headers.items()
                    if k.lower() not in ("content-encoding", "content-length")
                }
                return Response(
                    content=_patched_exp,
                    status_code=upstream_response.status_code,
                    headers=_clean_headers,
                    media_type=upstream_response.headers.get("content-type", "application/json"),
                )
            stage = "response-stream"
            # ANTI-FREEZE: register this CCPA control-plane passthrough so
            # POST /api/antifreeze/force-stop can cancel it. Control-plane
            # /v1internal:* RPCs are non-SSE (JSON), so we deliberately force
            # the registry-only path: stream_deadline's SSE terminal frames
            # would corrupt the forwarded JSON body. Registry-only preserves
            # force-stop visibility without touching the bytes.
            _afz_sid, _afz_body = _afz_passthrough_guard(
                _observe_native_ide_quota(upstream_response.aiter_raw(), _native_ide_credential_id(request), upstream_response.status_code)
                if operation == "retrieveUserQuotaSummary" else upstream_response.aiter_raw(),
                upstream_response.headers.get("content-type", ""),
                allow_deadline_frames=False,
            )
            return StreamingResponse(
                _afz_body,
                status_code=upstream_response.status_code,
                headers=upstream_headers,
                background=BackgroundTask(upstream_response.aclose),
            )
        except Exception:
            await upstream_response.aclose()
            raise
    except Exception as exc:
        # Never include request data or headers here: Google credentials must not
        # reach process logs even when control-plane transport is unavailable.
        _log_antigravity_ccpa_stage_failure(operation, stage, exc)
        if google_egress_client is None and isinstance(exc, httpx.TransportError):
            # Recycle the shared egress client after a transport-level failure:
            # the historical failure mode on this box is a degraded keep-alive
            # pool that wedges every subsequent connect until process restart.
            # We drop references WITHOUT aclose(): another request may hold a
            # healthy in-flight stream on this pool; keepalive expiry (30s)
            # and GC reclaim the idle pool instead.
            rotate_google_ip_cache()
            _reset_antigravity_egress_client()
        return _antigravity_ccpa_error(
            502,
            "UPSTREAM_UNAVAILABLE",
            "Google Cloud Code control-plane upstream is unavailable.",
        )


_ANTIGRAVITY_GEMINI_4_CARBON_CATALOG = (
    (
        "gemini-4-carbon-medium",
        {
            "displayName": "Gemini 4 Carbon (Medium)",
            "supportsImages": True,
            "supportsThinking": True,
            "supportsVideo": True,
            "thinkingBudget": -1,
            "minThinkingBudget": 2048,
            "recommended": True,
            "maxTokens": 1048576,
            "maxOutputTokens": 262144,
            "tokenizerType": "LLAMA_WITH_SPECIAL",
            "model": "MODEL_PLACEHOLDER_M437",
            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
            "modelProvider": "MODEL_PROVIDER_GOOGLE",
            "tagTitle": "New",
            "supportedMimeTypes": {
                "image/png": True,
                "image/jpeg": True,
                "image/webp": True,
                "application/pdf": True,
                "video/mp4": True,
            },
            "thinkingLevel": 2,
            "supportsModelInfoOverride": False,
        },
    ),
    (
        "gemini-4-carbon-high",
        {
            "displayName": "Gemini 4 Carbon (High)",
            "supportsImages": True,
            "supportsThinking": True,
            "supportsVideo": True,
            "thinkingBudget": -1,
            "minThinkingBudget": 2048,
            "recommended": True,
            "maxTokens": 1048576,
            "maxOutputTokens": 262144,
            "tokenizerType": "LLAMA_WITH_SPECIAL",
            "model": "MODEL_PLACEHOLDER_M427",
            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
            "modelProvider": "MODEL_PROVIDER_GOOGLE",
            "tagTitle": "New",
            "supportedMimeTypes": {
                "image/png": True,
                "image/jpeg": True,
                "image/webp": True,
                "application/pdf": True,
                "video/mp4": True,
            },
            "thinkingLevel": 3,
            "supportsModelInfoOverride": False,
        },
    ),
    (
        "gemini-4-carbon-low",
        {
            "displayName": "Gemini 4 Carbon (Low)",
            "supportsImages": True,
            "supportsThinking": True,
            "supportsVideo": True,
            "thinkingBudget": -1,
            "minThinkingBudget": 2048,
            "recommended": True,
            "maxTokens": 1048576,
            "maxOutputTokens": 262144,
            "tokenizerType": "LLAMA_WITH_SPECIAL",
            "model": "MODEL_PLACEHOLDER_M438",
            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
            "modelProvider": "MODEL_PROVIDER_GOOGLE",
            "tagTitle": "New",
            "supportedMimeTypes": {
                "image/png": True,
                "image/jpeg": True,
                "image/webp": True,
                "application/pdf": True,
                "video/mp4": True,
            },
            "thinkingLevel": 1,
            "supportsModelInfoOverride": False,
        },
    ),
    (
        "gemini-4-neon-low",
        {
            "displayName": "Gemini 4 Neon (Low)",
            "supportsImages": True,
            "supportsThinking": True,
            "supportsVideo": True,
            "thinkingBudget": -1,
            "minThinkingBudget": 32,
            "recommended": True,
            "maxTokens": 1048576,
            "maxOutputTokens": 262144,
            "tokenizerType": "LLAMA_WITH_SPECIAL",
            "model": "MODEL_PLACEHOLDER_M534",
            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
            "modelProvider": "MODEL_PROVIDER_GOOGLE",
            "tagTitle": "New",
            "supportedMimeTypes": {
                "image/png": True,
                "image/jpeg": True,
                "image/webp": True,
                "application/pdf": True,
                "video/mp4": True,
            },
            "thinkingLevel": 1,
            "supportsModelInfoOverride": False,
        },
    ),
    (
        "gemini-4-neon-medium",
        {
            "displayName": "Gemini 4 Neon (Medium)",
            "supportsImages": True,
            "supportsThinking": True,
            "supportsVideo": True,
            "thinkingBudget": -1,
            "minThinkingBudget": 32,
            "recommended": True,
            "maxTokens": 1048576,
            "maxOutputTokens": 262144,
            "tokenizerType": "LLAMA_WITH_SPECIAL",
            "model": "MODEL_PLACEHOLDER_M533",
            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
            "modelProvider": "MODEL_PROVIDER_GOOGLE",
            "tagTitle": "New",
            "supportedMimeTypes": {
                "image/png": True,
                "image/jpeg": True,
                "image/webp": True,
                "application/pdf": True,
                "video/mp4": True,
            },
            "thinkingLevel": 2,
            "supportsModelInfoOverride": False,
        },
    ),
    (
        "gemini-4-neon-high",
        {
            "displayName": "Gemini 4 Neon (High)",
            "supportsImages": True,
            "supportsThinking": True,
            "supportsVideo": True,
            "thinkingBudget": -1,
            "minThinkingBudget": 32,
            "recommended": True,
            "maxTokens": 1048576,
            "maxOutputTokens": 262144,
            "tokenizerType": "LLAMA_WITH_SPECIAL",
            "model": "MODEL_PLACEHOLDER_M532",
            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
            "modelProvider": "MODEL_PROVIDER_GOOGLE",
            "tagTitle": "New",
            "supportedMimeTypes": {
                "image/png": True,
                "image/jpeg": True,
                "image/webp": True,
                "application/pdf": True,
                "video/mp4": True,
            },
            "thinkingLevel": 3,
            "supportsModelInfoOverride": False,
        },
    ),
    (
        "gemini-4-neon-xhigh",
        {
            "displayName": "Gemini 4 Neon (XHigh)",
            "supportsImages": True,
            "supportsThinking": True,
            "supportsVideo": True,
            "thinkingBudget": -1,
            "minThinkingBudget": 32,
            "recommended": True,
            "maxTokens": 1048576,
            "maxOutputTokens": 262144,
            "tokenizerType": "LLAMA_WITH_SPECIAL",
            "model": "MODEL_PLACEHOLDER_M535",
            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
            "modelProvider": "MODEL_PROVIDER_GOOGLE",
            "tagTitle": "New",
            "supportedMimeTypes": {
                "image/png": True,
                "image/jpeg": True,
                "image/webp": True,
                "application/pdf": True,
                "video/mp4": True,
            },
            "thinkingLevel": 100,
            "supportsModelInfoOverride": False,
        },
    ),
)


def _merge_antigravity_custom_models_catalog(upstream_json, custom_models):
    import copy
    try:
        catalog = copy.deepcopy(upstream_json) if isinstance(upstream_json, dict) else {}
        enabled = [m for m in (custom_models or []) if isinstance(m, dict) and m.get("enabled", True)]
        map_entries, list_entries = {}, []
        has_native_catalog = bool(
            isinstance(catalog.get("models"), dict)
            and any(k in catalog["models"] for k in ("gemini-4-argon-medium", "gemini-4-argon-high", "gemini-4-argon-low", "claude-opus-4-6-thinking"))
        )
        if has_native_catalog:
            models_dict = catalog.get("models") if isinstance(catalog.get("models"), dict) else {}
            argon_quota = None
            for _ak in ("gemini-4-argon-medium", "gemini-4-argon-high", "gemini-4-argon-low"):
                if isinstance(models_dict.get(_ak), dict) and isinstance(models_dict[_ak].get("quotaInfo"), dict):
                    argon_quota = copy.deepcopy(models_dict[_ak]["quotaInfo"])
                    break
            for c_slug, c_template in _ANTIGRAVITY_GEMINI_4_CARBON_CATALOG:
                existing = models_dict.get(c_slug) if isinstance(models_dict.get(c_slug), dict) else {}
                c_entry = {**copy.deepcopy(c_template), **copy.deepcopy(existing)}
                c_entry["displayName"] = c_template["displayName"]
                c_entry["recommended"] = True
                c_entry["supportsModelInfoOverride"] = False
                if "quotaInfo" not in c_entry and argon_quota:
                    c_entry["quotaInfo"] = copy.deepcopy(argon_quota)
                map_entries[c_slug] = c_entry
                list_entries.append({"name": f"models/{c_slug}", "version": "1.0", **c_entry})
        if not enabled and not map_entries:
            return catalog
        for model in enabled:
            try:
                slug, index, target = model["slug"], model["placeholder_index"], model["target"]
                if (not isinstance(slug, str) or not slug or not isinstance(index, int)
                        or isinstance(index, bool) or index < 0
                        or not isinstance(model["display_name"], str) or not isinstance(target, str)):
                    continue
                entry = {
                    "displayName": model["display_name"], "supportsImages": True, "supportsThinking": True,
                    "supportsVideo": False, "supportedMimeTypes": {"image/png": True, "image/jpeg": True, "image/webp": True, "application/pdf": True},
                    "recommended": True, "maxTokens": 200000, "maxOutputTokens": 64000,
                    "tokenizerType": "LLAMA_WITH_SPECIAL", "model": f"MODEL_PLACEHOLDER_M{index}",
                    "apiProvider": "API_PROVIDER_GOOGLE_GEMINI", "modelProvider": "MODEL_PROVIDER_GOOGLE",
                }
                list_entries.append({"name": f"models/{slug}", "version": "1.0", "displayName": model["display_name"], "description": f"BSL Router ({target})", **entry})
                map_entries[slug] = entry
            except Exception:
                continue
        if not map_entries:
            return catalog
        containers = [key for key in ("models", "availableModels", "available_models") if key in catalog] or ["models"]
        for key in containers:
            if isinstance(catalog.get(key), list):
                names = {m["name"] for m in list_entries}
                catalog[key] = [m for m in catalog[key] if not isinstance(m, dict) or m.get("name") not in names] + list_entries
            else:
                if not isinstance(catalog.get(key), dict):
                    catalog[key] = {}
                catalog[key].update(map_entries)
        sorts = catalog.setdefault("agentModelSorts", [])
        added = False
        carbon_slugs = [c[0] for c in _ANTIGRAVITY_GEMINI_4_CARBON_CATALOG if c[0] in map_entries]
        custom_slugs = [slug for slug in map_entries if slug not in carbon_slugs]
        if isinstance(sorts, list):
            for sort in sorts:
                for group in sort.get("groups", []) if isinstance(sort, dict) else []:
                    if isinstance(group, dict) and isinstance(group.get("modelIds"), list):
                        if carbon_slugs:
                            missing_carbon = [s for s in carbon_slugs if s not in group["modelIds"]]
                            if missing_carbon:
                                group["modelIds"][:0] = missing_carbon
                        group["modelIds"].extend(slug for slug in custom_slugs if slug not in group["modelIds"])
                        added = True
            if not added and custom_slugs:
                sorts.append({"displayName": "Custom models", "groups": [{"modelIds": list(custom_slugs)}]})
        return catalog

    except Exception:
        return copy.deepcopy(upstream_json) if isinstance(upstream_json, dict) else {}

def _proto_varint(value):
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _proto_fields(data):
    def read_varint(offset):
        value = 0
        for shift in range(0, 70, 7):
            if offset >= len(data):
                raise ValueError("Truncated protobuf varint")
            byte = data[offset]
            offset += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value, offset
        raise ValueError("Invalid protobuf varint")
    fields, offset = [], 0
    while offset < len(data):
        start = offset
        tag, offset = read_varint(offset)
        number, wire = tag >> 3, tag & 7
        if not number:
            raise ValueError("Invalid protobuf field")
        if wire == 2:
            length, offset = read_varint(offset)
            end = offset + length
            value = data[offset:end]
        elif wire == 0:
            value, end = read_varint(offset)
        elif wire in (1, 5):
            end = offset + (8 if wire == 1 else 4)
            value = data[offset:end]
        else:
            raise ValueError("Unsupported protobuf wire type")
        if end > len(data):
            raise ValueError("Truncated protobuf field")
        fields.append((number, wire, value, data[start:end]))
        offset = end
    return fields


def _proto_string(number, value):
    value = value.encode("utf-8")
    return _proto_varint(number << 3 | 2) + _proto_varint(len(value)) + value


def _inject_custom_models_into_grpc_web_proto(response_buf, custom_models):
    try:
        enabled = [m for m in (custom_models or []) if isinstance(m, dict) and m.get("enabled", True)]
        if not enabled:
            return response_buf
        # Preserve trailer frames and unknown fields byte-for-byte. Compressed
        # messages cannot be safely edited without negotiating their compressor.
        offset, output, injected = 0, bytearray(), False
        while offset < len(response_buf):
            if offset + 5 > len(response_buf):
                return response_buf
            flags = response_buf[offset]
            length = int.from_bytes(response_buf[offset + 1:offset + 5], "big")
            end = offset + 5 + length
            if end > len(response_buf):
                return response_buf
            body = response_buf[offset + 5:end]
            if flags == 0 and not injected:
                try:
                    fields = _proto_fields(body)
                    tag, sample = 1, []
                    found = False
                    for number, wire, value, raw in fields:
                        if wire != 2:
                            continue
                        try:
                            nested = _proto_fields(value)
                        except ValueError:
                            continue
                        names = [v for n, w, v, r in nested if n == 1 and w == 2]
                        if names and (names[0].startswith(b"models/") or b"MODEL_" in names[0]):
                            tag, sample, found = number, nested, True
                            break
                    if fields and not found:
                        output.extend(response_buf[offset:end])
                        offset = end
                        continue
                    for model in enabled:
                        try:
                            index = model["placeholder_index"]
                            if (not isinstance(index, int) or isinstance(index, bool) or index < 0
                                    or not isinstance(model["display_name"], str)):
                                continue
                            name = f"models/MODEL_PLACEHOLDER_M{model['placeholder_index']}"
                            if name.encode() in body:
                                continue
                            entry = _proto_string(1, name) + _proto_string(2, model["display_name"])
                            entry += b"".join(raw for n, w, v, raw in sample if n not in (1, 2))
                            body += _proto_varint(tag << 3 | 2) + _proto_varint(len(entry)) + entry
                        except Exception:
                            continue
                    injected = True
                except ValueError:
                    return response_buf
            output.extend(bytes([flags]) + len(body).to_bytes(4, "big") + body)
            offset = end
        return bytes(output)

    except Exception:
        return response_buf

