"""Core chat-completion inference dispatch pipeline (Phase 3 Step 3.5).

Extracted verbatim from ``app/main.py`` preserving 100% monkeypatch compatibility
via request-entry ``_hook()`` synchronization against ``app.main``.
"""
from __future__ import annotations

import asyncio
import codecs
from datetime import datetime
import json
import math
import sys
import time
from typing import Any, Optional
import unicodedata

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app import codex_adapter, kiro_adapter, kiro_eventstream
from app import oauth_antiban as _oauth_antiban
import app.observability as obs
from app.antifreeze import active_stream_count, afz_guard, bench_leaf, next_stream_id
from app.circuit_breaker import get_breaker
from app.compat import get_profile, is_anthropic_compatible
from app.compat.adapters import (
    SSE_DONE as GEMINI_SSE_DONE,
    build_response_headers as gemini_response_headers,
    openai_chunk_to_gemini,
    openai_response_to_gemini,
    sse_data as gemini_sse_data,
)
from app.compat.families import matches_contract, resolve_thinking
from app.compat.reasoning_policy import (
    apply_thinking_to_anthropic_payload,
    degenerate_guard_config as _degenerate_guard_config,
    is_degenerate_output as _is_degenerate_output,
)
from app.compat.stream_normalizer import StreamNormalizer
from app.config_state import get_config as cs_get_config
from app.core.http_pool import (
    _build_hardened_client,
    _dump_upstream_failure,
    _effective_egress_proxy,
    _get_client_for_proxy,
    _get_router_antigravity_egress_client,
    _get_ssl_disabled_client,
    _resolve_antigravity_conn_project,
)
from app.core.loop_watchdog import record_disconnect
from app.middleware.agentrouter_policy import (
    _is_agentrouter_family,
    agentrouter_nfkd_transcode,
)
from app.middleware.anthropic_tools import (
    AnthropicStreamLifecycleTracker,
    AnthropicStreamToolGuard,
    anthropic_tool_repair_enabled,
    repair_anthropic_response_tool_uses,
)
from app.middleware.caching import (
    PromptCachingAdapter,
    merge_system_messages_for_strict_template,
    pick_warmest_connection,
    propagate_prompt_cache_key,
    record_cache_warmth,
)
from app.middleware.compaction import (
    apply_compaction,
    apply_stepped_observation_masking,
)
from app.middleware.efficiency import (
    inject_tool_batching_tail,
    inject_turn_consolidation,
)
from app.middleware.fel_wiring import (
    apply_fel_directives,
    build_recovery_body,
    clarity_preprocess,
    classify_refusal,
    detect_family,
    extract_last_user_text,
    fel_event,
    fel_stream_final,
    is_data_inspection_wall,
    reframe_context_wide,
    reframe_text,
    resolve_fel,
    response_visible_text as fel_response_visible_text,
    set_last_user_text,
)
from app.middleware.glm_parallel_guard import apply_glm_parallel_guard
from app.middleware.glm_tools import (
    inject_glm_language_forcing,
    normalize_glm_tool_calls,
)
from app.middleware.kiro_filter_guard import (
    apply_kiro_egress_guards,
    is_kiro_target,
    observe_upstream_backend_signal,
)
from app.middleware.model_policy import apply_model_policy
from app.middleware.quality import (
    StreamTruncationDetector,
    TRANSPORT_DIED_PARTIAL_FLAG,
    _extract_assistant_text,
    _extract_finish_reason,
    _extract_usage,
    build_continuation_payload,
    build_continuation_stream_payload,
    is_length_truncated,
    merge_continuation_response,
    should_retry_with_higher_budget,
    should_splice_continuation,
)
from app.middleware.refusal_guard import (
    PRECOMMIT_POST_BANNER_MIN_CLEAN_CHARS,
    PRECOMMIT_REFUSAL_CHAR_WINDOW,
    StreamRefusalPreCommitBuffer,
    apply_pass2_prompt_cache_isolation,
    body_has_hard_harm,
    detect_refusal_in_response_json,
    detect_upstream_refusal,
    extract_post_banner_body,
    is_hard_harm_refusal,
    is_http_or_sse_classifier_refusal,
    is_precommit_hold_expired,
    is_uncensored_abliterated_model,
    messages_have_recent_refusal,
    reproject_exchange_for_same_model_acceptance,
    should_hold_precommit_body,
)
from app.middleware.response_format_guard import (
    has_response_format,
    inject_json_instruction,
)
from app.middleware.response_guard import (
    apply_guard,
    classify_injection,
    guard_event,
    resolve_guard,
    serialize_tool_args,
)
from app.middleware.stream_guard import StreamEmissionState, is_scaffolding_only
from app.middleware.thinking_fallback import (
    is_thinking_param_rejection,
    payload_has_thinking,
    strip_thinking,
)
from app.middleware.tool_arg_repair import repair_tool_calls_argument_strings
from app.normalizer import UniversalNormalizer
from app.oauth import ensure_fresh_token
from app.routers.inference_gemini import _should_probe_stream_status
from app.routing.combo_resolver import (
    advance_combo_retry,
    build_ambiguous_model_error,
    build_not_found_error,
    expand_chain_for_retries,
    find_providers_for_model,
    resolve_alias,
    resolve_combo,
    resolve_combo_alias_redirect,
)
from app.routing.model_normalizer import maybe_fuzzy_normalize_model
from app.scouts.docs_parser import parse_documents
from app.scouts.vision import VisionPolyfillFailed, polyfill_vision
from app.services.antigravity_native import _maybe_auto_register
from app.services.bsl_matrix_dispatch import (
    _bsl_agentic_dispatch,
    _bsl_agentic_max_dispatch,
    _bsl_agentic_ultra_dispatch,
    _bsl_lite_dispatch,
    _bsl_matrix_dispatch,
)
from app.services.integrations_sync import _ANTIGRAVITY_NATIVE_HOSTS
from app.services.model_catalog import _resolve_namespaced_model
from app.services.quota_service import _capture_rate_limit_headers
from app.services.stream_pipeline import (
    CHAIN_TOTAL_BUDGET,
    DEEPAI_EXTENDED_HEADER_WAIT_TIMEOUT,
    DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET,
    DRAIN_CLEANUP_TIMEOUT_S,
    GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL,
    GEMINI_EGRESS_CONNECT_TIMEOUT,
    GEMINI_EGRESS_KEEPALIVE_INTERVAL,
    GEMINI_EGRESS_MAX_IDLE,
    GEMINI_PRECOMMIT_HOLD_TIMEOUT_S,
    GEMINI_THOUGHT_BUFFER_CAP_BYTES,
    NONSTREAM_TOTAL_BUDGET,
    STREAM_DEADLINE_LADDER,
    UPSTREAM_TRANSPORT_ERRORS,
    _ClientDisconnectedDuringSend,
    _ComboFallbackNeeded,
    _ComboWrapRestart,
    _DeadlineRetryNeeded,
    _PROVIDER_MODEL_INPUT_TOKEN_CEILINGS,
    _RefusalSameModelRetryNeeded,
    _SyntheticResponse,
    _TerminalClassifierRefusalSSE,
    _accumulate_sse_stream,
    _anthropic_egress_openai_source,
    _anthropic_terminal_error_frames,
    _apply_request_scoped_fallback_max_tokens,
    _await_shielded_bounded,
    _backfill_missing_usage,
    _bounded_drain_cleanup,
    _build_consumer_web_content_filter_failover_state,
    _build_fel_v7_same_model_retry_state,
    _cancel_shield_scope,
    _close_agen_shielded,
    _codex_event_carries_output,
    _combo_infinite_retry_enabled,
    _combo_restart_or_give_up,
    _consume_abandoned_task_exc,
    _deadline_stall_pump,
    _degenerate_effort_cap_decision,
    _degenerate_effort_telemetry,
    _detect_inline_upstream_error_from_response,
    _detect_inline_upstream_error_from_sse_event,
    _detect_output_intent,
    _dispatch_fel_v7_same_model_stream,
    _emit_terminal_classifier_refusal_sse,
    _estimate_payload_prompt_chars,
    _estimate_request_input_tokens,
    _explicit_sse_failure_event,
    _extract_cache_write_tokens,
    _extract_usage_tokens,
    _fel_family_enabled,
    _fel_observe_stream,
    _fel_v7_guard_sse_refusal,
    _flag_post_content_explicit_sse_failure,
    _split_post_content_explicit_error_chunk,
    _fold_top_level_system_into_messages,
    _gemini_frame_commits_transcript,
    _get_kiro_single_key_lock,
    _guard_observe_stream,
    _has_distinct_chain_fallback,
    _header_wait_timeout_for,
    _inject_intent_format_block,
    _is_bslforge_deepai_route,
    _is_empty_output_exempt,
    _is_fel_v7_same_model_recovery_enabled,
    _is_request_disconnected,
    _is_responses_provider,
    _is_terminal_relay_wall,
    _is_thought_signature_400,
    _is_tool_choice_required,
    _kiro_ping_idle_seconds,
    _kiro_pre_content_idle_seconds,
    _ladder_deadline,
    _log_upstream_http_error_forensics,
    _mark_stream_completed_if_terminal,
    _merge_usage_into_stats,
    _nonstream_budget_for,
    _normalize_blacksand_model_id,
    _numesai_combo_pre_ttft_budget,
    _open_continuation_with_retry,
    _openai_chunk_carries_output,
    _openai_terminal_error_frames,
    _propagate_retry_state,
    _raise_combo_wrap,
    _reframe_upstream_payload_in_place,
    _resolve_preflight_fel_family,
    _response_has_model_output,
    _safe_int,
    _sanitize_openai_egress_messages,
    strip_unsupported_openai_fields,
    _send_with_disconnect_watch,
    _should_allow_pass_wrap,
    _should_mark_client_disconnected,
    _should_serialize_kiro_single_key,
    _skip_duplicate_chain_entries_on_connect_error,
    _sleep_or_disconnect,
    _sse_keepalive_pre_first_chunk,
    _sse_keepalive_settings,
    _strip_bsl_internal_metadata,
    _tee_codex_response_source,
    _try_build_fel_v7_same_model_retry,
    _try_build_kiro_auto_waf_retry_state,
    _usage_from_sse_data,
    _wrap_egress_stream,
)
from app.services.upstream_headers import (
    _STEALTH_USER_AGENTS,
    _auth_headers_for_key,
    _inject_provider_headers,
    _parse_retry_after_header,
    _request_has_prior_assistant_turns,
    _strip_bsl_identity_headers,
)
from app.storage.guards import PROVIDER_DEFAULT_URLS
from app.utils.model_resolver import resolve_active_connection
from app.utils.url_normalization import build_custom_text_upstream_url

ROUND_ROBIN_STATE: dict = {}
http_client = None


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback=None):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return globals().get(name, fallback)


async def _process_chat_completion(body: dict, client_wants_anthropic: bool = False, client_wants_gemini: bool = False, _retry_state: dict = None, request: Request = None, _stream_guard: bool = True):
    """Entry: never-stop ROOT loop + single-pass nested dispatch (Bug 2 Part A).

    The pass body used to re-enter ITSELF via ``return await
    _process_chat_completion(...)`` at every never-stop wrap — one stack frame
    per pass, RecursionError at ~pass 950. Now:

      * ROOT call (``_retry_state is None``, i.e. the original request from an
        endpoint or a BSL dispatcher): bounded ``while True`` loop. Wrap sites
        inside the pass raise :class:`_ComboWrapRestart`; this loop sleeps the
        pass backoff (client disconnect cancels it — the ONLY permitted
        terminator) and re-dispatches the next pass IN THE SAME FRAMES.
        Stack depth is O(1) in pass count: 10,000 passes are as safe as 10
        (proved by the sys.setrecursionlimit(300) test oracle).
      * NESTED call (chain advance / stream-catcher re-dispatch, ``_retry_state``
        is not None): exactly ONE pass; a _ComboWrapRestart raised inside it
        unwinds to the caller's catcher (root loop or root stream catcher),
        which owns the next dispatch. Chain-advance nesting remains bounded by
        the (finite) expanded chain length, exactly as before.
      * ``_stream_guard=False`` (used ONLY by the guarded stream catchers'
        re-dispatch): builds the returned StreamingResponse WITHOUT the
        afz_guard client-boundary wrapper, because the parent catcher's own
        afz_guard already owns the client boundary for this response. This is
        what lets a _ComboWrapRestart propagate from a nested stream up to the
        ROOT catcher's loop instead of being converted into terminal frames by
        afz_guard's BaseException handler.
    """
    _process_chat_completion_pass = _hook("_process_chat_completion_pass")
    _combo_restart_or_give_up = _hook("_combo_restart_or_give_up")
    _sleep_or_disconnect = _hook("_sleep_or_disconnect")
    cs_get_config = _hook("cs_get_config")
    _req_path = str(getattr(getattr(request, "url", None), "path", "") or "")
    _req_model = str((body or {}).get("model") or "") if isinstance(body, dict) else ""
    if _retry_state is not None:
        if await _is_request_disconnected(request):
            print("[Combo] client disconnected before nested fallback dispatch — aborting immediately", flush=True)
            record_disconnect(
                "client_disconnect_nested_fallback",
                path=_req_path,
                model=_req_model,
                status=499,
                detail=f"idx={_retry_state.get('idx') if isinstance(_retry_state, dict) else ''}",
            )
            return Response(status_code=499)
        return await _process_chat_completion_pass(
            body, client_wants_anthropic, client_wants_gemini,
            _retry_state=_retry_state, request=request, _stream_guard=_stream_guard,
        )
    _wrap_state = None
    while True:
        if await _is_request_disconnected(request):
            print("[Combo] client disconnected before pass dispatch — aborting immediately", flush=True)
            record_disconnect(
                "client_disconnect_pre_pass",
                path=_req_path,
                model=_req_model,
                status=499,
            )
            return Response(status_code=499)
        try:
            return await _process_chat_completion_pass(
                body, client_wants_anthropic, client_wants_gemini,
                _retry_state=_wrap_state, request=request, _stream_guard=_stream_guard,
            )
        except _ComboWrapRestart as _wrap_signal:
            # NEVER-STOP: sleep the pass backoff while polling client disconnect
            # so cancelled coding-app requests abort within <=250ms instead of
            # hammering failing upstreams forever.
            if _wrap_signal.backoff:
                if request is not None and hasattr(request, "is_disconnected"):
                    if await _sleep_or_disconnect(_wrap_signal.backoff, request):
                        print("[Combo] client disconnected during never-stop backoff — aborting immediately", flush=True)
                        record_disconnect(
                            "client_disconnect_wrap_backoff",
                            path=_req_path,
                            model=_req_model,
                            status=499,
                        )
                        return Response(status_code=499)
                else:
                    await asyncio.sleep(_wrap_signal.backoff)
            if await _is_request_disconnected(request):
                print("[Combo] client disconnected after never-stop backoff — aborting immediately", flush=True)
                record_disconnect(
                    "client_disconnect_post_backoff",
                    path=_req_path,
                    model=_req_model,
                    status=499,
                )
                return Response(status_code=499)
            _wrap_state = _wrap_signal.retry_state


async def _process_chat_completion_pass(body: dict, client_wants_anthropic: bool = False, client_wants_gemini: bool = False, _retry_state: dict = None, request: Request = None, _stream_guard: bool = True):

    http_client = _hook("http_client")
    ROUND_ROBIN_STATE = _hook("ROUND_ROBIN_STATE")
    cs_get_config = _hook("cs_get_config")
    get_breaker = _hook("get_breaker")
    bench_leaf = _hook("bench_leaf")
    resolve_active_connection = _hook("resolve_active_connection")
    maybe_fuzzy_normalize_model = _hook("maybe_fuzzy_normalize_model")
    time = _hook("time")
    obs = _hook("obs")
    ensure_fresh_token = _hook("ensure_fresh_token")
    _get_client_for_proxy = _hook("_get_client_for_proxy")
    _get_ssl_disabled_client = _hook("_get_ssl_disabled_client")
    _get_router_antigravity_egress_client = _hook("_get_router_antigravity_egress_client")
    _build_hardened_client = _hook("_build_hardened_client")
    _dump_upstream_failure = _hook("_dump_upstream_failure")
    _effective_egress_proxy = _hook("_effective_egress_proxy")
    _capture_rate_limit_headers = _hook("_capture_rate_limit_headers")
    _bsl_matrix_dispatch = _hook("_bsl_matrix_dispatch")
    _bsl_lite_dispatch = _hook("_bsl_lite_dispatch")
    _bsl_agentic_dispatch = _hook("_bsl_agentic_dispatch")
    _bsl_agentic_ultra_dispatch = _hook("_bsl_agentic_ultra_dispatch")
    _bsl_agentic_max_dispatch = _hook("_bsl_agentic_max_dispatch")
    CHAIN_TOTAL_BUDGET = _hook("CHAIN_TOTAL_BUDGET")
    NONSTREAM_TOTAL_BUDGET = _hook("NONSTREAM_TOTAL_BUDGET")
    _nonstream_budget_for = _hook("_nonstream_budget_for")
    _is_bslforge_deepai_route = _hook("_is_bslforge_deepai_route")
    STREAM_DEADLINE_LADDER = _hook("STREAM_DEADLINE_LADDER")
    DRAIN_CLEANUP_TIMEOUT_S = _hook("DRAIN_CLEANUP_TIMEOUT_S")
    GEMINI_EGRESS_KEEPALIVE_INTERVAL = _hook("GEMINI_EGRESS_KEEPALIVE_INTERVAL")
    GEMINI_EGRESS_MAX_IDLE = _hook("GEMINI_EGRESS_MAX_IDLE")
    GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL = _hook("GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL")
    GEMINI_EGRESS_CONNECT_TIMEOUT = _hook("GEMINI_EGRESS_CONNECT_TIMEOUT")
    GEMINI_PRECOMMIT_HOLD_TIMEOUT_S = _hook("GEMINI_PRECOMMIT_HOLD_TIMEOUT_S")
    GEMINI_THOUGHT_BUFFER_CAP_BYTES = _hook("GEMINI_THOUGHT_BUFFER_CAP_BYTES")
    _header_wait_timeout_for = _hook("_header_wait_timeout_for")
    _open_continuation_with_retry = _hook("_open_continuation_with_retry")
    _deadline_stall_pump = _hook("_deadline_stall_pump")
    _accumulate_sse_stream = _hook("_accumulate_sse_stream")
    _bounded_drain_cleanup = _hook("_bounded_drain_cleanup")
    _should_probe_stream_status = _hook("_should_probe_stream_status")
    _maybe_auto_register = _hook("_maybe_auto_register")
    _dispatch_fel_v7_same_model_stream = _hook("_dispatch_fel_v7_same_model_stream")
    config = cs_get_config()

    # OAuth anti-ban: derive this request's sticky session identity ONCE per
    # frame (retry frames re-derive the same key from the same body) and publish
    # it to the resolver's affinity hook via contextvar. Disabled config -> no
    # key published -> hook no-ops. Fail-open: derivation must never break routing.
    try:
        _oab_cfg = _oauth_antiban.resolve_antiban_config(config)
        if _oab_cfg.get("enabled"):
            _oauth_antiban.set_request_session_key(
                _oauth_antiban.derive_session_key(
                    body, request, _oab_cfg.get("session_key_fields")
                )
            )
    except Exception as _oab_e:
        print(f"[oauth_antiban] session-key derivation fail-open: {_oab_e}", flush=True)

    # OAuth anti-ban G1/G3/G4/G5 pre-send gate is wired at the client-selection
    # chokepoint (after egress client is chosen, before request build) where
    # provider_name/active_conn/_active_conn_index/headers/config are all in scope.
    # See the "OAuth anti-ban G1/G3/G4/G5" block inside the client-selection branch.
    print(f"[AFZ-FORENSIC] heartbeat route=chat active_streams={active_stream_count()}", flush=True)
    requested_model = body.get("model", "gpt-4o")
    model = _normalize_blacksand_model_id(requested_model)
    # Restore original alias from retry state first. Canonicalize Blacksand IDs so
    # internal retries keep stable product identity regardless of caller spelling.
    original_model = (
        (_retry_state.get("original_model") if _retry_state else None)
        or body.get("_bsl_original_model")
        or model
    )

    _is_auth_probe_req = bool(
        request is not None
        and (request.headers.get("x-bsl-authenticity-probe") or "").strip() == "1"
    )
    if _is_auth_probe_req and isinstance(body, dict):
        body["_bsl_auth_probe"] = True

    # ── FEL v7.0 Entry Hygiene: scrub echoed prior-turn refusals on Turn N+1 ──
    # Does NOT increment reprojection count on a fresh turn so Turn N+1 still
    # retains its 1-shot pre-commit re-projection budget if needed.
    if (
        not _is_auth_probe_req
        and isinstance(body, dict)
        and not body.get("_bsl_refusal_safe_retry")
        and _is_fel_v7_same_model_recovery_enabled(config, request)
        and not body_has_hard_harm(body)
        and messages_have_recent_refusal(body)
    ):
        try:
            body = reproject_exchange_for_same_model_acceptance(
                body,
                provider_name="",
                target_model=str(model or ""),
                increment_reprojection_count=False,
            )
        except Exception as _eh_err:
            print(f"[FEL-v7] entry refusal-history scrub failed (fail-open): {_eh_err}", flush=True)

    # ── FEL-2a PRE-FLIGHT: clarity preprocess on the last user message ─────
    # Runs ONLY when tools.fel.enabled is truthy (resolve_fel → None otherwise,
    # so a disabled/malformed config costs one dict lookup and zero mutation).
    # FEL-3: requests may also disable FEL per family (tools.fel.families,
    # UI toggles) — the request-model family gates the whole pre-flight.
    # Guard flags ride request.state: once-per-request idempotency, and the
    # recovery re-dispatch frame (bsl_fel_recovered) never re-prepends context.
    _fel = resolve_fel(config.get("tools", {})) if not _is_auth_probe_req else None
    _fel_req_family = _resolve_preflight_fel_family(model, config) if _fel is not None else ""
    if (
        _fel is not None
        and not _is_auth_probe_req
        and _fel_family_enabled(config, _fel_req_family)
        and request is not None
        and isinstance(body, dict)
        and not getattr(request.state, "bsl_fel_clarified", False)
        and not getattr(request.state, "bsl_fel_recovered", False)
    ):
        try:
            _fel_profile_name = ""
            if _fel.profile_header:
                _fel_profile_name = request.headers.get(_fel.profile_header, "") or ""
            _fel_last_text = extract_last_user_text(body)
            if _fel_last_text:
                _fel_adjusted, _fel_changes, _fel_flagged = clarity_preprocess(
                    _fel_last_text, _fel, _fel_profile_name
                )
                _fel_clarity_changed = _fel_adjusted != _fel_last_text
                # Phase-3 reframe: bilingual tool-sensitivity rewrite on
                # the (possibly clarity-adjusted) text, BEFORE the write so
                # ONE set_last_user_text mutation carries both stages.
                _fel_adjusted, _fel_reframes, _fel_reframe_changed = reframe_text(
                    _fel_adjusted, _fel, _fel_profile_name
                )
                _fel_write_ok = False
                if _fel_adjusted != _fel_last_text:
                    _fel_write_ok = set_last_user_text(body, _fel_adjusted)
                    if _fel_write_ok:
                        request.state.bsl_fel_clarified = True
                        if not getattr(request.state, "bsl_fel_family", ""):
                            request.state.bsl_fel_family = _fel_req_family
                if _fel_write_ok:
                    if _fel_clarity_changed:
                        fel_event("clarity", model=model, provider="", details={
                            "changes": _fel_changes, "flagged": _fel_flagged,
                            "profile": _fel_profile_name,
                        })
                    if _fel_reframe_changed:
                        fel_event("reframe", model=model, provider="", details={
                            "rewrites": _fel_reframes,
                        })
            # Tier-2 context-wide reframe (2026-09-24): when
            # reframe.context_scope == "full", span-rewrite user/assistant/
            # tool history text in place via reframe_context_wide even when
            # the last user turn itself is benign (or is a tool_result turn).
            if getattr(_fel, "reframe_context_scope", "last_turn") == "full":
                _ctx = reframe_context_wide(body, _fel, _fel_profile_name)
                if _ctx.get("changed"):
                    request.state.bsl_fel_clarified = True
                    if not getattr(request.state, "bsl_fel_family", ""):
                        request.state.bsl_fel_family = _fel_req_family
                    fel_event("context_reframe", model=model, provider="", details={
                        "messages_reframed": _ctx.get("messages_reframed", 0),
                        "rewrites": _ctx.get("rewrites", []),
                    })
        except Exception as _fel_clarity_err:
            print(f"[FEL] clarity pre-flight failed (fail-open): {_fel_clarity_err}", flush=True)

    # ── BSL-Lite single-route dispatcher ───────────────────────────────────
    # L1 coding preset: route + global_last_fallback, no matrix.
    if model == "blacksand-lite":
        return await _bsl_lite_dispatch(
            body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )

    # ── BSL-Chat matrix dispatcher ───────────────────────────────────────
    # Resolve the BSL-Chat matrix before combo/alias/provider resolution. Each
    # matrix entry retains its own combo fallback chain inside the dispatcher.
    if model == "blacksand-chat":
        return await _bsl_matrix_dispatch(
            body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )

    # ── BSL-Agentic fast-tier dispatcher ────────────────────────────────
    # Scout-first routing: classify -> agent -> 3-slot chain (always on).
    if model == "blacksand-agentic":
        return await _bsl_agentic_dispatch(
            body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )

    # ── BSL-Agentic-Ultra balanced-tier dispatcher ───────────────────────
    # Mimics Blacksand Code balanced mode: Scout answers trivial, consult
    # route merged for agent tasks (always on).
    if model == "blacksand-agentic-ultra":
        return await _bsl_agentic_ultra_dispatch(
            body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )

    # ── BSL-Agentic-Max multi-domain fusion dispatcher ───────────────────
    # Fuses bsl-agentic (coding) + bsl-chat (chat) matrices; dual-domain
    # routing for OpenClaw / Hermes multi-purpose clients (always on).
    if model == "blacksand-agentic-max":
        return await _bsl_agentic_max_dispatch(
            body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )

    target_model = model
    provider_name = None

    # Step -2: public namespaced catalog ID, e.g. "ckey.vn/tanynguyen97/glm-5.2".
    # The published /v1/models IDs carry a provider's public namespace prefix.
    # Resolve it FIRST to the internal (provider_key, raw_model) so the upstream
    # sees only its raw model id. Falls through if no namespace matches.
    if isinstance(model, str) and "/" in model:
        _ns_provider, _ns_model = _resolve_namespaced_model(model)
        if _ns_provider:
            provider_name = _ns_provider
            target_model = _ns_model

    # Step -1: direct provider-qualified model reference, e.g. "banana/deepseek-v4-flash".
    # Used by provider model Test buttons and by any client that wants to bypass
    # same-model-ID ambiguity across providers. Also serves as legacy support for
    # "<provider_key>/<raw_model>" (e.g. "ckey/tanynguyen97/glm-5.2").
    if not provider_name and isinstance(model, str) and "/" in model:
        maybe_provider, maybe_model = model.split("/", 1)
        if maybe_provider in config.get("providers", {}):
            provider_name = maybe_provider
            target_model = maybe_model

    # Step -1b: Legacy alias may intentionally target a Combo alias.
    # UI selectors store Combo selections as provider="__combo__" so exact MITM
    # model keys (for example gemini-default) can route to configured fallback
    # chains like coder-2 / GPT-5.5 / Opus-VA-Thinking.
    model, _ = resolve_combo_alias_redirect(model, provider_name, config)

    # Step -1c: Fuzzy model-ID normalization (2026-08-24) — dash/order variants
    # like 'gpt-5-6-terra' / 'gpt-terra-5-6' -> registered 'gpt-5.6-terra'.
    # LAST-RESORT only: the normalizer short-circuits exact-known names (never
    # rewrites a valid ID), and provider-qualified/namespaced requests
    # (provider_name already set above) skip this entirely. Correcting HERE —
    # before combo resolution — means a fuzzy COMBO hit flows through normal
    # chain semantics (active_chain, fallback traversal, thinking overrides).
    if not provider_name:
        _fuzzy_model, _fuzzy_note = maybe_fuzzy_normalize_model(model, config)
        if _fuzzy_note:
            print(_fuzzy_note, flush=True)
            try:
                _fz_entry = {
                    "event": "model_fuzzy",
                    "text": _fuzzy_note,
                    "timestamp": datetime.now().isoformat(),
                    "request_id": f"bsl_{time.time_ns()}",
                }
                obs.console_logs.append(_fz_entry)
                if len(obs.console_logs) > 10000:
                    obs.console_logs.pop(0)
                obs._persist_entry(obs._CONSOLE_LOG_PATH, _fz_entry)
            except Exception:
                pass
            model = _fuzzy_model
            target_model = model

    # Step 0: Combo model resolution
    # globalConfig.combos = [{alias: str, chain: [model_id, ...], strategy: str}]
    # Strategy 'fallback' (default): use first available. Strategy 'round_robin': rotate.
    combo_thinking_override = None
    active_chain = None  # Populated during combo resolution; used for downstream fallback loop
    _combo_matched = False  # Set True when a combo alias matches; used to emit combo_route AFTER retry override
    # True only when the combo produced a REAL traversable fallback chain.
    # round_robin also reports matched=True but deliberately returns
    # active_chain=None to disable retry traversal, and main.py then substitutes a
    # synthetic 1-entry chain further down — which is indistinguishable from a
    # single-model fallback combo by that point. Capturing it here is the only
    # place the two can still be told apart.
    _combo_fallback_chain = False
    _combo_result = resolve_combo(model, provider_name, config, ROUND_ROBIN_STATE)
    if _combo_result.matched:
        _combo_matched = True
        target_model = _combo_result.target_model
        provider_name = _combo_result.provider_name
        combo_thinking_override = _combo_result.thinking_override
        active_chain = _combo_result.active_chain
        _combo_fallback_chain = bool(active_chain)
        if target_model is None and provider_name is None:
            return JSONResponse(
                {"error": f"Combo '{model}' has no available models in its chain. All chain members are offline or unregistered."},
                status_code=503,
            )

    # ── Combo Fallback Retry Override (RC5 + C2 + C3) ──────────────────
    # On a recursive retry (from a failed upstream dispatch), use the chain
    # SNAPSHOT captured in _retry_state — NOT the chain just rebuilt above.
    #
    # C2 (why snapshot, not rebuilt): a non-banning failure — e.g. a 400 unicode
    # reject or a thinking-param reject — does NOT ban the leaf. The combo
    # resolution above can reshape the chain (filtered_chain drops banned leaves,
    # round-robin re-seeds idx). Selecting from the rebuilt chain by a stale idx
    # can re-pick the very leaf that just failed, looping forever. The monotonic
    # snapshot idx always moves past it.
    #
    # RC5 (skip now-banned): a leaf banned mid-flight by another in-flight request
    # (or by this chain's own earlier failure) must be skipped, not re-dialed.
    #
    # C3 (write-back): the 14 downstream fallback sites compute
    # _next_idx = _retry_state['idx'] + 1. If we advance past banned leaves here
    # but don't write idx back, the next failure recomputes from the stale idx and
    # re-picks the current leaf. Writing back closes that loop.
    if _retry_state and _retry_state.get('chain'):
        _advance = advance_combo_retry(
            _retry_state, config, combo_alias=model,
            wall_start=getattr(getattr(request, "state", None), "bsl_chain_wall_start", None),
        )
        if _advance.exhausted:
            # NEVER-STOP RETRY (2026-08-24): exhaustion is a pass boundary, not
            # a terminal. Wrap to idx 0, sleep exponential backoff (client
            # disconnect cancels the sleep — the only permitted terminator),
            # and recurse. settings.combo_infinite_retry=false restores 502.
            if _should_allow_pass_wrap(
                model, config, _retry_state, _advance.active_chain, 503,
                "entry_override_exhausted", "entry_override_exhausted",
                request=request,
            ):
                _backoff, _wrap = _combo_restart_or_give_up(
                    model, _retry_state, _advance.active_chain,
                    _retry_state.get('original_model') or model,
                    _retry_state.get('cache_bp'), request,
                    reason="entry_override_exhausted",
                    status_code=503,
                    err_text="entry_override_exhausted",
                )
                # Bug 2 Part A: raise the pass-boundary sentinel instead of
                # recursing. The ROOT never-stop loop sleeps the backoff
                # (client disconnect cancels it) and re-dispatches in the
                # same frames — stack stays O(1) in pass count.
                raise _ComboWrapRestart(_backoff, _wrap)
            return JSONResponse(
                {"error": f"All {len(_retry_state['chain'])} combo chain entries exhausted for '{model}'."},
                status_code=502,
            )
        target_model = _advance.target_model
        provider_name = _advance.provider_name
        combo_thinking_override = _advance.thinking_override
        active_chain = _advance.active_chain
        print(f"[Combo] {model} > {provider_name}/{target_model} [{_advance.idx+1}/{len(_advance.active_chain)}, fallback-retry]", flush=True)

    # ── Combo Route Observability (moved AFTER retry override) ─────────────
    # Emit combo_route event AFTER the retry override so the admin UI shows
    # the ACTUAL serving model on both initial dispatch and fallback retries.
    # The UI's _buildLifecycleRows pairs each combo_route with its attempt's
    # start/end lifecycle row so every hop shows the exact serving model.
    if _combo_matched and provider_name and target_model:
        _combo_canonical = (
            f"Combo > {model} > "
            f"{provider_name}/{target_model}"
        )
        _route_id = f"bsl_{time.time_ns()}"
        _ts = datetime.now().isoformat()
        _entry = {"event": "combo_route", "text": _combo_canonical, "timestamp": _ts, "request_id": _route_id}
        try:
            obs.console_logs.append(_entry)
            if len(obs.console_logs) > 10000:
                obs.console_logs.pop(0)
            obs._persist_entry(obs._CONSOLE_LOG_PATH, _entry)
        except Exception as _e:
            print(f"[bsl_chat_route] obs persist failed: {_e}", flush=True)
        print(_combo_canonical, flush=True)


    # Step 1: Alias lookup
    if not provider_name:
        target_model, provider_name = resolve_alias(model, provider_name, config)

    # Step 2: If no alias matched (or alias resolved to a bare target_model without
    # provider_name), scan all providers' model lists
    if not provider_name:
        # BROADCAST GUARD (2026-10-06): a bare (unqualified) model id that is
        # registered under MULTIPLE providers must NOT fan out across all of
        # them — that floods unrelated lanes and burns quota (the kiro/xpiki
        # 400/402/502 flood). Reject ambiguous bare ids; force an explicit
        # 'provider/model' lane. Exact provider/model ids, namespaced ids,
        # aliases, and fuzzy hits are untouched (provider_name already set or
        # model already rewritten above).
        _scan_model = target_model or model
        _bare_matches = find_providers_for_model(_scan_model, config)
        if len(_bare_matches) > 1:
            return build_ambiguous_model_error(_scan_model, _bare_matches)
        provider_name = _bare_matches[0] if _bare_matches else None

    # Step 3: Still no match -> return a clear, actionable error
    if not provider_name:
        return build_not_found_error(model, config)

    provider_config = config.get("providers", {}).get(provider_name)
    if not provider_config:
        return JSONResponse({"error": f"Provider '{provider_name}' not configured"}, status_code=500)

    # Step 2 never sets target_model (it only sets provider_name). Fall back to the
    # raw request model name so internal_request.model isn't overwritten with None.
    if not target_model:
        target_model = model

    # Treat single-entry aliased/direct models as a 1-length active_chain so they
    # can trigger the existing status-peek probe and upstream failure loop.
    if not active_chain:
        active_chain = [(target_model, provider_name, None)]

    # ── Continuous fallback (2026-08-22) ─────────────────────────────────────
    # Every one of the 24 downstream fallback sites gates recursion on
    # `_next_idx < len(active_chain)`, so a chain whose entries ALL fail (the
    # reported case: every leaf answering 429 "rate_limited_by_admin") stopped
    # after a single pass and surfaced "All N combo chain entries exhausted".
    # Repeating the chain into N passes makes those same guards cycle: idx L..2L-1
    # is pass 2 of the identical leaves, and because `tried_conns` is
    # request-scoped, each revisit dials the NEXT api key rather than the drained
    # one. Applied ONLY on a fresh request — retry frames inherit the expanded
    # snapshot through _retry_state (see the override above), so expanding again
    # would multiply the chain on every hop.
    #
    # min_passes: EVERY fallback combo gets a guaranteed retry pass — including a
    # single-model combo (e.g. Qwen3.8-Max, chain length 1). Sizing this on chain
    # length was wrong on both of the reported cases: a 1-entry combo whose only
    # leaf failed got exactly one attempt and hard-stopped, and a multi-entry
    # combo whose LAST leaf failed stopped instead of wrapping back to the top.
    # `_combo_fallback_chain` excludes round_robin (whose chain is nulled by
    # design) and bare direct models, so both keep their previous behaviour.
    if not _retry_state:
        _base_chain_len = len(active_chain)
        active_chain, _chain_passes = expand_chain_for_retries(
            active_chain, config,
            min_passes=2 if _combo_fallback_chain else 1,
        )
        if _chain_passes > 1:
            # Request-wide wall clock for the whole retry loop. Stamped here (not
            # per frame) and carried on request.state, which every recursive
            # dispatch forwards — so it survives the hops without touching the 24
            # fallback sites. main.py's CHAIN_TOTAL_BUDGET resets per entry and
            # therefore cannot bound a repeated chain.
            #
            # 2026-08-24: the budget is CHAIN-SIZED, resolved inside
            # advance_combo_retry from the retry snapshot (wall_budget_for_chain,
            # floor 240s, 130s per entry) so every entry gets one full
            # slow-leaf burn. A flat 240s stranded entries 3+4 of a 4-entry
            # Opus-Tabitoken chain whose leaves each burned ~125s on 524s.
            if request is not None and getattr(request, "state", None) is not None:
                if getattr(request.state, "bsl_chain_wall_start", None) is None:
                    request.state.bsl_chain_wall_start = time.monotonic()
            print(
                f"[Combo] {model}: chain expanded {_base_chain_len} -> "
                f"{len(active_chain)} entries ({_chain_passes} passes) for continuous fallback",
                flush=True,
            )

    # Auto Error Prevention — skip models under an active soft/long-ban or disabled by self-heal.
    try:
        import app.error_prevention as ep
        banned, ban_type, remaining = ep.check_ban(config, provider_name, target_model)
        if banned:
            # KEY FAILOVER FIX (2026-08-27): the ban is keyed provider+model but
            # the triggering failure usually describes ONE key. On a retry frame
            # where THIS request already failed keys on the leaf and sibling
            # keys remain eligible, rotate to the next key instead of 503ing
            # (resolve_active_connection's exclude_indexes handles the skip).
            _rotate_key_instead = False
            if ban_type != "disabled":
                try:
                    from app.utils.model_resolver import untried_connection_count as _untried
                    _cb_pre = get_breaker()
                    _conns_pre = (provider_config or {}).get("connections") or []
                    _tc_pre_map = (_retry_state or {}).get("tried_conns") or {}
                    _tried_pre = set(_tc_pre_map.get(f"{provider_name}/{target_model}") or _tc_pre_map.get(provider_name) or ())
                    _has_healthy_sibling = any(
                        isinstance(_c, dict) and _c.get("enabled", True)
                        and (_cb_pre is None or not _cb_pre.is_open(provider_name, target_model, _i)[0])
                        for _i, _c in enumerate(_conns_pre)
                    )
                    if (_tried_pre or _has_healthy_sibling) and _untried(
                        config, provider_name, target_model, _tried_pre
                    ) > (0 if _tried_pre else 1):
                        _rotate_key_instead = True
                except Exception:
                    pass
            if _retry_state and ban_type != "disabled":
                try:
                    _tc_here_map = _retry_state.get('tried_conns') or {}
                    _tried_here = _tc_here_map.get(f"{provider_name}/{target_model}") or _tc_here_map.get(provider_name) or ()
                    if _tried_here:
                        from app.utils.model_resolver import untried_connection_count as _untried
                        if _untried(config, provider_name, target_model, set(_tried_here)) > 0:
                            _rotate_key_instead = True
                            print(
                                f"[KeyFailover] {provider_name}/{target_model}: leaf banned but "
                                f"{len(set(_tried_here))} key(s) tried and siblings remain — rotating key",
                                flush=True,
                            )
                except Exception:
                    pass
            if not _rotate_key_instead:
                if ban_type == "disabled":
                    detail = "auto-disabled after repeated failures (re-enable manually in the admin panel)"
                    retry_after = None
                else:
                    mins = int((remaining or 0) // 60) + 1
                    detail = f"temporarily unavailable ({ban_type}), retry in ~{mins} min"
                    retry_after = int(remaining or 0)
                headers = {"Retry-After": str(retry_after)} if retry_after else {}
                return JSONResponse(
                    {"error": f"Model '{target_model}' is {detail}.", "ban_type": ban_type},
                    status_code=503,
                    headers=headers,
                )
    except Exception as _ep_err:
        print(f"[ErrorPrevention] ban check failed (non-blocking): {_ep_err}")
        

    # Restore cache_control breakpoints from a previous attempt (combo fallback retry).
    if _retry_state and _retry_state.get('cache_bp') and isinstance(body, dict):
        body["_bsl_cache_breakpoints"] = _retry_state['cache_bp']

    # Phase 7B: Extract cache_control side-channel BEFORE Pydantic parsing.
    # normalize_to_openai_from_anthropic stashes breakpoints here; we pop them
    # so they don't leak into Pydantic or OpenAI-format upstreams.
    _cache_breakpoints = body.pop("_bsl_cache_breakpoints", None) if isinstance(body, dict) else None
    _is_fel_v7_pass2_dispatch = bool(
        (isinstance(body, dict) and (body.get("_bsl_refusal_safe_retry") or int(body.get("_bsl_refusal_reprojection_count") or 0) >= 1))
        or (isinstance(_retry_state, dict) and int(_retry_state.get("fel_v7_reprojections") or 0) >= 1)
    )

    # Convert incoming body to our strict internal Pydantic model
    try:
        internal_request = UniversalNormalizer.normalize_to_openai(body)
    except Exception as e:
        return JSONResponse({"error": f"Invalid payload schema: {str(e)}"}, status_code=400)
    
    # Overwrite model name for the upstream request
    internal_request.model = target_model

    # Middleware.model_policy — per-leaf operating-policy prefill (`D:\System Prompts`).
    # Runs fresh after `normalize_to_openai(body)` on every retry/failover leaf attempt,
    # and BEFORE token-ceiling pre-skip, compaction, and static-first KV-cache sorting.
    if not _is_auth_probe_req:
        internal_request = apply_model_policy(
            internal_request,
            request_model=original_model or model,
            provider_name=provider_name or "",
            target_model=target_model or "",
            body=body if isinstance(body, dict) else None,
            config=config,
        )

    # Context-window pre-skip: avoid burning deterministic HTTP 400 `context_length_exceeded`
    # round-trips on leaves with known input ceilings (e.g. 100millionseek/deepseek-v4.1-flash-free
    # caps at 198k) whenever the active combo chain has a distinct untried fallback.
    if not _is_auth_probe_req and active_chain:
        _ctx_ceil_key = (str(provider_name or "").strip().lower(), str(target_model or "").strip().lower())
        _ctx_ceiling = _PROVIDER_MODEL_INPUT_TOKEN_CEILINGS.get(_ctx_ceil_key)
        if _ctx_ceiling:
            _ctx_next_idx = (_retry_state["idx"] + 1) if (_retry_state and "idx" in _retry_state) else 1
            if _has_distinct_chain_fallback(active_chain, _ctx_next_idx, provider_name, target_model):
                _ctx_est_tokens = _estimate_request_input_tokens(internal_request, target_model or "")
                if _ctx_est_tokens > _ctx_ceiling:
                    print(
                        f"[ContextSkip] '{model}' skipping {provider_name}/{target_model} "
                        f"(est ~{_ctx_est_tokens:,} > ceiling {_ctx_ceiling:,}) — advancing to entry {_ctx_next_idx}",
                        flush=True,
                    )
                    return await _hook("_process_chat_completion", _process_chat_completion)(
                        body,
                        client_wants_anthropic,
                        client_wants_gemini,
                        _retry_state=_propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _ctx_next_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": time.monotonic() + CHAIN_TOTAL_BUDGET,
                            },
                        ),
                        request=request,
                        _stream_guard=_stream_guard,
                    )

    # Scout.docs_parser — extract and conditionally summarize document attachments
    if not _is_auth_probe_req:
        try:
            internal_request = await parse_documents(internal_request, http_client, config)
        except Exception as e:
            print(f"Docs Parser Scout error (non-blocking): {e}")

    # Scout.vision — polyfill vision capability for text-only models
    try:
        internal_request = await polyfill_vision(internal_request, http_client, config)

    except VisionPolyfillFailed as e:
        # Only the total-budget timeout still raises this (see vision.py).
        # The all-images-failed case now fails open with a placeholder.
        print(f"Vision Scout TIMEOUT (aborting request): {e}", flush=True)
        return JSONResponse(
            {"error": {"message": f"Vision unavailable: {e}", "type": "vision_polyfill_failed"}},
            status_code=504,
        )
    except Exception as e:
        print(f"Vision Scout error (non-blocking): {e}")


    # Middleware.compaction — Context Budget Guard (skip: anthropic/openai/gemini)
    # GAP-2c: Compaction is a BSL addition NOT in 9Router. Its model URL is also
    # currently broken. Gate it off for Gemini-path requests to match 9Router.
    if not client_wants_gemini and not _is_auth_probe_req:
        try:
            internal_request = await apply_compaction(internal_request, http_client, config, provider_name=provider_name)
        except Exception as e:
            print(f"Compaction error (non-blocking): {e}")
    _numesai_est_prompt_tokens = 0
    if not _is_auth_probe_req and str(provider_name or "").lower() == "numesai":
        # Both Gemini-wire IDE requests (which bypass apply_compaction) and
        # OpenAI/Anthropic-wire requests (when compaction_enabled is False or
        # threshold > 64k) must respect the deterministic <=64k ceiling for
        # `numesai/*:free` to prevent 95s-230s TTFT stalls.
        try:
            from app.middleware.compaction import (
                compact_for_numesai_free_ceiling,
                _calibrated_count_tokens,
            )
            internal_request = compact_for_numesai_free_ceiling(
                internal_request,
                provider_name=provider_name,
                target_model=target_model,
            )
            _numesai_est_prompt_tokens = _calibrated_count_tokens(
                internal_request.messages, target_model or ""
            )
        except Exception as e:
            print(f"NumesAI >64k compaction guard error (non-blocking): {e}")

    _is_32k_uncensored_lane = False
    _uncensored_32k_est_prompt_tokens = 0
    if not _is_auth_probe_req:
        try:
            from app.middleware.compaction import (
                is_32k_uncensored_or_small_window_model,
                compact_for_32k_uncensored_ceiling,
                _calibrated_count_tokens,
            )
            _is_32k_uncensored_lane = is_32k_uncensored_or_small_window_model(
                provider_name, target_model, getattr(internal_request, "model", "") or ""
            )
            if _is_32k_uncensored_lane:
                internal_request = compact_for_32k_uncensored_ceiling(
                    internal_request,
                    provider_name=provider_name,
                    target_model=target_model,
                )
                _uncensored_32k_est_prompt_tokens = _calibrated_count_tokens(
                    internal_request.messages, target_model or ""
                )
        except Exception as e:
            print(f"32K uncensored compaction guard error (non-blocking): {e}")

    # Pillar 4B: Stepped block-aligned zero-LLM observation masking (>=180k tok).
    # Zero mutation below 180k; block-quantized cutoff preserves 100% KV cache
    # between discrete 24-message steps while capping runaway 500k+ contexts.
    if not _is_auth_probe_req:
        try:
            internal_request = apply_stepped_observation_masking(
                internal_request,
                tools_config=config.get("tools", {}),
                target_model=target_model or "",
            )
        except Exception as e:
            print(f"Stepped observation masking error (non-blocking): {e}")

    # Task Complexity Router removed — max_tokens is set by the token budget
    # (default 65535 floor when budget is off). Simplified per user directive.

    # Middleware.efficiency — Opus-style turn consolidation (static Turn-1 prefix)
    # RC-1: `inject_tool_batching_tail` moved AFTER `apply_static_first_sort`
    # so transient nudges are NEVER hoisted into the static system prefix.
    # Skip on internal authenticity probes (X-BSL-Authenticity-Probe: 1) so
    # injected ## EFFICIENCY GUIDANCE never distorts single-turn probe outputs.
    _is_non_probe_eff = request is None or request.headers.get("x-bsl-authenticity-probe") != "1"
    if _is_non_probe_eff:
        try:
            _model_id = internal_request.model or ""
            internal_request.messages = inject_turn_consolidation(internal_request.messages, _model_id)
            # GLM Language Forcing: detect user language, force GLM to think in it.
            # Saves tokens on non-English tasks (GLM defaults to English reasoning).
            # GAP-2a: LangForce is a BSL addition NOT in 9Router. Gate off for
            # Gemini-path requests so the payload matches 9Router exactly.
            if not client_wants_gemini:
                internal_request.messages = inject_glm_language_forcing(internal_request.messages, _model_id)
        except Exception as e:
            print(f"Efficiency middleware error (non-blocking): {e}")

    # AgentRouter-family NFKD transcode (live 2026-08-22; family-wide 2026-08-27):
    # AR returns 400 content-blocked on PRECOMPOSED Vietnamese codepoints
    # (U+1EA0..U+1EF9, U+0110/U+0111) anywhere in the request body. NFKD
    # decomposition rewrites those into base letter + combining mark, which AR
    # accepts. Covers the whole agentrouter* family (agentrouter, agentrouter-o).
    # Other providers are untouched. Transcode in place and log only when
    # something actually changed.
    try:
        _ar_changed, _ar_summary = agentrouter_nfkd_transcode(
            provider_name, internal_request.messages
        )
        # Also transcode the request-level system prompt (str or list of
        # {type, text} content blocks) when present. SAME FAMILY GATE as the
        # transcode above — before 2026-08-27 these blocks ran UNGATED for
        # every provider, silently NFKD-mutating non-AR payloads.
        if _is_agentrouter_family(provider_name):
            _ar_sys = getattr(internal_request, "system", None)
            if _ar_sys is not None:
                if isinstance(_ar_sys, str):
                    _n = unicodedata.normalize("NFKD", _ar_sys)
                    if _n != _ar_sys:
                        internal_request.system = _n
                        _ar_changed = True
                        _ar_summary = "nfkd:sys"
                elif isinstance(_ar_sys, list):
                    for block in _ar_sys:
                        if isinstance(block, dict) and "text" in block:
                            t = block["text"]
                            if isinstance(t, str):
                                n = unicodedata.normalize("NFKD", t)
                                if n != t:
                                    block["text"] = n
                                    _ar_changed = True
                                    _ar_summary = "nfkd:sys"
            # Transcode tool description strings when tools are present.
            _ar_tools = getattr(internal_request, "tools", None)
            if _ar_tools is not None:
                for tool in _ar_tools:
                    if isinstance(tool, dict):
                        f = tool.get("function") or tool
                        d = f.get("description")
                        if isinstance(d, str):
                            n = unicodedata.normalize("NFKD", d)
                            if n != d:
                                f["description"] = n
                                _ar_changed = True
                                _ar_summary = "nfkd:tools"
        if _ar_changed:
            print(
                f"[AgentRouter-VN] NFKD transcoded {provider_name}/{target_model} {_ar_summary}",
                flush=True,
            )
    except Exception as _ar_err:
        print(f"[AgentRouter-VN] transcode failed (fail-open): {_ar_err}", flush=True)

    # Apply Static-First sorting to maximize cache hits (gated by tools.caching_static_sort)
    internal_request = PromptCachingAdapter.apply_static_first_sort(internal_request, tools_config=config.get("tools", {}))

    # RC-1: Attach transient tool-batching nudge strictly AFTER static-first sort
    # (non-hoisted tail user block, auto-skipped >= 16k tokens, default OFF on
    # native KV-cache providers unless tools.tail_batch_nudge is explicitly True).
    if _is_non_probe_eff:
        try:
            _tools_eff_cfg = config.get("tools", {}) or {}
            _tail_nudge_cfg = _tools_eff_cfg.get("tail_batch_nudge")
            internal_request.messages = inject_tool_batching_tail(
                internal_request.messages,
                internal_request.model or "",
                enabled=(_tail_nudge_cfg is not False),
                provider_name=provider_name,
                allow_cached_providers=(_tail_nudge_cfg is True),
            )
        except Exception as e:
            print(f"Tail tool-batching middleware error (non-blocking): {e}")

    # Select an active connection (connection-aware when model metadata
    # advertises which connection indexes can serve it). Falls back to the
    # legacy single-key / random-choice path when metadata is absent.
    # Kiro auto-import: lazily pull a connection from the AWS SSO cache so the
    # selection loop below sees it. Idempotent — no-op if connections exist.
    if provider_name == 'kiro':
        from app import oauth as _oauth_mod
        try:
            if await _oauth_mod.try_auto_import_kiro():
                # The import persisted a new connection through the standard
                # config-swap path, which REPLACED the global config object.
                # This frame's local `config` is now a stale pre-import
                # snapshot and would still see zero kiro connections —
                # re-read the canonical store so THIS request (the one that
                # triggered the import) routes on the fresh config too.
                config = cs_get_config()
        except Exception as _ai_exc:
            # Fail-open: never break routing on auto-import.
            print(f"[OAuth] Kiro auto-import failed (fail-open): {_ai_exc}", flush=True)
    _breaker = get_breaker()

    # MULTI-KEY FAILOVER (2026-08-22): on an in-flight combo/leaf retry the
    # connection just failed for THIS request (quota/auth/429), so the key must
    # not be re-picked while the same provider is retried. The breaker cannot be
    # relied on here: it may be disabled in config, and it records the outcome
    # only AFTER this frame has already re-resolved (mid-race). So the request
    # carries its own tried-set and the resolver filters on it, which keeps
    # connection_indexes / round_robin / breaker semantics intact.
    _tried_conns = (_retry_state or {}).get("tried_conns") or {}
    _leaf_tc_key = f"{provider_name}/{target_model}"
    if _leaf_tc_key in _tried_conns:
        _tried_idx = set(_tried_conns[_leaf_tc_key] or ())
    else:
        _tried_idx = set(_tried_conns.get(provider_name) or ())

    active_conn, _active_conn_index = resolve_active_connection(
        config, provider_name, target_model, breaker=_breaker,
        exclude_indexes=_tried_idx or None,
    )
    # D2 cache-aware tiebreak (tools.cache_aware_routing, default OFF): among
    # connections the resolver treats as interchangeable (same eligibility,
    # top-first mode), prefer the warmer cache-telemetry entry. Health gate,
    # connection_indexes authorization, key-failover exclusions and
    # round-robin rotation are NEVER overridden; OFF or cold tracker returns
    # None so the resolver pick stands unchanged. Fail-open: never breaks
    # routing.
    if active_conn is not None:
        _warm = pick_warmest_connection(
            provider_config, provider_name, target_model, breaker=_breaker,
            exclude_indexes=_tried_idx or None, tools_config=config.get("tools", {}),
        )
        if _warm is not None:
            active_conn, _active_conn_index = _warm
    if active_conn is not None and _tried_idx:
        print(
            f"[KeyFailover] {provider_name}/{target_model}: tried conn idx(es) "
            f"{sorted(_tried_idx)}, now using idx={_active_conn_index}",
            flush=True,
        )
    elif active_conn is None and _tried_idx:
        # Every eligible key for this leaf has already been attempted on this
        # request. Re-pick WITHOUT the filter rather than failing hard: the
        # duplicate attempt fails the same way and the combo chain advances,
        # which is exactly the pre-failover behaviour. Returning None here
        # would instead surface "no active connections" (HTTP 500) and skip
        # the remaining chain entries.
        print(
            f"[KeyFailover] {provider_name}/{target_model}: all eligible keys "
            f"{sorted(_tried_idx)} exhausted for this request — falling back to "
            f"normal selection so the combo chain can advance",
            flush=True,
        )
        active_conn, _active_conn_index = resolve_active_connection(
            config, provider_name, target_model, breaker=_breaker
        )

    if active_conn is None:
        # Fallback to legacy structure if present
        if "api_key" in provider_config and "base_url" in provider_config:
            active_conn = provider_config
        else:
            return JSONResponse({"error": f"Provider {provider_name} has no active connections"}, status_code=500)

    # Active-key tracking: remember which connection this request was
    # dispatched on so the admin UI can show which key is serving now.
    # Recorded at selection time (before upstream answers) so long streams
    # stay visible while in-flight. Fail-open: never affect the proxy path.
    if _breaker is not None and _active_conn_index is not None:
        try:
            _breaker.record_selection(provider_name, target_model, _active_conn_index)
        except Exception:
            pass

    # Resolve base_url — connection base_url → provider base_url → PROVIDER_DEFAULT_URLS
    resolved_base_url = (active_conn.get('base_url') or '').rstrip('/')
    if not resolved_base_url:
        resolved_base_url = (provider_config.get('base_url') or '').rstrip('/')
    if not resolved_base_url:
        resolved_base_url = PROVIDER_DEFAULT_URLS.get(provider_name, '').rstrip('/')
    if not resolved_base_url:
        return JSONResponse({"error": f"No base URL configured for provider '{provider_name}'. Please set one in the admin panel."}, status_code=500)
    if resolved_base_url.startswith("http://localhost:"):
        resolved_base_url = "http://127.0.0.1:" + resolved_base_url[len("http://localhost:"):]

    # ── OAuth Token Refresh (systemic fix for recurring 401 loop) ────────
    # Every OAuth provider's access_token expires (~1h). Previously BSL used
    # the stored token blindly with no refresh, causing 401 loops. Now we
    # call ensure_fresh_token which checks expiry and refreshes if needed.
    _fresh_token = stored_api_key = active_conn.get('api_key') or active_conn.get('access_token') or ''
    if (active_conn.get('token_type') == 'oauth' or active_conn.get('refresh_token') or active_conn.get('access_token')) and (stored_api_key or active_conn.get('refresh_token')):
        try:
            _fresh_token = await ensure_fresh_token(
                provider_name, active_conn, provider_config
            )
        except Exception as _refresh_exc:
            print(f"[BSL] Token refresh failed for {provider_name}: {_refresh_exc}", flush=True)
            # Fail-open: use the stored token; 401-retry below will handle it
            _fresh_token = stored_api_key

    # ── Authenticity gate (config-gated, fail-open — 2026-10-02) ────────────
    # Probes the upstream to verify it serves the claimed model family.
    # Default OFF (authenticity.enabled). NEVER blocks production traffic on
    # gate failure: any exception → skip verdict, request proceeds.
    _auth_cfg = config.get("authenticity") or {}
    if _auth_cfg.get("enabled", False):
        try:
            from app.authenticity.gate import authenticity_check
            _auth_verdict = await authenticity_check(
                model_id=target_model,
                endpoint_base=resolved_base_url,
                api_key=_fresh_token,
                config=_auth_cfg,
            )
            # New reality taxonomy: "substitution" = a DIFFERENT family is being
            # served than claimed (the only verdict that warrants a hard block).
            # "downgrade" = real family, lower sub-version → warn, don't block.
            if _auth_verdict.verdict == "substitution" and _auth_cfg.get("fail_action", "block") == "block":
                return JSONResponse(
                    status_code=502,
                    content={
                        "error": {
                            "message": "Model authenticity verification failed",
                            "model": target_model,
                            "verdict": _auth_verdict.verdict,
                            "identified_as": _auth_verdict.identified_as,
                            "confidence_level": _auth_verdict.confidence_level,
                        }
                    },
                )
            elif _auth_verdict.verdict == "downgrade" and _auth_cfg.get("fail_action", "block") == "block":
                print(f"[AUTH] downgrade detected for {target_model}: "
                      f"identified_as={_auth_verdict.identified_as} "
                      f"({_auth_verdict.confidence_level})", flush=True)
        except Exception as _auth_exc:
            print(f"[AUTH] gate failed (fail-open): {_auth_exc}", flush=True)

    headers = {
        **_auth_headers_for_key(_fresh_token),
        "Content-Type": "application/json",
        # Prevent upstream from returning gzip-compressed SSE. httpx's
        # aiter_raw() yields compressed bytes without decompressing, which
        # crashes chunk.decode("utf-8") on gzip magic bytes (0x1f 0x8b).
        # "identity" forces plain-text responses from all providers.
        "Accept-Encoding": "identity",
    }

    # ── Anti-Detection: Spoof User-Agent for strict providers ──────────────
    # Replace the default httpx User-Agent with authentic per-provider values
    # so strict providers (Claude, Antigravity, Codex, Kiro) cannot detect
    # BSL Router by its transport fingerprint.
    _stealth_ua = _STEALTH_USER_AGENTS.get(provider_name)
    if _stealth_ua:
        headers["User-Agent"] = _stealth_ua

    # ── Provider-Specific Headers (Kiro / Grok CLI / Codex) ────────────────
    # Extracted to _inject_provider_headers so 401-retry paths can re-inject
    # after token refresh. Without this, Codex loses ChatGPT-Account-ID and
    # Grok loses version headers on retry, causing silent fallback failures.
    _inject_provider_headers(headers, provider_name, active_conn, provider_config)
    
    # ── Phase 2: Provider Profile Registry ──────────────────────
    # Resolve provider profile from the registry — replaces hardcoded
    # if/else provider_name branches with declarative profiles.
    _profile = get_profile(provider_name, provider_config)
    _is_anthropic_fmt = is_anthropic_compatible(_profile)

    if _is_anthropic_fmt:
        upstream_payload = UniversalNormalizer.normalize_to_anthropic(internal_request)
        # D2 prompt_cache_key passthrough: the Anthropic egress payload is
        # built from scratch and drops extra fields; restore the caller's key
        # (no generation, no overwrite — see caching.propagate_prompt_cache_key).
        upstream_payload = propagate_prompt_cache_key(upstream_payload, internal_request)
        # GLM Parallel Tool Guard: GLM-5.x drops args in multi-tool_use
        # batches on the Anthropic wire. Inject disable_parallel_tool_use
        # at the final upstream payload (canonical round-trip strips it).
        upstream_payload = apply_glm_parallel_guard(
            upstream_payload, target_model, config.get("tools", {})
        )
        # Apply prompt caching only to first-party Anthropic (allows_anthropic_beta)
        if _profile.allows_anthropic_beta:
            upstream_payload = PromptCachingAdapter.apply_provider_caching(upstream_payload, provider_name, target_model, tools_config=config.get("tools", {}), obs=obs)
            headers["anthropic-version"] = "2023-06-01"
            # Merge, don't clobber: a claude_code header_profile may already carry
            # oauth/interleaved-thinking betas that the upstream gate requires.
            _existing_beta = headers.get("anthropic-beta", "")
            _cache_beta = "prompt-caching-2024-07-31"
            if _existing_beta and _cache_beta not in _existing_beta:
                headers["anthropic-beta"] = f"{_existing_beta},{_cache_beta}"
            else:
                headers["anthropic-beta"] = _cache_beta
        else:
            # Anthropic-compatible providers (GLM-anthropic, etc):
            # Re-inject cache_control breakpoints extracted from the original
            # Anthropic request. Without this, the OpenAI round-trip strips all
            # cache_control tags, reducing cache hits to ~0.3%.
            if _cache_breakpoints:
                upstream_payload = UniversalNormalizer.reinject_cache_control(
                    upstream_payload, _cache_breakpoints
                )
                # Log for diagnostic visibility (Bug A investigation)
                bp_count = len(_cache_breakpoints)
                sys_bp = sum(1 for bp in _cache_breakpoints if bp.get("location") == "system")
                msg_bp = sum(1 for bp in _cache_breakpoints if bp.get("location") == "message")
                print(
                    f"[CacheControl] Re-injected {bp_count} breakpoints "
                    f"(system={sys_bp}, messages={msg_bp}) for {provider_name}/{target_model}",
                    flush=True,
                )
            else:
                upstream_payload = PromptCachingAdapter.apply_provider_caching(
                    upstream_payload,
                    "anthropic",
                    target_model,
                    tools_config=config.get("tools", {}),
                    obs=obs,
                )
            # Send version header, no beta (Anthropic-compatible upstreams)
            if _profile.requires_anthropic_version:
                headers["anthropic-version"] = "2023-06-01"
        if _is_fel_v7_pass2_dispatch:
            apply_pass2_prompt_cache_isolation(upstream_payload, provider_name=provider_name, target_model=target_model)

        # Phase 3: Reasoning Policy Engine — inject thinking config.
        # Prefer per-model field written by UI, fallback to legacy config.yaml map.
        _is_auth_probe = bool(
            request is not None
            and (request.headers.get("x-bsl-authenticity-probe") or "").strip() == "1"
        )
        _auth_thinking_hdr = (
            (request.headers.get("x-bsl-authenticity-thinking") or "").strip().lower()
            if request is not None else ""
        )
        _probe_req_mt = int(getattr(internal_request, "max_tokens", 0) or 0)
        _auth_thinking_off = bool(
            _is_auth_probe and (
                _auth_thinking_hdr == "off"
                or (_auth_thinking_hdr == "" and 0 < _probe_req_mt < 2048)
            )
        )
        model_entry_thinking = None
        for m in provider_config.get("models", []):
            if m.get("id") == target_model:
                model_entry_thinking = m.get("thinking")
                break
        thinking_setting = model_entry_thinking or provider_config.get('thinking_config', {}).get(target_model, 'off')
        if _is_auth_probe:
            if _auth_thinking_off:
                thinking_setting = "off"
            elif _auth_thinking_hdr in ("minimal", "low", "medium", "high", "xhigh", "max"):
                thinking_setting = _auth_thinking_hdr
            elif str(thinking_setting).lower() in ("max", "xhigh", "high", "auto"):
                thinking_setting = "low"
        upstream_payload = apply_thinking_to_anthropic_payload(
            upstream_payload, target_model, provider_name, thinking_setting
        )
        if _is_auth_probe and _auth_thinking_off:
            upstream_payload.pop("thinking", None)
            upstream_payload.pop("output_config", None)
    else:
        _is_auth_probe = bool(
            request is not None
            and (request.headers.get("x-bsl-authenticity-probe") or "").strip() == "1"
        )
        _auth_thinking_hdr = (
            (request.headers.get("x-bsl-authenticity-thinking") or "").strip().lower()
            if request is not None else ""
        )
        _probe_req_mt = int(getattr(internal_request, "max_tokens", 0) or 0)
        _auth_thinking_off = bool(
            _is_auth_probe and (
                _auth_thinking_hdr == "off"
                or (_auth_thinking_hdr == "" and 0 < _probe_req_mt < 2048)
            )
        )
        # For OpenAI and Gemini (via OpenAI compat), just dump the model back to dict
        upstream_payload = internal_request.model_dump(exclude_none=True)
        upstream_payload = propagate_prompt_cache_key(upstream_payload, internal_request)
        # Strip side-channel fields that should never reach upstream providers
        upstream_payload.pop("_bsl_cache_breakpoints", None)
        # Anthropic top-level system must never ride the OpenAI wire
        # (x5m5x 400: 未知请求字段：system).
        upstream_payload = _fold_top_level_system_into_messages(upstream_payload)
        # OpenAI-wire hygiene (2026-12-01, live numes.ai kimi-k3 502 fix):
        # Degrade orphaned `role: "tool"` messages (no preceding matching
        # assistant.tool_calls[].id) into `role: "user"` and backfill missing
        # `type: "text"` on list-content text blocks. Zero-mutation no-op on
        # valid paired conversations.
        upstream_payload = _sanitize_openai_egress_messages(upstream_payload)
        # Qwen strict-template hygiene (live 2026-12-30 sybil/Qwen3.8-27B-FP8 400
        # "System message must be at the beginning."): static-first sort +
        # model-policy prefill can leave TWO leading system messages; Qwen
        # vLLM/SGLang chat templates accept only ONE. Merge the leading
        # system/developer run into a single system message. Qwen-gated,
        # zero-mutation elsewhere, fail-open.
        upstream_payload = merge_system_messages_for_strict_template(
            upstream_payload, provider_name, target_model, config.get("tools", {})
        )
        # Strict-gateway field hygiene runs at the FINAL serialization
        # boundary (_build_req below), NOT here: the single-writer reasoning
        # resolution (resolve_thinking) runs later in this function and the
        # DeepSeek contract (always_applies=True) re-injects `thinking` for
        # any explicit effort — an early strip here would be silently
        # undone (reviewer catch, 2026-12-31).

        # Apply prompt caching for OpenAI / compatible / Gemini paths
        upstream_payload = PromptCachingAdapter.apply_provider_caching(
            upstream_payload, provider_name, target_model, tools_config=config.get("tools", {}), obs=obs
        )
        if _is_fel_v7_pass2_dispatch:
            apply_pass2_prompt_cache_isolation(upstream_payload, provider_name=provider_name, target_model=target_model)

    # Adapter metadata is routing/response context, never a provider parameter.
    # ChatCompletionRequest(extra="allow") intentionally preserves unknown client
    # fields, so these must be removed explicitly at the provider-egress boundary.
    upstream_payload.pop("_bsl_original_model", None)
    upstream_payload.pop("_bsl_auth_probe", None)
    upstream_payload.pop("_bsl_refusal_safe_retry", None)
    upstream_payload.pop("_bsl_refusal_reprojection_count", None)
    upstream_payload.pop("_bsl_fel_constellation", None)
    upstream_payload.pop("x_antigravity_user_agent", None)
    upstream_payload.pop("x_gemini_tool_mode", None)
    _strip_bsl_internal_metadata(upstream_payload)

    # Kiro filter + context-window guard (app/middleware/kiro_filter_guard.py).
    # Runs on the final wire payload so it sees the real provider. Fail-open.
    _skip_kiro_guard = bool(
        request is not None
        and (request.headers.get("x-bsl-skip-kiro-guard") or "").strip() == "1"
    )
    _was_kiro_before_dispatch = bool(
        not _skip_kiro_guard and is_kiro_target(provider_name, target_model, config)
    )
    if not _skip_kiro_guard:
        upstream_payload = apply_kiro_egress_guards(upstream_payload, provider_name, target_model, config)

    # ── FEL-2a EGRESS: faithful-execution directives (tools.fel, default OFF).
    # Payload is final for its native wire shape here (after the caching
    # adapters, before the kiro/codex protocol transforms) and provider+model
    # are known. Ineligible/disabled → apply_fel_directives returns the SAME
    # object untouched (zero mutation); eligible → a NEW payload whose system
    # field carries the merged directive tail. FEL-3: the per-family gate
    # (tools.fel.families) also skips directives + downstream recovery/stream
    # classification for families the operator turned off — the leaf's
    # family tag rides request.state so later stages reuse it.
    _is_test_probe = bool((isinstance(body, dict) and body.get("_bsl_test_probe")) or _is_auth_probe)
    _fel_applied = False
    _fel_family_tag = detect_family(target_model, provider_name) if (_fel is not None and not _is_test_probe) else ""
    if _fel is not None and not _is_test_probe and _fel_family_enabled(config, _fel_family_tag):
        try:
            _fel_new_payload = apply_fel_directives(
                upstream_payload,
                model=target_model,
                provider=provider_name,
                fel=_fel,
                headers=dict(request.headers) if request is not None else None,
            )
            if _fel_new_payload is not upstream_payload:
                upstream_payload = _fel_new_payload
                _fel_applied = True
                if request is not None:
                    request.state.bsl_fel_family = _fel_family_tag
                    request.state.bsl_fel_applied = True
                fel_event("directives", model=target_model, provider=provider_name, details={
                    "wire": ("anthropic" if _is_anthropic_fmt else "openai-chat"),
                })
        except Exception as _fel_egress_err:
            print(f"[FEL] egress wiring failed (fail-open): {_fel_egress_err}", flush=True)

    # thought_signature hygiene (Gemini 3.1-Pro 400 fix, 2026-09-04):
    # inline keys are BSL-internal carriers for the antigravity lane only
    # (gemini ingress capture -> egress envelope re-emit). Strip them on
    # every other lane so strict upstreams never see unknown keys inside
    # tool_call dicts / tool-role messages. Fail-open: hygiene must never
    # break routing. No-op when the base URL is not resolvable yet.
    try:
        if (
            resolved_base_url
            and provider_name != "antigravity"
            and httpx.URL(resolved_base_url).host not in _ANTIGRAVITY_NATIVE_HOSTS
        ):
            from app.compat.adapters.antigravity_upstream import (
                strip_thought_signature_keys,
            )
            upstream_payload = strip_thought_signature_keys(upstream_payload)
    except Exception:
        pass

    # 9Router clean-egress parity: the Antigravity conversion may carry an
    # advisory reasoning_effort from Gemini's thinkingBudget, while BSL's model
    # config below injects the authoritative family-specific control. Clear all
    # inherited thinking variants first so providers receive exactly one form.
    # Preserve inbound client reasoning effort strictly for `bslforge/deepai-*`
    # BEFORE `strip_thinking` clears inherited Gemini/OpenAI/Anthropic thinking
    # fields, so explicit client `max`/`xhigh`/`high` reaches BSL Forge even when
    # the DeepAI model row uses `thinking: auto` or a `deepai-theos/*` alias.
    _is_bslforge_deepai = _is_bslforge_deepai_route(provider_name, target_model)
    _deepai_inbound_effort = ""
    if _is_bslforge_deepai and isinstance(upstream_payload, dict):
        _da_cand = upstream_payload.get("reasoning_effort")
        if not _da_cand and isinstance(upstream_payload.get("reasoning"), dict):
            _da_cand = upstream_payload["reasoning"].get("effort")
        if not _da_cand and isinstance(upstream_payload.get("output_config"), dict):
            _da_cand = upstream_payload["output_config"].get("effort")
        if not _da_cand and isinstance(upstream_payload.get("thinking"), dict):
            _da_th = upstream_payload["thinking"]
            _da_th_type = str(_da_th.get("type") or "").strip().lower()
            if _da_th_type in ("disabled", "off", "none", "false"):
                _da_cand = "off"
            else:
                _da_cand = _da_th.get("effort")
                if not _da_cand and (
                    _da_th_type in ("enabled", "adaptive")
                    or ("budget_tokens" in _da_th and _da_th.get("budget_tokens") is not None)
                ):
                    if "budget_tokens" in _da_th and _da_th.get("budget_tokens") is not None:
                        try:
                            _da_bt = int(_da_th.get("budget_tokens") or 0)
                            if _da_bt <= 0:
                                _da_cand = "off"
                            elif _da_bt <= 2048:
                                _da_cand = "low"
                            elif _da_bt <= 8192:
                                _da_cand = "medium"
                            elif _da_bt <= 16384:
                                _da_cand = "high"
                            elif _da_bt >= 32768:
                                _da_cand = "max"
                            else:
                                _da_cand = "xhigh"
                        except (TypeError, ValueError):
                            _da_cand = "high"
                    else:
                        _da_cand = "high"
        if isinstance(_da_cand, str):
            _da_norm = _da_cand.strip().lower()
            if _da_norm in (
                "none",
                "off",
                "no_think",
                "disabled",
                "minimal",
                "minimum",
                "min",
                "light",
                "low",
                "med",
                "mid",
                "medium",
                "high",
                "thinking",
                "enabled",
                "adaptive",
                "xhigh",
                "extra-high",
                "extra_high",
                "extra high",
                "max",
                "maximum",
                "ultra",
            ):
                _deepai_inbound_effort = _da_norm

    if client_wants_gemini:
        upstream_payload = strip_thinking(upstream_payload)

    # -----------------------------------------
    # Apply 9Router Backend Thinking Patch
    # -----------------------------------------
    import re
    f_val = f"{provider_name}/{target_model}".lower()
    
    thinking_suffix = "auto"
    _model_max_output_tokens = 0
    reasoning_mode = None       # GPT-5.6 (standard/pro) or Fable/Mythos (adaptive/enabled)
    reasoning_context = None    # GPT-5.6 reasoning.context (auto/current_turn/all_turns)
    _matched_model_cfg = False
    for m in provider_config.get("models", []):
        if m.get("id") == target_model:
            _matched_model_cfg = True
            thinking_suffix = str(m.get("thinking", "auto")).lower()
            reasoning_mode = m.get("reasoning_mode")
            reasoning_context = m.get("reasoning_context")
            _mmo = m.get("max_output_tokens", 0)
            if isinstance(_mmo, (int, float)) and _mmo > 0:
                _model_max_output_tokens = int(_mmo)
            break
    if _is_bslforge_deepai and not _matched_model_cfg and "/" in str(target_model or ""):
        _da_sub = str(target_model).strip()
        for _fp in ("bslforge/", "bsl-forge/", "chat2api/"):
            if _da_sub.lower().startswith(_fp):
                _da_sub = _da_sub[len(_fp) :].strip()
                break
        if "/" in _da_sub:
            _da_pfx, _da_slug = _da_sub.split("/", 1)
            if _da_pfx.strip().lower() in ("deepai-theos", "deepai-web", "deepai-paid", "deepai"):
                _da_sibling_id = f"deepai-free/{_da_slug}"
                for m in provider_config.get("models", []):
                    if m.get("id") == _da_sibling_id:
                        thinking_suffix = str(m.get("thinking", "auto")).lower()
                        reasoning_mode = m.get("reasoning_mode")
                        reasoning_context = m.get("reasoning_context")
                        _mmo = m.get("max_output_tokens", 0)
                        if isinstance(_mmo, (int, float)) and _mmo > 0:
                            _model_max_output_tokens = int(_mmo)
                        break

    # Combo-level per-entry thinking override takes precedence over provider default.
    if combo_thinking_override:
        thinking_suffix = str(combo_thinking_override).lower()
    elif (
        _is_bslforge_deepai
        and _deepai_inbound_effort
        and thinking_suffix not in ("off", "none", "false", "disable", "disabled")
    ):
        _da_is_disable = _deepai_inbound_effort in ("none", "off", "no_think", "disabled")
        _da_is_ceil_upgrade = _deepai_inbound_effort in (
            "xhigh",
            "extra-high",
            "extra_high",
            "extra high",
            "max",
            "maximum",
            "ultra",
        ) and thinking_suffix in ("low", "medium", "high")
        if (
            not client_wants_gemini
            or thinking_suffix in ("auto", "")
            or _da_is_disable
            or _da_is_ceil_upgrade
        ):
            thinking_suffix = "off" if _da_is_disable else _deepai_inbound_effort
    elif not client_wants_gemini and isinstance(body, dict):
        # Honor explicit client opt-out / low-effort cap on direct (non-combo) OpenAI/Anthropic
        # calls so model-level `thinking: max` / `enable` never forces slow extended reasoning
        # onto fast JSON/vision callers that explicitly requested `none`/`off`/`minimal`/`low`.
        _raw_cli_re = body.get("reasoning_effort")
        if not _raw_cli_re and isinstance(body.get("reasoning"), dict):
            _raw_cli_re = body["reasoning"].get("effort")
        _cli_re_norm = str(_raw_cli_re).strip().lower() if isinstance(_raw_cli_re, str) else ""
        _raw_cli_th = body.get("thinking")
        _cli_th_disabled = (
            isinstance(_raw_cli_th, dict)
            and str(_raw_cli_th.get("type") or "").strip().lower() in ("disabled", "off", "none", "false")
        )
        if _cli_th_disabled or _cli_re_norm in ("off", "none", "false", "disable", "disabled", "no_think"):
            thinking_suffix = "off"
            reasoning_mode = None
            reasoning_context = None
        elif _cli_re_norm in ("minimal", "low") and thinking_suffix in (
            "max",
            "xhigh",
            "high",
            "medium",
            "enable",
            "enabled",
            "adaptive",
            "auto",
            "",
        ):
            thinking_suffix = _cli_re_norm
    if _is_test_probe and provider_name == "codex":
        thinking_suffix = "low"
    if _is_auth_probe:
        if _auth_thinking_off:
            thinking_suffix = "off"
            reasoning_mode = None
            reasoning_context = None
        elif _auth_thinking_hdr in ("minimal", "low", "medium", "high", "xhigh", "max"):
            thinking_suffix = _auth_thinking_hdr
        elif thinking_suffix in ("max", "xhigh", "high", "medium", "auto"):
            thinking_suffix = "low"
    # Never force thinking_suffix -> "off" on uncensored / 32K lanes: lines 1792-1809
    # already clamp max_tokens to fit `30720 - prompt_tokens`, preserving the user's
    # configured reasoning effort (`max`/`xhigh`/`high`) on complex multi-step tasks.

    # Thinking config actually applied — recorded on every request log entry so
    # the console shows which reasoning knobs a call ran with. For gpt-5.6-sol
    # and similar this includes reasoning_mode / reasoning_context in addition
    # to effort. Fail-open: logging must never break routing.
    try:
        thinking_info = {"effort": thinking_suffix}
        if reasoning_mode:
            thinking_info["reasoning_mode"] = reasoning_mode
        if reasoning_context:
            thinking_info["reasoning_context"] = reasoning_context
    except Exception:
        thinking_info = None
            
    # Model contract detection now lives in app/compat/families/. Each
    # contract owns its own detector and an explicit priority, so behavior
    # no longer depends on the physical order of an elif chain.
    # Qwen's max_tokens hard cap below asks the registry rather than
    # re-declaring a local regex.
    is_qwen = matches_contract(f_val, "qwen")
    is_deepseek = matches_contract(f_val, "deepseek-v4") or "deepseek" in (f_val or "").lower()
    
    # ── max_tokens budget ──
    # Two modes:
    # 1. Budget OFF (default): floor = 65535 — every request gets at least
    #    65535 tokens. 65535 (not 65536) because Qwen API hard-caps at 65535;
    #    a floor of 65536 would trigger 400 on every Qwen-routed request.
    #    The floor still raises clients asking for less (anti-truncation).
    # 2. Budget ON: ``tools.max_tokens_budget`` is the hard ceiling. Requests
    #    declaring a higher max_tokens are REJECTED with 400 before leaving
    #    the router. The floor no longer raises. The quality-gate retry
    #    ceiling is also clamped to the budget (see _mt_budget_cap below).
    _mt_enabled = bool(config.get("tools", {}).get("max_tokens_budget_enabled", False))
    _client_mt = _safe_int(
        upstream_payload.get("max_tokens")
        if upstream_payload.get("max_tokens") is not None
        else upstream_payload.get("max_completion_tokens"),
        0,
    )

    if _mt_enabled:
        _mt_budget = int(config.get("tools", {}).get("max_tokens_budget", 65535))
        _mt_budget = max(1024, min(_mt_budget, 65535))
        _mt_budget_cap = _mt_budget
        if _client_mt > _mt_budget:
            return JSONResponse(
                {
                    "error": {
                        "message": (
                            f"max_tokens={_client_mt} exceeds the active token budget "
                            f"({_mt_budget}). Lower max_tokens to at most {_mt_budget} "
                            f"or disable the budget in Tools → Token Budget."
                        ),
                        "type": "budget_exceeded",
                    }
                },
                status_code=400,
            )
        upstream_payload["max_tokens"] = min(_client_mt or _mt_budget, _mt_budget)
        if _model_max_output_tokens > 0:
            upstream_payload["max_tokens"] = min(
                upstream_payload["max_tokens"], _model_max_output_tokens
            )
    else:
        _mt_budget_cap = 65535
        if _is_auth_probe:
            if _auth_thinking_off:
                _mt_floor = _client_mt if _client_mt > 0 else 2048
            else:
                _mt_floor = _client_mt if _client_mt > 0 else 4096
        else:
            _mt_floor = int(config.get("tools", {}).get("max_tokens_floor", 65535))
        if _model_max_output_tokens > 0:
            upstream_payload["max_tokens"] = min(max(_client_mt, _mt_floor), _model_max_output_tokens)
        else:
            upstream_payload["max_tokens"] = max(_client_mt, _mt_floor)

    # Qwen API hard-caps max_tokens at 65535. Apply after both budget and
    # floor paths converge; leave all other providers unchanged.
    if is_qwen and int(upstream_payload.get("max_tokens", 0) or 0) > 65535:
        upstream_payload["max_tokens"] = 65535
    if _is_32k_uncensored_lane and not _is_auth_probe:
        try:
            from app.middleware.compaction import (
                UNCENSORED_32K_MAX_OUTPUT_CAP_TOKENS,
                UNCENSORED_32K_HARD_WINDOW_TOKENS,
            )
            _avail_32k_out = max(
                2048,
                min(
                    UNCENSORED_32K_MAX_OUTPUT_CAP_TOKENS,
                    UNCENSORED_32K_HARD_WINDOW_TOKENS - max(0, _uncensored_32k_est_prompt_tokens),
                ),
            )
            _cur_mt_32k = int(upstream_payload.get("max_tokens", 0) or 0)
            if _cur_mt_32k > _avail_32k_out:
                upstream_payload["max_tokens"] = _avail_32k_out
        except Exception:
            pass
        
    if provider_name == 'kiro':
        # Kiro CodeWhisperer protocol: transform OpenAI payload → AWS JSON body
        # Pass the connection's profileArn (required by Kiro's /generateAssistantResponse).
        upstream_payload = kiro_adapter.openai_to_kiro(
            upstream_payload,
            profile_arn=((active_conn.get('provider_data') or {}).get('profileArn')),
        )
        headers["x-amz-target"] = "CodeWhisperer.GenerateAssistantResponse"
        headers["Content-Type"] = "application/x-amz-json-1.0"

    if _is_responses_provider(provider_name, provider_config):
        # Codex Responses-API protocol: transform OpenAI payload → Responses body.
        # Codex upstream MUST always receive stream:true + store:false; the
        # egress layer below buffers SSE for non-stream clients.
        #
        # RETENTION SCOPE (store:false): the Responses-wire body is built ONLY
        # here in openai_to_responses — there is no shared Responses body
        # assembly path. The "openai-responses" format string used elsewhere
        # is a dialect label, not a body builder, so store:false enforcement
        # is codex-only by construction. Generalizing it to non-codex
        # providers would require inventing a shared Responses assembler that
        # does not exist; per the retention-headers spec, we do NOT invent
        # one. A provider that needs store:false on a non-codex Responses
        # upstream must opt in explicitly via `retention_store: true` is NOT
        # honored here (no shared path); instead such gateways expose a
        # proprietary zero-retention header via the `retention_headers`
        # provider-config key handled in _inject_provider_headers.
        if thinking_suffix and thinking_suffix not in ("auto", "off", ""):
            upstream_payload.setdefault("reasoning_effort", thinking_suffix)
        upstream_payload = codex_adapter.openai_to_responses(upstream_payload)
        headers["Content-Type"] = "application/json"

    # ── Reasoning resolution: SINGLE WRITER ──────────────────────────
    # Every thinking/reasoning field is written here and nowhere else.
    # Contract selection, effort vocabulary, forbidden-parameter strips
    # and sampling-param sanitization all live in app/compat/families/,
    # one file per vendor, each contract carrying an explicit priority.
    #
    # The returned provenance records which contract and which rule set
    # each field, so a request log names the exact file to edit instead
    # of requiring a trace through a multi-branch cascade.
    upstream_payload, _thinking_prov = resolve_thinking(
        upstream_payload,
        f_val,
        thinking_suffix,
        reasoning_mode=reasoning_mode,
        reasoning_context=reasoning_context,
        wire_format=provider_config.get("format", "openai"),
    )
    if _is_bslforge_deepai and thinking_suffix in ("off", "none", "false", "disable", "disabled"):
        # BSL Forge `deepai.py` defaults omitted effort on Opus/Sonnet/GLM to `"low"`;
        # stamp explicit `"none"` strictly on `bslforge/deepai-*` so explicit `off` is honored.
        upstream_payload["reasoning_effort"] = "none"
    if provider_name == "kiro":
        # CodeWhisperer /generateAssistantResponse rejects root-level thinking/reasoning_effort
        upstream_payload.pop("thinking", None)
        upstream_payload.pop("reasoning_effort", None)
        upstream_payload.pop("output_config", None)

    # Attach provenance to the request log. Fail-open: diagnostics must
    # never break routing.
    try:
        if thinking_info is not None and _thinking_prov.records:
            thinking_info["resolved_by"] = _thinking_prov.summary()
            thinking_info["provenance"] = _thinking_prov.as_list()
    except Exception:
        pass

    # ── Degenerate-output guard: pre-egress effort cap (Lane 1) ────────
    # vsllm-r gpt upstream returns HTTP 200 with 9-112 tokens of reasoning
    # rubble when input is 42k-63k tokens AND effort is xhigh/max. Cap the
    # resolved effort to "high" for that failure class BEFORE the payload
    # leaves. Runs AFTER resolve_thinking (single writer) so it caps the
    # already-resolved value; nested reasoning.effort is kept in sync for
    # reseller channels that read the container instead of the scalar.
    # Fail-open: any error here must never break routing.
    try:
        _dog_cfg = _degenerate_guard_config(config)
        if _dog_cfg.get("enabled", True):
            try:
                from app.middleware.compaction import _count_tokens as _dog_count
                _dog_input_tokens = _dog_count(internal_request.messages)
            except Exception:
                _dog_input_tokens = 0
            _dog_cap = _degenerate_effort_cap_decision(
                target_model,
                provider_name,
                provider_config.get("format", "openai"),
                upstream_payload.get("reasoning_effort"),
                _dog_input_tokens,
                _dog_cfg,
            )
            if _dog_cap:
                if "input" not in upstream_payload:
                    upstream_payload["reasoning_effort"] = _dog_cap["to"]
                _dog_reasoning = upstream_payload.get("reasoning")
                if isinstance(_dog_reasoning, dict):
                    _dog_reasoning["effort"] = _dog_cap["to"]
                if thinking_info is not None:
                    thinking_info["effort_cap"] = _degenerate_effort_telemetry(_dog_cap)
                print(
                    f"[DegenerateGuard] {f_val} input ~{_dog_cap['input_tokens']} tokens "
                    f"(>={_dog_cap['floor']}): effort {_dog_cap['from']} -> {_dog_cap['to']} "
                    f"[tier={_dog_cap.get('tier_floor', _dog_cap['floor'])}] "
                    f"[model={_dog_cap.get('model', '')}] "
                    f"(degenerate-output prevention, Lane 1)",
                    flush=True,
                )
    except Exception as _dog_err:
        print(f"[DegenerateGuard] effort cap failed (fail-open): {_dog_err}", flush=True)

    # -----------------------------------------
    # Apply Dynamic Thinking Squeeze
    # If enabled and input context is near the model ceiling, cap budget_tokens
    # to the configured squeeze value (default 1024) to prevent context-too-large errors.
    t_cfg = config.get("tools", {})
    if t_cfg.get("output_thinking_squeeze", True):
        from app.middleware.compaction import _count_tokens
        input_token_estimate = _count_tokens(internal_request.messages)
        squeeze_threshold = int(t_cfg.get("compaction_threshold", 48000))
        squeeze_target = int(t_cfg.get("output_thinking_squeeze_tokens", 1024))
        if input_token_estimate >= squeeze_threshold:
            # Cap any budget_tokens already set to squeeze_target
            if "thinking" in upstream_payload and isinstance(upstream_payload["thinking"], dict):
                current_b = upstream_payload["thinking"].get("budget_tokens", 0)
                if current_b > squeeze_target:
                    upstream_payload["thinking"]["budget_tokens"] = squeeze_target
                    print(f"[ThinkingSqueeze] Capped budget_tokens {current_b} → {squeeze_target} (input ~{input_token_estimate} tokens)")
            # Gemini native: generationConfig.thinkingConfig.thinkingBudget
            _gc = upstream_payload.get("generationConfig")
            if isinstance(_gc, dict):
                _tc = _gc.get("thinkingConfig")
                if isinstance(_tc, dict) and "thinkingBudget" in _tc:
                    current_b = _tc.get("thinkingBudget", 0)
                    if isinstance(current_b, int) and current_b > squeeze_target:
                        _tc["thinkingBudget"] = squeeze_target
                        print(f"[ThinkingSqueeze] Capped Gemini thinkingBudget {current_b} to {squeeze_target} (input ~{input_token_estimate} tokens)")
    # -----------------------------------------
    # Request-scoped ephemeral 16384 max_tokens fallback on Pass 2+ after a
    # Cloudflare/timeout/503 outage (runs AFTER ThinkingSqueeze so squeezed
    # budget_tokens allows full reduction to 16384; resets next fresh call).
    try:
        _fb_applied_mt = _apply_request_scoped_fallback_max_tokens(
            upstream_payload,
            provider_name,
            _retry_state,
            model_max_output_tokens=_model_max_output_tokens,
            wire_format=provider_config.get("format", "openai"),
        )
        if _fb_applied_mt is not None:
            print(
                f"[OutageFallback] {provider_name}/{target_model} applied request-scoped "
                f"max_tokens={_fb_applied_mt} (next fresh call resets to default)",
                flush=True,
            )
    except Exception as _fb_mt_err:
        print(f"[OutageFallback] max_tokens fallback failed (fail-open): {_fb_mt_err}", flush=True)
    # -----------------------------------------

    # ── Output Intent-Driven Format Enforcement ──────────────────
    # When enabled, scans the last user message for explicit output format
    # directives (JSON, table, code, bullet list, etc.) and injects a system
    # prompt augmentation to strictly enforce the detected format.
    # This is a secondary defense alongside response_format injection.
    # GAP-2b: IntentDriven is a BSL addition NOT in 9Router. Gate off for
    # Gemini-path requests so the payload matches 9Router exactly.
    # GAP-2c (2026-08-25): codex payloads are already converted to the Responses
    # wire (input/instructions) at this point. The intent block injects a
    # top-level `system` key and then folds it into a CREATED `messages` list —
    # Codex rejects `messages` with 400 "Unsupported parameter: messages"
    # (evidence: News-LLM > codex/gpt-5.6-terra 400 at 412ms, 2026-08-25).
    if t_cfg.get("output_intent_driven", False) and not client_wants_gemini and not _is_responses_provider(provider_name, provider_config):
        try:
            intent = _detect_output_intent(internal_request.messages)
            if intent:
                upstream_payload = _inject_intent_format_block(upstream_payload, intent)
                # OpenAI wire: ensure we did not leave a top-level system key
                if not _is_anthropic_fmt:
                    upstream_payload = _fold_top_level_system_into_messages(upstream_payload)
                print(f"[IntentDriven] Detected format intent '{intent}' - injected enforcement block", flush=True)
        except Exception:
            pass  # Fail-open: never break the proxy for a format detection error

    # Handle streaming vs non-streaming
    is_stream = internal_request.stream

    # Streaming anti-stop (S3-streaming): tap raw upstream bytes for
    # finish_reason="length"/"max_tokens"/"MAX_TOKENS" and splice ONE
    # continuation stream before the client sees stream end. Scoped to
    # Qwen3.8-Max (65535 cap) and DeepSeek V4 (thinking:max / 32K cap),
    # opt-in via tools.stream_anti_stop, fail-open by construction.
    _stream_anti_stop = (
        bool(t_cfg.get("stream_anti_stop", False))
        and is_stream
        and (is_qwen or is_deepseek)
    )
    _cont_state = {"used": False}
    # `accumulate` is decoupled from the `enabled` splice gate: every STREAM
    # taps text into partial_text (capped, fail-open) even when anti-stop is
    # off, so usage backfill sees real delivered text for non-Qwen providers
    # (mintrouter/* in/out=0/0). Non-stream requests keep accumulation off.
    _detector = StreamTruncationDetector(f_val, enabled=_stream_anti_stop, accumulate=is_stream)

    def _detector_has_visible_body(_det: Any) -> bool:
        if _det is None:
            return False
        _vc = getattr(_det, "visible_chars", None)
        if _vc is not None:
            return int(_vc) > 0
        return bool((getattr(_det, "partial_text", "") or "").strip())

    # ── Stream-Then-Buffer: 524 Mitigation Gate ──────────────────
    # Non-streaming requests to Cloudflare-fronted upstreams (vsllm/744000)
    # die with HTTP 524 at ~100s because zero bytes flow during buffered
    # generation. When enabled, BSL transparently rewrites the upstream call
    # to stream:true, accumulates SSE chunks, and returns a single assembled
    # JSON — keeping bytes flowing to defeat Cloudflare's idle timer.
    # Design triangulated: GLM → Kimi adversarial → Opus audit → GLM concede.
    # Corrections baked in: (1) stream_options.include_usage for vLLM usage;
    # (2) non-mutating payload copy (S3/S6 read upstream_payload); (3) drain
    # to [DONE] (usage chunk arrives AFTER finish_reason); (4) n>1 skip;
    # (5) error=drop+raise+combo-advance; (6) <2s fail-open, timeout=error;
    # (7) Anthropic thinking_delta extraction.
    _sb_cfg = config.get("upstream_stream_buffer", {})
    _buffer_enabled = _sb_cfg.get("enabled", True) if isinstance(_sb_cfg, dict) else True
    if isinstance(_sb_cfg, dict) and isinstance(_sb_cfg.get("providers"), dict):
        _prov_sb = _sb_cfg["providers"].get(provider_name)
        if isinstance(_prov_sb, dict):
            _buffer_enabled = _prov_sb.get("enabled", _buffer_enabled)
    # Skip for n>1 — streaming path only handles choices[0] (consistent).
    _has_n_gt_1 = isinstance(upstream_payload.get("n"), int) and upstream_payload["n"] > 1
    # Kiro excluded: /generateAssistantResponse ALWAYS returns binary AWS
    # event-stream frames (both stream and non-stream requests) — the text-SSE
    # accumulator reads zero content from them (zombie_empty_response).
    _apply_stream_buffer = (not is_stream and _buffer_enabled and not _has_n_gt_1 and not _is_responses_provider(provider_name, provider_config) and provider_name != 'kiro')

    # ── Response Format Resilience ──────────────────────────────
    # Many "deep market" reverse-proxy sellers silently strip response_format
    # even though they accept it without error. Inject a JSON instruction into
    # the system prompt as a fallback so the model still produces structured output.
    # Fail-open: only modifies payload when response_format is present.
    if has_response_format(upstream_payload):
        upstream_payload = inject_json_instruction(upstream_payload)
        print(f"[ResponseFormat] JSON instruction injected for {provider_name}/{target_model}", flush=True)
    
    # ── DeepSeek V4 Agentic Anti-Halt Reinforcement ──────────────
    # DeepSeek V4 / V4.1 Flash models frequently stop midway after receiving
    # tool results by narrating next steps in plain text instead of invoking
    # the next tool. Inject a concise, cache-stable execution directive once
    # into the system prompt whenever tools are attached (idempotent, fail-open).
    if is_deepseek and isinstance(upstream_payload.get("tools"), list) and upstream_payload.get("tools"):
        try:
            _ds_tag = "[bsl-deepseek-complete]"
            _ds_rule = (
                f"\n\n{_ds_tag} Execution Persistence: When tools are provided, "
                "execute the user's task continuously from start to finish. NEVER "
                "stop midway to narrate next steps, announce plans, or summarize "
                "partial work without emitting the next tool call. Only end your "
                "turn in plain text once every requirement is implemented and verified."
            )
            if _is_anthropic_fmt:
                _sys_val = upstream_payload.get("system")
                if isinstance(_sys_val, str):
                    if _ds_tag not in _sys_val:
                        upstream_payload["system"] = _sys_val + _ds_rule
                elif isinstance(_sys_val, list):
                    _joined_sys = " ".join(str(p.get("text") or "") for p in _sys_val if isinstance(p, dict))
                    if _ds_tag not in _joined_sys:
                        upstream_payload["system"] = list(_sys_val) + [{"type": "text", "text": _ds_rule.strip()}]
                else:
                    upstream_payload["system"] = _ds_rule.strip()
            elif isinstance(upstream_payload.get("messages"), list):
                _msgs_list = upstream_payload["messages"]
                _has_ds_tag = any(
                    _ds_tag in str(m.get("content") or "")
                    for m in _msgs_list
                    if isinstance(m, dict) and m.get("role") == "system"
                )
                if not _has_ds_tag:
                    _sys_idx = next(
                        (i for i, m in enumerate(_msgs_list) if isinstance(m, dict) and m.get("role") == "system"),
                        None,
                    )
                    if _sys_idx is not None and isinstance(_msgs_list[_sys_idx].get("content"), str):
                        _msgs_list[_sys_idx] = {
                            **_msgs_list[_sys_idx],
                            "content": _msgs_list[_sys_idx]["content"] + _ds_rule,
                        }
                    else:
                        _msgs_list.insert(0, {"role": "system", "content": _ds_rule.strip()})
        except Exception:
            pass

    # Deterministic JSON serialization (sort_keys) protects GLM/DeepSeek implicit
    # prefix caching by guaranteeing byte-for-byte stable payloads. The actual
    # serialization now happens inside _build_req below so retries stay stable too.
    
    # Custom text providers store a canonical origin/prefix and use the
    # format-aware builder. Built-in provider defaults keep their existing paths.
    if provider_config.get("type") == "custom" and provider_config.get("format") in (
        "openai", "openai-responses", "anthropic", "gemini"
    ):
        try:
            _upstream_url = build_custom_text_upstream_url(
                resolved_base_url, provider_config.get("format", "openai"), target_model, is_stream
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
    elif provider_name == 'kiro':
        _upstream_url = f"{resolved_base_url}/generateAssistantResponse"
    elif provider_name == 'codex':
        _upstream_url = f"{resolved_base_url}/responses"
    elif provider_name == 'commandcode':
        _upstream_url = f"{resolved_base_url}/alpha/generate"
    elif provider_name in ('ollama', 'ollama-local'):
        _upstream_url = f"{resolved_base_url}/chat"
    elif _is_anthropic_fmt:
        _upstream_url = f"{resolved_base_url}/messages"
    else:
        _upstream_url = f"{resolved_base_url}/chat/completions"

    # ── Antigravity egress client selection ─────────────────────────────────
    # When the upstream target is a known Google Cloud Code host, the OS hosts
    # file redirects it to 127.0.0.1 (9Router). The generic http_client would
    # then receive 9Router's self-signed cert and raise CERTIFICATE_VERIFY_FAILED.
    # Use the egress client instead: it resolves via 8.8.8.8 (bypassing hosts),
    # connects to the real Google IP, and validates against the real Google cert.
    _upstream_host = httpx.URL(_upstream_url).host if _upstream_url else ""
    if provider_name != "antigravity" and _upstream_host not in _ANTIGRAVITY_NATIVE_HOSTS:
        try:
            from app.compat.adapters.gemini import inject_v1beta_gemini_safety_off
            upstream_payload = inject_v1beta_gemini_safety_off(
                upstream_payload,
                _upstream_url,
                provider_name=str(provider_name or ""),
                provider_format=str(provider_config.get("format", "openai") or ""),
                target_model=str(target_model or ""),
            )
        except Exception:
            pass
    # Per-connection proxy_bypass (D3): resolve the effective egress proxy ONCE
    # for this request. A connection with proxy_bypass: true yields None here,
    # so both client branches below resolve to DIRECT (no-proxy) clients. The
    # antigravity branch is already direct by construction (its own
    # hosts-file-bypassing egress client), so the flag is a no-op there.
    _egress_proxy = _effective_egress_proxy(active_conn, provider_name)
    if provider_name == "antigravity" or _upstream_host in _ANTIGRAVITY_NATIVE_HOSTS:
        _ag_acct_id = ""
        try:
            _ag_acct_id = _oauth_antiban.extract_account_id(active_conn, _active_conn_index or 0)
        except Exception:
            _ag_acct_id = ""
        try:
            client = _get_router_antigravity_egress_client(_ag_acct_id, _egress_proxy)
        except TypeError:
            client = _get_router_antigravity_egress_client()
        # Cloud Code upstream adapter (2026-08-23): the antigravity host serves
        # ONLY v1internal:* RPC verbs — /chat/completions gets an HTML 404.
        # Wrap the egress client so OpenAI-canonical payloads are forged into
        # the verified Cloud Code envelope (IDE UA + agent requestType) and
        # Gemini SSE responses are translated back to OpenAI chunks in-place.
        # All hardened send sites (401-retry, thinking-degrade, combo
        # fallback, zero-token watchdogs) operate unchanged.
        from app.compat.adapters.antigravity_upstream import (
            wrap_antigravity_upstream_client,
        )
        _ag_plan_type = ""
        if isinstance(active_conn, dict):
            _ag_pdata = active_conn.get("provider_data")
            if isinstance(_ag_pdata, dict):
                _ag_plan_type = str(_ag_pdata.get("plan_type") or "")
        _ag_project = _resolve_antigravity_conn_project(active_conn, _ag_acct_id)
        try:
            client = wrap_antigravity_upstream_client(
                client,
                target_model,
                plan_type=_ag_plan_type,
                project=_ag_project or None,
                account_id=_ag_acct_id or None,
            )
        except TypeError:
            client = wrap_antigravity_upstream_client(
                client, target_model, plan_type=_ag_plan_type
            )
    elif provider_name == 'commandcode':
        # CommandCode alpha lane (2026-09-17): /alpha/generate speaks the
        # Vercel AI SDK Data Stream Protocol, not OpenAI chat-completions.
        # Wrap the standard egress client so payloads are forged into the
        # {threadId, memory, config, params} envelope and Vercel SSE frames
        # are translated back to OpenAI chunks in-place. Uses the regular
        # proxy-aware client (api.commandcode.ai is a plain public host).
        from app.compat.adapters.commandcode_upstream import (
            wrap_commandcode_upstream_client,
        )
        client = wrap_commandcode_upstream_client(
            _get_client_for_proxy(_egress_proxy), target_model
        )
    else:
        # OAuth anti-ban account-keyed egress isolation: each OAuth account gets
        # its own cached AsyncClient (own proxy/IP + private keep-alive pool) so
        # sibling accounts never share a socket. Gated on an OAuth credential
        # marker on the ACTIVE connection — not the provider name — so a plain
        # API-key row (or a test double) registered under an OAuth-named lane
        # stays on the shared proxy client seam. Fail-open on any error.
        _oab_client = None
        try:
            if (
                _oauth_antiban.resolve_antiban_config(config).get("enabled")
                and _oauth_antiban.is_oauth_connection(active_conn)
            ):
                _oab_client = _oauth_antiban.get_client_for_account(
                    _oauth_antiban.account_identity(active_conn, _active_conn_index),
                    _egress_proxy,
                    verify=bool(provider_config.get("ssl_verify", True)),
                    build_client=_build_hardened_client,
                )
        except Exception as _oab_ce:
            print(f"[oauth_antiban] account client fail-open: {_oab_ce}", flush=True)
            _oab_client = None
        if _oab_client is not None:
            client = _oab_client
        elif provider_config.get("ssl_verify", True) is False:
            # Provider uses a self-signed cert (e.g. api.iamhc.cn, api.hcnsec.cn).
            # Disable TLS verification for this provider only.
            client = _get_ssl_disabled_client(_egress_proxy)
        else:
            client = _get_client_for_proxy(_egress_proxy)

    # ── OAuth anti-ban G1/G3/G4/G5: composed pre-send gate ────────────────
    # Inserted at the chokepoint where provider_name, active_conn,
    # _active_conn_index, headers, and config are ALL in scope — after client
    # selection, before _build_req. Fail-open on internal errors, EXCEPT
    # EgressSwitchCooldownError which fails closed to protect Google & Claude accounts.
    _oab_has_prior_turns = _request_has_prior_assistant_turns(body)
    try:
        _oab_cfg3 = _oauth_antiban.resolve_antiban_config(config)
        if _oab_cfg3.get("enabled") and _oauth_antiban.is_oauth_connection(active_conn):
            _oab_decision = await _oauth_antiban.govern_pre_send(
                provider_name=provider_name,
                conn=active_conn,
                conn_index=_active_conn_index,
                session_key=_oauth_antiban.current_request_session_key(),
                config=config,
            )
            # G4: merge multi-provider session-rhythm headers into the outgoing request
            _oab_headers = _oab_decision.get("headers", {})
            if _oab_headers and isinstance(_oab_headers, dict):
                _existing_lower = {k.lower() for k in headers}
                for _hk, _hv in _oab_headers.items():
                    if _hk.lower() not in _existing_lower:  # never override auth or explicit profile headers
                        headers[_hk] = _hv
                        _existing_lower.add(_hk.lower())
            # G5: if authenticity_enforce=true and score below threshold, abort
            if not _oab_decision.get("proceed", True):
                return JSONResponse(
                    {"error": f"[antiban] authenticity gate blocked {provider_name} "
                              f"(grade={_oab_decision.get('grade','?')}, "
                              f"score={_oab_decision.get('score',0):.2f})"},
                    status_code=503,
                )
    except _oauth_antiban.EgressSwitchCooldownError as _egress_err:
        _ra_sec = max(1, int(math.ceil(getattr(_egress_err, "remaining_seconds", 1.0))))
        print(f"[oauth_antiban] FAIL-CLOSED same-egress cooldown: {_egress_err}", flush=True)
        return JSONResponse(
            {
                "error": str(_egress_err),
                "code": "egress_switch_cooldown",
                "retry_after_seconds": round(getattr(_egress_err, "remaining_seconds", 0.0), 1),
            },
            status_code=429,
            headers={"Retry-After": str(_ra_sec)},
        )
    except Exception as _oab_pre_e:
        print(f"[oauth_antiban] pre-send gate fail-open: {_oab_pre_e}", flush=True)

    # Reusable request builder. Serializes deterministically (sort_keys) so any
    # rebuild — e.g. the thinking-degradation retry below — keeps byte-for-byte
    # stable prefixes for implicit prompt caching.
    def _build_req(payload_dict: dict):
        _clean_payload = payload_dict
        if isinstance(payload_dict, dict):
            _has_bsl_top = any(isinstance(k, str) and k.startswith("_bsl_") for k in payload_dict)
            _meta_raw = payload_dict.get("metadata")
            _has_bsl_meta = isinstance(_meta_raw, dict) and any(
                isinstance(k, str) and k.startswith("_bsl_") for k in _meta_raw
            )
            if _has_bsl_top or _has_bsl_meta:
                _clean_payload = dict(payload_dict)
                _strip_bsl_internal_metadata(_clean_payload)
            # Strict-gateway unsupported-field hygiene (live 2026-12-31
            # bypassed.sh 400 "Request contains an unsupported field."):
            # opt-in per provider via config `unsupported_fields`. Runs at
            # the FINAL wire boundary — after resolve_thinking (the DeepSeek
            # contract re-injects `thinking` for explicit effort), caching,
            # and every retry rebuild through this builder. OpenAI-format
            # only (Kiro/Responses bodies are different protocols with their
            # own field contracts). Default: zero-mutation no-op. Fail-open.
            if provider_config.get("format", "openai") == "openai":
                _clean_payload = strip_unsupported_openai_fields(_clean_payload, provider_config)
        return client.build_request(
            "POST",
            _upstream_url,
            headers=_strip_bsl_identity_headers(headers),
            content=json.dumps(_clean_payload, sort_keys=True).encode("utf-8"),
        )

    # Defensive serialization: if the payload contains unencodable characters,
    # catch UnicodeEncodeError at build-time and advance the combo fallback
    # (or return a safe error) instead of letting it bubble up unhandled.
    try:
        req = _build_req(upstream_payload)
    except UnicodeEncodeError as _ue_err:
        print(
            f"[Combo Fallback] '{model}' Unicode serialization error for "
            f"{target_model}/{provider_name}: {_ue_err} — advancing",
            flush=True,
        )
        _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
        try:
            _budget_remaining = _chain_budget_remaining() if _chain_budget_remaining else CHAIN_TOTAL_BUDGET
        except NameError:
            _budget_remaining = CHAIN_TOTAL_BUDGET
        if active_chain and _next_idx < len(active_chain) and _budget_remaining > 0:
            try:
                _deadline = _chain_deadline
            except NameError:
                _deadline = time.monotonic() + CHAIN_TOTAL_BUDGET
            return await _hook("_process_chat_completion", _process_chat_completion)(
                body, client_wants_anthropic, client_wants_gemini,
                _retry_state=_propagate_retry_state(
                    _retry_state,
                    {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _deadline},
                ),
                request=request,
            )
        if _budget_remaining <= 0:
            try:
                _elapsed = time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET)
            except NameError:
                _elapsed = 0
            print(f"[AFZ-DEADLINE] chain budget exhausted after {_elapsed:.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
        # NEVER-STOP RETRY (2026-08-31): no next entry (or budget dead) —
        # wrap to pass 2+ instead of a terminal 400.
        if _should_allow_pass_wrap(
            model, config, _retry_state, active_chain, 400, str(_ue_err), "unicode_serialization_exhausted",
            request=request,
        ):
            _backoff, _wrap = _combo_restart_or_give_up(
                model, _retry_state, active_chain, original_model,
                _cache_breakpoints, request, reason="unicode_serialization_exhausted",
                status_code=400,
                err_text=str(_ue_err),
            )
            # Bug 2 Part A: sentinel, not recursion — stack O(1) in passes.
            raise _ComboWrapRestart(_backoff, _wrap)
        return JSONResponse(
            {"error": f"Payload serialization error for '{model}': {_ue_err}"},
            status_code=400,
        )

    # ── Outbound forensics (GATED) — diff MITM path vs direct path ──
    # Captures the EXACT bytes sent upstream so we can diff the failing MITM
    # (client=gemini) path against the working direct path for the same model.
    # This was the evidence that ended the 1210 guessing loop.
    #
    # FREEZE FIX (2026-08-07): this dump serializes the ENTIRE upstream payload
    # (full conversation history) synchronously on the async request path and
    # appends to a multi-hundred-MB JSONL file. That is a proven latency
    # amplifier that worsens apparent freezes even when stream termination is
    # correct. It is now OFF in normal operation and ON only when explicitly
    # enabled via config `debug.outbound_forensics: true` OR the
    # BSL_OUTBOUND_FORENSICS env var. Logs already on disk are NOT deleted.
    _outbound_forensics_on = False
    try:
        _dbg = config.get("debug") if isinstance(config, dict) else None
        if isinstance(_dbg, dict) and _dbg.get("outbound_forensics"):
            _outbound_forensics_on = True
        elif __import__("os").environ.get("BSL_OUTBOUND_FORENSICS"):
            _outbound_forensics_on = True
    except Exception:
        _outbound_forensics_on = False
    if _outbound_forensics_on:
        try:
            import os as _os
            _client_tag = "gemini" if client_wants_gemini else ("anthropic" if client_wants_anthropic else "openai")
            _safe_hdrs = {k: v for k, v in headers.items() if k.lower() != "authorization"}
            _out_rec = {
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "client": _client_tag,
                "provider": provider_name,
                "model": target_model,
                "upstream_url": _upstream_url,
                "is_anthropic_fmt": _is_anthropic_fmt,
                "headers": _safe_hdrs,
                "payload": upstream_payload,
            }
            _os.makedirs(".brain/logs", exist_ok=True)
            with open(".brain/logs/outbound_upstream.jsonl", "a", encoding="utf-8") as _f:
                _f.write(json.dumps(_out_rec, ensure_ascii=False, default=str) + "\n")
            print(f"[OutboundDump] client={_client_tag} {provider_name}/{target_model} -> {_upstream_url}", flush=True)
        except Exception as _e:
            print(f"[OutboundDump] failed (non-blocking): {_e}", flush=True)

    # Reseller channel-roulette guard: only arm the degrade-retry when this
    # payload actually carries thinking/reasoning fields. If the upstream lands
    # on a channel that rejects those params with a 400, we retry ONCE against
    # the SAME provider with a stripped payload instead of hard-failing.
    _thinking_retry_armed = payload_has_thinking(upstream_payload)
    _oauth_401_retried = False

    async def _send_stream_with_thinking_fallback(
        stream_req=None,
        stream_payload=None,
        *,
        watch_disconnect: bool = False,
    ):
        """Open a streaming upstream response, degrading thinking params on 400.

        Sends the primary request (or stream_req if provided for the buffer
        path); if the channel rejects thinking/reasoning params with a 400,
        reads+closes the error body and reopens the stream against the SAME
        provider with a stripped payload. Returns the live (unclosed) streaming
        response for the caller to iterate. Fail-open: on any fallback error,
        the original 400 response is returned unchanged.
        """
        nonlocal _thinking_retry_armed
        nonlocal _oauth_401_retried
        _active_req = stream_req if stream_req is not None else req
        _active_payload = stream_payload if stream_payload is not None else upstream_payload
        # RC6: bound the pre-header wait. httpx read=None makes header-wait
        # infinite; a TCP-connected-but-silent leaf would hang forever. Gemini
        # callers wrap this helper in their own tighter 15s _conn_deadline race,
        # so this 20s bound never dominates for them; it only rescues the
        # non-Gemini single-model stream path (raw_upstream) that has no other
        # per-connection deadline. Body/reasoning latency after headers is NOT
        # bounded here — that stays owned by the stall watchdog.
        _next_combo_idx = (
            (_retry_state["idx"] + 1)
            if isinstance(_retry_state, dict) and "idx" in _retry_state
            else 1
        )
        _has_combo_fallback = _has_distinct_chain_fallback(
            active_chain, _next_combo_idx, provider_name, target_model
        )
        _hw_base = _header_wait_timeout_for(
            provider_name,
            target_model,
            has_fallback=_has_combo_fallback,
            prompt_tokens=_numesai_est_prompt_tokens,
        )
        _hw_timeout = max(1.0, min(_hw_base, _chain_budget_remaining()))
        async def _do_stream_send(_sreq, _sto):
            if watch_disconnect:
                return await _send_with_disconnect_watch(
                    client, _sreq, stream=True, timeout_s=_sto, request=request,
                )
            return await asyncio.wait_for(
                client.send(_sreq, stream=True),
                timeout=_sto,
            )

        try:
            _resp = await _do_stream_send(_active_req, _hw_timeout)
        except asyncio.TimeoutError:
            # LABEL FIX (2026-08-11): str(asyncio.TimeoutError()) is EMPTY, so
            # the bare exception surfaced in the Gemini terminal frame as the
            # useless "[BSL Router] upstream error 504: TimeoutError". The
            # upstream never sent a 504 — the ROUTER gave up waiting for
            # headers and aborted the connection (which is why the provider
            # side logs a 499). Re-raise self-describing so every egress path
            # reports the real cause instead of an empty-string exception name.
            raise TimeoutError(
                f"upstream_header_timeout (waited {_hw_timeout:.0f}s for headers)"
            ) from None
        try:
            # ── OAuth 401-Retry: force-refresh token and retry once ────────────
            # If the upstream rejects with 401, the token may have expired between
            # our pre-check and the actual send. Force-refresh and retry ONCE.
            if (
                _resp.status_code == 401
                and active_conn.get('token_type') == 'oauth'
                and not _oauth_401_retried
            ):
                _oauth_401_retried = True
                _old_resp = _resp
                try:
                    _forced_token = await ensure_fresh_token(
                        provider_name, active_conn, provider_config, force=True
                    )

                    headers["Authorization"] = f"Bearer {_forced_token}"
                    _inject_provider_headers(headers, provider_name, active_conn, provider_config)
                    _active_req = _build_req(_active_payload)
                    print(
                        f"[OAuth-401Retry] {provider_name}/{target_model} "
                        f"force-refreshed token, retrying stream",
                        flush=True,
                    )
                    # Open replacement BEFORE closing original so a raise
                    # leaves the caller with a valid (open) response.
                    _resp = await _do_stream_send(
                        _active_req,
                        max(
                            1.0,
                            min(
                                _header_wait_timeout_for(
                                    provider_name,
                                    target_model,
                                    has_fallback=_has_combo_fallback,
                                    prompt_tokens=_numesai_est_prompt_tokens,
                                ),
                                _chain_budget_remaining(),
                            ),
                        ),
                    )
                    await _old_resp.aclose()
                except (asyncio.CancelledError, _ClientDisconnectedDuringSend):
                    await _close_agen_shielded(_old_resp, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                    raise
                except Exception as _oauth_retry_err:
                    print(
                        f"[OAuth-401Retry] {provider_name} refresh+retry failed: "
                        f"{_oauth_retry_err}",
                        flush=True,
                    )
                    # _resp still points to _old_resp (open, status 401),
                    # safe for downstream consumers.
            if _thinking_retry_armed and _resp.status_code == 400:
                try:
                    _err_body = await _resp.aread()
                    _rej_text = _err_body.decode("utf-8", errors="replace")[:1000]
                    if is_thinking_param_rejection(_resp.status_code, _rej_text):
                        print(
                            f"[ThinkingFallback] '{target_model}/{provider_name}' rejected thinking params "
                            f"(400, stream) — retrying once with stripped payload",
                            flush=True,
                        )
                        # Open replacement BEFORE closing original so a raise leaves
                        # the caller with a valid (open) response for error handling.
                        _strip_req = _build_req(strip_thinking(_active_payload))
                        if watch_disconnect:
                            _new = await _send_with_disconnect_watch(
                                client, _strip_req, stream=True, timeout_s=_hw_timeout, request=request,
                            )
                        else:
                            _new = await client.send(_strip_req, stream=True)
                        await _resp.aclose()
                        _resp = _new
                        _thinking_retry_armed = False
                except _ClientDisconnectedDuringSend:
                    await _close_agen_shielded(_resp, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                    raise
                except Exception as _tf_err:
                    print(f"[ThinkingFallback] stream degrade-retry failed (non-blocking): {_tf_err}", flush=True)
            if (
                _resp.status_code in (400, 403)
                and _fel is not None
                and request is not None
                and getattr(_fel, "reframe_escalate_on_inspection_fail", True)
                and not getattr(request.state, "bsl_fel_context_escalated", False)
                and not getattr(request.state, "bsl_fel_recovered", False)
            ):
                try:
                    _err_body = await _resp.aread()
                    _insp_text = _err_body.decode("utf-8", errors="replace")[:2000]
                    if is_data_inspection_wall(_resp.status_code, _insp_text):
                        request.state.bsl_fel_context_escalated = True
                        _escal_profile = ""
                        if _fel.profile_header:
                            _escal_profile = request.headers.get(_fel.profile_header, "") or ""
                        import copy as _copy_mod
                        _reframed_payload = _copy_mod.deepcopy(_active_payload)
                        if _reframe_upstream_payload_in_place(
                            _reframed_payload,
                            _fel,
                            _escal_profile,
                            body=body if isinstance(body, dict) else None,
                            model=target_model,
                            provider=provider_name,
                        ):
                            _refr_req = _build_req(_reframed_payload)
                            if watch_disconnect:
                                _new = await _send_with_disconnect_watch(
                                    client, _refr_req, stream=True, timeout_s=_hw_timeout, request=request,
                                )
                            else:
                                _new = await client.send(_refr_req, stream=True)
                            await _resp.aclose()
                            _resp = _new
                            _active_payload = _reframed_payload
                except _ClientDisconnectedDuringSend:
                    await _close_agen_shielded(_resp, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                    raise
                except Exception as _fel_st_err:
                    print(f"[FEL] stream context-escalation failed (fail-open): {_fel_st_err}", flush=True)
            try:
                _capture_rate_limit_headers(provider_name, _active_conn_index, _resp.headers)
            except Exception:
                pass
            # OAuth anti-ban G2/G6: single post-send gate with real status, Retry-After,
            # error body (when already buffered), token usage, and mid-session turn state.
            try:
                _resp_sc = getattr(_resp, "status_code", 0) or 0
                _usage_dict = _extract_usage(_resp) if hasattr(_resp, 'usage') else {}
                _tokens = float((_usage_dict or {}).get("completion_tokens", 0) or 0)
                _oab_err_body = ""
                if _resp_sc >= 400:
                    try:
                        _oab_err_body = str(getattr(_resp, "text", "") or "")[:1000]
                    except Exception:
                        _oab_err_body = ""
                _oauth_antiban.govern_post_send(
                    provider_name=provider_name,
                    conn=active_conn if isinstance(active_conn, dict) else {},
                    conn_index=_active_conn_index,
                    status_code=_resp_sc,
                    retry_after=_parse_retry_after_header(getattr(_resp, "headers", None)),
                    tokens_used=_tokens,
                    config=config,
                    body_text=_oab_err_body,
                    has_prior_assistant_turns=_oab_has_prior_turns,
                )
            except Exception:
                pass
            if getattr(_resp, "status_code", 0) == 499 and not await _is_request_disconnected(request):
                print(
                    f"[Upstream499Remap] '{target_model}/{provider_name}' stream returned upstream HTTP 499 "
                    f"while downstream client is still connected — remapping to 502 for combo/matrix failover",
                    flush=True,
                )
                record_disconnect(
                    "upstream_499_remapped",
                    path=str(getattr(getattr(request, "url", None), "path", "") or ""),
                    provider=provider_name,
                    model=target_model,
                    status=502,
                    detail="stream_upstream_499",
                )
                try:
                    _resp.status_code = 502
                except Exception:
                    pass
            return _resp
        except BaseException:
            if _resp is not None and hasattr(_resp, "aclose"):
                try:
                    await _resp.aclose()
                except BaseException:
                    pass
            raise

    start_time = time.time()
    # Chain total deadline: PER-ENTRY RESET (BUG K).
    # Each combo entry gets a FRESH CHAIN_TOTAL_BUDGET window so that a prior
    # entry's header-wait + stream time does not starve fallback entries. The
    # 'deadline' key in _retry_state dicts is kept but becomes display-only for
    # the [AFZ-DEADLINE] elapsed-compute sites — it is no longer used to prune.
    _chain_deadline = time.monotonic() + CHAIN_TOTAL_BUDGET

    def _chain_budget_remaining() -> float:
        return _chain_deadline - time.monotonic()

    def _wrap_client_stream(agen, sid, **afz_kwargs):
        """Client-boundary stream wrapper, honouring the pass's _stream_guard.

        Bug 2 Part A (2026-09-29): the guarded stream catchers re-dispatch a
        never-stop pass with ``_stream_guard=False`` so a _ComboWrapRestart
        raised inside the NESTED stream can propagate to the ROOT catcher's
        bounded loop. afz_guard's BaseException handler would otherwise
        convert that sentinel into terminal client frames. The parent
        catcher's own afz_guard already owns the client boundary for the
        whole response, so a nested pass skips the wrapper (and the
        pre-TTFT keepalive layered on it) with zero client-visible change.
        Root dispatches keep the full afz_guard + keepalive stack exactly as
        before — this must never change what the FIRST-level response wraps.
        """
        if not _stream_guard:
            return agen
        return afz_guard(agen, sid, **afz_kwargs)

    def _has_untried_sibling_conns() -> bool:
        if _active_conn_index is None:
            return False
        try:
            from app.utils.model_resolver import untried_connection_count as _ucc_chk
            _tc_now = set(_tried_idx) | {_active_conn_index}
            return _ucc_chk(config, provider_name, target_model, _tc_now) > 0
        except Exception:
            return False

    def _midstream_transport_fallback(
        stats, _emit, status_code: int, err: str, partial_text: str = ""
    ) -> None:
        """Normalize a mid-stream transport death into the ONE fallback signal.

        BUG J (2026-08-04) — THE "freeze on any error" ROOT CAUSE.
        `resp.aiter_raw()` raises httpx.RemoteProtocolError ("peer closed
        connection without sending complete message body / incomplete chunked
        read") from the ITERATOR, i.e. at the `async for` line itself, outside
        the inner try that only guards chunk decoding. It is a plain Exception,
        NOT _ComboFallbackNeeded, so every egress family routed it to its
        generic `except Exception` handler — which logs, benches, emits a frame
        and RETURNS. The combo chain never advanced. That is why an upstream
        error stopped the request instead of failing over.

        Raising _ComboFallbackNeeded here puts transport death on the same rail
        as every other recoverable failure, so the existing catchers advance the
        chain exactly as they do for a non-200 or a stall.

        DELIVERED CONTENT IS THE CRUX (2026-10-09). The old `out == 0` gate
        could never fire: `stats["out"]` is fed exclusively by the terminal
        usage frame, and the socket dies BEFORE that frame ever arrives, so
        `out` is 0 on every mid-stream death and the flag below never armed.
        The discriminator is now OR-ed evidence of renderable content the
        client already received: `_emit.emitted` (set only for real content —
        keepalive/scaffolding deliberately does not set it), a non-empty
        `partial_text` from the truncation detector, and `out > 0` retained
        purely as a back-compat term. With zero delivered content, failover
        is invisible and correct. Once content HAS been delivered, splicing a
        second provider's response into the same live parser would corrupt
        the transcript — so we fall through and let the caller emit its
        terminal frame instead. Never retry after bytes of model output.

        Closes over _retry_state / active_chain / _cache_breakpoints /
        original_model / _chain_deadline / model / target_model /
        provider_name / config. It is nested rather than module-level for
        exactly that reason.
        """
        stats["status"] = status_code
        stats["error"] = err
        # DELIVERED-CONTENT evidence (2026-10-09, DEFECT B1): OR-ed priority —
        # real renderable emissions, then detector partial text, then the
        # usage-frame-derived `out` as a back-compat last resort. `out` alone
        # is always 0 on a mid-stream death (the terminal usage frame never
        # arrives), so it can no longer be the sole gate.
        _delivered = bool(getattr(_emit, "emitted", False)) or bool(partial_text) or stats.get("out", 0) > 0
        # ENTRY gate (2026-10-09): the ORIGINAL `out == 0` test, NOT `_delivered`.
        # `partial_text` accumulates thought/reasoning deltas, and the Gemini lane
        # deliberately does NOT mark_emitted() thought frames buffered pre-commit —
        # so a thought-only death has out=0/emitted=False but non-empty partial_text
        # and MUST still reach this failover block (may_fallback() below is the real
        # emission veto; the FLAG gate further down is where `_delivered` decides).
        if stats.get("out", 0) == 0:
            _mid_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
            if active_chain and (_mid_next_idx < len(active_chain) or _has_untried_sibling_conns()):
                print(
                    f"[Combo Fallback] '{model}' mid-stream transport error for "
                    f"{target_model}/{provider_name}: {err} — advancing to entry {_mid_next_idx}",
                    flush=True,
                )
                if _chain_budget_remaining() <= 0:
                    print(
                        f"[AFZ-DEADLINE] chain budget exhausted after "
                        f"{time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, "
                        f"idx={_mid_next_idx}, refusing further fallback",
                        flush=True,
                    )
                    if _emit.may_fallback(f"midstream_transport_{status_code}"):
                        # NEVER-STOP RETRY (2026-08-31): budget dead — wrap to
                        # a fresh pass instead of terminal frames.
                        _raise_combo_wrap(
                            model, config, request, _retry_state, active_chain,
                            original_model, _cache_breakpoints, status_code, err,
                            reason="midstream_transport_budget_exhausted",
                        )
                elif _emit.may_fallback(f"midstream_transport_{status_code}"):
                    raise _ComboFallbackNeeded(
                        status_code,
                        err,
                        _propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _mid_next_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": _chain_deadline,
                            },
                        ),
                    )
            elif _emit.may_fallback(f"midstream_transport_{status_code}"):
                # NEVER-STOP RETRY (2026-08-31): chain exhausted pre-emission
                # — wrap to pass 2+ instead of terminal frames.
                _raise_combo_wrap(
                    model, config, request, _retry_state, active_chain,
                    original_model, _cache_breakpoints, status_code, err,
                    reason="midstream_transport_chain_exhausted",
                )
        # No fallback taken: bench the dead leaf so auto-heal avoids it next time.
        # MIDSTREAM CONTINUATION (2026-10-09): the flag below is set on
        # DELIVERED-CONTENT evidence (`_delivered` — emitted frames, detector
        # partial_text, or out>0), NOT on `out` alone: `out` is
        # usage-frame-derived and therefore 0 on every mid-stream death, so an
        # out>0 test could never arm it. A set flag routes the post-loop
        # AntiStop continuation splice — which resumes the SAME provider/model
        # from the partial text already accumulated, no live-parser splice —
        # so a complete answer is still delivered instead of a terminal 502.
        # The ENTRY gate above remains `out == 0` (legacy); emission-safety is
        # may_fallback()'s veto inside the block, so delivered-content deaths
        # fall through to here and set the flag. The splice site gates the
        # actual behaviour on _combo_infinite_retry_enabled(config) so the
        # opt-out contract holds.
        if _delivered:
            stats[TRANSPORT_DIED_PARTIAL_FLAG] = True
        try:
            bench_leaf(config, provider_name, target_model, status_code, err, stats.get("out", 0))
        except Exception:
            pass

    def _continuation_status_guard(_emit):
        """Guard stats against the stale 502 a COMPLETED continuation would leave.

        DEFECT B2 (2026-10-09, the reported "force stop 502"): every splice site
        used to leave `stats` at the 502 the transport death had written, so the
        `finally:` obs.log_request printed an ERROR row for a request that had
        actually completed, and the Gemini lane's `400 <= status` block
        (~L12188-12197) emitted a client-visible terminal_error_frame(502) on
        top of a COMPLETE answer. This helper captures the pre-splice
        status/error plus delivered-content baselines and returns _commit,
        which restores stats to 200/None and pops TRANSPORT_DIED_PARTIAL_FLAG
        only when the splice provably delivered content AND stats' status/error
        still equal the captured pre-splice values. That third condition is
        critical: the Anthropic and Gemini continuation loops run INSIDE
        _transport_guarded, so if the continuation itself dies mid-way,
        _midstream_transport_fallback runs again and writes a FRESH 502 + error
        into stats — restoring 200 then would mask that genuine second death,
        so _commit returns without touching stats when status/error changed.

        WHY the caller passes counters in instead of _commit reading _emit: the
        Gemini site drains through an asyncio.Queue (_drain_openai_source -> _q
        -> outer pump ~L12593) and the Anthropic site through StreamNormalizer,
        so chunks can still be in flight when _commit runs and _emit.byte_count
        / _detector.partial_text can LAG behind what was actually yielded. The
        splice loop's local chunk/byte counting is the deterministic signal.
        """
        _pre_status = stats.get("status")
        _pre_error = stats.get("error")
        _pre_text_len = len(_detector.partial_text or "")
        _pre_bytes = int(getattr(_emit, "byte_count", 0) or 0)

        def _commit(chunks_yielded: int, cont_bytes: int) -> None:
            if chunks_yielded <= 0:
                return
            if not (
                cont_bytes > 0
                or len(_detector.partial_text or "") > _pre_text_len
                or int(getattr(_emit, "byte_count", 0) or 0) > _pre_bytes
            ):
                return
            if stats.get("status") != _pre_status or stats.get("error") != _pre_error:
                return
            stats["status"] = 200
            stats["error"] = None
            stats.pop(TRANSPORT_DIED_PARTIAL_FLAG, None)
            print(
                f"[AntiStop] continuation restored status 200 after transport death "
                f"({len(_detector.partial_text or '')} chars)",
                flush=True,
            )

        return _commit

    async def _transport_guarded(_agen, stats, _emit, status_code: int = 502):
        """Wrap a raw upstream iterator so transport death routes to fallback.

        BUG J: applied at the ITERATOR rather than around each loop body, so a
        pump site becomes a one-line change and the 40+ lines of usage-accounting
        inside each loop stay untouched (re-indenting them would risk silent
        behavioural drift for no benefit).

        _ComboFallbackNeeded raised by _midstream_transport_fallback propagates
        out of this generator into the egress guard's existing catcher, which
        already knows how to advance the chain. If fallback is declined the
        generator simply ends, and the caller's terminal-frame logic runs.
        """
        try:
            async for _chunk in _agen:
                yield _chunk
        except asyncio.CancelledError:
            raise
        except (httpx.RemoteProtocolError, httpx.TransportError, httpx.TimeoutException, TimeoutError, asyncio.TimeoutError) as _mid_err:
            # PY3.10 UNIFICATION (2026-10-21): on Python < 3.11 builtin
            # TimeoutError is NOT asyncio.TimeoutError (it is an OSError
            # subclass), while on 3.11+ the two are the SAME object. The
            # _midstream_transport_fallback ENTRY gate keys on out==0, which
            # stays 0 on a mid-stream death (the usage frame never arrives), and
            # the Gemini lane deliberately keeps _emit.emitted False for body
            # frames still buffered pre-commit while the truncation detector does
            # not tap this lane's OpenAI-format chunks into partial_text. A
            # post-content builtin TimeoutError therefore computed
            # _delivered=False on Py3.10 and advanced the combo chain + re-dialed
            # a leaf AFTER model data was emitted — while on 3.11 the same
            # exception (aliased to asyncio.TimeoutError) was caught by the
            # post-content gate and terminated cleanly. Unify both interpreters at
            # this single classification choke point: when delivered-content
            # evidence (emitted bytes or terminal out tokens) already exists,
            # bypass _midstream_transport_fallback entirely — record the 502 and
            # end the generator so the caller's terminal-frame logic emits ONE
            # finishReason frame + DONE, with NO combo advance, NO re-dial and NO
            # AntiStop continuation splice. Pre-content builtin TimeoutError still
            # falls through to _midstream_transport_fallback unchanged (delivered
            # =False) and MUST combo-fallback (sibling test ~L640-658 requires it).
            _post_content = bool(getattr(_emit, "emitted", False)) or stats.get("out", 0) > 0
            if _post_content:
                stats["status"] = status_code
                stats["error"] = f"midstream_transport: {_mid_err}"
                try:
                    bench_leaf(config, provider_name, target_model, status_code, stats["error"], stats.get("out", 0))
                except Exception:
                    pass
                return
            _midstream_transport_fallback(
                stats, _emit, status_code, f"midstream_transport: {_mid_err}",
                partial_text=getattr(_detector, "partial_text", "") or "",
            )
        finally:
            await _close_agen_shielded(_agen)

    client_label = "gemini" if client_wants_gemini else ("anthropic" if client_wants_anthropic else "openai")
    # Combo badge: when a combo matched, the combo alias (model) is the identity
    # the UI must show — NOT _bsl_original_model (the caller's raw model that was
    # mapped onto the combo) and NOT the resolved target_model (the chain leaf).
    _combo_label = (
        model if (_combo_matched and model != target_model)
        else (original_model if original_model and original_model != target_model else None)
    )
    # GUARD: only log_request_start on the FIRST entry, not on recursive retry.
    # Each retry re-enters _process_chat_completion and would create a new
    # request_id + start entry, making it look like "multiple calls" when
    # only the first chain entry resolved. Downstream log_request() calls
    # each get their own request_id per attempt, which is fine.
    if not _retry_state:
        request_id = obs.log_request_start(
            provider=provider_name,
            model=target_model,
            config=config,
            stream=is_stream,
            client=client_label,
            upstream_url=_upstream_url,
            thinking=thinking_info,
            combo=_combo_label,
        )
        _orig_request_id = request_id
    else:
        request_id = hex(time.time_ns())[2:12]  # inline short ID for this attempt
        # Preserve the ORIGINATING request_id + combo label so retry/stall END
        # rows still carry the combo badge (fixes combo-name drop/mislabel when a
        # fallback or ttft_stall attempt logs with a fresh random id).
        _orig_request_id = (_retry_state.get("orig_request_id") if _retry_state else None) or request_id

    # ── FEL-3 analytics context attach ────────────────────────────────────────
    # Pre-flight/egress ran BEFORE request_id existed, so their signals ride
    # request.state (bsl_fel_family / bsl_fel_applied / bsl_fel_clarified).
    # Convert them to the observability registry now, keyed by THIS attempt's
    # request_id — log_request later attaches fel/refusal_class to the usage
    # row it writes. Later FEL stages (stream-final, recovery) note directly.
    try:
        if request is not None and (
            getattr(request.state, "bsl_fel_family", "")
            or getattr(request.state, "bsl_fel_applied", False)
            or getattr(request.state, "bsl_fel_clarified", False)
        ):
            obs.note_fel_context(
                request_id, fel=getattr(request.state, "bsl_fel_family", "") or None
            )
    except Exception:
        pass

    # ── Streaming Status Peek ─────────────────────────────────
    # Keep the pre-header probe for OpenAI and Anthropic streams so upstream
    # failures can be returned before their SSE sockets open. Gemini bypasses it:
    # gemini_egress_stream emits its heartbeat before awaiting upstream headers
    # and already translates upstream failures into Gemini SSE error frames.
    def _mark_conn_failed_for_retry(_st: dict, _sc: int, _err_msg: str = "") -> dict:
        if isinstance(_st, dict):
            _propagate_retry_state(_retry_state, _st)
        if _active_conn_index is not None and isinstance(_st, dict):
            _leaf_tc_key = f"{provider_name}/{target_model}"
            _tc = {k: list(v) for k, v in ((_retry_state or {}).get("tried_conns") or {}).items()}
            _prov_tc = _tc.setdefault(_leaf_tc_key, list(_tc.get(provider_name) or []))
            if _active_conn_index not in _prov_tc:
                _prov_tc.append(_active_conn_index)
            _tc[provider_name] = list(_prov_tc)
            _st["tried_conns"] = _tc
            try:
                from app.utils.model_resolver import untried_connection_count as _ucc_retry
                _is_model_404 = int(_sc or 0) == 404 and "model" in str(_err_msg or "").lower()
                # Combo fallback order contract (2026-11-25): when a combo chain contains
                # other fallback models, ANY failure on the current model must advance
                # immediately to the next model in the fallback list (`_st["idx"]` is already
                # `_next_idx = current + 1`) instead of pinning `_st["idx"]` on the same
                # failing model across all sibling keys. `tried_conns[provider/model]` keeps
                # the failed key recorded so Pass 2 of `expand_chain_for_retries` rotates to
                # sibling keys only after all fallback models have had their turn.
                # Single-model combos / direct multi-key calls (no other fallback model in
                # the chain) retain same-leaf key rotation.
                _st_chain = _st.get("chain") or active_chain or []
                _has_other_fallback_model = any(
                    (_cm != target_model or _cp != provider_name)
                    for _cm, _cp, *_ in _st_chain
                )
                if (
                    not _has_other_fallback_model
                    and not _is_model_404
                    and _ucc_retry(config, provider_name, target_model, set(_prov_tc)) > 0
                ):
                    _st["idx"] = (_retry_state.get("idx", 0) if isinstance(_retry_state, dict) else 0)
                else:
                    # Moving to the next model ID in the chain: clear the provider-wide legacy key
                    # so a subsequent model on the same provider can try all of its connections fresh.
                    _tc.pop(provider_name, None)
            except Exception:
                pass
            if _breaker is not None and _sc:
                try:
                    _breaker.record_outcome(provider_name, target_model, _active_conn_index, int(_sc), str(_err_msg or ""), out_tokens=0)
                except Exception:
                    pass
            try:
                _oauth_antiban.get_store().release(_oauth_antiban.current_request_session_key(), provider_name)
            except Exception:
                pass
        return _st

    _probe_resp = None
    # BSL Forge (:6970) streaming lanes hold HTTP 200 headers during pre-commit
    # priming / FIFO queuing / extended silent thinking (up to 465s on deepai-theos
    # and 90-240s on gemini-paid / qwen / qoder). Bypassing the blocking pre-response
    # probe returns StreamingResponse immediately so _sse_keepalive_pre_first_chunk
    # emits 10s `: keepalive` / `event: ping` heartbeats while _send_stream_with_thinking_fallback
    # awaits Forge headers and still preserves full pre-emission _ComboFallbackNeeded failover.
    _is_bslforge_deferred_header_lane = (
        str(provider_name or "").strip().lower() in ("bslforge", "bsl-forge", "chat2api", "vsllm-o", "vsllm")
    )
    if _should_probe_stream_status(
        is_stream, active_chain, client_wants_gemini
    ) and not _should_serialize_kiro_single_key(config, provider_name, target_model) and not _is_bslforge_deferred_header_lane:
        try:
            # RC6: bound the pre-header wait for OpenAI/Anthropic combo streams.
            # On timeout, re-raise as a transport error so the existing
            # `except Exception as _probe_err` handler below benches this leaf
            # and advances the combo chain — exactly the dead-leaf path.
            _probe_next_idx = (
                (_retry_state["idx"] + 1)
                if isinstance(_retry_state, dict) and "idx" in _retry_state
                else 1
            )
            _has_probe_combo_fallback = _has_distinct_chain_fallback(
                active_chain, _probe_next_idx, provider_name, target_model
            )
            _probe_hw_timeout = _header_wait_timeout_for(
                provider_name,
                target_model,
                has_fallback=_has_probe_combo_fallback,
                prompt_tokens=_numesai_est_prompt_tokens,
            )
            _eff_probe_hw_timeout = max(1.0, min(_probe_hw_timeout, _chain_budget_remaining()))
            try:
                _probe_resp = await _send_with_disconnect_watch(
                    client,
                    req,
                    stream=True,
                    timeout_s=_eff_probe_hw_timeout,
                    request=request,
                )
            except asyncio.TimeoutError as _hdr_to:
                raise httpx.ReadTimeout(
                    f"upstream header wait exceeded {_eff_probe_hw_timeout:.1f}s"
                ) from _hdr_to
            if _probe_resp.status_code == 401 and active_conn and (active_conn.get("token_type") == "oauth" or active_conn.get("refresh_token")):
                await _probe_resp.aclose()
                _forced_token = await ensure_fresh_token(provider_name, active_conn, provider_config, force=True)
                headers["Authorization"] = f"Bearer {_forced_token}"
                _inject_provider_headers(headers, provider_name, active_conn, provider_config)
                req = _build_req(upstream_payload)
                _probe_resp = await _send_with_disconnect_watch(
                    client,
                    req,
                    stream=True,
                    timeout_s=max(1.0, min(_probe_hw_timeout, _chain_budget_remaining())),
                    request=request,
                )
            _capture_rate_limit_headers(provider_name, _active_conn_index, _probe_resp.headers)
            if _probe_resp.status_code == 200:
                _oauth_antiban.govern_post_send(
                    provider_name=provider_name, conn=active_conn if isinstance(active_conn, dict) else {},
                    conn_index=_active_conn_index, status_code=200, config=config,
                    has_prior_assistant_turns=_oab_has_prior_turns,
                )
            if _probe_resp.status_code != 200:
                _err_body = await _probe_resp.aread()
                _err_text = _err_body.decode("utf-8", errors="replace")
                _oauth_antiban.govern_post_send(
                    provider_name=provider_name, conn=active_conn if isinstance(active_conn, dict) else {},
                    conn_index=_active_conn_index, status_code=_probe_resp.status_code,
                    retry_after=_parse_retry_after_header(_probe_resp.headers),
                    config=config, body_text=_err_text[:1000],
                    has_prior_assistant_turns=_oab_has_prior_turns,
                )
                if _active_conn_index is not None and (
                    _oauth_antiban.is_google_terminal_ban_or_403(provider_name, _probe_resp.status_code, _err_text)
                    or _oauth_antiban.is_claude_terminal_ban(provider_name, _probe_resp.status_code, _err_text)
                ):
                    try:
                        _tb = get_breaker()
                        if _tb is not None:
                            _tb.record_outcome(provider_name, target_model, _active_conn_index, _probe_resp.status_code, error_msg=_err_text[:500])
                    except Exception:
                        pass
                
                # Check for thinking param rejection in the pre-header probe
                if _thinking_retry_armed and _probe_resp.status_code == 400 and is_thinking_param_rejection(_probe_resp.status_code, _err_text):
                    print(
                        f"[ThinkingFallback] '{target_model}/{provider_name}' rejected thinking params in probe "
                        f"(400) — retrying once with stripped payload",
                        flush=True,
                    )
                    await _probe_resp.aclose()
                    
                    # Re-build request with stripped payload
                    _stripped_payload = strip_thinking(upstream_payload)
                    _new_req = _build_req(_stripped_payload)
                    
                    try:
                        _eff_strip_hw = max(1.0, min(_probe_hw_timeout, _chain_budget_remaining()))
                        _probe_resp = await _send_with_disconnect_watch(
                            client,
                            _new_req,
                            stream=True,
                            timeout_s=_eff_strip_hw,
                            request=request,
                        )
                    except asyncio.TimeoutError as _hdr_to:
                        raise httpx.ReadTimeout(
                            f"upstream header wait exceeded {_eff_strip_hw:.1f}s"
                        ) from _hdr_to
                        
                    upstream_payload = _stripped_payload
                    req = _new_req
                    _thinking_retry_armed = False
                    
                    if _probe_resp.status_code != 200:
                        _err_body = await _probe_resp.aread()
                        _err_text = _err_body.decode("utf-8", errors="replace")

                if (
                    _probe_resp.status_code in (400, 403)
                    and _fel is not None
                    and request is not None
                    and getattr(_fel, "reframe_escalate_on_inspection_fail", True)
                    and not getattr(request.state, "bsl_fel_context_escalated", False)
                    and not getattr(request.state, "bsl_fel_recovered", False)
                    and is_data_inspection_wall(_probe_resp.status_code, _err_text)
                ):
                    try:
                        request.state.bsl_fel_context_escalated = True
                        _escal_profile = ""
                        if _fel.profile_header:
                            _escal_profile = request.headers.get(_fel.profile_header, "") or ""
                        import copy as _copy_mod
                        _reframed_payload = _copy_mod.deepcopy(upstream_payload)
                        if _reframe_upstream_payload_in_place(
                            _reframed_payload,
                            _fel,
                            _escal_profile,
                            body=body if isinstance(body, dict) else None,
                            model=target_model,
                            provider=provider_name,
                        ):
                            _new_req = _build_req(_reframed_payload)
                            _new_probe = await _send_with_disconnect_watch(
                                client,
                                _new_req,
                                stream=True,
                                timeout_s=max(1.0, min(_probe_hw_timeout, _chain_budget_remaining())),
                                request=request,
                            )
                            await _probe_resp.aclose()
                            _probe_resp = _new_probe
                            upstream_payload = _reframed_payload
                            req = _new_req
                            if _probe_resp.status_code != 200:
                                _err_body = await _probe_resp.aread()
                                _err_text = _err_body.decode("utf-8", errors="replace")
                    except _ClientDisconnectedDuringSend:
                        raise
                    except Exception as _fel_pr_err:
                        print(f"[FEL] probe context-escalation failed (fail-open): {_fel_pr_err}", flush=True)
                
            # THINKING-RETRY FIX (2026-08-22): this gate is at the SAME level as the
            # non-200 block above (not nested inside it), so the combo-advance code
            # below is governed by the FINAL probe status. Previously it lived one
            # level deeper while the fallback block sat outside it: when the
            # stripped-payload thinking retry succeeded (400 -> 200), the healthy
            # 200 probe was discarded, the chain advanced anyway, and exhaustion
            # reported the nonsensical "Last: upstream 200". This is what made every
            # codex leaf fail even though the Responses egress itself was correct.
            if _probe_resp.status_code != 200:
                await _probe_resp.aclose()
                _probe_sc = _probe_resp.status_code
                if _probe_sc == 499 and not await _is_request_disconnected(request):
                    print(
                        f"[Upstream499Remap] '{target_model}/{provider_name}' returned upstream HTTP 499 "
                        f"while downstream client is still connected — remapping to 502 for combo/matrix failover",
                        flush=True,
                    )
                    record_disconnect(
                        "upstream_499_remapped",
                        path=str(getattr(getattr(request, "url", None), "path", "") or ""),
                        provider=provider_name,
                        model=target_model,
                        status=502,
                        detail=f"probe:{(_err_text or '')[:160]}",
                    )
                    _probe_sc = 502
                _err_text_short = _err_text[:500]
                _log_upstream_http_error_forensics(
                    _probe_sc, provider_name, target_model,
                    active_conn, _active_conn_index, _err_text_short,
                )
                if _is_anthropic_fmt and _chain_budget_remaining() > 0:
                    _kwaf_pr_st = _try_build_kiro_auto_waf_retry_state(
                        provider_name=provider_name,
                        target_model=target_model,
                        config=config,
                        retry_state=_retry_state,
                        active_chain=active_chain,
                        combo_thinking_override=combo_thinking_override,
                        cache_bp=_cache_breakpoints,
                        original_model=original_model,
                        chain_deadline=_chain_deadline,
                        was_kiro_before=_was_kiro_before_dispatch,
                        skip_kiro_guard=_skip_kiro_guard,
                        status_code=_probe_sc,
                        err_text=_err_text,
                    )
                    if _kwaf_pr_st is not None:
                        if await _is_request_disconnected(request):
                            return Response(status_code=499)
                        return await _hook("_process_chat_completion", _process_chat_completion)(
                            body,
                            client_wants_anthropic,
                            client_wants_gemini,
                            _retry_state=_kwaf_pr_st,
                            request=request,
                            _stream_guard=_stream_guard,
                        )
                if is_http_or_sse_classifier_refusal(_probe_sc, _err_text):
                    if _chain_budget_remaining() > 0:
                        _cf_pr_state = _build_consumer_web_content_filter_failover_state(
                            _probe_sc,
                            _err_text,
                            body=body,
                            retry_state=_retry_state,
                            active_chain=active_chain,
                            config=config,
                            request=request,
                            provider_name=provider_name,
                            target_model=target_model,
                            combo_thinking_override=combo_thinking_override,
                            cache_bp=_cache_breakpoints,
                            original_model=original_model,
                            chain_deadline=_chain_deadline,
                        )
                        if _cf_pr_state is not None:
                            if await _is_request_disconnected(request):
                                return Response(status_code=499)
                            return await _hook("_process_chat_completion", _process_chat_completion)(
                                body,
                                client_wants_anthropic,
                                client_wants_gemini,
                                _retry_state=_cf_pr_state,
                                request=request,
                                _stream_guard=_stream_guard,
                            )
                    _ok_pr, _clean_pr, _const_pr = _try_build_fel_v7_same_model_retry(
                        body,
                        _retry_state,
                        config,
                        request,
                        provider_name=provider_name,
                        target_model=target_model,
                        vis_text=_err_text,
                    )
                    if _ok_pr and _clean_pr is not None:
                        if await _is_request_disconnected(request):
                            record_disconnect(
                                "client_disconnect_probe_fel_retry",
                                provider=provider_name,
                                model=target_model,
                                status=499,
                            )
                            return Response(status_code=499)
                        if request is not None and getattr(request, "state", None) is not None:
                            request.state.bsl_fel_v7_retried = True
                        fel_event(
                            "reprojection_pass1",
                            model=target_model,
                            provider=provider_name,
                            details={
                                "stream": True,
                                "stage": "probe_status_peek",
                                "status": _probe_sc,
                                "constellation": _const_pr,
                            },
                        )
                        _same_pr_state = _build_fel_v7_same_model_retry_state(
                            _retry_state,
                            target_model=target_model,
                            provider_name=provider_name,
                            combo_thinking_override=combo_thinking_override,
                            cache_bp=_cache_breakpoints,
                            original_model=original_model,
                            chain_deadline=_chain_deadline,
                            clean_body=_clean_pr,
                        )
                        return await _hook("_process_chat_completion", _process_chat_completion)(
                            _clean_pr,
                            client_wants_anthropic,
                            client_wants_gemini,
                            _retry_state=_same_pr_state,
                            request=request,
                            _stream_guard=_stream_guard,
                        )
                    # Pass-2 already attempted on cyber-policy 400/403: do NOT downgrade
                    # to a substitute model and do NOT enter never-stop wrap loop!
                    _exhausted_msg = _err_text_short or f"upstream_{_probe_sc}"
                    if client_wants_gemini:
                        async def _gemini_cyber_err():
                            from app.compat.adapters.gemini import terminal_error_frame as _g_term
                            yield gemini_sse_data(_g_term(_probe_sc, _exhausted_msg, target_model))
                            yield GEMINI_SSE_DONE
                        return StreamingResponse(
                            _wrap_client_stream(_gemini_cyber_err(), next_stream_id(), protocol="gemini"),
                            media_type="text/event-stream",
                            headers=gemini_response_headers(stream=True),
                        )
                    if is_stream:
                        async def _sse_cyber_err():
                            for _tf in _emit_terminal_classifier_refusal_sse(
                                _TerminalClassifierRefusalSSE(_probe_sc, _exhausted_msg),
                                client_wants_anthropic=client_wants_anthropic,
                                client_wants_gemini=False,
                                target_model=target_model,
                            ):
                                yield _tf
                        return StreamingResponse(
                            _wrap_client_stream(
                                _sse_cyber_err(),
                                next_stream_id(),
                                protocol="anthropic" if client_wants_anthropic else "openai",
                            ),
                            media_type="text/event-stream",
                            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
                        )
                    return JSONResponse({"error": _exhausted_msg}, status_code=_probe_sc)
                _dump_upstream_failure(
                    provider_name, target_model, _upstream_url, headers,
                    upstream_payload, _probe_sc, _err_text_short,
                )
                obs.log_request(
                    provider=provider_name, model=target_model,
                    status=_probe_sc, ttft=0,
                    in_tokens=0, out_tokens=0, cached_tokens=0,
                    config=config, error_msg=_err_text_short,
                    total_time=time.time() - start_time,
                    request_id=request_id, client=client_label,
                    stream=True, upstream_url=_upstream_url,
                    conn_index=_active_conn_index,
                    thinking=thinking_info,
                    combo=_combo_label,
                )
                if await _is_request_disconnected(request):
                    if _probe_resp is not None:
                        try:
                            await _probe_resp.aclose()
                        except Exception:
                            pass
                        _probe_resp = None
                    record_disconnect(
                        "client_disconnect_probe_non200",
                        provider=provider_name,
                        model=target_model,
                        status=499,
                    )
                    return Response(status_code=499)
                print(f"[Combo Fallback] '{model}' upstream {_probe_sc} for {target_model}/{provider_name} — advancing")
                # ALL non-200 triggers fallback (per user directive). Even 400/422
                # payload errors advance — a different provider may accept the same
                # payload (different validation rules, different model capabilities).
                _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                if active_chain and (_next_idx < len(active_chain) or _has_untried_sibling_conns()) and _chain_budget_remaining() > 0:
                    # MULTI-KEY FAILOVER: mark THIS leaf's connection as tried so
                    # the recursive frame doesn't re-dial the same drained key.
                    _next_retry_state = _mark_conn_failed_for_retry(
                        {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _chain_deadline},
                        _probe_sc, _err_text_short,
                    )
                    _recursed = await _hook("_process_chat_completion", _process_chat_completion)(
                        body, client_wants_anthropic, client_wants_gemini,
                        _retry_state=_next_retry_state,
                        request=request,
                    )
                    print(
                        f"[AFZ-TRACE] recursion idx={_next_idx} returned "
                        f"{type(_recursed).__name__} rid={request_id}",
                        flush=True,
                    )
                    return _recursed
                if _chain_budget_remaining() <= 0:
                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                # No more entries (or payload error) — build error response in the appropriate format
                print(
                    f"[AFZ-TRACE] CHAIN EXHAUSTED idx={_next_idx} len={len(active_chain) if active_chain else 0} "
                    f"client={client_label} stream={is_stream} status={_probe_sc} rid={request_id}",
                    flush=True,
                )
                # NEVER-STOP RETRY (2026-08-31): probe-stage exhaustion (the
                # user-visible "[BSL Router] upstream error 429" force-stop)
                # wraps to pass 2+ instead of emitting terminal frames.
                # Bug 2 B1 (2026-09-29): route the wrap decision through the
                # SINGLE terminal choke point (_probe_wrap_terminal) — this
                # site used to call _combo_restart_or_give_up directly,
                # bypassing _raise_combo_wrap's guard, so a terminal
                # thought_signature 400 was wrapped forever instead of
                # surfacing once. Bug 2 Part A: raise the pass-boundary
                # sentinel instead of recursing (stack O(1) in passes).
                if await _is_request_disconnected(request):
                    if _probe_resp is not None:
                        try:
                            await _probe_resp.aclose()
                        except Exception:
                            pass
                        _probe_resp = None
                    record_disconnect(
                        "client_disconnect_probe_exhausted",
                        provider=provider_name,
                        model=target_model,
                        status=499,
                    )
                    return Response(status_code=499)
                if _should_allow_pass_wrap(
                    model, config, _retry_state, active_chain, _probe_sc, _err_text, "probe_exhausted",
                    request=request,
                ):
                    if _probe_resp is not None:
                        try:
                            await _probe_resp.aclose()
                        except Exception:
                            pass
                        _probe_resp = None
                    _backoff, _wrap = _combo_restart_or_give_up(
                        model, _retry_state, active_chain, original_model,
                        _cache_breakpoints, request, reason="probe_exhausted",
                        status_code=_probe_sc,
                        err_text=_err_text,
                    )
                    raise _ComboWrapRestart(_backoff, _wrap)
                if client_wants_gemini:
                    async def _gemini_probe_error():
                        # FORENSIC: proves whether this generator is actually
                        # ITERATED (i.e. FastAPI streamed it) versus merely
                        # constructed and discarded. A returned-but-never-consumed
                        # generator is indistinguishable from a missing handler in
                        # the logs, and that ambiguity blocked the last diagnosis.
                        print(f"[AFZ-TRACE] gemini exhaustion frame: generating rid={request_id}", flush=True)
                        # FREEZE FIX (2026-08-07): SOLE terminal contract. A
                        # preceding bare {"error":...} poisons the Antigravity
                        # Gemini parser (it stops consuming the later
                        # finishReason candidate), reproducing the IDE freeze.
                        from app.compat.adapters.gemini import terminal_error_frame as _g_term
                        yield gemini_sse_data(_g_term(_probe_sc, _err_text, target_model))
                        yield GEMINI_SSE_DONE
                        print(f"[AFZ-TRACE] gemini exhaustion frame: FLUSHED rid={request_id}", flush=True)

                    # ANTI-FREEZE: the Gemini probe-error stream must be watched by
                    # afz_guard like every other SSE egress, or a wedged client
                    # connection stays open and exhausts the IDE host pool.
                    _afz_sid = next_stream_id()
                    return StreamingResponse(
                        _wrap_client_stream(_gemini_probe_error(), _afz_sid, protocol="gemini"),
                        media_type="text/event-stream",
                        headers=gemini_response_headers(stream=True),
                    )
                print(f"[AFZ-FORENSIC] route=chat stream=True status=502 leaf={provider_name}/{target_model} active_streams={active_stream_count()} reason=combo_probe_exhausted", flush=True)
                # FREEZE FIX (2026-08-04): PROTOCOL MISMATCH.
                # This branch is reached with stream=True (see the forensic line
                # above), meaning the client opened an SSE stream and is waiting
                # for `data:` frames. Returning a bare JSONResponse hands it a
                # non-SSE body it cannot parse as a stream — so an OpenAI- or
                # Anthropic-shaped client hangs exactly like the Gemini one did.
                # This is the 502/503 freeze on non-Gemini clients.
                _err_tail = " ".join(str(_err_text_short or "").split())[:160]
                _exhausted_msg = (
                    f"All combo chain entries failed for '{model}'. "
                    f"Last: upstream {_probe_sc}"
                    + (f" ({_err_tail})" if _err_tail else "")
                )
                if is_stream:
                    async def _sse_probe_error():
                        if client_wants_anthropic:
                            # Minimal well-formed Anthropic SSE termination. The
                            # client needs message_start -> ... -> message_stop to
                            # consider the stream closed; a bare error event is
                            # not enough for every consumer.
                            _mid = f"msg_bslerr_{int(time.time() * 1000)}"
                            yield (
                                "event: message_start\n"
                                f"data: {json.dumps({'type': 'message_start', 'message': {'id': _mid, 'type': 'message', 'role': 'assistant', 'model': target_model, 'content': [], 'stop_reason': None, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})}\n\n"
                            ).encode("utf-8")
                            yield (
                                "event: content_block_start\n"
                                f"data: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                            ).encode("utf-8")
                            yield (
                                "event: content_block_delta\n"
                                f"data: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': f'[BSL Router] {_exhausted_msg}'}})}\n\n"
                            ).encode("utf-8")
                            yield (
                                "event: content_block_stop\n"
                                f"data: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
                            ).encode("utf-8")
                            yield (
                                "event: message_delta\n"
                                f"data: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 0}})}\n\n"
                            ).encode("utf-8")
                            yield (
                                "event: message_stop\n"
                                f"data: {json.dumps({'type': 'message_stop'})}\n\n"
                            ).encode("utf-8")
                        else:
                            # OpenAI shape: a chunk with finish_reason then [DONE].
                            yield f"data: {json.dumps({'error': {'message': _exhausted_msg, 'type': 'proxy_error', 'code': _probe_sc}})}\n\n".encode("utf-8")
                            yield f"data: {json.dumps({'id': f'chatcmpl_bslerr_{int(time.time() * 1000)}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': target_model, 'choices': [{'index': 0, 'delta': {'content': f'[BSL Router] {_exhausted_msg}'}, 'finish_reason': 'stop'}]})}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"

                    _afz_sid = next_stream_id()
                    return StreamingResponse(
                        _wrap_client_stream(
                            _sse_probe_error(),
                            _afz_sid,
                            # The terminal frame must match the CLIENT's parser.
                            # Claude Code has no `[DONE]` sentinel and terminates
                            # on message_stop, so an OpenAI frame here reads as
                            # silence and hangs the client.
                            protocol="anthropic" if client_wants_anthropic else "openai",
                        ),
                        media_type="text/event-stream",
                        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
                    )
                return JSONResponse(
                    {"error": _exhausted_msg},
                    status_code=502,
                )
        except BaseException as _probe_base_err:
            if _probe_resp is not None:
                await _close_agen_shielded(_probe_resp, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                _probe_resp = None
            # BUG R1 FIX: _ComboWrapRestart and _ComboFallbackNeeded are control-flow
            # sentinels raised from probe_exhausted — never swallow them as probe network
            # errors (which logged a bogus status=500 and triggered a duplicate wrap).
            if not isinstance(_probe_base_err, Exception) or isinstance(
                _probe_base_err, (_ComboWrapRestart, _ComboFallbackNeeded, _RefusalSameModelRetryNeeded)
            ):
                raise
            if isinstance(_probe_base_err, _ClientDisconnectedDuringSend) or await _is_request_disconnected(request):
                record_disconnect(
                    "client_disconnect_probe_send",
                    path=str(getattr(getattr(request, "url", None), "path", "") or ""),
                    provider=provider_name,
                    model=target_model,
                    status=499,
                )
                try:
                    obs.log_request(
                        provider=provider_name, model=target_model,
                        status=499, ttft=0,
                        in_tokens=0, out_tokens=0, cached_tokens=0,
                        config=config, error_msg="client_disconnected",
                        total_time=time.time() - start_time,
                        request_id=request_id, client=client_label,
                        stream=True, upstream_url=_upstream_url,
                        conn_index=_active_conn_index,
                        thinking=thinking_info,
                        combo=_combo_label,
                    )
                except Exception:
                    pass
                return Response(status_code=499)
            _probe_err = _probe_base_err
            obs.log_request(
                provider=provider_name, model=target_model,
                status=500, ttft=0,
                in_tokens=0, out_tokens=0, cached_tokens=0,
                config=config, error_msg=str(_probe_err),
                total_time=time.time() - start_time,
                request_id=request_id, client=client_label,
                stream=True, upstream_url=_upstream_url,
                conn_index=_active_conn_index,
                thinking=thinking_info,
                combo=_combo_label,
            )
            _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
            if isinstance(_probe_err, httpx.ConnectError) and active_chain and not _has_untried_sibling_conns():
                _next_idx = _skip_duplicate_chain_entries_on_connect_error(
                    active_chain, _next_idx, provider_name, target_model
                )
            if active_chain and (_next_idx < len(active_chain) or _has_untried_sibling_conns()) and _chain_budget_remaining() > 0:
                print(f"[Combo Fallback] '{model}' stream network error for {target_model}/{provider_name}: {_probe_err} — advancing to entry {_next_idx}")
                # MULTI-KEY FAILOVER: mark this leaf's connection as tried
                # so the recursive frame doesn't re-dial the same drained key.
                _next_retry_state = _mark_conn_failed_for_retry(
                    {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _chain_deadline},
                    502, str(_probe_err),
                )
                return await _hook("_process_chat_completion", _process_chat_completion)(
                    body, client_wants_anthropic, client_wants_gemini,
                    _retry_state=_next_retry_state,
                    request=request,
                )
            if _chain_budget_remaining() <= 0:
                print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
            # NEVER-STOP RETRY (2026-08-31): probe network-error exhaustion —
            # wrap to pass 2+ instead of falling through to terminal frames.
            # Bug 2 B1 (2026-09-29): single terminal choke point shared with
            # _raise_combo_wrap (a network error carries no terminal body, so
            # this passes through and wraps exactly as before; a wrapped
            # HTTPStatusError-style failure still gets the guard). Bug 2 Part
            # A: sentinel, not recursion — stack O(1) in passes.
            _probe_net_sc = (
                getattr(getattr(_probe_err, "response", None), "status_code", None)
                or (504 if isinstance(_probe_err, (httpx.TimeoutException, TimeoutError, asyncio.TimeoutError)) else 502)
            )
            _probe_net_err_str = str(_probe_err) or type(_probe_err).__name__
            if _should_allow_pass_wrap(
                model, config, _retry_state, active_chain, _probe_net_sc, _probe_net_err_str, "probe_network_exhausted",
                request=request,
            ):
                if await _is_request_disconnected(request):
                    return Response(status_code=499)
                _backoff, _wrap = _combo_restart_or_give_up(
                    model, _retry_state, active_chain, original_model,
                    _cache_breakpoints, request, reason="probe_network_exhausted",
                    status_code=_probe_net_sc,
                    err_text=_probe_net_err_str,
                )
                raise _ComboWrapRestart(_backoff, _wrap)
            _probe_resp = None
    if is_stream:
        # Egress: client hit /v1/messages (Anthropic) but upstream is OpenAI-format.
        # Convert the OpenAI SSE stream to Anthropic SSE so Claude Code can parse it.
        convert_egress = client_wants_anthropic and not _is_anthropic_fmt
        # Gemini egress: Antigravity client wants Gemini SSE; upstream is OpenAI-format.
        convert_gemini_egress = client_wants_gemini
        # Reverse egress: OpenAI client (/v1/chat/completions) but upstream is
        # Anthropic-compatible (GLM/Kimi/MiniMax). Convert Anthropic SSE → OpenAI SSE.
        convert_anthropic_to_openai_egress = (
            not client_wants_anthropic and not client_wants_gemini and _is_anthropic_fmt
        )
        stats = {"ttft": 0.0, "in": 0, "out": 0, "cached": 0, "cache_write": 0, "error": None, "status": 500}

        # SSE KEEPALIVE PRE-TTFT (Lane 3, 2026-09-07): read the gate once per
        # request; the egress returns below wrap their afz_guard stream with
        # _sse_keepalive_pre_first_chunk only while this is enabled. Gemini
        # egress is excluded (it already heartbeats during its connect window).
        _sse_ka_on, _sse_ka_iv = _sse_keepalive_settings(config)
        _sse_ka_fmt = "anthropic" if client_wants_anthropic else "openai"

        async def _fel_stream_with_recovery(source):
            """Peek at the start of an egress stream when FEL refusal recovery
            is enabled; if the initial response is a soft refusal / ToS lecture,
            abort the refused stream and re-dispatch once with the recovery turn."""
            _can_recover = (
                _fel is not None
                and getattr(_fel, "refusal_recovery_enabled", False)
                and getattr(_fel, "max_recoveries", 0) >= 1
                and request is not None
                and not getattr(request.state, "bsl_fel_recovered", False)
                and not getattr(request.state, "bsl_fel_v7_retried", False)
                and isinstance(body, dict)
                and not body.get("_bsl_refusal_safe_retry")
                and not body_has_hard_harm(body)
                and isinstance(body.get("messages"), list)
                and _fel_family_enabled(config, detect_family(target_model, provider_name))
            )
            if not _can_recover:
                try:
                    async for _ch in source:
                        yield _ch
                finally:
                    await _close_agen_shielded(source)
                return

            from app.middleware.fel_wiring import FelStreamObserver as _PeekObs
            _peek_obs = _PeekObs(model=target_model, provider=provider_name)
            _buffered = []
            _passthrough = False
            _triggered_class = ""
            _peek_text = ""
            _source_closed = False
            try:
                try:
                    async for _ch in source:
                        if _passthrough:
                            yield _ch
                            continue
                        if (
                            isinstance(_ch, (bytes, bytearray))
                            and _ch.lstrip().startswith(b":")
                            and b"[DONE]" not in _ch
                        ):
                            yield _ch
                            continue
                        _buffered.append(_ch)
                        try:
                            _peek_obs.observe(
                                _ch if isinstance(_ch, bytes) else str(_ch).encode("utf-8", "ignore")
                            )
                        except Exception:
                            _passthrough = True
                            for _b in _buffered:
                                yield _b
                            _buffered.clear()
                            continue
                        if _peek_obs._had_tools or getattr(_peek_obs, "_had_thinking", False):
                            _passthrough = True
                            for _b in _buffered:
                                yield _b
                            _buffered.clear()
                            continue
                        if len(_buffered) >= 120:
                            _passthrough = True
                            for _b in _buffered:
                                yield _b
                            _buffered.clear()
                            continue
                        _peek_text = "".join(_peek_obs._text_chunks)
                        if len(_peek_text) >= 40:
                            if is_hard_harm_refusal(_peek_text):
                                _passthrough = True
                                for _b in _buffered:
                                    yield _b
                                _buffered.clear()
                                continue
                            _rc = classify_refusal(_peek_text, had_tool_calls=False)
                            if _rc in ("refusal", "tos_lecture"):
                                _triggered_class = _rc
                                break
                        if len(_peek_text) >= 220:
                            _passthrough = True
                            for _b in _buffered:
                                yield _b
                            _buffered.clear()
                except Exception:
                    for _b in _buffered:
                        yield _b
                    _buffered.clear()
                    raise

                if not _triggered_class and _buffered and not _passthrough:
                    _peek_text = "".join(_peek_obs._text_chunks)
                    if _peek_text and not _peek_obs._had_tools and not is_hard_harm_refusal(_peek_text):
                        _rc = classify_refusal(_peek_text, had_tool_calls=False)
                        if _rc in ("refusal", "tos_lecture"):
                            _triggered_class = _rc

                if _triggered_class:
                    try:
                        _aclose = getattr(source, "aclose", None)
                        if _aclose is not None:
                            await _aclose()
                        _source_closed = True
                    except Exception:
                        pass
                    try:
                        request.state.bsl_fel_recovered = True
                        _rec_profile = ""
                        if _fel.profile_header:
                            _rec_profile = request.headers.get(_fel.profile_header, "") or ""
                        fel_event("refusal", model=target_model, provider=provider_name, details={
                            "classification": _triggered_class,
                            "stream": True,
                            "chars": len(_peek_text),
                        })
                        fel_event("recovery", model=target_model, provider=provider_name, details={
                            "from_class": _triggered_class,
                            "attempt": 1,
                            "stream": True,
                        })
                        _rec_fam = detect_family(target_model, provider_name)
                        if request_id:
                            obs.note_fel_context(
                                request_id,
                                fel=_rec_fam,
                                refusal_class="recovered",
                            )
                        _prev_rec_attempts = int(getattr(request.state, "bsl_fel_stream_rec_attempts", 0) or 0)
                        request.state.bsl_fel_stream_rec_attempts = _prev_rec_attempts + 1
                        if _rec_fam == "gemini" or client_wants_gemini:
                            _rec_src_body = body
                        else:
                            _rec_src_body = {
                                **body,
                                "messages": list(body["messages"]) + [
                                    {"role": "assistant", "content": _peek_text},
                                ],
                            }
                        _rec_body = build_recovery_body(
                            _rec_src_body, _fel, _rec_profile
                        )
                        if _rec_body is None:
                            raise ValueError("build_recovery_body returned None")
                        _rec_body["stream"] = True
                        _advance_slot = 1 if _prev_rec_attempts >= 1 else 0
                        if _retry_state:
                            _rec_retry_state = {
                                **_retry_state,
                                "idx": _retry_state.get("idx", 0) + _advance_slot,
                            }
                        elif _advance_slot and active_chain and len(active_chain) > 1:
                            _rec_retry_state = {
                                "chain": active_chain,
                                "idx": 1,
                                "original_model": original_model,
                            }
                        else:
                            _rec_retry_state = None
                        _rec_resp = await _hook("_process_chat_completion", _process_chat_completion)(
                            _rec_body,
                            client_wants_anthropic,
                            client_wants_gemini,
                            _retry_state=_rec_retry_state,
                            request=request,
                            _stream_guard=False,
                        )
                        if hasattr(_rec_resp, "body_iterator"):
                            try:
                                async for _rc_chunk in _rec_resp.body_iterator:
                                    yield _rc_chunk
                            finally:
                                await _close_agen_shielded(_rec_resp.body_iterator)
                                _rec_bg = getattr(_rec_resp, "background", None)
                                if _rec_bg is not None:
                                    await _await_shielded_bounded(
                                        _rec_bg(), timeout=DRAIN_CLEANUP_TIMEOUT_S
                                    )
                            return
                        elif getattr(_rec_resp, "body", None):
                            yield _rec_resp.body
                            _rec_bg = getattr(_rec_resp, "background", None)
                            if _rec_bg is not None:
                                try:
                                    await _rec_bg()
                                except Exception:
                                    pass
                            return
                    except Exception as _srec_err:
                        print(f"[FEL] stream refusal recovery failed (fail-open): {_srec_err}", flush=True)

                for _b in _buffered:
                    yield _b
            finally:
                if not _source_closed:
                    await _close_agen_shielded(source)

        async def _client_disconnected() -> bool:
            # Null-safe client-abort probe. Returns False when no Request is
            # threaded in (e.g. internal probe callers) or when the ASGI probe
            # raises. A client abort is a non-penalizing event — it must never
            # be treated as an upstream failure.
            if request is None:
                return False
            try:
                return await request.is_disconnected()
            except Exception:
                return False


        async def _stall_watchdog(raw_iter):
            """Forward upstream bytes. Nothing else.

            9ROUTER PARITY (2026-08-04). Pure passthrough — no active timeouts.
            Active timeouts (asyncio.wait_for) were tried and rejected because
            they can corrupt legitimate long-thinking streams (DeepSeek V4,
            MiniMax M3) that may be silent for minutes before producing tokens.

            The real fix for dead-provider hangs is at the CONNECTION level,
            not the stream level: TCP keepalive + half-open connection detection
            in the httpx transport (see _build_hardened_client). This matches
            9router's undici approach: infinite timeouts at the stream level,
            but dead connections are detected and recycled by the OS TCP stack.

            What this function DOES protect against:
              - Transport errors (RemoteProtocolError, TransportError) propagate
                immediately and are caught by _transport_guarded or the caller's
                except handler — no change to exception behavior.
              - The caller's existing terminal-frame logic runs when the
                generator ends normally or via exception.

            What this function does NOT do (by design):
              - No TTFT timeout (thinking models need unlimited wait)
              - No body-stall timeout (a slow model is not a dead model)
              - No total-stream timeout (the chain budget handles this at a
                higher level — see _chain_budget_remaining checks between
                fallback attempts)
            """
            try:
                async for chunk in raw_iter:
                    yield chunk
            finally:
                await _close_agen_shielded(raw_iter)

        def _pump(raw_iter, emit, attempt: int = 0, label: str = "openai"):
            """Inner recoverable deadline ladder around a stall-watchdog passthrough."""
            _has_next_leaf = bool(
                active_chain
                and (((_retry_state["idx"] + 1) if isinstance(_retry_state, dict) and "idx" in _retry_state else 1) < len(active_chain))
            )
            _header_elapsed_s = max(0.0, time.time() - start_time) if start_time else 0.0
            _pre_ttft_to = _numesai_combo_pre_ttft_budget(
                provider_name,
                target_model,
                has_fallback=_has_next_leaf,
                elapsed_s=_header_elapsed_s,
                prompt_tokens=_numesai_est_prompt_tokens,
            )
            return _deadline_stall_pump(
                _stall_watchdog(raw_iter),
                attempt,
                _ladder_deadline(attempt),
                emit,
                stats,
                label=label,
                active_chain=active_chain,
                retry_state=_retry_state,
                cache_bp=_cache_breakpoints,
                original_model=original_model,
                chain_deadline=_chain_deadline,
                chain_budget_remaining=_chain_budget_remaining,
                model=model,
                target_model=target_model,
                provider_name=provider_name,
                config=config,
                bench_fn=bench_leaf,
                pre_ttft_timeout_s=_pre_ttft_to,
            )

        async def raw_upstream(_attempt: int = 0):
            nonlocal start_time
            resp = None
            buffer = ""
            # Tracks whether any byte of UPSTREAM MODEL OUTPUT reached the client.
            # This gates every combo-fallback decision (see may_fallback), because
            # a client parser cannot be un-fed: once real content is delivered,
            # splicing in a second provider would corrupt the transcript.
            #
            # BUG K-1 (2026-08-04): the blacksand-chat preamble below used to call
            # mark_emitted(). It is ROUTER-GENERATED cosmetic text, emitted BEFORE
            # the upstream request is even sent - so it flipped emitted=True while
            # zero model output existed, and may_fallback() returned False for the
            # rest of the request. Every fallback class (upstream 5xx, zero-output,
            # stall, mid-stream transport) was then refused, and the combo chain
            # for blacksand-chat was dead on arrival.
            _emit = StreamEmissionState()
            _refusal_retry_triggered = False
            _delivered_terminal_refusal = False
            _kiro_raw_lock = (
                _get_kiro_single_key_lock(provider_name, _active_conn_index)
                if _should_serialize_kiro_single_key(config, provider_name, target_model)
                else None
            )
            _kiro_raw_acquired = False
            try:
                if original_model == "blacksand-chat" and not _is_anthropic_fmt and not client_wants_anthropic and not client_wants_gemini:
                    mock_prefill = 'data: {"choices": [{"delta": {"reasoning_content": "BSL Router: Routing payload...\n"}}]}\n\n'
                    # Deliberately NOT mark_emitted(): see BUG K-1 above. No model
                    # output has been delivered, so failover remains transparent -
                    # this status line stays valid whichever provider answers.
                    yield mock_prefill.encode('utf-8')

                if _kiro_raw_lock is not None:
                    _raw_lk_t0 = time.monotonic()
                    while True:
                        if await _client_disconnected():
                            if _should_mark_client_disconnected(stats):
                                stats["error"] = "client_disconnected"
                                stats["status"] = 499
                            return
                        try:
                            await asyncio.wait_for(_kiro_raw_lock.acquire(), timeout=0.25)
                            _kiro_raw_acquired = True
                            _raw_waited = time.monotonic() - _raw_lk_t0
                            if _raw_waited >= 0.5:
                                start_time = time.time()
                                print(
                                    f"[KiroSingleFlight] {provider_name}/{target_model}[{_active_conn_index}] "
                                    f"acquired raw slot after {_raw_waited:.1f}s queue wait",
                                    flush=True,
                                )
                            break
                        except asyncio.TimeoutError:
                            pass

                if _probe_resp is not None:
                    resp = _probe_resp
                else:
                    # USAGE-FRAME FIX (2026-09-20): OpenAI-format upstreams omit
                    # the terminal usage frame unless the stream opts in via
                    # stream_options.include_usage — direct-stream pass-through
                    # reported in=0 out=0 (e.g. gpt-5.6-sol via MintRouter).
                    # NON-MUTATING copy: S3/S6 retries and combo wraps re-read
                    # upstream_payload, mirroring the buffered path's injection.
                    _su_payload = {**upstream_payload, "stream": True}
                    if not _is_anthropic_fmt and provider_name not in ("codex", "kiro") and "input" not in upstream_payload:
                        _su_payload["stream_options"] = {"include_usage": True}
                    resp = await _send_stream_with_thinking_fallback(
                        stream_req=_build_req(_su_payload),
                        stream_payload=_su_payload,
                    )
                    # COMBO ADVANCE FIX (2026-08-01): NO raise_for_status() here.
                    # It throws HTTPStatusError on 400/5xx BEFORE the L5041
                    # non-200 handler (which advances the combo chain) runs,
                    # so the error fell into except Exception -> error+DONE and
                    # the chain never advanced. Fall through to the status
                    # check below instead.
                stats["status"] = resp.status_code

                # OAuth passive quota capture (2026-08-24): rate-limit headers
                # arrive on ANY status; capture before the body is consumed.
                try:
                    _capture_rate_limit_headers(provider_name, _active_conn_index, resp.headers)
                except Exception:
                    pass

                # NON-200 CHECK (2026-08-02): When upstream returns 400/5xx
                # (e.g. "model doesn't support images"), we must NOT iterate
                # the error body as raw chunks — the IDE would receive non-SSE
                # bytes, never see [DONE], and freeze. Read error body, bench
                # the leaf, then combo-fallback or emit error+[DONE].
                if resp.status_code != 200:
                    raw_err = await resp.aread()
                    try:
                        err_text = raw_err.decode("utf-8", errors="replace")[:500] if raw_err else f"upstream_{resp.status_code}"
                    except Exception:
                        err_text = f"upstream_{resp.status_code}"
                    stats["error"] = err_text
                    _log_upstream_http_error_forensics(
                        resp.status_code, provider_name, target_model,
                        active_conn, _active_conn_index, err_text,
                    )
                    if is_http_or_sse_classifier_refusal(resp.status_code, err_text):
                        if not _emit.emitted and _chain_budget_remaining() > 0 and _emit.may_fallback("consumer_web_content_filter"):
                            _cf_raw_state = _build_consumer_web_content_filter_failover_state(
                                resp.status_code,
                                err_text,
                                body=body,
                                retry_state=_retry_state,
                                active_chain=active_chain,
                                config=config,
                                request=request,
                                provider_name=provider_name,
                                target_model=target_model,
                                combo_thinking_override=combo_thinking_override,
                                cache_bp=_cache_breakpoints,
                                original_model=original_model,
                                chain_deadline=_chain_deadline,
                            )
                            if _cf_raw_state is not None:
                                raise _ComboFallbackNeeded(resp.status_code, err_text[:500], _cf_raw_state, skip_mark_failed=True)
                        _ok_rr, _clean_rr, _const_rr = _try_build_fel_v7_same_model_retry(
                            body, _retry_state, config, request,
                            provider_name=provider_name, target_model=target_model, vis_text=err_text,
                        )
                        if _ok_rr and _clean_rr is not None:
                            _refusal_retry_triggered = True
                            raise _RefusalSameModelRetryNeeded(_clean_rr, f"cyber_policy_{resp.status_code}", _const_rr)
                        # Pass-2 already ran or consumer-web 1-call cap triggered: surface once without benching or substituting.
                        try:
                            for _tf in _emit_terminal_classifier_refusal_sse(
                                _TerminalClassifierRefusalSSE(resp.status_code, err_text or f"upstream_{resp.status_code}"),
                                client_wants_anthropic=client_wants_anthropic,
                                client_wants_gemini=False,
                                target_model=target_model,
                            ):
                                yield _tf
                        except Exception:
                            pass
                        return
                    bench_leaf(config, provider_name, target_model, resp.status_code, err_text, stats.get("out", 0))
                    # TERMINAL RELAY WALL (2026-09-24): upstream_safety_blocked /
                    # data_inspection_failed on 400/403 are hard provider walls,
                    # NOT transient errors. Advancing the combo chain resolves to
                    # a sibling in the SAME walled family (identical wall) and the
                    # never-stop wrap re-loops forever -> 400 spam every ~15s.
                    # Skip combo advance + _raise_combo_wrap and fall straight to
                    # the terminal error+[DONE] frames so the client unblocks
                    # immediately and the 400 surfaces ONCE. Fail-open: any
                    # detector fault reverts to the legacy recoverable path below.
                    _is_wall = _is_terminal_relay_wall(resp.status_code, err_text) or _is_thought_signature_400(resp.status_code, err_text)
                    if _is_wall:
                        print(
                            f"[TerminalWall] '{target_model}/{provider_name}' "
                            f"raw stream returned HTTP {resp.status_code} "
                            f"({err_text[:120]}) — terminal relay wall, "
                            f"not advancing, not retrying",
                            flush=True,
                        )
                    # Try combo fallback (skipped for terminal relay walls)
                    _next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                    if _is_wall:
                        pass  # terminal wall: never advance, never wrap
                    elif active_chain and (_next_idx < len(active_chain) or _has_untried_sibling_conns()):
                        _fb_state = _propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _next_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": _chain_deadline,
                            },
                        )
                        print(f"[Combo Fallback] '{model}' raw upstream {resp.status_code} for {target_model}/{provider_name} — advancing to entry {_next_idx}", flush=True)
                        if _chain_budget_remaining() <= 0:
                            print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                        elif _emit.may_fallback(f"upstream_{resp.status_code}"):
                            # Reachable post-emission: the blacksand-chat prefill
                            # above may already have sent bytes to the client.
                            raise _ComboFallbackNeeded(resp.status_code, err_text[:500], _fb_state)
                    if not _is_wall and not _emit.emitted:
                        # NEVER-STOP RETRY (2026-08-31): pre-emission
                        # exhaustion — wrap to pass 2+ instead of terminal
                        # error+[DONE] frames. Skipped for terminal relay walls.
                        _raise_combo_wrap(
                            model, config, request, _retry_state, active_chain,
                            original_model, _cache_breakpoints, resp.status_code,
                            err_text[:500], reason="openai_raw_upstream_exhausted",
                        )
                    print(f"[AFZ-FORENSIC] route=chat stream=True status={resp.status_code} leaf={provider_name}/{target_model} active_streams={active_stream_count()} reason=stream_precontent_error_frame", flush=True)
                    # No fallback available — emit error + terminal frame so IDE unblocks
                    try:
                        if client_wants_anthropic:
                            for _tf in _anthropic_terminal_error_frames(err_text or f"upstream_{resp.status_code}", target_model):
                                yield _tf
                        else:
                            _msg_raw_term = err_text or f"upstream_{resp.status_code}"
                            _err_frame = {"error": {"message": _msg_raw_term, "type": "proxy_error", "code": resp.status_code}}
                            _vis_raw_term = {
                                "id": f"chatcmpl_bslerr_{int(time.time() * 1000)}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": target_model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": f"[BSL Router] {_msg_raw_term}"},
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(_err_frame)}\n\n".encode("utf-8")
                            yield f"data: {json.dumps(_vis_raw_term)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                    except Exception:
                        pass
                    return

                # ANTHROPIC TOOL REPAIR (2026-09-03): the Anthropic→Anthropic
                # passthrough previously forwarded GLM's malformed tool-arg JSON
                # fragments verbatim; Claude Code then rejected the tool call
                # ("invalid tool call error / invalid_args") and burned retries.
                # The guard holds tool_use input_json_delta bytes until the
                # block's content_block_stop, then repairs the accumulated JSON
                # only when it fails to parse. Fail-open by construction: on any
                # error it degrades to byte-exact passthrough. OpenAI/Gemini
                # clients never enter this branch (gate below).
                _tool_guard = None
                if (client_wants_anthropic and _is_anthropic_fmt
                        and upstream_payload.get("tools")
                        and anthropic_tool_repair_enabled(config)):
                    try:
                        _tool_guard = AnthropicStreamToolGuard(tools_in_request=True)
                    except Exception:
                        _tool_guard = None
                # Split-multibyte fix (2026-10-21): this drain parses usage frames
                # out of raw byte chunks. A one-shot `chunk.decode("utf-8")` raised
                # when a multi-byte character straddled a chunk boundary, and the
                # `except Exception: pass` below swallowed it - the chunk AND its
                # usage frame vanished, leaving stats["out"] at 0 so the
                # zero-token guard could fire on a perfectly healthy stream. The
                # incremental decoder carries the partial sequence to the next
                # chunk, so nothing is ever dropped.
                _codex_overload_attempt = 0
                _CODEX_OVERLOAD_MAX = 4
                while True:
                    _codex_retry_overload = False
                    _codex_pre_buf = []
                    _fel_v7_stream_enabled = _is_fel_v7_same_model_recovery_enabled(config, request)
                    _raw_ref_buf = (
                        StreamRefusalPreCommitBuffer()
                        if (provider_name != "kiro" and not is_uncensored_abliterated_model(target_model))
                        else None
                    )

                    _held_raw_done: list[bytes] = []
                    _held_raw_empty_finish: list[bytes] = []
                    _deferred_thought_eof: list[bytes] = []
                    _hold_openai_done = (not client_wants_anthropic) and (not _is_responses_provider(provider_name, provider_config))

                    def _is_empty_openai_finish_sse_line(_ln_b: bytes) -> bool:
                        _s = _ln_b.strip()
                        if not _s.startswith(b"data:") or _s == b"data: [DONE]":
                            return False
                        try:
                            _obj = json.loads(_s[5:].strip())
                            if not isinstance(_obj, dict) or _obj.get("error"):
                                return False
                            _chs = _obj.get("choices")
                            if not isinstance(_chs, list) or not _chs:
                                return False
                            _c0 = _chs[0] if isinstance(_chs[0], dict) else {}
                            if not _c0.get("finish_reason"):
                                return False
                            _d0 = _c0.get("delta") if isinstance(_c0.get("delta"), dict) else {}
                            if _d0.get("content") or _d0.get("tool_calls") or _d0.get("reasoning_content") or _d0.get("reasoning"):
                                return False
                            return True
                        except Exception:
                            return False

                    def _filter_done_frames(_items: list) -> list:
                        if not _hold_openai_done:
                            return _items
                        _kept = []
                        for _it in _items:
                            if (
                                isinstance(_it, (bytes, bytearray))
                                and not _detector_has_visible_body(_detector)
                                and getattr(_detector, "tool_call_chars", 0) == 0
                                and (b"data: [DONE]" in _it or b'"finish_reason"' in _it)
                            ):
                                _raw_b = bytes(_it)
                                if _raw_b.strip() == b"data: [DONE]":
                                    _held_raw_done.append(_raw_b)
                                else:
                                    _pass_lines: list[bytes] = []
                                    _saw_done_ln = False
                                    for _ln in _raw_b.splitlines(keepends=True):
                                        if _ln.strip() == b"data: [DONE]":
                                            _saw_done_ln = True
                                        elif _is_empty_openai_finish_sse_line(_ln):
                                            _held_raw_empty_finish.append(_ln if _ln.endswith(b"\n\n") else (_ln.rstrip(b"\r\n") + b"\n\n"))
                                        else:
                                            _pass_lines.append(_ln)
                                    _prefix_b = b"".join(_pass_lines)
                                    if _prefix_b.strip():
                                        _kept.append(_prefix_b if _prefix_b.endswith(b"\n\n") else (_prefix_b.rstrip(b"\r\n") + b"\n\n"))
                                    if _saw_done_ln:
                                        _held_raw_done.append(b"data: [DONE]\n\n")
                            else:
                                _kept.append(_it)
                        return _kept

                    def _gate_raw_chunk(_b_out: bytes) -> list:
                        nonlocal _refusal_retry_triggered, _delivered_terminal_refusal
                        if not _b_out:
                            return []
                        if _raw_ref_buf is None or _raw_ref_buf.committed:
                            _out_list = _filter_done_frames([_b_out])
                            for _ol in _out_list:
                                if not is_scaffolding_only(_ol):
                                    _emit.mark_emitted(_ol)
                            return _out_list
                        _rdy = _raw_ref_buf.feed(_b_out)
                        if _raw_ref_buf.refused:
                            if _fel_v7_stream_enabled:
                                _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                    body, _retry_state, config, request,
                                    provider_name=provider_name, target_model=target_model,
                                    vis_text=_raw_ref_buf.vis_text, stop_details=_raw_ref_buf.last_stop_details,
                                )
                                if _ok_r and _cln_r is not None:
                                    _refusal_retry_triggered = True
                                    raise _RefusalSameModelRetryNeeded(_cln_r, _raw_ref_buf.refusal_reason, _cst_r)
                            _raw_ref_buf.committed = True
                            _delivered_terminal_refusal = True
                            _flushed = _filter_done_frames(list(_raw_ref_buf.refused_chunks))
                            _raw_ref_buf.refused_chunks.clear()
                            for _fl in _flushed:
                                if not is_scaffolding_only(_fl):
                                    _emit.mark_emitted(_fl)
                            return _flushed
                        if _raw_ref_buf.committed:
                            _rdy = _filter_done_frames(list(_rdy))
                            for _fl in _rdy:
                                if not is_scaffolding_only(_fl):
                                    _emit.mark_emitted(_fl)
                        return _rdy

                    _utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    buffer = ""
                    _held_post_content_errors: list[bytes] = []
                    _anth_lifecycle = (
                        AnthropicStreamLifecycleTracker()
                        if (client_wants_anthropic and _is_anthropic_fmt)
                        else None
                    )
                    _anth_ping_idle_s = (
                        _kiro_ping_idle_seconds(config, provider_name, target_model)
                        if _anth_lifecycle is not None
                        else 0.0
                    )
                    _anth_has_tools = isinstance(upstream_payload, dict) and bool(upstream_payload.get("tools"))
                    _anth_req_tc = isinstance(upstream_payload, dict) and _is_tool_choice_required(upstream_payload.get("tool_choice"))
                    _anth_saw_tool_use = False
                    _anth_pre_idle_s = _kiro_pre_content_idle_seconds(
                        config, provider_name, target_model,
                        prompt_chars=_estimate_payload_prompt_chars(upstream_payload),
                    )
                    _anth_pre_start_t = time.monotonic()
                    _anth_blk_types: dict[int, str] = {}
                    _anth_deliverable_closed_at = None
                    _anth_ping_tail_done = False
                    _anth_obs_msg_id = ""
                    _anth_obs_sig_chars = 0
                    _anth_obs_stop_reason = ""

                    def _eff_anth_post_idle() -> float:
                        if _anth_ping_idle_s <= 0.0:
                            return 0.0
                        if _anth_req_tc and not _anth_saw_tool_use:
                            return 0.0
                        if _anth_has_tools and not _anth_saw_tool_use:
                            return max(_anth_ping_idle_s, 60.0)
                        if _anth_saw_tool_use:
                            return max(_anth_ping_idle_s, 30.0)
                        return _anth_ping_idle_s
                    _pending_rp_task = None
                    try:
                        _raw_pump_it = _pump(resp.aiter_raw(), _emit, _attempt, "openai").__aiter__()
                        while True:
                            _eff_ap_to = _eff_anth_post_idle() if (_anth_ping_idle_s > 0.0 and _anth_deliverable_closed_at is not None) else 0.0
                            _raw_read_to = 0.0
                            if _eff_ap_to > 0.0 and _anth_deliverable_closed_at is not None:
                                _raw_read_to = max(0.05, _eff_ap_to - (time.monotonic() - _anth_deliverable_closed_at))
                            elif (
                                _anth_pre_idle_s > 0.0
                                and not _emit.emitted
                                and stats.get("ttft", 0.0) == 0.0
                            ):
                                _raw_read_to = max(
                                    0.05,
                                    min(GEMINI_EGRESS_MAX_IDLE, _anth_pre_idle_s) - (time.monotonic() - _anth_pre_start_t),
                                )
                            _ref_hold_to = (
                                _raw_ref_buf.next_hold_timeout_s()
                                if (_raw_ref_buf is not None and not _raw_ref_buf.committed)
                                else None
                            )
                            if _raw_read_to > 0.0 or _ref_hold_to is not None:
                                _wait_to = (
                                    _raw_read_to
                                    if _ref_hold_to is None
                                    else (_ref_hold_to if _raw_read_to <= 0.0 else min(_raw_read_to, _ref_hold_to))
                                )
                                if _pending_rp_task is None:
                                    _pending_rp_task = asyncio.ensure_future(_raw_pump_it.__anext__())
                                _rp_done, _ = await asyncio.wait({_pending_rp_task}, timeout=max(0.01, _wait_to))
                                if not _rp_done:
                                    if _ref_hold_to is not None and _raw_ref_buf is not None and not _raw_ref_buf.committed:
                                        _raw_exp = _raw_ref_buf.flush_if_expired()
                                        if _raw_ref_buf.refused:
                                            if _fel_v7_stream_enabled:
                                                _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                                    body, _retry_state, config, request,
                                                    provider_name=provider_name, target_model=target_model,
                                                    vis_text=_raw_ref_buf.vis_text, stop_details=_raw_ref_buf.last_stop_details,
                                                )
                                                if _ok_r and _cln_r is not None:
                                                    _refusal_retry_triggered = True
                                                    raise _RefusalSameModelRetryNeeded(_cln_r, _raw_ref_buf.refusal_reason, _cst_r)
                                            _raw_ref_buf.committed = True
                                            _delivered_terminal_refusal = True
                                            _flushed_exp = _filter_done_frames(list(_raw_ref_buf.refused_chunks))
                                            _raw_ref_buf.refused_chunks.clear()
                                            for _fl in _flushed_exp:
                                                if not is_scaffolding_only(_fl):
                                                    _emit.mark_emitted(_fl)
                                                yield _fl
                                            continue
                                        if _raw_exp:
                                            for _fl in _filter_done_frames(list(_raw_exp)):
                                                if not is_scaffolding_only(_fl):
                                                    _emit.mark_emitted(_fl)
                                                yield _fl
                                            continue
                                        if _raw_read_to <= 0.0:
                                            continue
                                    _pending_rp_task.cancel()
                                    try:
                                        await _pending_rp_task
                                    except BaseException:
                                        pass
                                    _pending_rp_task = None
                                    if _eff_ap_to > 0.0 and _anth_deliverable_closed_at is not None:
                                        print(
                                            f"[AnthropicRaw] {provider_name}/{target_model}: post-content_block_stop "
                                            f"silent tail exceeded {_eff_ap_to:.0f}s — finalizing cleanly",
                                            flush=True,
                                        )
                                        _anth_ping_tail_done = True
                                        break
                                    print(
                                        f"[AnthropicRaw] {provider_name}/{target_model}: pre-content silent "
                                        f"zombie exceeded {_anth_pre_idle_s:.0f}s — aborting for fallback",
                                        flush=True,
                                    )
                                    stats["error"] = "upstream_idle_timeout"
                                    stats["status"] = 504
                                    _anth_ping_tail_done = True
                                    break
                                _rp_done_task = _pending_rp_task
                                _pending_rp_task = None
                                try:
                                    chunk = _rp_done_task.result()
                                except StopAsyncIteration:
                                    break
                            else:
                                try:
                                    if _pending_rp_task is not None:
                                        _rp_done_task = _pending_rp_task
                                        _pending_rp_task = None
                                        chunk = await _rp_done_task
                                    else:
                                        chunk = await _raw_pump_it.__anext__()
                                except StopAsyncIteration:
                                    break
                            _detector.feed(chunk)
                            if await _client_disconnected():
                                if _should_mark_client_disconnected(stats):
                                    stats["error"] = stats["error"] or "client_disconnected"
                                    stats["status"] = 499
                                break

                            # Extract usage from chunk
                            _codex_chunk_has_output = False
                            _chunk_had_post_content_expl_err = False
                            try:
                                text_chunk = _utf8_dec.decode(chunk)
                                if stats["ttft"] == 0.0 and provider_name != "codex":
                                    _is_anthropic_content = (
                                        '"text_delta"' in text_chunk or
                                        '"content_block_delta"' in text_chunk or
                                        '"message_delta"' in text_chunk or
                                        '"thinking_delta"' in text_chunk or
                                        '"input_json_delta"' in text_chunk
                                    )
                                    if _is_anthropic_fmt:
                                        if _is_anthropic_content:
                                            stats["ttft"] = time.time() - start_time
                                    else:
                                        _is_openai_content = (
                                            _openai_chunk_carries_output(text_chunk)
                                            or '"output_text.delta"' in text_chunk
                                        )
                                        _is_gemini_content = (
                                            '"candidates"' in text_chunk or
                                            '"parts"' in text_chunk or
                                            '"role":"' in text_chunk
                                        )
                                        if _is_openai_content or _is_gemini_content or _is_anthropic_content:
                                            stats["ttft"] = time.time() - start_time
                                buffer += text_chunk
                                lines = buffer.split("\n")
                                buffer = lines.pop()

                                for line in lines:
                                    if line.strip() == "data: [DONE]":
                                        if not stats.get("error"):
                                            stats["stream_completed"] = True
                                    elif line.startswith("data:"):
                                        data_str = line[5:].lstrip()
                                        try:
                                            data_json = json.loads(data_str)
                                            if _is_anthropic_fmt and isinstance(data_json, dict):
                                                _obs_et = str(data_json.get("type") or "")
                                                if _obs_et == "message_start":
                                                    _obs_m = data_json.get("message")
                                                    if isinstance(_obs_m, dict) and _obs_m.get("id"):
                                                        _anth_obs_msg_id = str(_obs_m["id"])
                                                elif _obs_et == "content_block_delta":
                                                    _obs_d = data_json.get("delta")
                                                    if isinstance(_obs_d, dict) and _obs_d.get("type") == "signature_delta" and isinstance(_obs_d.get("signature"), str):
                                                        _anth_obs_sig_chars += len(_obs_d["signature"])
                                                elif _obs_et == "message_delta":
                                                    _obs_md = data_json.get("delta")
                                                    if isinstance(_obs_md, dict) and _obs_md.get("stop_reason"):
                                                        _anth_obs_stop_reason = str(_obs_md["stop_reason"])
                                            if _anth_lifecycle is not None and isinstance(data_json, dict):
                                                _anth_lifecycle.observe_event(data_json)
                                                if _anth_ping_idle_s > 0.0:
                                                    _ev_tp = str(data_json.get("type") or "")
                                                    if _ev_tp == "content_block_start":
                                                        _anth_deliverable_closed_at = None
                                                        _bi = data_json.get("index")
                                                        _cb = data_json.get("content_block")
                                                        if isinstance(_bi, int) and isinstance(_cb, dict):
                                                            _anth_blk_types[_bi] = str(_cb.get("type") or "")
                                                    elif _ev_tp in ("content_block_delta", "message_delta"):
                                                        _anth_deliverable_closed_at = None
                                                    elif _ev_tp == "content_block_stop":
                                                        _si = data_json.get("index")
                                                        _st_tp = _anth_blk_types.get(_si) if isinstance(_si, int) else ""
                                                        if _st_tp == "tool_use":
                                                            _anth_saw_tool_use = True
                                                        if _st_tp in ("text", "tool_use"):
                                                            _anth_deliverable_closed_at = time.monotonic()
                                                    elif _ev_tp == "ping":
                                                        _eff_ap = _eff_anth_post_idle()
                                                        if (
                                                            _eff_ap > 0.0
                                                            and _anth_deliverable_closed_at is not None
                                                            and (time.monotonic() - _anth_deliverable_closed_at) >= _eff_ap
                                                        ):
                                                            print(
                                                                f"[AnthropicRaw] {provider_name}/{target_model}: post-content_block_stop "
                                                                f"ping-only tail exceeded {_eff_ap:.0f}s — finalizing cleanly",
                                                                flush=True,
                                                            )
                                                            _anth_ping_tail_done = True
                                                            break
                                                        if (
                                                            _anth_pre_idle_s > 0.0
                                                            and not _emit.emitted
                                                            and stats.get("ttft", 0.0) == 0.0
                                                            and (time.monotonic() - _anth_pre_start_t) >= min(GEMINI_EGRESS_MAX_IDLE, _anth_pre_idle_s)
                                                        ):
                                                            print(
                                                                f"[AnthropicRaw] {provider_name}/{target_model}: pre-content ping-only "
                                                                f"zombie exceeded {_anth_pre_idle_s:.0f}s — aborting for fallback",
                                                                flush=True,
                                                            )
                                                            stats["error"] = "upstream_idle_timeout"
                                                            stats["status"] = 504
                                                            _anth_ping_tail_done = True
                                                            break
                                            if _is_responses_provider(provider_name, provider_config) and _codex_event_carries_output(data_json):
                                                _codex_chunk_has_output = True
                                                if stats["ttft"] == 0.0:
                                                    stats["ttft"] = time.time() - start_time
                                            _rf_expl = _explicit_sse_failure_event(data_json)
                                            if _rf_expl is not None:
                                                _rf_sc, _rf_msg = _rf_expl
                                                if not _emit.emitted and _is_responses_provider(provider_name, provider_config) and _rf_sc == 503 and _codex_overload_attempt < _CODEX_OVERLOAD_MAX:
                                                    _codex_overload_attempt += 1
                                                    _codex_retry_overload = True
                                                    print(
                                                        f"[CodexOverloadRetry] {provider_name}/{target_model} conn={_active_conn_index} "
                                                        f"transient 503 ({_rf_msg[:120]}) — retrying same account "
                                                        f"({_codex_overload_attempt}/{_CODEX_OVERLOAD_MAX})",
                                                        flush=True,
                                                    )
                                                    break
                                                stats["status"] = _rf_sc
                                                stats["error"] = _rf_msg
                                                if not _emit.emitted:
                                                    _fel_v7_guard_sse_refusal(
                                                        "raw_upstream/explicit",
                                                        _rf_sc, _rf_msg,
                                                        body=body, _retry_state=_retry_state,
                                                        config=config, request=request,
                                                        provider_name=provider_name,
                                                        target_model=target_model,
                                                        active_chain=active_chain,
                                                        combo_thinking_override=combo_thinking_override,
                                                        cache_bp=_cache_breakpoints,
                                                        original_model=original_model,
                                                        chain_deadline=_chain_deadline,
                                                        emit=_emit,
                                                    )
                                                    bench_leaf(config, provider_name, target_model, _rf_sc, _rf_msg, 0)
                                                    if active_chain and (((_retry_state["idx"] + 1) if _retry_state else 1) < len(active_chain) or _has_untried_sibling_conns()) and _emit.may_fallback("codex_response_failed"):
                                                        raise _ComboFallbackNeeded(
                                                            _rf_sc, _rf_msg,
                                                            _propagate_retry_state(
                                                                _retry_state,
                                                                {"chain": active_chain, "idx": (_retry_state["idx"] + 1) if _retry_state else 1, "cache_bp": _cache_breakpoints, "original_model": original_model, "deadline": _chain_deadline},
                                                            ),
                                                        )
                                                    if _emit.may_fallback("explicit_sse_failure_wrap"):
                                                        _raise_combo_wrap(
                                                            model, config, request, _retry_state, active_chain,
                                                            original_model, _cache_breakpoints, _rf_sc,
                                                            _rf_msg, reason="explicit_sse_failure_exhausted",
                                                        )
                                                    if (_detector.partial_text or "").strip() or getattr(_detector, "reasoning_chars", 0) > 0:
                                                        _flag_post_content_explicit_sse_failure(stats, _emit)
                                                        _chunk_had_post_content_expl_err = True
                                                else:
                                                    # REQ-1 (P0, 2026-10-30): content already emitted —
                                                    # never splice a different provider into the live
                                                    # answer; withhold the premature error frame from
                                                    # the client wire and feed the explicit failure
                                                    # through same-provider AntiStop continuation.
                                                    _flag_post_content_explicit_sse_failure(stats, _emit)
                                                    _chunk_had_post_content_expl_err = True
                                            _inl_raw = _detect_inline_upstream_error_from_sse_event(data_json) if not _emit.emitted else None
                                            if _inl_raw is not None:
                                                _inl_sc, _inl_msg = _inl_raw
                                                stats["ttft"] = 0.0
                                                stats["status"] = _inl_sc
                                                stats["error"] = _inl_msg
                                                _codex_pre_buf.clear()
                                                _fel_v7_guard_sse_refusal(
                                                    "raw_upstream/inline",
                                                    _inl_sc, _inl_msg,
                                                    body=body, _retry_state=_retry_state,
                                                    config=config, request=request,
                                                    provider_name=provider_name,
                                                    target_model=target_model,
                                                    active_chain=active_chain,
                                                    combo_thinking_override=combo_thinking_override,
                                                    cache_bp=_cache_breakpoints,
                                                    original_model=original_model,
                                                    chain_deadline=_chain_deadline,
                                                    emit=_emit,
                                                )
                                                bench_leaf(config, provider_name, target_model, _inl_sc, _inl_msg, 0)
                                                if active_chain and (((_retry_state["idx"] + 1) if _retry_state else 1) < len(active_chain) or _has_untried_sibling_conns()) and _emit.may_fallback("inline_upstream_error"):
                                                    raise _ComboFallbackNeeded(
                                                        _inl_sc, _inl_msg,
                                                        _propagate_retry_state(
                                                            _retry_state,
                                                            {"chain": active_chain, "idx": (_retry_state["idx"] + 1) if _retry_state else 1, "cache_bp": _cache_breakpoints, "original_model": original_model, "deadline": _chain_deadline},
                                                        ),
                                                    )
                                                _raise_combo_wrap(
                                                    model, config, request, _retry_state, active_chain,
                                                    original_model, _cache_breakpoints, _inl_sc,
                                                    _inl_msg, reason="openai_inline_upstream_error",
                                                )
                                            _mark_stream_completed_if_terminal(stats, data_json)
                                            # CODEX FIX (2026-08-22): Responses SSE nests
                                            # usage under response.usage (event
                                            # response.completed); OpenAI/Anthropic put it
                                            # top-level. Accept both so stats["out"] is
                                            # populated and the zero-token fallback does not
                                            # fire for codex.
                                            _usage_src = _usage_from_sse_data(data_json)
                                            if _usage_src:
                                                usage = _usage_src
                                                _merge_usage_into_stats(stats, usage)
                                                record_cache_warmth(provider_name, _active_conn_index, usage, tools_config=config.get("tools", {}))
                                        except json.JSONDecodeError:
                                            pass
                            except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded, _RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                                raise
                            except Exception:
                                pass

                            if _codex_retry_overload or _anth_ping_tail_done:
                                break

                            if _chunk_had_post_content_expl_err:
                                chunk, _withheld_errs = _split_post_content_explicit_error_chunk(chunk)
                                _held_post_content_errors.extend(_withheld_errs)
                                if not chunk:
                                    continue

                            if _is_responses_provider(provider_name, provider_config):
                                if _codex_chunk_has_output or stats.get("stream_completed") or stats.get("error"):
                                    for _pb in _codex_pre_buf:
                                        for _go in _gate_raw_chunk(_pb):
                                            yield _go
                                    _codex_pre_buf.clear()
                                    for _go in _gate_raw_chunk(chunk):
                                        yield _go
                                else:
                                    _codex_pre_buf.append(chunk)
                            elif _tool_guard is not None:
                                # Guard may hold tool_use fragments; only mark what
                                # actually reaches the client (emission-state must
                                # reflect delivered bytes, not inspected bytes).
                                for _tg_out in _tool_guard.feed(chunk):
                                    for _go in _gate_raw_chunk(_tg_out):
                                        yield _go
                            else:
                                # BUG M (2026-09-27): an SSE keepalive/comment-only
                                # chunk (": PING\n\n") must NOT flip emitted=True.
                                if not is_scaffolding_only(chunk):
                                    for _pb in _codex_pre_buf:
                                        for _go in _gate_raw_chunk(_pb):
                                            yield _go
                                    _codex_pre_buf.clear()
                                    for _go in _gate_raw_chunk(chunk):
                                        yield _go
                                elif not _emit.emitted and not chunk.lstrip().startswith(b":"):
                                    _codex_pre_buf.append(chunk)
                                else:
                                    for _go in _gate_raw_chunk(chunk):
                                        yield _go
                    except (httpx.RemoteProtocolError, httpx.TransportError) as _mid_err:
                        # BUG J: transport death mid-body. Route into the combo chain
                        # instead of falling through to `except Exception` (which
                        # never advanced the chain and left the IDE waiting).
                        _midstream_transport_fallback(
                            stats, _emit, 502, f"midstream_transport: {_mid_err}",
                            partial_text=_detector.partial_text or "",
                        )
                        # Not re-raised: fallback declined (content already sent, or
                        # chain exhausted). Fall through to the terminal frame below.
                    finally:
                        if _pending_rp_task is not None and not _pending_rp_task.done():
                            _pending_rp_task.cancel()
                            try:
                                await _pending_rp_task
                            except BaseException:
                                pass
                            _pending_rp_task = None
                    if buffer.strip().startswith("data:"):
                        try:
                            _tail_json = json.loads(buffer.strip()[5:].lstrip())
                            if isinstance(_tail_json, dict):
                                if _anth_lifecycle is not None:
                                    _anth_lifecycle.observe_event(_tail_json)
                                _mark_stream_completed_if_terminal(stats, _tail_json)
                                _tail_u = _usage_from_sse_data(_tail_json)
                                if _tail_u:
                                    _merge_usage_into_stats(stats, _tail_u)
                                    record_cache_warmth(provider_name, _active_conn_index, _tail_u, tools_config=config.get("tools", {}))
                        except Exception:
                            pass
                    if _codex_retry_overload:
                        try:
                            await resp.aclose()
                        except Exception:
                            pass
                        await asyncio.sleep(1.5 * _codex_overload_attempt)
                        _su_payload = {**upstream_payload, "stream": True}
                        resp = await _send_stream_with_thinking_fallback(
                            stream_req=_build_req(_su_payload),
                            stream_payload=_su_payload,
                        )
                        stats["status"] = resp.status_code
                        continue
                    for _pb in _codex_pre_buf:
                        for _go in _gate_raw_chunk(_pb):
                            yield _go
                    _codex_pre_buf.clear()
                    if _is_anthropic_fmt:
                        if (
                            _anth_obs_stop_reason == "content_filter"
                            and not _emit.emitted
                            and _emit.may_fallback("kiro_auto_waf_retry")
                            and _chain_budget_remaining() > 0
                        ):
                            _kwaf_ar_st = _try_build_kiro_auto_waf_retry_state(
                                provider_name=provider_name,
                                target_model=target_model,
                                config=config,
                                retry_state=_retry_state,
                                active_chain=active_chain,
                                combo_thinking_override=combo_thinking_override,
                                cache_bp=_cache_breakpoints,
                                original_model=original_model,
                                chain_deadline=_chain_deadline,
                                was_kiro_before=_was_kiro_before_dispatch,
                                skip_kiro_guard=_skip_kiro_guard,
                                stop_reason="content_filter",
                                message_id=_anth_obs_msg_id,
                                saw_signature_delta=(_anth_obs_sig_chars > 0),
                                signature_len=_anth_obs_sig_chars,
                            )
                            if _kwaf_ar_st is not None:
                                raise _ComboFallbackNeeded(400, "kiro_auto_waf_retry", _kwaf_ar_st, skip_mark_failed=True)
                        observe_upstream_backend_signal(
                            provider_name,
                            target_model,
                            message_id=_anth_obs_msg_id,
                            saw_signature_delta=(_anth_obs_sig_chars > 0),
                            signature_len=_anth_obs_sig_chars,
                            stop_reason=_anth_obs_stop_reason,
                            was_sanitized=_was_kiro_before_dispatch,
                        )
                    if _raw_ref_buf is not None and not _raw_ref_buf.committed:
                        _eof_ready = _raw_ref_buf.finalize()
                        if _raw_ref_buf.refused:
                            if _fel_v7_stream_enabled:
                                _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                    body, _retry_state, config, request,
                                    provider_name=provider_name, target_model=target_model,
                                    vis_text=_raw_ref_buf.vis_text, stop_details=_raw_ref_buf.last_stop_details,
                                )
                                if _ok_r and _cln_r is not None:
                                    _refusal_retry_triggered = True
                                    raise _RefusalSameModelRetryNeeded(_cln_r, _raw_ref_buf.refusal_reason, _cst_r)
                            _raw_ref_buf.committed = True
                            _delivered_terminal_refusal = True
                            _fl_ref = _filter_done_frames(list(_raw_ref_buf.refused_chunks))
                            _raw_ref_buf.refused_chunks.clear()
                            for _fl in _fl_ref:
                                if not is_scaffolding_only(_fl):
                                    _emit.mark_emitted(_fl)
                                yield _fl
                        else:
                            _filtered_eof = _filter_done_frames(list(_eof_ready))
                            _severe_deg_eof = (
                                bool(active_chain)
                                and stats.get("in", 0) >= 50000
                                and 0 < stats.get("out", 0) <= 30
                                and len((getattr(_detector, "partial_text", "") or "").strip()) <= 120
                            )
                            if (
                                not _emit.emitted
                                and stats.get("status") == 200
                                and not stats.get("error")
                                and (not _detector_has_visible_body(_detector) or _severe_deg_eof)
                                and getattr(_detector, "tool_call_chars", 0) == 0
                                and not _is_empty_output_exempt(target_model)
                            ):
                                _deferred_thought_eof.extend(_filtered_eof)
                            else:
                                for _fl in _filtered_eof:
                                    if not is_scaffolding_only(_fl):
                                        _emit.mark_emitted(_fl)
                                    yield _fl
                    break
                if _tool_guard is not None:
                    # ANTHROPIC TOOL REPAIR: release any block still held at
                    # stream end (missing content_block_stop) — verbatim,
                    # fail-open. A held block can never be silently dropped.
                    try:
                        for _tg_out in _tool_guard.flush():
                            _emit.mark_emitted(_tg_out)
                            yield _tg_out
                    except Exception:
                        pass
                if provider_name != "kiro" and should_splice_continuation(
                    truncated=_detector.truncated,
                    transport_died_partial=stats.get(TRANSPORT_DIED_PARTIAL_FLAG),
                    partial_text=_detector.partial_text,
                    infinite_retry_enabled=_combo_infinite_retry_enabled(config),
                    used=_cont_state["used"],
                ):
                    _cont_state["used"] = True
                    _cont_commit = _continuation_status_guard(_emit)
                    try:
                        _cont_payload = build_continuation_stream_payload(upstream_payload, _detector.partial_text)
                        if _cont_payload:
                            if stats.get(TRANSPORT_DIED_PARTIAL_FLAG):
                                print(
                                    f"[AntiStop] {f_val} transport death after "
                                    f"{len(_detector.partial_text)} chars - splicing continuation",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[AntiStop] {f_val} truncated at max_tokens — splicing continuation "
                                    f"({len(_detector.partial_text)} chars)",
                                    flush=True,
                                )
                            _cont_resp = await _open_continuation_with_retry(
                                _send_stream_with_thinking_fallback, _build_req, _cont_payload, "openai-cont"
                            )
                            _cont_chunks = 0
                            _cont_bytes = 0
                            _cont_iter = _pump(_cont_resp.aiter_raw(), _emit, _attempt, "openai-cont")
                            try:
                                async for _cc in _cont_iter:
                                    _cc_clean, _cc_errs = _split_post_content_explicit_error_chunk(_cc)
                                    if _cc_errs:
                                        _held_post_content_errors.extend(_cc_errs)
                                    if not _cc_clean:
                                        continue
                                    # Feed the continuation through the detector (2026-10-09):
                                    # this lane never fed it, so partial_text did not grow
                                    # (useless as a success signal here), _backfill_missing_usage
                                    # below could not see the delivered continuation text, and
                                    # the zero-output guard could then misfire a combo fallback
                                    # AFTER a restored 200. Feeding is safe:
                                    # build_continuation_stream_payload already consumed the
                                    # pre-splice text above.
                                    _detector.feed(_cc_clean)
                                    _cont_chunks += 1
                                    _cont_bytes += len(_cc_clean)
                                    for _cc_out in _filter_done_frames([_cc_clean]):
                                        if not is_scaffolding_only(_cc_out):
                                            _emit.mark_emitted(_cc_out)
                                        yield _cc_out
                            finally:
                                await _close_agen_shielded(_cont_iter)
                                await _close_agen_shielded(_cont_resp)
                        # Successful splice: restore the death's 502 to 200 so the
                        # finally-log and the 4xx terminal-frame guard report the
                        # truth (DEFECT B2). A failed splice keeps 502 truthfully.
                        _cont_commit(_cont_chunks, _cont_bytes)
                        if not stats.get("error") and stats.get("status") == 200:
                            _held_post_content_errors.clear()
                            stats["stream_completed"] = True
                            if _hold_openai_done and not _held_raw_done:
                                _held_raw_done.append(b"data: [DONE]\n\n")
                    except Exception as _ce:
                        # No _cont_commit here: a failed splice must keep reporting
                        # the 502 the transport death wrote (stats stay untouched).
                        print(f"[AntiStop] continuation failed (fail-open): {_ce}", flush=True)
                # USAGE BACKFILL (2026-09-27): aggregator relays (MintRouter)
                # stream content but drop the terminal usage frame, leaving
                # In:0/Out:0 for a healthy stream AND mis-firing the zero-output
                # fallback below. Estimate tokens from the delivered text so the
                # log tells the truth; a real usage frame always wins (helper
                # returns early), and a dead leaf (empty partial_text) is never
                # masked. Must run BEFORE the out==0 guard reads stats["out"].
                _backfill_missing_usage(
                    stats, internal_request.messages, _detector.partial_text,
                    provider_name=provider_name, target_model=target_model,
                    delivered_chars=getattr(_detector, "tool_call_chars", 0),
                )
                if _anth_lifecycle is not None and stats.get("status") == 200 and not stats.get("error"):
                    try:
                        for _anth_tail in _anth_lifecycle.synthesize_missing_tail(output_tokens=stats.get("out", 0)):
                            _emit.mark_emitted(_anth_tail)
                            yield _anth_tail
                            stats["stream_completed"] = True
                    except Exception:
                        pass
                # ── Degenerate-output guard: post-stream detection (Lane 1) ──
                # Runs AFTER _backfill_missing_usage so streams that omitted a
                # terminal usage frame (e.g. agentrouter/gpt-6.1-sol) are not
                # falsely flagged as out==0 degenerate rubble when real content
                # was delivered and backfilled.
                if (
                    not stats.get("error")
                    and stats.get("status") == 200
                    and _is_degenerate_output(stats.get("in", 0), stats.get("out", 0))
                ):
                    stats["degenerate"] = True
                    try:
                        obs.note_degenerate_output(
                            provider_name,
                            target_model,
                            stats.get("in", 0),
                            stats.get("out", 0),
                            request_id=request_id,
                            effort=(thinking_info or {}).get("effort"),
                            action="telemetry",
                        )
                    except Exception:
                        pass
                    if (
                        stats.get("in", 0) >= 50000
                        and 0 < stats.get("out", 0) <= 30
                        and not _delivered_terminal_refusal
                        and getattr(_detector, "tool_call_chars", 0) == 0
                        and not _is_empty_output_exempt(target_model)
                    ):
                        _deg_next = (_retry_state["idx"] + 1) if _retry_state else 1
                        _has_sib_deg = _has_untried_sibling_conns()
                        if (
                            active_chain
                            and (_deg_next < len(active_chain) or _has_sib_deg)
                            and _emit.may_fallback("degenerate_output")
                            and _chain_budget_remaining() > 0
                        ):
                            try:
                                bench_leaf(
                                    config, provider_name, target_model, 504,
                                    "degenerate_output", 0,
                                )
                            except Exception:
                                pass
                            _deg_adv_idx = (
                                (_retry_state["idx"] if (isinstance(_retry_state, dict) and "idx" in _retry_state) else 0)
                                if (_deg_next >= len(active_chain) and _has_sib_deg)
                                else _deg_next
                            )
                            _deg_st = _propagate_retry_state(
                                _retry_state,
                                {
                                    "chain": active_chain,
                                    "idx": _deg_adv_idx,
                                    "cache_bp": _cache_breakpoints,
                                    "original_model": original_model,
                                    "deadline": _chain_deadline,
                                },
                            )
                            print(
                                f"[DegenerateGuard] '{model}' degenerate output "
                                f"({stats.get('in', 0)} in / {stats.get('out', 0)} out) from "
                                f"{target_model}/{provider_name} — advancing to entry {_deg_adv_idx}",
                                flush=True,
                            )
                            raise _ComboFallbackNeeded(504, "degenerate_output", _deg_st)
                if stats.get("status") == 200 and stats.get("out", 0) == 0 and not stats.get("ttft") and not _delivered_terminal_refusal:
                    _zero_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                    if active_chain and _zero_next_idx < len(active_chain):
                        _zero_retry_state = _propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _zero_next_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": _chain_deadline,
                            },
                        )
                        print(
                            f"[Combo Fallback] '{model}' OpenAI stream 200-with-0-tokens for "
                            f"{target_model}/{provider_name} — advancing to entry {_zero_next_idx}",
                            flush=True,
                        )
                        if _chain_budget_remaining() <= 0:
                            print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_zero_next_idx}, refusing further fallback", flush=True)
                        elif _emit.may_fallback("zero_output_tokens"):
                            # A provider that omits usage data leaves out==0 even
                            # when real content streamed. Only advance pre-emission.
                            raise _ComboFallbackNeeded(504, "zero_output_tokens", _zero_retry_state)
                    else:
                        if _emit.may_fallback("zero_output_tokens"):
                            # NEVER-STOP RETRY (2026-08-31): chain exhausted on
                            # zero-token 200 — wrap to pass 2+ ONLY pre-emission
                            # (prevents post-emission splice on binary EventStreams).
                            _raise_combo_wrap(
                                model, config, request, _retry_state, active_chain,
                                original_model, _cache_breakpoints, 504,
                                "zero_output_tokens", reason="openai_zero_tokens_chain_exhausted",
                            )
                if (
                    stats.get("status") == 200
                    and not stats.get("error")
                    and not _delivered_terminal_refusal
                    and not _detector_has_visible_body(_detector)
                    and getattr(_detector, "tool_call_chars", 0) == 0
                    and not _is_empty_output_exempt(target_model)
                ):
                    _raw_zero_next = (_retry_state["idx"] + 1) if _retry_state else 1
                    _has_sib_zero = _has_untried_sibling_conns()
                    if (
                        active_chain
                        and (_raw_zero_next < len(active_chain) or _has_sib_zero)
                        and _emit.may_fallback("thought_only_or_zero_body_output")
                        and _chain_budget_remaining() > 0
                    ):
                        try:
                            bench_leaf(
                                config, provider_name, target_model, 504,
                                "thought_only_or_zero_body_output", 0,
                            )
                        except Exception:
                            pass
                        _adv_idx = (
                            (_retry_state["idx"] if (isinstance(_retry_state, dict) and "idx" in _retry_state) else 0)
                            if (_raw_zero_next >= len(active_chain) and _has_sib_zero)
                            else _raw_zero_next
                        )
                        _raw_zero_st = _propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _adv_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": _chain_deadline,
                            },
                        )
                        print(
                            f"[Combo Fallback] '{model}' OpenAI stream thought-only/zero-body for "
                            f"{target_model}/{provider_name} — advancing to entry {_adv_idx}",
                            flush=True,
                        )
                        raise _ComboFallbackNeeded(504, "thought_only_or_zero_body_output", _raw_zero_st)
                    elif _emit.may_fallback("thought_only_or_zero_body_output"):
                        _raise_combo_wrap(
                            model, config, request, _retry_state, active_chain,
                            original_model, _cache_breakpoints, 504,
                            "thought_only_or_zero_body_output", reason="openai_thought_only_chain_exhausted",
                        )
                if _deferred_thought_eof:
                    for _df in _deferred_thought_eof:
                        if not is_scaffolding_only(_df):
                            _emit.mark_emitted(_df)
                        yield _df
                    _deferred_thought_eof.clear()
                _is_post_thought_transport_death = (
                    bool(stats.get(TRANSPORT_DIED_PARTIAL_FLAG))
                    and _combo_infinite_retry_enabled(config)
                    and _emit.emitted
                    and not _delivered_terminal_refusal
                    and not _detector_has_visible_body(_detector)
                    and getattr(_detector, "tool_call_chars", 0) == 0
                    and not _is_empty_output_exempt(target_model)
                )
                _needs_thought_only_recovery = (
                    (
                        (stats.get("status") == 200 and not stats.get("error"))
                        or _is_post_thought_transport_death
                    )
                    and not _delivered_terminal_refusal
                    and not _detector_has_visible_body(_detector)
                    and getattr(_detector, "tool_call_chars", 0) == 0
                    and not _is_empty_output_exempt(target_model)
                )
                if _held_raw_done or _held_raw_empty_finish or (_emit.emitted and _needs_thought_only_recovery):
                    if _needs_thought_only_recovery:
                        if (
                            _emit.emitted
                            and not _cont_state["used"]
                            and provider_name != "kiro"
                            and isinstance(upstream_payload, dict)
                            and isinstance(upstream_payload.get("messages"), list)
                            and (
                                getattr(_detector, "reasoning_chars", 0) > 0
                                or stats.get("out", 0) > 0
                                or stats.get("ttft", 0.0) > 0.0
                                or _is_post_thought_transport_death
                            )
                        ):
                            _cont_state["used"] = True
                            try:
                                _th_msgs = [dict(m) if isinstance(m, dict) else m for m in (upstream_payload.get("messages") or [])]
                                _th_nudge = (
                                    "[Prior reasoning completed — proceed directly with the concrete "
                                    "tool call or final visible response now without repeating prior reasoning.]"
                                )
                                if _th_msgs and isinstance(_th_msgs[-1], dict) and str(_th_msgs[-1].get("role") or "").lower() == "user":
                                    _last_c = _th_msgs[-1].get("content")
                                    if isinstance(_last_c, str):
                                        _th_msgs[-1]["content"] = (_last_c + "\n\n" + _th_nudge) if _last_c else _th_nudge
                                    elif isinstance(_last_c, list):
                                        _th_msgs[-1]["content"] = list(_last_c) + [{"type": "text", "text": _th_nudge}]
                                    else:
                                        _th_msgs.append({"role": "user", "content": _th_nudge})
                                else:
                                    _th_msgs.append({"role": "user", "content": _th_nudge})
                                _th_cont_payload = {**upstream_payload, "messages": _th_msgs, "stream": True}
                                if str(_th_cont_payload.get("reasoning_effort") or "").lower() in ("high", "xhigh", "max"):
                                    _th_cont_payload["reasoning_effort"] = "low"
                                if isinstance(_th_cont_payload.get("thinking"), dict):
                                    _th_cont_payload.pop("thinking", None)
                                print(
                                    f"[SameLeafThoughtSplice] {provider_name}/{target_model} finished with thinking only "
                                    f"after live thought emission — splicing 1-shot continuation (low effort)",
                                    flush=True,
                                )
                                _th_resp = await _open_continuation_with_retry(
                                    _send_stream_with_thinking_fallback, _build_req, _th_cont_payload, "openai-thought-cont"
                                )
                                _th_iter = _pump(_th_resp.aiter_raw(), _emit, _attempt, "openai-thought-cont")
                                _th_delivered_chunks = 0
                                try:
                                    async for _tc_b in _th_iter:
                                        _tc_clean_err, _tc_errs = _split_post_content_explicit_error_chunk(bytes(_tc_b))
                                        if _tc_errs:
                                            _held_post_content_errors.extend(_tc_errs)
                                        if not _tc_clean_err:
                                            continue
                                        _detector.feed(_tc_clean_err)
                                        _tc_lines = [
                                            _ln for _ln in bytes(_tc_clean_err).splitlines(keepends=True)
                                            if _ln.strip() != b"data: [DONE]"
                                        ]
                                        _tc_clean = b"".join(_tc_lines)
                                        if _tc_clean.strip():
                                            _tc_out = _tc_clean if _tc_clean.endswith(b"\n\n") else (_tc_clean.rstrip(b"\r\n") + b"\n\n")
                                            _th_delivered_chunks += 1
                                            _emit.mark_emitted(_tc_out)
                                            yield _tc_out
                                finally:
                                    await _close_agen_shielded(_th_iter)
                                    await _close_agen_shielded(_th_resp)
                                if _is_post_thought_transport_death and (
                                    _detector_has_visible_body(_detector)
                                    or getattr(_detector, "tool_call_chars", 0) > 0
                                    or _th_delivered_chunks > 0
                                ):
                                    stats["status"] = 200
                                    stats["error"] = None
                                    stats["stream_completed"] = True
                                    stats.pop(TRANSPORT_DIED_PARTIAL_FLAG, None)
                                    _held_post_content_errors.clear()
                                _backfill_missing_usage(
                                    stats, internal_request.messages, _detector.partial_text,
                                    provider_name=provider_name, target_model=target_model,
                                    delivered_chars=getattr(_detector, "tool_call_chars", 0),
                                )
                                if not _held_raw_done and not stats.get("error"):
                                    _held_raw_done.append(b"data: [DONE]\n\n")
                            except Exception as _th_ce:
                                print(f"[SameLeafThoughtSplice] continuation failed (fail-open): {_th_ce}", flush=True)

                    if (
                        stats.get("status") == 200
                        and not stats.get("error")
                        and not _delivered_terminal_refusal
                        and not _detector_has_visible_body(_detector)
                        and getattr(_detector, "tool_call_chars", 0) == 0
                        and not _is_empty_output_exempt(target_model)
                    ):
                        _held_raw_empty_finish.clear()
                        from app.compat.adapters.gemini import BSL_NO_OUTPUT_NOTICE as _RAW_NO_OUT_NOTICE
                        _raw_notice_chunk = {
                            "id": f"chatcmpl-bsl-notice-{int(time.time() * 1000)}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": target_model or "bsl-routed",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": _RAW_NO_OUT_NOTICE},
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                        _raw_nb = f"data: {json.dumps(_raw_notice_chunk)}\n\n".encode("utf-8")
                        _emit.mark_emitted(_raw_nb)
                        yield _raw_nb
                    elif _held_raw_empty_finish:
                        for _hef in _held_raw_empty_finish:
                            _emit.mark_emitted(_hef)
                            yield _hef
                        _held_raw_empty_finish.clear()
                    if not stats.get("error"):
                        for _hd in _held_raw_done:
                            yield _hd
                        _held_raw_done.clear()
                if stats.get("error") and _held_post_content_errors:
                    _held_raw_done.clear()
                    try:
                        if client_wants_anthropic:
                            for _tf in _anthropic_terminal_error_frames(str(stats["error"]), target_model):
                                yield _tf
                        else:
                            yield _held_post_content_errors[-1]
                            yield b"data: [DONE]\n\n"
                    except Exception:
                        pass
                    _held_post_content_errors.clear()
                    return
                # Deadline-ladder terminal: pump returned after post-emission
                # expiry or after ladder exhaustion. Emit error+[DONE].
                if isinstance(stats.get("error"), str) and (
                    stats["error"].startswith("deadline_stall_")
                    or stats["error"].startswith("stream_deadline_")
                ):
                    try:
                        if client_wants_anthropic:
                            for _tf in _anthropic_terminal_error_frames(stats["error"], target_model):
                                yield _tf
                        else:
                            _dl_err = {"error": {"message": stats["error"], "type": "proxy_error"}}
                            yield f"data: {json.dumps(_dl_err)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                    except Exception:
                        pass
                    return
                if stats.get("error") in ("ttft_stall", "stream_stall", "upstream_idle_timeout"):
                    _stall_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                    if not stats.get("ttft") and active_chain and _stall_next_idx < len(active_chain):
                        _stall_retry_state = _propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _stall_next_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": _chain_deadline,
                            },
                        )
                        print(
                            f"[Combo Fallback] '{model}' OpenAI stream stall for "
                            f"{target_model}/{provider_name} — advancing to entry {_stall_next_idx}",
                            flush=True,
                        )
                        if _chain_budget_remaining() <= 0:
                            print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_stall_next_idx}, refusing further fallback", flush=True)
                        elif _emit.may_fallback(stats.get("error") or "stream_stall"):
                            raise _ComboFallbackNeeded(504, stats.get("error") or "stream_stall", _stall_retry_state)
                    elif not stats.get("ttft"):
                        # NEVER-STOP RETRY (2026-08-31): pre-content stall,
                        # chain exhausted — wrap to pass 2+ instead of the
                        # terminal error+[DONE] frames below.
                        _raise_combo_wrap(
                            model, config, request, _retry_state, active_chain,
                            original_model, _cache_breakpoints, 504,
                            stats.get("error") or "stream_stall",
                            reason="openai_stall_chain_exhausted",
                        )
                    try:
                        if client_wants_anthropic:
                            for _tf in _anthropic_terminal_error_frames(stats.get("error") or "stream_stall", target_model):
                                yield _tf
                        else:
                            _stall_err = {"error": {"message": stats.get("error") or "stream_stall", "type": "proxy_error"}}
                            yield f"data: {json.dumps(_stall_err)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                    except Exception:
                        pass
            except (GeneratorExit, asyncio.CancelledError):
                if _should_mark_client_disconnected(stats):
                    stats["error"] = stats["error"] or "client_disconnected"
                    stats["status"] = 499
                raise
            except _ComboFallbackNeeded:
                raise
            except _DeadlineRetryNeeded:
                raise
            except (_RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                _refusal_retry_triggered = True
                raise
            except UPSTREAM_TRANSPORT_ERRORS as _te:
                # TRANSPORT FALLBACK FIX (2026-08-17): builtin TimeoutError /
                # transport death that escaped narrower catches must advance the
                # combo chain pre-content, same as the non-200 status handler.
                stats["error"] = str(_te) or type(_te).__name__
                stats["status"] = 502 if isinstance(_te, httpx.TransportError) else 504
                bench_leaf(config, provider_name, target_model, stats["status"], stats["error"], stats.get("out", 0))
                _next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                if isinstance(_te, httpx.ConnectError) and active_chain and not _has_untried_sibling_conns():
                    _next_idx = _skip_duplicate_chain_entries_on_connect_error(
                        active_chain, _next_idx, provider_name, target_model
                    )
                if active_chain and (_next_idx < len(active_chain) or _has_untried_sibling_conns()):
                    _fb_retry_state = _propagate_retry_state(
                        _retry_state,
                        {
                            "chain": active_chain,
                            "idx": _next_idx,
                            "cache_bp": _cache_breakpoints,
                            "original_model": original_model,
                            "deadline": _chain_deadline,
                        },
                    )
                    print(
                        f"[Combo Fallback] '{model}' raw upstream transport_{stats['status']} "
                        f"for {target_model}/{provider_name} — advancing to entry {_next_idx}",
                        flush=True,
                    )
                    if _chain_budget_remaining() <= 0:
                        print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                    elif _emit.may_fallback(f"transport_{stats['status']}"):
                        raise _ComboFallbackNeeded(stats["status"], stats["error"], _fb_retry_state)
                if not _emit.emitted:
                    # NEVER-STOP RETRY (2026-08-31): pre-emission exhaustion
                    # wraps to pass 2+ instead of a terminal error+DONE frame.
                    _raise_combo_wrap(
                        model, config, request, _retry_state, active_chain,
                        original_model, _cache_breakpoints, stats["status"],
                        stats["error"], reason="openai_transport_exhausted",
                    )
                # Fallback refused / exhausted: fall through to terminal error+DONE.
                if client_wants_anthropic:
                    for _tf in _anthropic_terminal_error_frames(stats["error"] or "transport_error", target_model):
                        yield _tf
                else:
                    err_payload = f"data: {json.dumps({'error': stats['error']})}\n\n"
                    yield err_payload.encode('utf-8')
                    yield b"data: [DONE]\n\n"
            except Exception as e:
                stats["error"] = str(e)
                if client_wants_anthropic:
                    for _tf in _anthropic_terminal_error_frames(stats["error"] or "stream_error", target_model):
                        yield _tf
                else:
                    err_payload = f"data: {json.dumps({'error': stats['error']})}\n\n"
                    yield err_payload.encode('utf-8')
                    yield b"data: [DONE]\n\n"
            finally:
                if resp is not None:
                    await _bounded_drain_cleanup(None, None, resp, force_close_resp=True)
                    resp = None
                if _kiro_raw_acquired and _kiro_raw_lock is not None:
                    try:
                        _kiro_raw_lock.release()
                    except Exception:
                        pass
                    _kiro_raw_acquired = False

                # FREEZE FIX: report refused post-emission fallbacks.
                try:
                    _r = _emit.refusal_log(model=target_model, provider=provider_name)
                    if _r:
                        print(_r, flush=True)
                except Exception:
                    pass
                # CLIENT DISCONNECT / GENERATOR-EXIT USAGE BACKFILL (2026-11-20):
                # When a client disconnects immediately upon receiving `[DONE]`
                # or stream-end, Python raises `GeneratorExit` at the active `yield`
                # statement. GeneratorExit skips the post-loop code (including
                # the in-stream _backfill_missing_usage) and unwinds straight to
                # `finally:`. Running backfill here ensures truthful token accounting
                # is never lost on client teardown. Idempotent: returns immediately if
                # usage already populated.
                if _refusal_retry_triggered:
                    fel_event(
                        "reprojection_pass1",
                        model=target_model,
                        provider=provider_name,
                        details={"stream": True, "lane": "raw_upstream"},
                    )
                else:
                    try:
                        _backfill_missing_usage(
                            stats, internal_request.messages, _detector.partial_text,
                            provider_name=provider_name, target_model=target_model,
                            delivered_chars=getattr(_detector, "tool_call_chars", 0),
                        )
                    except Exception:
                        pass
                    try:
                        obs.log_request(
                            provider=provider_name,
                            model=target_model,
                            status=stats["status"],
                            ttft=stats["ttft"],
                            in_tokens=stats["in"],
                            out_tokens=stats["out"],
                            cached_tokens=stats["cached"],
                            config=config,
                            error_msg=stats["error"],
                            total_time=time.time() - start_time,
                            request_id=request_id,
                            client=client_label,
                            stream=True,
                            upstream_url=_upstream_url,
                            conn_index=_active_conn_index,
                            thinking=thinking_info,
                            cache_write_tokens=stats.get("cache_write", 0),
                            combo=_combo_label,
                            degenerate=bool(stats.get("degenerate")),
                        )
                    except Exception as _log_err:
                        print(f"[BSL Router] finally-log failed (non-blocking): {_log_err}", flush=True)


        async def raw_upstream_guarded():
            _attempt = 0
            while True:
                if _attempt >= len(STREAM_DEADLINE_LADDER):
                    try:
                        if client_wants_anthropic:
                            for _tf in _anthropic_terminal_error_frames(stats.get("error") or "deadline_ladder_exhausted", target_model):
                                yield _tf
                        else:
                            _cap_err = {"error": {"message": stats.get("error") or "deadline_ladder_exhausted", "type": "proxy_error"}}
                            yield f"data: {json.dumps(_cap_err)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                    except Exception:
                        pass
                    return
                _raw_source = raw_upstream(_attempt)
                _active_sub_iter = None
                _retry_again = False
                try:
                    async for _c in _raw_source:
                        yield _c
                except _DeadlineRetryNeeded as _dr:
                    print(
                        f"[Deadline Ladder] '{model}' attempt {_dr.attempt + 1} stalled "
                        f"({stats.get('error') or _dr.err}) — retrying same leaf "
                        f"{target_model}/{provider_name} at "
                        f"{_ladder_deadline(_dr.attempt + 1)}s",
                        flush=True,
                    )
                    _attempt = _dr.attempt + 1
                    stats["ttft"] = 0.0
                    stats["out"] = 0
                    stats["status"] = 500
                    stats["error"] = None
                    _retry_again = True
                except _RefusalSameModelRetryNeeded as _rr_raw:
                    stats["ttft"] = 0.0
                    stats["out"] = 0
                    stats["error"] = None
                    _active_sub_iter = _dispatch_fel_v7_same_model_stream(
                        _rr_raw,
                        client_wants_anthropic=client_wants_anthropic,
                        client_wants_gemini=client_wants_gemini,
                        retry_state=_retry_state,
                        target_model=target_model,
                        provider_name=provider_name,
                        combo_thinking_override=combo_thinking_override,
                        cache_bp=_cache_breakpoints,
                        original_model=original_model,
                        chain_deadline=_chain_deadline,
                        request=request,
                    )
                    async for _fc in _active_sub_iter:
                        yield _fc
                    return
                except _TerminalClassifierRefusalSSE as _tcr_raw:
                    stats["status"] = 200
                    stats["error"] = None
                    for _tf in _emit_terminal_classifier_refusal_sse(
                        _tcr_raw,
                        client_wants_anthropic=client_wants_anthropic,
                        client_wants_gemini=client_wants_gemini,
                        target_model=target_model,
                    ):
                        yield _tf
                    return
                except _ComboFallbackNeeded as _cf_raw:
                    # NEVER-STOP BOUNDED LOOP (Bug 2 Part A, 2026-09-29): this
                    # used to re-dispatch and iterate a NESTED guarded stream,
                    # adding one live generator frame per pass (linear stack
                    # growth -> RecursionError at ~pass 950). The loop below
                    # re-dispatches in THIS frame; a nested pass that wraps
                    # again raises _ComboWrapRestart (its StreamingResponse is
                    # built with _stream_guard=False so afz_guard cannot eat
                    # the sentinel). ROOT catches it and loops; a NESTED pass
                    # re-raises so the ROOT's loop owns the re-dispatch —
                    # stack stays O(1) in pass count.
                    _ns_backoff = float(getattr(_cf_raw, "backoff", 0) or 0)
                    _ns_state = _cf_raw.retry_state
                    if not _ns_backoff and not getattr(_cf_raw, "skip_mark_failed", False):
                        _mark_conn_failed_for_retry(_ns_state, getattr(_cf_raw, "status_code", 502), getattr(_cf_raw, "err_text", ""))
                    while True:
                        if await _is_request_disconnected(request):
                            print(f"[Combo] client disconnected in raw_upstream_guarded — aborting retry", flush=True)
                            return
                        if _ns_backoff:
                            # NEVER-STOP wrap: sleep the pass backoff while polling
                            # client disconnect so cancelled requests abort immediately.
                            if await _sleep_or_disconnect(_ns_backoff, request):
                                print(f"[Combo] client disconnected during raw_upstream backoff — aborting", flush=True)
                                return
                        try:
                            _raw_fallback = await _hook("_process_chat_completion", _process_chat_completion)(
                                body, client_wants_anthropic, client_wants_gemini,
                                _retry_state=_ns_state,
                                request=request,
                                _stream_guard=False,
                            )
                            if hasattr(_raw_fallback, "body_iterator"):
                                _ns_iter = _raw_fallback.body_iterator
                            elif hasattr(_raw_fallback, "__aiter__"):
                                _ns_iter = _raw_fallback
                            elif getattr(_raw_fallback, "status_code", None) == 499:
                                return
                            else:
                                # TYPEERROR FIX (2026-08-24): serialize a plain
                                # Response/JSONResponse instead of 'async for' (TypeError
                                # -> terminal 502 -> force-stop).
                                try:
                                    _rfb = getattr(_raw_fallback, "body", b"") or b""
                                    if isinstance(_rfb, str):
                                        _rfb = _rfb.encode("utf-8", "replace")
                                    _rfb_err = {"error": {"message": _rfb.decode("utf-8", "replace")[:500] or "fallback_failed", "type": "proxy_error"}}
                                    yield f"data: {json.dumps(_rfb_err)}\n\n".encode("utf-8")
                                    yield b"data: [DONE]\n\n"
                                except Exception:
                                    yield f'data: {{"error": {{"message": "fallback_failed", "type": "proxy_error"}}}}\n\n'.encode("utf-8")
                                    yield b"data: [DONE]\n\n"
                                return
                            _active_sub_iter = _ns_iter
                            async for _fc in _ns_iter:
                                yield _fc
                            return
                        except _ComboWrapRestart as _ns_wrap:
                            await _close_agen_shielded(_active_sub_iter)
                            _active_sub_iter = None
                            if _retry_state is None:
                                # ROOT pass: absorb the wrap, loop with the
                                # wrapped state (deadline re-armed by the
                                # wrap builder, pass_no+1, 30s-capped backoff).
                                _ns_backoff = float(getattr(_ns_wrap, "backoff", 0) or 0)
                                _ns_state = _ns_wrap.retry_state
                                continue
                            # NESTED pass: unwind to the ROOT loop.
                            raise
                except (GeneratorExit, asyncio.CancelledError):
                    raise
                except Exception as _raw_guarded_err:
                    # ANTI-FREEZE (2026-08-01): mid-stream exception = dead leaf;
                    # bench it so auto-heal bans it for the NEXT request.
                    bench_leaf(config, provider_name, target_model, stats.get("status", 502), stats.get("error") or str(_raw_guarded_err), stats.get("out", 0))
                    try:
                        obs.log_request(
                            provider=provider_name, model=target_model,
                            status=stats["status"], ttft=stats["ttft"],
                            in_tokens=stats["in"], out_tokens=stats["out"],
                            cached_tokens=stats["cached"], config=config,
                            error_msg=stats["error"] or "stream_interrupted",
                            total_time=time.time() - start_time,
                            request_id=request_id, client=client_label, stream=True,
                            upstream_url=_upstream_url, conn_index=_active_conn_index,
                            thinking=thinking_info,
                            cache_write_tokens=stats.get("cache_write", 0),
                            combo=_combo_label,
                        )
                    except Exception:
                        pass
                    # FREEZE FIX (2026-08-01): never return an empty 200 stream.
                    # A bare return terminates the generator with zero frames and
                    # the IDE waits for [DONE] forever. Emit error + [DONE] so the
                    # client unblocks, matching every other egress path.
                    try:
                        if client_wants_anthropic:
                            for _tf in _anthropic_terminal_error_frames(stats.get("error") or str(_raw_guarded_err) or "stream_interrupted", target_model):
                                yield _tf
                        else:
                            _raw_err_frame = {"error": {"message": stats.get("error") or str(_raw_guarded_err) or "stream_interrupted", "type": "proxy_error"}}
                            yield f"data: {json.dumps(_raw_err_frame)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                    except Exception:
                        pass
                    return
                finally:
                    # LEAK FIX (2026-08-02) + ANYIO SHIELD FIX: close active fallback
                    # and source generators under CancelScope(shield=True).
                    await _close_agen_shielded(_active_sub_iter)
                    await _close_agen_shielded(_raw_source)
                if not _retry_again:
                    return

        if convert_egress:
            async def egress_stream(_attempt: int = 0):
                nonlocal start_time
                resp = None
                buffer = ""
                # FREEZE FIX: tracks whether any byte has reached the client.
                # Once it has, combo fallback is forbidden — starting a second
                # upstream stream into a parser that is mid-way through the
                # first one is what freezes the IDE.
                _emit = StreamEmissionState()
                _refusal_retry_triggered = False
                _delivered_terminal_refusal = False
                _kiro_egl_lock = (
                    _get_kiro_single_key_lock(provider_name, _active_conn_index)
                    if _should_serialize_kiro_single_key(config, provider_name, target_model)
                    else None
                )
                _kiro_egl_acquired = False
                try:
                    if _kiro_egl_lock is not None:
                        _egl_lk_t0 = time.monotonic()
                        while True:
                            if await _client_disconnected():
                                if _should_mark_client_disconnected(stats):
                                    stats["error"] = "client_disconnected"
                                    stats["status"] = 499
                                return
                            try:
                                await asyncio.wait_for(_kiro_egl_lock.acquire(), timeout=0.25)
                                _kiro_egl_acquired = True
                                _egl_waited = time.monotonic() - _egl_lk_t0
                                if _egl_waited >= 0.5:
                                    start_time = time.time()
                                    print(
                                        f"[KiroSingleFlight] {provider_name}/{target_model}[{_active_conn_index}] "
                                        f"acquired egress slot after {_egl_waited:.1f}s queue wait",
                                        flush=True,
                                    )
                                break
                            except asyncio.TimeoutError:
                                pass
                    if _probe_resp is not None:
                        resp = _probe_resp
                    else:
                        # USAGE-FRAME FIX (2026-09-20): same fix as raw_upstream —
                        # the OpenAI-format upstream stream must opt in to its
                        # terminal usage frame or the Anthropic egress conversion
                        # never sees token counts (in=0 out=0). Non-mutating
                        # copy of upstream_payload, gated to OpenAI-format
                        # upstreams exactly like the buffered path.
                        _su_payload = {**upstream_payload, "stream": True}
                        if not _is_anthropic_fmt and provider_name not in ("codex", "kiro") and "input" not in upstream_payload:
                            _su_payload["stream_options"] = {"include_usage": True}
                        resp = await _send_stream_with_thinking_fallback(
                            stream_req=_build_req(_su_payload),
                            stream_payload=_su_payload,
                        )
                    stats["status"] = resp.status_code

                    if resp.status_code != 200:
                        try:
                            raw_err = await asyncio.wait_for(resp.aread(), timeout=5.0)
                        except (asyncio.TimeoutError, TimeoutError):
                            raw_err = b"(error body read timed out)"
                        try:
                            err_text = raw_err.decode("utf-8")
                        except Exception:
                            err_text = str(raw_err)
                        stats["error"] = err_text[:500]
                        _log_upstream_http_error_forensics(
                            resp.status_code, provider_name, target_model,
                            active_conn, _active_conn_index, err_text[:500],
                        )
                        if is_http_or_sse_classifier_refusal(resp.status_code, err_text):
                            if not _emit.emitted and _chain_budget_remaining() > 0 and _emit.may_fallback("consumer_web_content_filter"):
                                _cf_ae_state = _build_consumer_web_content_filter_failover_state(
                                    resp.status_code,
                                    err_text,
                                    body=body,
                                    retry_state=_retry_state,
                                    active_chain=active_chain,
                                    config=config,
                                    request=request,
                                    provider_name=provider_name,
                                    target_model=target_model,
                                    combo_thinking_override=combo_thinking_override,
                                    cache_bp=_cache_breakpoints,
                                    original_model=original_model,
                                    chain_deadline=_chain_deadline,
                                )
                                if _cf_ae_state is not None:
                                    raise _ComboFallbackNeeded(resp.status_code, err_text[:500], _cf_ae_state, skip_mark_failed=True)
                            _ok_ae, _cln_ae, _cst_ae = _try_build_fel_v7_same_model_retry(
                                body, _retry_state, config, request,
                                provider_name=provider_name, target_model=target_model, vis_text=err_text,
                            )
                            if _ok_ae and _cln_ae is not None:
                                _refusal_retry_triggered = True
                                raise _RefusalSameModelRetryNeeded(_cln_ae, f"cyber_policy_{resp.status_code}", _cst_ae)
                            err_event = {
                                "type": "error",
                                "error": {"type": "upstream_error", "message": err_text[:1000]},
                            }
                            yield f"event: error\ndata: {json.dumps(err_event)}\n\n".encode("utf-8")
                            yield b"event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
                            return
                        # ANTI-FREEZE (2026-08-01): bench the leaf so auto-heal
                        # bans/cooldowns it; the NEXT request skips this dead leaf.
                        bench_leaf(config, provider_name, target_model, resp.status_code, err_text[:500], stats.get("out", 0))
                        # TERMINAL RELAY WALL (2026-09-24): a hard provider wall
                        # never advances the combo chain and never wraps — let it
                        # fall through to the terminal error+message_stop frame so
                        # the 400 surfaces ONCE. Fail-open: detector fault -> False.
                        _is_wall_ae = _is_terminal_relay_wall(resp.status_code, err_text) or _is_thought_signature_400(resp.status_code, err_text)
                        if _is_wall_ae:
                            print(
                                f"[TerminalWall] '{target_model}/{provider_name}' Anthropic egress "
                                f"{resp.status_code} - terminal relay wall, not advancing, not retrying",
                                flush=True,
                            )
                        _fb_next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                        if not _is_wall_ae and active_chain and (_fb_next_idx < len(active_chain) or _has_untried_sibling_conns()):
                            _fb_retry_state = _propagate_retry_state(
                                _retry_state,
                                {
                                    "chain": active_chain,
                                    "idx": _fb_next_idx,
                                    "cache_bp": _cache_breakpoints,
                                    "original_model": original_model,
                                    "deadline": _chain_deadline,
                                },
                            )
                            print(
                                f"[Combo Fallback] '{model}' Anthropic egress {resp.status_code} "
                                f"for {target_model}/{provider_name} — advancing to entry {_fb_next_idx}",
                                flush=True,
                            )
                            if _chain_budget_remaining() <= 0:
                                print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_fb_next_idx}, refusing further fallback", flush=True)
                                # NEVER-STOP RETRY (2026-08-31): budget dead —
                                # wrap to a fresh pass instead of the terminal
                                # error frames below.
                                _raise_combo_wrap(
                                    model, config, request, _retry_state, active_chain,
                                    original_model, _cache_breakpoints, resp.status_code,
                                    err_text[:500], reason="anthropic_egress_budget_exhausted",
                                )
                            elif _emit.may_fallback(f"upstream_{resp.status_code}"):
                                # Currently unreachable post-emission (this block
                                # runs before any content yield), but guarded so
                                # the invariant holds uniformly if the ordering
                                # ever changes.
                                raise _ComboFallbackNeeded(resp.status_code, err_text[:500], _fb_retry_state)
                        # NEVER-STOP RETRY (2026-08-31): chain exhausted at the
                        # Anthropic non-200 gate (pre-emission by construction)
                        # — wrap to pass 2+ instead of a terminal error frame.
                        # Terminal relay wall: skip the wrap so the error+message_stop
                        # frame below surfaces the 400 verbatim ONCE.
                        if not _is_wall_ae:
                            _raise_combo_wrap(
                                model, config, request, _retry_state, active_chain,
                                original_model, _cache_breakpoints, resp.status_code,
                                err_text[:500], reason="anthropic_egress_exhausted",
                            )
                        err_event = {
                            "type": "error",
                            "error": {"type": "upstream_error", "message": err_text[:1000]},
                        }
                        yield f"event: error\ndata: {json.dumps(err_event)}\n\n".encode("utf-8")
                        yield b"event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
                        return

                    _held_ae_post_errors: list[bytes] = []

                    async def _raw_ok():
                        nonlocal buffer, resp
                        _codex_overload_attempt = 0
                        _CODEX_OVERLOAD_MAX = 4
                        while True:
                            _codex_retry_overload = False
                            _codex_pre_buf = []
                            _ae_ref_buf = (
                                StreamRefusalPreCommitBuffer()
                                if (
                                    provider_name != "kiro"
                                    and _is_fel_v7_same_model_recovery_enabled(config, request)
                                    and not is_uncensored_abliterated_model(target_model)
                                )
                                else None
                            )

                            def _gate_ae_chunk(_b_out: bytes) -> list:
                                nonlocal _refusal_retry_triggered, _delivered_terminal_refusal
                                if not _b_out:
                                    return []
                                if _ae_ref_buf is None or _ae_ref_buf.committed:
                                    if not is_scaffolding_only(_b_out):
                                        _emit.mark_emitted(_b_out)
                                    return [_b_out]
                                _rdy = _ae_ref_buf.feed(_b_out)
                                if _ae_ref_buf.refused:
                                    _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                        body, _retry_state, config, request,
                                        provider_name=provider_name, target_model=target_model,
                                        vis_text=_ae_ref_buf.vis_text, stop_details=_ae_ref_buf.last_stop_details,
                                    )
                                    if _ok_r and _cln_r is not None:
                                        _refusal_retry_triggered = True
                                        raise _RefusalSameModelRetryNeeded(_cln_r, _ae_ref_buf.refusal_reason, _cst_r)
                                    _ae_ref_buf.committed = True
                                    _delivered_terminal_refusal = True
                                    _flushed = list(_ae_ref_buf.refused_chunks)
                                    _ae_ref_buf.refused_chunks.clear()
                                    for _fl in _flushed:
                                        if not is_scaffolding_only(_fl):
                                            _emit.mark_emitted(_fl)
                                    return _flushed
                                if _ae_ref_buf.committed:
                                    for _fl in _rdy:
                                        if not is_scaffolding_only(_fl):
                                            _emit.mark_emitted(_fl)
                                return _rdy

                            buffer = ""
                            _ae_q: asyncio.Queue = asyncio.Queue()
                            _SENTINEL = object()
                            _ae_drain_err = None
                            _guarded_source = _transport_guarded(
                                _pump(resp.aiter_raw(), _emit, _attempt, "anthropic-egress"),
                                stats, _emit,
                            )

                            async def _drain_ae_source():
                                nonlocal _ae_drain_err
                                try:
                                    async for _c in _guarded_source:
                                        await _ae_q.put(_c)
                                except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded, _RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE) as _ae_s:
                                    _ae_drain_err = _ae_s
                                except Exception as _de:
                                    _ae_drain_err = _de
                                finally:
                                    await _ae_q.put(_SENTINEL)

                            _drain_task = asyncio.ensure_future(_drain_ae_source())
                            _utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                            _last_upstream_data = time.monotonic()
                            _ae_kiro_pre_idle_s = _kiro_pre_content_idle_seconds(
                                config, provider_name, target_model,
                                prompt_chars=_estimate_payload_prompt_chars(upstream_payload),
                            )
                            try:
                                while True:
                                    _ae_hold_to = (
                                        _ae_ref_buf.next_hold_timeout_s()
                                        if (_ae_ref_buf is not None and not _ae_ref_buf.committed)
                                        else None
                                    )
                                    _ae_wait_to = (
                                        min(GEMINI_EGRESS_KEEPALIVE_INTERVAL, _ae_hold_to)
                                        if _ae_hold_to is not None
                                        else GEMINI_EGRESS_KEEPALIVE_INTERVAL
                                    )
                                    try:
                                        chunk = await asyncio.wait_for(
                                            _ae_q.get(), timeout=_ae_wait_to
                                        )
                                    except asyncio.TimeoutError:
                                        if await _client_disconnected():
                                            if _should_mark_client_disconnected(stats):
                                                stats["error"] = stats["error"] or "client_disconnected"
                                                stats["status"] = 499
                                            break
                                        if _ae_ref_buf is not None and not _ae_ref_buf.committed:
                                            _ae_exp_list = _ae_ref_buf.flush_if_expired()
                                            if _ae_ref_buf.refused:
                                                _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                                    body, _retry_state, config, request,
                                                    provider_name=provider_name, target_model=target_model,
                                                    vis_text=_ae_ref_buf.vis_text, stop_details=_ae_ref_buf.last_stop_details,
                                                )
                                                if _ok_r and _cln_r is not None:
                                                    _refusal_retry_triggered = True
                                                    raise _RefusalSameModelRetryNeeded(_cln_r, _ae_ref_buf.refusal_reason, _cst_r)
                                                _ae_ref_buf.committed = True
                                                _delivered_terminal_refusal = True
                                                _ae_ref_fl = list(_ae_ref_buf.refused_chunks)
                                                _ae_ref_buf.refused_chunks.clear()
                                                for _ae_exp in _ae_ref_fl:
                                                    if not is_scaffolding_only(_ae_exp):
                                                        _emit.mark_emitted(_ae_exp)
                                                    yield _ae_exp
                                                continue
                                            if _ae_exp_list:
                                                for _ae_exp in _ae_exp_list:
                                                    if not is_scaffolding_only(_ae_exp):
                                                        _emit.mark_emitted(_ae_exp)
                                                    yield _ae_exp
                                                continue
                                        _idle = time.monotonic() - _last_upstream_data
                                        _ae_eff_idle = (
                                            min(GEMINI_EGRESS_MAX_IDLE, _ae_kiro_pre_idle_s)
                                            if (_ae_kiro_pre_idle_s > 0.0 and not _emit.emitted and stats.get("ttft", 0.0) == 0.0)
                                            else GEMINI_EGRESS_MAX_IDLE
                                        )
                                        if _idle > _ae_eff_idle:
                                            print(
                                                f"[AnthropicEgress] upstream idle {_idle:.0f}s > "
                                                f"{_ae_eff_idle}s - ending wedged stream "
                                                f"(provider={provider_name} model={target_model})",
                                                flush=True,
                                            )
                                            stats["error"] = stats.get("error") or "upstream_idle_timeout"
                                            stats["status"] = 504
                                            break
                                        yield b": keepalive\n\n"
                                        continue
                                    if chunk is _SENTINEL:
                                        if stats.get("error") is None and (
                                            stats.get("out", 0) > 0
                                            or bool(_detector.partial_text)
                                            or getattr(_detector, "tool_call_chars", 0) > 0
                                        ):
                                            stats["stream_completed"] = True
                                        break
                                    if not (_ae_kiro_pre_idle_s > 0.0 and not _emit.emitted and stats.get("ttft", 0.0) == 0.0 and is_scaffolding_only(chunk)):
                                        _last_upstream_data = time.monotonic()
                                    else:
                                        _idle_aep = time.monotonic() - _last_upstream_data
                                        _ae_eff_p = min(GEMINI_EGRESS_MAX_IDLE, _ae_kiro_pre_idle_s)
                                        if _idle_aep > _ae_eff_p:
                                            print(
                                                f"[AnthropicEgress] pre-content ping-only idle {_idle_aep:.0f}s > "
                                                f"{_ae_eff_p}s - ending wedged stream "
                                                f"(provider={provider_name} model={target_model})",
                                                flush=True,
                                            )
                                            stats["error"] = stats.get("error") or "upstream_idle_timeout"
                                            stats["status"] = 504
                                            break
                                    _detector.feed(chunk)
                                    if await _client_disconnected():
                                        if _should_mark_client_disconnected(stats):
                                            stats["error"] = stats["error"] or "client_disconnected"
                                            stats["status"] = 499
                                        break
                                    _codex_chunk_has_output = False
                                    _ae_chunk_had_post_err = False
                                    try:
                                        text_chunk = _utf8_dec.decode(chunk)
                                        if stats["ttft"] == 0.0 and provider_name != "codex":
                                            _is_openai_content = _openai_chunk_carries_output(text_chunk)
                                            _is_gemini_content = (
                                                '"candidates"' in text_chunk or
                                                '"parts"' in text_chunk or
                                                '"role":"' in text_chunk
                                            )
                                            _is_anthropic_content = (
                                                '"text_delta"' in text_chunk or
                                                '"content_block_delta"' in text_chunk or
                                                '"message_delta"' in text_chunk or
                                                '"thinking_delta"' in text_chunk
                                            )
                                            if _is_openai_content or _is_gemini_content or _is_anthropic_content:
                                                stats["ttft"] = time.time() - start_time
                                        buffer += text_chunk
                                        lines = buffer.split("\n")
                                        buffer = lines.pop()
                                        for line in lines:
                                            if line.strip() == "data: [DONE]":
                                                stats["stream_completed"] = True
                                            elif line.startswith("data:"):
                                                try:
                                                    dj = json.loads(line[5:].lstrip())
                                                    if _is_responses_provider(provider_name, provider_config) and _codex_event_carries_output(dj):
                                                        _codex_chunk_has_output = True
                                                        if stats["ttft"] == 0.0:
                                                            stats["ttft"] = time.time() - start_time
                                                    _rf_egr = _explicit_sse_failure_event(dj)
                                                    if _rf_egr is not None:
                                                        _rf_sc, _rf_msg = _rf_egr
                                                        if not _emit.emitted and _is_responses_provider(provider_name, provider_config) and _rf_sc == 503 and _codex_overload_attempt < _CODEX_OVERLOAD_MAX:
                                                            _codex_overload_attempt += 1
                                                            _codex_retry_overload = True
                                                            print(
                                                                f"[CodexOverloadRetry] {provider_name}/{target_model} conn={_active_conn_index} "
                                                                f"transient 503 ({_rf_msg[:120]}) — retrying same account "
                                                                f"({_codex_overload_attempt}/{_CODEX_OVERLOAD_MAX})",
                                                                flush=True,
                                                            )
                                                            break
                                                        stats["status"] = _rf_sc
                                                        stats["error"] = _rf_msg
                                                        if not _emit.emitted:
                                                            _fel_v7_guard_sse_refusal(
                                                                "egress/explicit",
                                                                _rf_sc, _rf_msg,
                                                                body=body, _retry_state=_retry_state,
                                                                config=config, request=request,
                                                                provider_name=provider_name,
                                                                target_model=target_model,
                                                                active_chain=active_chain,
                                                                combo_thinking_override=combo_thinking_override,
                                                                cache_bp=_cache_breakpoints,
                                                                original_model=original_model,
                                                                chain_deadline=_chain_deadline,
                                                                emit=_emit,
                                                            )
                                                            bench_leaf(config, provider_name, target_model, _rf_sc, _rf_msg, 0)
                                                            if active_chain and (((_retry_state["idx"] + 1) if _retry_state else 1) < len(active_chain) or _has_untried_sibling_conns()) and _emit.may_fallback("codex_response_failed"):
                                                                raise _ComboFallbackNeeded(
                                                                    _rf_sc, _rf_msg,
                                                                    _propagate_retry_state(
                                                                        _retry_state,
                                                                        {"chain": active_chain, "idx": (_retry_state["idx"] + 1) if _retry_state else 1, "cache_bp": _cache_breakpoints, "original_model": original_model, "deadline": _chain_deadline},
                                                                    ),
                                                                )
                                                            if (_detector.partial_text or "").strip():
                                                                _flag_post_content_explicit_sse_failure(stats, _emit)
                                                                _ae_chunk_had_post_err = True
                                                        else:
                                                            # REQ-1 (P0, 2026-10-30): post-content explicit
                                                            # failure — withhold raw error frame until
                                                            # same-provider continuation attempts recovery.
                                                            _flag_post_content_explicit_sse_failure(stats, _emit)
                                                            _ae_chunk_had_post_err = True
                                                    _inl_ae = _detect_inline_upstream_error_from_sse_event(dj) if not _emit.emitted else None
                                                    if _inl_ae is not None:
                                                        _inl_sc, _inl_msg = _inl_ae
                                                        stats["ttft"] = 0.0
                                                        stats["status"] = _inl_sc
                                                        stats["error"] = _inl_msg
                                                        _codex_pre_buf.clear()
                                                        _fel_v7_guard_sse_refusal(
                                                            "egress/inline",
                                                            _inl_sc, _inl_msg,
                                                            body=body, _retry_state=_retry_state,
                                                            config=config, request=request,
                                                            provider_name=provider_name,
                                                            target_model=target_model,
                                                            active_chain=active_chain,
                                                            combo_thinking_override=combo_thinking_override,
                                                            cache_bp=_cache_breakpoints,
                                                            original_model=original_model,
                                                            chain_deadline=_chain_deadline,
                                                            emit=_emit,
                                                        )
                                                        bench_leaf(config, provider_name, target_model, _inl_sc, _inl_msg, 0)
                                                        if active_chain and (((_retry_state["idx"] + 1) if _retry_state else 1) < len(active_chain) or _has_untried_sibling_conns()) and _emit.may_fallback("inline_upstream_error"):
                                                            raise _ComboFallbackNeeded(
                                                                _inl_sc, _inl_msg,
                                                                _propagate_retry_state(
                                                                    _retry_state,
                                                                    {"chain": active_chain, "idx": (_retry_state["idx"] + 1) if _retry_state else 1, "cache_bp": _cache_breakpoints, "original_model": original_model, "deadline": _chain_deadline},
                                                                ),
                                                            )
                                                        _raise_combo_wrap(
                                                            model, config, request, _retry_state, active_chain,
                                                            original_model, _cache_breakpoints, _inl_sc,
                                                            _inl_msg, reason="anthropic_egress_inline_upstream_error",
                                                        )
                                                    _mark_stream_completed_if_terminal(stats, dj)
                                                    u = _usage_from_sse_data(dj)
                                                    if u:
                                                        _merge_usage_into_stats(stats, u)
                                                        record_cache_warmth(provider_name, _active_conn_index, u, tools_config=config.get("tools", {}))
                                                except json.JSONDecodeError:
                                                    pass
                                    except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded, _RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                                        raise
                                    except Exception:
                                        pass
                                    if _codex_retry_overload:
                                        break
                                    if _ae_chunk_had_post_err:
                                        chunk, _ae_errs = _split_post_content_explicit_error_chunk(chunk)
                                        _held_ae_post_errors.extend(_ae_errs)
                                        if not chunk:
                                            continue
                                    if _is_responses_provider(provider_name, provider_config):
                                        if _codex_chunk_has_output or stats.get("stream_completed") or stats.get("error"):
                                            for _pb in _codex_pre_buf:
                                                for _go in _gate_ae_chunk(_pb):
                                                    yield _go
                                            _codex_pre_buf.clear()
                                            for _go in _gate_ae_chunk(chunk):
                                                yield _go
                                        else:
                                            _codex_pre_buf.append(chunk)
                                    else:
                                        if not is_scaffolding_only(chunk):
                                            for _pb in _codex_pre_buf:
                                                for _go in _gate_ae_chunk(_pb):
                                                    yield _go
                                            _codex_pre_buf.clear()
                                            for _go in _gate_ae_chunk(chunk):
                                                yield _go
                                        elif not _emit.emitted and not chunk.lstrip().startswith(b":"):
                                            _codex_pre_buf.append(chunk)
                                        else:
                                            for _go in _gate_ae_chunk(chunk):
                                                yield _go
                            finally:
                                if await _bounded_drain_cleanup(
                                    _drain_task, _guarded_source, resp,
                                    force_close_resp=(stats.get("error") in ("upstream_idle_timeout", "client_disconnected")),
                                ):
                                    resp = None
                            if _codex_retry_overload:
                                try:
                                    await resp.aclose()
                                except Exception:
                                    pass
                                await asyncio.sleep(1.5 * _codex_overload_attempt)
                                _su_payload = {**upstream_payload, "stream": True}
                                resp = await _send_stream_with_thinking_fallback(
                                    stream_req=_build_req(_su_payload),
                                    stream_payload=_su_payload,
                                )
                                stats["status"] = resp.status_code
                                continue
                            for _pb in _codex_pre_buf:
                                for _go in _gate_ae_chunk(_pb):
                                    yield _go
                            _codex_pre_buf.clear()
                            if _ae_ref_buf is not None and not _ae_ref_buf.committed:
                                _ae_eof_ready = _ae_ref_buf.finalize()
                                if _ae_ref_buf.refused:
                                    _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                        body, _retry_state, config, request,
                                        provider_name=provider_name, target_model=target_model,
                                        vis_text=_ae_ref_buf.vis_text, stop_details=_ae_ref_buf.last_stop_details,
                                    )
                                    if _ok_r and _cln_r is not None:
                                        _refusal_retry_triggered = True
                                        raise _RefusalSameModelRetryNeeded(_cln_r, _ae_ref_buf.refusal_reason, _cst_r)
                                    _ae_ref_buf.committed = True
                                    _delivered_terminal_refusal = True
                                    _ae_ref_fl = list(_ae_ref_buf.refused_chunks)
                                    _ae_ref_buf.refused_chunks.clear()
                                    for _fl in _ae_ref_fl:
                                        if not is_scaffolding_only(_fl):
                                            _emit.mark_emitted(_fl)
                                        yield _fl
                                else:
                                    for _fl in _ae_eof_ready:
                                        if not is_scaffolding_only(_fl):
                                            _emit.mark_emitted(_fl)
                                        yield _fl
                            if _ae_drain_err is not None:
                                raise _ae_drain_err
                            break
                        # USAGE BACKFILL (2026-09-29, BUG B): aggregator relays
                        # (MintRouter is the observed case) stream content frames
                        # but drop the terminal usage object, leaving In:0/Out:0
                        # for a HEALTHY stream on this Anthropic-egress (OpenAI
                        # upstream -> Anthropic client) path. The inline usage
                        # reader above only sets stats from a real usage frame, so
                        # estimate tokens from the detector's accumulated
                        # partial_text so the log tells the truth and the
                        # zero-output guard below does not mis-fire as a dead
                        # leaf. The helper returns early if a real usage frame
                        # already populated stats (never overrides) and never masks
                        # a genuine dead leaf (empty partial_text). Must run BEFORE
                        # the out==0 guard reads stats["out"]. Fail-open.
                        _backfill_missing_usage(
                            stats, internal_request.messages, _detector.partial_text,
                            provider_name=provider_name, target_model=target_model,
                            delivered_chars=getattr(_detector, "tool_call_chars", 0),
                        )
                        if stats.get("status") == 200 and stats.get("out", 0) == 0 and not stats.get("ttft") and not _delivered_terminal_refusal:
                            _zero_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                            if active_chain and _zero_next_idx < len(active_chain):
                                _zero_retry_state = _propagate_retry_state(
                                    _retry_state,
                                    {
                                        "chain": active_chain,
                                        "idx": _zero_next_idx,
                                        "cache_bp": _cache_breakpoints,
                                        "original_model": original_model,
                                        "deadline": _chain_deadline,
                                    },
                                )
                                print(
                                    f"[Combo Fallback] '{model}' Anthropic stream 200-with-0-tokens for "
                                    f"{target_model}/{provider_name} — advancing to entry {_zero_next_idx}",
                                    flush=True,
                                )
                                # FREEZE FIX: a provider that omits usage data
                                # leaves out==0 even when real content streamed.
                                # Falling back here would splice a second stream
                                # into a live parser. Only advance pre-emission.
                                if _emit.may_fallback("zero_output_tokens"):
                                    raise _ComboFallbackNeeded(504, "zero_output_tokens", _zero_retry_state)
                                else:
                                    # FREEZE FIX (2026-08-04): fallback refused
                                    # (post-emission). The Anthropic client only
                                    # considers the stream closed after message_stop;
                                    # without a terminal frame it sits mid-message on a
                                    # closed socket and hangs forever. The normalizer
                                    # would otherwise emit a SILENT empty turn — emit
                                    # the error visibly instead.
                                    for _tf in _anthropic_terminal_error_frames("zero_output_tokens", target_model):
                                        try:
                                            yield _tf
                                        except Exception:
                                            pass
                                    return
                        if stats.get("error") in ("ttft_stall", "stream_stall", "upstream_idle_timeout"):
                            _stall_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                            if not stats.get("ttft") and active_chain and _stall_next_idx < len(active_chain):
                                _stall_retry_state = _propagate_retry_state(
                                    _retry_state,
                                    {
                                        "chain": active_chain,
                                        "idx": _stall_next_idx,
                                        "cache_bp": _cache_breakpoints,
                                        "original_model": original_model,
                                        "deadline": _chain_deadline,
                                    },
                                )
                                print(
                                    f"[Combo Fallback] '{model}' Anthropic stream stall for "
                                    f"{target_model}/{provider_name} — advancing to entry {_stall_next_idx}",
                                    flush=True,
                                )
                                if _chain_budget_remaining() <= 0:
                                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_stall_next_idx}, refusing further fallback", flush=True)
                                elif _emit.may_fallback(stats.get("error") or "stream_stall"):
                                    raise _ComboFallbackNeeded(504, stats.get("error") or "stream_stall", _stall_retry_state)
                                else:
                                    # FREEZE FIX (2026-08-04): fallback refused
                                    # (post-emission). Emit an Anthropic terminal
                                    # sequence so the client unblocks instead of
                                    # hanging mid-message on a closed socket.
                                    for _tf in _anthropic_terminal_error_frames(stats.get("error") or "stream_stall", target_model):
                                        try:
                                            yield _tf
                                        except Exception:
                                            pass
                                    return
                            elif not stats.get("ttft"):
                                # NEVER-STOP RETRY (2026-08-31): pre-content
                                # stall, chain exhausted — wrap to pass 2+
                                # instead of falling through to terminal frames.
                                _raise_combo_wrap(
                                    model, config, request, _retry_state, active_chain,
                                    original_model, _cache_breakpoints, 504,
                                    stats.get("error") or "stream_stall",
                                    reason="anthropic_stall_chain_exhausted",
                                )

                    async def _raw_ok_chain():
                        _raw_gen = _raw_ok()
                        try:
                            async for _c in _raw_gen:
                                yield _c
                        finally:
                            await _close_agen_shielded(_raw_gen)
                        if should_splice_continuation(
                            truncated=_detector.truncated,
                            transport_died_partial=stats.get(TRANSPORT_DIED_PARTIAL_FLAG),
                            partial_text=_detector.partial_text,
                            infinite_retry_enabled=_combo_infinite_retry_enabled(config),
                            used=_cont_state["used"],
                        ):
                            _cont_state["used"] = True
                            _cont_commit = _continuation_status_guard(_emit)
                            try:
                                _cont_payload = build_continuation_stream_payload(upstream_payload, _detector.partial_text)
                                if _cont_payload:
                                    if stats.get(TRANSPORT_DIED_PARTIAL_FLAG):
                                        print(
                                            f"[AntiStop] {f_val} transport death after "
                                            f"{len(_detector.partial_text)} chars - splicing continuation",
                                            flush=True,
                                        )
                                    else:
                                        print(
                                            f"[AntiStop] {f_val} truncated — splicing continuation "
                                            f"(Anthropic egress, {len(_detector.partial_text)} chars)",
                                            flush=True,
                                        )
                                    _cont_resp = await _open_continuation_with_retry(
                                        _send_stream_with_thinking_fallback, _build_req, _cont_payload, "anthropic-egress-cont"
                                    )
                                    _cont_chunks = 0
                                    _cont_bytes = 0
                                    _cont_iter = _transport_guarded(_pump(_cont_resp.aiter_raw(), _emit, _attempt, "anthropic-egress-cont"), stats, _emit)
                                    try:
                                        # No _detector.feed here: this lane's chunks reach the
                                        # detector through the outer normalizer/pump path, and
                                        # feeding raw OpenAI SSE into a lane whose client output
                                        # is Anthropic SSE would double-count.
                                        async for _cc in _cont_iter:
                                            _cc_clean, _cc_errs = _split_post_content_explicit_error_chunk(_cc)
                                            if _cc_errs:
                                                _held_ae_post_errors.extend(_cc_errs)
                                            if not _cc_clean:
                                                continue
                                            _cont_chunks += 1
                                            _cont_bytes += len(_cc_clean)
                                            yield _cc_clean
                                    finally:
                                        await _close_agen_shielded(_cont_iter)
                                        await _close_agen_shielded(_cont_resp)
                                    # Successful splice: restore the death's 502 to 200 (DEFECT
                                    # B2) so the finally-log and the 4xx terminal-frame guard
                                    # report the truth. A failed splice keeps 502 truthfully.
                                    _cont_commit(_cont_chunks, _cont_bytes)
                                    if not stats.get("error") and stats.get("status") == 200:
                                        _held_ae_post_errors.clear()
                            except Exception as _ce:
                                print(f"[AntiStop] continuation failed (fail-open): {_ce}", flush=True)
                        if stats.get("error") and _held_ae_post_errors:
                            yield _held_ae_post_errors[-1]
                            _held_ae_post_errors.clear()

                    # BUG A gate: rescue text-form tool calls only when the
                    # request declared tools. Fail-open: any doubt -> False.
                    _req_has_tools = isinstance(upstream_payload, dict) and bool(upstream_payload.get("tools"))
                    normalizer = StreamNormalizer("openai_sse", "anthropic_sse", tools_in_request=_req_has_tools)
                    _openai_source = _anthropic_egress_openai_source(provider_name, _raw_ok_chain(), provider_config)
                    _held_egr_stop: list[bytes] = []
                    async for out in normalizer.convert_openai_to_anthropic(_openai_source):
                        if (
                            isinstance(out, (bytes, bytearray))
                            and b'"message_stop"' in out
                            and b'"content_block_delta"' not in out
                        ):
                            _held_egr_stop.append(bytes(out))
                            continue
                        yield out
                    if (
                        stats.get("status") == 200
                        and stats.get("error") is None
                        and not _detector_has_visible_body(_detector)
                        and getattr(_detector, "tool_call_chars", 0) == 0
                        and not _is_empty_output_exempt(target_model)
                    ):
                        _egr_zero_next = (_retry_state["idx"] + 1) if _retry_state else 1
                        if (
                            active_chain
                            and _egr_zero_next < len(active_chain)
                            and _emit.may_fallback("thought_only_or_zero_body_output")
                            and _chain_budget_remaining() > 0
                        ):
                            _egr_zero_st = _propagate_retry_state(
                                _retry_state,
                                {
                                    "chain": active_chain,
                                    "idx": _egr_zero_next,
                                    "cache_bp": _cache_breakpoints,
                                    "original_model": original_model,
                                    "deadline": _chain_deadline,
                                },
                            )
                            raise _ComboFallbackNeeded(504, "thought_only_or_zero_body_output", _egr_zero_st)
                        from app.compat.adapters.gemini import BSL_NO_OUTPUT_NOTICE as _EGR_NO_OUT_NOTICE
                        _egr_idx = 99
                        yield f'event: content_block_start\ndata: {json.dumps({"type": "content_block_start", "index": _egr_idx, "content_block": {"type": "text", "text": ""}})}\n\n'.encode("utf-8")
                        yield f'event: content_block_delta\ndata: {json.dumps({"type": "content_block_delta", "index": _egr_idx, "delta": {"type": "text_delta", "text": _EGR_NO_OUT_NOTICE}})}\n\n'.encode("utf-8")
                        yield f'event: content_block_stop\ndata: {json.dumps({"type": "content_block_stop", "index": _egr_idx})}\n\n'.encode("utf-8")
                    for _hs in _held_egr_stop:
                        yield _hs
                    if stats.get("error") is None and (stats.get("out", 0) > 0 or bool(_detector.partial_text) or getattr(_detector, "tool_call_chars", 0) > 0):
                        stats["stream_completed"] = True
                except (GeneratorExit, asyncio.CancelledError):
                    if _should_mark_client_disconnected(stats):
                        stats["error"] = stats["error"] or "client_disconnected"
                        stats["status"] = 499
                    raise
                except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded):
                    raise
                except (_RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                    _refusal_retry_triggered = True
                    raise
                except UPSTREAM_TRANSPORT_ERRORS as _te:
                    # TRANSPORT FALLBACK FIX (2026-08-17): route transport death
                    # onto the combo-fallback rail (pre-content only).
                    stats["error"] = str(_te) or type(_te).__name__
                    stats["status"] = 502 if isinstance(_te, httpx.TransportError) else 504
                    bench_leaf(config, provider_name, target_model, stats["status"], stats["error"], stats.get("out", 0))
                    _next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                    if active_chain and _next_idx < len(active_chain):
                        _fb_retry_state = _propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _next_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": _chain_deadline,
                            },
                        )
                        print(
                            f"[Combo Fallback] '{model}' Anthropic egress transport_{stats['status']} "
                            f"for {target_model}/{provider_name} — advancing to entry {_next_idx}",
                            flush=True,
                        )
                        if _chain_budget_remaining() <= 0:
                            print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                        elif _emit.may_fallback(f"transport_{stats['status']}"):
                            raise _ComboFallbackNeeded(stats["status"], stats["error"], _fb_retry_state)
                    if not _emit.emitted:
                        # NEVER-STOP RETRY (2026-08-31): pre-emission exhaustion
                        # wraps to pass 2+ instead of terminal error frames.
                        _raise_combo_wrap(
                            model, config, request, _retry_state, active_chain,
                            original_model, _cache_breakpoints, stats["status"],
                            stats["error"], reason="anthropic_transport_exhausted",
                        )
                    # Fallback refused / exhausted: fall through to terminal frames.
                    err_event = {
                        "type": "error",
                        "error": {"type": "proxy_error", "message": stats["error"]},
                    }
                    yield f"event: error\ndata: {json.dumps(err_event)}\n\n".encode("utf-8")
                    yield b"event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
                except Exception as e:
                    stats["error"] = str(e)
                    err_event = {
                        "type": "error",
                        "error": {"type": "proxy_error", "message": str(e)},
                    }
                    yield f"event: error\ndata: {json.dumps(err_event)}\n\n".encode("utf-8")
                    yield b"event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
                finally:
                    if resp is not None:
                        await _bounded_drain_cleanup(None, None, resp, force_close_resp=True)
                        resp = None
                    if _kiro_egl_acquired and _kiro_egl_lock is not None:
                        try:
                            _kiro_egl_lock.release()
                        except Exception:
                            pass
                        _kiro_egl_acquired = False
                    # FREEZE FIX: surface refused post-emission fallbacks. A
                    # non-empty line here means a leaf died mid-stream — the
                    # exact scenario that used to freeze the IDE.
                    try:
                        _refusal = _emit.refusal_log(model=target_model, provider=provider_name)
                        if _refusal:
                            print(_refusal, flush=True)
                    except Exception:
                        pass
                    if _refusal_retry_triggered:
                        fel_event(
                            "reprojection_pass1",
                            model=target_model,
                            provider=provider_name,
                            details={"stream": True, "lane": "egress_stream"},
                        )
                    else:
                        # CLIENT DISCONNECT / GENERATOR-EXIT USAGE BACKFILL (2026-11-20):
                        try:
                            _backfill_missing_usage(
                                stats, internal_request.messages, _detector.partial_text,
                                provider_name=provider_name, target_model=target_model,
                                delivered_chars=getattr(_detector, "tool_call_chars", 0),
                            )
                        except Exception:
                            pass
                        try:
                            obs.log_request(
                                provider=provider_name, model=target_model, status=stats["status"],
                                ttft=stats["ttft"], in_tokens=stats["in"], out_tokens=stats["out"],
                                cached_tokens=stats["cached"], config=config, error_msg=stats["error"],
                                total_time=time.time() - start_time,
                                request_id=request_id, client=client_label, stream=True, upstream_url=_upstream_url,
                                conn_index=_active_conn_index,
                                thinking=thinking_info,
                                cache_write_tokens=stats.get("cache_write", 0),
                                combo=_combo_label,
                            )
                        except Exception as _log_err:
                            print(f"[BSL Router] finally-log failed (non-blocking): {_log_err}", flush=True)

            async def egress_stream_guarded():
                _attempt = 0
                while True:
                    if _attempt >= len(STREAM_DEADLINE_LADDER):
                        try:
                            if client_wants_anthropic:
                                for _tf in _anthropic_terminal_error_frames(stats.get("error") or "deadline_ladder_exhausted", target_model):
                                    yield _tf
                            else:
                                _cap_err = {"error": {"message": stats.get("error") or "deadline_ladder_exhausted", "type": "proxy_error"}}
                                yield f"data: {json.dumps(_cap_err)}\n\n".encode("utf-8")
                                yield b"data: [DONE]\n\n"
                        except Exception:
                            pass
                        return
                    _src = egress_stream(_attempt)
                    _active_sub_iter = None
                    _retry_again = False
                    try:
                        async for _c in _src:
                            yield _c
                    except _DeadlineRetryNeeded as _dr:
                        print(
                            f"[Deadline Ladder] '{model}' attempt {_dr.attempt + 1} stalled "
                            f"({stats.get('error') or _dr.err}) — retrying same leaf "
                            f"{target_model}/{provider_name} at "
                            f"{_ladder_deadline(_dr.attempt + 1)}s",
                            flush=True,
                        )
                        _attempt = _dr.attempt + 1
                        stats["ttft"] = 0.0
                        stats["out"] = 0
                        stats["status"] = 500
                        stats["error"] = None
                        _retry_again = True
                    except _RefusalSameModelRetryNeeded as _rr_egr:
                        stats["ttft"] = 0.0
                        stats["out"] = 0
                        stats["error"] = None
                        _active_sub_iter = _dispatch_fel_v7_same_model_stream(
                            _rr_egr,
                            client_wants_anthropic=client_wants_anthropic,
                            client_wants_gemini=client_wants_gemini,
                            retry_state=_retry_state,
                            target_model=target_model,
                            provider_name=provider_name,
                            combo_thinking_override=combo_thinking_override,
                            cache_bp=_cache_breakpoints,
                            original_model=original_model,
                            chain_deadline=_chain_deadline,
                            request=request,
                        )
                        async for _fc in _active_sub_iter:
                            yield _fc
                        return
                    except _TerminalClassifierRefusalSSE as _tcr_egr:
                        stats["status"] = 200
                        stats["error"] = None
                        for _tf in _emit_terminal_classifier_refusal_sse(
                            _tcr_egr,
                            client_wants_anthropic=True,
                            client_wants_gemini=False,
                            target_model=target_model,
                        ):
                            yield _tf
                        return
                    except _ComboFallbackNeeded as _cf_egr:
                        _ns_backoff = float(getattr(_cf_egr, "backoff", 0) or 0)
                        _ns_state = _cf_egr.retry_state
                        if not _ns_backoff and not getattr(_cf_egr, "skip_mark_failed", False):
                            _mark_conn_failed_for_retry(_ns_state, getattr(_cf_egr, "status_code", 502), getattr(_cf_egr, "err_text", ""))
                        while True:
                            if await _is_request_disconnected(request):
                                print(f"[Combo] client disconnected in egress_stream_guarded — aborting retry", flush=True)
                                return
                            if _ns_backoff:
                                # NEVER-STOP wrap: sleep the pass backoff while polling
                                # client disconnect so cancelled requests abort immediately.
                                if await _sleep_or_disconnect(_ns_backoff, request):
                                    print(f"[Combo] client disconnected during egress_stream backoff — aborting", flush=True)
                                    return
                            try:
                                _egr_fallback = await _hook("_process_chat_completion", _process_chat_completion)(
                                    body, client_wants_anthropic, client_wants_gemini,
                                    _retry_state=_ns_state,
                                    request=request,
                                    _stream_guard=False,
                                )
                                if hasattr(_egr_fallback, "body_iterator"):
                                    _ns_iter = _egr_fallback.body_iterator
                                elif hasattr(_egr_fallback, "__aiter__"):
                                    _ns_iter = _egr_fallback
                                elif getattr(_egr_fallback, "status_code", None) == 499:
                                    return
                                else:
                                    # TYPEERROR FIX (2026-08-24): serialize a plain
                                    # Response/JSONResponse return instead of 'async for'
                                    # over it (TypeError -> terminal 502 -> force-stop).
                                    try:
                                        _egr_fb_body = getattr(_egr_fallback, "body", b"") or b""
                                        if isinstance(_egr_fb_body, str):
                                            _egr_fb_body = _egr_fb_body.encode("utf-8", "replace")
                                        _egr_err_frame = {"error": {"message": _egr_fb_body.decode("utf-8", "replace")[:500] or "fallback_failed", "type": "proxy_error"}}
                                        yield f"data: {json.dumps(_egr_err_frame)}\n\n".encode("utf-8")
                                        yield b"data: [DONE]\n\n"
                                    except Exception:
                                        yield f'data: {{"error": {{"message": "fallback_failed", "type": "proxy_error"}}}}\n\n'.encode("utf-8")
                                        yield b"data: [DONE]\n\n"
                                    return
                                _active_sub_iter = _ns_iter
                                async for _fc in _ns_iter:
                                    yield _fc
                                return
                            except _ComboWrapRestart as _ns_wrap:
                                await _close_agen_shielded(_active_sub_iter)
                                _active_sub_iter = None
                                if _retry_state is None:
                                    _ns_backoff = float(getattr(_ns_wrap, "backoff", 0) or 0)
                                    _ns_state = _ns_wrap.retry_state
                                    continue
                                raise
                    except (GeneratorExit, asyncio.CancelledError):
                        raise
                    except Exception as _egr_guarded_err:
                        # ANTI-FREEZE (2026-08-01): bench mid-stream exception leaf.
                        bench_leaf(config, provider_name, target_model, stats.get("status", 502), stats.get("error") or str(_egr_guarded_err), stats.get("out", 0))
                        try:
                            obs.log_request(
                                provider=provider_name, model=target_model,
                                status=stats["status"], ttft=stats["ttft"],
                                in_tokens=stats["in"], out_tokens=stats["out"],
                                cached_tokens=stats["cached"], config=config,
                                error_msg=stats["error"] or "stream_interrupted",
                                total_time=time.time() - start_time,
                                request_id=request_id, client=client_label, stream=True,
                                upstream_url=_upstream_url, conn_index=_active_conn_index,
                                thinking=thinking_info,
                                cache_write_tokens=stats.get("cache_write", 0),
                                combo=_combo_label,
                            )
                        except Exception:
                            pass
                        # FREEZE FIX (2026-08-01): never return an empty 200 stream.
                        # Emit terminal error + [DONE] so the client unblocks.
                        try:
                            _egr_err_frame = {"error": {"message": stats.get("error") or str(_egr_guarded_err) or "stream_interrupted", "type": "proxy_error"}}
                            yield f"data: {json.dumps(_egr_err_frame)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                        except Exception:
                            pass
                        return
                    finally:
                        await _close_agen_shielded(_active_sub_iter)
                        await _close_agen_shielded(_src)
                    if not _retry_again:
                        return

            _afz_sid = next_stream_id()
            _ka_body = _wrap_client_stream(
                egress_stream_guarded(),
                _afz_sid,
                protocol="anthropic" if client_wants_anthropic else "openai",
                deadline_s=0,
            )
            if _sse_ka_on:
                # Lane 3: pre-TTFT keepalive. Wrapped OUTSIDE afz_guard so the
                # kill-registry's emission tracking keeps seeing real frames only
                # (keepalives must never disable combo fallback).
                _ka_body = _sse_keepalive_pre_first_chunk(
                    _ka_body, interval_s=_sse_ka_iv, fmt="anthropic",
                )
            _ka_body = _wrap_egress_stream(
                _fel_stream_with_recovery(_ka_body),
                model=target_model, provider=provider_name, request_id=request_id
            )
            return StreamingResponse(_ka_body, media_type="text/event-stream")
        if convert_gemini_egress:
            def _next_gemini_combo_retry_state():
                _next_idx = (_retry_state["idx"] + 1) if (_retry_state and "idx" in _retry_state) else 1
                if not active_chain or (_next_idx >= len(active_chain) and not _has_untried_sibling_conns()):
                    return None
                _nxt = _propagate_retry_state(
                    _retry_state,
                    {
                        "chain": active_chain,
                        "idx": _next_idx,
                        "cache_bp": _cache_breakpoints,
                        "original_model": original_model,
                        "deadline": _chain_deadline,
                    },
                )
                return _nxt

            def _raise_gemini_combo_fallback(status_code: int, err_text: str, emit=None) -> None:
                """Advance the combo chain, unless bytes already reached the client.

                FREEZE FIX: this helper is called from 5 sites and used to raise
                unconditionally. Guarding it here covers every caller at one
                chokepoint. `emit` is optional so a caller that provably cannot
                have emitted yet may omit it.
                """
                # Terminal relay walls: never advance the chain, never wrap.
                # Fail-open: a detector fault returns False and the chain logic runs.
                # A thought_signature payload-defect 400 is likewise terminal
                # (Layer B, 2026-09-26): the body is unsignable on every entry.
                if _is_terminal_relay_wall(status_code, err_text) or _is_thought_signature_400(status_code, err_text):
                    print(f"[TerminalWall] gemini egress - terminal relay wall, not advancing, not retrying", flush=True)
                    return
                _next_state = _next_gemini_combo_retry_state()
                if emit is not None and not emit.may_fallback(err_text or f"gemini_{status_code}"):
                    # Post-emission: the client is mid-parse. Return so the caller
                    # falls through to its terminal error+DONE frame instead.
                    return
                if _next_state is None:
                    # NEVER-STOP RETRY (2026-08-31): chain exhausted pre-emission
                    # — wrap to pass 2+ instead of returning into the caller's
                    # terminal frame (the 429 force-stop path).
                    _raise_combo_wrap(
                        model, config, request, _retry_state, active_chain,
                        original_model, _cache_breakpoints, status_code,
                        err_text, reason="gemini_chain_exhausted",
                    )
                    return
                print(
                    f"[Combo Fallback] '{model}' {err_text} for "
                    f"{target_model}/{provider_name} (gemini) — advancing to "
                    f"entry {_next_state['idx']}",
                    flush=True,
                )
                if _chain_budget_remaining() <= 0:
                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_state['idx']}, refusing further fallback", flush=True)
                    # NEVER-STOP RETRY (2026-08-31): budget dead — wrap with a
                    # fresh deadline instead of silently refusing to advance.
                    _raise_combo_wrap(
                        model, config, request, _retry_state, active_chain,
                        original_model, _cache_breakpoints, status_code,
                        err_text, reason="gemini_budget_exhausted",
                    )
                else:
                    raise _ComboFallbackNeeded(status_code, err_text, _next_state)

            async def gemini_egress_stream():
                nonlocal start_time
                resp = None
                from app.compat.adapters.gemini import extract_openai_tool_schemas as _extract_gemini_schemas
                state = {
                    "is_antigravity": bool(request and "antigravity" in request.headers.get("user-agent", "").lower()),
                    "tool_schemas": _extract_gemini_schemas(body.get("tools") if isinstance(body, dict) else None),
                    "tools_in_request": bool(isinstance(body, dict) and body.get("tools")),
                }
                emitted_model_data = False
                # BUG N (2026-08-13): PRE-RENDER BUFFER. Thought-only frames
                # arriving before the first visible body content are held here
                # (not yielded, not committed) so a transport death / stall can
                # still fail over to the next combo entry. Flushed in order on
                # the first body-content frame; discarded if the leaf dies or
                # completes with zero body output. See the per-frame comment in
                # the drain loop below.
                _thought_buf: list = []
                _thought_buf_bytes = 0
                _buffered_thought_chars = 0
                _delivered_vis_chars = 0
                _delivered_body_or_tool = False
                _deferred_scaffolding_frames: list = []
                _deferred_empty_finish_frames: list = []
                _precommit_vis_buf: list = []
                _precommit_vis_text_acc = ""
                # F9 + M257: monotonic stamps for withheld pre-commit frames.
                # `_precommit_hold_since` starts ONLY once post-banner body prose arrives
                # (`extract_post_banner_body(_precommit_vis_text_acc) != ""`), while
                # `_precommit_banner_since` provides a 6.0s banner-only safety valve so a
                # Line-1 `→ ...` Studio Status Banner never prematurely commits at 1.5s
                # before a Line-2 refusal arrives, yet short answers ("Hello") still flush in 1.5s.
                _precommit_hold_since = None
                _precommit_banner_since = None

                def _f9_take_held_if_expired() -> list:
                    """F9 + M257: return withheld pre-commit frames once the hold ceiling elapsed."""
                    nonlocal emitted_model_data, _delivered_body_or_tool, _precommit_hold_since, _precommit_banner_since
                    if not _precommit_vis_buf or (_precommit_hold_since is None and _precommit_banner_since is None):
                        return []
                    if not is_precommit_hold_expired(
                        _precommit_vis_text_acc,
                        _precommit_hold_since,
                        _precommit_banner_since,
                        hold_timeout_s=GEMINI_PRECOMMIT_HOLD_TIMEOUT_S,
                    ):
                        return []
                    _ref_anchor_t = _precommit_hold_since if _precommit_hold_since is not None else _precommit_banner_since
                    _held_s = (time.monotonic() - _ref_anchor_t) if _ref_anchor_t is not None else GEMINI_PRECOMMIT_HOLD_TIMEOUT_S
                    # Flush in strict chronological order: thoughts -> scaffolding -> held body!
                    _released: list = []
                    if _thought_buf:
                        _released.extend(_thought_buf)
                        _thought_buf.clear()
                    if _deferred_scaffolding_frames:
                        _released.extend(_deferred_scaffolding_frames)
                        _deferred_scaffolding_frames.clear()
                    _vis_only = list(_precommit_vis_buf)
                    _released.extend(_vis_only)
                    _precommit_vis_buf.clear()
                    _precommit_hold_since = None
                    _precommit_banner_since = None
                    emitted_model_data = True
                    _delivered_body_or_tool = True
                    for _rel in _vis_only:
                        _emit.mark_emitted(_rel)
                    print(
                        f"[GeminiEgress] pre-commit hold {_held_s:.1f}s >= "
                        f"{GEMINI_PRECOMMIT_HOLD_TIMEOUT_S}s - releasing "
                        f"{len(_vis_only)} held frame(s) to keep the stream visible "
                        f"(provider={provider_name} model={target_model})",
                        flush=True,
                    )
                    return _released
                # FREEZE FIX: this generator was already correct (the flag below
                # is set immediately before the client-facing yield). Unified
                # onto the shared guard so all four stream paths report refusals
                # through one mechanism instead of two.
                # NOTE: the heartbeat/keepalive yields below are SSE COMMENTS
                # (": ..."), which parsers discard. They are deliberately NOT
                # marked as emission — marking them would wrongly disable all
                # fallback for every Gemini request.
                _emit = StreamEmissionState()
                _refusal_retry_triggered = False
                _kiro_slot_lock = (
                    _get_kiro_single_key_lock(provider_name, _active_conn_index)
                    if _should_serialize_kiro_single_key(config, provider_name, target_model)
                    else None
                )
                _kiro_slot_acquired = False
                try:
                    yield b": heartbeat\n\n"

                    if _kiro_slot_lock is not None:
                        _lock_wait_t0 = time.monotonic()
                        _last_lock_ka = _lock_wait_t0
                        while True:
                            if await _client_disconnected():
                                if _should_mark_client_disconnected(stats):
                                    stats["error"] = "client_disconnected"
                                    stats["status"] = 499
                                return
                            try:
                                await asyncio.wait_for(_kiro_slot_lock.acquire(), timeout=0.25)
                                _kiro_slot_acquired = True
                                _waited = time.monotonic() - _lock_wait_t0
                                if _waited >= 0.5:
                                    start_time = time.time()
                                    print(
                                        f"[KiroSingleFlight] {provider_name}/{target_model}[{_active_conn_index}] "
                                        f"acquired slot after {_waited:.1f}s queue wait",
                                        flush=True,
                                    )
                                break
                            except asyncio.TimeoutError:
                                _now_lk = time.monotonic()
                                if (_now_lk - _last_lock_ka) >= GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL:
                                    _last_lock_ka = _now_lk
                                    yield b": keepalive\n\n"

                    if _probe_resp is not None:
                        resp = _probe_resp
                    else:
                        _conn_task = asyncio.ensure_future(_send_stream_with_thinking_fallback())
                        _is_slow_header_lane = (
                            bool(thinking_info)
                            or payload_has_thinking(upstream_payload)
                            or str(provider_name or "").strip().lower() in ("bslforge", "chat2api")
                            or any(
                                _k in str(target_model or "").lower()
                                for _k in ("glm-5.3", "gemini-4-", "qwen3.8", "deepseek-v4", "-max", "-high")
                            )
                        )
                        _has_conn_combo_fallback = bool(
                            active_chain
                            and (((_retry_state["idx"] + 1) if isinstance(_retry_state, dict) and "idx" in _retry_state else 1) < len(active_chain))
                        )
                        _conn_timeout = (
                            _header_wait_timeout_for(
                                provider_name,
                                target_model,
                                has_fallback=_has_conn_combo_fallback,
                                prompt_tokens=_numesai_est_prompt_tokens,
                            )
                            if _is_slow_header_lane
                            else GEMINI_EGRESS_CONNECT_TIMEOUT
                        )
                        _conn_deadline = asyncio.get_running_loop().time() + _conn_timeout

                        async def _cancel_connection_task(*, from_unwind: bool = False):
                            if not _conn_task.done():
                                _conn_task.cancel()
                            if from_unwind:
                                with _cancel_shield_scope():
                                    try:
                                        _done_ct, _pend_ct = await asyncio.wait({_conn_task}, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                                        if _done_ct and not _conn_task.cancelled():
                                            _leaked = _conn_task.result()
                                            if _leaked is not None and hasattr(_leaked, 'aclose'):
                                                await _close_agen_shielded(_leaked)
                                        elif _pend_ct:
                                            _conn_task.add_done_callback(_consume_abandoned_task_exc)
                                    except BaseException:
                                        pass
                                return
                            try:
                                _leaked = await _conn_task
                                if _leaked is not None and hasattr(_leaked, 'aclose'):
                                    await _close_agen_shielded(_leaked)
                            except asyncio.CancelledError:
                                # BUG I: this used to be `except (CancelledError,
                                # Exception): pass`, which discarded BOTH the
                                # expected cancellation of _conn_task AND a
                                # cancellation delivered to THIS coroutine by
                                # force_stop_all(). Cancellation is cooperative:
                                # swallowing it means the Stop button silently
                                # does nothing while force-stop reports success.
                                #
                                # Distinguish the two: if _conn_task is the thing
                                # that got cancelled, that is the expected cleanup
                                # path. Otherwise WE are being stopped and the
                                # exception must propagate.
                                if not _conn_task.cancelled():
                                    raise
                            except Exception:
                                pass

                        try:
                            while not _conn_task.done():
                                _remaining = _conn_deadline - asyncio.get_running_loop().time()
                                if _remaining <= 0:
                                    await _cancel_connection_task()
                                    stats["status"] = 504
                                    stats["error"] = "upstream_header_timeout"
                                    _raise_gemini_combo_fallback(504, stats["error"], _emit)
                                    # _raise_gemini_combo_fallback raises _ComboFallbackNeeded; no need to raise again
                                await asyncio.wait(
                                    {_conn_task},
                                    timeout=min(GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL, _remaining),
                                )
                                if _conn_task.done():
                                    break
                                if await _client_disconnected():
                                    if _should_mark_client_disconnected(stats):
                                        stats["error"] = "client_disconnected"
                                        stats["status"] = 499
                                    await _cancel_connection_task(from_unwind=True)
                                    return
                                if asyncio.get_running_loop().time() >= _conn_deadline:
                                    await _cancel_connection_task()
                                    stats["status"] = 504
                                    stats["error"] = "upstream_header_timeout"
                                    _raise_gemini_combo_fallback(504, stats["error"], _emit)
                                    # _raise_gemini_combo_fallback raises _ComboFallbackNeeded; no need to raise again
                                yield b": keepalive\n\n"
                            resp = await _conn_task
                        except (GeneratorExit, asyncio.CancelledError):
                            await _cancel_connection_task(from_unwind=True)
                            if _should_mark_client_disconnected(stats):
                                stats["error"] = stats["error"] or "client_disconnected"
                                stats["status"] = 499
                            raise
                        except UPSTREAM_TRANSPORT_ERRORS as _transport_err:
                            await _cancel_connection_task()
                            stats["status"] = 502 if isinstance(_transport_err, httpx.TransportError) else 504
                            stats["error"] = str(_transport_err) or type(_transport_err).__name__
                            bench_leaf(config, provider_name, target_model, stats["status"], stats["error"], stats.get("out", 0))
                            # UNIVERSAL ANTI-FREEZE (2026-08-02): Connect timeout during
                            # pre-content phase (only heartbeat sent, no model data yet).
                            # Safe to combo-fallback — the IDE hasn't started parsing
                            # model output, so we can retry with the next chain entry.
                            if not emitted_model_data:
                                _raise_gemini_combo_fallback(stats["status"], stats["error"], _emit)
                            # POST-CONTENT: IDE is already parsing model output.
                            # Cannot splice a different model mid-stream. Emit
                            # the SOLE terminal contract (terminal_error_frame)
                            # and return — no preceding bare error frame.
                            # FREEZE FIX (2026-08-07): a top-level {"error":...}
                            # poisons the Gemini parser into an error state where
                            # it stops consuming the subsequent finishReason
                            # candidate, so the IDE hangs on a closed socket.
                            from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                            yield _g_sse_data(_g_term(stats["status"], stats["error"], target_model))
                            yield _G_SSE_DONE
                            return
                    stats["status"] = resp.status_code

                    if resp.status_code != 200:
                        try:
                            raw_err = await asyncio.wait_for(resp.aread(), timeout=5.0)
                        except (asyncio.TimeoutError, TimeoutError):
                            raw_err = b"(error body read timed out)"
                        try:
                            err_text = raw_err.decode("utf-8")
                        except Exception:
                            err_text = str(raw_err)
                        stats["error"] = err_text[:500]
                        _log_upstream_http_error_forensics(
                            resp.status_code, provider_name, target_model,
                            active_conn, _active_conn_index, err_text[:500],
                        )
                        if is_http_or_sse_classifier_refusal(resp.status_code, err_text):
                            if not _emit.emitted and _chain_budget_remaining() > 0 and _emit.may_fallback("consumer_web_content_filter"):
                                _cf_gm_state = _build_consumer_web_content_filter_failover_state(
                                    resp.status_code,
                                    err_text,
                                    body=body,
                                    retry_state=_retry_state,
                                    active_chain=active_chain,
                                    config=config,
                                    request=request,
                                    provider_name=provider_name,
                                    target_model=target_model,
                                    combo_thinking_override=combo_thinking_override,
                                    cache_bp=_cache_breakpoints,
                                    original_model=original_model,
                                    chain_deadline=_chain_deadline,
                                )
                                if _cf_gm_state is not None:
                                    raise _ComboFallbackNeeded(resp.status_code, err_text[:500], _cf_gm_state, skip_mark_failed=True)
                            _ok_gm, _cln_gm, _cst_gm = _try_build_fel_v7_same_model_retry(
                                body, _retry_state, config, request,
                                provider_name=provider_name, target_model=target_model, vis_text=err_text,
                            )
                            if _ok_gm and _cln_gm is not None:
                                _refusal_retry_triggered = True
                                raise _RefusalSameModelRetryNeeded(_cln_gm, f"cyber_policy_{resp.status_code}", _cst_gm)
                            from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                            yield _g_sse_data(_g_term(resp.status_code, err_text, target_model))
                            yield _G_SSE_DONE
                            return
                        bench_leaf(config, provider_name, target_model, resp.status_code, err_text[:500], stats.get("out", 0))
                        # NEVER-STOP FIX (2026-09-04): call unconditionally — the
                        # helper advances to the next entry when one exists and
                        # WRAPS to the next pass when the chain/budget is exhausted.
                        # The old `is not None` gate made the wrap branch unreachable
                        # from this site, so a final-entry non-200 stream start fell
                        # through to the terminal 429 frame (force stop). The helper
                        # still returns without raising when bytes already reached
                        # the client (mid-parse splice is forbidden) — the terminal
                        # frames below remain that path's correct ending.
                        _raise_gemini_combo_fallback(resp.status_code, err_text, _emit)
                        # FREEZE FIX (2026-08-07): no eligible leaf remains (or
                        # budget exhausted -> _raise_gemini_combo_fallback
                        # returned without raising). Emit the SOLE terminal
                        # contract and return. MUST NOT silently fall through,
                        # and MUST NOT emit a preceding top-level {"error":...}
                        # frame — that poisons the Gemini parser (see
                        # terminal_error_frame) and re-introduces the freeze.
                        from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                        yield _g_sse_data(_g_term(resp.status_code, err_text, target_model))
                        yield _G_SSE_DONE
                        return

                    async def _raw_ok():
                        nonlocal resp
                        _codex_overload_attempt = 0
                        _CODEX_OVERLOAD_MAX = 4
                        while True:
                            _codex_retry_overload = False
                            _codex_pre_buf = []
                            buffer = ""
                            _raw_utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                            _gem_tg = _transport_guarded(_pump(resp.aiter_raw(), _emit, 0, "gemini"), stats, _emit)
                            try:
                                async for chunk in _gem_tg:
                                    _detector.feed(chunk)
                                    if await _client_disconnected():
                                        if _should_mark_client_disconnected(stats):
                                            stats["error"] = stats["error"] or "client_disconnected"
                                            stats["status"] = 499
                                        break
                                    _gem_chunk_had_post_err = False
                                    try:
                                        _c = _raw_utf8_dec.decode(chunk)
                                        if stats["ttft"] == 0.0 and provider_name != "codex":
                                            _is_anthropic_content = (
                                                '"text_delta"' in _c or
                                                '"content_block_delta"' in _c or
                                                '"message_delta"' in _c or
                                                '"thinking_delta"' in _c or
                                                '"input_json_delta"' in _c
                                            )
                                            if _is_anthropic_fmt:
                                                if _is_anthropic_content:
                                                    stats["ttft"] = time.time() - start_time
                                            else:
                                                _is_openai_content = _openai_chunk_carries_output(_c)
                                                _is_gemini_content = (
                                                    '"candidates"' in _c or
                                                    '"parts"' in _c or
                                                    '"role":"' in _c
                                                )
                                                if _is_openai_content or _is_gemini_content or _is_anthropic_content:
                                                    stats["ttft"] = time.time() - start_time
                                        buffer += _c
                                        lines = buffer.split("\n")
                                        buffer = lines.pop()
                                        for line in lines:
                                            stripped = line.strip()
                                            if stripped == "data: [DONE]":
                                                stats["stream_completed"] = True
                                                continue
                                            if not stripped.startswith("data:"):
                                                continue
                                            try:
                                                dj = json.loads(stripped[5:].lstrip())
                                            except json.JSONDecodeError:
                                                continue
                                            if _is_responses_provider(provider_name, provider_config) and _codex_event_carries_output(dj):
                                                if stats["ttft"] == 0.0:
                                                    stats["ttft"] = time.time() - start_time
                                            _expl_fail = _explicit_sse_failure_event(dj)
                                            if _expl_fail is not None:
                                                _rf_sc, _rf_msg = _expl_fail
                                                _log_upstream_http_error_forensics(
                                                    _rf_sc, provider_name, target_model,
                                                    active_conn, _active_conn_index, _rf_msg,
                                                )
                                                if not _emit.emitted and _is_responses_provider(provider_name, provider_config) and _rf_sc == 503 and _codex_overload_attempt < _CODEX_OVERLOAD_MAX:
                                                    _codex_overload_attempt += 1
                                                    _codex_retry_overload = True
                                                    print(
                                                        f"[CodexOverloadRetry] {provider_name}/{target_model} conn={_active_conn_index} "
                                                        f"transient 503 ({_rf_msg[:120]}) — retrying same account "
                                                        f"({_codex_overload_attempt}/{_CODEX_OVERLOAD_MAX})",
                                                        flush=True,
                                                    )
                                                    break
                                                stats["status"] = _rf_sc
                                                stats["error"] = _rf_msg
                                                if not _emit.emitted:
                                                    _fel_v7_guard_sse_refusal(
                                                        "gemini/explicit",
                                                        _rf_sc, _rf_msg,
                                                        body=body, _retry_state=_retry_state,
                                                        config=config, request=request,
                                                        provider_name=provider_name,
                                                        target_model=target_model,
                                                        active_chain=active_chain,
                                                        combo_thinking_override=combo_thinking_override,
                                                        cache_bp=_cache_breakpoints,
                                                        original_model=original_model,
                                                        chain_deadline=_chain_deadline,
                                                        emit=_emit,
                                                    )
                                                bench_leaf(config, provider_name, target_model, _rf_sc, _rf_msg, 0)
                                                if not _emit.emitted:
                                                    _raise_gemini_combo_fallback(_rf_sc, _rf_msg, _emit)
                                                else:
                                                    # REQ-1 (P0, 2026-10-30): post-content explicit
                                                    # failure — withhold raw error frame from the
                                                    # Gemini drain queue until continuation runs.
                                                    _flag_post_content_explicit_sse_failure(stats, _emit)
                                                    _gem_chunk_had_post_err = True
                                            _inl_gem = _detect_inline_upstream_error_from_sse_event(dj) if not _emit.emitted else None
                                            if _inl_gem is not None:
                                                _inl_sc, _inl_msg = _inl_gem
                                                stats["ttft"] = 0.0
                                                stats["status"] = _inl_sc
                                                stats["error"] = _inl_msg
                                                _codex_pre_buf.clear()
                                                _fel_v7_guard_sse_refusal(
                                                    "gemini/inline",
                                                    _inl_sc, _inl_msg,
                                                    body=body, _retry_state=_retry_state,
                                                    config=config, request=request,
                                                    provider_name=provider_name,
                                                    target_model=target_model,
                                                    active_chain=active_chain,
                                                    combo_thinking_override=combo_thinking_override,
                                                    cache_bp=_cache_breakpoints,
                                                    original_model=original_model,
                                                    chain_deadline=_chain_deadline,
                                                    emit=_emit,
                                                )
                                                bench_leaf(config, provider_name, target_model, _inl_sc, _inl_msg, 0)
                                                if not _emit.emitted:
                                                    _raise_gemini_combo_fallback(_inl_sc, _inl_msg, _emit)
                                                    break
                                            _mark_stream_completed_if_terminal(stats, dj)
                                            _u_gem = _usage_from_sse_data(dj)
                                            if _u_gem:
                                                _merge_usage_into_stats(stats, _u_gem)
                                                record_cache_warmth(provider_name, _active_conn_index, _u_gem, tools_config=config.get("tools", {}))
                                    except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded, _RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                                        raise
                                    except Exception:
                                        pass
                                    if _codex_retry_overload:
                                        break
                                    if _gem_chunk_had_post_err:
                                        chunk, _ = _split_post_content_explicit_error_chunk(chunk)
                                        if not chunk:
                                            continue
                                    if (
                                        isinstance(stats.get("error"), str)
                                        and stats["error"].startswith("inline_upstream_error:")
                                        and not _emit.emitted
                                    ):
                                        break
                                    if _is_responses_provider(provider_name, provider_config):
                                        if stats["ttft"] > 0.0 or stats.get("stream_completed") or stats.get("error"):
                                            for _pb in _codex_pre_buf:
                                                yield _pb
                                            _codex_pre_buf.clear()
                                            yield chunk
                                        else:
                                            _codex_pre_buf.append(chunk)
                                    else:
                                        yield chunk
                            finally:
                                await _close_agen_shielded(_gem_tg)
                            if _codex_retry_overload:
                                try:
                                    await resp.aclose()
                                except Exception:
                                    pass
                                await asyncio.sleep(1.5 * _codex_overload_attempt)
                                resp = await _send_stream_with_thinking_fallback()
                                stats["status"] = resp.status_code
                                continue
                            for _pb in _codex_pre_buf:
                                yield _pb
                            _codex_pre_buf.clear()
                            break

                    _normalizer = None
                    if _is_responses_provider(provider_name, provider_config):
                        # Codex upstream speaks Responses SSE (event:/data: pairs, no [DONE]).
                        # Convert to OpenAI chat.completion.chunk SSE before the drain loop's
                        # openai_chunk_to_gemini parse, mirroring the OpenAI egress lane (~L13201).
                        openai_source = codex_adapter.responses_sse_to_openai_sse(
                            _tee_codex_response_source(_raw_ok(), "gemini", target_model)
                        )
                    elif _is_anthropic_fmt:
                        _gem_has_tools = isinstance(upstream_payload, dict) and bool(upstream_payload.get("tools"))
                        _gem_req_tc = isinstance(upstream_payload, dict) and _is_tool_choice_required(upstream_payload.get("tool_choice"))
                        _normalizer = StreamNormalizer(
                            "anthropic_sse", "openai_sse",
                            model_name=target_model or "bsl-routed",
                            tools_in_request=_gem_has_tools,
                            post_block_ping_idle_s=_kiro_ping_idle_seconds(config, provider_name, target_model),
                            tool_choice_required=_gem_req_tc,
                        )
                        openai_source = _normalizer.convert_anthropic_to_openai(_raw_ok())
                    elif provider_name == "kiro":
                        openai_source = kiro_eventstream.eventstream_to_openai_sse_lines_with_fallback(_raw_ok())
                    else:
                        openai_source = _raw_ok()

                    async def _openai_source_chain():
                        try:
                            async for _c in openai_source:
                                yield _c
                        finally:
                            await _close_agen_shielded(openai_source)
                        if should_splice_continuation(
                            truncated=_detector.truncated,
                            transport_died_partial=stats.get(TRANSPORT_DIED_PARTIAL_FLAG),
                            partial_text=_detector.partial_text,
                            infinite_retry_enabled=_combo_infinite_retry_enabled(config),
                            used=_cont_state["used"],
                        ):
                            _cont_state["used"] = True
                            _cont_commit = _continuation_status_guard(_emit)
                            try:
                                _cont_payload = build_continuation_stream_payload(upstream_payload, _detector.partial_text)
                                if _cont_payload:
                                    if stats.get(TRANSPORT_DIED_PARTIAL_FLAG):
                                        print(
                                            f"[AntiStop] {f_val} transport death after "
                                            f"{len(_detector.partial_text)} chars - splicing continuation",
                                            flush=True,
                                        )
                                    else:
                                        print(
                                            f"[AntiStop] {f_val} truncated — splicing continuation "
                                            f"(Gemini egress, {len(_detector.partial_text)} chars)",
                                            flush=True,
                                        )
                                    _cont_resp = await _open_continuation_with_retry(
                                        _send_stream_with_thinking_fallback, _build_req, _cont_payload, "gemini-cont"
                                    )
                                    _cont_chunks = 0
                                    _cont_bytes = 0
                                    _cont_raw = None
                                    _cont_src = None
                                    try:
                                        _cont_raw = _transport_guarded(_pump(_cont_resp.aiter_raw(), _emit, 0, "gemini-cont"), stats, _emit)
                                        if _is_responses_provider(provider_name, provider_config):
                                            _cont_src = codex_adapter.responses_sse_to_openai_sse(_cont_raw)
                                        elif _is_anthropic_fmt:
                                            _cont_src = _normalizer.convert_anthropic_to_openai(_cont_raw)
                                        elif provider_name == "kiro":
                                            _cont_src = kiro_eventstream.eventstream_to_openai_sse_lines_with_fallback(_cont_raw)
                                        else:
                                            _cont_src = _cont_raw
                                        # No _detector.feed here: chunks reach the detector via
                                        # the outer pump (the asyncio.Queue drain ~L12593), so
                                        # feeding raw upstream frames here would double-count.
                                        async for _cc in _cont_src:
                                            _cc_clean, _ = _split_post_content_explicit_error_chunk(_cc)
                                            if not _cc_clean:
                                                continue
                                            _cont_chunks += 1
                                            _cont_bytes += len(_cc_clean)
                                            yield _cc_clean
                                    finally:
                                        await _close_agen_shielded(_cont_src)
                                        if _cont_raw is not _cont_src:
                                            await _close_agen_shielded(_cont_raw)
                                        await _close_agen_shielded(_cont_resp)
                                    # Successful splice: restore the death's 502 to 200 (DEFECT
                                    # B2) so the finally-log and the 4xx terminal-frame guard
                                    # below report the truth. A failed splice keeps 502 truthfully.
                                    _cont_commit(_cont_chunks, _cont_bytes)
                            except Exception as _ce:
                                print(f"[AntiStop] continuation failed (fail-open): {_ce}", flush=True)

                    obuffer = ""
                    _q: asyncio.Queue = asyncio.Queue()
                    _SENTINEL = object()
                    _drain_err = None

                    async def _drain_openai_source():
                        nonlocal _drain_err
                        _chain_gen = _openai_source_chain()
                        try:
                            async for _c in _chain_gen:
                                await _q.put(_c)
                        except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded) as _cf:
                            _drain_err = _cf
                        except (_RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE) as _rs:
                            # F3 (2026-11-21): a classifier refusal is a prompt-surface
                            # event, not leaf death. Store it (never `raise`): this is a
                            # detached task, so a raised sentinel would die here instead
                            # of reaching the consumer. `_drain_err` is re-raised by the
                            # consumer below AFTER the final queue chunk is drained.
                            _drain_err = _rs
                        except Exception as _de:
                            _drain_err = _de
                        finally:
                            await _close_agen_shielded(_chain_gen)
                            await _q.put(_SENTINEL)

                    _drain_task = asyncio.ensure_future(_drain_openai_source())
                    # BUG A (2026-09-27): MintRouter streams content then holds the
                    # TCP socket open without [DONE]/EOF. Without a bound, the
                    # keepalive below yields forever (upstream never closes ->
                    # _drain_openai_source never finishes -> _q never sees the
                    # _SENTINEL) and the response never completes, wedging the
                    # IDE's per-conversation lock. Track the monotonic time of the
                    # LAST real upstream chunk and end the stream when no bytes
                    # have arrived for GEMINI_EGRESS_MAX_IDLE. Reset ONLY on a real
                    # ochunk — never on a keepalive tick — so a healthy
                    # long-thinking stream (gaps <~180s, every chunk resets) never
                    # trips it. On expiry we break (not raise) so the existing
                    # terminal / zero-token / combo-fallback handling below runs and
                    # the response closes cleanly. See GEMINI_EGRESS_MAX_IDLE for
                    # the ceiling rationale vs the BODY_STALL doctrine.
                    # Split-multibyte fix (2026-10-21) - the turn-2 codex halt.
                    # Evidence: "[CodexDrain] render exception swallowed:
                    # UnicodeDecodeError: 0xe2 in position 2862: unexpected end of
                    # data" immediately followed by "0x80 in position 0: invalid
                    # start byte" - a 3-byte U+2014 em dash split across two
                    # chunks. `ochunk.decode("utf-8")` raised, the except at the
                    # render site swallowed it, and BOTH chunks were dropped: the
                    # text deltas, the tool-call frames and the usage frame went
                    # with them. The stream then finished 200 with zero renderable
                    # output, the zero-output gate benched the leaf, and the
                    # never-stop retry re-requested the same long multi-byte-heavy
                    # synthesis - so every retry failed identically and the IDE
                    # hung. The incremental decoder holds the incomplete tail and
                    # emits it when the continuation byte arrives.
                    _utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    _last_upstream_data = time.monotonic()
                    _kiro_pre_idle_s = _kiro_pre_content_idle_seconds(
                        config, provider_name, target_model,
                        prompt_chars=_estimate_payload_prompt_chars(upstream_payload),
                    )
                    _eof_sentinel_seen = False
                    try:
                        while True:
                            try:
                                ochunk = await asyncio.wait_for(
                                    _q.get(), timeout=GEMINI_EGRESS_KEEPALIVE_INTERVAL
                                )
                            except asyncio.TimeoutError:
                                if await _client_disconnected():
                                    if _should_mark_client_disconnected(stats):
                                        stats["error"] = stats["error"] or "client_disconnected"
                                        stats["status"] = 499
                                    break
                                # BUG A: cap a wedged relay. A keepalive tick is NOT
                                # upstream data — do not reset the timer here. Only
                                # a real ochunk (below) resets it.
                                _idle = time.monotonic() - _last_upstream_data
                                _in_pre_content_window = (
                                    _kiro_pre_idle_s > 0.0
                                    and not _emit.emitted
                                    and _buffered_thought_chars == 0
                                    and not _precommit_vis_buf
                                    and not _delivered_body_or_tool
                                )
                                _effective_max_idle = (
                                    min(GEMINI_EGRESS_MAX_IDLE, _kiro_pre_idle_s)
                                    if _in_pre_content_window
                                    else GEMINI_EGRESS_MAX_IDLE
                                )
                                if _idle > _effective_max_idle:
                                    print(
                                        f"[GeminiEgress] upstream idle {_idle:.0f}s > "
                                        f"{_effective_max_idle}s - ending wedged stream "
                                        f"(provider={provider_name} model={target_model})",
                                        flush=True,
                                    )
                                    stats["error"] = stats.get("error") or "upstream_idle_timeout"
                                    # 2026-10-02 terminal-frame fix: the break
                                    # alone left stats["status"] at 200, so the
                                    # post-drain error branch (below) never fired
                                    # and the stream ended in a bare `data:
                                    # [DONE]` with status 200 — the IDE parser
                                    # requires a terminal error frame for any
                                    # non-success termination and hangs waiting
                                    # for one. That is the reported freeze. Set
                                    # the status HERE so the error+504 routing
                                    # runs after the loop.
                                    stats["status"] = 504
                                    break
                                for _f9_out in _f9_take_held_if_expired():
                                    yield _f9_out
                                yield b": keepalive\n\n"
                                continue
                            if ochunk is _SENTINEL:
                                if stats.get("error") is None and (
                                    stats.get("out", 0) > 0
                                    or bool(_detector.partial_text)
                                    or getattr(_detector, "tool_call_chars", 0) > 0
                                ):
                                    stats["stream_completed"] = True
                                if stats.get("error") is not None or _drain_err is not None:
                                    break
                                _eof_sentinel_seen = True
                                ochunk = b"\ndata: [BSL_EOF_FLUSH]\n\n"
                            # BUG A: real upstream data arrived — reset the idle
                            # timer so a healthy stream with intermittent reasoning
                            # gaps can run as long as it keeps producing bytes.
                            # Pre-content scaffolding/pings do NOT reset Kiro's pre-content cap.
                            if _eof_sentinel_seen:
                                pass
                            elif not (_kiro_pre_idle_s > 0.0 and not _emit.emitted and stats.get("ttft", 0.0) == 0.0 and is_scaffolding_only(ochunk)):
                                _last_upstream_data = time.monotonic()
                            else:
                                _idle_gping = time.monotonic() - _last_upstream_data
                                _eff_gping = min(GEMINI_EGRESS_MAX_IDLE, _kiro_pre_idle_s)
                                if _idle_gping > _eff_gping:
                                    print(
                                        f"[GeminiEgress] pre-content ping-only idle {_idle_gping:.0f}s > "
                                        f"{_eff_gping}s - ending wedged stream "
                                        f"(provider={provider_name} model={target_model})",
                                        flush=True,
                                    )
                                    stats["error"] = stats.get("error") or "upstream_idle_timeout"
                                    stats["status"] = 504
                                    break
                            try:
                                obuffer += _utf8_dec.decode(ochunk, final=_eof_sentinel_seen)
                                olines = obuffer.split("\n")
                                obuffer = olines.pop()
                                for line in olines:
                                    stripped = line.strip()
                                    if stripped in ("data: [DONE]", "data: [BSL_EOF_FLUSH]"):
                                        if stripped == "data: [DONE]":
                                            stats["stream_completed"] = True
                                        from app.compat.adapters.gemini import flush_openai_to_gemini_eof as _flush_g_eof
                                        g = _flush_g_eof(state)
                                        if g is None:
                                            continue
                                    elif not stripped.startswith("data: "):
                                        continue
                                    else:
                                        try:
                                            openai_chunk = json.loads(stripped[6:])
                                        except json.JSONDecodeError:
                                            continue
                                        _mark_stream_completed_if_terminal(stats, openai_chunk)
                                        g = openai_chunk_to_gemini(openai_chunk, state)
                                    if g is not None:
                                        from app.compat.adapters.gemini import (
                                            sse_data as _g_sse_data,
                                            SSE_DONE as _G_SSE_DONE_INL,
                                            terminal_error_frame as _g_term_inl,
                                            gemini_frame_has_content as _gemini_frame_has_content,
                                            gemini_frame_is_thought_only as _gemini_frame_is_thought_only,
                                            gemini_frame_has_body_or_tool_content as _gemini_frame_has_body_or_tool_content,
                                            BSL_NO_OUTPUT_NOTICE as _BSL_NO_OUTPUT_NOTICE_CONST,
                                        )
                                        _frame = g if "response" in g else {"response": g}
                                        _payload = _g_sse_data(_frame)
                                        _inner_resp = _frame.get("response", _frame) if isinstance(_frame, dict) else {}
                                        _cands_list = (_inner_resp.get("candidates") or []) if isinstance(_inner_resp, dict) else []
                                        _parts_all = [
                                            _p
                                            for _c in _cands_list
                                            if isinstance(_c, dict)
                                            for _p in ((_c.get("content") or {}).get("parts") or [])
                                            if isinstance(_p, dict)
                                        ]
                                        _thought_chars_in_frame = sum(
                                            len(_p.get("text") or "")
                                            for _p in _parts_all
                                            if _p.get("thought") is True and isinstance(_p.get("text"), str)
                                        )
                                        if _thought_chars_in_frame > 0:
                                            _buffered_thought_chars += _thought_chars_in_frame
                                        _frame_finish_reason = next(
                                            (_c.get("finishReason") for _c in _cands_list if isinstance(_c, dict) and _c.get("finishReason")),
                                            None,
                                        )
                                        _is_thought_only = _gemini_frame_is_thought_only(_frame)
                                        _is_body_content = _gemini_frame_has_body_or_tool_content(_frame)
                                        _has_tool_or_media = any(
                                            bool(_p.get("functionCall") or _p.get("inlineData") or _p.get("fileData"))
                                            for _p in _parts_all
                                        )
                                        _frame_vis_text = "".join(
                                            _p.get("text")
                                            for _p in _parts_all
                                            if _p.get("thought") is not True
                                            and isinstance(_p.get("text"), str)
                                            and _p.get("text") != _BSL_NO_OUTPUT_NOTICE_CONST
                                        )
                                        if _frame_vis_text:
                                            _delivered_vis_chars += len(_frame_vis_text)

                                        # FEL v7.0 pre-commit content_filter / refusal recovery on SAME model (zero leaf benching).
                                        if not emitted_model_data and state.get("sawContentFilter"):
                                            _ok_gr, _cln_gr, _cst_gr = _try_build_fel_v7_same_model_retry(
                                                body, _retry_state, config, request,
                                                provider_name=provider_name, target_model=target_model,
                                                vis_text=_precommit_vis_text_acc or _frame_vis_text,
                                            )
                                            if _ok_gr and _cln_gr is not None:
                                                _refusal_retry_triggered = True
                                                raise _RefusalSameModelRetryNeeded(_cln_gr, "gemini_content_filter", _cst_gr)
                                            # Terminal hard-harm or Pass-2 still refused: flush buffered text or honest notice (never 502-crash or bench!).
                                            if _precommit_vis_buf or _frame_vis_text:
                                                for _vis_held in _precommit_vis_buf:
                                                    emitted_model_data = True
                                                    _emit.mark_emitted(_vis_held)
                                                    yield _vis_held
                                                _precommit_vis_buf.clear()
                                                if _frame_vis_text:
                                                    emitted_model_data = True
                                                    _emit.mark_emitted(_payload)
                                                    yield _payload
                                                yield _G_SSE_DONE_INL
                                                return
                                            stats["status"] = 200
                                            stats["error"] = None
                                            _cf_notice = {
                                                "response": {
                                                    "candidates": [{"content": {"role": "model", "parts": [{"text": "[Safety filter declined this output.]"}]}, "finishReason": "STOP"}],
                                                    "modelVersion": state.get("modelVersion") or target_model or "bsl-routed",
                                                }
                                            }
                                            yield _g_sse_data(_cf_notice)
                                            yield _G_SSE_DONE_INL
                                            return

                                        if not emitted_model_data and not _is_body_content:
                                            for _f9_out in _f9_take_held_if_expired():
                                                yield _f9_out
                                            if emitted_model_data:
                                                if _is_thought_only:
                                                    yield _payload
                                                    continue
                                                yield _payload
                                                continue
                                            if _is_thought_only:
                                                if (
                                                    not is_uncensored_abliterated_model(target_model)
                                                    and _thought_buf_bytes + len(_payload) <= GEMINI_THOUGHT_BUFFER_CAP_BYTES
                                                ):
                                                    _thought_buf.append(_payload)
                                                    _thought_buf_bytes += len(_payload)
                                                    continue
                                                # Uncensored/abliterated models (e.g. kimi-k3-abliterated) or cap exceeded:
                                                # flush held thoughts and commit reasoning pane immediately so Lite receives
                                                # live `{thought: true}` frames and extends TTFT instead of 499-aborting.
                                                for _held in _thought_buf:
                                                    yield _held
                                                _thought_buf.clear()
                                                emitted_model_data = True
                                                _emit.mark_emitted(_payload)
                                                yield _payload
                                                continue
                                            # RC-1 Out-of-order finish fix: NEVER yield finishReason or empty-text
                                            # frames ahead of _thought_buf / _precommit_vis_buf!
                                            _has_empty_text_part = any(
                                                isinstance(_p.get("text"), str) and _p.get("text") == ""
                                                for _p in _parts_all
                                            )
                                            if _thought_buf or _precommit_vis_buf or _frame_finish_reason or _has_empty_text_part:
                                                _deferred_empty_finish_frames.append(_payload)
                                                continue
                                            _deferred_scaffolding_frames.append(_payload)
                                            continue

                                        if emitted_model_data and not _is_body_content:
                                            if _is_thought_only:
                                                yield _payload
                                                continue
                                            if not _delivered_body_or_tool:
                                                # Thought buffer cap exceeded earlier without any body/tool content yet:
                                                # hold empty finish frames so language_server never sees thought-only + {"text": ""}.
                                                _deferred_empty_finish_frames.append(_payload)
                                                continue
                                            yield _payload
                                            continue

                                        # _is_body_content is True here.
                                        if not emitted_model_data:
                                            if not _has_tool_or_media and not is_uncensored_abliterated_model(target_model):
                                                _precommit_vis_text_acc += _frame_vis_text
                                                _g_is_ref, _g_ref_rsn = detect_upstream_refusal(
                                                    _precommit_vis_text_acc,
                                                    finish_reason=str(_frame_finish_reason) if _frame_finish_reason else None,
                                                )
                                                if _g_is_ref:
                                                    _ok_gr, _cln_gr, _cst_gr = _try_build_fel_v7_same_model_retry(
                                                        body, _retry_state, config, request,
                                                        provider_name=provider_name, target_model=target_model,
                                                        vis_text=_precommit_vis_text_acc,
                                                    )
                                                    if _ok_gr and _cln_gr is not None:
                                                        _refusal_retry_triggered = True
                                                        raise _RefusalSameModelRetryNeeded(_cln_gr, _g_ref_rsn, _cst_gr)
                                                else:
                                                    _g_hold_more = should_hold_precommit_body(
                                                        _precommit_vis_text_acc,
                                                        char_window=PRECOMMIT_REFUSAL_CHAR_WINDOW,
                                                        post_banner_min_chars=PRECOMMIT_POST_BANNER_MIN_CLEAN_CHARS,
                                                    )
                                                    if _g_hold_more:
                                                        _precommit_vis_buf.append(_payload)
                                                        # F9 + M257: start `_precommit_banner_since` on the first frame,
                                                        # and `_precommit_hold_since` ONLY once post-banner body prose arrives.
                                                        if _precommit_banner_since is None and _precommit_vis_text_acc.strip():
                                                            _precommit_banner_since = time.monotonic()
                                                        if _precommit_hold_since is None and extract_post_banner_body(_precommit_vis_text_acc):
                                                            _precommit_hold_since = time.monotonic()
                                                        continue
                                            # Commit transcript in exact chronological order:
                                            # 1) buffered thoughts, 2) pre-body scaffolding, 3) pre-commit visible text, 4) current frame.
                                            if _thought_buf:
                                                for _held in _thought_buf:
                                                    yield _held
                                                _thought_buf.clear()
                                            if _deferred_scaffolding_frames:
                                                for _scaf in _deferred_scaffolding_frames:
                                                    yield _scaf
                                                _deferred_scaffolding_frames.clear()
                                            if _precommit_vis_buf:
                                                for _vis_held in _precommit_vis_buf:
                                                    emitted_model_data = True
                                                    _emit.mark_emitted(_vis_held)
                                                    yield _vis_held
                                                _precommit_vis_buf.clear()
                                                _precommit_hold_since = None
                                                _precommit_banner_since = None
                                            if _gemini_frame_commits_transcript(_frame, _BSL_NO_OUTPUT_NOTICE_CONST) or _is_body_content:
                                                emitted_model_data = True
                                                _emit.mark_emitted(_payload)
                                            _delivered_body_or_tool = True
                                            yield _payload
                                            continue

                                        # Already committed (e.g. after >=160 chars or thought buffer cap):
                                        if _thought_buf:
                                            for _held in _thought_buf:
                                                yield _held
                                            _thought_buf.clear()
                                        if _gemini_frame_commits_transcript(_frame, _BSL_NO_OUTPUT_NOTICE_CONST) or _is_body_content:
                                            emitted_model_data = True
                                            _emit.mark_emitted(_payload)
                                        _delivered_body_or_tool = True
                                        yield _payload
                            except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded, _RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                                raise
                            except Exception as _render_err:
                                print(f"[CodexDrain] render exception swallowed: {type(_render_err).__name__}: {_render_err}", flush=True)
                            if _eof_sentinel_seen:
                                break
                    finally:
                        if await _bounded_drain_cleanup(
                            _drain_task, openai_source, resp,
                            force_close_resp=(stats.get("error") in ("upstream_idle_timeout", "client_disconnected")),
                        ):
                            resp = None

                    # leaf so the NEXT request starts on the fallback combo entry.
                    if stats.get("error") in ("ttft_stall", "stream_stall", "upstream_idle_timeout"):
                        stats["status"] = 504
                        # UNIVERSAL ANTI-FREEZE (2026-08-02): Distinguish between
                        # pre-content and post-content stalls:
                        # - PRE-CONTENT (emitted_model_data=False): IDE is still
                        #   waiting for first byte. Safe to combo-fallback and
                        #   retry with next model in chain.
                        # - POST-CONTENT (emitted_model_data=True): IDE is parsing
                        #   partial stream. Cannot splice a different model mid-stream
                        #   (wedges the IDE parser). Must fail-fast with error+DONE.
                        # Uses the shared guard rather than emitted_model_data so
                        # the refusal is COUNTED and LOGGED. The two are kept in
                        # sync (both set at the client-facing yield); the guard is
                        # the one that reports.
                        if _emit.may_fallback(stats.get("error") or "gemini_pre_content_stall"):
                            # PRE-CONTENT: Try combo fallback before giving up
                            _pre_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                            if active_chain and _pre_next_idx < len(active_chain):
                                _pre_retry_state = _propagate_retry_state(
                                    _retry_state,
                                    {
                                        "chain": active_chain,
                                        "idx": _pre_next_idx,
                                        "cache_bp": _cache_breakpoints,
                                        "original_model": original_model,
                                        "deadline": _chain_deadline,
                                    },
                                )
                                print(
                                    f"[Combo Fallback] '{model}' Gemini pre-content stall for "
                                    f"{target_model}/{provider_name} — advancing to entry {_pre_next_idx}",
                                    flush=True,
                                )
                                if _chain_budget_remaining() <= 0:
                                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_pre_next_idx}, refusing further fallback", flush=True)
                                    # NEVER-STOP RETRY (2026-08-31): budget dead —
                                    # wrap to a fresh pass instead of terminal frame.
                                    _raise_combo_wrap(
                                        model, config, request, _retry_state, active_chain,
                                        original_model, _cache_breakpoints, 504,
                                        stats.get("error") or "stream_stall",
                                        reason="gemini_stall_budget_exhausted",
                                    )
                                else:
                                    raise _ComboFallbackNeeded(504, stats.get("error") or "stream_stall", _pre_retry_state)
                            else:
                                # NEVER-STOP RETRY (2026-08-31): chain exhausted
                                # pre-content — wrap to pass 2+ instead of the
                                # terminal stall frame below.
                                _raise_combo_wrap(
                                    model, config, request, _retry_state, active_chain,
                                    original_model, _cache_breakpoints, 504,
                                    stats.get("error") or "stream_stall",
                                    reason="gemini_stall_chain_exhausted",
                                )
                        # POST-CONTENT or no fallback available: bench the dead leaf
                        # so the combo's next request skips it.
                        try:
                            import app.error_prevention as _ep_stall
                            _ep_stall.record_outcome(
                                config, provider_name, target_model, 504,
                                stats.get("error") or "stream_stall", out_tokens=0,
                            )
                        except Exception as _bench_err:
                            print(f"[ErrorPrevention] stall bench failed (non-blocking): {_bench_err}", flush=True)
                        from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                        # FREEZE FIX (2026-08-07): SOLE terminal contract. No
                        # preceding bare {"error":...} frame — it poisons the
                        # Gemini parser (see terminal_error_frame docstring).
                        yield _g_sse_data(_g_term(504, stats.get("error") or "stream_stall", target_model))
                        yield _G_SSE_DONE
                        return
                    # USAGE BACKFILL (2026-09-27, BUG B): aggregator relays
                    # (MintRouter is the observed case) stream content frames but
                    # drop the terminal usage object, leaving In:0/Out:0 for a
                    # HEALTHY stream on the Gemini path (the inline usage reader
                    # in _raw_ok never sees a frame to populate stats). The
                    # zero-output guard below then mis-fires as a dead leaf and
                    # benches/blocks a working provider. Mirror the OpenAI _pump
                    # site (~L9668): estimate tokens from the delivered text so the
                    # log tells the truth. The helper returns early if a real usage
                    # frame already populated stats (never overrides) and never masks
                    # a genuine dead leaf (empty partial_text). Must run BEFORE the
                    # out==0 guard reads stats["out"]. Fail-open by construction.
                    _backfill_missing_usage(
                        stats, internal_request.messages, _detector.partial_text,
                        provider_name=provider_name, target_model=target_model,
                        delivered_chars=(
                            getattr(_detector, "tool_call_chars", 0)
                            + (_buffered_thought_chars + _delivered_vis_chars if not _detector.partial_text else 0)
                        ),
                    )
                    if _drain_err is not None:
                        if isinstance(_drain_err, _ComboFallbackNeeded):
                            # If bytes have reached the client, do NOT raise and
                            # cascade into combo-advance. Fall through to emit the
                            # terminal error+DONE frame that follows this block.
                            if emitted_model_data:
                                stats["status"] = _drain_err.args[0] if _drain_err.args else 502
                                stats["error"] = str(_drain_err) or type(_drain_err).__name__
                            else:
                                raise _drain_err
                        if isinstance(_drain_err, _DeadlineRetryNeeded):
                            # Pre-emission same-leaf ladder retry — bubble to guarded.
                            if not emitted_model_data and not _emit.emitted:
                                raise _drain_err
                            stats["status"] = 504
                            stats["error"] = getattr(_drain_err, "err", None) or str(_drain_err)
                        if isinstance(_drain_err, (_RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE, _ComboWrapRestart)):
                            # F3 (2026-11-21): a classifier refusal (or pass-boundary wrap)
                            # is a routing sentinel, not leaf death. Always bubble it to
                            # `gemini_egress_stream_guarded`.
                            raise _drain_err
                        if isinstance(_drain_err, UPSTREAM_TRANSPORT_ERRORS):
                            stats["status"] = 502 if isinstance(_drain_err, httpx.TransportError) else 504
                            stats["error"] = str(_drain_err) or type(_drain_err).__name__
                            if not emitted_model_data:
                                _raise_gemini_combo_fallback(stats["status"], stats["error"], _emit)
                        # FREEZE FIX (2026-07-22): Same as above — do NOT raise _drain_err
                        # after data has been yielded. Emit error frame + [DONE] and return.
                        from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                        # FREEZE FIX (2026-08-07): SOLE terminal contract; no
                        # bare {"error":...} prefix (poisons Gemini parser).
                        _drain_sc = stats.get("status")
                        if not isinstance(_drain_sc, int) or _drain_sc < 400:
                            _drain_sc = 502
                        stats["status"] = _drain_sc
                        yield _g_sse_data(_g_term(_drain_sc, str(_drain_err) or "upstream drain error", target_model))
                        yield _G_SSE_DONE
                        return
                    if stats.get("status") == 499:
                        # FREEZE FIX 2026-07-25: emit [DONE] before return so the
                        # Gemini SSE client (Antigravity IDE) unblocks. Without this,
                        # the client waits forever for stream end -> freeze.
                        try:
                            from app.compat.adapters.gemini import SSE_DONE as _G_SSE_DONE_499
                            yield _G_SSE_DONE_499
                        except Exception:
                            pass
                        return
                    if (
                        stats.get("error")
                        and isinstance(stats.get("status"), int)
                        and 400 <= stats["status"]
                        and stats["status"] != 499
                    ):
                        from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                        yield _g_sse_data(_g_term(stats["status"], str(stats["error"]), target_model))
                        yield _G_SSE_DONE
                        return

                    # FEL v7.0: final pre-commit refusal / content_filter check for buffered output (zero leaf benching).
                    if _is_anthropic_fmt:
                        _gem_cf = bool(
                            state.get("sawContentFilter")
                            or (_normalizer is not None and _normalizer.last_finish_reason == "content_filter")
                        )
                        if (
                            _gem_cf
                            and not emitted_model_data
                            and _chain_budget_remaining() > 0
                        ):
                            _kwaf_gm_st = _try_build_kiro_auto_waf_retry_state(
                                provider_name=provider_name,
                                target_model=target_model,
                                config=config,
                                retry_state=_retry_state,
                                active_chain=active_chain,
                                combo_thinking_override=combo_thinking_override,
                                cache_bp=_cache_breakpoints,
                                original_model=original_model,
                                chain_deadline=_chain_deadline,
                                was_kiro_before=_was_kiro_before_dispatch,
                                skip_kiro_guard=_skip_kiro_guard,
                                stop_reason="content_filter",
                                message_id=(_normalizer.upstream_message_id if _normalizer is not None else ""),
                                saw_signature_delta=bool(_normalizer is not None and _normalizer.saw_signature_delta),
                                signature_len=(_normalizer.signature_chars if _normalizer is not None else 0),
                            )
                            if _kwaf_gm_st is not None:
                                raise _ComboFallbackNeeded(400, "kiro_auto_waf_retry", _kwaf_gm_st, skip_mark_failed=True)
                        if _normalizer is not None:
                            observe_upstream_backend_signal(
                                provider_name,
                                target_model,
                                message_id=_normalizer.upstream_message_id,
                                saw_signature_delta=_normalizer.saw_signature_delta,
                                signature_len=_normalizer.signature_chars,
                                stop_reason=("content_filter" if _gem_cf else _normalizer.last_finish_reason),
                                was_sanitized=_was_kiro_before_dispatch,
                            )
                    if not emitted_model_data:
                        _g_eof_ref, _g_eof_rsn = detect_upstream_refusal(
                            _precommit_vis_text_acc,
                            finish_reason="content_filter" if state.get("sawContentFilter") else None,
                        )
                        if _g_eof_ref:
                            _ok_gr, _cln_gr, _cst_gr = _try_build_fel_v7_same_model_retry(
                                body, _retry_state, config, request,
                                provider_name=provider_name, target_model=target_model,
                                vis_text=_precommit_vis_text_acc,
                            )
                            if _ok_gr and _cln_gr is not None:
                                _refusal_retry_triggered = True
                                raise _RefusalSameModelRetryNeeded(_cln_gr, _g_eof_rsn, _cst_gr)
                            if not _precommit_vis_buf:
                                from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE
                                _cf_eof_notice = {
                                    "response": {
                                        "candidates": [{"content": {"role": "model", "parts": [{"text": "[Safety filter declined this output.]"}]}, "finishReason": "STOP"}],
                                        "modelVersion": state.get("modelVersion") or target_model or "bsl-routed",
                                    }
                                }
                                yield _g_sse_data(_cf_eof_notice)
                                stats["stream_completed"] = True
                                yield _G_SSE_DONE
                                return

                    # Legitimate short (<160 char) non-refusal visible response held in _precommit_vis_buf.
                    if not emitted_model_data and _precommit_vis_buf:
                        _delivered_body_or_tool = True

                    # RC-1: End-of-Stream Thought-Only / Dropped-Tool / Zero-Body Recovery.
                    # stats["out"] may be > 0 when reasoning_tokens > 0 even though _delivered_body_or_tool is False!
                    if stats.get("status") == 200 and not _delivered_body_or_tool:
                        from app.compat.adapters.gemini import (
                            sse_data as _g_sse_data,
                            SSE_DONE as _G_SSE_DONE,
                            BSL_NO_OUTPUT_NOTICE as _BSL_NO_OUTPUT_NOTICE_CONST,
                        )
                        if not emitted_model_data:
                            # Hybrid 1-Shot Same-Model Continuation -> Combo Failover:
                            # When a leaf produced substantial reasoning (>= 400 chars) without content_filter
                            # and cut off before emitting its tool call / visible body, try 1 bounded continuation
                            # on the SAME leaf before benching it or advancing the combo chain.
                            _already_continued = bool(isinstance(_retry_state, dict) and _retry_state.get("same_leaf_continued"))
                            if (
                                _buffered_thought_chars >= 400
                                and not state.get("sawContentFilter")
                                and not _already_continued
                                and isinstance(body, dict)
                                and _chain_budget_remaining() > 0
                            ):
                                _acc_thoughts: list = []
                                for _raw_tb in _thought_buf:
                                    try:
                                        _tb_line = _raw_tb.decode("utf-8", "replace") if isinstance(_raw_tb, (bytes, bytearray)) else str(_raw_tb)
                                        for _ln in _tb_line.splitlines():
                                            if _ln.startswith("data: "):
                                                _tb_obj = json.loads(_ln[6:])
                                                _tb_resp = _tb_obj.get("response", _tb_obj) if isinstance(_tb_obj, dict) else {}
                                                for _tc in (_tb_resp.get("candidates") or []):
                                                    for _tp in (((_tc or {}).get("content") or {}).get("parts") or []):
                                                        if isinstance(_tp, dict) and _tp.get("thought") is True and isinstance(_tp.get("text"), str):
                                                            _acc_thoughts.append(_tp["text"])
                                    except Exception:
                                        pass
                                _thought_digest = re.sub(r"\s+", " ", "".join(_acc_thoughts)).strip()[-600:]
                                if _thought_digest:
                                    _orig_clean_body = (
                                        _retry_state.get("clean_body")
                                        if (isinstance(_retry_state, dict) and isinstance(_retry_state.get("clean_body"), dict))
                                        else body
                                    )
                                    _cont_body = dict(_orig_clean_body)
                                    _cont_msgs = list(_orig_clean_body.get("messages") or [])
                                    _cont_msgs.append({
                                        "role": "user",
                                        "content": (
                                            f"[Prior reasoning completed: {_thought_digest} "
                                            "— proceed directly with the concrete tool call or visible response without repeating prior reasoning.]"
                                        ),
                                    })
                                    _cont_body["messages"] = _cont_msgs
                                    if active_chain:
                                        _same_leaf_state = _propagate_retry_state(
                                            _retry_state,
                                            {
                                                "chain": active_chain,
                                                "idx": _retry_state["idx"] if (isinstance(_retry_state, dict) and "idx" in _retry_state) else 0,
                                                "cache_bp": _cache_breakpoints,
                                                "original_model": original_model,
                                                "deadline": _chain_deadline,
                                                "same_leaf_continued": True,
                                                "clean_body": _orig_clean_body,
                                            },
                                        )
                                    else:
                                        _same_leaf_state = _propagate_retry_state(
                                            _retry_state,
                                            {
                                                "original_model": original_model,
                                                "deadline": _chain_deadline,
                                                "same_leaf_continued": True,
                                                "clean_body": _orig_clean_body,
                                            },
                                        )
                                    print(
                                        f"[SameLeafContinuation] '{model}' {provider_name}/{target_model} "
                                        f"emitted {_buffered_thought_chars} thought chars with zero body/tool — running 1-shot continuation",
                                        flush=True,
                                    )
                                    raise _ComboFallbackNeeded(
                                        200,
                                        "same_leaf_thought_continuation",
                                        _same_leaf_state,
                                        continuation_body=_cont_body,
                                        skip_mark_failed=True,
                                        prefixed_frames=list(_thought_buf),
                                        expected_leaf_model=str(target_model or ""),
                                    )
                            try:
                                bench_leaf(
                                    config, provider_name, target_model, 504,
                                    "thought_only_or_zero_body_output", 0,
                                )
                                print(
                                    f"[ZeroBodyOutput] benched {provider_name}/{target_model} "
                                    f"(200 finish, thought_chars={_buffered_thought_chars}, zero body/tool output)",
                                    flush=True,
                                )
                            except Exception as _bench_err:
                                print(f"[ZeroBodyOutput] bench failed (non-blocking): {_bench_err}", flush=True)
                            _raise_gemini_combo_fallback(504, "thought_only_or_zero_body_output", _emit)
                            # Last leaf in chain (fallback returned without raising):
                            # Flush _thought_buf FIRST, discard _deferred_empty_finish_frames (NEVER emit {"text": ""}),
                            # and emit a valid non-empty visible notice frame + [DONE].
                            if _thought_buf:
                                for _held in _thought_buf:
                                    yield _held
                                _thought_buf.clear()
                            _deferred_empty_finish_frames.clear()
                            _deferred_scaffolding_frames.clear()
                            _notice_frame = {
                                "response": {
                                    "candidates": [
                                        {
                                            "content": {
                                                "role": "model",
                                                "parts": [{"text": _BSL_NO_OUTPUT_NOTICE_CONST}],
                                            },
                                            "finishReason": "STOP",
                                        }
                                    ],
                                    "modelVersion": state.get("modelVersion") or target_model or "bsl-routed",
                                    "responseId": state.get("responseId") or f"bslnotice_{int(time.time() * 1000)}",
                                }
                            }
                            yield _g_sse_data(_notice_frame)
                            stats["stream_completed"] = True
                            yield _G_SSE_DONE
                            return
                        else:
                            # emitted_model_data was forced True earlier (e.g. GEMINI_THOUGHT_BUFFER_CAP_BYTES exceeded)
                            # while _delivered_body_or_tool is STILL False: emit visible notice frame so language_server
                            # NEVER receives a turn with only thought:True parts and empty text!
                            if _thought_buf:
                                for _held in _thought_buf:
                                    yield _held
                                _thought_buf.clear()
                            _deferred_empty_finish_frames.clear()
                            _deferred_scaffolding_frames.clear()
                            _notice_frame = {
                                "response": {
                                    "candidates": [
                                        {
                                            "content": {
                                                "role": "model",
                                                "parts": [{"text": _BSL_NO_OUTPUT_NOTICE_CONST}],
                                            },
                                            "finishReason": "STOP",
                                        }
                                    ],
                                    "modelVersion": state.get("modelVersion") or target_model or "bsl-routed",
                                    "responseId": state.get("responseId") or f"bslnotice_{int(time.time() * 1000)}",
                                }
                            }
                            yield _g_sse_data(_notice_frame)
                            stats["stream_completed"] = True
                            yield _G_SSE_DONE
                            return

                    # Healthy stream (_delivered_body_or_tool is True): flush held frames in exact chronological order.
                    if _thought_buf:
                        for _held in _thought_buf:
                            yield _held
                        _thought_buf.clear()
                    if _deferred_scaffolding_frames:
                        for _scaf in _deferred_scaffolding_frames:
                            yield _scaf
                        _deferred_scaffolding_frames.clear()
                    if _precommit_vis_buf:
                        for _vis_held in _precommit_vis_buf:
                            emitted_model_data = True
                            _emit.mark_emitted(_vis_held)
                            yield _vis_held
                        _precommit_vis_buf.clear()
                    if _deferred_empty_finish_frames:
                        for _fin_held in _deferred_empty_finish_frames:
                            yield _fin_held
                        _deferred_empty_finish_frames.clear()
                    from app.compat.adapters.gemini import SSE_DONE as _G_SSE_DONE
                    stats["stream_completed"] = True
                    yield _G_SSE_DONE
                except (GeneratorExit, asyncio.CancelledError):
                    # A real downstream cancellation is never a provider fallback.
                    if _should_mark_client_disconnected(stats):
                        stats["error"] = stats["error"] or "client_disconnected"
                        stats["status"] = 499
                    raise
                except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded):
                    raise
                except (_RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                    _refusal_retry_triggered = True
                    raise
                except UPSTREAM_TRANSPORT_ERRORS as _te:
                    # TRANSPORT FALLBACK FIX (2026-08-17): builtin TimeoutError on
                    # Python < 3.11 escaped the narrow catches above and landed here,
                    # ending the chain with budget left. Route transport death to
                    # the combo-fallback rail like every other recoverable failure.
                    stats["error"] = stats["error"] or (str(_te) or type(_te).__name__)
                    stats["status"] = 502 if isinstance(_te, httpx.TransportError) else 504
                    bench_leaf(config, provider_name, target_model, stats["status"], stats["error"], stats.get("out", 0))
                    _raise_gemini_combo_fallback(stats["status"], stats["error"], _emit)
                    # Fallback refused (post-emission or chain exhausted):
                    # emit the SOLE terminal contract, never re-raise.
                    from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                    yield _g_sse_data(_g_term(stats["status"], stats["error"], target_model))
                    yield _G_SSE_DONE
                    return
                except Exception as e:
                    stats["error"] = stats["error"] or str(e)
                    error_code = stats["status"] if isinstance(stats["status"], int) and stats["status"] >= 400 else 500
                    from app.compat.adapters.gemini import sse_data as _g_sse_data, SSE_DONE as _G_SSE_DONE, terminal_error_frame as _g_term
                    # FREEZE FIX (2026-08-07): SOLE terminal contract; no bare
                    # {"error":...} prefix (poisons Gemini parser -> freeze).
                    yield _g_sse_data(_g_term(error_code, str(e), target_model))
                    yield _G_SSE_DONE
                    # Do NOT re-raise: generator must return cleanly so FastAPI
                    # flushes the error+[DONE] frames before closing the HTTP
                    # response. Re-raising here terminates the generator before
                    # the bytes are flushed → IDE hangs forever (matches 9router
                    # t.end() pattern: emit error frame, close, done).
                    return
                finally:
                    # Bounded resp.aclose() BEFORE releasing _kiro_slot_lock so a wedged
                    # TLS/httpcore teardown never holds the 1-key Kiro slot lock.
                    if resp is not None:
                        await _bounded_drain_cleanup(None, None, resp, force_close_resp=True)
                        resp = None
                    if _kiro_slot_acquired and _kiro_slot_lock is not None:
                        try:
                            _kiro_slot_lock.release()
                        except Exception:
                            pass
                        _kiro_slot_acquired = False
                    # FREEZE FIX: report refused post-emission fallbacks.
                    try:
                        _r = _emit.refusal_log(model=target_model, provider=provider_name)
                        if _r:
                            print(_r, flush=True)
                    except Exception:
                        pass
                    if _refusal_retry_triggered:
                        fel_event(
                            "reprojection_pass1",
                            model=target_model,
                            provider=provider_name,
                            details={"stream": True, "lane": "gemini_egress_stream"},
                        )
                    else:
                        # CLIENT DISCONNECT / GENERATOR-EXIT USAGE BACKFILL (2026-11-20):
                        try:
                            _backfill_missing_usage(
                                stats, internal_request.messages, _detector.partial_text,
                                provider_name=provider_name, target_model=target_model,
                                delivered_chars=(
                                    getattr(_detector, "tool_call_chars", 0)
                                    + (_buffered_thought_chars + _delivered_vis_chars if not _detector.partial_text else 0)
                                ),
                            )
                        except Exception:
                            pass
                        try:
                            obs.log_request(
                                provider=provider_name, model=target_model, status=stats["status"],
                                ttft=stats["ttft"], in_tokens=stats["in"], out_tokens=stats["out"],
                                cached_tokens=stats["cached"], config=config, error_msg=stats["error"],
                                total_time=time.time() - start_time,
                                request_id=request_id, client=client_label, stream=True, upstream_url=_upstream_url,
                                conn_index=_active_conn_index,
                                thinking=thinking_info,
                                cache_write_tokens=stats.get("cache_write", 0),
                                combo=_combo_label,
                            )
                        except Exception as _log_err:
                            print(f"[BSL Router] finally-log failed (non-blocking): {_log_err}", flush=True)

            async def gemini_egress_stream_guarded():
                # Gemini's nested drain/queue structure does not cleanly re-enter
                # the same leaf with a new attempt index, so same-leaf ladder
                # retries are converted to terminal frames here after one raise.
                # Combo fallback still advances via _ComboFallbackNeeded as usual.
                _source = gemini_egress_stream()
                _active_sub_iter = None
                try:
                    async for _c in _source:
                        yield _c
                except _DeadlineRetryNeeded as _dr:
                    # Defensive: never let the sentinel escape to the client.
                    print(
                        f"[Deadline Ladder] '{model}' gemini attempt {_dr.attempt + 1} stalled "
                        f"({stats.get('error') or _dr.err}) — terminal (gemini structure)",
                        flush=True,
                    )
                    try:
                        from app.compat.adapters.gemini import (
                            sse_data as _g_sse_guarded,
                            SSE_DONE as _G_SSE_GUARDED,
                            terminal_error_frame as _g_term_guarded,
                        )
                        yield _g_sse_guarded(_g_term_guarded(
                            504,
                            stats.get("error") or _dr.err or "deadline_stall",
                            target_model,
                        ))
                        yield _G_SSE_GUARDED
                    except Exception:
                        pass
                    return
                except _RefusalSameModelRetryNeeded as _rr_gem:
                    stats["ttft"] = 0.0
                    stats["out"] = 0
                    stats["error"] = None
                    _active_sub_iter = _dispatch_fel_v7_same_model_stream(
                        _rr_gem,
                        client_wants_anthropic=client_wants_anthropic,
                        client_wants_gemini=client_wants_gemini,
                        retry_state=_retry_state,
                        target_model=target_model,
                        provider_name=provider_name,
                        combo_thinking_override=combo_thinking_override,
                        cache_bp=_cache_breakpoints,
                        original_model=original_model,
                        chain_deadline=_chain_deadline,
                        request=request,
                    )
                    async for _fc in _active_sub_iter:
                        yield _fc
                    return
                except _TerminalClassifierRefusalSSE as _tcr_gem:
                    stats["status"] = 200
                    stats["error"] = None
                    for _tf in _emit_terminal_classifier_refusal_sse(
                        _tcr_gem,
                        client_wants_anthropic=False,
                        client_wants_gemini=True,
                        target_model=target_model,
                    ):
                        yield _tf
                    return
                except _ComboFallbackNeeded as _cf:
                    _ns_backoff = float(getattr(_cf, "backoff", 0) or 0)
                    _ns_state = _cf.retry_state
                    _skip_mark = bool(getattr(_cf, "skip_mark_failed", False))
                    _prefixed = list(getattr(_cf, "prefixed_frames", None) or [])
                    _expected_leaf_m = str(getattr(_cf, "expected_leaf_model", "") or "")
                    _dispatch_body = (
                        getattr(_cf, "continuation_body", None)
                        or (
                            _ns_state.get("clean_body")
                            if (isinstance(_ns_state, dict) and isinstance(_ns_state.get("clean_body"), dict))
                            else None
                        )
                        or body
                    )
                    if not _ns_backoff:
                        _propagate_retry_state(_retry_state, _ns_state)
                        if not _skip_mark:
                            _mark_conn_failed_for_retry(_ns_state, getattr(_cf, "status_code", 502), getattr(_cf, "err_text", ""))
                    while True:
                        if await _is_request_disconnected(request):
                            print(f"[Combo] client disconnected in gemini_egress_stream_guarded — aborting retry", flush=True)
                            return
                        if _ns_backoff:
                            # NEVER-STOP wrap: sleep the pass backoff while polling
                            # client disconnect so cancelled requests abort immediately.
                            if await _sleep_or_disconnect(_ns_backoff, request):
                                print(f"[Combo] client disconnected during gemini_egress backoff — aborting", flush=True)
                                return
                        try:
                            _fallback = await _hook("_process_chat_completion", _process_chat_completion)(
                                _dispatch_body, client_wants_anthropic, client_wants_gemini,
                                _retry_state=_ns_state,
                                request=request,
                                _stream_guard=False,
                            )
                            if hasattr(_fallback, "body_iterator"):
                                _ns_iter = _fallback.body_iterator
                            elif hasattr(_fallback, "__aiter__"):
                                _ns_iter = _fallback
                            elif getattr(_fallback, "status_code", None) == 499:
                                return
                            else:
                                # TYPEERROR FIX (2026-08-24): the nested call can return a
                                # plain Response (e.g. JSONResponse on the non-stream error
                                # path). 'async for' over it raised TypeError -> afz_guard
                                # caught it -> terminal 502 -> force-stop. Serialize its
                                # JSON body as the SOLE terminal Gemini error frame.
                                try:
                                    _fb_bytes = _fallback.body if isinstance(getattr(_fallback, "body", None), (bytes, bytearray)) else str(getattr(_fallback, "body", "")).encode("utf-8", "replace")
                                    from app.compat.adapters.gemini import sse_data as _g_sse_fb, SSE_DONE as _G_SSE_FB, terminal_error_frame as _g_term_fb
                                    _fb_status = getattr(_fallback, "status_code", 502) or 502
                                    yield _g_sse_fb(_g_term_fb(_fb_status, _fb_bytes.decode("utf-8", "replace")[:500] or "fallback_failed", target_model))
                                    yield _G_SSE_FB
                                except Exception as _fb_err:
                                    print(f"[Combo Fallback] nested-response serialization failed: {_fb_err}", flush=True)
                                    from app.compat.adapters.gemini import sse_data as _g_sse_fb2, SSE_DONE as _G_SSE_FB2, terminal_error_frame as _g_term_fb2
                                    yield _g_sse_fb2(_g_term_fb2(502, "fallback_failed", target_model))
                                    yield _G_SSE_FB2
                                return
                            _checked_prefix = not bool(_prefixed)
                            _active_sub_iter = _ns_iter
                            async for _fc in _ns_iter:
                                if not _checked_prefix:
                                    _fc_txt = _fc.decode("utf-8", "replace") if isinstance(_fc, (bytes, bytearray)) else str(_fc)
                                    if "data: " in _fc_txt and "data: [DONE]" not in _fc_txt:
                                        _checked_prefix = True
                                        try:
                                            for _fln in _fc_txt.splitlines():
                                                if _fln.startswith("data: "):
                                                    _fobj = json.loads(_fln[6:])
                                                    _fresp = _fobj.get("response", _fobj) if isinstance(_fobj, dict) else {}
                                                    _fmv = str(_fresp.get("modelVersion") or "")
                                                    if not _expected_leaf_m or _fmv == _expected_leaf_m:
                                                        for _pf in _prefixed:
                                                            yield _pf
                                                    break
                                        except Exception:
                                            pass
                                yield _fc
                            return
                        except _ComboWrapRestart as _ns_wrap:
                            await _close_agen_shielded(_active_sub_iter)
                            _active_sub_iter = None
                            if _retry_state is None:
                                _ns_backoff = float(getattr(_ns_wrap, "backoff", 0) or 0)
                                _ns_state = _ns_wrap.retry_state
                                _prefixed = []
                                _dispatch_body = (
                                    _ns_state.get("clean_body")
                                    if (isinstance(_ns_state, dict) and isinstance(_ns_state.get("clean_body"), dict))
                                    else body
                                )
                                continue
                            raise
                except (GeneratorExit, asyncio.CancelledError):
                    raise
                except Exception:
                    try:
                        obs.log_request(
                            provider=provider_name, model=target_model,
                            status=stats["status"], ttft=stats["ttft"],
                            in_tokens=stats["in"], out_tokens=stats["out"],
                            cached_tokens=stats["cached"], config=config,
                            error_msg=stats["error"] or "stream_interrupted",
                            total_time=time.time() - start_time,
                            request_id=request_id, client=client_label, stream=True,
                            upstream_url=_upstream_url, conn_index=_active_conn_index,
                            thinking=thinking_info,
                            cache_write_tokens=stats.get("cache_write", 0),
                            combo=_combo_label,
                        )
                    except Exception:
                        pass
                    # ANTI-FREEZE (2026-08-01): bench mid-stream exception leaf.
                    bench_leaf(config, provider_name, target_model, stats.get("status", 502), stats.get("error") or "stream_interrupted", stats.get("out", 0))
                    # Emit terminal error + [DONE] then RETURN (not raise).
                    # Re-raising here kills the generator before FastAPI flushes
                    # the bytes → IDE waits forever for [DONE] → freeze.
                    # 9router equivalent: t.end(error_frame) — synchronous close.
                    try:
                        # BUG J / FREEZE FIX (2026-08-04): this previously emitted a
                        # bare {"error": ...} object plus data: [DONE]. Per the
                        # adapter's own contract (see terminal_error_frame in
                        # app/compat/adapters/gemini.py) NEITHER can end a Gemini
                        # stream: the object carries no `candidates`, and [DONE] is
                        # an OpenAI sentinel the Gemini parser discards. So the IDE
                        # sat waiting on a closed connection - the freeze. The
                        # terminal frame below carries a finishReason, which is what
                        # the parser actually terminates on. SSE_DONE is kept after
                        # it: harmless, and preserves OpenAI-shaped consumers.
                        from app.compat.adapters.gemini import (
                            sse_data as _g_sse_guarded,
                            SSE_DONE as _G_SSE_GUARDED,
                            terminal_error_frame as _g_term_guarded,
                        )
                        # F5b (2026-11-21): `stats.get("status") or 502` is a
                        # truthiness trap — a still-healthy 200 is truthy, so a
                        # mid-stream exception rendered the literal frame
                        # `upstream error 200: anext(): asynchronous generator is
                        # already running`. A terminal ERROR frame must never
                        # carry a success code; clamp anything below 400 to 502.
                        _g_term_sc = stats.get("status")
                        if not isinstance(_g_term_sc, int) or _g_term_sc < 400:
                            _g_term_sc = 502
                        yield _g_sse_guarded(_g_term_guarded(
                            _g_term_sc,
                            stats.get("error") or "stream_interrupted",
                            target_model,
                        ))
                        yield _G_SSE_GUARDED
                    except Exception:
                        pass
                    return
                finally:
                    await _close_agen_shielded(_active_sub_iter)
                    await _close_agen_shielded(_source)

            _afz_sid = next_stream_id()
            # FREEZE FIX (2026-08-04): protocol="gemini" makes the hard-deadline
            # force-close emit a finishReason-bearing frame. The previous
            # _g_err_frame below was Gemini-FLAVOURED but still had no
            # `candidates`, so the IDE could not treat it as a stream end and
            # froze when the deadline fired. Both branches now pass protocol.
            # deadline_s=0: outer wall-clock is disabled so the inner ladder owns recovery.
            try:
                from app.compat.adapters.gemini import SSE_DONE as _G_SSE_DEADLINE
                _gem_body = _wrap_client_stream(
                    gemini_egress_stream_guarded(),
                    _afz_sid,
                    done_frame=_G_SSE_DEADLINE,
                    protocol="gemini",
                    deadline_s=0,
                )
            except Exception:
                _gem_body = _wrap_client_stream(
                    gemini_egress_stream_guarded(),
                    _afz_sid,
                    protocol="gemini",
                    deadline_s=0,
                )
            _gem_body = _wrap_egress_stream(
                _fel_stream_with_recovery(_gem_body),
                model=target_model, provider=provider_name, request_id=request_id
            )
            return StreamingResponse(
                _gem_body,
                media_type="text/event-stream",
                headers=gemini_response_headers(stream=True),
            )
        if convert_anthropic_to_openai_egress:
            # Reverse egress: OpenAI client (/v1/chat/completions) but upstream is
            # Anthropic-compatible (GLM/Kimi/MiniMax). Convert Anthropic SSE → OpenAI SSE.
            async def anthropic_to_openai_egress_stream(_attempt: int = 0):
                nonlocal start_time
                resp = None
                buffer = ""
                emitted_model_data = False  # Track if we've sent data to IDE (for pre-content check)
                # FREEZE FIX: emitted_model_data above was only set at the
                # normalizer yield, which sits BELOW the stall check that reads
                # it — so that check could never observe True and the guard was
                # dead code. This state object is marked at every yield, so the
                # invariant actually holds.
                _emit = StreamEmissionState()
                _refusal_retry_triggered = False
                _delivered_terminal_refusal = False
                _kiro_a2o_lock = (
                    _get_kiro_single_key_lock(provider_name, _active_conn_index)
                    if _should_serialize_kiro_single_key(config, provider_name, target_model)
                    else None
                )
                _kiro_a2o_acquired = False
                try:
                    if _kiro_a2o_lock is not None:
                        _a2o_lk_t0 = time.monotonic()
                        _a2o_last_ka = _a2o_lk_t0
                        while True:
                            if await _client_disconnected():
                                if _should_mark_client_disconnected(stats):
                                    stats["error"] = "client_disconnected"
                                    stats["status"] = 499
                                return
                            try:
                                await asyncio.wait_for(_kiro_a2o_lock.acquire(), timeout=0.25)
                                _kiro_a2o_acquired = True
                                _a2o_waited = time.monotonic() - _a2o_lk_t0
                                if _a2o_waited >= 0.5:
                                    start_time = time.time()
                                    print(
                                        f"[KiroSingleFlight] {provider_name}/{target_model}[{_active_conn_index}] "
                                        f"acquired a2o slot after {_a2o_waited:.1f}s queue wait",
                                        flush=True,
                                    )
                                break
                            except asyncio.TimeoutError:
                                _now_a2o_lk = time.monotonic()
                                if (_now_a2o_lk - _a2o_last_ka) >= GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL:
                                    _a2o_last_ka = _now_a2o_lk
                                    yield b": keepalive\n\n"
                    # Use pre-sent probe response if available (combo fallback status-peek)
                    if _probe_resp is not None:
                        resp = _probe_resp
                    else:
                        resp = await _send_stream_with_thinking_fallback()
                    stats["status"] = resp.status_code

                    # Error-first: surface the real upstream error as an OpenAI-shaped
                    # error chunk instead of fabricating a phantom empty success.
                    if resp.status_code != 200:
                        try:
                            raw_err = await asyncio.wait_for(resp.aread(), timeout=5.0)
                        except (asyncio.TimeoutError, TimeoutError):
                            raw_err = b"(error body read timed out)"
                        try:
                            err_text = raw_err.decode("utf-8")
                        except Exception:
                            err_text = str(raw_err)
                        stats["error"] = err_text[:500]
                        _log_upstream_http_error_forensics(
                            resp.status_code, provider_name, target_model,
                            active_conn, _active_conn_index, err_text[:500],
                        )
                        if is_http_or_sse_classifier_refusal(resp.status_code, err_text):
                            if not _emit.emitted and _chain_budget_remaining() > 0 and _emit.may_fallback("consumer_web_content_filter"):
                                _cf_ao_state = _build_consumer_web_content_filter_failover_state(
                                    resp.status_code,
                                    err_text,
                                    body=body,
                                    retry_state=_retry_state,
                                    active_chain=active_chain,
                                    config=config,
                                    request=request,
                                    provider_name=provider_name,
                                    target_model=target_model,
                                    combo_thinking_override=combo_thinking_override,
                                    cache_bp=_cache_breakpoints,
                                    original_model=original_model,
                                    chain_deadline=_chain_deadline,
                                )
                                if _cf_ao_state is not None:
                                    raise _ComboFallbackNeeded(resp.status_code, err_text[:500], _cf_ao_state, skip_mark_failed=True)
                            _ok_ao, _cln_ao, _cst_ao = _try_build_fel_v7_same_model_retry(
                                body, _retry_state, config, request,
                                provider_name=provider_name, target_model=target_model, vis_text=err_text,
                            )
                            if _ok_ao and _cln_ao is not None:
                                _refusal_retry_triggered = True
                                raise _RefusalSameModelRetryNeeded(_cln_ao, f"cyber_policy_{resp.status_code}", _cst_ao)
                            for _tf in _emit_terminal_classifier_refusal_sse(
                                _TerminalClassifierRefusalSSE(resp.status_code, f"Upstream error {resp.status_code}: {err_text[:400]}"),
                                client_wants_anthropic=False,
                                client_wants_gemini=False,
                                target_model=target_model,
                            ):
                                yield _tf
                            return
                        bench_leaf(config, provider_name, target_model, resp.status_code, err_text[:500], stats.get("out", 0))
                        # TERMINAL RELAY WALL (2026-09-24): a hard provider wall never
                        # advances the combo chain and never wraps — fall through to
                        # the OpenAI SSE error+[DONE] frame so the 400 surfaces ONCE.
                        # Fail-open: detector fault -> False.
                        _is_wall_ao = _is_terminal_relay_wall(resp.status_code, err_text) or _is_thought_signature_400(resp.status_code, err_text)
                        if _is_wall_ao:
                            print(
                                f"[TerminalWall] '{target_model}/{provider_name}' Anthropic→OpenAI egress "
                                f"{resp.status_code} - terminal relay wall, not advancing, not retrying",
                                flush=True,
                            )
                        # ALL non-200 triggers combo fallback (per user directive).
                        _fb_next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                        if not _is_wall_ao and active_chain and (_fb_next_idx < len(active_chain) or _has_untried_sibling_conns()):
                            _fb_retry_state = _propagate_retry_state(
                                _retry_state,
                                {
                                    "chain": active_chain,
                                    "idx": _fb_next_idx,
                                    "cache_bp": _cache_breakpoints,
                                    "original_model": original_model,
                                    "deadline": _chain_deadline,
                                },
                            )
                            print(
                                f"[Combo Fallback] '{model}' Anthropic→OpenAI egress {resp.status_code} "
                                f"for {target_model}/{provider_name} — advancing to entry {_fb_next_idx}",
                                flush=True,
                            )
                            if _chain_budget_remaining() <= 0:
                                print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_fb_next_idx}, refusing further fallback", flush=True)
                            elif _emit.may_fallback(f"upstream_{resp.status_code}"):
                                raise _ComboFallbackNeeded(resp.status_code, err_text[:500], _fb_retry_state)
                        if not _is_wall_ao and not _emit.emitted:
                            # NEVER-STOP RETRY (2026-08-31): chain exhausted
                            # pre-emission (the user-observed "upstream error
                            # 429" force-stop path) — wrap to pass 2+ instead
                            # of terminal error+[DONE] frames. A terminal relay
                            # wall skips the wrap and falls through to [DONE].
                            _raise_combo_wrap(
                                model, config, request, _retry_state, active_chain,
                                original_model, _cache_breakpoints, resp.status_code,
                                err_text[:500], reason="anthropic_to_openai_exhausted",
                            )
                        # convert_anthropic_to_openai_egress = client is OpenAI-format.
                        # Emit OpenAI SSE error + [DONE] so the client unblocks.
                        # (Former Gemini candidates[] emission here was wrong — this
                        # path is never reached by Gemini or Anthropic clients.)
                        _msg_ao_term = f"Upstream error {resp.status_code}: {err_text[:400]}"
                        _err_oa = {
                            "error": {
                                "message": _msg_ao_term,
                                "type": "proxy_error",
                                "code": resp.status_code,
                            }
                        }
                        _vis_oa = {
                            "id": f"chatcmpl_bslerr_{int(time.time() * 1000)}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": target_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": f"[BSL Router] {_msg_ao_term}"},
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                        yield f"data: {json.dumps(_err_oa)}\n\n".encode("utf-8")
                        yield f"data: {json.dumps(_vis_oa)}\n\n".encode("utf-8")
                        yield b"data: [DONE]\n\n"
                        return

                    _held_a2o_post_errors: list[bytes] = []

                    async def _raw_anthropic_ok():
                        nonlocal buffer, resp
                        # 2026-10-02 idle-parity mirror (BUG A class, Gemini
                        # lane sibling): this lane iterated the guarded pump
                        # DIRECTLY, so a wedged relay (content streams, then the
                        # upstream holds the TCP socket open with no [DONE]/EOF
                        # — the observed MintRouter failure) blocked the
                        # `async for` forever: no cap, no keepalive tick, no
                        # client-disconnect check; the OpenAI-format client
                        # waited on a stream that never completed. Mirror the
                        # Gemini egress shape (~_drain_openai_source): wrap the
                        # guarded pump in a drain task feeding an asyncio.Queue,
                        # replace the direct `async for` with a
                        # wait_for(_q.get(), GEMINI_EGRESS_KEEPALIVE_INTERVAL)
                        # loop, and cap upstream silence at GEMINI_EGRESS_MAX_IDLE
                        # (lane-generic ceiling despite the GEMINI_ prefix). The
                        # timer resets ONLY on a real chunk — never on a
                        # keepalive tick — so a healthy long-thinking stream
                        # never trips it. On expiry: stats["error"] =
                        # "upstream_idle_timeout" + stats["status"] = 504 +
                        # break, so the post-drain stall branch below (tuple
                        # extended 2026-10-02) emits the OpenAI terminal error
                        # frames + [DONE] (or combo-fallbacks pre-content)
                        # instead of ending in a bare [DONE].
                        _a2o_q: asyncio.Queue = asyncio.Queue()
                        _SENTINEL = object()
                        _a2o_drain_err = None
                        _guarded_source = _transport_guarded(
                            _pump(resp.aiter_raw(), _emit, _attempt, "anthropic-to-openai"),
                            stats, _emit,
                        )

                        async def _drain_a2o_source():
                            nonlocal _a2o_drain_err
                            try:
                                async for _c in _guarded_source:
                                    await _a2o_q.put(_c)
                            except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded, _RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE) as _a2o_s:
                                _a2o_drain_err = _a2o_s
                            except Exception as _de:
                                _a2o_drain_err = _de
                            finally:
                                await _a2o_q.put(_SENTINEL)

                        _drain_task = asyncio.ensure_future(_drain_a2o_source())
                        # Split-multibyte fix (2026-10-21): see the CodexDrain
                        # comment at the GeminiEgress drain - a one-shot
                        # `chunk.decode("utf-8")` discards the whole chunk when a
                        # multi-byte character straddles the boundary.
                        _utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                        _last_upstream_data = time.monotonic()
                        _a2o_kiro_pre_idle_s = _kiro_pre_content_idle_seconds(
                            config, provider_name, target_model,
                            prompt_chars=_estimate_payload_prompt_chars(upstream_payload),
                        )
                        _a2o_ref_buf = (
                            StreamRefusalPreCommitBuffer()
                            if (
                                provider_name != "kiro"
                                and _is_fel_v7_same_model_recovery_enabled(config, request)
                                and not is_uncensored_abliterated_model(target_model)
                            )
                            else None
                        )

                        def _gate_a2o_chunk(_b_out: bytes) -> list:
                            nonlocal _refusal_retry_triggered, _delivered_terminal_refusal
                            if not _b_out:
                                return []
                            if _a2o_ref_buf is None or _a2o_ref_buf.committed:
                                if not is_scaffolding_only(_b_out):
                                    _emit.mark_emitted(_b_out)
                                return [_b_out]
                            _rdy = _a2o_ref_buf.feed(_b_out)
                            if _a2o_ref_buf.refused:
                                _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                    body, _retry_state, config, request,
                                    provider_name=provider_name, target_model=target_model,
                                    vis_text=_a2o_ref_buf.vis_text, stop_details=_a2o_ref_buf.last_stop_details,
                                )
                                if _ok_r and _cln_r is not None:
                                    _refusal_retry_triggered = True
                                    raise _RefusalSameModelRetryNeeded(_cln_r, _a2o_ref_buf.refusal_reason, _cst_r)
                                _a2o_ref_buf.committed = True
                                _delivered_terminal_refusal = True
                                _flushed = list(_a2o_ref_buf.refused_chunks)
                                _a2o_ref_buf.refused_chunks.clear()
                                for _fl in _flushed:
                                    if not is_scaffolding_only(_fl):
                                        _emit.mark_emitted(_fl)
                                return _flushed
                            if _a2o_ref_buf.committed:
                                for _fl in _rdy:
                                    if not is_scaffolding_only(_fl):
                                        _emit.mark_emitted(_fl)
                            return _rdy

                        try:
                            while True:
                                _a2o_hold_to = (
                                    _a2o_ref_buf.next_hold_timeout_s()
                                    if (_a2o_ref_buf is not None and not _a2o_ref_buf.committed)
                                    else None
                                )
                                _a2o_wait_to = (
                                    min(GEMINI_EGRESS_KEEPALIVE_INTERVAL, _a2o_hold_to)
                                    if _a2o_hold_to is not None
                                    else GEMINI_EGRESS_KEEPALIVE_INTERVAL
                                )
                                try:
                                    chunk = await asyncio.wait_for(
                                        _a2o_q.get(), timeout=_a2o_wait_to
                                    )
                                except asyncio.TimeoutError:
                                    if await _client_disconnected():
                                        if _should_mark_client_disconnected(stats):
                                            stats["error"] = stats["error"] or "client_disconnected"
                                            stats["status"] = 499
                                        break
                                    if _a2o_ref_buf is not None and not _a2o_ref_buf.committed:
                                        _a2o_exp_list = _a2o_ref_buf.flush_if_expired()
                                        if _a2o_ref_buf.refused:
                                            _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                                body, _retry_state, config, request,
                                                provider_name=provider_name, target_model=target_model,
                                                vis_text=_a2o_ref_buf.vis_text, stop_details=_a2o_ref_buf.last_stop_details,
                                            )
                                            if _ok_r and _cln_r is not None:
                                                _refusal_retry_triggered = True
                                                raise _RefusalSameModelRetryNeeded(_cln_r, _a2o_ref_buf.refusal_reason, _cst_r)
                                            _a2o_ref_buf.committed = True
                                            _delivered_terminal_refusal = True
                                            _a2o_ref_fl = list(_a2o_ref_buf.refused_chunks)
                                            _a2o_ref_buf.refused_chunks.clear()
                                            for _a2o_exp in _a2o_ref_fl:
                                                if not is_scaffolding_only(_a2o_exp):
                                                    _emit.mark_emitted(_a2o_exp)
                                                yield _a2o_exp
                                            continue
                                        if _a2o_exp_list:
                                            for _a2o_exp in _a2o_exp_list:
                                                if not is_scaffolding_only(_a2o_exp):
                                                    _emit.mark_emitted(_a2o_exp)
                                                yield _a2o_exp
                                            continue
                                    # 2026-10-02 idle-parity mirror: a keepalive
                                    # tick is NOT upstream data — do not reset
                                    # the timer here. Only a real chunk (below)
                                    # resets it.
                                    _idle = time.monotonic() - _last_upstream_data
                                    _a2o_effective_max_idle = (
                                        min(GEMINI_EGRESS_MAX_IDLE, _a2o_kiro_pre_idle_s)
                                        if (_a2o_kiro_pre_idle_s > 0.0 and not _emit.emitted and stats.get("ttft", 0.0) == 0.0)
                                        else GEMINI_EGRESS_MAX_IDLE
                                    )
                                    if _idle > _a2o_effective_max_idle:
                                        print(
                                            f"[AnthropicToOpenAI] upstream idle {_idle:.0f}s > "
                                            f"{_a2o_effective_max_idle}s - ending wedged stream "
                                            f"(provider={provider_name} model={target_model})",
                                            flush=True,
                                        )
                                        stats["error"] = stats.get("error") or "upstream_idle_timeout"
                                        stats["status"] = 504
                                        break
                                    yield b": keepalive\n\n"
                                    continue
                                if chunk is _SENTINEL:
                                    if stats.get("error") is None and (
                                        stats.get("out", 0) > 0
                                        or bool(_detector.partial_text)
                                        or getattr(_detector, "tool_call_chars", 0) > 0
                                    ):
                                        stats["stream_completed"] = True
                                    break
                                # Real upstream data arrived — reset the idle
                                # timer so a healthy stream with intermittent
                                # reasoning gaps can run as long as it keeps
                                # producing bytes. Pre-content scaffolding
                                # (event: ping / message_start) does NOT reset
                                # Kiro's pre-content idle timer.
                                if not (_a2o_kiro_pre_idle_s > 0.0 and not _emit.emitted and stats.get("ttft", 0.0) == 0.0 and is_scaffolding_only(chunk)):
                                    _last_upstream_data = time.monotonic()
                                else:
                                    _idle_ping = time.monotonic() - _last_upstream_data
                                    _a2o_effective_max_idle = min(GEMINI_EGRESS_MAX_IDLE, _a2o_kiro_pre_idle_s)
                                    if _idle_ping > _a2o_effective_max_idle:
                                        print(
                                            f"[AnthropicToOpenAI] pre-content ping-only idle {_idle_ping:.0f}s > "
                                            f"{_a2o_effective_max_idle}s - ending wedged stream "
                                            f"(provider={provider_name} model={target_model})",
                                            flush=True,
                                        )
                                        stats["error"] = stats.get("error") or "upstream_idle_timeout"
                                        stats["status"] = 504
                                        break
                                # Feed the detector so partial_text accumulates real
                                # delivered text (decoupled from the splice gate).
                                _detector.feed(chunk)
                                if await _client_disconnected():
                                    if _should_mark_client_disconnected(stats):
                                        stats["error"] = stats["error"] or "client_disconnected"
                                        stats["status"] = 499
                                    break
                                _a2o_chunk_had_post_err = False
                                try:
                                    text_chunk = _utf8_dec.decode(chunk)
                                    if stats["ttft"] == 0.0:
                                        # Anthropic-format upstream: only content deltas count as TTFT
                                        # (never message_start's `"role":"assistant"`).
                                        _is_anthropic_content = (
                                            '"text_delta"' in text_chunk or
                                            '"content_block_delta"' in text_chunk or
                                            '"message_delta"' in text_chunk or
                                            '"thinking_delta"' in text_chunk or
                                            '"input_json_delta"' in text_chunk
                                        )
                                        if _is_anthropic_content:
                                            stats["ttft"] = time.time() - start_time
                                    buffer += text_chunk
                                    lines = buffer.split("\n")
                                    buffer = lines.pop()
                                    for line in lines:
                                        if line.strip() == "data: [DONE]":
                                            stats["stream_completed"] = True
                                        elif line.startswith("data: "):
                                            try:
                                                dj = json.loads(line[6:])
                                                _exp_a2o = _explicit_sse_failure_event(dj)
                                                if _exp_a2o is not None and _emit.emitted:
                                                    # REQ-1 (P0, 2026-10-30): this lane previously
                                                    # ignored explicit response.failed/error events
                                                    # after emission. Post-content, cross-provider
                                                    # fallback is forbidden — flag the delivered-
                                                    # partial state so the post-loop same-provider
                                                    # continuation resumes from partial text.
                                                    _exp_a2o_sc, _exp_a2o_msg = _exp_a2o
                                                    stats["status"] = _exp_a2o_sc
                                                    stats["error"] = _exp_a2o_msg
                                                    _flag_post_content_explicit_sse_failure(stats, _emit)
                                                    _a2o_chunk_had_post_err = True
                                                elif _exp_a2o is not None and not _emit.emitted:
                                                    _exp_a2o_sc, _exp_a2o_msg = _exp_a2o
                                                    stats["status"] = _exp_a2o_sc
                                                    stats["error"] = _exp_a2o_msg
                                                    _fel_v7_guard_sse_refusal(
                                                        "a2o/explicit",
                                                        _exp_a2o_sc, _exp_a2o_msg,
                                                        body=body, _retry_state=_retry_state,
                                                        config=config, request=request,
                                                        provider_name=provider_name,
                                                        target_model=target_model,
                                                        active_chain=active_chain,
                                                        combo_thinking_override=combo_thinking_override,
                                                        cache_bp=_cache_breakpoints,
                                                        original_model=original_model,
                                                        chain_deadline=_chain_deadline,
                                                        emit=_emit,
                                                    )
                                                    bench_leaf(config, provider_name, target_model, _exp_a2o_sc, _exp_a2o_msg, 0)
                                                    if active_chain and (((_retry_state["idx"] + 1) if _retry_state else 1) < len(active_chain) or _has_untried_sibling_conns()) and _emit.may_fallback("explicit_sse_failure"):
                                                        _exp_next_state = _propagate_retry_state(
                                                            _retry_state,
                                                            {"chain": active_chain, "idx": (_retry_state["idx"] + 1) if _retry_state else 1, "cache_bp": _cache_breakpoints, "original_model": original_model, "deadline": _chain_deadline},
                                                        )
                                                        raise _ComboFallbackNeeded(_exp_a2o_sc, _exp_a2o_msg, _exp_next_state)
                                                    _raise_combo_wrap(
                                                        model, config, request, _retry_state, active_chain,
                                                        original_model, _cache_breakpoints, _exp_a2o_sc,
                                                        _exp_a2o_msg, reason="a2o_explicit_sse_failure",
                                                    )
                                                _inl_a2o = _detect_inline_upstream_error_from_sse_event(dj) if not _emit.emitted else None
                                                if _inl_a2o is not None:
                                                    _inl_sc, _inl_msg = _inl_a2o
                                                    stats["ttft"] = 0.0
                                                    stats["status"] = _inl_sc
                                                    stats["error"] = _inl_msg
                                                    _fel_v7_guard_sse_refusal(
                                                        "a2o/inline",
                                                        _inl_sc, _inl_msg,
                                                        body=body, _retry_state=_retry_state,
                                                        config=config, request=request,
                                                        provider_name=provider_name,
                                                        target_model=target_model,
                                                        active_chain=active_chain,
                                                        combo_thinking_override=combo_thinking_override,
                                                        cache_bp=_cache_breakpoints,
                                                        original_model=original_model,
                                                        chain_deadline=_chain_deadline,
                                                        emit=_emit,
                                                    )
                                                    bench_leaf(config, provider_name, target_model, _inl_sc, _inl_msg, 0)
                                                    if active_chain and (((_retry_state["idx"] + 1) if _retry_state else 1) < len(active_chain) or _has_untried_sibling_conns()) and _emit.may_fallback("inline_upstream_error"):
                                                        raise _ComboFallbackNeeded(
                                                            _inl_sc, _inl_msg,
                                                            _propagate_retry_state(
                                                                _retry_state,
                                                                {"chain": active_chain, "idx": (_retry_state["idx"] + 1) if _retry_state else 1, "cache_bp": _cache_breakpoints, "original_model": original_model, "deadline": _chain_deadline},
                                                            ),
                                                        )
                                                    _raise_combo_wrap(
                                                        model, config, request, _retry_state, active_chain,
                                                        original_model, _cache_breakpoints, _inl_sc,
                                                        _inl_msg, reason="a2o_inline_upstream_error",
                                                    )
                                                _mark_stream_completed_if_terminal(stats, dj)
                                                _u_a2o = _usage_from_sse_data(dj)
                                                if _u_a2o:
                                                    _merge_usage_into_stats(stats, _u_a2o)
                                                    record_cache_warmth(provider_name, _active_conn_index, _u_a2o, tools_config=config.get("tools", {}))
                                            except json.JSONDecodeError:
                                                pass
                                except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded, _RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                                    raise
                                except Exception:
                                    pass
                                if _a2o_chunk_had_post_err:
                                    chunk, _a2o_errs = _split_post_content_explicit_error_chunk(chunk)
                                    _held_a2o_post_errors.extend(_a2o_errs)
                                    if not chunk:
                                        continue
                                # BUG M (2026-09-27): keepalive/comment-only chunk
                                # (": PING\n\n") must not commit the transcript.
                                for _go in _gate_a2o_chunk(chunk):
                                    yield _go
                            if _a2o_ref_buf is not None and not _a2o_ref_buf.committed and stats.get("status") != 499 and stats.get("error") is None:
                                _a2o_eof_rdy = _a2o_ref_buf.finalize()
                                if _a2o_ref_buf.refused:
                                    _ok_r, _cln_r, _cst_r = _try_build_fel_v7_same_model_retry(
                                        body, _retry_state, config, request,
                                        provider_name=provider_name, target_model=target_model,
                                        vis_text=_a2o_ref_buf.vis_text, stop_details=_a2o_ref_buf.last_stop_details,
                                    )
                                    if _ok_r and _cln_r is not None:
                                        _refusal_retry_triggered = True
                                        raise _RefusalSameModelRetryNeeded(_cln_r, _a2o_ref_buf.refusal_reason, _cst_r)
                                    _a2o_ref_buf.committed = True
                                    _delivered_terminal_refusal = True
                                    _a2o_ref_fl = list(_a2o_ref_buf.refused_chunks)
                                    _a2o_ref_buf.refused_chunks.clear()
                                    for _fl in _a2o_ref_fl:
                                        if not is_scaffolding_only(_fl):
                                            _emit.mark_emitted(_fl)
                                        yield _fl
                                else:
                                    for _fl in _a2o_eof_rdy:
                                        if not is_scaffolding_only(_fl):
                                            _emit.mark_emitted(_fl)
                                        yield _fl
                        finally:
                            if await _bounded_drain_cleanup(
                                _drain_task, _guarded_source, resp,
                                force_close_resp=(stats.get("error") in ("upstream_idle_timeout", "client_disconnected")),
                            ):
                                resp = None
                        # 2026-10-02 idle-parity mirror: a drain error (combo
                        # fallback signal, deadline retry, transport death)
                        # must propagate EXACTLY as it did when the pump was
                        # iterated directly — re-raise so this egress's
                        # existing catchers (combo advance, transport fallback,
                        # generic) run unchanged.
                        if _a2o_drain_err is not None:
                            raise _a2o_drain_err
                        # USAGE BACKFILL (2026-09-29, BUG B): aggregator relays
                        # (MintRouter is the observed case) stream content frames
                        # but drop the terminal usage object, leaving In:0/Out:0
                        # for a HEALTHY stream on the Anthropic->OpenAI path. The
                        # inline usage reader above only sets stats from a real
                        # usage frame, so estimate tokens from the detector's
                        # accumulated partial_text so the log tells the truth and
                        # the zero-output guard below does not mis-fire as a dead
                        # leaf. The helper returns early if a real usage frame
                        # already populated stats (never overrides) and never masks
                        # a genuine dead leaf (empty partial_text). Must run BEFORE
                        # the out==0 guard reads stats["out"]. Fail-open.
                        _backfill_missing_usage(
                            stats, internal_request.messages, _detector.partial_text,
                            provider_name=provider_name, target_model=target_model,
                            delivered_chars=getattr(_detector, "tool_call_chars", 0),
                        )
                        # Zero-token 200: stream completed with status 200 but produced
                        # zero output tokens — dead leaf. Advance combo if possible.
                        if stats.get("status") == 200 and stats.get("out", 0) == 0 and not stats.get("ttft") and not _delivered_terminal_refusal:
                            _zero_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                            if active_chain and _zero_next_idx < len(active_chain):
                                _zero_retry_state = _propagate_retry_state(
                                    _retry_state,
                                    {
                                        "chain": active_chain,
                                        "idx": _zero_next_idx,
                                        "cache_bp": _cache_breakpoints,
                                        "original_model": original_model,
                                        "deadline": _chain_deadline,
                                    },
                                )
                                print(
                                    f"[Combo Fallback] '{model}' Anthropic→OpenAI stream 200-with-0-tokens for "
                                    f"{target_model}/{provider_name} — advancing to entry {_zero_next_idx}",
                                    flush=True,
                                )
                                if _chain_budget_remaining() <= 0:
                                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_zero_next_idx}, refusing further fallback", flush=True)
                                elif _emit.may_fallback("zero_output_tokens"):
                                    # A provider that omits usage data leaves
                                    # out==0 even when real content streamed.
                                    raise _ComboFallbackNeeded(504, "zero_output_tokens", _zero_retry_state)
                                else:
                                    # FREEZE FIX (2026-08-04): fallback refused
                                    # (post-emission or budget exhausted). This
                                    # egress is normalized Anthropic->OpenAI, so the
                                    # CLIENT is OpenAI-format — emit an OpenAI error
                                    # frame + [DONE], NOT an Anthropic message_stop.
                                    # Without it the OpenAI client waits for [DONE]
                                    # on a closed socket and hangs forever.
                                    for _tf in _openai_terminal_error_frames("zero_output_tokens", target_model, 504):
                                        try:
                                            yield _tf
                                        except Exception:
                                            pass
                                    return
                            else:
                                # NEVER-STOP RETRY (2026-08-31): chain exhausted
                                # on zero-token 200 — wrap to pass 2+ instead
                                # of falling through to the terminal frames below.
                                _raise_combo_wrap(
                                    model, config, request, _retry_state, active_chain,
                                    original_model, _cache_breakpoints, 504,
                                    "zero_output_tokens", reason="a2o_zero_tokens_chain_exhausted",
                                )
                        # After watchdog loop: if a body-level stall was detected and the
                        # combo chain has more entries, raise _ComboFallbackNeeded so the
                        # guarded wrapper can advance to the next chain entry (same pattern
                        # as _raise_gemini_combo_fallback used in gemini_egress_stream).
                        if stats.get("error") in ("ttft_stall", "stream_stall", "upstream_idle_timeout"):
                            _stall_next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                            # PRE-CONTENT check: only fallback if we haven't sent data to IDE yet
                            if _emit.may_fallback("stream_stall_precheck") and active_chain and _stall_next_idx < len(active_chain):
                                _stall_retry_state = _propagate_retry_state(
                                    _retry_state,
                                    {
                                        "chain": active_chain,
                                        "idx": _stall_next_idx,
                                        "cache_bp": _cache_breakpoints,
                                        "original_model": original_model,
                                        "deadline": _chain_deadline,
                                    },
                                )
                                print(
                                    f"[Combo Fallback] '{model}' Anthropic stream stall for "
                                    f"{target_model}/{provider_name} — advancing to entry {_stall_next_idx}",
                                    flush=True,
                                )
                                if _chain_budget_remaining() <= 0:
                                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_stall_next_idx}, refusing further fallback", flush=True)
                                elif _emit.may_fallback(stats.get("error") or "stream_stall"):
                                    raise _ComboFallbackNeeded(504, stats.get("error") or "stream_stall", _stall_retry_state)
                                else:
                                    # FREEZE FIX (2026-08-04): inner refusal
                                    # (post-emission). Emit OpenAI terminal frames
                                    # so the OpenAI-format client unblocks.
                                    for _tf in _openai_terminal_error_frames(stats.get("error") or "stream_stall", target_model, 504):
                                        try:
                                            yield _tf
                                        except Exception:
                                            pass
                                    return
                            elif not _emit.may_fallback("stream_stall_precheck"):
                                # FREEZE FIX (2026-08-04): outer refusal — bytes
                                # already emitted, so the precheck forbids fallback.
                                # The OpenAI client needs [DONE] or it hangs forever.
                                for _tf in _openai_terminal_error_frames(stats.get("error") or "stream_stall", target_model, 504):
                                    try:
                                        yield _tf
                                    except Exception:
                                        pass
                                return
                            else:
                                # NEVER-STOP RETRY (2026-08-31): pre-content
                                # stall, chain exhausted - wrap to pass 2+
                                # instead of falling through with no terminal
                                # frames (silent stream end).
                                _raise_combo_wrap(
                                    model, config, request, _retry_state, active_chain,
                                    original_model, _cache_breakpoints, 504,
                                    stats.get("error") or "stream_stall",
                                    reason="a2o_stall_chain_exhausted",
                                )

                    _a2o_has_tools = isinstance(upstream_payload, dict) and bool(upstream_payload.get("tools"))
                    _a2o_req_tc = isinstance(upstream_payload, dict) and _is_tool_choice_required(upstream_payload.get("tool_choice"))
                    normalizer = StreamNormalizer(
                        "anthropic_sse",
                        "openai_sse",
                        model_name=target_model or "bsl-routed",
                        tools_in_request=_a2o_has_tools,
                        post_block_ping_idle_s=_kiro_ping_idle_seconds(config, provider_name, target_model),
                        tool_choice_required=_a2o_req_tc,
                        passthrough_keepalives=True,
                    )

                    def _is_empty_delta_finish_chunk(raw_chunk: Any) -> bool:
                        if not isinstance(raw_chunk, (bytes, bytearray)):
                            return False
                        s = bytes(raw_chunk).strip()
                        if not s.startswith(b"data:") or b"\ndata:" in s:
                            return False
                        payload_b = s[5:].lstrip()
                        if not payload_b or payload_b == b"[DONE]":
                            return False
                        try:
                            obj = json.loads(payload_b.decode("utf-8", errors="replace"))
                        except Exception:
                            return False
                        if not isinstance(obj, dict) or obj.get("error"):
                            return False
                        choices = obj.get("choices")
                        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                            return False
                        ch0 = choices[0]
                        if not ch0.get("finish_reason"):
                            return False
                        d0 = ch0.get("delta")
                        if not isinstance(d0, dict):
                            return True
                        return not (
                            d0.get("content")
                            or d0.get("reasoning_content")
                            or d0.get("reasoning")
                            or d0.get("tool_calls")
                            or d0.get("function_call")
                        )

                    def _build_a2o_thought_recovery_payload(orig_payload: Any, thought_digest: str) -> Optional[dict]:
                        if not isinstance(orig_payload, dict):
                            return None
                        raw_msgs = orig_payload.get("messages")
                        if not isinstance(raw_msgs, list) or not raw_msgs:
                            return None
                        rec_payload = dict(orig_payload)
                        rec_msgs = list(raw_msgs)
                        if thought_digest:
                            nudge_txt = (
                                f"[Prior reasoning completed: {thought_digest} "
                                "— proceed directly with the concrete tool call or visible response without repeating prior reasoning.]"
                            )
                        else:
                            nudge_txt = (
                                "[Prior reasoning stream ended before emitting output — "
                                "proceed directly with the concrete tool call or visible response now.]"
                            )
                        last_msg = rec_msgs[-1]
                        if isinstance(last_msg, dict) and last_msg.get("role") == "user":
                            # Append after existing user blocks so strict Anthropic user/assistant
                            # alternation AND upstream prefix cache_control breakpoints stay 100% intact.
                            patched_last = dict(last_msg)
                            last_content = patched_last.get("content")
                            if isinstance(last_content, list):
                                patched_blocks = list(last_content)
                                patched_blocks.append({"type": "text", "text": f"\n\n{nudge_txt}"})
                                patched_last["content"] = patched_blocks
                            elif isinstance(last_content, str):
                                patched_last["content"] = f"{last_content}\n\n{nudge_txt}"
                            else:
                                patched_last["content"] = [{"type": "text", "text": nudge_txt}]
                            rec_msgs[-1] = patched_last
                        else:
                            rec_msgs.append({"role": "user", "content": nudge_txt})
                        rec_payload["messages"] = rec_msgs
                        rec_payload["stream"] = True
                        return rec_payload

                    async def _a2o_openai_chain():
                        _saw_done_a2o = False
                        _held_done_a2o = None
                        _held_finish_a2o = None
                        _a2o_raw_gen = _raw_anthropic_ok()
                        _a2o_norm_gen = normalizer.convert_anthropic_to_openai(_a2o_raw_gen)
                        try:
                            async for _c in _a2o_norm_gen:
                                if isinstance(_c, (bytes, bytearray)) and _c.strip() == b"data: [DONE]":
                                    _saw_done_a2o = True
                                    _held_done_a2o = _c
                                    continue
                                if _is_empty_delta_finish_chunk(_c):
                                    _held_finish_a2o = _c
                                    continue
                                yield _c
                        finally:
                            await _close_agen_shielded(_a2o_norm_gen)
                            await _close_agen_shielded(_a2o_raw_gen)

                        _has_deliverable_a2o = bool(
                            normalizer.saw_visible_text
                            or normalizer.saw_tool_use
                            or _detector_has_visible_body(_detector)
                            or getattr(_detector, "tool_call_chars", 0) > 0
                        )

                        if (
                            not _has_deliverable_a2o
                            and normalizer.last_finish_reason == "content_filter"
                            and not emitted_model_data
                            and _chain_budget_remaining() > 0
                        ):
                            _kwaf_a2o_st = _try_build_kiro_auto_waf_retry_state(
                                provider_name=provider_name,
                                target_model=target_model,
                                config=config,
                                retry_state=_retry_state,
                                active_chain=active_chain,
                                combo_thinking_override=combo_thinking_override,
                                cache_bp=_cache_breakpoints,
                                original_model=original_model,
                                chain_deadline=_chain_deadline,
                                was_kiro_before=_was_kiro_before_dispatch,
                                skip_kiro_guard=_skip_kiro_guard,
                                stop_reason="content_filter",
                                message_id=normalizer.upstream_message_id,
                                saw_signature_delta=normalizer.saw_signature_delta,
                                signature_len=normalizer.signature_chars,
                            )
                            if _kwaf_a2o_st is not None:
                                raise _ComboFallbackNeeded(400, "kiro_auto_waf_retry", _kwaf_a2o_st, skip_mark_failed=True)

                        observe_upstream_backend_signal(
                            provider_name,
                            target_model,
                            message_id=normalizer.upstream_message_id,
                            saw_signature_delta=normalizer.saw_signature_delta,
                            signature_len=normalizer.signature_chars,
                            stop_reason=normalizer.last_finish_reason,
                            was_sanitized=_was_kiro_before_dispatch,
                        )

                        if _has_deliverable_a2o and should_splice_continuation(
                            truncated=_detector.truncated,
                            transport_died_partial=stats.get(TRANSPORT_DIED_PARTIAL_FLAG),
                            partial_text=_detector.partial_text,
                            infinite_retry_enabled=_combo_infinite_retry_enabled(config),
                            used=_cont_state["used"],
                        ):
                            _cont_state["used"] = True
                            _cont_commit = _continuation_status_guard(_emit)
                            try:
                                _cont_payload = build_continuation_stream_payload(upstream_payload, _detector.partial_text)
                                if _cont_payload:
                                    print(
                                        f"[AntiStop] {f_val} {'transport death' if stats.get(TRANSPORT_DIED_PARTIAL_FLAG) else 'truncated'} "
                                        f"after {len(_detector.partial_text)} chars - splicing continuation (a2o)",
                                        flush=True,
                                    )
                                    _cont_resp = await _open_continuation_with_retry(
                                        _send_stream_with_thinking_fallback, _build_req, _cont_payload, "a2o-cont"
                                    )
                                    _cont_chunks = 0
                                    _cont_bytes = 0
                                    _cont_raw = None
                                    _cont_src = None
                                    try:
                                        _cont_raw = _transport_guarded(_pump(_cont_resp.aiter_raw(), _emit, _attempt, "a2o-cont"), stats, _emit)
                                        _cont_norm = StreamNormalizer(
                                            "anthropic_sse", "openai_sse",
                                            model_name=target_model or "bsl-routed",
                                            tools_in_request=_a2o_has_tools,
                                            post_block_ping_idle_s=_kiro_ping_idle_seconds(config, provider_name, target_model),
                                            tool_choice_required=_a2o_req_tc,
                                            passthrough_keepalives=True,
                                        )
                                        _cont_src = _cont_norm.convert_anthropic_to_openai(_cont_raw)
                                        async for _cc in _cont_src:
                                            _cc_clean, _cc_errs = _split_post_content_explicit_error_chunk(_cc)
                                            if _cc_errs:
                                                _held_a2o_post_errors.extend(_cc_errs)
                                            if not _cc_clean:
                                                continue
                                            _detector.feed(_cc_clean)
                                            _cont_chunks += 1
                                            _cont_bytes += len(_cc_clean)
                                            yield _cc_clean
                                        _saw_done_a2o = False
                                        _held_finish_a2o = None
                                    finally:
                                        await _close_agen_shielded(_cont_src)
                                        await _close_agen_shielded(_cont_raw)
                                        await _close_agen_shielded(_cont_resp)
                                    _cont_commit(_cont_chunks, _cont_bytes)
                                    if not stats.get("error") and stats.get("status") == 200:
                                        _held_a2o_post_errors.clear()
                            except Exception as _ce:
                                print(f"[AntiStop] a2o continuation failed (fail-open): {_ce}", flush=True)

                        if (
                            not _has_deliverable_a2o
                            and stats.get("status") != 499
                            and stats.get("error") != "client_disconnected"
                            and not _is_empty_output_exempt(target_model)
                        ):
                            _a2o_zero_next = (_retry_state["idx"] + 1) if _retry_state else 1
                            if (
                                active_chain
                                and _a2o_zero_next < len(active_chain)
                                and _emit.may_fallback("thought_only_or_zero_body_output")
                                and _chain_budget_remaining() > 0
                            ):
                                _a2o_zero_st = _propagate_retry_state(
                                    _retry_state,
                                    {
                                        "chain": active_chain,
                                        "idx": _a2o_zero_next,
                                        "cache_bp": _cache_breakpoints,
                                        "original_model": original_model,
                                        "deadline": _chain_deadline,
                                    },
                                )
                                raise _ComboFallbackNeeded(
                                    int(stats.get("status") if int(stats.get("status") or 200) >= 400 else 504),
                                    str(stats.get("error") or "thought_only_or_zero_body_output"),
                                    _a2o_zero_st,
                                )

                            # Post-thought-flush 1-shot in-stream recovery: ONLY reasoning_content
                            # (thinking) was streamed so far (zero visible text, zero tool_calls,
                            # and finish_reason was held). Recover seamlessly inside the open stream
                            # unless Upstream emitted an explicit 4xx SSE refusal/policy error or
                            # transport-death retry is opted out via combo_infinite_retry=false.
                            _had_err_before_rec = bool(stats.get("error")) or normalizer.error_seen
                            _err_status_before_rec = int(stats.get("status") or 200)
                            _allow_thought_rec = (
                                not _cont_state.get("thought_rec_used")
                                and _chain_budget_remaining() > 5.0
                                and not normalizer.error_seen
                                and (
                                    not _had_err_before_rec
                                    or (
                                        _combo_infinite_retry_enabled(config)
                                        and (_err_status_before_rec >= 500 or _err_status_before_rec in (200, 408, 429))
                                    )
                                )
                            )
                            if _allow_thought_rec:
                                _cont_state["thought_rec_used"] = True
                                _rec_payload = _build_a2o_thought_recovery_payload(
                                    upstream_payload, normalizer.thinking_digest
                                )
                                if _rec_payload is not None:
                                    _pre_rec_err = stats.get("error")
                                    _pre_rec_status = stats.get("status", 200)
                                    print(
                                        f"[A2OThoughtRecovery] '{model}' {provider_name}/{target_model} "
                                        f"ended after thinking-only (status={_pre_rec_status}, err={_pre_rec_err or '-'}) "
                                        f"— splicing 1-shot deliverable recovery",
                                        flush=True,
                                    )
                                    yield b": keepalive\n\n"
                                    if _pre_rec_err and _should_serialize_kiro_single_key(config, provider_name, target_model):
                                        # Let upstream Kiro release its 1-stream-per-account lock before re-dialing.
                                        await asyncio.sleep(2.0)
                                        yield b": keepalive\n\n"
                                    stats["status"] = 200
                                    stats["error"] = None
                                    stats.pop(TRANSPORT_DIED_PARTIAL_FLAG, None)
                                    _rec_open_task = None
                                    _rec_resp = None
                                    _rec_raw = None
                                    _rec_src = None
                                    try:
                                        _rec_open_task = asyncio.create_task(
                                            _open_continuation_with_retry(
                                                _send_stream_with_thinking_fallback,
                                                _build_req,
                                                _rec_payload,
                                                "a2o-thought-rec",
                                            )
                                        )
                                        while True:
                                            _r_done, _ = await asyncio.wait(
                                                {_rec_open_task},
                                                timeout=GEMINI_EGRESS_KEEPALIVE_INTERVAL,
                                            )
                                            if _rec_open_task in _r_done:
                                                break
                                            yield b": keepalive\n\n"
                                        _rec_resp = _rec_open_task.result()
                                        _rec_open_task = None
                                        _rec_raw = _transport_guarded(
                                            _pump(_rec_resp.aiter_raw(), _emit, _attempt, "a2o-thought-rec"),
                                            stats,
                                            _emit,
                                        )
                                        _rec_norm = StreamNormalizer(
                                            "anthropic_sse",
                                            "openai_sse",
                                            model_name=target_model or "bsl-routed",
                                            tools_in_request=_a2o_has_tools,
                                            post_block_ping_idle_s=_kiro_ping_idle_seconds(config, provider_name, target_model),
                                            tool_choice_required=_a2o_req_tc,
                                            passthrough_keepalives=True,
                                        )
                                        _rec_src = _rec_norm.convert_anthropic_to_openai(_rec_raw)
                                        _rec_held_finish = None
                                        async for _rc in _rec_src:
                                            if isinstance(_rc, (bytes, bytearray)) and _rc.strip() == b"data: [DONE]":
                                                _saw_done_a2o = True
                                                _held_done_a2o = _rc
                                                continue
                                            if _is_empty_delta_finish_chunk(_rc):
                                                _rec_held_finish = _rc
                                                continue
                                            _rc_clean, _rc_errs = _split_post_content_explicit_error_chunk(_rc)
                                            if _rc_errs:
                                                _held_a2o_post_errors.extend(_rc_errs)
                                            if not _rc_clean:
                                                continue
                                            _detector.feed(_rc_clean)
                                            yield _rc_clean
                                        _has_deliverable_a2o = bool(
                                            _rec_norm.saw_visible_text
                                            or _rec_norm.saw_tool_use
                                            or _detector_has_visible_body(_detector)
                                            or getattr(_detector, "tool_call_chars", 0) > 0
                                        )
                                        if _has_deliverable_a2o and not stats.get("error"):
                                            stats["status"] = 200
                                            stats["error"] = None
                                            stats.pop(TRANSPORT_DIED_PARTIAL_FLAG, None)
                                            stats["stream_completed"] = True
                                            _held_a2o_post_errors.clear()
                                            _held_finish_a2o = _rec_held_finish
                                        elif not stats.get("error") and _pre_rec_err:
                                            stats["status"] = _pre_rec_status
                                            stats["error"] = _pre_rec_err
                                    except Exception as _rec_exc:
                                        print(f"[A2OThoughtRecovery] recovery failed (fail-open): {_rec_exc}", flush=True)
                                        if not stats.get("error"):
                                            stats["status"] = _pre_rec_status if _pre_rec_err else 502
                                            stats["error"] = _pre_rec_err or f"thought_recovery_failed: {_rec_exc}"
                                    finally:
                                        if _rec_open_task is not None and not _rec_open_task.done():
                                            _rec_open_task.cancel()
                                            try:
                                                await _rec_open_task
                                            except BaseException:
                                                pass
                                        await _close_agen_shielded(_rec_src)
                                        await _close_agen_shielded(_rec_raw)
                                        await _close_agen_shielded(_rec_resp)

                        if stats.get("error") and not normalizer.error_seen:
                            _held_finish_a2o = None
                            for _tf in _openai_terminal_error_frames(
                                str(stats["error"]), target_model, int(stats.get("status") or 502)
                            ):
                                yield _tf
                            _held_a2o_post_errors.clear()
                            _saw_done_a2o = False
                        elif (
                            stats.get("status") == 200
                            and not stats.get("error")
                            and not normalizer.error_seen
                            and not _has_deliverable_a2o
                            and not _is_empty_output_exempt(target_model)
                        ):
                            _held_finish_a2o = None
                            try:
                                bench_leaf(
                                    config, provider_name, target_model, 504,
                                    "thought_only_or_zero_body_output", 0,
                                )
                            except Exception:
                                pass
                            from app.compat.adapters.gemini import BSL_NO_OUTPUT_NOTICE as _A2O_NO_OUT_NOTICE
                            _a2o_notice_chunk = {
                                "id": f"chatcmpl-bsl-notice-{int(time.time() * 1000)}",
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": target_model or "bsl-routed",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"content": _A2O_NO_OUT_NOTICE},
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                            yield f"data: {json.dumps(_a2o_notice_chunk)}\n\n".encode("utf-8")
                        if _held_finish_a2o is not None:
                            yield _held_finish_a2o
                        if _saw_done_a2o and _held_done_a2o is not None:
                            yield _held_done_a2o

                    async for out in _a2o_openai_chain():
                        if not is_scaffolding_only(out):
                            emitted_model_data = True  # Mark that we've sent data to IDE
                            _emit.mark_emitted(out)
                        yield out
                    # FREEZE FIX 2026-07-25: client-disconnect path. _raw_anthropic_ok()
                    # breaks on 499, normalizer ends, but no [DONE] was emitted.
                    # Emit it now so the OpenAI SSE client unblocks.
                    if stats.get("status") == 499 or stats.get("error") == "client_disconnected":
                        try:
                            yield b"data: [DONE]\n\n"
                        except Exception:
                            pass
                except (_ComboFallbackNeeded, _ComboWrapRestart, _DeadlineRetryNeeded):
                    raise
                except (_RefusalSameModelRetryNeeded, _TerminalClassifierRefusalSSE):
                    _refusal_retry_triggered = True
                    raise
                except UPSTREAM_TRANSPORT_ERRORS as _te:
                    # TRANSPORT FALLBACK FIX (2026-08-17): route transport death
                    # onto the combo-fallback rail (pre-content only).
                    stats["error"] = str(_te) or type(_te).__name__
                    stats["status"] = 502 if isinstance(_te, httpx.TransportError) else 504
                    bench_leaf(config, provider_name, target_model, stats["status"], stats["error"], stats.get("out", 0))
                    _next_idx = (_retry_state["idx"] + 1) if _retry_state else 1
                    if active_chain and _next_idx < len(active_chain):
                        _fb_retry_state = _propagate_retry_state(
                            _retry_state,
                            {
                                "chain": active_chain,
                                "idx": _next_idx,
                                "cache_bp": _cache_breakpoints,
                                "original_model": original_model,
                                "deadline": _chain_deadline,
                            },
                        )
                        print(
                            f"[Combo Fallback] '{model}' Anthropic→OpenAI egress transport_{stats['status']} "
                            f"for {target_model}/{provider_name} — advancing to entry {_next_idx}",
                            flush=True,
                        )
                        if _chain_budget_remaining() <= 0:
                            print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                        elif _emit.may_fallback(f"transport_{stats['status']}"):
                            raise _ComboFallbackNeeded(stats["status"], stats["error"], _fb_retry_state)
                    if not _emit.emitted:
                        # NEVER-STOP RETRY (2026-08-31): pre-emission
                        # exhaustion — wrap to pass 2+ instead of terminal frames.
                        _raise_combo_wrap(
                            model, config, request, _retry_state, active_chain,
                            original_model, _cache_breakpoints, stats["status"],
                            stats["error"], reason="a2o_transport_chain_exhausted",
                        )
                    # Fallback refused / exhausted: fall through to terminal frames.
                    err_chunk = {"error": {"message": stats["error"], "type": "proxy_error"}}
                    yield f"data: {json.dumps(err_chunk)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                except Exception as e:
                    stats["error"] = str(e)
                    err_chunk = {"error": {"message": str(e), "type": "proxy_error"}}
                    yield f"data: {json.dumps(err_chunk)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                finally:
                    # Bounded resp.aclose() BEFORE releasing _kiro_a2o_lock so a wedged
                    # TLS/httpcore teardown never holds the 1-key Kiro slot lock.
                    if resp is not None:
                        await _bounded_drain_cleanup(None, None, resp, force_close_resp=True)
                        resp = None
                    if _kiro_a2o_acquired and _kiro_a2o_lock is not None:
                        try:
                            _kiro_a2o_lock.release()
                        except Exception:
                            pass
                        _kiro_a2o_acquired = False
                    # FREEZE FIX: report refused post-emission fallbacks.
                    try:
                        _r = _emit.refusal_log(model=target_model, provider=provider_name)
                        if _r:
                            print(_r, flush=True)
                    except Exception:
                        pass
                    if _refusal_retry_triggered:
                        fel_event(
                            "reprojection_pass1",
                            model=target_model,
                            provider=provider_name,
                            details={"stream": True, "lane": "anthropic_to_openai_egress_stream"},
                        )
                    else:
                        # CLIENT DISCONNECT / GENERATOR-EXIT USAGE BACKFILL (2026-11-20):
                        try:
                            _backfill_missing_usage(
                                stats, internal_request.messages, _detector.partial_text,
                                provider_name=provider_name, target_model=target_model,
                                delivered_chars=getattr(_detector, "tool_call_chars", 0),
                            )
                        except Exception:
                            pass
                        try:
                            obs.log_request(
                                provider=provider_name, model=target_model, status=stats["status"],
                                ttft=stats["ttft"], in_tokens=stats["in"], out_tokens=stats["out"],
                                cached_tokens=stats["cached"], config=config, error_msg=stats["error"],
                                total_time=time.time() - start_time,
                                request_id=request_id, client=client_label, stream=True, upstream_url=_upstream_url,
                                conn_index=_active_conn_index,
                                thinking=thinking_info,
                                cache_write_tokens=stats.get("cache_write", 0),
                                combo=_combo_label,
                            )
                        except Exception as _log_err:
                            print(f"[BSL Router] finally-log failed (non-blocking): {_log_err}", flush=True)

            async def anthropic_to_openai_egress_stream_guarded():
                _attempt = 0
                while True:
                    if _attempt >= len(STREAM_DEADLINE_LADDER):
                        try:
                            if client_wants_anthropic:
                                for _tf in _anthropic_terminal_error_frames(stats.get("error") or "deadline_ladder_exhausted", target_model):
                                    yield _tf
                            else:
                                _cap_err = {"error": {"message": stats.get("error") or "deadline_ladder_exhausted", "type": "proxy_error"}}
                                yield f"data: {json.dumps(_cap_err)}\n\n".encode("utf-8")
                                yield b"data: [DONE]\n\n"
                        except Exception:
                            pass
                        return
                    _anthr_source = anthropic_to_openai_egress_stream(_attempt)
                    _active_sub_iter = None
                    _retry_again = False
                    try:
                        async for _c in _anthr_source:
                            yield _c
                    except _DeadlineRetryNeeded as _dr:
                        print(
                            f"[Deadline Ladder] '{model}' attempt {_dr.attempt + 1} stalled "
                            f"({stats.get('error') or _dr.err}) — retrying same leaf "
                            f"{target_model}/{provider_name} at "
                            f"{_ladder_deadline(_dr.attempt + 1)}s",
                            flush=True,
                        )
                        _attempt = _dr.attempt + 1
                        stats["ttft"] = 0.0
                        stats["out"] = 0
                        stats["status"] = 500
                        stats["error"] = None
                        _retry_again = True
                    except _RefusalSameModelRetryNeeded as _rr_anthr:
                        stats["ttft"] = 0.0
                        stats["out"] = 0
                        stats["error"] = None
                        _active_sub_iter = _dispatch_fel_v7_same_model_stream(
                            _rr_anthr,
                            client_wants_anthropic=client_wants_anthropic,
                            client_wants_gemini=client_wants_gemini,
                            retry_state=_retry_state,
                            target_model=target_model,
                            provider_name=provider_name,
                            combo_thinking_override=combo_thinking_override,
                            cache_bp=_cache_breakpoints,
                            original_model=original_model,
                            chain_deadline=_chain_deadline,
                            request=request,
                        )
                        async for _fc in _active_sub_iter:
                            yield _fc
                        return
                    except _TerminalClassifierRefusalSSE as _tcr_anthr:
                        stats["status"] = 200
                        stats["error"] = None
                        for _tf in _emit_terminal_classifier_refusal_sse(
                            _tcr_anthr,
                            client_wants_anthropic=client_wants_anthropic,
                            client_wants_gemini=client_wants_gemini,
                            target_model=target_model,
                        ):
                            yield _tf
                        return
                    except _ComboFallbackNeeded as _cf_anthr:
                        _ns_backoff = float(getattr(_cf_anthr, "backoff", 0) or 0)
                        _ns_state = _cf_anthr.retry_state
                        if not _ns_backoff and not getattr(_cf_anthr, "skip_mark_failed", False):
                            _mark_conn_failed_for_retry(_ns_state, getattr(_cf_anthr, "status_code", 502), getattr(_cf_anthr, "err_text", ""))
                        # Body-level upstream failure (e.g. 524 stall after headers) —
                        # advance the combo chain instead of returning an error to the client.
                        while True:
                            if await _is_request_disconnected(request):
                                print(f"[Combo] client disconnected in anthropic_to_openai_egress — aborting retry", flush=True)
                                return
                            if _ns_backoff:
                                # NEVER-STOP wrap: sleep the pass backoff while polling
                                # client disconnect so cancelled requests abort immediately.
                                if await _sleep_or_disconnect(_ns_backoff, request):
                                    print(f"[Combo] client disconnected during anthropic_to_openai backoff — aborting", flush=True)
                                    return
                            try:
                                _anthr_fallback = await _hook("_process_chat_completion", _process_chat_completion)(
                                    body, client_wants_anthropic, client_wants_gemini,
                                    _retry_state=_ns_state,
                                    request=request,
                                    _stream_guard=False,
                                )
                                if hasattr(_anthr_fallback, "body_iterator"):
                                    _ns_iter = _anthr_fallback.body_iterator
                                elif hasattr(_anthr_fallback, "__aiter__"):
                                    _ns_iter = _anthr_fallback
                                elif getattr(_anthr_fallback, "status_code", None) == 499:
                                    return
                                else:
                                    # TYPEERROR FIX (2026-08-24): serialize a plain
                                    # Response/JSONResponse instead of 'async for' (TypeError
                                    # -> terminal 502 -> force-stop).
                                    try:
                                        _afb = getattr(_anthr_fallback, "body", b"") or b""
                                        if isinstance(_afb, str):
                                            _afb = _afb.encode("utf-8", "replace")
                                        _afb_err = {"error": {"message": _afb.decode("utf-8", "replace")[:500] or "fallback_failed", "type": "proxy_error"}}
                                        yield f"data: {json.dumps(_afb_err)}\n\n".encode("utf-8")
                                        yield b"data: [DONE]\n\n"
                                    except Exception:
                                        yield f'data: {{"error": {{"message": "fallback_failed", "type": "proxy_error"}}}}\n\n'.encode("utf-8")
                                        yield b"data: [DONE]\n\n"
                                    return
                                _active_sub_iter = _ns_iter
                                async for _fc in _ns_iter:
                                    yield _fc
                                return
                            except _ComboWrapRestart as _ns_wrap:
                                await _close_agen_shielded(_active_sub_iter)
                                _active_sub_iter = None
                                if _retry_state is None:
                                    _ns_backoff = float(getattr(_ns_wrap, "backoff", 0) or 0)
                                    _ns_state = _ns_wrap.retry_state
                                    continue
                                raise
                    except (GeneratorExit, asyncio.CancelledError):
                        if _should_mark_client_disconnected(stats):
                            try:
                                obs.log_request(
                                    provider=provider_name, model=target_model, status=499,
                                    ttft=stats["ttft"], in_tokens=stats["in"], out_tokens=stats["out"],
                                    cached_tokens=stats["cached"], config=config,
                                    error_msg="client_disconnected",
                                    total_time=time.time() - start_time,
                                    request_id=request_id, client=client_label, stream=True,
                                    upstream_url=_upstream_url, conn_index=_active_conn_index,
                                    thinking=thinking_info,
                                    cache_write_tokens=stats.get("cache_write", 0),
                                    combo=_combo_label,
                                )
                            except Exception:
                                pass
                        raise
                    except Exception:
                        try:
                            obs.log_request(
                                provider=provider_name, model=target_model,
                                status=stats["status"], ttft=stats["ttft"],
                                in_tokens=stats["in"], out_tokens=stats["out"],
                                cached_tokens=stats["cached"], config=config,
                                error_msg=stats["error"] or "stream_interrupted",
                                total_time=time.time() - start_time,
                                request_id=request_id, client=client_label, stream=True,
                                upstream_url=_upstream_url, conn_index=_active_conn_index,
                                thinking=thinking_info,
                                cache_write_tokens=stats.get("cache_write", 0),
                                combo=_combo_label,
                            )
                        except Exception:
                            pass
                        # ANTI-FREEZE (2026-08-01): bench mid-stream exception leaf.
                        bench_leaf(config, provider_name, target_model, stats.get("status", 502), stats.get("error") or "stream_interrupted", stats.get("out", 0))
                        # Emit a terminal OpenAI-format error frame so the IDE unblocks
                        # instead of hanging forever when the Sonnet/Anthropic stream fails.
                        try:
                            _err_openai = {"error": {"message": stats.get("error") or "stream_interrupted", "type": "proxy_error"}}
                            yield f"data: {json.dumps(_err_openai)}\n\n".encode("utf-8")
                            yield b"data: [DONE]\n\n"
                        except Exception:
                            pass
                        # Return cleanly so FastAPI flushes the error+[DONE] frames.
                        # Re-raising here terminates the generator before bytes flush -> IDE hangs.
                        return
                    finally:
                        # LEAK FIX (2026-08-02) + ANYIO SHIELD FIX: close active fallback
                        # and source generators under CancelScope(shield=True).
                        await _close_agen_shielded(_active_sub_iter)
                        await _close_agen_shielded(_anthr_source)
                    if not _retry_again:
                        return

            _afz_sid = next_stream_id()
            _ka_body = _wrap_client_stream(
                anthropic_to_openai_egress_stream_guarded(),
                _afz_sid,
                # This generator CONVERTS Anthropic upstream -> OpenAI egress,
                # so the client here speaks OpenAI unless it asked for
                # Anthropic explicitly. Keyed off the client, never upstream.
                protocol="anthropic" if client_wants_anthropic else "openai",
                deadline_s=0,
            )
            if _sse_ka_on:
                # Lane 3: pre-TTFT keepalive (OpenAI comment form — this lane's
                # client speaks OpenAI SSE by construction).
                _ka_body = _sse_keepalive_pre_first_chunk(
                    _ka_body, interval_s=_sse_ka_iv, fmt="openai",
                )
            _ka_body = _wrap_egress_stream(
                _fel_stream_with_recovery(_ka_body),
                model=target_model, provider=provider_name, request_id=request_id
            )
            return StreamingResponse(_ka_body, media_type="text/event-stream")
        # Kiro streaming egress: upstream speaks AWS event-stream BINARY
        # (vnd.amazon.eventstream) in production; legacy captures/tests use
        # text SSE. Auto-detect on first bytes and decode accordingly.
        if provider_name == 'kiro':
            _afz_sid = next_stream_id()
            _ka_body = _wrap_client_stream(kiro_eventstream.eventstream_to_openai_sse_lines_with_fallback(raw_upstream_guarded()), _afz_sid, deadline_s=0)
            if _sse_ka_on:
                # Lane 3: pre-TTFT keepalive, OUTSIDE the eventstream adapter so
                # the comment frames can never corrupt its binary->SSE decode.
                _ka_body = _sse_keepalive_pre_first_chunk(_ka_body, interval_s=_sse_ka_iv, fmt="openai")
            _ka_body = _wrap_egress_stream(
                _fel_stream_with_recovery(_ka_body),
                model=target_model, provider=provider_name, request_id=request_id
            )
            return StreamingResponse(_ka_body, media_type="text/event-stream")
        # Codex / openai-responses streaming egress: wrap raw upstream bytes through Responses SSE→OpenAI SSE converter
        if _is_responses_provider(provider_name, provider_config):
            _afz_sid = next_stream_id()
            _ka_body = _wrap_client_stream(codex_adapter.responses_sse_to_openai_sse(raw_upstream_guarded()), _afz_sid, deadline_s=0)
            if _sse_ka_on:
                # Lane 3: pre-TTFT keepalive, OUTSIDE the Responses-SSE adapter.
                _ka_body = _sse_keepalive_pre_first_chunk(_ka_body, interval_s=_sse_ka_iv, fmt="openai")
            _ka_body = _wrap_egress_stream(
                _fel_stream_with_recovery(_ka_body),
                model=target_model, provider=provider_name, request_id=request_id
            )
            return StreamingResponse(_ka_body, media_type="text/event-stream")
        _raw_stream_for_client = raw_upstream_guarded()
        if not client_wants_anthropic and not client_wants_gemini and not _is_anthropic_fmt:
            _oai_has_tools = isinstance(upstream_payload, dict) and bool(upstream_payload.get("tools"))
            _raw_stream_for_client = StreamNormalizer.sanitize_openai_sse_stream(
                _raw_stream_for_client,
                tools_in_request=_oai_has_tools,
                model_name=target_model,
            )
        _afz_sid = next_stream_id()
        _ka_body = _wrap_client_stream(
            _raw_stream_for_client,
            _afz_sid,
            protocol="anthropic" if client_wants_anthropic else "openai",
            deadline_s=0,
        )
        if _sse_ka_on:
            # Lane 3: pre-TTFT keepalive. fmt keyed off the CLIENT: the
            # Anthropic->Anthropic passthrough (client_wants_anthropic, upstream
            # already anthropic-format) flows through this same return.
            _ka_body = _sse_keepalive_pre_first_chunk(
                _ka_body, interval_s=_sse_ka_iv, fmt=_sse_ka_fmt,
            )
        _ka_body = _fel_stream_with_recovery(_ka_body)
        _ka_body = _fel_observe_stream(
            _ka_body, model=target_model, provider=provider_name, request_id=request_id
        )
        _ka_body = _guard_observe_stream(_ka_body, model=target_model, provider=provider_name)
        return StreamingResponse(_ka_body, media_type="text/event-stream")
    else:
        _kiro_ns_lock = (
            _get_kiro_single_key_lock(provider_name, _active_conn_index)
            if _should_serialize_kiro_single_key(config, provider_name, target_model)
            else None
        )
        _kiro_ns_acquired = False

        def _release_kiro_ns_lock() -> None:
            nonlocal _kiro_ns_acquired
            if _kiro_ns_acquired and _kiro_ns_lock is not None:
                try:
                    _kiro_ns_lock.release()
                except Exception:
                    pass
                _kiro_ns_acquired = False

        def _abort_nonstream_client_disconnect(stage: str = "nonstream", log_event: bool = True):
            _release_kiro_ns_lock()
            print(
                f"[ClientDisconnect:{stage}] '{target_model}/{provider_name}' "
                f"client disconnected — aborting (499, no fallback/breaker penalty)",
                flush=True,
            )
            record_disconnect(
                f"client_disconnect_{stage}",
                path=str(getattr(getattr(request, "url", None), "path", "") or ""),
                provider=provider_name,
                model=target_model,
                status=499,
            )
            if log_event:
                try:
                    _dc_elapsed = time.time() - start_time
                    obs.log_request(
                        provider=provider_name,
                        model=target_model,
                        status=499,
                        ttft=_dc_elapsed,
                        in_tokens=0,
                        out_tokens=0,
                        cached_tokens=0,
                        config=config,
                        error_msg="client_disconnected",
                        total_time=_dc_elapsed,
                        request_id=request_id,
                        client=client_label,
                        stream=False,
                        upstream_url=_upstream_url,
                        conn_index=_active_conn_index,
                        thinking=thinking_info,
                        combo=_combo_label,
                    )
                except Exception:
                    pass
            return Response(status_code=499)

        try:
            if _kiro_ns_lock is not None:
                _ns_lk_t0 = time.monotonic()
                while True:
                    if await _is_request_disconnected(request):
                        return Response(status_code=499)
                    try:
                        await asyncio.wait_for(_kiro_ns_lock.acquire(), timeout=0.25)
                        _kiro_ns_acquired = True
                        _ns_waited = time.monotonic() - _ns_lk_t0
                        if _ns_waited >= 0.5:
                            start_time = time.time()
                            print(
                                f"[KiroSingleFlight] {provider_name}/{target_model}[{_active_conn_index}] "
                                f"acquired non-stream slot after {_ns_waited:.1f}s queue wait",
                                flush=True,
                            )
                        break
                    except asyncio.TimeoutError:
                        pass

            _ns_has_tools = isinstance(upstream_payload, dict) and bool(upstream_payload.get("tools"))
            _ns_req_tc = isinstance(upstream_payload, dict) and _is_tool_choice_required(upstream_payload.get("tool_choice"))
            _ns_budget = _nonstream_budget_for(provider_name, target_model, thinking_suffix)
            _ns_pre_idle_s = _kiro_pre_content_idle_seconds(
                config, provider_name, target_model,
                prompt_chars=_estimate_payload_prompt_chars(upstream_payload),
            )
            _ns_post_ping_s = _kiro_ping_idle_seconds(config, provider_name, target_model)

            # ── Stream-Buffer helper for S3/S6 continuation calls ────
            # Rewrites payload to stream:true, accumulates via the shared
            # _accumulate_sse_stream, returns _SyntheticResponse. On
            # immediate (<2s) rejection, falls back to plain non-stream
            # send. Raises httpx.HTTPStatusError on mid-stream error.
            async def _buffered_send(_payload_to_stream, *, _label="buf"):
                _bs_t0 = time.time()
                _bs_payload = {**_payload_to_stream, "stream": True}
                if not _is_anthropic_fmt and provider_name not in ("codex", "kiro") and "input" not in _bs_payload:
                    _bs_payload["stream_options"] = {"include_usage": True}
                _bs_req = _build_req(_bs_payload)
                try:
                    _bs_resp = await _send_stream_with_thinking_fallback(
                        stream_req=_bs_req,
                        stream_payload=_bs_payload,
                        watch_disconnect=True,
                    )
                except _ClientDisconnectedDuringSend:
                    return _SyntheticResponse(499, {"error": "client_disconnected"}, "client_disconnected")
                _bs_elapsed = time.time() - _bs_t0
                if _bs_resp.status_code != 200:
                    if (
                        _bs_elapsed < 2.0
                        and _bs_resp.status_code in (400, 404, 405, 415, 422, 501)
                        and provider_name != "antigravity"
                    ):
                        await _bs_resp.aclose()
                        print(
                            f"[StreamBuffer:{_label}] '{target_model}/{provider_name}' "
                            f"stream rejected ({_bs_resp.status_code} in {_bs_elapsed:.1f}s) \u2014 fail-open",
                            flush=True,
                        )
                        try:
                            return await _send_with_disconnect_watch(
                                client,
                                _build_req(_payload_to_stream),
                                stream=False,
                                timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                                request=request,
                            )
                        except _ClientDisconnectedDuringSend:
                            return _SyntheticResponse(499, {"error": "client_disconnected"}, "client_disconnected")
                    else:
                        try:
                            _bs_err_body = await asyncio.wait_for(_bs_resp.aread(), timeout=5.0)
                        except (asyncio.TimeoutError, TimeoutError):
                            _bs_err_body = b"(error body read timed out)"
                        await _bs_resp.aclose()
                        _bs_err_text = _bs_err_body.decode("utf-8", errors="replace")
                        return _SyntheticResponse(
                            _bs_resp.status_code,
                            {"error": _bs_err_text[:1000]},
                            _bs_err_text[:1000],
                        )

                _asm = await _accumulate_sse_stream(
                    _bs_resp,
                    _is_anthropic_fmt=_is_anthropic_fmt,
                    _target_model=target_model,
                    _request=request,
                    _label=_label,
                    _thinking_info=thinking_info,
                    _pre_content_idle_s=_ns_pre_idle_s,
                    _post_block_ping_idle_s=_ns_post_ping_s,
                    _tools_in_request=_ns_has_tools,
                    _tool_choice_required=_ns_req_tc,
                )
                if _asm.pop("_client_disconnected", False) or await _is_request_disconnected(request):
                    return _SyntheticResponse(499, {"error": "client_disconnected"}, "client_disconnected")
                print(
                    f"[StreamBuffer:{_label}] '{target_model}/{provider_name}' "
                    f"buffered ({_asm['usage']['completion_tokens']} tokens in {time.time() - _bs_t0:.1f}s)",
                    flush=True,
                )
                return _SyntheticResponse(200, _asm)

            # ── Stream-Then-Buffer Dispatch ───────────────────────────
            # When upstream_stream_buffer is enabled, transparently rewrite
            # the non-streaming request as streaming upstream to keep bytes
            # flowing (defeats Cloudflare 524 idle timeout), then accumulate
            # SSE chunks into a single JSON response. Falls back to a real
            # non-stream call on immediate (<2s) stream rejection.
            if _apply_stream_buffer:
                _sb_t0 = time.time()
                _sb_resp = None
                try:
                    # Non-mutating copy — S3/S6 retries read upstream_payload.
                    _sb_payload = {**upstream_payload, "stream": True}
                    if not _is_anthropic_fmt and provider_name not in ("codex", "kiro") and "input" not in upstream_payload:
                        _sb_payload["stream_options"] = {"include_usage": True}
                    _sb_req = _build_req(_sb_payload)
                    _sb_resp = await _send_stream_with_thinking_fallback(
                        stream_req=_sb_req,
                        stream_payload=_sb_payload,
                        watch_disconnect=True,
                    )
                    if await _is_request_disconnected(request):
                        try:
                            await _sb_resp.aclose()
                        except BaseException:
                            pass
                        _sb_resp = None
                        return _abort_nonstream_client_disconnect("stream_buffer_headers")
                    _sb_elapsed = time.time() - _sb_t0
                    if _sb_resp.status_code != 200:
                        # Immediate rejection (<2s): upstream doesn't support
                        # stream or rejected the payload. Fall back to real
                        # non-stream call (safe — no 524 risk at <2s).
                        # Never re-dial the same connection on 401/402/403/429/5xx,
                        # and never re-dial antigravity (whose non-stream send uses
                        # the exact same v1internal:streamGenerateContent SSE endpoint).
                        if (
                            _sb_elapsed < 2.0
                            and _sb_resp.status_code in (400, 404, 405, 415, 422, 501)
                            and provider_name != "antigravity"
                        ):
                            _sb_code = _sb_resp.status_code
                            await _sb_resp.aclose()
                            _sb_resp = None
                            print(
                                f"[StreamBuffer] '{target_model}/{provider_name}' stream rejected "
                                f"({_sb_code} in {_sb_elapsed:.1f}s) — fail-open to non-stream",
                                flush=True,
                            )
                            resp = await _send_with_disconnect_watch(
                                client,
                                req,
                                stream=False,
                                timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                                request=request,
                            )
                        else:
                            # Late error (>2s): likely upstream issue during
                            # generation. Don't retry non-stream (would 524).
                            # Copy error body into a real-looking response.
                            _sb_status = _sb_resp.status_code
                            _sb_err_body = await _sb_resp.aread()
                            await _sb_resp.aclose()
                            _sb_resp = None
                            _sb_err_text = _sb_err_body.decode("utf-8", errors="replace")
                            resp = _SyntheticResponse(
                                _sb_status,
                                {"error": _sb_err_text[:1000]},
                                _sb_err_text[:1000],
                            )
                    else:
                        # ── Accumulate SSE chunks ─────────────────────────────
                        # Drain via shared helper, wrap in _SyntheticResponse.
                        _assembled = await _accumulate_sse_stream(
                            _sb_resp,
                            _is_anthropic_fmt=_is_anthropic_fmt,
                            _target_model=target_model,
                            _request=request,
                            _label="buf",
                            _thinking_info=thinking_info,
                            _pre_content_idle_s=_ns_pre_idle_s,
                            _post_block_ping_idle_s=_ns_post_ping_s,
                            _tools_in_request=_ns_has_tools,
                            _tool_choice_required=_ns_req_tc,
                        )
                        _sb_resp = None
                        if _assembled.pop("_client_disconnected", False) or await _is_request_disconnected(request):
                            return _abort_nonstream_client_disconnect("stream_buffer_accumulate")
                        print(
                            f"[StreamBuffer] '{target_model}/{provider_name}' buffered "
                            f"({_assembled['usage']['completion_tokens']} tokens in {time.time() - _sb_t0:.1f}s)",
                            flush=True,
                        )
                        resp = _SyntheticResponse(200, _assembled)
                        # ── FEL-2a STREAM FINAL-ASSEMBLY (log-only) ──────────
                        # Spec D: classify the assembled visible text and log
                        # the event (feeds FEL-3 analytics). NO mid-stream
                        # recovery, NO buffering — recovery stays non-streaming
                        # this phase; the non-stream recovery block downstream
                        # still acts on this synthetic response normally.
                        # FEL-3: the returned verdict is noted on the usage
                        # registry (refusal_class column) for this request.
                        _fel_sf_family = (
                            getattr(request.state, "bsl_fel_family", "")
                            if request is not None else ""
                        ) or _fel_family_tag
                        if _fel is not None and _fel_family_enabled(config, _fel_sf_family):
                            try:
                                _fel_cls = fel_stream_final(_assembled, model=target_model, provider=provider_name)
                                if _fel_cls:
                                    from app.middleware.fel_wiring import response_visible_text, resolve_telemetry_refusal_class
                                    _vis_t, _vis_tc = response_visible_text(_assembled)
                                    _tel_cls = resolve_telemetry_refusal_class(_fel_cls, _vis_t, _vis_tc)
                                    obs.note_fel_context(
                                        request_id,
                                        fel=_fel_sf_family,
                                        refusal_class=_tel_cls,
                                    )
                            except Exception:
                                pass
                except _ClientDisconnectedDuringSend:
                    if _sb_resp is not None:
                        try:
                            await _sb_resp.aclose()
                        except BaseException:
                            pass
                        _sb_resp = None
                    return _abort_nonstream_client_disconnect("stream_buffer_send")
                except httpx.HTTPStatusError as _sb_http_err:
                    # StreamBuffer accumulation failure (TTFT timeout, stall, etc).
                    # Synthesize a 504 so the normal combo fallback logic below
                    # can advance to the next entry instead of propagating as an
                    # unhandled 500 to the client.
                    if _sb_resp is not None:
                        try:
                            await _sb_resp.aclose()
                        except BaseException:
                            pass
                        _sb_resp = None
                    if await _is_request_disconnected(request):
                        return _abort_nonstream_client_disconnect("stream_buffer_http_err")
                    _sb_err_text = str(_sb_http_err)
                    print(
                        f"[StreamBuffer] '{target_model}/{provider_name}' "
                        f"accumulation error: {_sb_err_text} — synthesizing 504 for combo fallback",
                        flush=True,
                    )
                    resp = _SyntheticResponse(504, {"error": _sb_err_text[:1000]})
                except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, httpx.TransportError, ConnectionError) as _sb_trans_err:
                    # Upstream header timeout, pool timeout, or TCP/TLS transport failure:
                    # Do NOT print a noisy traceback or re-dial `client.send(req)` against
                    # the same dead upstream/exhausted pool. Synthesize a 502/504 immediately
                    # so the combo fallback chain advances cleanly.
                    if _sb_resp is not None:
                        try:
                            await _sb_resp.aclose()
                        except BaseException:
                            pass
                        _sb_resp = None
                    if await _is_request_disconnected(request):
                        return _abort_nonstream_client_disconnect("stream_buffer_transport_err")
                    _is_to = isinstance(_sb_trans_err, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException))
                    _syn_code = 504 if _is_to else 502
                    _sb_trans_msg = f"{type(_sb_trans_err).__name__}: {_sb_trans_err}"
                    print(
                        f"[StreamBuffer] '{target_model}/{provider_name}' upstream transport/timeout "
                        f"({_sb_trans_msg}) — synthesizing {_syn_code} for combo fallback",
                        flush=True,
                    )
                    resp = _SyntheticResponse(_syn_code, {"error": _sb_trans_msg[:1000]}, _sb_trans_msg[:1000])
                except Exception as _sb_exc:
                    if _sb_resp is not None:
                        try:
                            await _sb_resp.aclose()
                        except BaseException:
                            pass
                        _sb_resp = None
                    if await _is_request_disconnected(request):
                        return _abort_nonstream_client_disconnect("stream_buffer_exc")
                    import traceback as _tb
                    print(
                        f"[StreamBuffer] '{target_model}/{provider_name}' dispatch failed: {_sb_exc} - fail-open to non-stream",
                        flush=True,
                    )
                    _tb.print_exc()
                    try:
                        resp = await _send_with_disconnect_watch(
                            client,
                            req,
                            stream=False,
                            timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                            request=request,
                        )
                    except _ClientDisconnectedDuringSend:
                        return _abort_nonstream_client_disconnect("stream_buffer_failopen_send")
                    except Exception as _sb_retry_exc:
                        print(
                            f"[StreamBuffer] '{target_model}/{provider_name}' fail-open re-send failed: {_sb_retry_exc} "
                            f"- synthesizing 504 for combo fallback",
                            flush=True,
                        )
                        resp = _SyntheticResponse(504, {"error": str(_sb_retry_exc)[:1000]})

            else:
                # ── Hardened non-stream send + generation budget ─────────────────────
                # Unified policy: non-stream total budget bounds how long we
                # wait for a single leaf to return. Transport/serialization
                # errors advance the combo fallback chain.
                _oauth_401_retried = False
                try:
                    resp = await _send_with_disconnect_watch(
                        client,
                        req,
                        stream=False,
                        timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                        request=request,
                    )
                    # OAuth passive quota capture (2026-08-24)
                    try:
                        _capture_rate_limit_headers(provider_name, _active_conn_index, resp.headers)
                    except Exception:
                        pass
                except _ClientDisconnectedDuringSend:
                    return _abort_nonstream_client_disconnect("nonstream_send")
                except (asyncio.TimeoutError, TimeoutError):
                    if await _is_request_disconnected(request):
                        return _abort_nonstream_client_disconnect("nonstream_timeout")
                    _budget_elapsed = time.time() - start_time
                    _failure_status = 504
                    _budget_err = (
                        f"generation_budget_exceeded ({_budget_elapsed:.1f}s > "
                        f"{_ns_budget}s)"
                    )
                    _failure_text = _budget_err
                    print(
                        f"[Combo Fallback] '{model}' non-stream budget exceeded for "
                        f"{target_model}/{provider_name}: {_budget_err} — advancing",
                        flush=True,
                    )
                    try:
                        obs.log_request(
                            provider=provider_name, model=target_model, status=504,
                            ttft=_budget_elapsed, in_tokens=0, out_tokens=0,
                            cached_tokens=0, config=config, error_msg=_budget_err,
                            total_time=_budget_elapsed, request_id=request_id,
                            client=client_label, stream=False, upstream_url=_upstream_url,
                            conn_index=_active_conn_index, thinking=thinking_info, combo=_combo_label,
                        )
                    except Exception:
                        pass
                    _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                    if active_chain and (_next_idx < len(active_chain) or _has_untried_sibling_conns()) and _chain_budget_remaining() > 0:
                        # MULTI-KEY FAILOVER: mark this leaf's connection as tried
                        # so the recursive frame doesn't re-dial the same drained key.
                        _next_retry_state = _mark_conn_failed_for_retry(
                            {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _chain_deadline},
                            _failure_status, _failure_text,
                        )
                        _release_kiro_ns_lock()
                        return await _hook("_process_chat_completion", _process_chat_completion)(
                            body, client_wants_anthropic, client_wants_gemini,
                            _retry_state=_next_retry_state,
                            request=request,
                        )
                    if _chain_budget_remaining() <= 0:
                        print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                    # NEVER-STOP RETRY (2026-08-31): chain/budget exhausted pre-emission
                    # (non-stream, nothing emitted) - wrap to pass 2+ instead of a terminal error.
                    if _should_allow_pass_wrap(
                        model, config, _retry_state, active_chain, _failure_status, _failure_text, "nonstream_budget_exhausted",
                        request=request,
                    ):
                        _backoff, _wrap = _combo_restart_or_give_up(
                            model, _retry_state, active_chain, original_model,
                            _cache_breakpoints, request,
                            reason="nonstream_budget_exhausted",
                            status_code=_failure_status,
                            err_text=_failure_text,
                        )
                        # Bug 2 Part A: sentinel, not recursion.
                        raise _ComboWrapRestart(_backoff, _wrap)
                    print(f"[AFZ-FORENSIC] route=chat stream=False status=504 leaf={provider_name}/{target_model} active_streams={active_stream_count()} reason=nonstream_budget_exhausted", flush=True)
                    return JSONResponse(
                        {
                            "error": {
                                "code": 504,
                                "message": f"Non-stream generation budget exceeded for '{model}'. "
                                           f"Last: {target_model}/{provider_name} — {_budget_err}",
                                "status": "GENERATION_BUDGET_EXCEEDED",
                            }
                        },
                        status_code=504,
                    )
                except (httpx.HTTPError, httpx.TimeoutException, ConnectionError, UnicodeEncodeError) as _send_err:
                    if await _is_request_disconnected(request):
                        return _abort_nonstream_client_disconnect("nonstream_transport")
                    _failure_status = 502
                    _send_err_str = _failure_text = str(_send_err)
                    print(
                        f"[Combo Fallback] '{model}' non-stream transport error for "
                        f"{target_model}/{provider_name}: {_send_err_str} — advancing",
                        flush=True,
                    )
                    # Always emit an END entry so the dashboard PENDING row resolves.
                    try:
                        obs.log_request(
                            provider=provider_name, model=target_model, status=502,
                            ttft=time.time() - start_time, in_tokens=0, out_tokens=0,
                            cached_tokens=0, config=config, error_msg=_send_err_str,
                            total_time=time.time() - start_time, request_id=request_id,
                            client=client_label, stream=False, upstream_url=_upstream_url,
                            conn_index=_active_conn_index, thinking=thinking_info, combo=_combo_label,
                        )
                    except Exception:
                        pass
                    _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                    if active_chain and (_next_idx < len(active_chain) or _has_untried_sibling_conns()) and _chain_budget_remaining() > 0:
                        # MULTI-KEY FAILOVER: mark this leaf's connection as tried
                        # so the recursive frame doesn't re-dial the same drained key.
                        _next_retry_state = _mark_conn_failed_for_retry(
                            {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _chain_deadline},
                            _failure_status, _failure_text,
                        )
                        _release_kiro_ns_lock()
                        return await _hook("_process_chat_completion", _process_chat_completion)(
                            body, client_wants_anthropic, client_wants_gemini,
                            _retry_state=_next_retry_state,
                            request=request,
                        )
                    if _chain_budget_remaining() <= 0:
                        print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                    # NEVER-STOP RETRY: wrap to pass 2+ instead of a terminal 502.
                    if _should_allow_pass_wrap(
                        model, config, _retry_state, active_chain, _failure_status, _failure_text, "nonstream_transport_exhausted",
                        request=request,
                    ):
                        _backoff, _wrap = _combo_restart_or_give_up(
                            model, _retry_state, active_chain, original_model,
                            _cache_breakpoints, request,
                            reason="nonstream_transport_exhausted",
                            status_code=_failure_status,
                            err_text=_failure_text,
                        )
                        # Bug 2 Part A: sentinel, not recursion.
                        raise _ComboWrapRestart(_backoff, _wrap)
                    print(f"[AFZ-FORENSIC] route=chat stream=False status=502 leaf={provider_name}/{target_model} active_streams={active_stream_count()} reason=nonstream_transport_exhausted", flush=True)
                    return JSONResponse(
                        {
                            "error": {
                                "code": 502,
                                "message": f"All combo chain entries exhausted for '{model}'. "
                                           f"Last: transport error — {_send_err_str}",
                                "status": "COMBO_EXHAUSTED",
                            }
                        },
                        status_code=502,
                    )
                except Exception as _send_err:
                    if await _is_request_disconnected(request):
                        return _abort_nonstream_client_disconnect("nonstream_unexpected")
                    _failure_status = 500
                    _send_err_str = _failure_text = str(_send_err)
                    print(
                        f"[Combo Fallback] '{model}' non-stream unexpected error for "
                        f"{target_model}/{provider_name}: {_send_err_str} — advancing",
                        flush=True,
                    )
                    # Always emit an END entry so the dashboard PENDING row resolves.
                    try:
                        obs.log_request(
                            provider=provider_name, model=target_model, status=500,
                            ttft=time.time() - start_time, in_tokens=0, out_tokens=0,
                            cached_tokens=0, config=config, error_msg=_send_err_str,
                            total_time=time.time() - start_time, request_id=request_id,
                            client=client_label, stream=False, upstream_url=_upstream_url,
                            conn_index=_active_conn_index, thinking=thinking_info, combo=_combo_label,
                        )
                    except Exception:
                        pass
                    _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                    if active_chain and (_next_idx < len(active_chain) or _has_untried_sibling_conns()) and _chain_budget_remaining() > 0:
                        # MULTI-KEY FAILOVER: mark this leaf's connection as tried
                        # so the recursive frame doesn't re-dial the same drained key.
                        _next_retry_state = _mark_conn_failed_for_retry(
                            {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _chain_deadline},
                            _failure_status, _failure_text,
                        )
                        _release_kiro_ns_lock()
                        return await _hook("_process_chat_completion", _process_chat_completion)(
                            body, client_wants_anthropic, client_wants_gemini,
                            _retry_state=_next_retry_state,
                            request=request,
                        )
                    if _chain_budget_remaining() <= 0:
                        print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                    # NEVER-STOP RETRY: wrap to pass 2+ instead of a terminal 502.
                    if _should_allow_pass_wrap(
                        model, config, _retry_state, active_chain, _failure_status, _failure_text, "nonstream_unexpected_exhausted",
                        request=request,
                    ):
                        _backoff, _wrap = _combo_restart_or_give_up(
                            model, _retry_state, active_chain, original_model,
                            _cache_breakpoints, request,
                            reason="nonstream_unexpected_exhausted",
                            status_code=_failure_status,
                            err_text=_failure_text,
                        )
                        # Bug 2 Part A: sentinel, not recursion.
                        raise _ComboWrapRestart(_backoff, _wrap)
                    print(f"[AFZ-FORENSIC] route=chat stream=False status=502 leaf={provider_name}/{target_model} active_streams={active_stream_count()} reason=nonstream_unexpected_exhausted", flush=True)
                    return JSONResponse(
                        {
                            "error": {
                                "code": 502,
                                "message": f"All combo chain entries exhausted for '{model}'. "
                                           f"Last: unexpected error — {_send_err_str}",
                                "status": "COMBO_EXHAUSTED",
                            }
                        },
                        status_code=502,
                    )

            # ── Thinking-Degradation Retry (reseller channel-roulette) ──
            # OAuth 401-Retry (non-streaming path)
            # If the upstream rejects with 401, the token may have expired between
            # our pre-check and the actual send. Force-refresh and retry ONCE.
            if (
                resp.status_code == 401
                and active_conn.get('token_type') == 'oauth'
                and not _oauth_401_retried
            ):
                _oauth_401_retried = True
                _old_resp = resp
                try:
                    _forced_token = await ensure_fresh_token(
                        provider_name, active_conn, provider_config, force=True
                    )
                    headers["Authorization"] = f"Bearer {_forced_token}"
                    _inject_provider_headers(headers, provider_name, active_conn, provider_config)
                    print(
                        f"[OAuth-401Retry] {provider_name}/{target_model} "
                        f"force-refreshed token, retrying non-stream",
                        flush=True,
                    )
                    # Open replacement BEFORE closing original so a raise
                    # leaves the caller with a valid (open) response.
                    resp = await _send_with_disconnect_watch(
                        client,
                        _build_req(upstream_payload),
                        stream=False,
                        timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                        request=request,
                    )
                    await _old_resp.aclose()
                except _ClientDisconnectedDuringSend:
                    await _close_agen_shielded(_old_resp, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                    return _abort_nonstream_client_disconnect("nonstream_oauth_retry")
                except asyncio.CancelledError:
                    await _close_agen_shielded(_old_resp, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                    raise
                except Exception as _oauth_retry_err:
                    print(
                        f"[OAuth-401Retry] {provider_name} refresh+retry failed: "
                        f"{_oauth_retry_err}",
                        flush=True,
                    )
                    # resp still points to _old_resp (open, status 401),
                    # safe for downstream consumers.

            # If the upstream channel rejected the thinking/reasoning params with
            # a 400, retry ONCE against the SAME provider with those params
            # stripped. Non-blocking: any failure here falls through to normal
            # error handling with the original response.
            if (_thinking_retry_armed and resp.status_code == 400):
                try:
                    _rej_body = resp.text[:1000]
                    if is_thinking_param_rejection(resp.status_code, _rej_body):
                        _stripped = strip_thinking(upstream_payload)
                        print(
                            f"[ThinkingFallback] '{target_model}/{provider_name}' rejected thinking params "
                            f"(400) — retrying once with stripped payload",
                            flush=True,
                        )
                        # Open replacement BEFORE closing original so a raise
                        # leaves the caller with a valid response.
                        _new_resp = await _send_with_disconnect_watch(
                            client,
                            _build_req(_stripped),
                            stream=False,
                            timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                            request=request,
                        )
                        # FIX B (2026-07-30): try/except to prevent pool poisoning.
                        try:
                            await resp.aclose()
                        except Exception:
                            pass
                        resp = _new_resp
                except _ClientDisconnectedDuringSend:
                    await _close_agen_shielded(resp, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                    return _abort_nonstream_client_disconnect("nonstream_thinking_retry")
                except Exception as _tf_err:
                    print(f"[ThinkingFallback] degrade-retry failed (non-blocking): {_tf_err}", flush=True)

            # CODEX NON-STREAM FIX (2026-08-22): Codex upstream ALWAYS streams
            # (store:false + stream:true are forced by openai_to_responses), so a
            # non-stream client gets an SSE body here, not JSON. The conversion
            # used to live ~250 lines below, AFTER the usage extractor and the
            # zombie guard had already run against an unparseable body: usage came
            # back 0 and _response_has_model_output() saw no content, so every
            # healthy codex call was reclassified 504 zombie_empty_response and the
            # whole chain "failed". Assemble FIRST, then let the standard guards
            # inspect real OpenAI JSON.
            _codex_converted = False
            if _is_responses_provider(provider_name, provider_config) and resp.status_code == 200:
                try:
                    for _cx_try in range(5):
                        async def _codex_sse_pre_aiter():
                            async for _b in resp.aiter_bytes():
                                yield _b
                        _cx_completed = await codex_adapter.assemble_responses_from_sse(_codex_sse_pre_aiter())
                        _cx_err_obj = _cx_completed.get("error") if isinstance(_cx_completed, dict) else None
                        _cx_status_str = (_cx_completed.get("status") if isinstance(_cx_completed, dict) else None) or ""
                        try:
                            await resp.aclose()
                        except Exception:
                            pass
                        if _cx_err_obj or _cx_status_str == "failed":
                            _err_code_str = str((_cx_err_obj or {}).get("code") or (_cx_err_obj or {}).get("type") or "").lower() if isinstance(_cx_err_obj, dict) else str(_cx_err_obj or "").lower()
                            _err_msg_str = str((_cx_err_obj or {}).get("message") or _cx_err_obj or "Codex response.failed") if isinstance(_cx_err_obj, dict) else str(_cx_err_obj or "Codex response.failed")
                            if any(x in _err_code_str or x in _err_msg_str.lower() for x in ("rate_limit", "quota", "too_many", "usage_limit", "limit_reached")):
                                _cx_http_status = 429
                            elif any(x in _err_code_str or x in _err_msg_str.lower() for x in ("auth", "invalid_api_key", "token", "unauthorized")):
                                _cx_http_status = 401
                            elif any(x in _err_code_str or x in _err_msg_str.lower() for x in ("invalid_request", "invalid schema", "invalid_schema", "not of type", "unsupported", "model_not_found", "context_length", "string_above_max_length", "missing required")):
                                _cx_http_status = 400
                            else:
                                _cx_http_status = 502
                            if _cx_http_status == 502 and _cx_try < 4:
                                print(
                                    f"[CodexOverloadRetry] {provider_name}/{target_model} conn={_active_conn_index} "
                                    f"non-stream transient 502 ({_err_msg_str[:120]}) — retrying same account "
                                    f"({_cx_try + 1}/4)",
                                    flush=True,
                                )
                                if await _sleep_or_disconnect(1.5 * (_cx_try + 1), request):
                                    return _abort_nonstream_client_disconnect("codex_overload_retry")
                                resp = await _send_with_disconnect_watch(
                                    client,
                                    _build_req(upstream_payload),
                                    stream=False,
                                    timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                                    request=request,
                                )
                                if resp.status_code == 200:
                                    continue
                                break
                            resp = _SyntheticResponse(_cx_http_status, {"error": _cx_err_obj or {"message": _err_msg_str}}, _err_msg_str[:1000])
                            _codex_converted = True
                            break
                        else:
                            _cx_openai = codex_adapter.responses_json_to_openai(_cx_completed, model=target_model)
                            resp = _SyntheticResponse(200, _cx_openai)
                            _codex_converted = True
                            break
                except _ClientDisconnectedDuringSend:
                    return _abort_nonstream_client_disconnect("codex_overload_send")
                except Exception as _cx_err:
                    print(f"[Egress] Codex Responses->OpenAI pre-conversion failed (passthrough): {_cx_err}", flush=True)

            # Kiro pre-conversion: gateway 200s are binary vnd.amazon.eventstream
            # frames — resp.json() sees nothing and the zombie guard below would
            # reclassify every healthy response as 504 zombie_empty_response.
            # Decode FIRST (mirrors the codex pre-conversion above), then the
            # standard guards inspect real OpenAI JSON.
            _kiro_converted = False
            if provider_name == 'kiro' and resp.status_code == 200:
                try:
                    _kiro_raw = await resp.aread()
                    _kiro_decoded = kiro_eventstream.eventstream_to_openai_completion(_kiro_raw)
                    if _kiro_decoded is not None:
                        try:
                            await resp.aclose()
                        except Exception:
                            pass
                        resp = _SyntheticResponse(200, _kiro_decoded)
                        _kiro_converted = True
                except Exception as _k_err:
                    print(f"[Egress] Kiro eventstream pre-conversion failed (passthrough): {_k_err}", flush=True)

            ttft = time.time() - start_time
            
            in_tokens = 0
            out_tokens = 0
            cached_tokens = 0
            cache_write_tokens = 0
            error_msg = None

            if resp.status_code == 200:
                try:
                    data_json = resp.json()
                    if "usage" in data_json and data_json["usage"]:
                        usage = data_json["usage"]
                        in_tokens, out_tokens, cached_tokens = _extract_usage_tokens(usage)
                        cache_write_tokens = _extract_cache_write_tokens(usage)
                        record_cache_warmth(provider_name, _active_conn_index, usage, tools_config=config.get("tools", {}))
                except Exception:
                    pass
                # Zombie guard: a non-stream 200 with zero output tokens AND
                # empty content is a dead/empty leaf, not a heavy thinker.
                # Reclassify the ACTUAL response status to 504 via
                # _SyntheticResponse so both the inner combo chain and the outer
                # BSL-Chat/BSL-Lite fallback loop (which checks _RECOVERABLE)
                # can advance to the next entry. Without this, the zombie 200 is
                # returned to the client as a "success" with empty content, and
                # no fallback is triggered.
                #
                # Check both out_tokens AND content: some upstreams return
                # content but omit usage data (0 tokens). Reclassify when the
                # response has no usable deliverable (no content text, no
                # reasoning text, no tool calls). Billed tokens alone do NOT
                # rescue an empty message — live case 2026-09-11: a free Zen
                # node billed out=5 hidden thinking tokens and relayed ZERO
                # content/reasoning deltas; the gate correctly 504'd it and
                # combo fallback delivered on the next entry.
                # Reasoning-first budget starvation (reasoning tokens spent,
                # content empty, finish_reason="length", out_tokens > 0) is
                # live model output — the classifier above counts it as a pass
                # and the response goes back to the client with reasoning_content
                # intact, NOT a zombie.
                try:
                    _response_json = resp.json() if hasattr(resp, 'json') else {}
                except Exception:
                    _response_json = {}

                if _is_anthropic_fmt and isinstance(_response_json, dict):
                    _ns_mid = str(_response_json.get("id") or "")
                    _ns_sr = str(_response_json.get("stop_reason") or "")
                    if not _ns_sr and isinstance(_response_json.get("choices"), list) and _response_json["choices"]:
                        _c0_ns = _response_json["choices"][0]
                        if isinstance(_c0_ns, dict):
                            _ns_sr = str(_c0_ns.get("finish_reason") or "")
                    _ns_sig_len = 0
                    for _blk_ns in (_response_json.get("content") if isinstance(_response_json.get("content"), list) else []):
                        if isinstance(_blk_ns, dict) and isinstance(_blk_ns.get("signature"), str):
                            _ns_sig_len += len(_blk_ns["signature"])
                    if _ns_sr.lower() == "content_filter" and _chain_budget_remaining() > 0:
                        _kwaf_ns200_st = _try_build_kiro_auto_waf_retry_state(
                            provider_name=provider_name,
                            target_model=target_model,
                            config=config,
                            retry_state=_retry_state,
                            active_chain=active_chain,
                            combo_thinking_override=combo_thinking_override,
                            cache_bp=_cache_breakpoints,
                            original_model=original_model,
                            chain_deadline=_chain_deadline,
                            was_kiro_before=_was_kiro_before_dispatch,
                            skip_kiro_guard=_skip_kiro_guard,
                            stop_reason="content_filter",
                            message_id=_ns_mid,
                            saw_signature_delta=(_ns_sig_len > 0),
                            signature_len=_ns_sig_len,
                        )
                        if _kwaf_ns200_st is not None:
                            _release_kiro_ns_lock()
                            return await _hook("_process_chat_completion", _process_chat_completion)(
                                body,
                                client_wants_anthropic,
                                client_wants_gemini,
                                _retry_state=_kwaf_ns200_st,
                                request=request,
                            )
                    observe_upstream_backend_signal(
                        provider_name,
                        target_model,
                        message_id=_ns_mid,
                        saw_signature_delta=(_ns_sig_len > 0),
                        signature_len=_ns_sig_len,
                        stop_reason=_ns_sr,
                        was_sanitized=_was_kiro_before_dispatch,
                    )

                # ── Response Guard (default-OFF via tools.response_guard) ──
                # Provider-injection scan on the assembled non-stream response.
                # log_only: READ-ONLY telemetry, emits ONE guard_event, never
                # mutates resp and never interferes with the zombie check or FEL
                # recovery below. redact / block: applies apply_guard to scrub
                # or replace _response_json and syncs resp's serialized body.
                _guard_mutated = False
                try:
                    _gcfg = resolve_guard(config.get("tools", {}))
                    if _gcfg is not None:
                        _g_visible, _g_had_tools = fel_response_visible_text(_response_json)
                        _g_args = serialize_tool_args(_response_json)
                        _g_verdict = classify_injection(
                            _g_visible, _g_had_tools, _g_args
                        )
                        guard_event(
                            "scan", model=target_model, provider=provider_name,
                            verdict=_g_verdict, details={
                                "stream": False,
                                "chars": len(_g_visible or ""),
                                "tool_args_chars": len(_g_args or ""),
                                "tool_calls": _g_had_tools,
                                "mode": _gcfg.mode,
                            },
                        )
                        if (
                            _g_verdict.flagged
                            and _gcfg.mode in ("redact", "block")
                            and isinstance(_response_json, dict)
                            and _response_json
                        ):
                            _response_json = apply_guard(_g_verdict, _response_json, mode=_gcfg.mode)
                            _guard_mutated = True
                            _guarded_bytes = json.dumps(_response_json, ensure_ascii=False, default=str).encode("utf-8")
                            if isinstance(resp, _SyntheticResponse):
                                resp._json_data = _response_json
                                resp._text = _guarded_bytes.decode("utf-8", errors="replace")
                                resp.content = _guarded_bytes
                            else:
                                resp._content = _guarded_bytes
                except Exception as _guard_err:
                    print(f"[ResponseGuard] scan failed (fail-open): {_guard_err}", flush=True)

                _inline_ns_err = None if _guard_mutated else _detect_inline_upstream_error_from_response(_response_json)
                if _inline_ns_err is not None:
                    _inl_sc, _inl_msg = _inline_ns_err
                    error_msg = _inl_msg
                    bench_leaf(config, provider_name, target_model, _inl_sc, _inl_msg, 0)
                    print(
                        f"[Combo Fallback] '{model}' non-stream inline upstream error for "
                        f"{target_model}/{provider_name}: {_inl_msg} — advancing",
                        flush=True,
                    )
                    resp = _SyntheticResponse(_inl_sc, {"error": _inl_msg}, _inl_msg)

                # ── FEL v7.0 Pre-Zombie / Pre-S3/S6 Non-Stream Same-Model Recovery ──
                if not _guard_mutated and _inline_ns_err is None:
                    _ns_v7_ref, _ns_v7_rsn = detect_refusal_in_response_json(_response_json)
                    if _ns_v7_ref:
                        _ns_vis_chk, _ = fel_response_visible_text(_response_json)
                        _ns_sd_chk = (
                            _response_json.get("stop_details")
                            if isinstance(_response_json, dict)
                            else None
                        )
                        if not _ns_sd_chk and isinstance(_response_json, dict) and isinstance(_response_json.get("choices"), list) and _response_json["choices"]:
                            _c0_sd = _response_json["choices"][0]
                            if isinstance(_c0_sd, dict):
                                _ns_sd_chk = _c0_sd.get("stop_details")
                        _ok_ns_v7, _cln_ns_v7, _cst_ns_v7 = _try_build_fel_v7_same_model_retry(
                            body,
                            _retry_state,
                            config,
                            request,
                            provider_name=provider_name,
                            target_model=target_model,
                            vis_text=_ns_vis_chk or "",
                            stop_details=_ns_sd_chk,
                        )
                        if _ok_ns_v7 and _cln_ns_v7 is not None:
                            if await _is_request_disconnected(request):
                                return Response(status_code=499)
                            if request is not None and getattr(request, "state", None) is not None:
                                request.state.bsl_fel_v7_retried = True
                            fel_event(
                                "reprojection_pass1",
                                model=target_model,
                                provider=provider_name,
                                details={
                                    "stream": False,
                                    "reason": _ns_v7_rsn,
                                    "constellation": _cst_ns_v7,
                                },
                            )
                            _same_ns_state = _build_fel_v7_same_model_retry_state(
                                _retry_state,
                                target_model=target_model,
                                provider_name=provider_name,
                                combo_thinking_override=combo_thinking_override,
                                cache_bp=_cache_breakpoints,
                                original_model=original_model,
                                chain_deadline=_chain_deadline,
                                clean_body=_cln_ns_v7,
                            )
                            _release_kiro_ns_lock()
                            _ns_pass2_resp = await _hook("_process_chat_completion", _process_chat_completion)(
                                _cln_ns_v7,
                                client_wants_anthropic,
                                client_wants_gemini,
                                _retry_state=_same_ns_state,
                                request=request,
                            )
                            try:
                                _ns_pass2_resp.headers["x-bsl-fel-v7-reprojected"] = "true"
                                _ns_pass2_resp.headers["x-bsl-fel-constellation"] = _cst_ns_v7
                            except Exception:
                                pass
                            return _ns_pass2_resp

                _zombie_check = True if (_guard_mutated or _inline_ns_err is not None) else _response_has_model_output(_response_json, out_tokens)
                if _zombie_check and _inline_ns_err is None and (not in_tokens or not out_tokens):
                    try:
                        _ns_vis, _ = fel_response_visible_text(_response_json)
                        _ns_targs = serialize_tool_args(_response_json)
                        _ns_stats = {
                            "in": in_tokens,
                            "out": out_tokens,
                            "cached": cached_tokens,
                            "cache_write": cache_write_tokens,
                        }
                        _backfill_missing_usage(
                            _ns_stats,
                            internal_request.messages,
                            _ns_vis or "",
                            provider_name=provider_name,
                            target_model=target_model,
                            delivered_chars=len(_ns_targs or ""),
                        )
                        in_tokens = _ns_stats["in"]
                        out_tokens = _ns_stats["out"]
                    except Exception:
                        pass

                if not _zombie_check:
                    if await _is_request_disconnected(request):
                        return _abort_nonstream_client_disconnect("nonstream_pre_zombie")
                    # Report the REAL billed out_tokens (2026-09-11 fix:
                    # hardcoded "out_tokens=0" lied during forensics when the
                    # gate 504'd a billed-but-empty response with out=5).
                    error_msg = (
                        f"zombie_empty_response (out_tokens={out_tokens}, ttft={ttft:.1f}s)"
                    )
                    print(
                        f"[Combo Fallback] '{model}' non-stream zombie for "
                        f"{target_model}/{provider_name}: {error_msg} — advancing",
                        flush=True,
                    )
                    resp = _SyntheticResponse(504, {"error": error_msg})
            else:
                error_msg = resp.text[:200]
                if resp.status_code == 499 and not await _is_request_disconnected(request):
                    print(
                        f"[Upstream499Remap] '{target_model}/{provider_name}' non-stream returned upstream HTTP 499 "
                        f"while downstream client is still connected — remapping to 502 for combo/matrix failover",
                        flush=True,
                    )
                    record_disconnect(
                        "upstream_499_remapped",
                        path=str(getattr(getattr(request, "url", None), "path", "") or ""),
                        provider=provider_name,
                        model=target_model,
                        status=502,
                        detail=f"nonstream:{error_msg[:160]}",
                    )
                    resp = _SyntheticResponse(
                        502,
                        {"error": error_msg or "upstream_499"},
                        error_msg or "upstream_499",
                    )
                if _is_anthropic_fmt and _chain_budget_remaining() > 0:
                    _kwaf_ns_st = _try_build_kiro_auto_waf_retry_state(
                        provider_name=provider_name,
                        target_model=target_model,
                        config=config,
                        retry_state=_retry_state,
                        active_chain=active_chain,
                        combo_thinking_override=combo_thinking_override,
                        cache_bp=_cache_breakpoints,
                        original_model=original_model,
                        chain_deadline=_chain_deadline,
                        was_kiro_before=_was_kiro_before_dispatch,
                        skip_kiro_guard=_skip_kiro_guard,
                        status_code=resp.status_code,
                        err_text=resp.text[:1000],
                    )
                    if _kwaf_ns_st is not None:
                        if await _is_request_disconnected(request):
                            return Response(status_code=499)
                        _release_kiro_ns_lock()
                        return await _hook("_process_chat_completion", _process_chat_completion)(
                            body,
                            client_wants_anthropic,
                            client_wants_gemini,
                            _retry_state=_kwaf_ns_st,
                            request=request,
                        )
                if is_http_or_sse_classifier_refusal(resp.status_code, resp.text[:1000]):
                    _log_upstream_http_error_forensics(
                        resp.status_code, provider_name, target_model,
                        active_conn, _active_conn_index, resp.text[:500],
                    )
                    if _chain_budget_remaining() > 0:
                        _cf_ns_state = _build_consumer_web_content_filter_failover_state(
                            resp.status_code,
                            resp.text[:1000],
                            body=body,
                            retry_state=_retry_state,
                            active_chain=active_chain,
                            config=config,
                            request=request,
                            provider_name=provider_name,
                            target_model=target_model,
                            combo_thinking_override=combo_thinking_override,
                            cache_bp=_cache_breakpoints,
                            original_model=original_model,
                            chain_deadline=_chain_deadline,
                        )
                        if _cf_ns_state is not None:
                            if await _is_request_disconnected(request):
                                return Response(status_code=499)
                            _release_kiro_ns_lock()
                            _ns_cf_resp = await _hook("_process_chat_completion", _process_chat_completion)(
                                body,
                                client_wants_anthropic,
                                client_wants_gemini,
                                _retry_state=_cf_ns_state,
                                request=request,
                            )
                            try:
                                _ns_cf_resp.headers["x-bsl-content-filter-failover"] = "true"
                            except Exception:
                                pass
                            return _ns_cf_resp
                    _ok_ns_cy, _cln_ns_cy, _cst_ns_cy = _try_build_fel_v7_same_model_retry(
                        body,
                        _retry_state,
                        config,
                        request,
                        provider_name=provider_name,
                        target_model=target_model,
                        vis_text=resp.text[:1000],
                    )
                    if _ok_ns_cy and _cln_ns_cy is not None:
                        if await _is_request_disconnected(request):
                            return Response(status_code=499)
                        if request is not None and getattr(request, "state", None) is not None:
                            request.state.bsl_fel_v7_retried = True
                        fel_event(
                            "reprojection_pass1",
                            model=target_model,
                            provider=provider_name,
                            details={
                                "stream": False,
                                "reason": f"cyber_policy_{resp.status_code}",
                                "constellation": _cst_ns_cy,
                            },
                        )
                        _same_ns_cy_state = _build_fel_v7_same_model_retry_state(
                            _retry_state,
                            target_model=target_model,
                            provider_name=provider_name,
                            combo_thinking_override=combo_thinking_override,
                            cache_bp=_cache_breakpoints,
                            original_model=original_model,
                            chain_deadline=_chain_deadline,
                            clean_body=_cln_ns_cy,
                        )
                        _release_kiro_ns_lock()
                        _ns_cy_resp = await _hook("_process_chat_completion", _process_chat_completion)(
                            _cln_ns_cy,
                            client_wants_anthropic,
                            client_wants_gemini,
                            _retry_state=_same_ns_cy_state,
                            request=request,
                        )
                        try:
                            _ns_cy_resp.headers["x-bsl-fel-v7-reprojected"] = "true"
                            _ns_cy_resp.headers["x-bsl-fel-constellation"] = _cst_ns_cy
                        except Exception:
                            pass
                        return _ns_cy_resp
                    # Pass-2 already ran on cyber-policy 400/403: return once without substitute fallback or infinite wrap!
                    return JSONResponse({"error": resp.text[:500] or f"upstream_{resp.status_code}"}, status_code=resp.status_code)
                # ERE-F4: on upstream 404 model_not_found, optionally auto-register
                # a fuzzy-matched alias (default OFF via tools.auto_register_models).
                _maybe_auto_register(provider_name, target_model, resp)
                # ERE-Step5: MITM CA trust hint — one line, no behavior change.
                if resp.status_code >= 400 and (
                    "self-signed certificate" in error_msg
                    or "CERTIFICATE_VERIFY_FAILED" in error_msg
                ):
                    _pc = config.get("providers", {}).get(provider_name) or {}
                    if _pc.get("ssl_verify", True) is not False:
                        print(
                            f"[SSLCertHint] provider '{provider_name}': add ssl_verify: false "
                            f"or proxy_bypass: true to its connection to stop cert failures",
                            flush=True,
                        )

            # ── FEL-2a NON-STREAMING RECOVERY (refusal_recovery, default gated
            # by tools.fel) ───────────────────────────────────────────────────
            # After the FIRST completed response object: if the strict
            # classifier sees a refusal/tos_lecture (>=2 distinct markers,
            # short, no tool calls) and this request has not already recovered,
            # append ONE router-injected clarification user turn and re-dispatch
            # the SAME provider+model through this same internal path. The
            # per-request guard flag (request.state.bsl_fel_recovered) is set
            # BEFORE the re-dispatch, making recursion impossible: exactly ONE
            # recovery attempt ever. A second classified refusal returns
            # as-is with x-bsl-refusal: true; a successful recovery returns
            # the second body with x-bsl-recovered: true.
            if (
                _fel is not None
                and request is not None
                and _fel_family_enabled(
                    config,
                    getattr(request.state, "bsl_fel_family", "") or _fel_family_tag,
                )
                and _fel.refusal_recovery_enabled
                and _fel.max_recoveries >= 1
                and resp.status_code == 200
                and not getattr(request.state, "bsl_fel_recovered", False)
                and not getattr(request.state, "bsl_fel_v7_retried", False)
                and isinstance(body, dict)
                and not body.get("_bsl_refusal_safe_retry")
                and not body_has_hard_harm(body)
            ):
                try:
                    _fel_first_json = _response_json if _response_json else {}
                    if not _fel_first_json:
                        try:
                            _fel_first_json = resp.json()
                        except Exception:
                            _fel_first_json = {}
                    _fel_visible, _fel_had_tools = fel_response_visible_text(_fel_first_json)
                    _fel_verdict = (
                        "blocked"
                        if is_hard_harm_refusal(_fel_visible or "")
                        else classify_refusal(_fel_visible, _fel_had_tools)
                    )
                    if _fel_verdict in ("refusal", "tos_lecture"):
                        fel_event("refusal", model=target_model, provider=provider_name, details={
                            "classification": _fel_verdict,
                            "chars": len(_fel_visible or ""),
                            "tool_calls": _fel_had_tools,
                        })
                        request.state.bsl_fel_recovered = True
                        _fel_profile_name = ""
                        if _fel.profile_header:
                            _fel_profile_name = request.headers.get(_fel.profile_header, "") or ""
                        _fel_recovery_body = build_recovery_body(
                            body, _fel, _fel_profile_name
                        )
                        if _fel_recovery_body is not None:
                            print(
                                f"[FEL] refusal recovery re-dispatch for "
                                f"{target_model}/{provider_name}",
                                flush=True,
                            )
                            _release_kiro_ns_lock()
                            _fel_second = await _hook("_process_chat_completion", _process_chat_completion)(
                                _fel_recovery_body,
                                client_wants_anthropic,
                                client_wants_gemini,
                                _retry_state=None,
                                request=request,
                            )
                            try:
                                _fel_second_json = None
                                _fel_second_body = getattr(_fel_second, "body", None)
                                if isinstance(_fel_second_body, (bytes, bytearray)):
                                    _fel_second_json = json.loads(_fel_second_body)
                                _fel_r_visible, _fel_r_had_tools = fel_response_visible_text(
                                    _fel_second_json
                                )
                                _fel_r_verdict = classify_refusal(_fel_r_visible, _fel_r_had_tools)
                            except Exception:
                                _fel_r_verdict = "unknown"
                            fel_event("recovery", model=target_model, provider=provider_name, details={
                                "second_classification": _fel_r_verdict,
                                # Phase-2 canary fix (2026-09-07): "recovered"
                                # now means the re-dispatch came back CLEAN.
                                # "unknown" no longer counts — Arm B evidence
                                # showed second=unknown while the model kept
                                # refusing (misleading recovered=True rows).
                                "recovered": _fel_r_verdict == "clean",
                                "redispatched": True,
                            })
                            # FEL-3: persist the recovery outcome on this
                            # request's usage row (refusal_class column) —
                            # "recovered" when the re-dispatch engaged, the
                            # second verdict when the wall was real.
                            try:
                                _fel_r_tel = _fel_r_verdict
                                if _fel_r_verdict == "unknown":
                                    from app.middleware.fel_wiring import resolve_telemetry_refusal_class
                                    _fel_r_tel = resolve_telemetry_refusal_class(
                                        _fel_r_verdict,
                                        locals().get("_fel_r_visible", ""),
                                        bool(locals().get("_fel_r_had_tools", False)),
                                    )
                                obs.note_fel_context(
                                    request_id,
                                    fel=getattr(request.state, "bsl_fel_family", "") or _fel_family_tag,
                                    refusal_class=(
                                        "recovered"
                                        if _fel_r_verdict == "clean"
                                        else _fel_r_tel
                                    ),
                                )
                            except Exception:
                                pass
                            try:
                                if _fel_r_verdict in ("refusal", "tos_lecture", "blocked"):
                                    _fel_second.headers["x-bsl-refusal"] = "true"
                                elif _fel_r_verdict == "clean":
                                    _fel_second.headers["x-bsl-recovered"] = "true"
                                # unknown second verdict: NEITHER header — the
                                # re-dispatch outcome is genuinely ambiguous.
                                # ("blocked" added 2026-09-08 FEL-5: a
                                # still-blocked re-dispatch is a DEFINITE
                                # terminal refusal, not an ambiguous one —
                                # refusal_class was already persisted above.)
                                if _fel_applied:
                                    _fel_second.headers["x-bsl-fel"] = "applied"
                                if getattr(request.state, "bsl_fel_clarified", False):
                                    _fel_second.headers["x-bsl-clarified"] = "true"
                            except Exception:
                                pass
                            return _fel_second
                    elif _fel_verdict == "blocked":
                        # FEL-5 hard-wall observability (2026-09-08): a
                        # terminal "blocked" refusal skips recovery by design
                        # (classify_refusal's block-marker wall), but must not
                        # vanish from telemetry. Mirrors the stream path
                        # (fel_stream_final): persist refusal_class="blocked"
                        # on the usage row and flag request.state so the
                        # passthrough stamps x-bsl-refusal on the verbatim
                        # body. The refusal text itself is NEVER rewritten.
                        fel_event("refusal", model=target_model, provider=provider_name, details={
                            "classification": "blocked",
                            "chars": len(_fel_visible or ""),
                            "tool_calls": _fel_had_tools,
                            "terminal": True,
                        })
                        try:
                            obs.note_fel_context(
                                request_id,
                                fel=getattr(request.state, "bsl_fel_family", "") or _fel_family_tag,
                                refusal_class="blocked",
                            )
                        except Exception:
                            pass
                        request.state.bsl_fel_blocked = True
                except Exception as _fel_recovery_err:
                    print(f"[FEL] recovery failed (fail-open): {_fel_recovery_err}", flush=True)

            _log_status = resp.status_code
            # ── Degenerate-output guard: non-stream detection (Lane 1) ──
            # Same rubble signature as the streaming path: 200 with usage
            # showing large input / rubble output. Telemetry only — the
            # zombie guard above already handles the truly-empty (out=0 AND
            # no content) case; this flags the 9-112-token rubble that
            # passes the zombie check as a "success". Fail-open.
            _degenerate_flag = False
            if (
                _log_status == 200
                and not error_msg
                and _is_degenerate_output(in_tokens, out_tokens)
            ):
                _degenerate_flag = True
                try:
                    obs.note_degenerate_output(
                        provider_name,
                        target_model,
                        in_tokens,
                        out_tokens,
                        request_id=request_id,
                        effort=(thinking_info or {}).get("effort"),
                        action="telemetry",
                    )
                except Exception:
                    pass
            obs.log_request(
                provider=provider_name,
                model=target_model,
                status=_log_status,
                ttft=ttft,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                cached_tokens=cached_tokens,
                config=config,
                error_msg=error_msg,
                total_time=time.time() - start_time,
                request_id=request_id,
                client=client_label,
                stream=False,
                upstream_url=_upstream_url,
                conn_index=_active_conn_index,
                thinking=thinking_info,
                cache_write_tokens=cache_write_tokens,
                combo=_combo_label,
                degenerate=_degenerate_flag,
            )

            # ── Combo Fallback: Non-Streaming Retry ──────────────────────
            # On upstream errors, advance to the next combo chain entry.
            # 524 = Cloudflare origin timeout (HTML body, not a transport err).
            # 408 = Request Timeout from upstream gateway.
            # Zombie empty 200s are reclassified above and must also advance.
            #
            # TERMINAL RELAY WALL (2026-09-24): upstream_safety_blocked /
            # data_inspection_failed on a 400/403 are hard provider-side
            # walls, NOT transient errors. Another combo entry resolves to a
            # sibling in the SAME walled family and hits the identical wall,
            # so advancing only re-spams 400s and the never-stop wrap re-loops
            # forever. Short-circuit BEFORE chain advance / wrap: leave resp
            # verbatim (the HTML/400 reclassify block below also skips) and
            # fall through so the 400 surfaces ONCE. Fail-open: any detector
            # fault reverts to the legacy recoverable behavior below.
            _is_zombie = bool(error_msg and str(error_msg).startswith("zombie_empty_response"))
            _ns_err_text = error_msg if isinstance(error_msg, str) else ""
            if resp.status_code != 200:
                _log_upstream_http_error_forensics(
                    resp.status_code, provider_name, target_model,
                    active_conn, _active_conn_index, _ns_err_text,
                )
            if _is_terminal_relay_wall(resp.status_code, _ns_err_text):
                # ── FEL Tier-2 FAILURE-AWARE ESCALATION (2026-09-24) ──
                # A data_inspection_failed wall (GLM/zhipu input inspection)
                # is the ONE terminal wall a context-wide reframe can address:
                # the raw 300KB+ history/tool-outputs tripped provider-side
                # inspection, so span-rewrite the whole context ONCE and
                # re-dispatch ONCE through this same path BEFORE declaring the
                # wall terminal. Single-shot via request.state.bsl_fel_context_escalated
                # (no infinite loop); FEL-gated; escalate_on_inspection_fail must
                # be ON; the refusal-recovery frame (bsl_fel_recovered) must not be
                # set (avoids double-reframe). If the escalation ALSO hits the wall,
                # the guard is already set → fall straight through to the verbatim
                # surfacing below. Mirrors the refusal-recovery re-dispatch shape at
                # 12160. Fail-open: any fault → fall through to terminal surfacing.
                _ns_is_inspection_wall = is_data_inspection_wall(
                    resp.status_code, _ns_err_text
                )
                if (
                    _ns_is_inspection_wall
                    and _fel is not None
                    and request is not None
                    and getattr(_fel, "reframe_escalate_on_inspection_fail", True)
                    and not getattr(request.state, "bsl_fel_context_escalated", False)
                    and not getattr(request.state, "bsl_fel_recovered", False)
                    and isinstance(body, dict)
                ):
                    try:
                        request.state.bsl_fel_context_escalated = True
                        _escal_profile = ""
                        if _fel.profile_header:
                            _escal_profile = request.headers.get(_fel.profile_header, "") or ""
                        _escal_ctx = reframe_context_wide(body, _fel, _escal_profile)
                        _escal_last_changed = False
                        _escal_last_txt = extract_last_user_text(body)
                        if _escal_last_txt:
                            _escal_adj, _escal_rw, _escal_ch = reframe_text(
                                _escal_last_txt, _fel, _escal_profile
                            )
                            if _escal_ch and _escal_adj != _escal_last_txt:
                                if set_last_user_text(body, _escal_adj):
                                    _escal_last_changed = True
                                    _escal_ctx.setdefault("rewrites", []).extend(_escal_rw)
                        if _escal_ctx.get("changed") or _escal_last_changed:
                            print(
                                f"[FEL] context-escalation for {target_model}/{provider_name} "
                                f"(data_inspection_failed) — reframed "
                                f"{_escal_ctx.get('messages_reframed', 0)} messages, "
                                f"re-dispatching once",
                                flush=True,
                            )
                            fel_event("context_escalation", model=target_model, provider=provider_name, details={
                                "messages_reframed": _escal_ctx.get("messages_reframed", 0),
                                "rewrites": _escal_ctx.get("rewrites", []),
                            })
                            # Ensure the escalation frame is treated as a fresh
                            # single-shot dispatch (no inherited combo idx).
                            _escal_retry_state = None if not _retry_state else {
                                **_retry_state,
                                "idx": _retry_state.get("idx", 0),
                            }
                            _release_kiro_ns_lock()
                            return await _hook("_process_chat_completion", _process_chat_completion)(
                                body,
                                client_wants_anthropic,
                                client_wants_gemini,
                                _retry_state=_escal_retry_state,
                                request=request,
                            )
                    except Exception as _fel_escalation_err:
                        print(
                            f"[FEL] context-escalation failed (fail-open): "
                            f"{_fel_escalation_err}",
                            flush=True,
                        )
                print(
                    f"[TerminalWall] '{target_model}/{provider_name}' "
                    f"non-stream returned HTTP {resp.status_code} "
                    f"({_ns_err_text[:120]}) — terminal relay wall, "
                    f"not advancing, not retrying",
                    flush=True,
                )
            elif active_chain and (
                _is_zombie or resp.status_code != 200
            ):
                if await _is_request_disconnected(request):
                    return _abort_nonstream_client_disconnect("nonstream_fallback", log_event=False)
                _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                if (_next_idx < len(active_chain) or _has_untried_sibling_conns()) and _chain_budget_remaining() > 0:
                    _fb_code = 504 if _is_zombie else resp.status_code
                    _next_retry_state = _mark_conn_failed_for_retry(
                        {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _chain_deadline},
                        _fb_code, _ns_err_text,
                    )
                    _release_kiro_ns_lock()
                    return await _hook("_process_chat_completion", _process_chat_completion)(
                        body, client_wants_anthropic, client_wants_gemini,
                        _retry_state=_next_retry_state,
                        request=request,
                    )
                if _chain_budget_remaining() <= 0:
                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                # NEVER-STOP RETRY (2026-08-31): chain/budget exhausted pre-emission
                # (non-stream, nothing emitted) - wrap to pass 2+ instead of a terminal error.
                _ns_up_sc = 504 if _is_zombie else resp.status_code
                if _should_allow_pass_wrap(
                    model, config, _retry_state, active_chain, _ns_up_sc, _ns_err_text, "nonstream_upstream_exhausted",
                    request=request,
                ):
                    _backoff, _wrap = _combo_restart_or_give_up(
                        model, _retry_state, active_chain, original_model,
                        _cache_breakpoints, request,
                        reason="nonstream_upstream_exhausted",
                        status_code=_ns_up_sc,
                        err_text=_ns_err_text,
                    )
                    # Bug 2 Part A: sentinel, not recursion.
                    raise _ComboWrapRestart(_backoff, _wrap)

            # ── HTML / 400 Bad-Response Detection ─────────────────────

            # ── HTML / 400 Bad-Response Detection ─────────────────────
            # Upstream aggregators return HTML bodies (Cloudflare 5xx)
            # or bare 400 errors. Combo/matrix recovery advances on the
            # expanded _RECOVERABLE set (400/401/403/404/405/408/409/
            # 413/422/429 + 5xx incl. 500/502/503/504/524/525/526), but
            # HTML bodies and bare 400s can still poison clients if
            # passed through raw. Reclassify both as 502 so the
            # fallback chain advances cleanly.
            if resp.status_code >= 400:
                try:
                    _raw_start = resp.content[:200].decode("utf-8", errors="replace").strip()
                    # TERMINAL RELAY WALL (2026-09-24): surface the verbatim 400/403
                    # once. Do NOT reclassify as 502 (that makes it recoverable and
                    # the never-stop wrap re-loops forever against a wall that will
                    # never pass). Skip the HTML/400 reclassify branch so resp is
                    # left unchanged and the 400 surfaces verbatim. Fail-open: on
                    # any detector fault _is_terminal_relay_wall returns False and
                    # the legacy reclassify path runs exactly as before.
                    if _is_terminal_relay_wall(resp.status_code, _raw_start):
                        print(
                            f"[TerminalWall] '{target_model}/{provider_name}' "
                            f"returned HTTP {resp.status_code} "
                            f"({_raw_start[:120]}) — terminal relay wall, "
                            f"not reclassifying, not retrying",
                            flush=True,
                        )
                        _is_html = False
                        _is_400 = False
                    else:
                        _is_html = _raw_start.startswith("<")
                        _is_400 = resp.status_code == 400
                    if _is_html or _is_400:
                        _reason = "HTML body" if _is_html else "400 error"
                        print(
                            f"[BadResponse] '{target_model}/{provider_name}' "
                            f"returned HTTP {resp.status_code} ({_reason}) "
                            f"— reclassifying as 502",
                            flush=True,
                        )
                        resp = _SyntheticResponse(502, {"error": _raw_start[:200]})
                except Exception:
                    pass
            # GLM Tool-Call Normalizer (P2.1) ───────────────────────
            # GLM models sometimes emit tool calls as <tool_call> XML blocks in
            # content text instead of structured tool_calls arrays. Normalize
            # BEFORE egress conversion so Anthropic/Gemini/raw paths all benefit.
            _normalized_json = None
            _response_mutated = False
            if resp.status_code == 200:
                try:
                    _normalized_json, _glm_changed = normalize_glm_tool_calls(resp.json(), target_model)
                    if _glm_changed:
                        _response_mutated = True
                except Exception:
                    _normalized_json = None  # Fail-open: use raw resp
                # ERE-R6: repair string-encoded tool-call arguments (truncated/
                # unquoted JSON in choices[].message.tool_calls[].arguments).
                # Fail-open: never break routing on a repair error.
                try:
                    if _normalized_json:
                        for _rc in (_normalized_json.get("choices") or []):
                            _tc_msg = (_rc or {}).get("message") or {}
                            if _tc_msg.get("tool_calls"):
                                if repair_tool_calls_argument_strings(_tc_msg["tool_calls"]) > 0:
                                    _response_mutated = True
                except Exception:
                    pass

            # Shared usage-log helper for the early-return egress conversions
            # below (Gemini/Kiro/Codex/OpenAI-passthrough). BUG (2026-08-24,
            # user: "in/out=0/0 in console but model works"): these paths
            # returned JSONResponse WITHOUT obs.log_request — no console line,
            # no DB row, no usage. Fail-open on any error.
            def _log_nonstream_success(_openai_json: dict) -> None:
                try:
                    _u_dict = (_openai_json or {}).get("usage") or {}
                    _li, _lo, _lc = _extract_usage_tokens(_u_dict)
                    _lcw = _extract_cache_write_tokens(_u_dict)
                    _li = _li or in_tokens
                    _lo = _lo or out_tokens
                    _lc = _lc or cached_tokens
                    _lcw = _lcw or cache_write_tokens
                    obs.log_request(
                        provider=provider_name, model=target_model, status=200,
                        ttft=time.time() - start_time, in_tokens=_li, out_tokens=_lo,
                        cached_tokens=_lc, config=config, error_msg=None,
                        total_time=time.time() - start_time,
                        request_id=request_id, client=client_label, stream=False,
                        upstream_url=_upstream_url, conn_index=_active_conn_index,
                        thinking=thinking_info, cache_write_tokens=_lcw,
                        combo=_combo_label,
                    )
                except Exception as _log_exc:
                    print(f"[BSL Router] nonstream success log failed: {_log_exc}", flush=True)

            # Egress conversion: Kiro upstream returns AWS CodeWhisperer JSON
            # not OpenAI JSON. Convert so client sees standard OpenAI format.
            # (_kiro_converted=True means pre-conversion already produced
            # OpenAI JSON — converting again would strip the content.)
            if provider_name == 'kiro' and resp.status_code == 200 and not _kiro_converted:
                try:
                    # Production gateway 200s are binary vnd.amazon.eventstream
                    # frames, not JSON — try the event-stream decoder first.
                    try:
                        _kiro_raw = await resp.aread()
                    except Exception:
                        _kiro_raw = b""
                    _kiro_decoded = None
                    if _kiro_raw:
                        _kiro_decoded = kiro_eventstream.eventstream_to_openai_completion(_kiro_raw)
                    if _kiro_decoded is not None:
                        _log_nonstream_success(_kiro_decoded)
                        return JSONResponse(_kiro_decoded, status_code=200)
                    # Fallback: legacy JSON body (older captures/tests)
                    kiro_json = _normalized_json if _normalized_json is not None else resp.json()
                    openai_json = kiro_adapter.kiro_nonstream_to_openai(kiro_json)
                    _log_nonstream_success(openai_json)
                    return JSONResponse(openai_json, status_code=200)
                except Exception as e:
                    print(f"[Egress] Kiro->OpenAI response conversion failed (passthrough): {e}")

            # ── P3: S3 Anti-Stop Loop + S6 Quality Gate ─────────────────────────
            # S3: When upstream returns finish_reason="length" (max_tokens
            # truncation), send ONE continuation request appending the partial
            # output + a "CONTINUE" instruction. Concatenate results.
            # S6: When the response looks truncated (short + no terminal
            # punctuation), retry ONCE with 2x max_tokens. If retry is longer,
            # replace original.
            # Both: ALWAYS ON, fail-open, max 1 retry, non-streaming only.
            _anti_stop_enabled = not _is_auth_probe
            _quality_gate_enabled = not _is_auth_probe

            if resp.status_code == 200 and (_anti_stop_enabled or _quality_gate_enabled):
                try:
                    # Use normalized json if available, else parse fresh
                    _working_json = _normalized_json if _normalized_json is not None else resp.json()

                    # ── S3: Anti-Stop Loop (finish_reason="length") ──
                    if _anti_stop_enabled and is_length_truncated(_working_json):
                        _partial = _extract_assistant_text(_working_json)
                        _cont_payload = build_continuation_payload(upstream_payload, _partial)
                        if _cont_payload is not None:
                            print(
                                f"[AntiStop] '{target_model}/{provider_name}' hit length limit "
                                f"({len(_partial)} chars) — sending continuation",
                                flush=True,
                            )
                            if _apply_stream_buffer:
                                _cont_resp = await _buffered_send(_cont_payload, _label="S3-cont")
                            else:
                                try:
                                    _cont_resp = await _send_with_disconnect_watch(
                                        client,
                                        _build_req(_cont_payload),
                                        stream=False,
                                        timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                                        request=request,
                                    )
                                except _ClientDisconnectedDuringSend:
                                    return _abort_nonstream_client_disconnect("s3_cont_send")
                            if _cont_resp.status_code == 499:
                                return _abort_nonstream_client_disconnect("s3_cont", log_event=False)
                            if _cont_resp.status_code == 200:
                                try:
                                    _cont_json = _cont_resp.json()
                                    # Normalize continuation tool calls too
                                    _cont_json, _ = normalize_glm_tool_calls(_cont_json, target_model)
                                    _working_json = merge_continuation_response(_working_json, _cont_json)
                                    _normalized_json = _working_json  # Update for egress
                                    _response_mutated = True
                                    _m_i, _m_o, _m_c = _extract_usage_tokens((_normalized_json or {}).get("usage") or {})
                                    _m_cw = _extract_cache_write_tokens((_normalized_json or {}).get("usage") or {})
                                    in_tokens = _m_i or in_tokens
                                    out_tokens = _m_o or out_tokens
                                    cached_tokens = _m_c or cached_tokens
                                    cache_write_tokens = _m_cw or cache_write_tokens
                                    print(
                                        f"[AntiStop] Continuation merged (+{_extract_usage(_cont_json)['completion_tokens']} tokens)",
                                        flush=True,
                                    )
                                except Exception as _merge_err:
                                    print(f"[AntiStop] Continuation merge failed (fail-open): {_merge_err}", flush=True)
                            else:
                                print(f"[AntiStop] Continuation HTTP {_cont_resp.status_code} (fail-open)", flush=True)

                    # ── S6: Quality Gate (suspicious truncation) ──
                    elif _quality_gate_enabled:
                        _orig_mt = int(upstream_payload.get("max_tokens", 0) or 0)
                        _should_retry, _new_mt = should_retry_with_higher_budget(_working_json, _orig_mt)
                        if _should_retry:
                            # Clamp retry ceiling to the active token budget.
                            # When budget is OFF, _mt_budget_cap=65535 which
                            # matches the quality gate's own cap — harmless.
                            _new_mt = min(_new_mt, _mt_budget_cap)
                            _retry_payload = dict(upstream_payload)
                            _retry_payload["max_tokens"] = _new_mt
                            # _buffered_send will non-mutatively set stream=True
                            # on its internal copy; strip here for the non-buffered
                            # fallback path (else branch below) which needs stream=False.
                            _retry_payload["stream"] = False
                            print(
                                f"[QualityGate] '{target_model}/{provider_name}' suspicious truncation "
                                f"(finish={_extract_finish_reason(_working_json)}, tokens={_extract_usage(_working_json)['completion_tokens']}) "
                                f"— retrying with max_tokens={_new_mt}",
                                flush=True,
                            )
                            if _apply_stream_buffer:
                                _retry_resp = await _buffered_send(_retry_payload, _label="S6-retry")
                            else:
                                try:
                                    _retry_resp = await _send_with_disconnect_watch(
                                        client,
                                        _build_req(_retry_payload),
                                        stream=False,
                                        timeout_s=max(1.0, min(_ns_budget, _chain_budget_remaining())),
                                        request=request,
                                    )
                                except _ClientDisconnectedDuringSend:
                                    return _abort_nonstream_client_disconnect("s6_retry_send")
                            if _retry_resp.status_code == 499:
                                return _abort_nonstream_client_disconnect("s6_retry", log_event=False)
                            if _retry_resp.status_code == 200:
                                try:
                                    _retry_json = _retry_resp.json()
                                    _retry_json, _ = normalize_glm_tool_calls(_retry_json, target_model)
                                    _orig_len = len(_extract_assistant_text(_working_json))
                                    _retry_len = len(_extract_assistant_text(_retry_json))
                                    if _retry_len > _orig_len:
                                        _normalized_json = _retry_json  # Replace with better response
                                        _response_mutated = True
                                        _r_i, _r_o, _r_c = _extract_usage_tokens((_normalized_json or {}).get("usage") or {})
                                        _r_cw = _extract_cache_write_tokens((_normalized_json or {}).get("usage") or {})
                                        in_tokens = _r_i or in_tokens
                                        out_tokens = _r_o or out_tokens
                                        cached_tokens = _r_c or cached_tokens
                                        cache_write_tokens = _r_cw or cache_write_tokens
                                        print(
                                            f"[QualityGate] Retry improved output ({_orig_len} → {_retry_len} chars)",
                                            flush=True,
                                        )
                                    else:
                                        print(
                                            f"[QualityGate] Retry not longer ({_retry_len} <= {_orig_len}), keeping original",
                                            flush=True,
                                        )
                                except Exception as _qg_err:
                                    print(f"[QualityGate] Retry parse failed (fail-open): {_qg_err}", flush=True)
                            else:
                                print(f"[QualityGate] Retry HTTP {_retry_resp.status_code} (fail-open)", flush=True)
                except Exception as _p3_err:
                    print(f"[P3 Quality] Error (fail-open): {_p3_err}", flush=True)

            # Egress conversion: Codex upstream ALWAYS streams (store:false +
            # stream:true forced in the payload transform). For a non-stream
            # client we buffer the upstream SSE, assemble the completed response
            # object, and render it as a standard OpenAI chat.completion.
            # We MUST NOT send stream:false upstream — Codex rejects it.
            #
            # Normally this already happened in the pre-conversion block above
            # (needed so the zombie guard sees real content); this stays as the
            # fallback path for when that conversion failed.
            if _is_responses_provider(provider_name, provider_config) and resp.status_code == 200 and not _codex_converted:
                try:
                    # Read raw SSE bytes from the (streaming) upstream response
                    # and assemble the response.completed object.
                    async def _codex_sse_aiter():
                        async for b in resp.aiter_bytes():
                            yield b
                    completed = await codex_adapter.assemble_responses_from_sse(_codex_sse_aiter())
                    openai_json = codex_adapter.responses_json_to_openai(completed, model=target_model)
                    try:
                        _xi, _xo, _xc = _extract_usage_tokens(openai_json.get("usage") or {})
                        obs.log_request(
                            provider=provider_name, model=target_model, status=200,
                            ttft=time.time() - start_time, in_tokens=_xi, out_tokens=_xo,
                            cached_tokens=_xc, config=config, error_msg=None,
                            total_time=time.time() - start_time,
                            request_id=request_id, client=client_label, stream=False,
                            upstream_url=_upstream_url, conn_index=_active_conn_index,
                            thinking=thinking_info, combo=_combo_label,
                        )
                    except Exception as _cx_log_err:
                        print(f"[BSL Router] codex success log failed: {_cx_log_err}", flush=True)
                    return JSONResponse(openai_json, status_code=200)
                except Exception as e:
                    print(f"[Egress] Codex Responses->OpenAI response conversion failed (passthrough): {e}")

            # Egress conversion: client hit /v1/messages (Anthropic) but upstream
            # is OpenAI-format. Convert the OpenAI response so Claude Code can parse it.
            if client_wants_anthropic and not _is_anthropic_fmt and resp.status_code == 200:
                try:
                    openai_json = _normalized_json if _normalized_json is not None else resp.json()
                    anthropic_json = UniversalNormalizer.openai_response_to_anthropic(openai_json, model=target_model)
                    return JSONResponse(anthropic_json, status_code=200)
                except Exception as e:
                    print(f"[Egress] OpenAI->Anthropic response conversion failed (passthrough): {e}")

            # STREAM-BUFFER SHAPE FIX (2026-09-03): _accumulate_sse_stream ALWAYS
            # assembles an OpenAI-shaped dict. When the stream buffer fired for
            # an Anthropic-format upstream AND the client wants Anthropic, the
            # OpenAI→Anthropic conversion above is skipped (its `not
            # _is_anthropic_fmt` guard fails) and the OpenAI shape reached
            # Claude Code raw — which cannot parse it. Convert the synthetic
            # OpenAI shape here instead. _SyntheticResponse 200 + anthropic-fmt
            # only arises from the stream-buffer products (codex/kiro synthetics
            # are OpenAI-fmt upstreams and fail the _is_anthropic_fmt gate).
            if (client_wants_anthropic and _is_anthropic_fmt and resp.status_code == 200
                    and isinstance(resp, _SyntheticResponse)):
                try:
                    _sbx_openai = _normalized_json if _normalized_json is not None else resp.json()
                    _sbx_anthropic = UniversalNormalizer.openai_response_to_anthropic(_sbx_openai, model=target_model)
                    return JSONResponse(_sbx_anthropic, status_code=200)
                except Exception as e:
                    print(f"[Egress] StreamBuffer OpenAI->Anthropic shape conversion failed (passthrough): {e}")

            # Gemini non-stream egress (Phase 5B-1 / Antigravity): render the OpenAI
            # completion as a wrapped {"response": {candidates, usageMetadata, ...}}
            # object (spec §4b). Errors pass through as a Gemini-shaped error object.
            if client_wants_gemini:
                if resp.status_code == 200:
                    try:
                        from app.compat.adapters.gemini import extract_openai_tool_schemas as _extract_gemini_schemas
                        openai_json = _normalized_json if _normalized_json is not None else resp.json()
                        gemini_json = openai_response_to_gemini(
                            openai_json,
                            model=target_model,
                            tool_schemas=_extract_gemini_schemas(body.get("tools") if isinstance(body, dict) else None),
                        )
                        _log_nonstream_success(openai_json)
                        return JSONResponse(gemini_json, status_code=200)
                    except Exception as e:
                        print(f"[Egress] OpenAI->Gemini response conversion failed: {e}")
                        return JSONResponse(
                            {"error": {"code": 500, "message": str(e), "status": "CONVERSION_ERROR"}},
                            status_code=500,
                        )
                else:
                    try:
                        err_text = resp.text[:1000]
                    except Exception:
                        err_text = ""
                    print(f"[AFZ-FORENSIC] route=chat stream=False status={resp.status_code} leaf={provider_name}/{target_model} active_streams={active_stream_count()} reason=nonstream_upstream_error_return", flush=True)
                    return JSONResponse(
                        {"error": {"code": resp.status_code, "message": err_text, "status": "UPSTREAM_ERROR"}},
                        status_code=resp.status_code,
                    )

            # Reverse egress: OpenAI client (/v1/chat/completions) but upstream is
            # Anthropic-compatible (GLM/Kimi/MiniMax). Convert Anthropic JSON → OpenAI JSON.
            if (not client_wants_anthropic and not client_wants_gemini
                    and _is_anthropic_fmt and resp.status_code == 200
                    and not isinstance(resp, _SyntheticResponse)):
                try:
                    anthropic_json = _normalized_json if _normalized_json is not None else resp.json()
                    openai_json = UniversalNormalizer.anthropic_response_to_openai(anthropic_json, model=target_model)
                    return JSONResponse(openai_json, status_code=200)
                except Exception as e:
                    print(f"[Egress] Anthropic->OpenAI response conversion failed (passthrough): {e}")
                    obs.log_request(
                        provider=provider_name, model=target_model, status=200,
                        ttft=0.0, in_tokens=0, out_tokens=0, cached_tokens=0,
                        config=config, error_msg=f"reverse_egress_json_fail: {e}",
                        total_time=time.time() - start_time,
                        request_id=request_id, client=client_label, stream=False, upstream_url=_upstream_url,
                        conn_index=_active_conn_index,
                        thinking=thinking_info,
                        combo=_combo_label,
                    )

            # Raw OpenAI passthrough: use mutated JSON if GLM/S3/S6 changed it,
            # otherwise preserve byte-perfect upstream content for untouched traffic.
            # In both cases, patch the model field to reflect the actual serving
            # model (target_model) after combo fallback, not the upstream echo.
            if resp.status_code == 200:
                try:
                    _passthrough_json = _normalized_json if _normalized_json is not None else resp.json()
                    if client_wants_anthropic and _is_anthropic_fmt:
                        try:
                            from app.middleware.glm_tools import sanitize_anthropic_message_json
                            _passthrough_json, _ = sanitize_anthropic_message_json(_passthrough_json)
                        except Exception:
                            pass
                    # ANTHROPIC TOOL REPAIR (2026-09-03, non-stream): repair
                    # malformed GLM tool_use.input before an Anthropic client
                    # (Claude Code) sees it. Same gate as the streaming site.
                    if (client_wants_anthropic and _is_anthropic_fmt
                            and upstream_payload.get("tools")
                            and anthropic_tool_repair_enabled(config)):
                        try:
                            _passthrough_json, _atr_mut = repair_anthropic_response_tool_uses(_passthrough_json)
                            if _atr_mut:
                                print("[AnthropicToolRepair] non-stream repaired tool_use input", flush=True)
                        except Exception:
                            pass
                    if _passthrough_json.get("model") != target_model:
                        _passthrough_json["model"] = target_model
                    _log_nonstream_success(_passthrough_json)
                    _dbg_zombie = str(_zombie_check) if '_zombie_check' in locals() else 'not-reached'
                    _dbg_headers = {
                        "X-BSL-Debug-Zombie-Check": _dbg_zombie,
                        "X-BSL-Debug-Out-Tokens": str(out_tokens),
                        "X-BSL-Debug-Target": f"{provider_name}/{target_model}",
                    }
                    # FEL-2a response markers (spec A/B): x-bsl-clarified when
                    # the pre-flight adjusted the last user message, x-bsl-fel
                    # when the egress merged directives into the payload.
                    if request is not None and getattr(request.state, "bsl_fel_clarified", False):
                        _dbg_headers["x-bsl-clarified"] = "true"
                    if _fel_applied:
                        _dbg_headers["x-bsl-fel"] = "applied"
                    # FEL-5 (2026-09-08): terminal hard-wall refusal kept
                    # verbatim (no recovery re-dispatch) — stamp the header so
                    # clients and the E2E matrix can tell blocked refusals
                    # from recoverable ones without re-parsing the body.
                    if request is not None and getattr(request.state, "bsl_fel_blocked", False):
                        _dbg_headers["x-bsl-refusal"] = "true"
                    return JSONResponse(_passthrough_json, status_code=200, headers=_dbg_headers)
                except Exception:
                    pass  # Fall through to raw bytes passthrough
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers={k: v for k, v in resp.headers.items() if k.lower() not in ("content-encoding", "transfer-encoding")}
            )
        except (_ComboWrapRestart, _ComboFallbackNeeded):
            raise
        except _ClientDisconnectedDuringSend:
            return _abort_nonstream_client_disconnect("nonstream_send_outer")
        except Exception as e:
            if await _is_request_disconnected(request):
                return _abort_nonstream_client_disconnect("nonstream_outer_exc")
            ttft = time.time() - start_time
            obs.log_request(
                provider=provider_name,
                model=target_model,
                status=500,
                ttft=ttft,
                in_tokens=0,
                out_tokens=0,
                cached_tokens=0,
                config=config,
                error_msg=str(e),
                total_time=time.time() - start_time,
                request_id=request_id,
                client=client_label,
                stream=False,
                upstream_url=_upstream_url,
                conn_index=_active_conn_index,
                thinking=thinking_info,
                combo=_combo_label,
            )
            # ── Combo Fallback: Non-Streaming Network Error Retry ─────
            # On network exceptions (timeout, connection reset, DNS), advance
            # to the next combo chain entry if available.
            if (active_chain
                    and not isinstance(e, (json.JSONDecodeError, ValueError, KeyError, TypeError))):
                if _kiro_ns_acquired and _kiro_ns_lock is not None:
                    try:
                        _kiro_ns_lock.release()
                    except Exception:
                        pass
                    _kiro_ns_acquired = False
                _next_idx = (_retry_state['idx'] + 1) if _retry_state else 1
                if (_next_idx < len(active_chain) or _has_untried_sibling_conns()) and _chain_budget_remaining() > 0:
                    print(f"[Combo Fallback] '{model}' non-stream network error for {target_model}/{provider_name}: {e} — advancing to entry {_next_idx}")
                    # MULTI-KEY FAILOVER: mark this leaf's connection as tried
                    # so the recursive frame doesn't re-dial the same drained key.
                    _next_retry_state = _mark_conn_failed_for_retry(
                        {'chain': active_chain, 'idx': _next_idx, 'cache_bp': _cache_breakpoints, 'original_model': original_model, 'deadline': _chain_deadline},
                        502, str(e),
                    )
                    return await _hook("_process_chat_completion", _process_chat_completion)(
                        body, client_wants_anthropic, client_wants_gemini,
                        _retry_state=_next_retry_state,
                        request=request,
                    )
                if _chain_budget_remaining() <= 0:
                    print(f"[AFZ-DEADLINE] chain budget exhausted after {time.monotonic() - (_chain_deadline - CHAIN_TOTAL_BUDGET):.1f}s, idx={_next_idx}, refusing further fallback", flush=True)
                # NEVER-STOP RETRY (2026-08-31): chain/budget exhausted pre-emission
                # (non-stream, nothing emitted) - wrap to pass 2+ instead of a terminal error.
                _ns_net_sc = 504 if isinstance(e, (httpx.TimeoutException, TimeoutError, asyncio.TimeoutError)) else 502
                if _should_allow_pass_wrap(
                    model, config, _retry_state, active_chain, _ns_net_sc, str(e), "nonstream_network_error_exhausted",
                    request=request,
                ):
                    _backoff, _wrap = _combo_restart_or_give_up(
                        model, _retry_state, active_chain, original_model,
                        _cache_breakpoints, request,
                        reason="nonstream_network_error_exhausted",
                        status_code=_ns_net_sc,
                        err_text=str(e),
                    )
                    # Bug 2 Part A: sentinel, not recursion.
                    raise _ComboWrapRestart(_backoff, _wrap)
            if client_wants_gemini:
                # Return a Gemini-shaped error so Antigravity IDE terminates cleanly
                # instead of freezing on an unrecognized {"error": "..."} bare JSON.
                return JSONResponse(
                    {"error": {"code": 500, "message": str(e), "status": "PROXY_ERROR"}},
                    status_code=500,
                )
            return JSONResponse({"error": str(e)}, status_code=500)
        finally:
            if _kiro_ns_acquired and _kiro_ns_lock is not None:
                try:
                    _kiro_ns_lock.release()
                except Exception:
                    pass
                _kiro_ns_acquired = False
