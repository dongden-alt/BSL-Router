import sys as _sys
import os as _os_module
import os  # bare alias required by _git_version() (os.path)
# Force UTF-8 stdout/stderr on Windows (default cp1252 chokes on non-ASCII
# in upstream error messages, user code snippets, Chinese chars, etc.)
if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(_sys.stderr, "reconfigure"):
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Anchor project root to __file__ so the script works from ANY working directory.
# Without this, running `python /path/to/bsl-router/app/main.py` from a CWD
# outside the project fails with ModuleNotFoundError: No module named 'app'.
_project_root = _os_module.path.dirname(_os_module.path.abspath(__file__))
if _project_root not in _sys.path:
    _sys.path.insert(0, _project_root)

# Bug 3 (2026-09-29): anchor config.yaml to the repo root so test runs and
# scripts launched from any CWD never read/write a foreign config.yaml.
# Override with BSL_CONFIG_PATH for test isolation (conftest.py sets this).
_REPO_ROOT = _os_module.path.dirname(_project_root)
_CONFIG_YAML_PATH = _os_module.environ.get(
    "BSL_CONFIG_PATH",
    _os_module.path.join(_REPO_ROOT, "config.yaml"),
)

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse, Response, HTMLResponse
from fastapi.staticfiles import StaticFiles
import httpx
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional
from starlette.background import BackgroundTask
import asyncio
import codecs
import copy
import re
import unicodedata
import yaml
import json
import time
import uuid
import math
import hashlib
from datetime import datetime
from pathlib import Path as _Path
import secrets as _secrets
import socket as _socket
import threading as _threading
from app.models import MitmRuntimeStatus
from app.oauth import (
    oauth_router,
    _oauth_states,
    _exchange_authorization_code,
    _complete_connection,
    _loopback_callback_page,
    OAUTH_PROVIDERS,
    ensure_fresh_token,
    consume_oauth_state,
    OAuthStateError,
    _GROK_CLI_VERSION,
    _GROK_CLI_CLIENT_IDENTIFIER,
    _GROK_CLI_USER_AGENT,
)
from app.utils.google_cloudcode_egress import build_google_egress_client, rotate_google_ip_cache
from app.compat.adapters import antigravity_upstream as _ag_upstream_contract
# The unified App Integration targets the current Desktop Cloud Code identity.
_ag_upstream_contract.ANTIGRAVITY_UPSTREAM_UA = "antigravity/hub/2.33.0 windows/amd64"
from app.normalizer import UniversalNormalizer
from app.middleware.caching import PromptCachingAdapter, pick_warmest_connection, propagate_prompt_cache_key, record_cache_warmth
from app.scouts.vision import polyfill_vision, VisionPolyfillFailed
from app.scouts.docs_parser import parse_documents
from app.middleware.compaction import apply_compaction, apply_stepped_observation_masking, _count_tokens
from app.middleware.kiro_filter_guard import apply_kiro_egress_guards
from app.middleware.efficiency import inject_turn_consolidation, inject_tool_batching, inject_tool_batching_tail
from app.middleware.bsl_chat_router import _get_bsl_cfg, route_bsl_chat, _extract_route
from app.middleware.bsl_lite_router import route_bsl_lite
from app.middleware.bsl_agentic_router import route_bsl_agentic
from app.middleware.bsl_agentic_ultra_router import route_bsl_agentic_ultra
from app.middleware.bsl_agentic_max_router import route_bsl_agentic_max
from app.middleware.bsl_orchestrator_engine import (
    AmbiguousPhase,
    build_balanced_plan,
    finish_phase,
    phase_headers,
)
from app.middleware.stream_guard import StreamEmissionState, is_scaffolding_only
from app.middleware.thinking_fallback import (
    is_thinking_param_rejection,
    payload_has_thinking,
    strip_thinking,
)
import app.observability as obs
from app.utils.model_resolver import resolve_active_connection, reset_provider_round_robin_state
from app.utils.model_resolver import set_affinity_hook as _set_affinity_hook
from app import oauth_antiban as _oauth_antiban

# OAuth anti-ban: session-sticky account affinity pre-filter inside the shared
# resolver. Registered once at import; the hook itself is fail-open and no-ops
# when no session key is published for the current request context.
_set_affinity_hook(_oauth_antiban.resolver_affinity_hook)
from app.circuit_breaker import init_breaker, reconfigure_breaker, get_breaker
from app.antifreeze import (
    next_stream_id,
    register_stream,
    unregister_stream,
    force_stop_all,
    active_stream_count,
    bench_leaf,
    stream_deadline,
    afz_guard,
    STREAM_HARD_DEADLINE_SECONDS,
)

# ── Agent Compatibility Layer (Phase 2-7) ──
from app.compat import get_profile, is_anthropic_compatible, ToolLedger
from app.middleware.response_format_guard import inject_json_instruction, has_response_format
from app.middleware.glm_tools import normalize_glm_tool_calls, inject_glm_language_forcing
from app.middleware.tool_arg_repair import repair_tool_calls_argument_strings
from app.middleware.glm_parallel_guard import apply_glm_parallel_guard
from app.middleware.gemini_last_role import ensure_gemini_last_role
from app.middleware.anthropic_tools import (
    AnthropicStreamLifecycleTracker,
    AnthropicStreamToolGuard,
    anthropic_tool_repair_enabled,
    repair_anthropic_response_tool_uses,
)
from app.middleware.agentrouter_policy import (
    _is_agentrouter_family,
    agentrouter_nfkd_transcode,
)
from app.middleware.quality import (
    is_length_truncated,
    build_continuation_payload,
    build_continuation_stream_payload,
    merge_continuation_response,
    should_retry_with_higher_budget,
    StreamTruncationDetector,
    _extract_assistant_text,
    _extract_usage,
    _extract_finish_reason,
    should_splice_continuation,
    TRANSPORT_DIED_PARTIAL_FLAG,
)
from app.middleware.normalizer_shadow import endpoint_dialect, shadow_run  # N2 (default OFF)
from app.middleware.fel_wiring import (  # FEL-2a (default OFF — tools.fel.enabled)
    apply_fel_directives,
    build_recovery_body,
    classify_refusal,
    clarity_preprocess,
    detect_family,
    extract_last_user_text,
    fel_event,
    resolve_fel,
    reframe_text,
    reframe_context_wide,
    is_data_inspection_wall,
    select_profile,
    set_last_user_text,
)
from app.middleware.faithful_execution import build_directives
from app.middleware.fel_wiring import (  # local alias — visible-text extractor
    response_visible_text as fel_response_visible_text,
)
from app.middleware.fel_wiring import fel_stream_final  # stream final-assembly log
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
    is_recoverable_cyber_policy_error,
    is_uncensored_abliterated_model,
    messages_have_recent_refusal,
    reproject_exchange_for_same_model_acceptance,
    should_hold_precommit_body,
)
from app.middleware.response_guard import (  # provider-injection guard (default OFF — tools.response_guard)
    resolve_guard,
    classify_injection,
    serialize_tool_args,
    apply_guard,
    guard_event,
    read_guard_events_summary,
    clear_guard_events,
    ResponseGuardObserver,
)
from app.compat.reasoning_policy import (
    get_policy as get_reasoning_policy,
    apply_thinking_to_anthropic_payload,
    strip_thinking_from_messages,
    cap_effort_for_input_size,
    is_degenerate_output as _is_degenerate_output,
    degenerate_guard_config as _degenerate_guard_config,
    canonical_model_id as _canonical_model_id,
    DEGENERATE_EFFORT_CAP,
    DEGENERATE_GUARD_MODELS_DEFAULT,
    DEGENERATE_INPUT_TOKEN_FLOOR,
    DEGENERATE_OUTPUT_TOKEN_CEILING,
)
# Single reasoning writer. Replaces the former in-line regex cascade AND
# the parallel apply_thinking_to_anthropic_payload path, which the cascade
# silently overwrote on every request.
from app.compat.families import resolve_thinking, matches_contract
from app.compat.stream_normalizer import StreamNormalizer
from app.compat.responses_api import ResponsesConverter
from app.utils.url_normalization import (
    build_custom_models_probe_url,
    build_custom_text_upstream_url,
    normalize_custom_text_provider_urls,
)
from app.compat.adapters import (
    unwrap_request as gemini_unwrap_request,
    is_antigravity as is_antigravity_request,

    gemini_request_to_openai,
    openai_chunk_to_gemini,
    openai_response_to_gemini,
    sse_data as gemini_sse_data,
    SSE_DONE as GEMINI_SSE_DONE,
    build_response_headers as gemini_response_headers,
)
from app.middleware.dedup_viewfile import dedup_viewfile_pairs
from app import kiro_adapter
from app import kiro_eventstream
from app import codex_adapter
from app.model_discovery import discover_models, clear_discovery_cache
import fnmatch

from app.services.upstream_headers import (  # noqa: E402
    _STEALTH_USER_AGENTS,
    _auth_headers_for_key,
    _inject_provider_headers,
    _opencode_identity_headers,
    _parse_retry_after_header,
    _request_has_prior_assistant_turns,
    _strip_bsl_identity_headers,
)

# Timeout/budget policy, SSE keepalive, cancel-shielding, FEL/guard observers & error classifiers extracted to app/services/stream_pipeline.py (Phase 3 Step 3.5)


# NOTE: _resolve_combo_chain_segment used to be defined here. It now lives in
# app.routing.combo_resolver and is imported below under the same private name
# (see the combo_resolver import block). The old definition was left in place
# during the R2 extraction but was dead: the import further down rebinds the
# name, so all 5 call sites already resolved to the extracted version.

# Reasoning effort/budget helpers now live with the family contracts so
# the contract modules can use them without importing main (circular).
# Re-exported here under their original private names because existing
# tests and call sites import them from app.main.
from app.compat.families._effort import (  # noqa: E402
    apply_gpt5_reasoning_controls as _apply_gpt5_reasoning_controls,
    coerce_effort as _coerce_effort,
    budget_tokens as _budget_tokens,
    claude_modern_thinking as _claude_modern_thinking,
)


from app.config_state import (  # noqa: E402
    get_config as cs_get_config,
    replace_config,
    init_config,
    get_mutable_config,
    _CONFIG_WRITE_LOCK as cs_write_lock,
    _YAML_LOADER as _CS_YAML_LOADER,
    _YAML_DUMPER as _CS_YAML_DUMPER,
)
from app.security.pool_auth import (  # noqa: E402
    make_pool_auth_middleware,
    PoolAuthASGIMiddleware,
)
from app.security.gateway_guard import (  # noqa: E402
    GatewayGuardASGIMiddleware,
)
from app.routing.model_normalizer import maybe_fuzzy_normalize_model  # noqa: E402
from app.routing.combo_resolver import (  # noqa: E402
    resolve_combo_alias_redirect,
    resolve_combo,
    advance_combo_retry,
    expand_chain_for_retries,
    resolve_alias,
    find_provider_for_model,
    find_providers_for_model,
    build_not_found_error,
    build_ambiguous_model_error,
    resolve_combo_chain_segment as _resolve_combo_chain_segment,
)
from app.core.loop_watchdog import (  # noqa: E402
    disconnect_telemetry as _disconnect_telemetry,
    loop_watchdog as _loop_watchdog,
    record_disconnect as _record_disconnect,
)
from app.core.middleware import (  # noqa: E402
    AdminAuthASGIMiddleware,
    _ADMIN_SESSION_TTL,
    _PUBLIC_PATHS,
    _PUBLIC_PREFIXES,
    _admin_sessions,
    _create_admin_session,
    _invalidate_admin_session,
    _is_admin_auth_enabled,
    _is_public_path,
    _is_valid_admin_session,
    _should_set_loopback_close,
    _validate_admin_password,
    _with_loopback_close_header,
    admin_auth_middleware,
)
from app.routers.auth import (  # noqa: E402
    auth_login,
    auth_logout,
    auth_router,
    auth_status,
)
from app.routers.mitm import (  # noqa: E402
    AG_INTERCEPT_DOMAINS,
    BSL_HOSTS_TAG,
    HOSTS_PATH,
    _MITM_LAUNCH_TIMEOUT_SECONDS,
    _MITM_LIFECYCLE_LOCK,
    _MITM_SUPERVISOR,
    _MITM_SUPERVISOR_LOCK,
    _MITM_VERIFY_INTERVAL_SECONDS,
    _MITM_VERIFY_TIMEOUT_SECONDS,
    _admin_required,
    _classify_mitm_owner,
    _is_cert_trusted_windows,
    _launcher_failure,
    _listener_owners,
    _mitm_is_admin,
    _mitm_launcher_path,
    _mitm_runtime_status,
    _mitm_watchdog_loop,
    _mitmproxy_cert_path,
    _poll_mitm_runtime,
    _project_root as _mitm_project_root,
    _reconcile_hosts_from_status,
    _reconcile_mitm_runtime,
    _record_mitm_transition,
    _run_mitm_launcher,
    _set_mitm_supervisor_target,
    _stage_error,
    _start_mitm_locked,
    _sync_antigravity_hosts,
    edit_hosts,
    mitm_router,
    mitm_start,
    mitm_status,
    mitm_stop,
)
from app.routers.providers_patch import providers_patch_router  # noqa: E402
from app.routers.system import (  # noqa: E402
    _BSL_GITHUB_REPO,
    _BSL_VERSION_FILE,
    _HANDOVER_READY_EVENT,
    _HANDOVER_SPAWN_LOCK,
    _SEMVER_TAG_RE,
    _VERSION_CHECK_CACHE,
    _VERSION_CHECK_CACHE_TTL,
    _await_handover_ready,
    _collect_router_kill_pids,
    _compare_versions,
    _get_bsl_version,
    _git_version,
    _highest_semver_tag,
    _read_version_file,
    _resolve_latest_version,
    _should_wait_for_handover_sync,
    _spawn_prewarm_handover_restart,
    _update_state,
    check_update_endpoint,
    favicon,
    get_version_endpoint,
    health,
    restart_server,
    system_diagnostics,
    system_handover_exit,
    system_restart,
    system_router,
    system_shutdown,
    tailscale_status,
    trigger_update,
    trigger_update_endpoint,
    tunnel_start,
    tunnel_status,
    tunnel_stop,
    update_status,
    version_check,
)
import app.authenticity.harvest as auth_harvest  # noqa: E402
from app.authenticity.gate import authenticity_check as _auth_check  # noqa: E402
import app.error_prevention as ep  # noqa: E402
from app.services.integrations_sync import (  # noqa: E402
    ANTIGRAVITY_INTEGRATION_SLOTS,
    _AG_RESERVED_INDICES,
    _ANTIGRAVITY_INTEGRATION_LOCK,
    _ANTIGRAVITY_INTEGRATION_SLOT_SET,
    _ANTIGRAVITY_LEGACY_SLOT_MIGRATIONS,
    _ANTIGRAVITY_NATIVE_BASE_URL,
    _ANTIGRAVITY_NATIVE_HOSTS,
    _ANTIGRAVITY_OBSOLETE_SLOTS,
    _CLAUDE_SETTINGS_PATH,
    _DEFAULT_ANTIGRAVITY_QUOTA_SAVER,
    _QUOTA_SAVER_PERSISTENT_PATH,
    _STUDIO_RUNTIME_STATE_PATH,
    _antigravity_integration_settings,
    _antigravity_integration_status_payload,
    _claude_code_models,
    _integration_endpoint_url,
    _is_known_antigravity_mapping_target,
    _migrate_antigravity_integration_mappings,
    _resolve_antigravity_custom_model,
    _resolve_claude_code_alias,
    _sync_claude_code_settings,
    _sync_persistent_quota_saver_state,
    _validate_antigravity_integration_config,
    _validate_antigravity_quota_saver_config,
    _validate_app_custom_models,
    _validate_claude_code_integration_config,
)
from app.routers.integrations import (  # noqa: E402
    _set_antigravity_integration_enabled,
    antigravity_integration_start,
    antigravity_integration_start_full,
    antigravity_integration_status,
    antigravity_integration_stop,
    antigravity_integration_stop_full,
    app_integration_antigravity_ls_components,
    app_integration_antigravity_patch,
    app_integration_antigravity_quota_saver,
    app_integration_claude_code_sync,
    app_integration_status,
    integrations_router,
)
from app.routers.observability import (  # noqa: E402
    _PRICING_DETECTED_PATH,
    _PRICING_REGISTRY_PATH,
    _USAGE_LIMIT_DEFAULT,
    _USAGE_LIMIT_MAX,
    _load_pricing_detector,
    _merge_pricing_payload,
    _obs_pagination_params,
    _usage_pagination_params,
    admin_fel_preview,
    antifreeze_force_stop,
    antifreeze_status,
    clear_bans,
    clear_logs,
    dismiss_all_notifications,
    dismiss_notification,
    enable_model,
    get_active_bans,
    get_artifact,
    get_artifacts,
    get_breaker_health,
    get_breaker_status_endpoint,
    get_logs,
    get_notifications,
    get_usage,
    get_usage_inflight,
    get_usage_summary,
    lift_all_bans,
    observability_router,
    post_breaker_reset_endpoint,
    pricing_detect,
    pricing_registry,
    reset_breaker,
    response_guard_clear_endpoint,
    response_guard_summary_endpoint,
    scan_keys_endpoint,
    scan_keys_snapshot_endpoint,
    trigger_error_analysis,
)
from app.routers.authenticity import (  # noqa: E402
    _AUTH_HARVEST_STATUS,
    _AUTH_HARVEST_TASKS,
    _AUTH_TEST_CANCEL,
    _AUTH_TEST_STATUS,
    _AUTH_TEST_TASKS,
    _ROUTER_KEY_FILE,
    _auth_cfg_get,
    _auth_persist_verdict,
    _auth_test_progress,
    _auth_verdicts_dir,
    _router_self_endpoint_and_key,
    auth_harvest_status,
    auth_test_cancel,
    auth_test_recent,
    auth_test_status,
    auth_test_stream,
    authenticity_router,
    delete_auth_standard,
    list_auth_judges,
    list_auth_standards,
    list_auth_testable,
    run_auth_test,
    start_auth_harvest,
)
from app.storage.sqlite_store import (  # noqa: E402
    get_state_store as _get_state_store,
    is_sqlite_enabled as _is_sqlite_enabled,
)
from app.storage.yaml_mirror import yaml_mirror as _yaml_mirror  # noqa: E402
from app.core.http_pool import (  # noqa: E402
    _ANTIGRAVITY_ACCOUNT_PROJECTS,
    _ANTIGRAVITY_EGRESS_CLIENT,
    _KEEPALIVE_EXPIRY,
    _POOL_MAX_CONNECTIONS,
    _POOL_MAX_KEEPALIVE,
    _POOL_RETRIES,
    _ROUTER_ANTIGRAVITY_ACCOUNT_CLIENTS,
    _ROUTER_ANTIGRAVITY_EGRESS_CLIENT,
    _UPSTREAM_TIMEOUT,
    _build_hardened_client,
    _conn_trace_hook,
    _connection_wants_proxy_bypass,
    _dump_upstream_failure,
    _effective_egress_proxy,
    _get_antigravity_egress_client,
    _get_client_for_proxy,
    _get_router_antigravity_egress_client,
    _get_ssl_disabled_client,
    _proxy_clients,
    _resolve_antigravity_conn_project,
    _ssl_disabled_clients,
    _tcp_keepalive_options,
    get_http_pool_stats,
    google_egress_client,
)
from app.core.capture_logger import (  # noqa: E402
    _CAPTURE_CAP_BYTES,
    _CAPTURE_MITM_DEBUG_LOG_PATH,
    _CAPTURE_MITM_LOG_PATH,
    _CAPTURE_PATH,
    _CAPTURE_QUEUE_MAX,
    _CODEX_RESPONSE_TEE_CAP_BYTES,
    _CODEX_RESPONSE_TEE_LOCK,
    _CODEX_RESPONSE_TEE_PATH,
    _FULL_CAPTURE,
    _build_capture_record,
    _capture_line,
    _capture_queue,
    _capture_write_direct,
    _capture_writer_task,
    _codex_response_tee_enabled,
    _flush_codex_response_tee,
    _get_or_init_capture_queue,
    _rotate_capped_file,
    _write_codex_response_tee,
)
from app.storage.guards import (  # noqa: E402
    PROVIDER_DEFAULT_URLS,
    _ORIG_BUILTIN_OPEN,
    _ORIG_PERSIST_CONFIG_SNAPSHOT,
    _PERSIST_DISK_COUNTS_CACHE,
    _apply_connections_stale_save_guard,
    _apply_models_stale_save_guard,
    _connection_identity,
    _dedup_conn_freshness,
    _dedup_connection_rows,
    _persist_config_snapshot,
    _reconcile_combo_alias_changes,
    _replace_runtime_config,
    load_config,
)
from app.services.model_catalog import (  # noqa: E402
    _detect_capabilities_lite,
    _probe_antigravity_native_once,
    _provider_namespace,
    _provider_namespace_info,
    _public_model_id,
    _resolve_namespaced_model,
    _test_antigravity_model,
    _test_antigravity_model_native,
)
from app.services.quota_service import (  # noqa: E402
    QuotaCache,
    _ANTIGRAVITY_SUB_CACHE,
    _GROK_JWT_TIER_MAP,
    _KIMI_LEVEL_MAP,
    _NATIVE_IDE_INFERENCE_STATS,
    _NATIVE_IDE_QUOTA_OBSERVATIONS,
    _OAUTH_LAST_GOOD,
    _OAUTH_PASSIVE_BY_ACCOUNT,
    _OAUTH_PROBE_CACHE,
    _OAUTH_PROBE_TTL_S,
    _OAUTH_QUOTA,
    _OAUTH_RL_HEADERS,
    _QUOTA_CACHE,
    _QUOTA_CACHE_TTL_S,
    _QUOTA_LIVE_CACHE,
    _QUOTA_PROBE_TIMEOUT_S,
    _capture_rate_limit_headers,
    _compute_local_oauth_windows,
    _decode_jwt_claims,
    _ensure_and_probe_oauth_quota,
    _make_window_obj,
    _merge_oauth_windows,
    _normalize_billing,
    _normalize_oauth_tier,
    _oauth_conn_cache_key,
    _parse_reset_ts,
    _probe_oauth_quota,
    _probe_oneapi_billing,
    _quota_account_key,
    _quota_blocked,
    _quota_estimate,
    _quota_failure,
    _quota_has_authoritative_window,
    _quota_window_is_valid,
    _unbox_val,
)
from app.routers.providers import (  # noqa: E402
    _COOP_HEADERS,
    _MODEL_TEST_SEMAPHORE,
    _MODEL_TEST_TIMEOUT_S,
    _callback_page,
    _combo_primary_canonical,
    _preferred_combo_alias,
    _result_to_dict,
    _scored_to_dict,
    antigravity_callback,
    apply_discovered_models_endpoint,
    bsl_agentic_matrix_auto_select_preview,
    bsl_lite_matrix_auto_select_preview,
    bsl_matrix_apply,
    bsl_matrix_auto_select_preview,
    bsl_matrix_state,
    discover_provider_models,
    get_config,
    proxy_hub_allocate_provider,
    proxy_hub_status,
    router as providers_router,
    test_model,
    update_config,
    verify_key,
)
from app.routers.quota import (  # noqa: E402
    force_refresh_oauth_provider,
    get_quota_status_endpoint,
    router as quota_router,
)
from app.services.bsl_matrix_dispatch import (  # noqa: E402
    _bsl_agentic_dispatch,
    _bsl_agentic_max_dispatch,
    _bsl_agentic_ultra_dispatch,
    _bsl_lite_dispatch,
    _bsl_matrix_dispatch,
)
from app.services.stream_pipeline import (  # noqa: E402
    BSLFORGE_QUEUED_HEADER_WAIT_TIMEOUT,
    CHAIN_TOTAL_BUDGET,
    CONTINUATION_SEND_BACKOFF_BASE,
    CONTINUATION_SEND_MAX_ATTEMPTS,
    DEEPAI_EXTENDED_HEADER_WAIT_TIMEOUT,
    DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET,
    DEFAULT_COMBO_MAX_RETRY_PASSES,
    DRAIN_CLEANUP_TIMEOUT_S,
    GEMINI_EGRESS_BODY_STALL_TIMEOUT,
    GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL,
    GEMINI_EGRESS_CONNECT_TIMEOUT,
    GEMINI_EGRESS_KEEPALIVE_INTERVAL,
    GEMINI_EGRESS_MAX_IDLE,
    GEMINI_EGRESS_TTFT_TIMEOUT,
    GEMINI_PRECOMMIT_HOLD_TIMEOUT_S,
    GEMINI_THOUGHT_BUFFER_CAP_BYTES,
    GRACEFUL_RESTART_MAX_WAIT_S,
    HEADER_WAIT_TIMEOUT,
    KIRO_POST_BLOCK_PING_IDLE_S,
    KIRO_PRE_CONTENT_LARGE_PROMPT_CHARS,
    KIRO_PRE_CONTENT_PING_IDLE_LARGE_S,
    KIRO_PRE_CONTENT_PING_IDLE_S,
    NONSTREAM_TOTAL_BUDGET,
    NUMESAI_COMBO_OVER_64K_PRE_TTFT_TIMEOUT,
    NUMESAI_COMBO_PRE_TTFT_TIMEOUT,
    NUMESAI_COMBO_PRE_TTFT_TIMEOUT_DEEPSEEK,
    NUMESAI_FREE_CONTEXT_CEILING_TOKENS,
    OUTAGE_FALLBACK_MAX_TOKENS,
    STREAM_DEADLINE_LADDER,
    STREAM_STALL_TIMEOUT_DEFAULT,
    STREAM_TTFT_TIMEOUT_DEFAULT,
    UPSTREAM_TRANSPORT_ERRORS,
    _BLACKSAND_MODEL_ALIASES,
    _ComboFallbackNeeded,
    _ComboWrapRestart,
    _DeadlineRetryNeeded,
    _INLINE_UPSTREAM_GATEWAY_TRACE_ERR_RE,
    _INLINE_UPSTREAM_MODEL_ERR_RE,
    _INLINE_UPSTREAM_QUOTA_ERR_RE,
    _KIRO_SINGLE_KEY_LOCKS,
    _OUTAGE_FALLBACK_EXCLUDED_PROVIDERS,
    _OUTAGE_STALL_WORD_RE,
    _OUTPUT_INTENT_PATTERNS,
    _PROVIDER_MODEL_INPUT_TOKEN_CEILINGS,
    _RECOVERABLE,
    _RefusalSameModelRetryNeeded,
    _SHIELDED_CLOSE_TIMEOUT_S,
    _SSE_KEEPALIVE_FRAMES,
    _SyntheticResponse,
    _TERMINAL_RELAY_WALL_MARKERS,
    _TerminalClassifierRefusalSSE,
    _accumulate_sse_stream,
    _anthropic_egress_openai_source,
    _anthropic_terminal_error_frames,
    _apply_request_scoped_fallback_max_tokens,
    _as_obj,
    _await_shielded_bounded,
    _backfill_missing_usage,
    _bounded_drain_cleanup,
    _build_consumer_web_content_filter_failover_state,
    _build_fel_v7_same_model_retry_state,
    _build_next_retry_state,
    _cancel_shield_scope,
    _chain_entry_provider_model,
    _close_agen_shielded,
    _codex_event_carries_output,
    _combo_infinite_retry_enabled,
    _combo_max_retry_passes,
    _combo_restart_or_give_up,
    _consume_abandoned_close_exc,
    _consume_abandoned_task_exc,
    _continuation_send_retryable,
    _deadline_stall_fire,
    _deadline_stall_pump,
    _degenerate_effective_models,
    _degenerate_effort_cap_decision,
    _degenerate_effort_telemetry,
    _detect_inline_upstream_error,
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
    _format_conn_account_id,
    _gemini_frame_commits_transcript,
    _get_kiro_single_key_lock,
    _guard_observe_stream,
    _has_distinct_chain_fallback,
    _header_wait_timeout_for,
    _inject_intent_format_block,
    _is_all_bslforge_chain,
    _is_all_single_key_kiro_chain,
    _is_bslforge_deepai_route,
    _is_consumer_web_content_filter_failover_eligible,
    _is_consumer_web_gemini_content_filter,
    _is_direct_single_leaf_non_combo,
    _is_direct_single_leaf_outage_retry_eligible,
    _is_empty_output_exempt,
    _is_fel_v7_same_model_recovery_enabled,
    _is_outage_max_tokens_fallback_trigger,
    _is_probe_request,
    _is_recoverable_content_filter_400,
    _is_request_disconnected,
    _is_responses_provider,
    _is_terminal_bslforge_pool_exhaustion,
    _is_terminal_quota_or_policy_wall,
    _is_terminal_relay_wall,
    _is_thought_signature_400,
    _is_tool_choice_required,
    _is_unrecoverable_payload_400,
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
    _probe_wrap_terminal,
    _propagate_retry_state,
    _raise_combo_wrap,
    _reframe_upstream_payload_in_place,
    _resolve_preflight_fel_family,
    _response_has_model_output,
    _safe_int,
    _sanitize_openai_egress_messages,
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
from app.services.antigravity_native import (  # noqa: E402
    _ANTIGRAVITY_CCPA_BASE_URL,
    _ANTIGRAVITY_CCPA_OPERATION_RE,
    _ANTIGRAVITY_GEMINI_4_CARBON_CATALOG,
    _AUTO_REGISTER_COOLDOWN_S,
    _AUTO_REGISTER_LEDGER,
    _CCPA_LEDGER_MAX_BYTES,
    _CCPA_LEDGER_PATH,
    _afz_passthrough_guard,
    _afz_registry_only_guard,
    _antigravity_ccpa_error,
    _antigravity_native_credentials_error,
    _antigravity_native_credentials_present,
    _antigravity_native_request_headers,
    _antigravity_native_response_headers,
    _apply_fel_to_antigravity_native_body,
    _apply_last_role_guard_to_native_body,
    _auto_register_log,
    _auto_register_probe,
    _auto_register_rate,
    _build_antigravity_ccpa_url,
    _build_antigravity_native_url,
    _ccpa_ledger_dedup,
    _ccpa_ledger_rotate_locked,
    _ccpa_ledger_ws_noise_skipped,
    _forward_antigravity_ccpa_control,
    _forward_antigravity_native,
    _forward_antigravity_native_or_error,
    _fuzzy_model_match,
    _inject_custom_models_into_grpc_web_proto,
    _log_antigravity_ccpa_stage_failure,
    _maybe_auto_register,
    _merge_antigravity_custom_models_catalog,
    _native_ide_credential_id,
    _observe_native_ide_quota,
    _proto_fields,
    _proto_string,
    _proto_varint,
    _record_native_ide_inference,
    _reproject_native_v1internal_raw_body,
    _validated_antigravity_ccpa_base_url,
    _validated_antigravity_native_base_url,
)
from app.routers.inference_openai import (  # noqa: E402
    _BSLClientDisconnected,
    _BSLInvalidRequestBody,
    _poll_qwen_task,
    _poll_veo_lro,
    _safe_request_json,
    chat_completions,
    images_generations,
    list_models,
    responses_endpoint,
    videos_generations,
    _responses_capture,
    _responses_stitch,
    _thread_store_enabled,
    router as inference_openai_router,
)
from app.routers.decisions import router as decisions_router  # noqa: E402
from app.routers.inference_anthropic import (  # noqa: E402
    _preserve_anthropic_prompt_cache_key,
    anthropic_messages,
    router as inference_anthropic_router,
)
from app.routers.inference_gemini import (  # noqa: E402
    _should_probe_stream_status,
    antigravity_ccpa_control_proxy,
    antigravity_fetch_available_models,
    antigravity_generate,
    antigravity_get_available_models,
    router as inference_gemini_router,
)
from app.services.inference_dispatch import (  # noqa: E402
    _process_chat_completion,
    _process_chat_completion_pass,
)


# Global state
# NOTE: `config` is NOT a stored global. Each function that needs it takes a
# local snapshot: `config = cs_get_config()`. This makes the stale-mirror bug
# class structurally impossible - there is no storage to go stale.
http_client = None
ROUND_ROBIN_STATE = {}  # In-memory index counter for round_robin combos


# Runtime config loader/dedup & Google egress clients extracted to app/storage/guards.py & app/core/http_pool.py (Phase 3 Step 3.3-3.4)


# Antigravity integration config validators extracted to app/services/integrations_sync.py (Phase 3 Step 3.2)


from app.ls_components import (
    DEFAULT_ANTIGRAVITY_LS_COMPONENTS as _DEFAULT_ANTIGRAVITY_LS_COMPONENTS,
    apply_ls_components_to_anthropic_body as _apply_ls_components_to_anthropic_body,
    apply_ls_components_to_gemini_inner as _apply_ls_components_to_gemini_inner,
    apply_ls_components_to_raw_v1internal as _apply_ls_components_to_raw_v1internal,
    detect_ls_components_environment as _detect_ls_components_environment,
    filter_list_experiments_bytes as _filter_list_experiments_bytes,
    get_ls_components_from_config as _get_ls_components_from_config,
    requires_experiment_filtering as _requires_experiment_filtering,
    sync_antigravity_hooks_file as _sync_antigravity_hooks_file,
    sync_claude_code_hooks_file as _sync_claude_code_hooks_file,
    validate_ls_components_config as _validate_ls_components_config,
)


# Quota saver & Claude Code sync helpers extracted to app/services/integrations_sync.py (Phase 3 Step 3.2)


# _persist_config_snapshot extracted to app/storage/guards.py (Phase 3 Step 3.3)


# Integration status helpers extracted to app/services/integrations_sync.py (Phase 3 Step 3.2)


# Native Antigravity passthrough helpers extracted to app/services/antigravity_native.py (Phase 3 Step 3.5)


# Model catalog helpers & hardened HTTP pool/proxy routing extracted to app/services/model_catalog.py & app/core/http_pool.py (Phase 3 Step 3.3-3.4)


# _mitm_watchdog_loop moved to app/routers/mitm.py (Phase 3 Step 3.1)


# Capped async capture logger & Codex response tee extracted to app/core/capture_logger.py (Phase 3 Step 3.4)


_PREWARM_CONFIG_LOADED_META = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client, _PREWARM_CONFIG_LOADED_META
    _skip_boot_load = False
    if _PREWARM_CONFIG_LOADED_META is not None:
        try:
            _cfg_abs = os.path.abspath(_CONFIG_YAML_PATH)
            if (
                _PREWARM_CONFIG_LOADED_META == (_cfg_abs, os.stat(_cfg_abs).st_mtime_ns)
                and bool((cs_get_config() or {}).get("providers"))
            ):
                _skip_boot_load = True
        except OSError:
            pass
        _PREWARM_CONFIG_LOADED_META = None
    if not _skip_boot_load:
        load_config()
    config = cs_get_config()
    # ── SQLite usage store init ────────────────────────────────────────────────
    # Create usage_events tables + one-shot JSONL→SQLite migration.
    # Without this the Usage tab reads an empty DB (table never created) while
    # append_usage_event() fails silently (fail-open design). Idempotent.
    obs.init_usage_store()
    # ── Model operating-policy prefill warmup (`system_prompts.yaml`) ──────────
    try:
        from app.middleware.model_policy import warmup_model_policies
        _mp_summary = warmup_model_policies()
        print(
            f"[BSL Startup] Model policies warmed: enabled={_mp_summary.get('enabled')} "
            f"loaded={_mp_summary.get('loaded')}/{_mp_summary.get('specs')} "
            f"missing={len(_mp_summary.get('missing') or [])} "
            f"chars={_mp_summary.get('total_chars')}",
            flush=True,
        )
    except Exception as _mp_err:
        print(f"[BSL Startup] Model policy warmup skipped (non-blocking): {_mp_err}", flush=True)
    # ── AEP ephemeral ban restore (Part 2b) ───────────────────────────────────
    # Re-hydrate still-live short cooldowns from the sidecar so a router restart
    # does not immediately re-select a leaf that was benched seconds earlier.
    # Expired entries self-prune inside the loader.
    try:
        import app.error_prevention as _ep
        _restored = _ep.load_runtime_bans(config)
        if _restored:
            print(f"[BSL Startup] Restored {_restored} live AEP cooldown(s) from sidecar.", flush=True)
    except Exception as _aep_err:
        print(f"[BSL Startup] AEP sidecar restore skipped (non-blocking): {_aep_err}", flush=True)
    # ── Hosts hijack reconcile ──────────────────────────
    # INVARIANT: the intercept hijack exists iff a verified BSL MITM listener is
    # alive. This block used to ADD the hijack whenever antigravity_integration
    # .enabled was true -- but MITM no longer auto-starts (launcher default is
    # App-only), so boot was establishing a DNS hijack with nothing listening
    # behind it. Observed 2026-08-29: hosts written 20:33:32, MITM not up until
    # a manual click at 21:20:41 -- 47 minutes of silent dead-socket failures.
    #
    # Liveness, NOT the enabled flag, is ground truth here: the flag records
    # user intent and can legitimately disagree with reality after a crash. A
    # MITM that outlived a router restart reports server=True and correctly
    # keeps its hijack.
    # Hosts hijack reconcile: only touch the hosts file when liveness is
    # VERIFIED. _mitm_runtime_status returns server=False both when the port is
    # genuinely empty AND when the inspection probe itself failed (catch-all at
    # L3770). Stripping the hijack on an inspection error would remove a valid
    # hijack on a transient probe failure, so treat inspection_error as
    # inconclusive and leave the hosts file untouched in that case.
    try:
        _status = _mitm_runtime_status()
        _hosts_note = _reconcile_hosts_from_status(_status)
        print(
            f"[BSL Startup] Hosts hijack reconcile: mitm_live={_status.get('server', False)} "
            f"(inspection_error={_status.get('inspection_error')}) -> {_hosts_note}",
            flush=True,
        )
    except Exception as _he:
        print(f"[BSL Startup] WARNING: Hosts reconcile failed (non-blocking): {_he}", flush=True)
    # High-performance, self-recycling connection pool (parity with 9Router).
    # Solves both the Node.js 5-minute timeout drops AND keep-alive pool
    # corruption via transport-level retries + bounded keepalive expiry.
    http_client = _build_hardened_client()
    # Start MITM watchdog — auto-restarts mitmdump if desired_running=True and it crashes.
    watchdog_task = asyncio.create_task(_mitm_watchdog_loop())
    # Start event-loop stall watchdog (Phase 3 connection-reset diagnostics).
    _loop_watchdog.start()

    # ── Periodic log rotation ───────────────────────────────────────────────
    async def _periodic_log_rotation():
        while True:
            await asyncio.sleep(300)  # 5 minutes
            try:
                for _p in (obs._CONSOLE_LOG_PATH, obs._USAGE_LOG_PATH):
                    try:
                        if os.path.exists(_p) and os.path.getsize(_p) > obs._MAX_LOG_FILE_SIZE:
                            obs._rotate_log_file(_p)
                    except Exception:
                        pass
            except Exception as _e:
                print(f"[BSL Router] Log rotation check failed: {_e}", flush=True)

    log_rotation_task = asyncio.create_task(_periodic_log_rotation())

    from app.antigravity_patcher import apply_staged_asar_if_present, patch_antigravity

    try:
        _boot_cfg = cs_get_config()
        if not isinstance(_boot_cfg, dict):
            _boot_cfg = {}

        def _boot_section(name: str) -> dict:
            # Guard: integration/server sections may be None or a bare scalar.
            sec = _boot_cfg.get(name)
            return sec if isinstance(sec, dict) else {}

        if _boot_section("antigravity_integration").get("enabled", False):
            _port = _boot_section("server").get("port", 6969)
            try:
                _port = int(_port)
            except (TypeError, ValueError):
                _port = 6969
            await asyncio.to_thread(patch_antigravity, port=_port, restore=False)
        if _boot_section("claude_code_integration").get("enabled", False):
            await asyncio.to_thread(_sync_claude_code_settings, _boot_cfg)
    except Exception as _boot_int_err:
        print(f"[BSL Router] Startup app integration sync warning: {_boot_int_err}", flush=True)

    async def _staged_asar_watcher():
        while True:
            await asyncio.sleep(2)
            try:
                await asyncio.to_thread(apply_staged_asar_if_present)
            except asyncio.CancelledError:
                raise
            except Exception as _e:
                print(f"[BSL Router] Staged Antigravity ASAR check failed: {_e}", flush=True)

    staged_asar_task = asyncio.create_task(_staged_asar_watcher())

    # ── Capture-log writer + boot self-heal (I/O stall fix 2026-08-30) ────────
    # Drain the inbound-capture queue off the event loop, and fire-and-forget
    # rotation checks for ALL THREE unbounded loggers so a restart heals files
    # that already blew past the cap (the 29.8GB inbound log had no rotation at
    # all; mitm_live_debug.log had reached 104MB by the 2026-08-30 audit).
    global _capture_queue
    if _capture_queue is None:
        _capture_queue = asyncio.Queue(maxsize=_CAPTURE_QUEUE_MAX)
    capture_writer_task = asyncio.create_task(_capture_writer_task())
    for _boot_path in (_CAPTURE_PATH, _CAPTURE_MITM_LOG_PATH, _CAPTURE_MITM_DEBUG_LOG_PATH):
        try:
            _rotate_capped_file(_boot_path, _CAPTURE_CAP_BYTES)
        except Exception:
            pass

    print("BSL Router Initialized. Connection pool active.")
    yield
    await _loop_watchdog.stop()
    await _QUOTA_LIVE_CACHE.close()
    watchdog_task.cancel()
    log_rotation_task.cancel()
    staged_asar_task.cancel()
    capture_writer_task.cancel()
    try:
        await watchdog_task
    except asyncio.CancelledError:
        pass
    await http_client.aclose()
    for _pool_map in (_proxy_clients, _ssl_disabled_clients, _ROUTER_ANTIGRAVITY_ACCOUNT_CLIENTS):
        for _pc in list(_pool_map.values()):
            try:
                if _pc is not None and not getattr(_pc, "is_closed", False):
                    await _pc.aclose()
            except Exception:
                pass
        _pool_map.clear()
    for _singleton_client in (_ANTIGRAVITY_EGRESS_CLIENT, _ROUTER_ANTIGRAVITY_EGRESS_CLIENT):
        try:
            if _singleton_client is not None and not getattr(_singleton_client, "is_closed", False):
                await _singleton_client.aclose()
        except Exception:
            pass
    try:
        from app.core.http_pool import _reset_all_antigravity_egress_clients
        _reset_all_antigravity_egress_clients()
    except Exception:
        pass
    try:
        await asyncio.to_thread(_yaml_mirror.flush_now)
    except Exception:
        pass
    print("BSL Router Shutting Down.")

app = FastAPI(title="BSL Router", lifespan=lifespan)
_yaml_mirror.configure(
    persist_fn=lambda cfg: _persist_config_snapshot(cfg),
    get_config_fn=cs_get_config,
    yaml_path_fn=lambda: _CONFIG_YAML_PATH,
)
app.include_router(oauth_router)
app.include_router(providers_patch_router)
app.include_router(auth_router)
app.include_router(system_router)
app.include_router(mitm_router)
app.include_router(integrations_router)
app.include_router(observability_router)
app.include_router(authenticity_router)
app.include_router(providers_router)
app.include_router(quota_router)
app.include_router(inference_openai_router)
app.include_router(decisions_router)
app.include_router(inference_anthropic_router)
app.include_router(inference_gemini_router)

# AdminAuthASGIMiddleware + admin session store extracted to app/core/middleware.py
# /favicon.ico, /health, /api/system/diagnostics, /api/version/* extracted to app/routers/system.py
app.add_middleware(AdminAuthASGIMiddleware)

# ---------------------------------------------------------------------------
# Shared Pool App Tier-2 inbound Ed25519 verifier (pure ASGI middleware)
# Only gates /v1/chat/completions POST; config-gated, default OFF.
# Implementation lives in app.security.pool_auth (single source of truth).
# ---------------------------------------------------------------------------

app.add_middleware(PoolAuthASGIMiddleware, get_config=cs_get_config)
# M282 Phase 4: Pure ASGI Gateway Guard sliding-buffer egress firewall (0ms loopback bypass)
app.add_middleware(GatewayGuardASGIMiddleware, get_config=cs_get_config)


# OAuth callback, /api/config, Proxy Hub & BSL Matrix endpoints extracted to app/routers/providers.py & app/storage/guards.py (Phase 3 Step 3.3)


# Antigravity integration & antifreeze routes extracted to app/routers/integrations.py & observability.py (Phase 3 Step 3.2)


# FEL preflight helpers extracted to app/services/stream_pipeline.py (Phase 3 Step 3.5)


# FEL preview, observability, authenticity, error-prevention, breaker, and pricing routes extracted to app/routers/observability.py & authenticity.py (Phase 3 Step 3.2)


# Admin auth endpoints (/api/auth/*) extracted to app/routers/auth.py
# System handover/restart/shutdown (/api/system/*) extracted to app/routers/system.py

_STATIC_DIR = _os_module.path.join(_os_module.path.dirname(_os_module.path.abspath(__file__)), "static")
app.mount("/admin", StaticFiles(directory=_STATIC_DIR, html=True), name="admin")

# verify_key, test_model & Antigravity model probes extracted to app/routers/providers.py & app/services/model_catalog.py (Phase 3 Step 3.3)



# MITM status, hosts reconciliation, and lifecycle routes extracted to app/routers/mitm.py
# Cloudflare & Tailscale tunnel routes extracted to app/routers/system.py
import os as _os
import subprocess as _subprocess
import platform as _platform

_project_root = _mitm_project_root

# BSL Matrix dispatchers extracted to app/services/bsl_matrix_dispatch.py (Phase 3 Step 3.5)


# Usage extraction, SSE accumulator, retry/outage/Kiro helpers, inline error detection, FEL v7 recovery, and deadline stall pump extracted to app/services/stream_pipeline.py (Phase 3 Step 3.5)


# Core chat-completion inference dispatch extracted to app/services/inference_dispatch.py (Phase 3 Step 3.5)

# Output intent detection & OpenAI message hygiene extracted to app/services/stream_pipeline.py (Phase 3 Step 3.5)

# _poll_qwen_task & _poll_veo_lro extracted to app/routers/inference_openai.py (Phase 3 Step 3.5)

# ─── End of Polling Helpers ───────────────────────────────────────────────────

# ─── Safe Request Body Parsing (H0 hot-fix) ───────────────────────────────────
# Malformed JSON bodies on inference paths used to escape `await request.json()`
# as a plain-text 500 (json.JSONDecodeError traceback) that clients like Claude
# Code cannot parse. These helpers convert that crash into a clean JSON 400.


from starlette.requests import ClientDisconnect as _StarletteClientDisconnect


# _BSLInvalidRequestBody, _BSLClientDisconnected, _safe_request_json extracted to app/routers/inference_openai.py (Phase 3 Step 3.5)


@app.exception_handler(_BSLClientDisconnected)
async def _bsl_client_disconnected_handler(request: Request, exc: _BSLClientDisconnected):
    """Return HTTP 499 cleanly when a client cancels a request mid-body."""
    _record_disconnect("client_disconnect", path=request.url.path, status=499, detail="_BSLClientDisconnected")
    return Response(status_code=499)


@app.exception_handler(_StarletteClientDisconnect)
async def _bsl_raw_client_disconnect_handler(request: Request, exc: _StarletteClientDisconnect):
    """Suppress unhandled 500 tracebacks on raw Starlette ClientDisconnect."""
    _record_disconnect("client_disconnect", path=request.url.path, status=499, detail="ClientDisconnect")
    return Response(status_code=499)


@app.exception_handler(_BSLInvalidRequestBody)
async def _bsl_invalid_request_body_handler(request: Request, exc: _BSLInvalidRequestBody):
    """Render _BSLInvalidRequestBody as an OpenAI-style JSON 400."""
    return JSONResponse(
        {
            "error": {
                "message": exc.detail,
                "type": "invalid_request_error",
                "code": "invalid_json_body",
            }
        },
        status_code=400,
    )


# Model discovery endpoints extracted to app/routers/providers.py (Phase 3 Step 3.3)


# Inference endpoints (/v1/models, /v1/chat/completions, /v1/images/*, /v1/videos/*, /v1/messages, /v1/responses, /v1internal:*) & Antigravity CCPA extracted to app/routers/inference_*.py & app/services/antigravity_native.py (Phase 3 Step 3.5)

# Security scanner, response-guard, and breaker status/reset routes extracted to app/routers/observability.py (Phase 3 Step 3.2)


# Quota service & quota router extracted to app/services/quota_service.py & app/routers/quota.py (Phase 3 Step 3.3)


# _compare_versions extracted to app/routers/system.py (Phase 3 Step 3.1)


if __name__ == "__main__":
    import uvicorn
    load_config()
    config = cs_get_config()
    port = config.get("server", {}).get("port", 6969)
    host = config.get("server", {}).get("host", "0.0.0.0")
    # Reload is opt-in via config.server.reload (default OFF). Auto-reload on a
    # production router is a footgun: any file save — an agent editing app/
    # sources, or churn under .brain/ (task specs, logs, jsonl) — restarts the
    # worker mid-request and drops in-flight streams (including the inference
    # stream of an agent that routes through this very router). When reload IS
    # enabled for dev, exclude high-churn non-source paths so only real app/
    # source edits trigger a reload.
    reload_enabled = bool(config.get("server", {}).get("reload", False))
    _reload_kwargs = {}
    if reload_enabled:
        _reload_kwargs["reload_excludes"] = [".brain/*", "scratch/*", "*.log", "*.jsonl"]
    # Anti-freeze watchdog (2026-08-14): if config.watchdog.auto_restart is True,
    # launch the router as a child process supervised by app.watchdog. The watchdog
    # polls /api/antifreeze/status every 5s; 3 consecutive failures (15s of total
    # silence) → kill + restart the child. Only triggers on event-loop freeze,
    # NOT on model errors or stream stalls. When disabled (default), uvicorn runs
    # directly with zero overhead.
    _watchdog_cfg = config.get("watchdog", {})
    if _watchdog_cfg.get("auto_restart", False):
        from app.watchdog import run_supervised
        run_supervised(host=host, port=port, reload=reload_enabled, **_reload_kwargs)
    else:
        # Note: uvloop is automatically used by uvicorn if installed (on non-Windows)
        uvicorn.run("app.main:app", host=host, port=port, reload=reload_enabled, **_reload_kwargs)


