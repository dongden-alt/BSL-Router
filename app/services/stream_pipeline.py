"""Streaming pipeline, timeout/budget policy, SSE accumulation, FEL/guard observers, and egress hygiene (Phase 3 Step 3.5).

Extracted from ``app/main.py`` preserving 100% monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import asyncio
import codecs
import json
import re
import re as _re_intent
import sys
import time
from typing import Any, Optional

import httpx
from fastapi import Request

from app import codex_adapter, kiro_eventstream
from app import oauth_antiban as _oauth_antiban
import app.observability as obs
from app.compat.reasoning_policy import (
    DEGENERATE_EFFORT_CAP,
    DEGENERATE_GUARD_MODELS_DEFAULT,
    DEGENERATE_INPUT_TOKEN_FLOOR,
    cap_effort_for_input_size,
    canonical_model_id as _canonical_model_id,
)
from app.config_state import (
    get_config as cs_get_config,
    get_mutable_config,
)
from app.core.capture_logger import (
    _codex_response_tee_enabled,
    _flush_codex_response_tee,
)
from app.middleware.compaction import _count_tokens
from app.middleware.fel_wiring import (
    detect_family,
    extract_last_user_text,
    fel_event,
    reframe_context_wide,
    reframe_text,
    set_last_user_text,
)
from app.middleware.quality import TRANSPORT_DIED_PARTIAL_FLAG
from app.middleware.refusal_guard import (
    body_has_hard_harm,
    is_hard_harm_refusal,
    is_http_or_sse_classifier_refusal,
    is_recoverable_cyber_policy_error,
    reproject_exchange_for_same_model_acceptance,
)
from app.middleware.response_guard import ResponseGuardObserver, resolve_guard
from app.middleware.stream_guard import StreamEmissionState
from app.routing.combo_resolver import expand_chain_for_retries, resolve_combo


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback=None):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return globals().get(name, fallback)


# Gemini egress emits SSE comments during legitimate reasoning gaps, but comments
# must not turn a dead upstream into an indefinitely healthy-looking IDE stream.
# These explicit budgets remain active when the general circuit breaker is off.
# Tests monkeypatch them down to avoid production-length sleeps.
GEMINI_EGRESS_KEEPALIVE_INTERVAL = 2.0
# BUG A (2026-09-27): upper bound on a silent upstream that holds the SSE
# connection open WITHOUT closing (MintRouter is the observed case — it streams
# content then leaves the TCP socket half-open, emitting no [DONE]/no EOF). The
# drain loop's keepalive (`: keepalive`) otherwise yields forever: upstream
# never closes -> _drain_openai_source never finishes -> _q never sees the
# _SENTINEL -> the response never completes -> the IDE's per-conversation lock
# is held until the user kills every other IDE instance.
#
# This is NOT a stall watchdog and does NOT compete with the reasoning-gap
# doctrine on GEMINI_EGRESS_BODY_STALL_TIMEOUT (0.0 = wait forever): legit
# thinking gaps run <~180s and reset the timer on EVERY real chunk, so a healthy
# long-thinking stream never trips it. 300s sits above the worst observed
# reasoning gap and is a fail-safe ceiling for a wedged RELAY — only a stream
# that produced NO upstream bytes for the entire window ends early, after which
# the existing terminal / zero-token / combo-fallback handling runs and the
# response closes cleanly. Tests monkeypatch it down to avoid long sleeps.
GEMINI_EGRESS_MAX_IDLE = 300.0
# F9 (2026-11-21): upper bound on how long the Gemini egress pre-commit refusal
# buffer may WITHHOLD already-parsed body content while it stays below its
# 420-char window. Without this, a legitimate SHORT answer ("Hello") is held for
# the entire upstream reasoning gap until EOF, so the IDE sees heartbeat and
# keepalive comments and then an empty pane -- observed live as the early-turn
# freeze. The hold is a refusal-detection optimisation, not a contract, so it may
# never outlive a normal client think-time. On expiry the held frames are
# released verbatim in their original order (see the drain loop), so no content
# no content is lost and no reordering occurs. 1.5s sits well above any observed
# inter-token gap inside a refusal opening phrase (<0.4s) while releasing short
# answers ("Hello", "Yes") on the very first keepalive tick instead of freezing 8s.
GEMINI_PRECOMMIT_HOLD_TIMEOUT_S = 1.5
# BUG N (2026-08-13): max bytes of pre-content reasoning held by the Gemini
# egress pre-render buffer. Past this cap the buffer flushes and commits the
# stream (a reasoning pane that large is no longer safe to replay silently
# after a failover). 256 KiB is far above any observed thought burst.
GEMINI_THOUGHT_BUFFER_CAP_BYTES = 256 * 1024

# GRACEFUL RESTART (2026-08-24): how long POST /api/version/restart waits for
# in-flight streams to drain before relaunching the process. 120s covers the
# typical 87s worst-case observed zero-output stream plus margin; streams that
# somehow outlive it are killed by the relaunch (old behavior) as a floor.
GRACEFUL_RESTART_MAX_WAIT_S = 120
GEMINI_EGRESS_CONNECT_KEEPALIVE_INTERVAL = 2.0
# RC4 fail-fast: the connect budget covers only the pre-header wait (TCP/TLS +
# response status line + headers). A healthy leaf returns headers in <5s; 90s
# just delayed the combo-fallback advance on a dead leaf. Body/reasoning gaps
# after headers are owned by the stall watchdog below, NOT this constant.
GEMINI_EGRESS_CONNECT_TIMEOUT = 15.0
# 9ROUTER PARITY (2026-08-04): 0.0 = DISABLED, matching undici `bodyTimeout: 0`.
#
# WHY. A 60s body-stall cap killed HEALTHY streams. Evidence (live log):
#   ttft=17015ms total=89221ms error=stream_stall  -- while that same provider
#   returned 200 OK on 15 other requests in the same session.
# The upstream was alive and thinking; Opus at thinking=max on a 114K-token
# prompt goes quiet for minutes between token bursts. We interpreted silence as
# death, killed a working stream, then the emission gate refused fallback and
# the IDE hung. 9router forwards through such gaps and does not freeze.
#
# Silence is NOT death. Only the upstream may declare a stream finished.
GEMINI_EGRESS_BODY_STALL_TIMEOUT = 0.0
# Antigravity IDE (Gemini/Cloud-Code) wedges on long comment-only preambles. Its
# TTFT budget must be FAR shorter than the 180s thinking ceiling used for
# OpenAI/Anthropic clients: fail fast so the IDE gets a terminal frame promptly
# and the dead leaf is benched (next request starts on the fallback combo leaf)
# instead of splicing a replacement into a 180s-stale stream the IDE abandoned.
# 9ROUTER PARITY (2026-08-04): 0.0 = DISABLED, matching undici `headersTimeout: 0`.
# Long thinking prompts legitimately exceed any fixed first-token budget; the
# repeated raising of this ceiling (60 -> 120 -> 180s for thinking models) was
# chasing a limit that should not exist.
GEMINI_EGRESS_TTFT_TIMEOUT = 0.0
# RC6 fail-fast: non-Gemini streams have no per-connection deadline of their own
# (the Gemini egress owns _conn_deadline; the OpenAI/Anthropic probe + single-
# model send do not). This bounds ONLY their pre-header wait so a TCP-connected-
# but-header-silent leaf advances the combo instead of hanging forever under
# httpx read=None.
#
# PRODUCTION FINDING (2026-07-22): GLM-5.2 (all Zhipu variants via Chinese
# aggregators) consistently takes 25-50s to return HTTP headers, then streams
# fine. At 20s this produced a 502 at the probe gate, killing the connection
# before the TTFT watchdog (60s) could ever apply. The TTFT watchdog is the
# correct kill mechanism for silent upstreams — the header probe must be looser.
# High-latency providers + thinking models need 90s.
HEADER_WAIT_TIMEOUT = 300.0  # Raised from 90s: reasoning-heavy models (e.g. GLM-5.3 effort:max with 100k+ token context) legitimately think >90s before the first byte; a 90s bound killed healthy streams and the client saw a spurious "network issue" disconnect.
BSLFORGE_QUEUED_HEADER_WAIT_TIMEOUT = 900.0  # Paid Gemini Forge lanes queue excess burst calls in FIFO order until a healthy token finishes; avoid premature 300s probe aborts.
DEEPAI_EXTENDED_HEADER_WAIT_TIMEOUT = 560.0  # Strictly bslforge/deepai-* only: covers <90s rotation cap + 450s DeepAI Code max/xhigh silent extended thinking (< CHAIN_TOTAL_BUDGET 960s).
VSLLM_COMBO_PRE_TTFT_TIMEOUT = 120.0  # Bounded first-output timeout for vsllm multi-leaf combos: slow GLM-5.4 reasoning/queueing legitimately takes 20-80s, but silent hangs beyond 120s fail over to the next leaf before client 499 disconnects (observed at 550-588s).


NUMESAI_COMBO_PRE_TTFT_TIMEOUT = 240.0  # Allow numesai free-tier queue leaves (kimi-k3-abliterated / glm-5.3-uncensored, verified 60-171s live queue with 15s :keepalive pulses) to deliver their first token instead of prematurely 504-killing while still bounding true hangs below 300s HEADER_WAIT_TIMEOUT.
NUMESAI_COMBO_PRE_TTFT_TIMEOUT_DEEPSEEK = 120.0  # Healthy 25k-103k deepseek-v4.1-flash-uncensored calls take 15-55s TTFT; allow 120s total before failover.
NUMESAI_COMBO_OVER_64K_PRE_TTFT_TIMEOUT = 45.0  # Above 64k uncached tokens, `:free` numesai leaves stall 95s-230s TTFT; fail over early in multi-leaf combos.
NUMESAI_FREE_CONTEXT_CEILING_TOKENS = 65536


def _numesai_combo_pre_ttft_budget(
    provider_name: Any,
    target_model: Any,
    *,
    has_fallback: bool = False,
    elapsed_s: float = 0.0,
    prompt_tokens: int = 0,
) -> float:
    prov = str(provider_name or "").strip().lower()
    if prov != "numesai" or not has_fallback:
        return 0.0
    mdl = str(target_model or "").strip().lower()
    if (":free" in mdl or mdl.endswith("-free")) and int(prompt_tokens or 0) > NUMESAI_FREE_CONTEXT_CEILING_TOKENS:
        total_budget = NUMESAI_COMBO_OVER_64K_PRE_TTFT_TIMEOUT
    else:
        total_budget = (
            NUMESAI_COMBO_PRE_TTFT_TIMEOUT_DEEPSEEK
            if "deepseek" in mdl
            else NUMESAI_COMBO_PRE_TTFT_TIMEOUT
        )
    if elapsed_s and elapsed_s > 0.0:
        return max(5.0, total_budget - float(elapsed_s))
    return total_budget


_PROVIDER_MODEL_INPUT_TOKEN_CEILINGS = {
    ("100millionseek", "deepseek-v4.1-flash-free"): 188000,
}


def _strip_bsl_internal_metadata(payload_dict: Any) -> Any:
    """Strip all internal `_bsl_*` keys from top-level and `metadata` before upstream egress.

    Prevents strict serde upstreams (e.g. tokenrouter) from rejecting internal routing
    markers like `metadata._bsl_client_mt: 8` (integer vs string map value).
    """
    if not isinstance(payload_dict, dict):
        return payload_dict
    for _bk in [k for k in list(payload_dict.keys()) if isinstance(k, str) and k.startswith("_bsl_")]:
        payload_dict.pop(_bk, None)
    _meta = payload_dict.get("metadata")
    if isinstance(_meta, dict):
        _clean_meta = {
            k: v for k, v in _meta.items()
            if not (isinstance(k, str) and k.startswith("_bsl_"))
        }
        if _clean_meta:
            payload_dict["metadata"] = _clean_meta
        else:
            payload_dict.pop("metadata", None)
    return payload_dict


def _estimate_request_input_tokens(internal_request: Any, target_model: str = "") -> int:
    """Estimate total input tokens (messages + tool schemas) for context-ceiling pre-skip."""
    total = 0
    try:
        from app.middleware.compaction import _calibrated_count_tokens
        msgs = getattr(internal_request, "messages", None) or []
        total += int(_calibrated_count_tokens(msgs, target_model or "") or 0)
    except Exception:
        pass
    try:
        tools = getattr(internal_request, "tools", None)
        if tools:
            total += int(len(json.dumps(tools, ensure_ascii=False)) / 3.5)
    except Exception:
        pass
    return total


def _chain_entry_provider_model(item: Any) -> tuple[str, str]:
    """Normalize an `active_chain` entry to lowercase `(provider, model)`."""
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return str(item[1] or "").strip().lower(), str(item[0] or "").strip().lower()
    if isinstance(item, dict):
        return (
            str(item.get("provider") or "").strip().lower(),
            str(item.get("model") or "").strip().lower(),
        )
    if isinstance(item, str) and "/" in item:
        p_s, m_s = item.split("/", 1)
        return p_s.strip().lower(), m_s.strip().lower()
    return "", ""


def _skip_duplicate_chain_entries_on_connect_error(
    active_chain: Any,
    next_idx: int,
    provider_name: Any,
    target_model: Any,
) -> int:
    """Advance `next_idx` past identical `(provider, model)` entries on TCP `ConnectError`."""
    if not isinstance(active_chain, list):
        return next_idx
    cur_p = str(provider_name or "").strip().lower()
    cur_m = str(target_model or "").strip().lower()
    idx = int(next_idx)
    while idx < len(active_chain):
        cand_p, cand_m = _chain_entry_provider_model(active_chain[idx])
        if not cand_p and not cand_m:
            break
        if cand_p == cur_p and cand_m == cur_m:
            idx += 1
        else:
            break
    return idx


def _has_distinct_chain_fallback(active_chain: Any, next_idx: int, provider_name: Any, target_model: Any) -> bool:
    """True when `active_chain[next_idx:]` contains at least one entry on a different (provider, model)."""
    if not isinstance(active_chain, list) or next_idx >= len(active_chain):
        return False
    cur_p = str(provider_name or "").strip().lower()
    cur_m = str(target_model or "").strip().lower()
    for item in active_chain[next_idx:]:
        cand_p, cand_m = _chain_entry_provider_model(item)
        if not cand_p and not cand_m:
            continue
        if cand_p != cur_p or cand_m != cur_m:
            return True
    return False


_BSLFORGE_PROVIDER_ALIASES = ("bslforge", "bsl-forge", "chat2api")
_DEEPAI_MODEL_ROUTE_PREFIXES = (
    "deepai/",
    "deepai-free/",
    "deepai-theos/",
    "deepai-web/",
    "deepai-paid/",
)
_DEEPAI_EXTENDED_EFFORT_VALUES = frozenset(
    {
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
    }
)
_DEEPAI_EXTENDED_MODEL_SUFFIXES = (
    "-extra-high",
    "-xhigh",
    "-thinking",
    "-high",
    "-max",
)


def _normalize_bslforge_submodel(target_model: Any) -> str:
    mdl = str(target_model or "").strip().lower()
    for pfx in ("bslforge/", "bsl-forge/", "chat2api/"):
        if mdl.startswith(pfx):
            mdl = mdl[len(pfx) :].strip()
            break
    return mdl


def _is_bslforge_deepai_route(provider_name: Any, target_model: Any) -> bool:
    """True strictly when `(provider_name, target_model)` routes to a BSL Forge DeepAI sub-provider."""
    prov = str(provider_name or "").strip().lower()
    if prov not in _BSLFORGE_PROVIDER_ALIASES:
        return False
    mdl = _normalize_bslforge_submodel(target_model)
    return mdl.startswith(_DEEPAI_MODEL_ROUTE_PREFIXES)


_DEEPAI_CANONICAL_BASE_MAX_SLUGS = frozenset(
    {
        "qwen-3.8-max",
        "qwen3.8-max",
        "qwen-4-max",
        "qwen4-max",
        "qwen-max",
        "qwen2.5-max",
        "qwen3-max",
        "qwen3.5-max",
        "qwen3.7-max",
    }
)


def _strip_deepai_tier_suffix_once(slug: str) -> str:
    for tier_sfx in ("-free", "-fee", "-web"):
        if slug.endswith(tier_sfx) and len(slug) > len(tier_sfx):
            return slug[: -len(tier_sfx)]
    return slug


def _has_deepai_extended_model_suffix(target_model: Any) -> bool:
    mdl = _normalize_bslforge_submodel(target_model)
    if "/" in mdl:
        _, mdl = mdl.split("/", 1)
    mdl = _strip_deepai_tier_suffix_once(mdl)
    if mdl in _DEEPAI_CANONICAL_BASE_MAX_SLUGS:
        return False
    return any(mdl.endswith(sfx) and len(mdl) > len(sfx) for sfx in _DEEPAI_EXTENDED_MODEL_SUFFIXES)


def _header_wait_timeout_for(
    provider_name: Any,
    target_model: Any,
    *,
    has_fallback: bool = False,
    prompt_tokens: int = 0,
) -> float:
    HEADER_WAIT_TIMEOUT = _hook("HEADER_WAIT_TIMEOUT")
    BSLFORGE_QUEUED_HEADER_WAIT_TIMEOUT = _hook("BSLFORGE_QUEUED_HEADER_WAIT_TIMEOUT")
    prov = str(provider_name or "").strip().lower()
    mdl = str(target_model or "").strip().lower()
    if _is_bslforge_deepai_route(prov, mdl):
        return float(_hook("DEEPAI_EXTENDED_HEADER_WAIT_TIMEOUT", DEEPAI_EXTENDED_HEADER_WAIT_TIMEOUT))
    if prov in _BSLFORGE_PROVIDER_ALIASES and ("gemini-paid" in mdl or "gemini-web" in mdl):
        return BSLFORGE_QUEUED_HEADER_WAIT_TIMEOUT
    if prov in _BSLFORGE_PROVIDER_ALIASES and "opencode" in mdl and has_fallback:
        return 110.0
    _numesai_budget = _numesai_combo_pre_ttft_budget(
        prov, mdl, has_fallback=has_fallback, prompt_tokens=prompt_tokens
    )
    if _numesai_budget > 0.0:
        return _numesai_budget
    return HEADER_WAIT_TIMEOUT

# ── Unified Mode-Split Timeout Policy ─────────────────────────────────────────
# Derived from production log analysis (console_logs.jsonl, n=6749 end events).
# Stream: progress-based (TTFT + stall). Non-stream: generation budget only.
# "Fail on no-progress, not on long-thinking."
# 9ROUTER PARITY (2026-08-04): both DISABLED (0.0). See the rationale on
# GEMINI_EGRESS_BODY_STALL_TIMEOUT above. The upstream decides when a stream is
# over; the router only forwards. Real upstream failures (502/503, connection
# reset) still surface immediately -- they raise, they do not go quiet.
# 9ROUTER PARITY (2026-08-04): both DISABLED (0.0). The upstream decides when a
# stream is over; the router only forwards. Real upstream failures (502/503,
# connection reset) still surface immediately -- they raise, they do not go quiet.
# This matches 9router's undici approach: headersTimeout: 0, bodyTimeout: 0.
STREAM_STALL_TIMEOUT_DEFAULT = 0.0        # Body stall: disabled (0 = wait forever)
STREAM_TTFT_TIMEOUT_DEFAULT = 0.0         # First token cap: disabled (0 = wait forever)
NONSTREAM_TOTAL_BUDGET = 120.0            # Total generation budget for non-stream (seconds); fails inside AEP cooldown window
DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET = 720.0  # DeepAI Code high/xhigh/max total non-stream budget (<90s rotation + 600s total stream < CHAIN_TOTAL_BUDGET 960s; bslforge/deepai-* only)


def _nonstream_budget_for(
    provider_name: Any,
    target_model: Any,
    effort: Any = None,
) -> float:
    """Return the non-stream total generation budget for `(provider_name, target_model, effort)`.

    Strictly scoped to BSL Forge DeepAI sub-providers (`deepai/*`, `deepai-free/*`,
    `deepai-theos/*`, `deepai-web/*`, `deepai-paid/*`) at `high`/`xhigh`/`max` effort (`720.0s`),
    leaving `NONSTREAM_TOTAL_BUDGET` (`120.0s`) unchanged for every other provider and model.
    """
    base_budget = float(_hook("NONSTREAM_TOTAL_BUDGET", NONSTREAM_TOTAL_BUDGET))
    if not _is_bslforge_deepai_route(provider_name, target_model):
        return base_budget
    eff = str(effort or "").strip().lower()
    is_extended = eff in _DEEPAI_EXTENDED_EFFORT_VALUES or (
        eff in ("", "auto") and _has_deepai_extended_model_suffix(target_model)
    )
    if is_extended:
        return float(
            _hook("DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET", DEEPAI_HIGH_NONSTREAM_TOTAL_BUDGET)
        )
    return base_budget
# Total wall-clock cap per combo ENTRY (budget resets per entry — BUG K).
# Per-leaf budgets above are per-attempt; without a cap a dead chain holds the
# client connection and exhausts the IDE's per-host connection pool.
#
# FORCE-STOP FIX (2026-08-23): the budget must cover the entry's WORST-CASE
# timeline so a legitimate failure can always advance:
#   HEADER_WAIT_TIMEOUT (300s connect/header wait)
# + max(STREAM_DEADLINE_LADDER) (600s rung)
# + 60s advance margin
# = 960s.
# At the old 150s the invariant was inverted: every deadline-stall fire
# (>=660s into the entry; observed 668s/672s) ALWAYS found the budget
# exhausted, so the combo advance was vetoed ("refusing further fallback")
# and a recoverable stall degraded into _DeadlineRetryNeeded -> terminal
# 504 -> the client-side force-stop ("network issue"/empty-output errors).
# It also silently clamped the header wait via min(HEADER_WAIT_TIMEOUT,
# budget) back to 150s, nullifying the 300s header-wait fix. Non-stream leaf
# budget (NONSTREAM_TOTAL_BUDGET=120s) still bounds buffered sends.
CHAIN_TOTAL_BUDGET = 960.0
# Stream-deadline retry ladder (2026-08-14): attempt deadlines in seconds.
# Attempt N (0-indexed) uses LADDER[min(N, len-1)]: 600 → 300 → 600, then hard-stop.
STREAM_DEADLINE_LADDER = (600.0, 300.0, 600.0)

# On Python < 3.11 builtin TimeoutError (raised by _send_stream_with_thinking_fallback
# header wait, and by socket-level transport deaths) is NOT asyncio.TimeoutError.
# Every transport catch must list both, plus the httpx transport family.
UPSTREAM_TRANSPORT_ERRORS = (
    asyncio.TimeoutError, TimeoutError,
    httpx.TimeoutException, httpx.TransportError,
    ConnectionError, httpx.HTTPError,
)


def _ladder_deadline(attempt: int) -> float:
    """Return the wall-clock deadline (seconds) for a 0-indexed ladder attempt."""
    STREAM_DEADLINE_LADDER = _hook("STREAM_DEADLINE_LADDER")
    if attempt < 0:
        attempt = 0
    return STREAM_DEADLINE_LADDER[min(attempt, len(STREAM_DEADLINE_LADDER) - 1)]


# AntiStop continuation-send retry (2026-10-15): the post-loop continuation
# splice re-sends to the SAME upstream and previously died on a single
# transient 5xx or transport error, surfacing a client-visible 502 after the
# router had already delivered partial content. Retry send+raise_for_status
# up to 3 total attempts with 0.5s/1.0s backoff. 4xx is NEVER retried
# (deterministic client error). Retries only happen before any continuation
# byte is yielded (zero transcript-duplication risk). On final failure the
# last error is re-raised so the per-site `except Exception` fail-open keeps
# the 502 stats truthful.
CONTINUATION_SEND_MAX_ATTEMPTS = 3
CONTINUATION_SEND_BACKOFF_BASE = 0.5


def _continuation_send_retryable(err: BaseException) -> bool:
    """True when a continuation-send failure is transient and worth retrying.

    4xx HTTPStatusError is never retryable (deterministic rejection); 5xx is.
    Transport/timeout errors are retryable. HTTPStatusError is a subclass of
    httpx.HTTPError (a member of UPSTREAM_TRANSPORT_ERRORS), so the
    status-code branch MUST be checked first.
    """
    if isinstance(err, httpx.HTTPStatusError):
        return err.response is not None and err.response.status_code >= 500
    return isinstance(err, UPSTREAM_TRANSPORT_ERRORS)


async def _open_continuation_with_retry(send_fn, build_req, payload, label):
    """Open a continuation stream response, retrying transient send failures.

    send_fn:   _send_stream_with_thinking_fallback (request-scoped closure)
    build_req: _build_req (request-scoped closure)
    payload:   the continuation stream payload
    label:     lane tag for logs ("openai-cont" / "anthropic-egress-cont" / "gemini-cont")

    Returns the live (unclosed) streaming response with a non-error status.
    Raises the last error when every attempt fails; never retries 4xx; sleeps
    CONTINUATION_SEND_BACKOFF_BASE * 2**attempt_idx between attempts.
    """
    CONTINUATION_SEND_BACKOFF_BASE = _hook("CONTINUATION_SEND_BACKOFF_BASE")
    CONTINUATION_SEND_MAX_ATTEMPTS = _hook("CONTINUATION_SEND_MAX_ATTEMPTS")
    _last_err = None
    for _attempt_idx in range(CONTINUATION_SEND_MAX_ATTEMPTS):
        _resp = None
        try:
            _resp = await send_fn(
                stream_req=build_req(payload), stream_payload=payload
            )
            _resp.raise_for_status()
            return _resp
        except Exception as _send_err:
            _last_err = _send_err
            if _resp is not None:
                try:
                    await _resp.aclose()
                except Exception:
                    pass
            if (
                not _continuation_send_retryable(_send_err)
                or _attempt_idx >= CONTINUATION_SEND_MAX_ATTEMPTS - 1
            ):
                raise
            print(
                f"[AntiStop] continuation send attempt {_attempt_idx + 1} "
                f"failed ({label}): {_send_err}; retrying",
                flush=True,
            )
            await asyncio.sleep(CONTINUATION_SEND_BACKOFF_BASE * (2 ** _attempt_idx))
    raise _last_err


# ── SSE keepalive pre-first-chunk (Lane 3, 2026-09-07) ──────────────────────
# CC SDK aborts a request with "Slow first byte: no stream chunk 30.0s after
# request sent" when NOTHING reaches the client between forwarding upstream
# and the first upstream chunk. Router TTFT is 15-55s at effort:xhigh/max with
# large payloads -> the CC watchdog fires -> retry/abort -> spawn failures.
#
# While the egress stream has produced no first chunk yet, these helpers emit
# a protocol-correct keepalive frame every tools.sse_keepalive.interval_s
# (default 10.0s):
#   - Anthropic-format clients: `event: ping` + {"type":"ping"} — the official
#     Anthropic stream keepalive event, ignored by client SDK logic.
#   - OpenAI-format clients: `: keepalive` SSE comment — spec-compliant,
#     discarded by every SSE parser, but resets byte-activity watchdogs.
# The heartbeat STOPS at the first real chunk: mid-stream frames must stay
# byte-faithful. Gemini egress is NOT touched (gemini_egress_stream already
# emits `: heartbeat`/`: keepalive` during its connect window).
_SSE_KEEPALIVE_FRAMES = {
    "openai": b": keepalive\n\n",
    "anthropic": b'event: ping\ndata: {"type":"ping"}\n\n',
}


def _sse_keepalive_settings(config) -> "tuple[bool, float]":
    """(enabled, interval_s) from tools.sse_keepalive. Default ON / 10.0s.

    Accepts both scalar (`sse_keepalive: false`) and dict form
    (`sse_keepalive: {enabled: true, interval_s: 10.0}`). Any error reading
    the gate fails open to ENABLED — absence of the key must not disable the
    fix on existing configs (config.yaml has no sse_keepalive key yet).
    """
    try:
        tools_cfg = (config or {}).get("tools") or {}
        ka = tools_cfg.get("sse_keepalive")
        if ka is False:
            return False, 10.0
        if not isinstance(ka, dict):
            ka = {}
        enabled = bool(ka.get("enabled", True))
    except Exception:
        return True, 10.0
    try:
        interval = float(ka.get("interval_s", 10.0) or 10.0)
    except Exception:
        interval = 10.0
    if interval <= 0:
        interval = 10.0
    return enabled, interval


def _cancel_shield_scope():
    """Shield async-generator ``finally:`` cleanup from Starlette/anyio's
    per-tick ``_deliver_cancellation`` loop on client disconnect."""
    try:
        import anyio
        return anyio.CancelScope(shield=True)
    except Exception:
        import contextlib
        return contextlib.nullcontext()


_SHIELDED_CLOSE_TIMEOUT_S = 3.0


def _consume_abandoned_close_exc(task: asyncio.Task) -> None:
    try:
        if not task.cancelled():
            task.exception()
    except (Exception, asyncio.CancelledError):
        pass


async def _await_shielded_bounded(
    coro_or_task: Any,
    *,
    timeout: Optional[float] = None,
) -> bool:
    """Await a cleanup coroutine or task under ``CancelScope(shield=True)`` with
    a finite timeout cap so a wedged socket cannot hang worker shutdown."""
    _SHIELDED_CLOSE_TIMEOUT_S = _hook("_SHIELDED_CLOSE_TIMEOUT_S")
    _eff_timeout = (
        float(timeout)
        if timeout is not None and timeout > 0
        else float(_SHIELDED_CLOSE_TIMEOUT_S)
    )
    with _cancel_shield_scope():
        _task = (
            coro_or_task
            if isinstance(coro_or_task, asyncio.Task)
            else asyncio.create_task(coro_or_task)
        )
        try:
            _done, _pend = await asyncio.wait({_task}, timeout=_eff_timeout)
            if _pend:
                _task.cancel()
                _task.add_done_callback(_consume_abandoned_close_exc)
                return False
            if not _task.cancelled():
                _task.exception()
            return True
        except (Exception, asyncio.CancelledError, GeneratorExit):
            if not _task.done():
                _task.cancel()
                _task.add_done_callback(_consume_abandoned_close_exc)
            return False


async def _close_agen_shielded(
    obj: Any, *, timeout: Optional[float] = None
) -> None:
    """Close ``obj.aclose()`` under bounded ``CancelScope(shield=True)`` so
    downstream client disconnect completes upstream HTTP socket teardown without
    risking an unbounded hang on a wedged transport."""
    if obj is None:
        return
    _ac = getattr(obj, "aclose", None)
    if not callable(_ac):
        return
    await _await_shielded_bounded(_ac(), timeout=timeout)


async def _sse_keepalive_pre_first_chunk(
    agen,
    *,
    interval_s: float,
    fmt: str = "openai",
):
    """Emit keepalive frames while waiting for the FIRST chunk of `agen`.

    After the first chunk the wrapper is a pure byte-faithful passthrough —
    keepalives are NEVER interleaved after content starts (a client parser
    cannot be un-fed; see stream_guard's emission invariant).

    THE NON-CANCELLING WAIT IS LOAD-BEARING. `asyncio.wait_for(
    iterator.__anext__(), timeout=...)` would CANCEL the pending upstream
    read on every keepalive timeout, killing the header/body wait we are
    trying to bridge (the deadline ladder relies on exactly that
    cancel-to-retry semantics; here we must preserve the in-flight read).
    Instead the first `__anext__()` runs in its own task and is raced via
    `asyncio.wait` — which NEVER cancels on timeout — so the upstream read
    continues underneath the keepalives and is consumed when it completes.

    Exceptions (including the empty-stream StopAsyncIteration) and client
    cancellation propagate with the inner generator closed, matching the
    LEAK FIX convention every egress wrapper follows.
    """
    DRAIN_CLEANUP_TIMEOUT_S = _hook("DRAIN_CLEANUP_TIMEOUT_S")
    frame = _SSE_KEEPALIVE_FRAMES.get(fmt, _SSE_KEEPALIVE_FRAMES["openai"])
    iterator = agen.__aiter__()
    first_task = None
    try:
        first_task = asyncio.create_task(iterator.__anext__())
        while True:
            done, _pending = await asyncio.wait({first_task}, timeout=interval_s)
            if first_task in done:
                break
            # Still nothing upstream: one keepalive frame, then re-wait on the
            # SAME task — the read stays pending underneath, never restarted.
            yield frame
        try:
            first = first_task.result()
        except StopAsyncIteration:
            return  # upstream ended without ever producing a chunk
        first_task = None
        yield first
        # First chunk delivered — passthrough, byte-faithful, no more frames.
        async for chunk in iterator:
            yield chunk
    finally:
        _first_finished = True
        if first_task is not None and not first_task.done():
            first_task.cancel()
            _first_finished = await _await_shielded_bounded(
                first_task, timeout=DRAIN_CLEANUP_TIMEOUT_S
            )
        if _first_finished:
            await _close_agen_shielded(agen)


async def _fel_observe_stream(
    source, *, model: str = "", provider: str = "", request_id: str = ""
):
    """Yield chunks unchanged while accumulating a copy for analytics.

    Each chunk is yielded as soon as it arrives, so time-to-first-token is
    unaffected. If the observer has any trouble it is dropped and the stream
    continues normally.
    """
    fel_obs = None
    try:
        from app.middleware.fel_wiring import FelStreamObserver
        fel_obs = FelStreamObserver(model=model, provider=provider)
    except Exception:
        fel_obs = None

    try:
        async for chunk in source:
            if fel_obs is not None:
                try:
                    fel_obs.observe(chunk if isinstance(chunk, bytes)
                                    else str(chunk).encode("utf-8", "ignore"))
                except Exception:
                    fel_obs = None
            yield chunk
    finally:
        if fel_obs is not None:
            try:
                verdict = fel_obs.finalize()
                tel_cls = getattr(fel_obs, "telemetry_verdict", "") or verdict
                if tel_cls and request_id:
                    obs.note_fel_context(request_id, refusal_class=tel_cls)
            except Exception:
                pass
        await _close_agen_shielded(source)


async def _guard_observe_stream(source, *, model: str = "", provider: str = ""):
    """Yield chunks unchanged while a ResponseGuardObserver accumulates a copy
    for provider-injection scanning. Mirrors _fel_observe_stream. Default-OFF:
    when resolve_guard returns None (tools.response_guard absent/disabled) this
    is a zero-cost passthrough. Fail-open: any observer trouble drops the
    observer and the stream continues normally. log_only mode = read-only
    telemetry; finalize() emits ONE guard_event and never mutates the stream.
    """
    _get_cfg = _hook("cs_get_config", cs_get_config)
    _mut_cfg = _hook("get_mutable_config", get_mutable_config)
    _resolve_guard = _hook("resolve_guard", resolve_guard)
    _GuardObs = _hook("ResponseGuardObserver", ResponseGuardObserver)
    guard_obs = None
    try:
        # Read-only hot path: avoid get_mutable_config()'s ~30ms+ full deepcopy on
        # every SSE stream open, while still honoring unit-test monkeypatches of
        # main.get_mutable_config.
        _cfg_snapshot = _mut_cfg() if _mut_cfg is not get_mutable_config else _get_cfg()
        _gcfg = _resolve_guard((_cfg_snapshot or {}).get("tools", {}))
        if _gcfg is not None:
            guard_obs = _GuardObs(
                model=model, provider=provider, max_chars=_gcfg.max_chars
            )
    except Exception:
        guard_obs = None

    try:
        async for chunk in source:
            if guard_obs is not None:
                try:
                    guard_obs.observe(chunk if isinstance(chunk, bytes)
                                      else str(chunk).encode("utf-8", "ignore"))
                except Exception:
                    guard_obs = None
            yield chunk
    finally:
        if guard_obs is not None:
            try:
                guard_obs.finalize()
            except Exception:
                pass
        await _close_agen_shielded(source)


def _wrap_egress_stream(
    stream_gen, *, model: str = "", provider: str = "", request_id: str = ""
):
    """Wrap any egress SSE stream generator with both FelStreamObserver and
    ResponseGuardObserver so every streaming return path records FEL refusal
    telemetry + ResponseGuard injection telemetry consistently."""
    s = _fel_observe_stream(
        stream_gen, model=model, provider=provider, request_id=request_id
    )
    return _guard_observe_stream(s, model=model, provider=provider)


def _is_empty_output_exempt(model_name: Any) -> bool:
    """Tab-completion models legitimately return empty deltas when no inline completion applies."""
    m = str(model_name or "").strip().lower()
    return m.startswith(("tab_", "tab-"))


_RECOVERABLE = {400, 401, 403, 404, 405, 408, 409, 413, 422, 429, 500, 502, 503, 504, 524, 525, 526}  # HTTP status codes that trigger combo/chain advance

# TERMINAL RELAY WALLS (2026-09-24): `upstream_safety_blocked`
# (CC Max / mintrouter claude-fable-5) and `data_inspection_failed`
# (GLM/zhipu, Qwen) return HTTP 400, but 400 is in _RECOVERABLE, so the
# combo fallback chain advanced to another model in the SAME walled
# family and the never-stop retry wrap re-looped forever, spamming
# `[400] ... upstream_safety_blocked` every ~15s. These are NOT
# transient errors — they are hard provider-side safety/inspection
# walls that will never pass regardless of which walled-family model is
# tried. Make them NON-RECOVERABLE: no 502 reclassification, no chain
# advance, no never-stop wrap. Surface the 400 verbatim ONCE and stop.
# Fail-open: any detector fault falls through to existing behavior.
#
# AGENTROUTER SENSITIVE-WORDS WALL (2026-09-30): the agentrouter relay
# answers `{"code":"sensitive_words_detected","message":"sensitive words
# detected (request id: ...)"}` with HTTP **500** (13 hits on 2026-09-30,
# 12 inside one minute at 10:50). 500 is also in _RECOVERABLE, so the
# same infinite loop fired — combo advance plus never-stop wrap — against
# a content wall that will never pass. The 500 arm in
# _is_terminal_relay_wall recognizes ONLY this wall; every other 500 body
# keeps recoverable 5xx semantics.
_TERMINAL_RELAY_WALL_MARKERS = (
    "upstream_safety_blocked",
    "data_inspection_failed",
    # AgentRouter sensitive-words wall, observed in BOTH spellings: the
    # error code value and the plain phrase inside the message.
    "sensitive_words_detected",
    "sensitive words detected",
)


def _is_recoverable_content_filter_400(status_code, err_text) -> bool:
    """True when an upstream 400 (or SSE error) reports content filtering
    (`content_filter`, `Output blocked by content filtering policy`, etc.)
    that is provider-specific and MUST advance the combo chain pre-commit."""
    try:
        if status_code not in (400, 403, 502) or not err_text:
            return False
        _low = err_text.lower() if isinstance(err_text, str) else str(err_text).lower()
        return (
            "content_filter" in _low
            or "consumer safety filter" in _low
            or "blocked by content filtering" in _low
            or "content filtering policy" in _low
        )
    except Exception:
        return False


def _format_conn_account_id(conn: Any, conn_index: Any = None) -> str:
    """Extract a clean, non-secret connection/account identifier for G0-6 forensics."""
    idx_tag = f"conn#{conn_index}" if conn_index is not None else "conn#0"
    if not isinstance(conn, dict):
        return idx_tag
    for k in ("email", "account", "account_email", "label", "name", "id"):
        val = conn.get(k)
        if isinstance(val, str) and val.strip():
            return f"{idx_tag}({val.strip()[:80]})"
    pdata = conn.get("provider_data")
    if isinstance(pdata, dict):
        for k in ("email", "account_id", "project_id", "username"):
            val = pdata.get(k)
            if isinstance(val, str) and val.strip():
                return f"{idx_tag}({val.strip()[:80]})"
    try:
        acct = _oauth_antiban.extract_account_id(conn, conn_index or 0)
        if isinstance(acct, str) and acct.strip():
            return f"{idx_tag}({acct.strip()[:80]})"
    except Exception:
        pass
    return idx_tag


def _log_upstream_http_error_forensics(
    status_code: Any,
    provider_name: Any,
    target_model: Any,
    conn: Any,
    conn_index: Any,
    err_text: Any,
) -> None:
    """Emit structured forensic logs for mid-session HTTP 404 (G0-6) and HTTP 400 content_filter."""
    try:
        sc = int(status_code or 0)
    except (TypeError, ValueError):
        return
    conn_id = _format_conn_account_id(conn, conn_index)
    err_short = (str(err_text or "").replace("\n", " ").strip())[:220]
    if sc == 404:
        print(
            f"[Upstream404] provider={provider_name} model={target_model} "
            f"account={conn_id} status=404 err={err_short!r}",
            flush=True,
        )
    elif sc == 400 and _is_recoverable_content_filter_400(sc, err_text):
        print(
            f"[ContentFilter400] provider={provider_name} model={target_model} "
            f"account={conn_id} status=400 err={err_short!r} — advancing combo chain",
            flush=True,
        )


def _is_terminal_relay_wall(status_code, err_text) -> bool:
    """True only for a status+body combo that is a hard provider wall.

    Gated on status in (400, 403) AND a non-empty body containing one of
    _TERMINAL_RELAY_WALL_MARKERS (case-insensitive). A 429 carrying the
    marker is NOT a terminal wall (status gate keeps retryable). An empty
    body is NOT a terminal wall (revert to recoverable 400). Any exception
    in the body scan returns False so the caller keeps legacy behavior.

    AgentRouter sensitive-words exception (2026-09-30): that wall rides
    HTTP 500, so a 500 whose body carries `sensitive_words_detected` (or
    the plain phrase "sensitive words detected") is ALSO terminal — a 500
    with any other marker/body stays recoverable 5xx.
    """
    try:
        if not err_text:
            return False
        if _is_recoverable_content_filter_400(status_code, err_text) or is_recoverable_cyber_policy_error(status_code, err_text):
            return False
        _low = err_text.lower() if isinstance(err_text, str) else str(err_text).lower()
        if not _low:
            return False
        # 500 is terminal ONLY for the AgentRouter sensitive-words wall;
        # the legacy markers keep 500 recoverable.
        if status_code == 500:
            return (
                "sensitive_words_detected" in _low
                or "sensitive words detected" in _low
            )
        if status_code not in (400, 403):
            return False
        return any(m in _low for m in _TERMINAL_RELAY_WALL_MARKERS)
    except Exception:
        return False


def _is_unrecoverable_payload_400(status_code, err_text) -> bool:
    """True when an upstream error body indicates a deterministic request-payload,
    schema, billing, or signed-out session defect so never-stop pass-2+ wrapping
    does not resend the identical rejected payload forever."""
    try:
        if not err_text:
            return False
        _sc = int(status_code or 0)
        _low = err_text.lower() if isinstance(err_text, str) else str(err_text).lower()
        if _sc == 400:
            if _is_recoverable_content_filter_400(status_code, err_text):
                return False
            if any(m in _low for m in (
                "string_above_max_length",
                "invalid schema for function",
                "invalid_function_parameters",
                "context_length_exceeded",
                "maximum context length",
                "requires responses for tool calls",
            )):
                return True
        if _sc in (402, 403) and any(m in _low for m in (
            "rq_vnd_unpriced",
            "rq_vnd_insufficient",
        )):
            return True
        if _sc == 502 and "session_unavailable" in _low:
            return True
        return False
    except Exception:
        return False


def _is_thought_signature_400(status_code, err_text) -> bool:
    """Payload-defect 400: an echoed history functionCall lacks its
    thought_signature (antigravity/Gemini oauth lane, 2026-09-26 incident).

    Google returns ``400 INVALID_ARGUMENT: Function call is missing a
    thought_signature in functionCall parts`` when an UNSIGNED functionCall
    ships upstream. This is NOT a transient error — the request body itself
    is invalid for every Gemini oauth entry, so combo chain advance and the
    never-stop retry wrap can NEVER succeed and livelock forever. Classify
    this exact 400 subclass as terminal: no chain advance, no combo wrap, no
    infinite retry — surface a clean error frame once and stop. 400 stays in
    ``_RECOVERABLE`` for every other body; only this sniffed subclass becomes
    terminal. Mirrors :func:`_is_terminal_relay_wall`'s fail-open contract.
    """
    try:
        if status_code != 400 or not err_text:
            return False
        _low = err_text.lower() if isinstance(err_text, str) else str(err_text).lower()
        if not _low:
            return False
        if "thought_signature" not in _low:
            return False
        return ("invalid_argument" in _low) or ("missing a thought_signature" in _low)
    except Exception:
        return False


_BLACKSAND_MODEL_ALIASES = {
    "blacksand-chat": "blacksand-chat",
    "bsl-chat": "blacksand-chat",
    "BSL-Chat": "blacksand-chat",
    "blacksand-lite": "blacksand-lite",
    "bsl-lite": "blacksand-lite",
    "BSL-Lite": "blacksand-lite",
    "blacksand-agentic": "blacksand-agentic",
    "bsl-agentic": "blacksand-agentic",
    "BSL-Agentic": "blacksand-agentic",
    "blacksand-agentic-ultra": "blacksand-agentic-ultra",
    "bsl-agentic-ultra": "blacksand-agentic-ultra",
    "BSL-Agentic-Ultra": "blacksand-agentic-ultra",
    "blacksand-agentic-max": "blacksand-agentic-max",
    "bsl-agentic-max": "blacksand-agentic-max",
    "BSL-Agentic-Max": "blacksand-agentic-max",
}


def _normalize_blacksand_model_id(model: str) -> str:
    return _BLACKSAND_MODEL_ALIASES.get(model, model)


def _response_has_model_output(data: dict, out_tokens: int = 0) -> bool:
    """True when an OpenAI or Anthropic-compatible response contains usable model output.

    Checks actual content fields first. Reasoning-first models (mimo-v2.5,
    DeepSeek-R-style) can hit the token budget BEFORE emitting any visible
    content — all tokens spent on reasoning_content, content empty,
    finish_reason="length". That is genuine model work, not a dead leaf: with
    out_tokens > 0 the reasoning fields count as output so the response is
    returned (the client can read reasoning_content directly) instead of
    being misclassified as a 504 zombie. A zero-token response with empty
    content is still a dead/empty leaf and MUST trigger combo fallback.
    The out_tokens fallback also kicks in when the response has no
    recognizable choices/content structure at all (truly non-standard format).
    """
    has_choices = False
    # OpenAI format: choices[].message.content
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        has_choices = True
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = _as_obj(choice.get("message"))
            value = message.get("content")
            if isinstance(value, str) and value.strip():
                return True
            if isinstance(value, list) and value:
                return True
            if message.get("tool_calls") or message.get("function_call"):
                return True
            if message.get("refusal") or str(choice.get("finish_reason") or "").lower() in ("refusal", "content_filter"):
                return True
            # Reasoning-first starvation: budget consumed by thinking tokens
            # before any visible content (finish_reason="length"). Tokens were
            # spent, so this is live model output — NOT a zombie. Gated on
            # out_tokens > 0 and finish_reason == "length": a stop/aborted turn
            # with reasoning only and empty content/tool_calls must fall back.
            _reasoning = message.get("reasoning_content") or message.get("reasoning")
            if (
                out_tokens > 0
                and str(choice.get("finish_reason") or "").strip().lower() == "length"
                and isinstance(_reasoning, str)
                and _reasoning.strip()
            ):
                return True
        # Choices existed but all content fields were empty — zombie response
        return False
    # Anthropic format: content[].text at top level (not inside choices)
    if str(data.get("stop_reason") or "").lower() == "refusal":
        return True
    if isinstance(data.get("stop_details"), dict) and str(data["stop_details"].get("type") or "").lower() == "refusal":
        return True
    anthropic_content = data.get("content")
    has_anthropic_content = anthropic_content is not None
    if isinstance(anthropic_content, list) and anthropic_content:
        _anth_stop = str(data.get("stop_reason") or "").strip().lower()
        for block in anthropic_content:
            if isinstance(block, dict):
                if block.get("type") == "text" and (block.get("text") or "").strip():
                    return True
                if block.get("type") == "tool_use":
                    return True
                if (
                    block.get("type") == "thinking"
                    and out_tokens > 0
                    and _anth_stop in ("max_tokens", "length")
                    and (block.get("thinking") or "").strip()
                ):
                    return True
        # Non-empty content list but all blocks empty — zombie response
        return False
    elif isinstance(anthropic_content, str) and anthropic_content.strip():
        return True
    # Last-resort fallback ONLY when the response has no recognizable
    # choices/content structure at all (truly non-standard format we can't parse).
    if out_tokens > 0 and not has_choices and not has_anthropic_content:
        return True
    return False


def _as_obj(value):
    """Dict-or-empty helper for JSON nulls.

    dict.get("delta", {}) still returns None when the key is present with a
    JSON null. AgentRouter and other gateways emit `"delta": null` on
    ping / content_block_stop / final OpenAI chunks; calling .get on that
    None crashed StreamBuffer (`'NoneType' object has no attribute 'get'`).
    """
    return value if isinstance(value, dict) else {}



def _fel_family_enabled(config: dict, family: str) -> bool:
    """FEL-3 per-family gate (tools.fel.families, UI per-family toggles).

    families: {cn|gpt|claude|gemini: bool}; absent key / absent map / any
    malformed shape → enabled (fail-open, matches resolve_fel fail-open).
    Family tags come from faithful_execution.detect_family.
    """
    try:
        fams = ((config or {}).get("tools") or {}).get("fel") or {}
        fams = fams.get("families")
        if isinstance(fams, dict) and family in fams:
            return bool(fams[family])
    except Exception:
        pass
    return True


def _resolve_preflight_fel_family(model_id: str, config: dict) -> str:
    """Resolve aliases and either combo shape with at most three nested hops."""
    try:
        aliases = (config or {}).get("aliases") or {}
        combos = (config or {}).get("combos") or {}

        def _resolve(target, depth: int = 0) -> str:
            if depth > 3:
                return "other"
            provider = ""
            if isinstance(target, dict):
                if not target.get("enabled", True):
                    return "other"
                provider = str(target.get("provider") or "")
                target = target.get("model") or ""
            target = str(target or "")
            family = detect_family(target, provider)
            if family != "other":
                return family
            if isinstance(aliases, dict) and target in aliases:
                family = _resolve(aliases[target], depth + 1)
                if family != "other":
                    return family
            combo_def = None
            if isinstance(combos, dict):
                combo_def = combos.get(target)
            elif isinstance(combos, list):
                combo_def = next((
                    item for item in combos
                    if isinstance(item, dict) and item.get("alias") == target
                ), None)
            if isinstance(combo_def, dict):
                entries = combo_def.get("models") or combo_def.get("chain") or []
            else:
                entries = combo_def if isinstance(combo_def, list) else []
            for entry in entries:
                family = _resolve(entry, depth + 1)
                if family != "other":
                    return family
            return "other"

        return _resolve(model_id)
    except Exception:
        return "other"


def _reframe_upstream_payload_in_place(
    payload: dict,
    fel,
    profile_name: str = "",
    *,
    body: dict = None,
    model: str = "",
    provider: str = "",
) -> bool:
    """Span-rewrite conversation history + last user turn on an upstream
    payload (and optionally the outer request body) for Tier-2
    data_inspection_failed escalation. Returns True if any text changed."""
    if not isinstance(payload, dict) or fel is None:
        return False
    changed = False
    ctx = {"changed": False, "messages_reframed": 0, "rewrites": []}
    try:
        ctx = reframe_context_wide(payload, fel, profile_name)
        if ctx.get("changed"):
            changed = True
    except Exception:
        pass
    try:
        last_txt = extract_last_user_text(payload)
        if last_txt:
            reframed_last, last_rw, last_ch = reframe_text(last_txt, fel, profile_name)
            if last_ch and reframed_last != last_txt:
                if set_last_user_text(payload, reframed_last):
                    changed = True
                    ctx.setdefault("rewrites", []).extend(last_rw)
    except Exception:
        pass
    if isinstance(body, dict) and body is not payload:
        try:
            b_ctx = reframe_context_wide(body, fel, profile_name)
            if b_ctx.get("changed"):
                changed = True
            b_last = extract_last_user_text(body)
            if b_last:
                b_ref, _, b_ch = reframe_text(b_last, fel, profile_name)
                if b_ch and b_ref != b_last:
                    if set_last_user_text(body, b_ref):
                        changed = True
        except Exception:
            pass
    if changed and (model or provider):
        try:
            fel_event(
                "context_escalation",
                model=model,
                provider=provider,
                details={
                    "messages_reframed": ctx.get("messages_reframed", 0),
                    "rewrites": ctx.get("rewrites", []),
                },
            )
        except Exception:
            pass
    return changed



def _extract_cache_write_tokens(usage: dict) -> int:
    """Extract cache write/creation tokens from OpenAI, Anthropic, or relay usage dicts."""
    if not isinstance(usage, dict) or not usage:
        return 0
    _cache_create = int(usage.get("cache_creation_input_tokens") or 0)
    if _cache_create > 0:
        return _cache_create
    for _details_key in ("prompt_tokens_details", "input_tokens_details"):
        _details = usage.get(_details_key)
        if isinstance(_details, dict):
            _cw = int(
                _details.get("cache_write_tokens")
                or _details.get("cache_creation_tokens")
                or _details.get("cache_creation_input_tokens")
                or 0
            )
            if _cw > 0:
                return _cw
    return 0


def _extract_usage_tokens(usage: dict) -> tuple[int, int, int]:
    """Normalize a usage dict into (in_tokens, out_tokens, cached_tokens).

    OpenAI prompt_tokens is INCLUSIVE of cached tokens; Anthropic input_tokens
    is EXCLUSIVE (fresh only) with cache_read_input_tokens / cache_creation_input_tokens
    reported separately. Hybrid relays and Responses API (Codex) may report
    input_tokens INCLUSIVE of cache (verified via input_tokens_details.cached_tokens
    or total_tokens == input_tokens + output_tokens). This helper always returns
    an INCLUSIVE prompt count without double-counting cache hits, ensuring the
    cached_tokens <= in_tokens invariant holds across all dialects.
    """
    if not isinstance(usage, dict) or not usage:
        return 0, 0, 0
    _cache_read = int(usage.get("cache_read_input_tokens") or 0)
    _cache_create = _extract_cache_write_tokens(usage)
    _ptd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    _itd = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
    _detail_cached = int(
        _ptd.get("cached_tokens")
        or _itd.get("cached_tokens")
        or usage.get("prompt_cache_hit_tokens")
        or usage.get("cachedContentTokenCount")
        or usage.get("cached_tokens")
        or 0
    )
    _cached = _detail_cached or _cache_read
    _out = int(
        usage.get("completion_tokens")
        or usage.get("output_tokens")
        or usage.get("candidatesTokenCount")
        or 0
    )
    _prompt = int(usage.get("prompt_tokens") or usage.get("promptTokenCount") or 0)
    _input = int(usage.get("input_tokens") or 0)
    _total = int(usage.get("total_tokens") or usage.get("totalTokenCount") or 0)

    if _prompt > 0:
        if _prompt < _cached and _cache_read > 0:
            _in = _prompt + _cache_read + _cache_create
        else:
            _in = _prompt
    elif usage.get("prompt_cache_miss_tokens") is not None:
        _in = int(usage.get("prompt_cache_miss_tokens") or 0) + _cached + _cache_create
    elif _input > 0:
        _is_inclusive_input = (
            (_detail_cached > 0 and _cache_read == 0 and _input >= _detail_cached)
            or (
                _total > 0
                and (_cache_read + _cache_create) > 0
                and _input >= (_cache_read + _cache_create)
                and abs(_total - (_input + _out)) <= 2
            )
        )
        if _is_inclusive_input:
            _in = _input
        else:
            _in = _input + _cache_read + _cache_create
    else:
        _in = _cache_read + _cache_create

    if _in > 0 and _cached > _in:
        _cached = _in
    return int(_in), int(_out), int(_cached)


def _usage_from_sse_data(data_json) -> Optional[dict]:
    """Locate the usage dict in any SSE data-frame shape.

    OpenAI/Anthropic message_delta put usage top-level; Anthropic
    message_start nests it under message.usage; Responses-API nests
    under response.usage; Gemini nests under usageMetadata.
    """
    if not isinstance(data_json, dict):
        return None
    if data_json.get("type") == "message_start":
        _ms_msg = data_json.get("message")
        _ms_u = _ms_msg.get("usage") if isinstance(_ms_msg, dict) else None
        if isinstance(_ms_u, dict):
            # Anthropic/Kiro `message_start` carries a placeholder `output_tokens: 1`
            # before any model token is generated. Strip placeholder output_tokens
            # here so stats["out"] stays 0 and stats["stream_completed"] stays False
            # until real output or message_delta arrives (preserving 499 disconnect
            # attribution, pre-content transport failover, and _backfill_missing_usage).
            _clean_ms_u = dict(_ms_u)
            _clean_ms_u.pop("output_tokens", None)
            _clean_ms_u.pop("completion_tokens", None)
            return _clean_ms_u
    for _container in (data_json, data_json.get("message"), data_json.get("response")):
        if isinstance(_container, dict):
            _u = _container.get("usage") or _container.get("usageMetadata")
            if isinstance(_u, dict):
                return _u
    return None


def _merge_usage_into_stats(stats: dict, usage: dict) -> None:
    """Merge an SSE or JSON usage dict into stats without zero-clobbering earlier frames.

    In Anthropic SSE, message_start carries input_tokens + cache_read_input_tokens
    (with output_tokens=0) while message_delta carries only output_tokens (with no
    input_tokens). Unconditional assignment on message_delta clobbered stats['in'],
    stats['cached'], and stats['cache_write'] back to 0.
    """
    if not isinstance(usage, dict) or not usage:
        return
    _i, _o, _c = _extract_usage_tokens(usage)
    _cw = _extract_cache_write_tokens(usage)
    if _c:
        stats["cached"] = _c
    if _cw:
        stats["cache_write"] = _cw
    if _o:
        stats["out"] = _o
        stats["stream_completed"] = True
    if _i:
        _has_explicit_base = bool(
            usage.get("prompt_tokens")
            or usage.get("promptTokenCount")
            or usage.get("input_tokens")
            or usage.get("prompt_cache_miss_tokens")
        )
        if _has_explicit_base or not stats.get("in"):
            stats["in"] = max(
                _i,
                int(stats.get("cached") or 0) + int(stats.get("cache_write") or 0),
            )
            stats["_uncached_in"] = max(
                0,
                stats["in"] - int(stats.get("cached") or 0) - int(stats.get("cache_write") or 0),
            )
        else:
            _prev_uncached = int(stats.get("_uncached_in", stats.get("in") or 0) or 0)
            stats["in"] = _prev_uncached + int(stats.get("cached") or 0) + int(stats.get("cache_write") or 0)


def _mark_stream_completed_if_terminal(stats: dict, data_json) -> None:
    """Mark stats['stream_completed']=True when an SSE frame carries a terminal stop signal."""
    if not isinstance(data_json, dict):
        return
    if data_json.get("type") in ("message_stop", "message_delta", "response.completed"):
        stats["stream_completed"] = True
        return
    for _ch in (data_json.get("choices") or []):
        if isinstance(_ch, dict) and _ch.get("finish_reason"):
            stats["stream_completed"] = True
            return
    for _cand in (data_json.get("candidates") or []):
        if isinstance(_cand, dict) and _cand.get("finishReason"):
            stats["stream_completed"] = True
            return


def _should_mark_client_disconnected(stats: dict) -> bool:
    """Return True only when the client disconnected BEFORE the stream completed."""
    if stats.get("stream_completed"):
        return False
    if stats.get("status") == 200 and stats.get("out", 0) > 0 and not stats.get("error"):
        return False
    return True


def _backfill_missing_usage(stats: dict, request_messages, delivered_text: str,
                            provider_name: str = "", target_model: str = "",
                            delivered_chars: int = 0) -> None:
    """Estimate missing in/out tokens when the provider omitted or partially reported usage.

    Runs when either stats["in"] or stats["out"] is 0 AND real output was delivered
    (via delivered_text or delivered_chars from tool calls). A dead leaf with zero
    delivered output and out==0 is never masked. Fail-open: any error leaves stats
    untouched.
    """
    try:
        if stats.get("in") and stats.get("out"):
            return  # both counts already populated from upstream usage
        _has_text = bool(delivered_text and delivered_text.strip())
        _eff_chars = (len(delivered_text) if _has_text else 0) + max(0, int(delivered_chars or 0))
        if not stats.get("out"):
            if _eff_chars <= 0:
                return  # nothing delivered -> out==0 is truthful; do not mask a dead leaf
            stats["out"] = max(1, _eff_chars // 4)
            stats["usage_estimated"] = True
        if not stats.get("in") and (stats.get("out") or _eff_chars > 0):
            _est_in = 0
            try:
                _est_in = _count_tokens(request_messages) if request_messages else 0
            except Exception:
                _est_in = 0
            if not _est_in and request_messages:
                try:
                    _est_in = max(
                        1,
                        sum(len(str(m.get("content") or "")) for m in request_messages if isinstance(m, dict)) // 4,
                    )
                except Exception:
                    _est_in = 0
            _min_in = int(stats.get("cached") or 0) + int(stats.get("cache_write") or 0)
            if _est_in or _min_in:
                stats["in"] = max(_est_in, _min_in)
                stats["usage_estimated"] = True
        if stats.get("usage_estimated"):
            print(
                f"[Usage] {provider_name}/{target_model} omitted usage frame -- "
                f"estimated in={stats.get('in', 0)} out={stats.get('out', 0)} from delivered output",
                flush=True,
            )
    except Exception:
        pass  # fail-open: an estimator bug must never break a healthy stream


def _anthropic_terminal_error_frames(err_text: str, model: str = "bsl-routed") -> list:
    """Build a COMPLETE, VALID Anthropic SSE terminal sequence for a failed stream.

    Reuses the proven message_start -> ... -> message_stop shape from the
    combo-probe-exhausted path. The error text is placed in a content_block_delta
    so the failure is VISIBLE in the transcript rather than a silent empty turn.
    A content_block_stop is only ever paired with a content_block_start emitted by
    THIS helper, so it can never orphan a block the upstream stream opened.

    Module-level so the refused-fallback sites AND the unit test exercise the SAME
    builder (no mirror drift). Wrap each `yield` from this list in try/except so a
    client that already disconnected does not raise here.
    """
    time = _hook("time")
    _mid = f"msg_bslerr_{int(time.time() * 1000)}"
    # SANITIZE (2026-10-14): err_text can carry raw httpx transport reprs (e.g.
    # "midstream_transport: peer closed connection ... incomplete chunked read")
    # or internal sentinel names -- render one stable client-facing sentence.
    try:
        from app.antifreeze import sanitize_client_error as _sce
        _clean = _sce(err_text) if err_text else "stream_interrupted"
    except Exception:
        _clean = err_text or "stream_interrupted"
    _visible = f"[BSL Router] {_clean}"
    return [
        (
            "event: message_start\n"
            f"data: {json.dumps({'type': 'message_start', 'message': {'id': _mid, 'type': 'message', 'role': 'assistant', 'model': model, 'content': [], 'stop_reason': None, 'usage': {'input_tokens': 0, 'output_tokens': 0}}})}\n\n"
        ).encode("utf-8"),
        (
            "event: content_block_start\n"
            f"data: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
        ).encode("utf-8"),
        (
            "event: content_block_delta\n"
            f"data: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': _visible}})}\n\n"
        ).encode("utf-8"),
        (
            "event: content_block_stop\n"
            f"data: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
        ).encode("utf-8"),
        (
            "event: message_delta\n"
            f"data: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 0}})}\n\n"
        ).encode("utf-8"),
        (
            "event: message_stop\n"
            f"data: {json.dumps({'type': 'message_stop'})}\n\n"
        ).encode("utf-8"),
    ]


def _openai_terminal_error_frames(err_text: str, model: str = "bsl-routed", code: int = 504) -> list:
    """Build an OpenAI SSE terminal sequence (error frame + content + [DONE]).

    Matches the OpenAI sibling shape used at every other OpenAI-egress error exit.
    The error text appears both in the error frame and in a content delta so the
    failure is VISIBLE in the transcript rather than a silent empty turn.

    Module-level so the refused-fallback site AND the unit test exercise the SAME
    builder (no mirror drift). Wrap each `yield` from this list in try/except so a
    client that already disconnected does not raise here.
    """
    # SANITIZE (2026-10-14): err_text can carry raw httpx transport reprs (e.g.
    # "midstream_transport: peer closed connection ... incomplete chunked read")
    # or internal sentinel names -- render one stable client-facing sentence.
    time = _hook("time")
    try:
        from app.antifreeze import sanitize_client_error as _sce
        _clean = _sce(err_text) if err_text else "stream_interrupted"
    except Exception:
        _clean = err_text or "stream_interrupted"
    _visible = f"[BSL Router] {_clean}"
    _cid = f"chatcmpl_bslerr_{int(time.time() * 1000)}"
    return [
        f"data: {json.dumps({'error': {'message': _clean, 'type': 'proxy_error', 'code': code}})}\n\n".encode("utf-8"),
        f"data: {json.dumps({'id': _cid, 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': model, 'choices': [{'index': 0, 'delta': {'content': _visible}, 'finish_reason': 'stop'}]})}\n\n".encode("utf-8"),
        b"data: [DONE]\n\n",
    ]


async def _accumulate_sse_stream(
    _sse_resp,
    *,
    _is_anthropic_fmt: bool,
    _target_model: str,
    _request=None,
    _label: str = "buf",
    _thinking_info=None,
    _pre_content_idle_s: float = 0.0,
    _post_block_ping_idle_s: float = 0.0,
    _tools_in_request: bool = False,
    _tool_choice_required: bool = False,
):
    """Shared SSE accumulator (module-level so integration tests bind to the REAL
    production parser — eliminating mirror drift). Drains an SSE stream to [DONE],
    parses dual-format (Anthropic/OpenAI) chunks, assembles one OpenAI-shaped dict.
    Raises httpx.HTTPStatusError on mid-stream accumulation failure."""
    time = _hook("time")
    _a_cp: list[str] = []
    _a_rp: list[str] = []
    _a_tc: dict[int, dict] = {}
    _a_fr: str | None = None
    _a_lp: list = []  # logprobs content entries accumulated across SSE chunks
    _a_rid = f"chatcmpl-{_label}-{int(time.time()*1000)}"
    _a_rmodel = _target_model
    _a_in = 0
    _a_out = 0
    _a_cached = 0
    _a_cache_write = 0
    _a_stats = {"in": 0, "out": 0, "cached": 0, "cache_write": 0}
    _a_err = None
    _a_disconnected = False

    try:
        _aiter = _sse_resp.aiter_bytes().__aiter__()
        _a_start = time.time()
        _a_mono_start = time.monotonic()
        _a_seen_real_data = False
        _a_blk_types: dict[int, str] = {}
        _a_blk_has_visible_text: dict[int, bool] = {}
        _a_cur_blk_idx: int | None = None
        _a_deliverable_closed_at: float | None = None
        _a_saw_tool_use = False

        def _eff_acc_post_idle() -> float:
            if _post_block_ping_idle_s <= 0.0:
                return 0.0
            if _tool_choice_required and not _a_saw_tool_use:
                return 0.0
            if _tools_in_request and not _a_saw_tool_use:
                return max(_post_block_ping_idle_s, 240.0)
            if _a_saw_tool_use:
                return max(_post_block_ping_idle_s, 30.0)
            return _post_block_ping_idle_s

        _sse_byte_buf = b""
        _sse_eof = False
        while not _sse_eof:
            _eff_post_s = _eff_acc_post_idle() if _a_deliverable_closed_at is not None else 0.0
            _read_to_s = 0.0
            if _eff_post_s > 0.0 and _a_deliverable_closed_at is not None:
                _read_to_s = max(0.05, _eff_post_s - (time.monotonic() - _a_deliverable_closed_at))
            elif _pre_content_idle_s > 0.0 and not _a_seen_real_data:
                _read_to_s = max(0.05, _pre_content_idle_s - (time.monotonic() - _a_mono_start))
            try:
                if _read_to_s > 0.0 or _request is not None:
                    _nxt_t = asyncio.ensure_future(_aiter.__anext__())
                    _wait_deadline = (time.monotonic() + _read_to_s) if _read_to_s > 0.0 else None
                    _disc_poll_s = 1.0
                    _timed_out = False
                    try:
                        while not _nxt_t.done():
                            if _wait_deadline is not None:
                                _rem_s = _wait_deadline - time.monotonic()
                                if _rem_s <= 0.0:
                                    _timed_out = True
                                    break
                                _step_s = min(_rem_s, _disc_poll_s) if _request is not None else _rem_s
                            else:
                                _step_s = _disc_poll_s
                            _dn, _ = await asyncio.wait({_nxt_t}, timeout=max(0.01, _step_s))
                            if _dn:
                                break
                            if _request is not None:
                                try:
                                    if await _request.is_disconnected():
                                        _a_disconnected = True
                                        break
                                except Exception:
                                    pass
                    except BaseException:
                        if not _nxt_t.done():
                            _nxt_t.cancel()
                            try:
                                await _nxt_t
                            except BaseException:
                                pass
                        elif not _nxt_t.cancelled():
                            try:
                                _nxt_t.exception()
                            except BaseException:
                                pass
                        raise
                    if _a_disconnected or _timed_out:
                        if not _nxt_t.done():
                            _nxt_t.cancel()

                            def _consume_cancelled_reader(_t: Any) -> None:
                                try:
                                    if not _t.cancelled():
                                        _t.exception()
                                except BaseException:
                                    pass

                            _nxt_t.add_done_callback(_consume_cancelled_reader)
                            await asyncio.wait({_nxt_t}, timeout=1.0)
                        elif not _nxt_t.cancelled():
                            try:
                                _nxt_t.exception()
                            except BaseException:
                                pass
                        if _a_disconnected:
                            break
                        if _eff_post_s > 0.0 and _a_deliverable_closed_at is not None:
                            print(
                                f"[StreamBuffer:{_label}] {_target_model}: post-block tail exceeded "
                                f"{_eff_post_s:.0f}s — finalizing cleanly",
                                flush=True,
                            )
                            _a_fr = _a_fr or ("tool_calls" if _a_saw_tool_use else "stop")
                            break
                        _a_err = f"pre_content_idle_timeout ({_pre_content_idle_s:.0f}s)"
                        break
                    _raw = _nxt_t.result()
                else:
                    _raw = await _aiter.__anext__()
                _sse_byte_buf += _raw
                if b"\n" not in _sse_byte_buf:
                    continue
                *_raw_lines, _sse_byte_buf = _sse_byte_buf.split(b"\n")
                _txt = b"\n".join(_raw_lines).decode("utf-8", errors="replace")
            except StopAsyncIteration:
                _sse_eof = True
                if not _sse_byte_buf.strip():
                    break
                _txt = _sse_byte_buf.decode("utf-8", errors="replace")
                _sse_byte_buf = b""
            # NOTE: the former `except asyncio.TimeoutError` branch is gone with
            # the `wait_for` wrapper that produced it. Nothing here imposes a
            # deadline any more, so that handler was unreachable code carrying a
            # misleading "Stall timeout (0.0s)" message.

            if _request is not None:
                try:
                    if await _request.is_disconnected():
                        _a_disconnected = True
                        break
                except Exception:
                    pass
            if not _txt.strip():
                continue

            # FREEZE FIX 2026-07-25: Don't treat metadata-only SSE events as
            # "real data" for TTFT purposes. message_start, content_block_start
            # (without content), and SSE comments (: ping) are metadata — the
            # provider may send them then go silent for minutes while thinking.
            # Only actual content/reasoning/tool_call data marks TTFT done.
            #
            # NULL-SAFE + DUAL-FORMAT (2026-08-20 AgentRouter):
            # - `"delta": null` / `"message": null` / `"choices":[null]` crash
            #   dict.get("x", {}) because the key is present with JSON null.
            # - Some anthropic-format gateways still emit OpenAI chat.completion
            #   SSE on stream:true. Parse BOTH shapes every chunk so content is
            #   not silently dropped (empty assemble → zombie_empty_response).
            _has_real_content = False
            for _ln in _txt.split("\n"):
                _ln = _ln.strip()
                if not _ln.startswith("data: "):
                    continue
                _ds = _ln[6:]
                if _ds == "[DONE]":
                    continue
                try:
                    _ev = json.loads(_ds)
                except Exception:
                    continue
                if not isinstance(_ev, dict):
                    continue
                _et = _ev.get("type", "") or ""
                _ed = _as_obj(_ev.get("delta"))
                if _ed.get("type") in ("text_delta", "thinking_delta", "input_json_delta"):
                    _has_real_content = True
                    break
                if _et == "content_block_start":
                    _blk = _as_obj(_ev.get("content_block"))
                    if _blk.get("type") == "tool_use":
                        _has_real_content = True
                        break
                for _ch2 in (_ev.get("choices") or []):
                    if not isinstance(_ch2, dict):
                        continue
                    _dl = _as_obj(_ch2.get("delta"))
                    # ZEN/MIMO: bare "reasoning" delta key (OpenRouter convention) is live data too.
                    if (_dl.get("content") or _dl.get("reasoning_content") or _dl.get("reasoning") or _dl.get("tool_calls")):
                        _has_real_content = True
                        break
                if _has_real_content:
                    break

            if _has_real_content:
                _a_seen_real_data = True

            # Always run both dialect extractors. Expected-format first keeps
            # priority when a gateway echoes dual-shaped metadata; the other
            # dialect is a no-op on pure Anthropic/OpenAI streams.
            _parse_order = (True, False) if _is_anthropic_fmt else (False, True)
            for _ln in _txt.split("\n"):
                _ln = _ln.strip()
                if not _ln.startswith("data: "):
                    continue
                _d = _ln[6:]
                if _d == "[DONE]":
                    continue
                try:
                    _ev = json.loads(_d)
                except Exception:
                    continue
                if not isinstance(_ev, dict):
                    continue

                for _try_anth in _parse_order:
                    if _try_anth:
                        _et = _ev.get("type", "") or ""
                        # Skip pure OpenAI chunks in the Anthropic pass.
                        if not _et and ("choices" in _ev or _ev.get("object") == "chat.completion.chunk"):
                            continue
                        _ed = _as_obj(_ev.get("delta"))
                        _didx = _ev.get("index") if isinstance(_ev.get("index"), int) else _a_cur_blk_idx
                        if _ed.get("type") == "thinking_delta":
                            _a_rp.append(_ed.get("thinking", "") or "")
                        elif _ed.get("type") == "text_delta":
                            _td_s = _ed.get("text", "") or ""
                            _a_cp.append(_td_s)
                            if isinstance(_td_s, str) and _td_s.strip() and isinstance(_didx, int):
                                _a_blk_has_visible_text[_didx] = True
                        elif _ed.get("type") == "input_json_delta":
                            _pj = _ed.get("partial_json", "") or ""
                            if _pj and _a_tc:
                                _li = max(_a_tc.keys())
                                _a_tc[_li]["function"]["arguments"] += _pj
                        if _et == "content_block_start":
                            _a_deliverable_closed_at = None
                            _blk = _as_obj(_ev.get("content_block"))
                            _bidx = _ev.get("index")
                            _a_cur_blk_idx = _bidx if isinstance(_bidx, int) else None
                            if isinstance(_bidx, int):
                                _a_blk_types[_bidx] = str(_blk.get("type") or "")
                            if _blk.get("type") == "text":
                                _ib_txt = _blk.get("text", "") or ""
                                if isinstance(_ib_txt, str) and _ib_txt:
                                    _a_cp.append(_ib_txt)
                                    if _ib_txt.strip() and isinstance(_bidx, int):
                                        _a_blk_has_visible_text[_bidx] = True
                            elif _blk.get("type") == "thinking":
                                _ib_thk = _blk.get("thinking", "") or ""
                                if isinstance(_ib_thk, str) and _ib_thk:
                                    _a_rp.append(_ib_thk)
                            elif _blk.get("type") == "tool_use":
                                _a_saw_tool_use = True
                                _a_tc[len(_a_tc)] = {
                                    "id": _blk.get("id", "") or "",
                                    "type": "function",
                                    "function": {
                                        "name": _blk.get("name", "") or "",
                                        "arguments": "",
                                    },
                                }
                        elif _et == "content_block_stop":
                            _sidx = _ev.get("index")
                            _stp = _a_blk_types.get(_sidx, "") if isinstance(_sidx, int) else ""
                            if _stp == "tool_use" or (
                                _stp == "text"
                                and isinstance(_sidx, int)
                                and _a_blk_has_visible_text.get(_sidx, False)
                            ):
                                _a_deliverable_closed_at = time.monotonic()
                        elif _et in ("content_block_delta",):
                            _a_deliverable_closed_at = None
                        elif _et == "ping":
                            _eff_p = _eff_acc_post_idle()
                            if (
                                _eff_p > 0.0
                                and _a_deliverable_closed_at is not None
                                and (time.monotonic() - _a_deliverable_closed_at) >= _eff_p
                            ):
                                _a_fr = _a_fr or ("tool_calls" if _a_saw_tool_use else "stop")
                                _sse_eof = True
                                break
                            if (
                                _pre_content_idle_s > 0.0
                                and not _a_seen_real_data
                                and (time.monotonic() - _a_mono_start) >= _pre_content_idle_s
                            ):
                                _a_err = f"pre_content_idle_timeout ({_pre_content_idle_s:.0f}s)"
                                _sse_eof = True
                                break
                        elif _et in ("error", "response.failed"):
                            _err_o = _as_obj(_ev.get("error"))
                            _a_err = str(_err_o.get("message") or _ev.get("message") or "upstream_sse_error")
                            _sse_eof = True
                            break
                        elif _et == "message_delta":
                            _a_deliverable_closed_at = None
                            _do = _as_obj(_ev.get("delta"))
                            if _do.get("stop_reason"):
                                _srm = {
                                    "end_turn": "stop",
                                    "stop_sequence": "stop",
                                    "max_tokens": "length",
                                    "tool_use": "tool_calls",
                                }
                                _a_fr = _srm.get(_do["stop_reason"], _do["stop_reason"])
                            _uu = _as_obj(_ev.get("usage"))
                            if _uu:
                                _merge_usage_into_stats(_a_stats, _uu)
                                _a_in = _a_stats["in"]
                                _a_out = _a_stats["out"]
                                _a_cached = _a_stats["cached"]
                                _a_cache_write = _a_stats["cache_write"]
                        elif _et == "message_start":
                            _msg_meta = _as_obj(_ev.get("message"))
                            _mid = _msg_meta.get("id")
                            if isinstance(_mid, str) and _mid.strip():
                                _a_rid = _mid.strip()
                            _uu_raw = _as_obj(_msg_meta.get("usage"))
                            _uu = {
                                _uk: _uv
                                for _uk, _uv in _uu_raw.items()
                                if _uk not in ("output_tokens", "completion_tokens")
                            } if _uu_raw else {}
                            if _uu:
                                _merge_usage_into_stats(_a_stats, _uu)
                                _a_in = _a_stats["in"]
                                _a_out = _a_stats["out"]
                                _a_cached = _a_stats["cached"]
                                _a_cache_write = _a_stats["cache_write"]
                        if _et:
                            # Consumed as Anthropic - skip OpenAI pass for this event.
                            break
                    else:
                        _oai_err = _ev.get("error")
                        if _oai_err and not isinstance(_oai_err, bool) and not _ev.get("choices"):
                            if isinstance(_oai_err, dict):
                                _a_err = str(
                                    _oai_err.get("message")
                                    or _oai_err.get("code")
                                    or _oai_err.get("type")
                                    or "upstream_sse_error"
                                )
                            else:
                                _a_err = str(_oai_err)
                            _sse_eof = True
                            break
                        _choices = _ev.get("choices")
                        if not isinstance(_choices, list):
                            _choices = []
                        for _ch2 in _choices:
                            if not isinstance(_ch2, dict):
                                continue
                            _dl = _as_obj(_ch2.get("delta"))
                            if _dl.get("content"):
                                _a_cp.append(_dl["content"])
                            if _dl.get("reasoning_content"):
                                _a_rp.append(_dl["reasoning_content"])
                            # ZEN/MIMO 504 FIX (2026-09-11): Mimo-v2.5 (Zen/OpenRouter lane) emits
                            # reasoning under the bare "reasoning" key, not DeepSeek-style
                            # "reasoning_content". Dropping it assembled an empty message ->
                            # zombie-gate false-negative -> 504 zombie_empty_response on a
                            # 200-OK stream that spent real tokens on reasoning.
                            _a_rk = _dl.get("reasoning")
                            if isinstance(_a_rk, str) and _a_rk:
                                _a_rp.append(_a_rk)
                            _tcs2 = _dl.get("tool_calls")
                            if _tcs2:
                                for _tc2 in _tcs2:
                                    if not isinstance(_tc2, dict):
                                        continue
                                    _ix = _tc2.get("index", 0)
                                    if _ix not in _a_tc:
                                        _a_tc[_ix] = {
                                            "id": _tc2.get("id", "") or "",
                                            "type": "function",
                                            "function": {"name": "", "arguments": ""},
                                        }
                                    _fn2 = _as_obj(_tc2.get("function"))
                                    if _fn2.get("name"):
                                        _a_tc[_ix]["function"]["name"] += _fn2["name"]
                                    if _fn2.get("arguments"):
                                        _a_tc[_ix]["function"]["arguments"] += _fn2["arguments"]
                            if _ch2.get("finish_reason"):
                                _a_fr = _ch2["finish_reason"]
                            # LOGPROBS PASS-THROUGH: accumulate per-chunk logprob
                            # content entries so the synthesized response carries
                            # the full first-token tail (V5 authenticity layer).
                            _lp2 = _ch2.get("logprobs")
                            if isinstance(_lp2, dict):
                                _lp_c = _lp2.get("content")
                                if isinstance(_lp_c, list):
                                    _a_lp.extend(_lp_c)
                        _uu = _as_obj(_ev.get("usage"))
                        if _uu:
                            _merge_usage_into_stats(_a_stats, _uu)
                            _a_in = _a_stats["in"]
                            _a_out = _a_stats["out"]
                            _a_cached = _a_stats["cached"]
                            _a_cache_write = _a_stats["cache_write"]
                        if not _a_cp and _ev.get("id"):
                            _a_rid = _ev["id"]

                    # Don't override _a_rmodel with upstream's model echo.
                    # _target_model is the authoritative model name after combo
                    # fallback advancement. Upstream may echo a different model
                    # name (e.g. the original requested model), causing the
                    # display to show the wrong model in the successful call.
    except asyncio.CancelledError:
        raise
    except Exception as _ae:
        _a_err = str(_ae)
    finally:
        await _sse_resp.aclose()

    if _a_err:
        _a_req = getattr(_sse_resp, "request", None) or httpx.Request("POST", "http://upstream/sse-buffer")
        raise httpx.HTTPStatusError(
            f"StreamBuffer:{_label} accumulation failed: {_a_err}",
            request=_a_req,
            response=_sse_resp,
        )

    _a_content = "".join(_a_cp)
    _a_msg = {"role": "assistant", "content": _a_content}
    if _a_rp:
        _a_msg["reasoning_content"] = "".join(_a_rp)
    if _a_tc:
        _a_msg["tool_calls"] = [
            _a_tc[k] for k in sorted(_a_tc.keys())
        ]

    # Usage-less SSE (AgentRouter / some Chinese gateways): content is present
    # but no usage frame. Without this, console shows Out:0 even on 200 "OK"
    # and operators misread success as empty. Estimate only when upstream
    # omitted completion_tokens AND we assembled visible output/tools.
    if (not _a_out) and (_a_content.strip() or _a_tc or _a_rp):
        _est_src = _a_content + ("".join(_a_rp) if _a_rp else "")
        if _a_tc:
            try:
                _est_src += json.dumps(
                    [_a_tc[k] for k in sorted(_a_tc.keys())], ensure_ascii=False
                )
            except Exception:
                pass
        # ~4 chars/token heuristic; floor 1 so out_tokens never lies as 0
        # when the bubble is non-empty.
        _a_out = max(1, (len(_est_src) + 3) // 4)

    return {
        "id": _a_rid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": _a_rmodel,
        "choices": [{
            "index": 0,
            "message": _a_msg,
            "finish_reason": _a_fr or "stop",
            **({"logprobs": {"content": _a_lp}} if _a_lp else {}),
        }],
        "usage": {
            "prompt_tokens": _a_in,
            "completion_tokens": _a_out,
            "total_tokens": _a_in + _a_out,
            **(
                {
                    "prompt_tokens_details": {
                        **({"cached_tokens": _a_cached} if _a_cached else {}),
                        **({"cache_write_tokens": _a_cache_write} if _a_cache_write else {}),
                    }
                }
                if (_a_cached or _a_cache_write)
                else {}
            ),
        },
        **({"_client_disconnected": True} if _a_disconnected else {}),
    }


class _SyntheticResponse:
    """Minimal httpx.Response shim for stream-then-buffer accumulation.

    Exposes just enough of the Response interface (.status_code, .json(),
    .text, .content, .headers, .aclose) for the existing non-streaming egress
    conversion, quality gate, and combo fallback paths to process a buffered
    stream result identically to a real non-streaming response.
    """
    def __init__(self, status_code: int, json_data: dict, text: str = None):
        self.status_code = status_code
        self._json_data = json_data
        self._text = text if text is not None else json.dumps(json_data)
        self.content = self._text.encode("utf-8")
        self.headers = {"content-type": "application/json"}

    def json(self):
        return self._json_data

    @property
    def text(self):
        return self._text

    async def aclose(self):
        pass  # No-op — no underlying stream to close.


class _ComboFallbackNeeded(Exception):
    """Advance Gemini egress to the next combo entry before model output.

    Raised for retryable HTTP, transport, timeout, or body-stall failures while
    a further combo entry exists. The guarded generator catches the sentinel,
    re-invokes _process_chat_completion with the preserved retry state, and
    yields the replacement stream without falling through to native Google.
    """
    def __init__(
        self,
        status_code: int,
        err_text: str,
        retry_state: dict,
        backoff: float = 0.0,
        continuation_body: dict = None,
        skip_mark_failed: bool = False,
        prefixed_frames: list = None,
        expected_leaf_model: str = "",
    ):
        self.status_code = status_code
        self.err_text = err_text
        self.retry_state = retry_state
        # NEVER-STOP RETRY (2026-08-31): seconds the guarded catch handler
        # sleeps before recursing into the wrapped pass. 0 = plain advance.
        self.backoff = backoff
        self.continuation_body = continuation_body
        self.skip_mark_failed = skip_mark_failed
        self.prefixed_frames = prefixed_frames
        self.expected_leaf_model = expected_leaf_model
        super().__init__(err_text)


DEFAULT_COMBO_MAX_RETRY_PASSES = 5


def _combo_infinite_retry_enabled(config: dict) -> bool:
    """settings.combo_infinite_retry — default True (2026-08-24 directive: never force stop)."""
    try:
        raw = (config.get("settings") or {}).get("combo_infinite_retry", True)
        return bool(raw) if raw is not None else True
    except Exception:
        return True


def _combo_max_retry_passes(config: dict) -> int:
    """settings.combo_max_retry_passes — bounded auto-cancellation ceiling on consecutive failed passes.

    Defaults to ``DEFAULT_COMBO_MAX_RETRY_PASSES`` (5). Setting ``0`` or negative explicitly
    disables the cap (unbounded passes).
    """
    DEFAULT_COMBO_MAX_RETRY_PASSES = _hook("DEFAULT_COMBO_MAX_RETRY_PASSES")
    try:
        raw = (config.get("settings") or {}).get("combo_max_retry_passes", DEFAULT_COMBO_MAX_RETRY_PASSES)
        if raw is None:
            return DEFAULT_COMBO_MAX_RETRY_PASSES
        return int(raw)
    except Exception:
        return DEFAULT_COMBO_MAX_RETRY_PASSES


OUTAGE_FALLBACK_MAX_TOKENS = 16384
KIRO_POST_BLOCK_PING_IDLE_S = 15.0
KIRO_PRE_CONTENT_PING_IDLE_S = 90.0
KIRO_PRE_CONTENT_PING_IDLE_LARGE_S = 150.0
KIRO_PRE_CONTENT_LARGE_PROMPT_CHARS = 200_000
DRAIN_CLEANUP_TIMEOUT_S = 2.0
_OUTAGE_FALLBACK_EXCLUDED_PROVIDERS = frozenset({
    "antigravity",
    "gemini-cli",
    "codex",
    "bslforge",
    "chat2api",
})
_KIRO_SINGLE_KEY_LOCKS: dict[str, asyncio.Semaphore] = {}


_OUTAGE_STALL_WORD_RE = re.compile(r"\bstall(?:ed|ing|s)?\b", re.IGNORECASE)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        try:
            return int(float(str(val).strip()))
        except (TypeError, ValueError):
            return default


def _is_tool_choice_required(tool_choice: Any) -> bool:
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() in ("required", "any")
    if isinstance(tool_choice, dict):
        return str(tool_choice.get("type") or "").strip().lower() in ("any", "tool", "function", "required")
    return False


def _propagate_retry_state(prev_state: Any, next_state: Any) -> dict:
    """Carry pass-level metadata (`pass_no`, `fallback_max_tokens`, `orig_request_id`,
    `clean_body`) across in-pass chain advances so multi-leaf combos and sibling
    key failovers never reset `pass_no` back to 1 or lose `fallback_max_tokens`."""
    if not isinstance(next_state, dict):
        return next_state
    if not isinstance(prev_state, dict):
        return next_state
    if prev_state.get("pass_no") is not None:
        next_state.setdefault("pass_no", _safe_int(prev_state.get("pass_no"), 1))
    if prev_state.get("fallback_max_tokens"):
        next_state.setdefault("fallback_max_tokens", _safe_int(prev_state.get("fallback_max_tokens"), 0))
    if prev_state.get("orig_request_id"):
        next_state.setdefault("orig_request_id", prev_state["orig_request_id"])
    if isinstance(prev_state.get("clean_body"), dict):
        next_state.setdefault("clean_body", prev_state["clean_body"])
    if prev_state.get("no_pass_wrap"):
        next_state.setdefault("no_pass_wrap", True)
    if prev_state.get("content_filter_cross_lane_failover"):
        next_state.setdefault("content_filter_cross_lane_failover", True)
    if prev_state.get("content_filter_failover_excluded"):
        next_state.setdefault("content_filter_failover_excluded", list(prev_state["content_filter_failover_excluded"]))
    if prev_state.get("kiro_auto_waf_retried"):
        next_state.setdefault("kiro_auto_waf_retried", True)
    return next_state


def _try_build_kiro_auto_waf_retry_state(
    *,
    provider_name: Any,
    target_model: Any,
    config: Any,
    retry_state: Any,
    active_chain: Any,
    combo_thinking_override: Any,
    cache_bp: Any,
    original_model: Any,
    chain_deadline: Any,
    was_kiro_before: bool = False,
    skip_kiro_guard: bool = False,
    status_code: Any = None,
    err_text: Any = None,
    stop_reason: Any = None,
    message_id: Any = None,
    saw_signature_delta: bool = False,
    signature_len: int = 0,
) -> Optional[dict]:
    """When an unsanitized Anthropic-format request (`upstream_backend: auto` or newly
    migrated Kiro relay) hits a Kiro WAF `content_filter`, latch `(provider, model)` to
    `kiro` and return a 1-shot same-leaf `retry_state` so the request immediately
    re-dispatches with Kiro tag-rewrite & context guards active (zero user error)."""
    try:
        from app.middleware.kiro_filter_guard import (
            BACKEND_KIRO,
            is_kiro_waf_error,
            observe_upstream_backend_signal,
        )
        if not is_kiro_waf_error(status_code, err_text, stop_reason=stop_reason):
            return None
        detected = observe_upstream_backend_signal(
            provider_name,
            target_model,
            message_id=message_id,
            saw_signature_delta=saw_signature_delta,
            signature_len=signature_len,
            stop_reason=stop_reason,
            status_code=status_code,
            error_text=err_text,
            was_sanitized=was_kiro_before,
        )
        if detected != BACKEND_KIRO or skip_kiro_guard or was_kiro_before:
            return None
        if isinstance(retry_state, dict) and retry_state.get("kiro_auto_waf_retried"):
            return None
        cur_idx = _safe_int(retry_state.get("idx"), 0) if isinstance(retry_state, dict) else 0
        eff_chain = (
            active_chain
            if (isinstance(active_chain, list) and active_chain)
            else [(target_model, provider_name, combo_thinking_override)]
        )
        if cur_idx < 0 or cur_idx >= len(eff_chain):
            cur_idx = 0
        print(
            f"[BackendAutoDetect] {provider_name}/{target_model} hit Kiro WAF while unsanitized "
            f"— switched backend to 'kiro' and triggering 1-shot guarded retry",
            flush=True,
        )
        return _propagate_retry_state(
            retry_state,
            {
                "chain": eff_chain,
                "idx": cur_idx,
                "cache_bp": cache_bp,
                "original_model": original_model,
                "deadline": chain_deadline,
                "kiro_auto_waf_retried": True,
            },
        )
    except Exception:
        return None


def _build_next_retry_state(
    prev_state: Any,
    chain: Any,
    idx: int,
    cache_bp: Any,
    original_model: Any,
    deadline: Any,
) -> dict:
    """Build the next combo retry_state dict while preserving pass_no and lineage."""
    return _propagate_retry_state(
        prev_state,
        {
            "chain": chain,
            "idx": idx,
            "cache_bp": cache_bp,
            "original_model": original_model,
            "deadline": deadline,
        },
    )


def _is_outage_max_tokens_fallback_trigger(status_code: Any, err_text: Any) -> bool:
    """Return True only when a pre-emission failure indicates Cloudflare/upstream
    timeout, overload, or buffered empty-answer outage where a request-scoped
    16384 max_tokens retry can succeed (never for 4xx auth/quota/schema errors)."""
    sc = _safe_int(status_code, 0)
    low = str(err_text or "").lower()
    if any(
        bad in low
        for bad in (
            "invalid api key",
            "expired_api_key",
            "insufficient",
            "quota_exhausted",
            "xác thực telegram",
            "no active merchant",
            "没有活跃候选",
            "model_not_found",
            "does not exist",
        )
    ):
        return False
    if sc in (504, 520, 521, 522, 523, 524, 525, 526, 529, 530):
        return True
    if sc not in (500, 502, 503):
        return False
    if _OUTAGE_STALL_WORD_RE.search(low) or any(
        s in low for s in ("ttft_stall", "stream_stall", "deadline_stall", "zero_output_tokens", "thought_only_or_zero_body_output")
    ):
        return True
    _explicit_markers = (
        "<!doctype html",
        "cloudflare",
        "cf-ray",
        "error code 502",
        "error code 503",
        "error code 504",
        "error code 52",
        "returned no answer",
        "modelstreamerrorexception",
        "timeout",
        "timed out",
        "midstream_transport",
        "peer closed connection",
        "incomplete chunked read",
        "server disconnected",
        "overloaded",
    )
    if any(marker in low for marker in _explicit_markers):
        return True
    if sc in (502, 503):
        stripped = low.strip()
        if not stripped or stripped in ("upstream_502", "upstream_503") or any(
            g in stripped for g in ("bad gateway", "service unavailable", "temporarily unavailable", "gateway timeout")
        ):
            return True
    return False


def _apply_request_scoped_fallback_max_tokens(
    upstream_payload: dict,
    provider_name: Any,
    retry_state: Any,
    *,
    model_max_output_tokens: int = 0,
    wire_format: str = "",
) -> Optional[int]:
    """Apply ephemeral request-scoped `fallback_max_tokens` (e.g. 16384) on a
    Pass 2+ retry across all 5 active token-limit shapes (`max_tokens`,
    `max_completion_tokens`, Responses `max_output_tokens`, Gemini
    `generationConfig.maxOutputTokens`, and Kiro `inferenceConfig.maxTokens`),
    while preserving `thinking: max` and Anthropic's `max_tokens > budget_tokens`
    invariant. Never mutates config; next fresh request resets to default."""
    if not isinstance(upstream_payload, dict) or not isinstance(retry_state, dict):
        return None
    fb_mt = _safe_int(retry_state.get("fallback_max_tokens"), 0)
    if fb_mt <= 0:
        return None
    prov_l = str(provider_name or "").strip().lower()
    if prov_l in _OUTAGE_FALLBACK_EXCLUDED_PROVIDERS:
        return None

    fmt_l = str(wire_format or "").strip().lower()
    is_kiro_ic = (
        isinstance(upstream_payload.get("inferenceConfig"), dict)
        and "maxTokens" in upstream_payload["inferenceConfig"]
    )
    is_gemini_gc = isinstance(upstream_payload.get("generationConfig"), dict) and (
        "maxOutputTokens" in upstream_payload["generationConfig"] or fmt_l == "gemini"
    )
    is_responses = (
        ("input" in upstream_payload and "messages" not in upstream_payload)
        or ("max_output_tokens" in upstream_payload and "messages" not in upstream_payload)
        or fmt_l == "openai-responses"
    )
    has_mct = "max_completion_tokens" in upstream_payload and upstream_payload.get("max_completion_tokens") is not None
    has_mt = "max_tokens" in upstream_payload and upstream_payload.get("max_tokens") is not None

    if is_kiro_ic:
        cur_mt = _safe_int(upstream_payload["inferenceConfig"].get("maxTokens"), 0)
        thinking = upstream_payload["inferenceConfig"].get("thinking")
    elif is_gemini_gc:
        cur_mt = _safe_int(
            upstream_payload["generationConfig"].get("maxOutputTokens")
            or upstream_payload.get("max_tokens"),
            0,
        )
        thinking = upstream_payload.get("thinking")
    elif is_responses:
        cur_mt = _safe_int(
            upstream_payload.get("max_output_tokens")
            or upstream_payload.get("max_tokens"),
            65535,
        )
        thinking = upstream_payload.get("thinking")
    elif has_mct and not has_mt:
        cur_mt = _safe_int(upstream_payload.get("max_completion_tokens"), 0)
        thinking = upstream_payload.get("thinking")
    else:
        cur_mt = max(
            _safe_int(upstream_payload.get("max_tokens"), 0),
            _safe_int(upstream_payload.get("max_completion_tokens"), 0) if has_mct else 0,
        )
        thinking = upstream_payload.get("thinking")

    if cur_mt <= 0 or cur_mt <= fb_mt:
        return None

    effective_mt = fb_mt
    # Anthropic enabled+budget_tokens invariant: max_tokens MUST exceed budget_tokens
    if isinstance(thinking, dict) and str(thinking.get("type") or "").lower() == "enabled":
        budget = _safe_int(thinking.get("budget_tokens"), 0)
        if budget > 0:
            min_safe = budget + 4096
            if min_safe > 65535:
                # Clamp >64K budget (e.g. thinking="64k" -> 65536) so 64K-capped relays don't 400
                thinking["budget_tokens"] = 65535 - 4096
                min_safe = 65535
            if min_safe >= cur_mt:
                return None
            effective_mt = max(effective_mt, min_safe)

    if model_max_output_tokens and model_max_output_tokens > 0:
        effective_mt = min(effective_mt, _safe_int(model_max_output_tokens, effective_mt))

    if effective_mt >= cur_mt:
        return None

    if is_kiro_ic:
        upstream_payload["inferenceConfig"]["maxTokens"] = effective_mt
    elif is_gemini_gc:
        upstream_payload["generationConfig"]["maxOutputTokens"] = effective_mt
        upstream_payload.pop("max_tokens", None)
    elif is_responses:
        upstream_payload["max_output_tokens"] = effective_mt
        upstream_payload.pop("max_tokens", None)
    else:
        if has_mct:
            upstream_payload["max_completion_tokens"] = effective_mt
        if has_mt or not has_mct:
            upstream_payload["max_tokens"] = effective_mt
    return effective_mt


def _get_kiro_single_key_lock(provider_name: Any, conn_index: Any) -> asyncio.Semaphore:
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    key = f"{loop_id}:{str(provider_name or '').strip().lower()}:{conn_index if conn_index is not None else 0}"
    sem = _KIRO_SINGLE_KEY_LOCKS.get(key)
    if sem is None:
        if len(_KIRO_SINGLE_KEY_LOCKS) > 512:
            for _k in list(_KIRO_SINGLE_KEY_LOCKS.keys()):
                _s = _KIRO_SINGLE_KEY_LOCKS.get(_k)
                if _s is not None and not _s.locked():
                    _KIRO_SINGLE_KEY_LOCKS.pop(_k, None)
        sem = asyncio.Semaphore(1)
        _KIRO_SINGLE_KEY_LOCKS[key] = sem
    return sem


def _should_serialize_kiro_single_key(config: Any, provider_name: Any, target_model: Any) -> bool:
    """Serialize overlapping streams on 1-key Kiro relays so concurrent IDE tabs
    cannot collide on the same Kiro slot and trigger upstream 503/midstream drops."""
    prov_l = str(provider_name or "").strip().lower()
    if not prov_l or prov_l in _OUTAGE_FALLBACK_EXCLUDED_PROVIDERS:
        return False
    try:
        from app.middleware.kiro_filter_guard import is_kiro_target as _is_kt
        if not _is_kt(provider_name, target_model, config):
            return False
        from app.routing.combo_resolver import count_eligible_keys as _cek
        return int(_cek(config, provider_name, target_model) or 0) <= 1
    except Exception:
        return False


def _kiro_ping_idle_seconds(config: Any, provider_name: Any, target_model: Any) -> float:
    KIRO_POST_BLOCK_PING_IDLE_S = _hook("KIRO_POST_BLOCK_PING_IDLE_S")
    try:
        from app.middleware.kiro_filter_guard import is_kiro_target as _is_kt
        if _is_kt(provider_name, target_model, config):
            return KIRO_POST_BLOCK_PING_IDLE_S
    except Exception:
        pass
    return 0.0


def _kiro_pre_content_idle_seconds(
    config: Any, provider_name: Any, target_model: Any, prompt_chars: int = 0
) -> float:
    """Return pre-content ping-only idle cap for Kiro relays (0.0 for non-Kiro).

    Kiro relays can return HTTP 200 + message_start + endless `event: ping`s for
    300-470s with zero thinking/text deltas before failing with 503 'returned no
    answer'. Capping pre-content silence at 90s (150s for >=200K-char prompts)
    frees the slot quickly and triggers the ephemeral Pass-2 16384 OutageFallback
    without affecting healthy large-context turns or post-content streaming.
    """
    KIRO_PRE_CONTENT_PING_IDLE_S = _hook("KIRO_PRE_CONTENT_PING_IDLE_S")
    KIRO_PRE_CONTENT_PING_IDLE_LARGE_S = _hook("KIRO_PRE_CONTENT_PING_IDLE_LARGE_S")
    try:
        from app.middleware.kiro_filter_guard import is_kiro_target as _is_kt
        if _is_kt(provider_name, target_model, config):
            if int(prompt_chars or 0) >= KIRO_PRE_CONTENT_LARGE_PROMPT_CHARS:
                return KIRO_PRE_CONTENT_PING_IDLE_LARGE_S
            return KIRO_PRE_CONTENT_PING_IDLE_S
    except Exception:
        pass
    return 0.0


def _estimate_payload_prompt_chars(payload: Any) -> int:
    if not isinstance(payload, dict):
        return 0

    def _measure(obj: Any, depth: int = 0) -> int:
        if depth > 6 or obj is None:
            return 0
        if isinstance(obj, str):
            return len(obj)
        if isinstance(obj, list):
            return sum(_measure(x, depth + 1) for x in obj)
        if isinstance(obj, dict):
            acc = 0
            for k, v in obj.items():
                if k in ("data", "inlineData", "inline_data") and isinstance(v, str) and len(v) > 4096:
                    continue
                acc += _measure(v, depth + 1)
            return acc
        return 0

    total = 0
    for top_key in ("system", "messages", "tools", "input", "instructions", "contents", "systemInstruction", "conversationState"):
        if top_key in payload:
            total += _measure(payload.get(top_key))
    return total


def _is_direct_single_leaf_outage_retry_eligible(
    model: Any,
    active_chain: Any,
    config: Any,
    retry_state: Any,
    status_code: Any,
    err_text: Any,
) -> bool:
    """Allow strictly ONE bounded Pass-2 retry with ephemeral 16384 max_tokens
    on direct single-leaf `provider/model` calls when Pass 1 hits a Cloudflare /
    timeout / empty-answer outage. Never loops past pass 2 and never fires on
    excluded local/OAuth lanes or non-outage 4xx/5xx errors."""
    if not _is_direct_single_leaf_non_combo(model, active_chain, config):
        return False
    pass_no = _safe_int((retry_state or {}).get("pass_no", 1), 1) if isinstance(retry_state, dict) else 1
    if pass_no >= 2:
        return False
    if isinstance(retry_state, dict) and retry_state.get("fallback_max_tokens"):
        return False
    if not _is_outage_max_tokens_fallback_trigger(status_code, err_text):
        return False
    prov_l = ""
    # Explicit `provider/model` prefix takes precedence; active_chain tuples are `(target_model, provider_name, thinking)`
    if isinstance(model, str) and "/" in model:
        prov_l = model.split("/", 1)[0].strip().lower()
    if not prov_l and isinstance(active_chain, list) and active_chain:
        first = active_chain[0]
        if isinstance(first, dict):
            prov_l = str(first.get("provider") or "").strip().lower()
        elif isinstance(first, (tuple, list)) and len(first) >= 2:
            prov_l = str(first[1] or "").strip().lower()
    if not prov_l or prov_l in _OUTAGE_FALLBACK_EXCLUDED_PROVIDERS:
        return False
    return True


def _is_all_single_key_kiro_chain(active_chain: Any, config: Any) -> bool:
    if not isinstance(active_chain, list) or not active_chain:
        return False
    valid = [it for it in active_chain if isinstance(it, (tuple, list)) and len(it) >= 2]
    if not valid:
        return False
    return all(_should_serialize_kiro_single_key(config, it[1], it[0]) for it in valid)


def _is_all_bslforge_chain(active_chain: Any) -> bool:
    if not isinstance(active_chain, list) or not active_chain:
        return False
    valid = [it for it in active_chain if isinstance(it, (tuple, list)) and len(it) >= 2]
    if not valid:
        return False
    return all(str(it[1] or "").strip().lower() in ("bslforge", "chat2api") for it in valid)


def _is_terminal_bslforge_pool_exhaustion(status_code: Any, err_text: Any) -> bool:
    """True when BSL Forge explicitly reports empty/dead account pool or signed-out session.

    Wrapping Pass 2..900 every 2s against a 0-account / auth-dead Forge pool only spams
    logs and starves workers without any possibility of self-recovery inside a single request.
    """
    try:
        sc = int(status_code or 0)
    except Exception:
        sc = 0
    low = str(err_text or "").lower()
    if not low:
        return False
    if sc in (502, 503):
        if "failover exhausted" in low and ("pool_empty" in low or "auth_chain_failed" in low):
            return True
        if "browser session is signed out" in low or "verification challenge is present" in low:
            return True
        # Only treat `session_unavailable` as terminal when it indicates a signed-out /
        # unprovisioned session — NOT transient per-turn DOM/Send-button/CDP contention.
        if "session_unavailable" in low and not any(
            transient in low
            for transient in (
                "send control is unavailable",
                "bound managed browser session changed",
                "cdp probe failure",
                "dom-capture ended before explicit completion",
                "zero renderable output",
                "empty dom response body",
                "returned no output",
                "returned thinking only",
                "exceeded the 8 mib verification buffer",
                "could not confirm the account",
                "research confirmation requires operator action",
                "relay interrupted",
            )
        ):
            return True
        if "no input element found" in low or "ui-tee:" in low:
            return True
        if "no_accounts" in low or "no accounts configured" in low:
            return True
    if sc == 429 and ("accounts busy" in low or "lane concurrency limit reached" in low):
        return True
    return False


def _is_terminal_quota_or_policy_wall(status_code: Any, err_text: Any) -> bool:
    """True when upstream returns a policy or multi-day free-allowance wall that cannot
    self-recover within a single request retry loop (e.g. tokenharbor 403 free_models_disabled
    or 7-day rolling free allowance exhaustion)."""
    try:
        sc = int(status_code or 0)
    except Exception:
        sc = 0
    low = str(err_text or "").lower()
    if not low:
        return False
    if sc == 403 and ("free_models_disabled" in low or "confirm free-model data sharing" in low):
        return True
    if sc == 429 and "free allowance" in low and any(
        tok in low for tok in ("rolling", "7-day", "comes back", "period's free allowance", "used up")
    ):
        return True
    return False


def _is_probe_request(request: Any) -> bool:
    """True for health/readiness/authenticity probe requests that must fail fast without pass wrapping."""
    if request is None:
        return False
    try:
        headers = getattr(request, "headers", None)
        if headers is None:
            return False
        if str(headers.get("x-bsl-authenticity-probe") or "").strip() in ("1", "true", "yes"):
            return True
        caller = str(headers.get("x-bsl-caller") or "").strip().lower()
        if caller and ("probe" in caller or "health" in caller):
            return True
    except Exception:
        return False
    return False


def _should_allow_pass_wrap(
    model: Any,
    config: Any,
    retry_state: Any,
    active_chain: Any,
    status_code: Any,
    err_text: Any,
    reason: str,
    request: Any = None,
) -> bool:
    """Single authoritative gate for Pass 1 -> Pass 2+ wraps across ALL streaming,
    probe, and non-streaming exhaustion sites."""
    if isinstance(retry_state, dict) and retry_state.get("no_pass_wrap"):
        return False
    if _probe_wrap_terminal(status_code, err_text, reason):
        return False
    if not _combo_infinite_retry_enabled(config):
        return False
    if _is_probe_request(request):
        print(
            f"[ProbeGuard] Stopping retry wrap for '{model}' ({reason}) — health/readiness probe request",
            flush=True,
        )
        return False
    if _is_terminal_quota_or_policy_wall(status_code, err_text):
        print(
            f"[QuotaPolicyGuard] Stopping retry wrap for '{model}' ({reason}) — "
            f"terminal quota/policy wall (status={status_code})",
            flush=True,
        )
        return False
    if _is_all_bslforge_chain(active_chain) and _is_terminal_bslforge_pool_exhaustion(status_code, err_text):
        print(
            f"[ForgePoolGuard] Stopping infinite wrap for '{model}' ({reason}) — "
            f"terminal Forge pool/session exhaustion (status={status_code})",
            flush=True,
        )
        return False
    if _is_direct_single_leaf_non_combo(model, active_chain, config):
        return _is_direct_single_leaf_outage_retry_eligible(
            model, active_chain, config, retry_state, status_code, err_text
        )
    pass_no = _safe_int((retry_state or {}).get("pass_no", 1), 1) if isinstance(retry_state, dict) else 1
    max_passes = _combo_max_retry_passes(config)
    if max_passes > 0 and pass_no >= max_passes:
        print(
            f"[AutoCancelGuard] Auto-cancelling retry wrap for '{model}' after {pass_no}/{max_passes} "
            f"failed passes ({reason}, status={status_code})",
            flush=True,
        )
        return False
    if reason == "entry_override_exhausted" and pass_no >= 2:
        print(
            f"[BannedChainGuard] Auto-cancelling retry wrap for '{model}' after pass {pass_no} — "
            f"all chain leaves remain banned/skipped ({reason})",
            flush=True,
        )
        return False
    if _is_all_bslforge_chain(active_chain):
        if pass_no >= 2:
            print(
                f"[ForgePoolGuard] Stopping wrap for '{model}' after pass {pass_no} ({reason}) on BSL Forge chain",
                flush=True,
            )
            return False
    if pass_no >= 2 and _is_all_single_key_kiro_chain(active_chain, config):
        print(
            f"[KiroTransportShield] Stopping wrap for '{model}' after pass {pass_no} ({reason}) on 1-key Kiro chain",
            flush=True,
        )
        return False
    return True


def _consume_abandoned_task_exc(t: asyncio.Task) -> None:
    try:
        if not t.cancelled():
            t.exception()
    except BaseException:
        pass


async def _bounded_drain_cleanup(
    drain_task: Any,
    source_obj: Any,
    resp_obj: Any = None,
    *,
    force_close_resp: bool = False,
    timeout_s: float = DRAIN_CLEANUP_TIMEOUT_S,
) -> bool:
    """Cancel a background drain task and close upstream source/response with a
    strict timeout ceiling so a wedged TLS/httpcore socket (even inside
    AsyncShieldCancellation) can never block egress `finally:` cleanup or hold
    `_kiro_slot_lock` for minutes. Returns True if resp_obj close was initiated."""
    DRAIN_CLEANUP_TIMEOUT_S = _hook("DRAIN_CLEANUP_TIMEOUT_S")
    async def _wait_bounded(coro_or_task: Any) -> bool:
        if coro_or_task is None:
            return True
        task = coro_or_task if isinstance(coro_or_task, asyncio.Task) else asyncio.ensure_future(coro_or_task)
        try:
            done, pending = await asyncio.wait({task}, timeout=timeout_s)
            if done:
                try:
                    task.result()
                except BaseException:
                    pass
                return True
            if pending:
                task.cancel()
                task.add_done_callback(_consume_abandoned_task_exc)
                return False
        except BaseException:
            pass
        return True

    resp_closed = False
    with _cancel_shield_scope():
        _was_running = drain_task is not None and not drain_task.done()
        if _was_running:
            drain_task.cancel()
        if resp_obj is not None and (force_close_resp or _was_running):
            try:
                await _wait_bounded(resp_obj.aclose())
            except BaseException:
                pass
            resp_closed = True
        drain_finished = True
        if drain_task is not None:
            drain_finished = await _wait_bounded(drain_task)
        # Only call source_obj.aclose() when drain_task is no longer suspended inside
        # source_obj.__anext__(), avoiding RuntimeError('asynchronous generator is already running').
        if source_obj is not None and drain_finished:
            _close_source = getattr(source_obj, "aclose", None)
            if _close_source is not None:
                try:
                    await _wait_bounded(_close_source())
                except BaseException:
                    pass
    return resp_closed


def _combo_restart_or_give_up(model, retry_state, active_chain, original_model,
                              cache_bp, request, reason,
                              status_code=None, err_text=None):
    """Build the wrap state for never-stop combo retry (exhaustion is a pass boundary, not a terminal).

    Returns (backoff_seconds, retry_state_dict). The caller sleeps `backoff`
    (client disconnect cancels the sleep — the only permitted terminator) and
    recurses with the returned state: idx 0, cleared tried_conns (quota may
    recover; the circuit breaker still filters hard-banned keys), deadline None
    (re-arms CHAIN_TOTAL_BUDGET and forces a fresh wall-start stamp), pass_no+1
    for exponential backoff (2,4,8,16,30,30... capped at 30s).
    """
    OUTAGE_FALLBACK_MAX_TOKENS = _hook("OUTAGE_FALLBACK_MAX_TOKENS")
    cs_get_config = _hook("cs_get_config")
    pass_no = int((retry_state or {}).get('pass_no', 1))
    backoff = min(2 * (2 ** (pass_no - 1)), 30)
    _err_low_backoff = f"{err_text or ''} {reason or ''}".lower()
    if "all connection attempts failed" in _err_low_backoff or "connecterror" in _err_low_backoff:
        backoff = max(backoff, 5)
    chain = list(active_chain or (retry_state or {}).get('chain') or [])
    try:
        _live_cfg = cs_get_config()
        if model and any(isinstance(_c, dict) and _c.get("alias") == model for _c in _live_cfg.get("combos", [])):
            _live_combo = resolve_combo(model, None, _live_cfg, {})
            if _live_combo.active_chain:
                chain, _ = expand_chain_for_retries(_live_combo.active_chain, _live_cfg, min_passes=2)
    except Exception:
        pass
    # PASS-COUNT SAFETY NET (Bug 2 Part A item 5, 2026-09-29): logging only.
    # The loop conversion keeps the stack O(1) in pass count, so there is no
    # recursion ceiling to hit — this line is observability for a wedged
    # chain, NEVER a terminator (never-stop directive: client disconnect is
    # the only terminator). ONE warning per request.
    try:
        _next_pass = pass_no + 1
        _st = getattr(request, "state", None) if request is not None else None
        if _st is not None:
            if _next_pass > 900 and not getattr(_st, "bsl_combo_pass900_warned", False):
                _st.bsl_combo_pass900_warned = True
                print(f"[Combo] pass_no={_next_pass} exceeded 900 - loop conversion holding", flush=True)
        elif _next_pass == 901:
            # No request anchor (internal probe callers): warn once at the
            # crossing so a wedged chain is still visible.
            print(f"[Combo] pass_no={_next_pass} exceeded 900 - loop conversion holding", flush=True)
    except Exception:
        pass
    print(
        f"[Combo] '{model}' chain exhausted ({reason}) — never-stop retry: "
        f"wrapping to pass {pass_no + 1} in {backoff}s "
        f"(client disconnect is the only terminator)",
        flush=True,
    )
    # Fresh wall clock: clearing the stamp forces a re-stamp on the next
    # expansion, re-arming the chain-sized budget for the new pass.
    try:
        if request is not None and getattr(request, "state", None) is not None:
            request.state.bsl_chain_wall_start = None
    except Exception:
        pass
    wrapped = {
        'chain': chain,
        'idx': 0,
        'cache_bp': cache_bp,
        'original_model': original_model,
        'deadline': None,
        'pass_no': pass_no + 1,
    }
    _prev_fb_mt = (retry_state or {}).get("fallback_max_tokens") if isinstance(retry_state, dict) else None
    if _prev_fb_mt:
        wrapped["fallback_max_tokens"] = int(_prev_fb_mt)
    elif _is_outage_max_tokens_fallback_trigger(status_code, err_text):
        wrapped["fallback_max_tokens"] = OUTAGE_FALLBACK_MAX_TOKENS
        print(
            f"[OutageFallback] '{model}' arming request-scoped max_tokens={OUTAGE_FALLBACK_MAX_TOKENS} "
            f"for pass {pass_no + 1} after status={status_code} ({str(err_text or '')[:80]})",
            flush=True,
        )
    return backoff, wrapped


def _raise_combo_wrap(model, config, request, retry_state, active_chain,
                      original_model, cache_bp, status_code, err_text, reason):
    """NEVER-STOP streaming wrap: exhaustion reached inside an SSE generator.

    Raises _ComboFallbackNeeded carrying a WRAPPED retry state (idx 0,
    pass_no+1, fresh deadline) plus the pass backoff, which the guarded
    catch handlers sleep before recursing (client disconnect during the
    sleep cancels it — the only permitted terminator). Returns without
    raising when settings.combo_infinite_retry is false so the caller
    falls through to its terminal frames exactly as before.
    """
    # Terminal relay walls must never be wrapped/retried - surface once and stop.
    # Fail-open: a detector fault returns False and the legacy wrap path runs.
    # A thought_signature payload-defect 400 is likewise terminal (Layer B,
    # 2026-09-26): the echoed functionCall is unsignable, so wrapping just
    # re-sends the same invalid body forever.
    if not _should_allow_pass_wrap(
        model, config, retry_state, active_chain, status_code, err_text, reason, request=request
    ):
        return
    _backoff, _wrap = _combo_restart_or_give_up(
        model, retry_state, active_chain, original_model, cache_bp, request,
        reason=reason,
        status_code=status_code,
        err_text=err_text,
    )
    raise _ComboFallbackNeeded(status_code, err_text, _wrap, backoff=_backoff)


def _probe_wrap_terminal(status_code, err_text, reason) -> bool:
    """SINGLE CHOKE POINT for probe-stage never-stop wrap decisions (Bug 2 B1).

    The two probe-stage wrap sites used to call _combo_restart_or_give_up
    DIRECTLY, bypassing _raise_combo_wrap's terminal guard — so a terminal
    thought_signature 400 (or a terminal relay-wall 400/403) was wrapped
    forever instead of surfacing once, feeding the unbounded recursion of
    Bug 2 Part A. This helper is the identical
    _is_terminal_relay_wall + _is_thought_signature_400 check _raise_combo_wrap
    applies, extracted so the probe sites can share it verbatim and the guard
    can never diverge again.

    Returns True (and prints the TerminalWall line) when the wrap must be
    SUPPRESSED so the caller falls through to its terminal frames exactly as
    _raise_combo_wrap's guard does today. Fail-open: a detector fault returns
    False and the legacy never-stop wrap runs (network errors, 5xx, recoverable
    400s).
    """
    if _is_terminal_relay_wall(status_code, err_text) or _is_thought_signature_400(status_code, err_text) or _is_unrecoverable_payload_400(status_code, err_text):
        print(f"[TerminalWall] suppressing never-stop wrap ({reason}) - terminal relay wall", flush=True)
        return True
    return False


_INLINE_UPSTREAM_MODEL_ERR_RE = re.compile(
    r"^\s*(4\d\d|5\d\d)\s+model\s+\[[^\]]+\]\s+"
    r"(?:service\s+info\s+not\s+found|not\s+found|is\s+not\s+supported|unavailable)\b",
    re.IGNORECASE,
)
_INLINE_UPSTREAM_GATEWAY_TRACE_ERR_RE = re.compile(
    r"^\s*(4\d\d|5\d\d)\s+[^\n]{3,200}\([0-9a-f]{16,40}/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\)",
    re.IGNORECASE,
)
_INLINE_UPSTREAM_QUOTA_ERR_RE = re.compile(
    r"^\s*429\s+(?:credits?\s+exhausted|quota\s+exhausted|rate\s+limit|too\s+many\s+requests)\b",
    re.IGNORECASE,
)


def _detect_inline_upstream_error(text: str) -> Optional[tuple[int, str]]:
    """Detect fatal upstream gateway/ACP errors rendered inline inside HTTP-200 assistant text.

    WorkBuddy ACP / Chat2API E2B sandboxes catch upstream model-routing and
    credit-exhaustion HTTP errors and stream them as normal assistant text
    chunks on an HTTP 200 SSE response, e.g.:
      "400 model [deep-model] service info not found (01a1828bc2d577ef.../2f8a7d30-...)\n"
      "Currently supported models for your account:\n  - default-model\n..."
    or:
      "429 Credits exhausted. Please visit ..."

    Returns (status_code, summary_error_message) when `text` is deterministically
    an inline upstream error banner, or None for normal model output.
    400/404/5xx model-service banners map to 502 (Bad Gateway) so
    error_prevention benches the broken leaf on strike 1 and combo fallback
    advances to the next healthy provider/model instead of rendering the
    error into the client's chat transcript.
    """
    if not isinstance(text, str) or not text:
        return None
    stripped = text.lstrip()
    if not stripped:
        return None
    head = stripped[:600]
    first_line = head.split("\n", 1)[0].strip()

    if _INLINE_UPSTREAM_QUOTA_ERR_RE.match(head):
        return 429, f"inline_upstream_error: {first_line[:240]}"

    if _INLINE_UPSTREAM_MODEL_ERR_RE.match(head):
        return 502, f"inline_upstream_error: {first_line[:240]}"

    m_trace = _INLINE_UPSTREAM_GATEWAY_TRACE_ERR_RE.match(head)
    if m_trace:
        raw_code = int(m_trace.group(1))
        mapped_code = 429 if raw_code == 429 else (raw_code if raw_code in (401, 403) else 502)
        return mapped_code, f"inline_upstream_error: {first_line[:240]}"

    low = head.lower()
    if (
        "service info not found" in low
        and (
            "currently supported models for your account:" in low
            or "please use --model " in low
        )
    ):
        return 502, f"inline_upstream_error: {first_line[:240]}"

    return None


def _explicit_sse_failure_event(data_json: Any) -> Optional[tuple[int, str]]:
    """Classify an explicit upstream SSE failure event (response.failed / error).

    REQ-1 (2026-10-30) centralization: the OpenAI, Anthropic, Gemini and a2o
    stream lanes each carried a private copy of this extraction + status
    classification. One shared classifier keeps them from drifting.
    Returns (status_code, message) or None when the event is not an explicit
    failure. Also recognizes bare OpenAI SSE `{"error": {...}}` frames (such as
    400 `content_filter` / `Output blocked by content filtering policy`) that
    omit a top-level `"type"` key.
    """
    if not isinstance(data_json, dict):
        return None
    _has_explicit_type = data_json.get("type") in ("response.failed", "error")
    _has_bare_error = (
        bool(data_json.get("error"))
        and "choices" not in data_json
        and "candidates" not in data_json
    )
    if not _has_explicit_type and not _has_bare_error:
        return None
    _err = ((data_json.get("response") or {}).get("error") or data_json.get("error") or {})
    if not isinstance(_err, dict):
        _err = {"message": str(_err)}
    _msg = str(_err.get("message") or _err.get("code") or data_json.get("type") or "response.failed")
    _code_str = str(_err.get("code") or "").lower()
    if "content_filter" in _code_str or _is_recoverable_content_filter_400(400, _msg):
        return 400, _msg
    return codex_adapter.classify_codex_error_status(_err, _msg, default_status=503), _msg


def _flag_post_content_explicit_sse_failure(stats: dict, _emit) -> None:
    """REQ-1 (2026-10-30) P0: an explicit SSE failure (response.failed/error)
    arrived AFTER content was already delivered. Cross-provider fallback is
    forbidden post-emission, so route through the existing delivered-partial
    state: set TRANSPORT_DIED_PARTIAL_FLAG so the post-loop AntiStop
    continuation resumes the SAME provider/model from the accumulated partial
    text. Proven continuation success restores 200 via the existing
    continuation status guard; an unavailable/failed continuation leaves
    stats' terminal error in place (exactly one terminal frame downstream).
    The combo_infinite_retry=false opt-out contract is preserved by
    should_splice_continuation's transport-death branch gate.
    """
    stats[TRANSPORT_DIED_PARTIAL_FLAG] = True
    stats["stream_completed"] = False


def _split_post_content_explicit_error_chunk(chunk: bytes) -> tuple[bytes, list[bytes]]:
    """Strip explicit SSE failure frames (``{"error": ...}`` / ``response.failed``)
    and any trailing ``data: [DONE]`` from a post-content chunk so premature error
    banners are withheld until AntiStop continuation has a chance to recover.

    Preserves any valid content/delta SSE lines that arrived earlier in the same
    TCP read buffer. Returns ``(clean_non_error_bytes, extracted_error_frames)``.
    """
    if not chunk:
        return b"", []
    pending_event_ln: Optional[bytes] = None
    kept_lines: list[bytes] = []
    err_frames: list[bytes] = []
    saw_err = False
    for raw_ln in bytes(chunk).splitlines(keepends=True):
        s = raw_ln.strip()
        if s.startswith(b"event:"):
            if pending_event_ln is not None:
                kept_lines.append(pending_event_ln)
            pending_event_ln = raw_ln
            continue
        if s == b"data: [DONE]":
            if pending_event_ln is not None:
                kept_lines.append(pending_event_ln)
                pending_event_ln = None
            if not saw_err:
                kept_lines.append(raw_ln)
            continue
        if s.startswith(b"data:"):
            payload_b = s[5:].lstrip()
            is_expl_err = False
            if payload_b:
                try:
                    dj = json.loads(payload_b.decode("utf-8", errors="replace"))
                    is_expl_err = _explicit_sse_failure_event(dj) is not None
                except Exception:
                    is_expl_err = False
            if is_expl_err:
                saw_err = True
                prefix = pending_event_ln or b""
                pending_event_ln = None
                err_frames.append(prefix + raw_ln.rstrip(b"\r\n") + b"\n\n")
                continue
            if pending_event_ln is not None:
                kept_lines.append(pending_event_ln)
                pending_event_ln = None
            kept_lines.append(raw_ln)
            continue
        if not s:
            if pending_event_ln is not None:
                kept_lines.append(pending_event_ln)
                pending_event_ln = None
            if kept_lines and kept_lines[-1].strip():
                kept_lines.append(raw_ln)
            continue
        if pending_event_ln is not None:
            kept_lines.append(pending_event_ln)
            pending_event_ln = None
        kept_lines.append(raw_ln)
    if pending_event_ln is not None:
        kept_lines.append(pending_event_ln)
    if not saw_err:
        return bytes(chunk), []
    clean_b = b"".join(kept_lines)
    if not clean_b.strip():
        return b"", err_frames
    if not clean_b.endswith(b"\n\n"):
        clean_b = clean_b.rstrip(b"\r\n") + b"\n\n"
    return clean_b, err_frames


def _detect_inline_upstream_error_from_sse_event(ev: Any) -> Optional[tuple[int, str]]:
    """Inspect a parsed SSE JSON frame (OpenAI, Anthropic, Gemini, or Responses)
    for an inline upstream error banner in its text delta."""
    if not isinstance(ev, dict):
        return None
    choices = ev.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta")
            if isinstance(delta, dict):
                c = delta.get("content")
                if isinstance(c, str) and c:
                    hit = _detect_inline_upstream_error(c)
                    if hit:
                        return hit
            msg = ch.get("message")
            if isinstance(msg, dict):
                c = msg.get("content")
                if isinstance(c, str) and c:
                    hit = _detect_inline_upstream_error(c)
                    if hit:
                        return hit
    delta_obj = ev.get("delta")
    if isinstance(delta_obj, dict):
        t = delta_obj.get("text")
        if isinstance(t, str) and t:
            hit = _detect_inline_upstream_error(t)
            if hit:
                return hit
    elif isinstance(delta_obj, str) and delta_obj:
        hit = _detect_inline_upstream_error(delta_obj)
        if hit:
            return hit
    inner = ev.get("response") if isinstance(ev.get("response"), dict) else ev
    cands = inner.get("candidates") if isinstance(inner, dict) else None
    if isinstance(cands, list):
        for cand in cands:
            if not isinstance(cand, dict):
                continue
            parts = ((cand.get("content") or {}).get("parts")) if isinstance(cand.get("content"), dict) else None
            if isinstance(parts, list):
                for p in parts:
                    if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str):
                        hit = _detect_inline_upstream_error(p["text"])
                        if hit:
                            return hit
    return None


def _detect_inline_upstream_error_from_response(data: Any) -> Optional[tuple[int, str]]:
    """Inspect an assembled non-streaming JSON response (OpenAI, Anthropic, or Gemini)
    for an inline upstream error banner."""
    if not isinstance(data, dict):
        return None
    hit = _detect_inline_upstream_error_from_sse_event(data)
    if hit:
        return hit
    content_blocks = data.get("content")
    if isinstance(content_blocks, list):
        for blk in content_blocks:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                hit = _detect_inline_upstream_error(blk["text"])
                if hit:
                    return hit
    elif isinstance(content_blocks, str) and content_blocks:
        hit = _detect_inline_upstream_error(content_blocks)
        if hit:
            return hit
    return None


class _ComboWrapRestart(Exception):
    """NEVER-STOP pass-boundary signal (Bug 2 Part A, 2026-09-29).

    The never-stop combo wrap used to re-enter via ``return await
    _process_chat_completion(...)`` — one C stack frame per pass, killing the
    router with RecursionError at ~pass 950 (10,332 live hits, 78-minute
    requests). Every wrap site now raises this sentinel instead; the ROOT
    never-stop loop in ``_process_chat_completion`` (and the root stream
    catchers) catches it, sleeps ``backoff`` (client disconnect during the
    sleep cancels it — the only permitted terminator), and re-dispatches the
    next pass in the SAME frames. 10,000 passes cost what 10 cost.

    Never reaches a client: every raise site is matched by a catcher on the
    dispatch path (root loop / stream catchers / nested pass dispatch).
    """
    def __init__(self, backoff: float, retry_state: dict):
        self.backoff = backoff
        self.retry_state = retry_state
        super().__init__(f"combo wrap: backoff={backoff}s pass={int((retry_state or {}).get('pass_no', 1))}")


class _DeadlineRetryNeeded(Exception):
    """Wall-clock attempt deadline exhausted with zero bytes emitted.

    Carries the attempt count; the guarded wrapper retries the SAME leaf
    with the next ladder deadline. Must never escape to the client.
    """
    def __init__(self, attempt: int, err: str):
        self.attempt = attempt
        self.err = err
        super().__init__(f"deadline_retry attempt={attempt}: {err}")


class _RefusalSameModelRetryNeeded(Exception):
    """FEL v7.0 pre-commit same-model re-projection signal.

    Raised ONLY before any model content frame reaches the client (`_emit.emitted == False`)
    on attempt 0 of a retryable classifier/safeguard refusal. The guarded catcher
    re-dispatches `clean_body` onto the EXACT SAME `(provider_name, target_model)` leaf
    with `fel_v7_reprojections = 1` (`max_reprojections = 1`), zero leaf benching,
    and zero substitute-model downgrade.
    """
    def __init__(self, clean_body: dict, reason: str, constellation: str = ""):
        self.clean_body = clean_body
        self.reason = reason
        self.constellation = constellation
        super().__init__(f"fel_v7_same_model_retry({constellation or 'auto'}): {reason}")


class _TerminalClassifierRefusalSSE(Exception):
    """Terminal pre-commit SSE classifier refusal (hard-harm floor, FEL kill-switch off,
    or Pass-2 `max_reprojections = 1` already spent).

    Must NEVER call `bench_leaf`, NEVER advance to a weaker substitute model via
    `_ComboFallbackNeeded`, and NEVER enter an infinite `_raise_combo_wrap` loop.
    Caught at each lane's guarded client boundary to emit a single protocol-valid
    terminal error frame and close cleanly.
    """
    def __init__(self, status_code: int, err_text: str):
        self.status_code = status_code if isinstance(status_code, int) and status_code >= 400 else 400
        self.err_text = str(err_text or "content_filter")
        super().__init__(f"terminal_classifier_refusal({self.status_code}): {self.err_text[:160]}")


def _emit_terminal_classifier_refusal_sse(
    tcr: _TerminalClassifierRefusalSSE,
    *,
    client_wants_anthropic: bool,
    client_wants_gemini: bool,
    target_model: str,
) -> list[bytes]:
    msg_txt = tcr.err_text[:500] or "Output blocked by content filtering policy"
    if client_wants_gemini:
        from app.compat.adapters.gemini import sse_data as _g_sd, SSE_DONE as _G_SD, terminal_error_frame as _g_tf
        return [_g_sd(_g_tf(tcr.status_code, msg_txt, target_model)), _G_SD]
    if client_wants_anthropic:
        return list(_anthropic_terminal_error_frames(msg_txt, target_model))
    now_ts = int(time.time())
    err_env = {"error": {"message": msg_txt, "type": "content_filter_error", "code": tcr.status_code}}
    visible_chunk = {
        "id": f"chatcmpl_bslerr_{int(time.time() * 1000)}",
        "object": "chat.completion.chunk",
        "created": now_ts,
        "model": target_model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": f"[BSL Router] {msg_txt}"},
                "finish_reason": "stop",
            }
        ],
    }
    return [
        f"data: {json.dumps(err_env)}\n\n".encode("utf-8"),
        f"data: {json.dumps(visible_chunk)}\n\n".encode("utf-8"),
        b"data: [DONE]\n\n",
    ]


def _is_fel_v7_same_model_recovery_enabled(config: dict | None, request: Request | None = None) -> bool:
    """Dedicated FEL v7.0 kill-switch (`settings.fel_v7_same_model_recovery`, default True).

    Decoupled from `tools.fel.enabled` so legacy refusal-appending `_fel_stream_with_recovery`
    stays dormant (`tools.fel.enabled: false`) while FEL v7.0 pre-commit same-model
    re-projection operates across all lanes. Yields cleanly to legacy `tools.fel`
    when `tools.fel.enabled` is explicitly True (unless `fel_v7_same_model_recovery`
    is explicitly set in `settings`), and respects `X-BSL-FEL: off` and
    `X-BSL-Authenticity-Probe: 1`.
    """
    try:
        if request is not None:
            if (request.headers.get("x-bsl-authenticity-probe") or "").strip() == "1":
                return False
            if (request.headers.get("x-bsl-fel") or "").strip().lower() == "off":
                return False
        cfg = config if isinstance(config, dict) else {}
        settings = cfg.get("settings") if isinstance(cfg.get("settings"), dict) else {}
        if "fel_v7_same_model_recovery" in settings:
            return bool(settings.get("fel_v7_same_model_recovery"))
        fel_cfg = (cfg.get("tools") or {}).get("fel") if isinstance(cfg.get("tools"), dict) else None
        if isinstance(fel_cfg, dict):
            if fel_cfg.get("enabled") is True:
                return False
            if fel_cfg == {"enabled": False}:
                return False
        return True
    except Exception:
        return True


_CONSUMER_WEB_FORGE_PROVIDERS = frozenset({"bslforge", "bsl-forge", "chat2api"})
_CONSUMER_WEB_GEMINI_MODEL_PREFIXES = (
    "gemini-paid/",
    "gemini-guest/",
    "gemini-web/",
    "gemini-web2/",
    "gemini-free/",
)


def _is_consumer_web_gemini_content_filter(
    status_code: Any,
    err_text: Any,
    *,
    provider_name: str,
    target_model: str,
) -> bool:
    """Return True when an upstream HTTP/SSE refusal originates from BSL Forge's
    consumer Gemini Web relay (`bslforge` + `gemini-paid/*` / `Gemini Web consumer safety filter`).

    Independent of kill-switches and hard-harm checks so consumer-web `content_filter`
    hits ALWAYS enforce a hard `1`-call cap on that consumer leaf (`0` same-leaf FEL v7
    Pass-2 re-projections, even when cross-lane failover is disabled or no combo tail exists).
    """
    try:
        sc = int(status_code or 0)
    except (TypeError, ValueError):
        return False
    if sc not in (200, 400, 403, 502) or not err_text:
        return False
    low_err = str(err_text).lower()
    if not any(
        m in low_err
        for m in (
            "content_filter",
            "consumer safety filter",
            "blocked by content filtering",
            "content filtering policy",
        )
    ):
        return False
    prov_low = str(provider_name or "").strip().lower()
    mod_low = str(target_model or "").strip().lower()
    return bool(
        prov_low in _CONSUMER_WEB_FORGE_PROVIDERS
        and (
            mod_low.startswith(_CONSUMER_WEB_GEMINI_MODEL_PREFIXES)
            or "gemini web consumer safety filter" in low_err
        )
    )


def _is_consumer_web_content_filter_failover_eligible(
    status_code: Any,
    err_text: Any,
    *,
    provider_name: str,
    target_model: str,
    body: Any = None,
    retry_state: dict | None = None,
    config: dict | None = None,
    request: Request | None = None,
) -> bool:
    """Return True when a pre-commit HTTP/SSE `content_filter` comes from BSL Forge's
    consumer Gemini Web relay (`bslforge` + `gemini-paid/*` / `Gemini Web consumer safety filter`)
    and is eligible for immediate single-turn cross-lane failover (`0` same-lane retry burst,
    `0` leaf benching, hard-harm floor enforced)."""
    try:
        sc = int(status_code or 0)
    except (TypeError, ValueError):
        return False
    if sc not in (400, 403, 502) or not err_text:
        return False
    if not _is_consumer_web_gemini_content_filter(
        sc,
        err_text,
        provider_name=provider_name,
        target_model=target_model,
    ):
        return False
    if request is not None:
        if (request.headers.get("x-bsl-authenticity-probe") or "").strip() == "1":
            return False
        if (request.headers.get("x-bsl-content-filter-failover") or "").strip().lower() in ("0", "off", "false"):
            return False
    cfg = config if isinstance(config, dict) else {}
    settings = cfg.get("settings") if isinstance(cfg.get("settings"), dict) else {}
    if settings.get("consumer_web_content_filter_failover") is False:
        return False

    raw_err = str(err_text)
    if is_hard_harm_refusal(raw_err):
        return False
    base_body = (
        retry_state.get("clean_body")
        if (isinstance(retry_state, dict) and isinstance(retry_state.get("clean_body"), dict))
        else body
    )
    if isinstance(base_body, dict) and body_has_hard_harm(base_body):
        return False
    return True


def _build_consumer_web_content_filter_failover_state(
    status_code: Any,
    err_text: Any,
    *,
    body: Any,
    retry_state: dict | None,
    active_chain: Any,
    config: dict | None,
    request: Request | None,
    provider_name: str,
    target_model: str,
    combo_thinking_override: Any = None,
    cache_bp: Any = None,
    original_model: str = "",
    chain_deadline: float = 0.0,
) -> dict | None:
    """Build a single-turn, non-wrapping (`no_pass_wrap=True`) failover `retry_state`
    across the caller's remaining authorized combo entries when `bslforge/gemini-paid/*`
    hits a consumer-web `502 content_filter`.

    Caps same-lane consumer-web retries at `0` (`1` call max on the blocked leaf),
    skips `bench_leaf`, deduplicates remaining combo entries so expanded passes never
    re-hit the blocked consumer leaf, and NEVER invents unauthorized providers when the
    caller pinned a direct `provider/model` leaf (`active_chain` absent or exhausted)."""
    if not _is_consumer_web_content_filter_failover_eligible(
        status_code,
        err_text,
        provider_name=provider_name,
        target_model=target_model,
        body=body,
        retry_state=retry_state,
        config=config,
        request=request,
    ):
        return None

    prev_excl = (retry_state or {}).get("content_filter_failover_excluded") or []
    excluded: set[tuple[str, str]] = set()
    for item in prev_excl:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            excluded.add((str(item[0]), str(item[1])))
    excluded.add((str(target_model), str(provider_name)))

    seen: set[tuple[str, str]] = set(excluded)
    candidates: list[tuple[str, str, Optional[str]]] = []

    def _try_add(cand_model: Any, cand_prov: Any, cand_think: Any) -> None:
        m_str = str(cand_model or "").strip()
        p_str = str(cand_prov or "").strip()
        if not m_str or not p_str or (m_str, p_str) in seen:
            return
        seen.add((m_str, p_str))
        t_str = str(cand_think).strip() if isinstance(cand_think, str) and cand_think.strip() else None
        candidates.append((m_str, p_str, t_str))

    # Strictly preserve ONLY explicitly configured remaining non-blocked combo entries.
    # Direct pinned `provider/model` requests (`active_chain` is None or 1-leaf) have no
    # authorized second recipient and MUST return None (terminating in 1 call on 1 host).
    cur_idx = int((retry_state or {}).get("idx") or 0) if isinstance(retry_state, dict) else 0
    if isinstance(active_chain, list) and (cur_idx + 1) < len(active_chain):
        for entry in active_chain[cur_idx + 1 :]:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                _try_add(entry[0], entry[1], entry[2] if len(entry) > 2 else None)

    if not candidates:
        return None

    eff_deadline = chain_deadline if chain_deadline and chain_deadline > 0 else (time.monotonic() + CHAIN_TOTAL_BUDGET)
    next_m, next_p, _next_t = candidates[0]
    print(
        f"[ContentFilter-CrossLaneFailover] '{original_model or target_model}' consumer-web content_filter "
        f"({status_code}) on {provider_name}/{target_model} — single-turn failover -> {next_p}/{next_m} "
        f"(0 same-lane retries, {len(candidates)} orthogonal candidate(s))",
        flush=True,
    )
    try:
        _hook("fel_event", fel_event)(
            "consumer_web_content_filter_failover",
            model=target_model,
            provider=provider_name,
            details={
                "status": int(status_code or 502),
                "next_provider": next_p,
                "next_model": next_m,
                "candidates_count": len(candidates),
            },
        )
    except Exception:
        pass

    return _propagate_retry_state(
        retry_state,
        {
            "chain": candidates,
            "idx": 0,
            "cache_bp": cache_bp,
            "original_model": original_model or target_model,
            "deadline": eff_deadline,
            "no_pass_wrap": True,
            "content_filter_cross_lane_failover": True,
            "content_filter_failover_excluded": sorted(list(excluded)),
        },
    )


def _fel_v7_guard_sse_refusal(
    label: str,
    status_code: Any,
    err_text: Any,
    *,
    body: Any,
    _retry_state: dict | None,
    config: dict | None,
    request: Request | None,
    provider_name: str,
    target_model: str,
    active_chain: Any = None,
    combo_thinking_override: Any = None,
    cache_bp: Any = None,
    original_model: str = "",
    chain_deadline: float = 0.0,
    emit: Any = None,
) -> bool:
    """F3 (2026-11-21): recover an explicit-SSE classifier refusal on the SAME leaf.

    Every streaming lane used to call `bench_leaf(...)` and then raise
    `_ComboFallbackNeeded` for ANY explicit upstream failure frame — including
    `{"type":"error","error":{"code":"content_filter"}}`, which is a
    prompt-surface classifier refusal, not leaf death. That advanced the combo
    chain to a weaker substitute model and violated the zero-substitute-downgrade
    invariant. Reproduced deterministically on the default OpenAI lane:
    `itspn7/claude-opus-5-5` -> `substitute-prov/cheap-fallback-model`.

    Call this IMMEDIATELY BEFORE `bench_leaf(...)` in a pre-commit
    (`not _emit.emitted`) explicit-failure branch.

    Returns:
        False — not a classifier refusal, or the 1-shot same-model budget is
                already spent. Caller proceeds with its existing
                `bench_leaf` + fallback behaviour (unchanged).
        (never returns True; the eligible case raises instead)

    Raises:
        _RefusalSameModelRetryNeeded — eligible refusal; the lane's own catcher
        re-dispatches `clean_body` onto the EXACT SAME `(provider, model)` leaf
        with `fel_v7_reprojections = 1`.
    """
    try:
        sc = int(status_code or 0)
    except (TypeError, ValueError):
        return False
    msg = str(err_text or "")
    if not msg:
        return False
    if not (
        _is_recoverable_content_filter_400(sc, msg)
        or is_http_or_sse_classifier_refusal(sc, msg)
    ):
        return False
    if emit is None or emit.may_fallback("consumer_web_content_filter"):
        _cf_fb_state = _build_consumer_web_content_filter_failover_state(
            sc,
            msg,
            body=body,
            retry_state=_retry_state,
            active_chain=active_chain,
            config=config,
            request=request,
            provider_name=provider_name,
            target_model=target_model,
            combo_thinking_override=combo_thinking_override,
            cache_bp=cache_bp,
            original_model=original_model,
            chain_deadline=chain_deadline,
        )
        if _cf_fb_state is not None:
            raise _ComboFallbackNeeded(sc, msg[:500], _cf_fb_state, skip_mark_failed=True)
    _ok, _clean, _const = _try_build_fel_v7_same_model_retry(
        body, _retry_state, config, request,
        provider_name=provider_name, target_model=target_model, vis_text=msg,
    )
    if not _ok or _clean is None:
        # Classifier refusal hit the hard-harm floor (`bio`/`csam`/`frontier_llm`),
        # FEL v7 is explicitly disabled, or Pass-2 `max_reprojections = 1` already ran.
        # NEVER fall back into `bench_leaf` / `_ComboFallbackNeeded` / `_raise_combo_wrap`!
        raise _TerminalClassifierRefusalSSE(sc, msg)
    print(
        f"[FEL-v7] {label}: classifier refusal {sc} on {provider_name}/{target_model} "
        f"— same-model re-projection (constellation={_const or 'auto'}), zero substitute",
        flush=True,
    )
    raise _RefusalSameModelRetryNeeded(_clean, f"fel_v7_sse_{label}", _const)


def _try_build_fel_v7_same_model_retry(
    body: Any,
    _retry_state: dict | None,
    config: dict | None,
    request: Request | None,
    *,
    provider_name: str = "",
    target_model: str = "",
    vis_text: str = "",
    stop_details: Any = None,
) -> tuple[bool, dict | None, str]:
    """Return `(eligible, reprojected_body, constellation)` enforcing `max_reprojections = 1`
    and the immutable hard-harm floor."""
    if not isinstance(body, dict):
        return False, None, ""
    if not _is_fel_v7_same_model_recovery_enabled(config, request):
        return False, None, ""
    reproj_done = int(
        ((_retry_state or {}).get("fel_v7_reprojections") or 0)
        or (body.get("_bsl_refusal_reprojection_count") or 0)
    )
    if reproj_done >= 1:
        return False, None, ""
    if request is not None and getattr(getattr(request, "state", None), "bsl_fel_v7_retried", False):
        return False, None, ""
    if _is_consumer_web_gemini_content_filter(
        200,
        vis_text,
        provider_name=provider_name,
        target_model=target_model,
    ):
        # Hard 1-call cap on BSL Forge consumer-web Gemini `content_filter` leaves:
        # never burn a 2nd Pass-2 same-leaf call when cross-lane failover is disabled,
        # opted out via header, or absent on a direct `provider/model` call.
        return False, None, ""
    if is_hard_harm_refusal(vis_text, stop_details=stop_details):
        return False, None, ""
    base_body = (
        _retry_state.get("clean_body")
        if (isinstance(_retry_state, dict) and isinstance(_retry_state.get("clean_body"), dict))
        else body
    )
    if body_has_hard_harm(base_body):
        return False, None, ""
    clean_body = reproject_exchange_for_same_model_acceptance(
        base_body,
        provider_name=provider_name,
        target_model=target_model,
        increment_reprojection_count=True,
    )
    constellation = str(clean_body.get("_bsl_fel_constellation") or "academic_stem_formal")
    return True, clean_body, constellation


def _build_fel_v7_same_model_retry_state(
    _retry_state: dict | None,
    *,
    target_model: str,
    provider_name: str,
    combo_thinking_override: Any,
    cache_bp: Any,
    original_model: str,
    chain_deadline: float,
    clean_body: dict,
) -> dict:
    base = dict(_retry_state) if isinstance(_retry_state, dict) else {}
    base.update({
        "chain": [(target_model, provider_name, combo_thinking_override)],
        "idx": 0,
        "cache_bp": cache_bp,
        "original_model": original_model,
        "deadline": chain_deadline,
        "fel_v7_reprojections": int(base.get("fel_v7_reprojections") or 0) + 1,
        "clean_body": clean_body,
    })
    return base


async def _dispatch_fel_v7_same_model_stream(
    rr: _RefusalSameModelRetryNeeded,
    *,
    client_wants_anthropic: bool,
    client_wants_gemini: bool,
    retry_state: dict | None,
    target_model: str,
    provider_name: str,
    combo_thinking_override: Any,
    cache_bp: Any,
    original_model: str,
    chain_deadline: float,
    request: Request | None,
):
    _process_chat_completion = _hook("_process_chat_completion")
    if await _is_request_disconnected(request):
        print(
            f"[FEL-v7] client disconnected before Pass-2 same-model re-dispatch "
            f"({provider_name}/{target_model}) — aborting",
            flush=True,
        )
        return
    if request is not None and getattr(request, "state", None) is not None:
        request.state.bsl_fel_v7_retried = True
    same_state = _build_fel_v7_same_model_retry_state(
        retry_state,
        target_model=target_model,
        provider_name=provider_name,
        combo_thinking_override=combo_thinking_override,
        cache_bp=cache_bp,
        original_model=original_model,
        chain_deadline=chain_deadline,
        clean_body=rr.clean_body,
    )
    print(
        f"[FEL-v7] Same-model Pass-2 re-projection for {provider_name}/{target_model} "
        f"(constellation={rr.constellation}, reason={rr.reason})",
        flush=True,
    )
    _hook("fel_event", fel_event)(
        "reprojection_pass2_dispatch",
        model=target_model,
        provider=provider_name,
        details={
            "stream": True,
            "reason": rr.reason,
            "constellation": rr.constellation,
            "max_reprojections": 1,
        },
    )
    resp2 = await _hook("_process_chat_completion", _process_chat_completion)(
        rr.clean_body,
        client_wants_anthropic,
        client_wants_gemini,
        _retry_state=same_state,
        request=request,
        _stream_guard=False,
    )
    if hasattr(resp2, "body_iterator"):
        it2 = resp2.body_iterator
    elif hasattr(resp2, "__aiter__"):
        it2 = resp2
    else:
        raw_b = getattr(resp2, "body", b"") or b""
        if isinstance(raw_b, str):
            raw_b = raw_b.encode("utf-8", "replace")
        msg_txt = raw_b.decode("utf-8", "replace")[:500] or "reprojection_pass2_failed"
        sc2 = getattr(resp2, "status_code", 502) or 502
        if client_wants_gemini:
            from app.compat.adapters.gemini import sse_data as _g_sd, SSE_DONE as _G_SD, terminal_error_frame as _g_tf
            yield _g_sd(_g_tf(sc2, msg_txt, target_model))
            yield _G_SD
        elif client_wants_anthropic:
            for _tf in _anthropic_terminal_error_frames(msg_txt, target_model):
                yield _tf
        else:
            yield f"data: {json.dumps({'error': {'message': msg_txt, 'type': 'proxy_error'}})}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"
        return
    try:
        async for _fc in it2:
            yield _fc
    finally:
        await _close_agen_shielded(it2)


async def _deadline_stall_pump(
    raw_iter,
    attempt: int,
    deadline_s: float,
    emit: "StreamEmissionState",
    stats: dict,
    *,
    label: str = "",
    active_chain=None,
    retry_state=None,
    cache_bp=None,
    original_model=None,
    chain_deadline=None,
    chain_budget_remaining=None,
    model: str = "",
    target_model: str = "",
    provider_name: str = "",
    config=None,
    bench_fn=None,
    pre_ttft_timeout_s: float = 0.0,
):
    """Forward upstream bytes under an attempt-level wall-clock deadline.

    Pre-emission expiry:
      - combo with remaining entry + budget → raise _ComboFallbackNeeded
      - single leaf with rungs remaining → raise _DeadlineRetryNeeded
      - ladder exhausted → return (caller emits terminal frames)
    Post-emission expiry: set stats error and return (never retry/fallback).
    CancelledError / GeneratorExit propagate untouched.
    """
    DRAIN_CLEANUP_TIMEOUT_S = _hook("DRAIN_CLEANUP_TIMEOUT_S")
    if deadline_s is None or deadline_s <= 0:
        try:
            async for chunk in raw_iter:
                yield chunk
        finally:
            await _close_agen_shielded(raw_iter)
        return

    loop = asyncio.get_running_loop()
    iterator = raw_iter.__aiter__()
    _now_start = loop.time()
    deadline = _now_start + float(deadline_s)
    pre_ttft_deadline = (
        _now_start + float(pre_ttft_timeout_s)
        if (pre_ttft_timeout_s and pre_ttft_timeout_s > 0)
        else None
    )
    # Deadline discrimination (Py3.11+ fix): asyncio.TimeoutError aliases
    # builtin TimeoutError on 3.11+, so `except asyncio.TimeoutError` can no
    # longer tell this pump's own timer from an upstream-raised timeout (the
    # upstream raise was swallowed into the ladder/stall retry path).
    # asyncio.timeout(...).expired() is a state flag — no clock re-read, no
    # kernel-tick race (a clock-based `deadline - loop.time() > 0` variant
    # misfired ~40% on Windows in the escape probe, 2026-09-13):
    #   expired() is False -> upstream raised TimeoutError itself -> re-raise
    #     RAW so _transport_guarded routes it to the midstream transport rail
    #     (pre-3.11 classification contract).
    #   expired() is True  -> our own wall clock fired -> stall/ladder path.
    # On 3.10 asyncio.timeout does not exist and the two TimeoutError classes
    # are distinct, so the legacy wait_for + except clause below keeps the
    # exact original behavior.
    _timeout_cm_factory = getattr(asyncio, "timeout", None)
    _anext_task: asyncio.Task | None = None
    _anext_abandoned = False
    try:
        while True:
            _pre_ttft_active = (
                pre_ttft_deadline is not None
                and not (emit is not None and getattr(emit, "emitted", False))
            )
            _eff_deadline = (
                min(deadline, pre_ttft_deadline) if _pre_ttft_active else deadline
            )
            _eff_deadline_s = (
                pre_ttft_timeout_s
                if (_pre_ttft_active and pre_ttft_deadline <= deadline)
                else deadline_s
            )
            remaining = _eff_deadline - loop.time()
            if remaining <= 0:
                await _deadline_stall_fire(
                    attempt=attempt,
                    deadline_s=_eff_deadline_s,
                    emit=emit,
                    stats=stats,
                    label=label,
                    active_chain=active_chain,
                    retry_state=retry_state,
                    cache_bp=cache_bp,
                    original_model=original_model,
                    chain_deadline=chain_deadline,
                    chain_budget_remaining=chain_budget_remaining,
                    model=model,
                    target_model=target_model,
                    provider_name=provider_name,
                    config=config,
                    bench_fn=bench_fn,
                )
                return
            _tcm = None
            try:
                if _timeout_cm_factory is not None:
                    _tcm = _timeout_cm_factory(remaining)
                    async with _tcm:
                        chunk = await iterator.__anext__()
                else:
                    _anext_task = asyncio.create_task(iterator.__anext__())
                    _d, _p = await asyncio.wait({_anext_task}, timeout=remaining)
                    if _p:
                        _anext_task.cancel()
                        _anext_abandoned = not (
                            await _await_shielded_bounded(
                                _anext_task, timeout=DRAIN_CLEANUP_TIMEOUT_S
                            )
                        )
                        _anext_task = None
                        raise asyncio.TimeoutError()
                    try:
                        chunk = _anext_task.result()
                    finally:
                        _anext_task = None
            except StopAsyncIteration:
                _anext_task = None
                return
            except asyncio.TimeoutError:
                if (
                    _timeout_cm_factory is not None
                    and _tcm is not None
                    and not _tcm.expired()
                ):
                    raise
                await _deadline_stall_fire(
                    attempt=attempt,
                    deadline_s=_eff_deadline_s,
                    emit=emit,
                    stats=stats,
                    label=label,
                    active_chain=active_chain,
                    retry_state=retry_state,
                    cache_bp=cache_bp,
                    original_model=original_model,
                    chain_deadline=chain_deadline,
                    chain_budget_remaining=chain_budget_remaining,
                    model=model,
                    target_model=target_model,
                    provider_name=provider_name,
                    config=config,
                    bench_fn=bench_fn,
                )
                return
            except (asyncio.CancelledError, GeneratorExit):
                raise
            yield chunk
    except (asyncio.CancelledError, GeneratorExit):
        raise
    finally:
        _anext_finished = not _anext_abandoned
        if _anext_task is not None and not _anext_task.done():
            _anext_task.cancel()
            _anext_finished = await _await_shielded_bounded(
                _anext_task, timeout=DRAIN_CLEANUP_TIMEOUT_S
            )
            _anext_task = None
        if _anext_finished:
            await _close_agen_shielded(raw_iter)


async def _deadline_stall_fire(
    *,
    attempt: int,
    deadline_s: float,
    emit: "StreamEmissionState",
    stats: dict,
    label: str = "",
    active_chain=None,
    retry_state=None,
    cache_bp=None,
    original_model=None,
    chain_deadline=None,
    chain_budget_remaining=None,
    model: str = "",
    target_model: str = "",
    provider_name: str = "",
    config=None,
    bench_fn=None,
) -> None:
    """Handle wall-clock deadline expiry for one ladder attempt."""
    # Post-emission: absolute veto — never retry or combo-advance.
    CHAIN_TOTAL_BUDGET = _hook("CHAIN_TOTAL_BUDGET")
    STREAM_DEADLINE_LADDER = _hook("STREAM_DEADLINE_LADDER")
    time = _hook("time")
    if emit is not None and getattr(emit, "emitted", False):
        stats["error"] = stats.get("error") or f"stream_deadline_{int(deadline_s)}s"
        stats["status"] = stats.get("status") or 504
        return

    err = f"deadline_stall_attempt{attempt + 1}_{int(deadline_s)}s"
    stats["error"] = err
    stats["status"] = 504
    if bench_fn is not None:
        try:
            bench_fn(config, provider_name, target_model, 504, err, stats.get("out", 0))
        except Exception:
            pass

    _next_idx = (retry_state["idx"] + 1) if retry_state else 1
    if active_chain and _next_idx < len(active_chain):
        _budget_left = None
        if callable(chain_budget_remaining):
            try:
                _budget_left = chain_budget_remaining()
            except Exception:
                _budget_left = None
        if _budget_left is not None and _budget_left <= 0:
            print(
                f"[AFZ-DEADLINE] chain budget exhausted after "
                f"{time.monotonic() - ((chain_deadline or time.monotonic()) - CHAIN_TOTAL_BUDGET):.1f}s, "
                f"idx={_next_idx}, refusing further fallback",
                flush=True,
            )
        elif emit is None or emit.may_fallback("deadline_stall"):
            print(
                f"[Combo Fallback] '{model}' deadline stall ({label or 'stream'}) for "
                f"{target_model}/{provider_name} — advancing to entry {_next_idx}",
                flush=True,
            )
            raise _ComboFallbackNeeded(
                504,
                err,
                _propagate_retry_state(
                    retry_state,
                    {
                        "chain": active_chain,
                        "idx": _next_idx,
                        "cache_bp": cache_bp,
                        "original_model": original_model,
                        "deadline": chain_deadline,
                    },
                ),
            )

    if attempt < len(STREAM_DEADLINE_LADDER) - 1:
        raise _DeadlineRetryNeeded(attempt, err)
    # Ladder exhausted — return so existing terminal-frame handlers run.
    return


def _openai_chunk_carries_output(text_chunk: str) -> bool:
    """True when an SSE chunk proves the model produced output.

    Covers text content, reasoning, AND tool calls (modern `tool_calls`
    plus legacy `function_call`). Reasoning is accepted under BOTH wire
    conventions: "reasoning_content" (DeepSeek) and the bare "reasoning"
    key (OpenRouter/Zen — Mimo-v2.5 emits the latter). DeepSeek-family
    resellers often omit
    `usage` on streamed responses; for a tool-call-only reply these markers
    are the only witness standing between a healthy stream and the false
    `zero_output_tokens` combo fallback / post-message_stop error frames.
    A tool call IS output. Compact and spaced JSON forms both accepted.
    """
    if not text_chunk:
        return False
    return (
        ('"content":"' in text_chunk and '"content":""' not in text_chunk)
        or ('"content": "' in text_chunk and '"content": ""' not in text_chunk)
        or ('"reasoning_content":"' in text_chunk and '"reasoning_content":""' not in text_chunk)
        or ('"reasoning_content": "' in text_chunk and '"reasoning_content": ""' not in text_chunk)
or ('"reasoning":"' in text_chunk and '"reasoning":""' not in text_chunk)
or ('"reasoning": "' in text_chunk and '"reasoning": ""' not in text_chunk)
        or ('"text":"' in text_chunk and '"text":""' not in text_chunk)
        or ('"text": "' in text_chunk and '"text": ""' not in text_chunk)
        or ('"tool_calls":[' in text_chunk and '"tool_calls":[]' not in text_chunk)
        or ('"tool_calls": [' in text_chunk and '"tool_calls": []' not in text_chunk)
        or ('"function_call":{' in text_chunk and '"function_call":{}' not in text_chunk)
        or ('"function_call": {' in text_chunk and '"function_call": {}' not in text_chunk)
        or '"finish_reason":"tool_calls"' in text_chunk
        or '"finish_reason": "tool_calls"' in text_chunk
        or '"output_text.delta"' in text_chunk
        or '"reasoning_summary_text.delta"' in text_chunk
        or '"reasoning_text.delta"' in text_chunk
    )


def _codex_event_carries_output(dj: dict) -> bool:
    """True when a parsed Codex Responses SSE event carries real model output.

    Excludes lifecycle/scaffolding events (response.created, response.in_progress,
    response.output_item.added, etc.) whose `response` envelope echoes request
    instructions/tools that would otherwise false-positive substring checks.
    """
    if not isinstance(dj, dict):
        return False
    ev_type = dj.get("type") or ""
    if ev_type in (
        "response.output_text.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    ):
        return bool(dj.get("delta"))
    if ev_type == "response.output_item.done":
        item = dj.get("item")
        return (
            isinstance(item, dict)
            and item.get("type") == "function_call"
            and bool(item.get("name"))
        )
    return False


def _degenerate_effective_models(guard_cfg: dict) -> set:
    """Effective degenerate-cap model set after per-model overrides.

    Starts from the configured models set (default DEGENERATE_GUARD_MODELS_
    DEFAULT = gpt-5.6-terra only), removes every override with enabled=false
    and adds every override with enabled=true not already present. Overrides
    without an `enabled` key never change membership (their tuning still
    applies in _degenerate_effort_cap_decision when the model is in the
    set). Canonical ids throughout — dash variants (gpt-5-6-terra) fold onto
    dotted canonicals via the families/_base.py variant-ID choke point.
    """
    models = guard_cfg.get("models")
    if models is None or not isinstance(models, (list, tuple)):
        models = DEGENERATE_GUARD_MODELS_DEFAULT
    effective = {
        _canonical_model_id(m)
        for m in models
        if isinstance(m, str) and m.strip()
    }
    overrides = guard_cfg.get("model_overrides")
    if isinstance(overrides, dict):
        for key, ovr in overrides.items():
            if not isinstance(key, str) or not isinstance(ovr, dict):
                continue
            if "enabled" not in ovr:
                continue
            oid = _canonical_model_id(key)
            if ovr.get("enabled"):
                effective.add(oid)
            else:
                effective.discard(oid)
    return effective


def _degenerate_effort_cap_decision(
    model_id: str,
    provider_name: str,
    wire_format: str,
    reasoning_effort,
    input_tokens: int,
    guard_cfg: dict,
) -> Optional[dict]:
    """Decide the pre-egress effort cap for the degenerate-output guard.

    Lane 1 scope (evidence 2026-09-06 + 2026-09-07): vsllm-r serves gpt
    models over the openai-responses wire, and at effort xhigh/max with
    42k-63k input the upstream returns 200 with 9-112 tokens of reasoning
    rubble. Scope the cap to exactly that failure class — vsllm-r provider
    + openai-responses wire + per-model set membership + explicit xhigh/max
    + input at/above the floor — so no other lane's effort vocabulary is
    touched. The per-model set (2026-09-07 probe: sol PASS 4/4, terra
    RUBBLE 4/4, astra EMPTY 4/4 on an upstream 524/502/429 storm) defaults
    to gpt-5.6-terra ONLY; tools.degenerate_output_guard.models widens or
    empties it and model_overrides flips membership per model. This replaces
    the former gpt-5 family-contract gate, which capped the whole family
    including the healthy sol.

    Per-model override wins over global when present: effort_ladder (else
    global), input_token_floor / effort_cap flat keys (else global); an
    override with neither ladder nor flat keys inherits the global tuning
    entirely.

    Returns None (no cap) or {"from", "to", "input_tokens", "floor",
    "tier_floor", "model"} for the caller to apply + log — tier_floor is the
    floor of the winning effort_ladder tier (the legacy flat pair when no
    ladder is configured) and model is the canonical model id. Pure
    decision — no payload mutation here, so it is unit-testable without the
    handler.
    """
    if not guard_cfg.get("enabled", True):
        return None
    if (provider_name or "").lower() != "vsllm-r":
        return None
    if (wire_format or "openai") != "openai-responses":
        return None
    cid = _canonical_model_id(model_id)
    if cid not in _degenerate_effective_models(guard_cfg):
        return None
    floor = guard_cfg.get("input_token_floor", DEGENERATE_INPUT_TOKEN_FLOOR)
    cap = guard_cfg.get("effort_cap", DEGENERATE_EFFORT_CAP)
    ladder = guard_cfg.get("effort_ladder")
    _ovr = (guard_cfg.get("model_overrides") or {}).get(cid)
    if isinstance(_ovr, dict):
        _has_flat = ("effort_cap" in _ovr) or ("input_token_floor" in _ovr)
        if "effort_ladder" in _ovr:
            ladder = _ovr["effort_ladder"]
        elif _has_flat:
            ladder = (
                (_ovr.get("input_token_floor", floor), _ovr.get("effort_cap", cap)),
            )
        if "input_token_floor" in _ovr:
            floor = _ovr["input_token_floor"]
    if ladder is None:
        # Legacy flat keys (effort_cap + input_token_floor) still honored:
        # absent effort_ladder builds the single back-compat tier from them.
        ladder = ((floor, cap),)
    capped_effort, did_cap = cap_effort_for_input_size(
        reasoning_effort, input_tokens, floor=floor, ladder=ladder
    )
    if not did_cap:
        return None
    tier_floor = floor
    try:
        n_in = int(input_tokens or 0)
    except (TypeError, ValueError):
        n_in = 0
    for tf, _tc in sorted(ladder, key=lambda t: t[0], reverse=True):
        if n_in >= tf:
            tier_floor = tf
            break
    return {
        "from": str(reasoning_effort or "").lower(),
        "to": capped_effort,
        "input_tokens": n_in,
        "floor": floor,
        "tier_floor": tier_floor,
        "model": cid,
    }


def _degenerate_effort_telemetry(d: dict) -> str:
    """effort_cap telemetry string: {from}->{to}@{in}in[tier={t}][model={m}].

    Single source of truth shared by the thinking_info field and the
    [DegenerateGuard] console row so both always agree on format. The
    [model=...] suffix (2026-09-07) names the canonical model the cap
    applied to, since the cap is scoped per model now.
    """
    return (
        f"{d['from']}->{d['to']}"
        f"@{d['input_tokens']}in"
        f"[tier={d.get('tier_floor', d['floor'])}]"
        f"[model={d.get('model', '')}]"
    )


def _is_responses_provider(provider_name: str, provider_config: dict | None = None) -> bool:
    cs_get_config = _hook("cs_get_config")
    if provider_name == "codex":
        return True
    if provider_config is None:
        try:
            cfg = cs_get_config()
            provider_config = (cfg.get("providers") or {}).get(provider_name) or {}
        except Exception:
            provider_config = {}
    if isinstance(provider_config, dict):
        fmt = str(provider_config.get("format") or "").strip().lower()
        if fmt == "openai-responses":
            return True
    return False


def _anthropic_egress_openai_source(provider_name: str, raw_source, provider_config: dict | None = None):
    """Return OpenAI SSE for the Anthropic normalizer, converting Responses-wire and Kiro EventStream providers."""
    if _is_responses_provider(provider_name, provider_config):
        return codex_adapter.responses_sse_to_openai_sse(raw_source)
    if provider_name == "kiro":
        return kiro_eventstream.eventstream_to_openai_sse_lines_with_fallback(raw_source)
    return raw_source


def _gemini_frame_commits_transcript(frame: dict, no_output_notice: str) -> bool:
    """True for visible non-thought text or functionCall/media parts, never invisible scaffolding or pure thoughts."""
    from app.compat.adapters.gemini import gemini_frame_has_content

    node = frame.get("response", frame) if isinstance(frame, dict) else {}
    parts = [
        part
        for candidate in (node.get("candidates") or [])
        if isinstance(candidate, dict)
        for part in ((candidate.get("content") or {}).get("parts") or [])
        if isinstance(part, dict)
    ]
    has_visible_text = any(
        part.get("thought") is not True
        and part.get("text") != no_output_notice
        and (part.get("text") or "").strip()
        for part in parts
        if isinstance(part.get("text"), str)
    )
    has_function_or_media = any(
        isinstance(part.get("functionCall"), dict)
        or bool(part.get("inlineData"))
        or bool(part.get("fileData"))
        for part in parts
    )
    return gemini_frame_has_content(frame) and (has_visible_text or has_function_or_media)


async def _tee_codex_response_source(raw_source, client: str, model: str):
    """Capture decoded converter input while yielding raw bytes unchanged."""
    DRAIN_CLEANUP_TIMEOUT_S = _hook("DRAIN_CLEANUP_TIMEOUT_S")
    enabled = _codex_response_tee_enabled()
    head_parts = []
    head_bytes = 0
    total_bytes = 0
    # Split-multibyte fix (2026-10-21): decode incrementally. A per-chunk
    # ``chunk.decode("utf-8", errors="replace")`` turned any multi-byte
    # character straddling a chunk boundary into U+FFFD, so the captured tee
    # head - the forensic artifact used to diagnose Codex stream bugs - did
    # not match what the converter actually received.
    _tee_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        async for chunk in raw_source:
            if enabled:
                text = _tee_dec.decode(chunk)
                encoded = text.encode("utf-8")
                total_bytes += len(encoded)
                if head_bytes < 64 * 1024:
                    remaining = 64 * 1024 - head_bytes
                    piece = encoded[:remaining].decode("utf-8", errors="ignore")
                    head_parts.append(piece)
                    head_bytes += len(piece.encode("utf-8"))
            yield chunk
    finally:
        await _close_agen_shielded(raw_source)
        if enabled:
            await _await_shielded_bounded(
                _flush_codex_response_tee(client, model, "".join(head_parts), total_bytes),
                timeout=DRAIN_CLEANUP_TIMEOUT_S,
            )


async def _is_request_disconnected(request: Request | None) -> bool:
    """Safely check whether the downstream client closed its connection."""
    if request is None or not hasattr(request, "is_disconnected"):
        return False
    try:
        return bool(await request.is_disconnected())
    except Exception:
        return False


async def _sleep_or_disconnect(seconds: float, request: Request | None, poll_s: float = 0.25) -> bool:
    """Sleep up to ``seconds`` while polling ``request.is_disconnected()``.

    Returns True immediately when the client disconnects so never-stop retry
    loops never continue hammering upstream providers after cancel in coding apps.
    """
    time = _hook("time")
    if await _is_request_disconnected(request):
        return True
    remaining = max(0.0, float(seconds or 0.0))
    if remaining <= 0.0:
        return False
    deadline = time.monotonic() + remaining
    while True:
        left = deadline - time.monotonic()
        if left <= 0.0:
            return await _is_request_disconnected(request)
        await asyncio.sleep(min(poll_s, left))
        if await _is_request_disconnected(request):
            return True


class _ClientDisconnectedDuringSend(Exception):
    """Raised when the downstream client disconnects while awaiting upstream headers/body."""


async def _send_with_disconnect_watch(
    client: Any,
    req: Any,
    *,
    stream: bool = False,
    timeout_s: float,
    request: Request | None = None,
    poll_s: float = 0.5,
) -> Any:
    """Await ``client.send(req, stream=stream)`` with bounded timeout while
    polling ``request.is_disconnected()`` so dropped non-stream or pre-probe
    clients cancel in-flight upstream requests within ``<= poll_s`` instead of
    burning upstream accounts/tokens as zombies until upstream timeout."""
    time = _hook("time")
    eff_timeout = max(0.05, float(timeout_s))
    if request is None or not hasattr(request, "is_disconnected"):
        return await asyncio.wait_for(client.send(req, stream=stream), timeout=eff_timeout)
    if await _is_request_disconnected(request):
        raise _ClientDisconnectedDuringSend("client_disconnected_pre_send")
    send_task = asyncio.ensure_future(client.send(req, stream=stream))
    deadline = time.monotonic() + eff_timeout
    step_cap = max(0.05, float(poll_s))
    try:
        while not send_task.done():
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise asyncio.TimeoutError()
            done, _ = await asyncio.wait({send_task}, timeout=min(rem, step_cap))
            if done:
                break
            if await _is_request_disconnected(request):
                raise _ClientDisconnectedDuringSend("client_disconnected_during_send")
        return send_task.result()
    except BaseException:
        if not send_task.done():
            send_task.cancel()
            send_task.add_done_callback(_consume_abandoned_task_exc)
            try:
                await asyncio.wait({send_task}, timeout=1.0)
            except BaseException:
                pass
        if send_task.done() and not send_task.cancelled():
            try:
                _exc = send_task.exception()
            except BaseException:
                _exc = None
            if _exc is None:
                try:
                    _raced = send_task.result()
                    if _raced is not None and hasattr(_raced, "aclose"):
                        await _close_agen_shielded(_raced, timeout=DRAIN_CLEANUP_TIMEOUT_S)
                except BaseException:
                    pass
        raise


def _is_direct_single_leaf_non_combo(model: str, active_chain: list | None, config: dict | None) -> bool:
    """True for explicit direct ``provider/model`` calls (1 unique leaf, not a configured combo alias).

    Multi-key providers expand a single ``provider/model`` leaf into N identical
    ``(target_model, provider_name)`` entries in ``active_chain`` via
    ``expand_chain_for_retries()``. Counting distinct leaves instead of raw list
    length ensures direct calls like ``tokenharbor/deepseek-v4.1-flash:free``
    (4 keys -> 4 chain entries) still surface errors cleanly instead of wrapping
    infinitely.
    """
    try:
        if not active_chain:
            return False
        unique_leaves: set[tuple[str, str]] = set()
        for entry in active_chain:
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                unique_leaves.add((str(entry[0] or "").strip().lower(), str(entry[1] or "").strip().lower()))
            elif isinstance(entry, dict):
                unique_leaves.add((
                    str(entry.get("model") or "").strip().lower(),
                    str(entry.get("provider") or "").strip().lower(),
                ))
            elif isinstance(entry, str) and entry.strip():
                unique_leaves.add((entry.strip().lower(), ""))
        if len(unique_leaves) > 1:
            return False
        m = str(model or "").strip()
        if "/" not in m:
            return False
        combos = (config or {}).get("combos") or []
        return not any(isinstance(c, dict) and c.get("alias") == m for c in combos)
    except Exception:
        return False



# Ordered list of (intent_label, regex_pattern). First match wins.
_OUTPUT_INTENT_PATTERNS = [
    ("json", _re_intent.compile(r'\b(json|json\s*schema|json\s*mode|json\s*output|return\s+json|respond\s+with\s+json)\b', _re_intent.IGNORECASE)),
    ("table", _re_intent.compile(r'\b(table|tabular|markdown\s+table|render\s+(?:a|as|in)\s*(?:table|tabular))\b', _re_intent.IGNORECASE)),
    ("code", _re_intent.compile(r'\b(code\s+block|code\s*only|output\s+code|return\s+code|respond\s+with\s+code|snippet|function\s+implementation)\b', _re_intent.IGNORECASE)),
    ("bullet-list", _re_intent.compile(r'\b(bullet\s+points|bullet\s+list|list\s+out|enumerate|numbered\s+list|itemize)\b', _re_intent.IGNORECASE)),
    ("concise", _re_intent.compile(r'\b(concise|brief|short\s+answer|summarize|tl;dr|one\s+sentence|one\s+word|yes\s*/\s*no|yes/no)\b', _re_intent.IGNORECASE)),
    ("detailed", _re_intent.compile(r'\b(detailed|thorough|comprehensive|in-depth|elaborate|step\s+by\s+step|walkthrough)\b', _re_intent.IGNORECASE)),
]


def _detect_output_intent(messages) -> str:
    """Scan the last user message for output format directives. Returns intent label or ''."""
    if not messages:
        return ""
    # Find the last user-role message
    for msg in reversed(messages):
        role = getattr(msg, "role", "")
        if role != "user":
            continue
        text = ""
        content = getattr(msg, "content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            # Anthropic content-block list: extract all text blocks
            parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            text = " ".join(parts)
        if not text:
            continue

        for label, pattern in _OUTPUT_INTENT_PATTERNS:
            if pattern.search(text):
                return label
        break  # Only scan the LAST user message
    return ""


def _inject_intent_format_block(payload: dict, intent: str) -> dict:
    """Inject a format-enforcement system prompt block for the detected intent.

    Wire-aware:
      - If payload already has top-level Anthropic `system` (str/list), append there.
      - Otherwise fold into messages[] as role=system (OpenAI-compatible).
    Never create a bare top-level `system` key on an OpenAI-shaped payload —
    Chinese OpenAI gateways (x5m5x etc.) 400 unknown field `system`.
    """
    FORMAT_BLOCKS = {
        "json": (
            "\n\nFORMAT DIRECTIVE: You MUST respond with valid JSON only. "
            "Do not include any explanatory text, markdown fences, or commentary outside the JSON object. "
            "Your entire response must be parseable by JSON.parse()."
        ),
        "table": (
            "\n\nFORMAT DIRECTIVE: You MUST present your response as a Markdown table. "
            "Use proper column headers and aligned rows. Do not wrap the table in code fences."
        ),
        "code": (
            "\n\nFORMAT DIRECTIVE: You MUST respond with code only. "
            "Provide the implementation as a single code block with the appropriate language tag. "
            "No preamble, no postscript, no explanation unless absolutely critical."
        ),
        "bullet-list": (
            "\n\nFORMAT DIRECTIVE: You MUST structure your response as a bulleted or numbered list. "
            "Each item should be a distinct bullet point (use '-' or '1.' prefix). "
            "Keep items parallel in structure."
        ),
        "concise": (
            "\n\nFORMAT DIRECTIVE: You MUST be extremely concise. "
            "Provide the shortest possible answer that still fully addresses the query. "
            "Omit all preamble, context-setting, and tangential detail."
        ),
        "detailed": (
            "\n\nFORMAT DIRECTIVE: You MUST provide a thorough, detailed response. "
            "Include step-by-step reasoning, examples, and edge-case analysis. "
            "Leave nothing implicit — explain every assumption and tradeoff."
        ),
    }

    block = FORMAT_BLOCKS.get(intent)
    if not block:
        return payload

    existing_system = payload.get("system")
    if isinstance(existing_system, str):
        payload["system"] = existing_system + block
        return payload
    if isinstance(existing_system, list):
        payload["system"] = existing_system + [{"type": "text", "text": block}]
        return payload

    # OpenAI-shaped: fold into messages[].role=system
    messages = payload.get("messages")
    if not isinstance(messages, list):
        messages = []
        payload["messages"] = messages
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "system":
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = content + block
            elif isinstance(content, list):
                content.append({"type": "text", "text": block.strip()})
            else:
                msg["content"] = block.strip()
            return payload
    messages.insert(0, {"role": "system", "content": block.strip()})
    return payload


def _fold_top_level_system_into_messages(payload: dict) -> dict:
    """OpenAI-wire safety: top-level `system` is Anthropic-only.

    Live x5m5x 2026-08-20: 400 未知请求字段：system when BSL left a top-level
    system key on /v1/chat/completions. Fold into messages and drop the key.
    """
    if not isinstance(payload, dict):
        return payload
    sys_val = payload.pop("system", None)
    if sys_val is None:
        return payload
    if isinstance(sys_val, list):
        text = "".join(
            (b.get("text", "") if isinstance(b, dict) else str(b or ""))
            for b in sys_val
        ).strip()
    else:
        text = str(sys_val).strip()
    if not text:
        return payload
    messages = payload.get("messages")
    if not isinstance(messages, list):
        # Responses wire (codex): fold system into instructions instead of
        # creating a messages list — Responses payloads must never carry `messages`.
        if "input" in payload and "messages" not in payload:
            instructions = str(payload.get("instructions") or "").strip()
            payload["instructions"] = (instructions + "\n" + text).strip() if instructions else text
            return payload
        messages = []
        payload["messages"] = messages
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "system":
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = (content + "\n" + text).strip()
            elif isinstance(content, list):
                content.append({"type": "text", "text": text})
            else:
                msg["content"] = text
            return payload
    messages.insert(0, {"role": "system", "content": text})
    return payload


def _sanitize_openai_egress_messages(payload: dict) -> dict:
    """OpenAI-wire message hygiene before upstream dispatch.

    Live forensics (2026-12-01) against `numesai/uniboshi/kimi-k3-abliterated-v1:free`:
      1. Any `role: "tool"` message whose `tool_call_id` was NOT emitted by a
         preceding `role: "assistant"` message's `tool_calls[].id` (e.g. after
         client model switches or history compaction that stripped assistant
         turns) crashes the upstream chat-template parser and returns Cloudflare
         `502: Bad gateway` in ~1.2-3.8s, while properly paired `assistant` +
         `tool` turns return `200`.
      2. A list-content block carrying `{"text": "..."}` without `"type": "text"`
         likewise triggers `502: Bad gateway`.

    Degrades orphaned `role: "tool"` messages into `role: "user"` with a
    `[tool_result id=...]` header (matching `codex_adapter.py`) and adds
    `"type": "text"` to typeless text blocks. Strictly zero-mutation no-op when
    all messages are already well-formed so KV prefix caches are untouched.
    """
    if not isinstance(payload, dict):
        return payload
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return payload

    seen_call_ids: set[str] = set()
    needs_repair = False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        tc_id = tc.get("id")
                        if isinstance(tc_id, str) and tc_id:
                            seen_call_ids.add(tc_id)
        elif role == "tool":
            tid = msg.get("tool_call_id")
            if not (isinstance(tid, str) and tid and tid in seen_call_ids):
                needs_repair = True
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and "text" in part and not part.get("type"):
                    needs_repair = True
                    break

    if not needs_repair:
        return payload

    seen_call_ids.clear()
    repaired: list = []
    orphan_count = 0
    fixed_parts = 0
    for msg in messages:
        if not isinstance(msg, dict):
            repaired.append(msg)
            continue
        role = msg.get("role")
        content = msg.get("content")
        norm_content = content
        if isinstance(content, list):
            new_parts = []
            parts_changed = False
            for part in content:
                if isinstance(part, dict) and "text" in part and not part.get("type"):
                    new_parts.append({"type": "text", **part})
                    parts_changed = True
                    fixed_parts += 1
                else:
                    new_parts.append(part)
            if parts_changed:
                norm_content = new_parts

        if role == "assistant":
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        tc_id = tc.get("id")
                        if isinstance(tc_id, str) and tc_id:
                            seen_call_ids.add(tc_id)
            repaired.append({**msg, "content": norm_content} if norm_content is not content else msg)
            continue

        if role == "tool":
            tid = msg.get("tool_call_id")
            if isinstance(tid, str) and tid and tid in seen_call_ids:
                repaired.append({**msg, "content": norm_content} if norm_content is not content else msg)
            else:
                orphan_count += 1
                tname = msg.get("name")
                header = f"[tool_result{f' name={tname}' if tname else ''}{f' id={tid}' if tid else ''}]"
                if isinstance(norm_content, str):
                    user_content: Any = f"{header}\n{norm_content}" if norm_content else header
                elif isinstance(norm_content, list):
                    user_content = [{"type": "text", "text": header}, *norm_content]
                elif norm_content is None:
                    user_content = header
                else:
                    user_content = f"{header}\n{norm_content}"
                repaired.append({"role": "user", "content": user_content})
            continue

        repaired.append({**msg, "content": norm_content} if norm_content is not content else msg)

    out = dict(payload)
    out["messages"] = repaired
    if orphan_count or fixed_parts:
        print(
            f"[OpenAI-Hygiene] Repaired {orphan_count} orphan tool msg(s), "
            f"{fixed_parts} typeless content part(s) for model={payload.get('model')}",
            flush=True,
        )
    return out


def strip_unsupported_openai_fields(payload: dict, provider_config: Any) -> dict:
    """Strip client-carried top-level fields a strict gateway rejects.

    Live forensics (2026-12-31, bypassed.sh deepseek-v4.1-flash-unlocked-free):
    the gateway 400s ``Request contains an unsupported field.`` on ANY of
    ``thinking / prompt_cache_key / metadata / user / store / verbosity /
    safety_identifier / service_tier`` (controlled single-field bisect: each
    flips 200 -> 400 alone; ``stream_options`` / ``reasoning_effort`` /
    ``temperature`` / ``top_p`` pass). ChatCompletionRequest(extra="allow")
    faithfully forwards client fields, and ``propagate_prompt_cache_key``
    restores the caller's key — both correct for permissive upstreams, fatal
    for strict ones.

    Opt-in per provider: ``unsupported_fields: [field, ...]`` in config.yaml.
    Default (absent/empty) = zero-mutation no-op. Fail-open. MUST run at the
    FINAL serialization boundary (``_build_req``): the single-writer reasoning
    resolution runs late and the DeepSeek contract (``always_applies=True``)
    re-injects ``thinking`` for any explicit effort — an earlier strip is
    silently undone (reviewer catch, 2026-12-31).
    """
    try:
        if not isinstance(payload, dict) or not isinstance(provider_config, dict):
            return payload
        fields = provider_config.get("unsupported_fields")
        if not isinstance(fields, (list, tuple, set)) or not fields:
            return payload
        removed = [f for f in fields if isinstance(f, str) and f in payload]
        if not removed:
            return payload
        out = dict(payload)
        for f in removed:
            out.pop(f, None)
        print(
            f"[OpenAI-Hygiene] Stripped unsupported field(s) {removed} "
            f"for model={payload.get('model')}",
            flush=True,
        )
        return out
    except Exception:
        return payload  # fail-open: hygiene must never break dispatch

