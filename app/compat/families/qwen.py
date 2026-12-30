"""
Qwen family contract.

Qwen reasoning is a TWO-AXIS contract, and BOTH axes are version-dependent.
Official source: https://docs.qwencloud.com/developer-guides/text-generation/thinking

  Axis 1 — `enable_thinking` (bool). Qwen splits models into two modes:
      * Hybrid        — thinking toggles per request. This is every Qwen
                        generation up to and including 3.7. Qwen3.7-Max is
                        off/enable ONLY; no effort enum is published for it.
      * Thinking-only — always thinks, CANNOT be disabled (the `*-thinking`
                        SKUs). Sending enable_thinking=false there is a lie
                        the model cannot honor, so we omit the field instead.

  Axis 2 — `reasoning_effort` (enum). Published PER MODEL, not per vendor.
           qwen4-max   accepts exactly {low, high, xhigh}; default high.
                       There is NO `medium` and NO `max`.
           qwen3.8-max accepts exactly {low, medium, xhigh}; default xhigh.
                       There is NO `high` and NO `max`.
           Older generations publish no enum at all, so sending one is
           out-of-contract.

Operator-facing ladder (mirrored in app/static/app.js getThinkingSpec):

    qwen4-max               off / enable / low / high / xhigh
    qwen3.8-max             off / enable / low / medium / xhigh
    qwen3.7-max and older   off / enable

Anything outside a model's published enum is CLAMPED, never passed through —
see _V4_ALIASES and _V38_ALIASES for the rationale on direction.

Two defects this module previously shipped, both now covered by
app/tests/test_qwen_thinking_levels.py:

  1. `_EFFORT_WORDS = (low, medium, high, max)` contained two words Qwen
     rejects and OMITTED `xhigh` — so the one valid ceiling value (which is
     also the model's own default) was coerced away to the invalid `max`.
  2. A `require_effort` rule in `sanitize` injected an effort even when the
     operator selected `off`, so thinking could never be disabled on a
     hybrid model.

Qwen also REJECTS the GLM/DeepSeek-style `thinking` / `output_config` /
`reasoning` containers with "Request body format invalid". Those strips are
unconditional (they must run even when thinking is off), so they live in
`sanitize`.

Official sampling defaults (qwen3.8-max, 2026-08-20): the vendor now publishes
temperature / top_p / top_k / min_p / presence_penalty / repetition_penalty as
supported parameters with mode-specific defaults. The legacy unconditional
strip of temperature/top_p/presence_penalty was replaced by fill-if-absent
defaults — operator/client-set values are never overridden.

  Thinking mode (enable_thinking is not False):
      temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
      presence_penalty=0.0, repetition_penalty=1.0
  Instruct mode (enable_thinking is False):
      temperature=0.7, top_p=0.80, top_k=20,
      presence_penalty=1.5, repetition_penalty=1.0

frequency_penalty and n remain stripped — not published as supported.

`preserve_thinking` defaults to true on the vendor side and is preserved by
passthrough (this contract never strips it).

Note: Qwen ids also match the generic GLM/Chinese-model pattern, which is
why this contract outranks it — previously guaranteed only by elif order.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional

from app.compat.families._base import Contract, Provenance, ProvenanceRecord, ThinkingContext

SOURCE = "families/qwen.py"

# ── Axis 2: published effort enums ───────────────────────────────────────
# qwen4-max, per official Alibaba docs (help.aliyun.com/en/model-studio/qwen4-max):
# "options: low, high, xhigh; default high". NO `medium`, NO `max`.
_V4_EFFORTS = ("low", "high", "xhigh")
_V4_ALIASES = {
    "minimal": "low",
    "medium": "high",
    "max": "xhigh",
}

# qwen3.8-max, per official docs: "options: low, medium, xhigh; default xhigh".
_V38_EFFORTS = ("low", "medium", "xhigh")

# Words outside the published enum, mapped explicitly rather than by rank
# arithmetic. `high`/`max` round UP to the ceiling instead of down: xhigh is
# the model's OWN DEFAULT, so clamping `high` down to `medium` would silently
# deliver LESS reasoning than an unconfigured request — the opposite of what
# the operator asked for.
_V38_ALIASES = {
    "minimal": "low",
    "high": "xhigh",
    "max": "xhigh",
}

# ── Axis 1: thinking on/off vocabulary ───────────────────────────────────
# "thinking on, but no specific depth requested" — the model applies its own
# default effort. `adaptive` lands here because Qwen has no wire `adaptive`.
_ENABLE_WORDS = ("enable", "enabled", "adaptive", "on", "true")

# Operator explicitly turned thinking OFF. Distinct from 'auto'/'' which mean
# "operator expressed no preference" — for those we send nothing at all and
# let the provider default stand.
_DISABLE_WORDS = ("off", "none", "false", "disable", "disabled")
_UNSET_WORDS = ("", "auto")

# ── Official sampling defaults (fill-if-absent; never override) ───────────
# Thinking mode: enable_thinking is not False (True, or absent → model default on).
_THINKING_SAMPLING_DEFAULTS: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
# Instruct mode: enable_thinking is False. No min_p in the published instruct set.
_INSTRUCT_SAMPLING_DEFAULTS: Dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}

# ── Payload hygiene (unconditional) ──────────────────────────────────────
# Only params the vendor does NOT publish as supported. temperature/top_p/
# presence_penalty used to live here; they are now filled from the official
# sampling defaults above when absent.
_FORBIDDEN_SAMPLING = ("frequency_penalty", "n")
# Reasoning containers Qwen rejects outright.
_FORBIDDEN_OBJECTS = ("thinking", "output_config", "reasoning")

# ── Version / mode detection ─────────────────────────────────────────────
# Matches qwen4-max, qwen-4-max, coding-qwen4-max-preview, Qwen4-Max, ...
# Excludes parameter-size suffixes like qwen-4b / qwen4b.
_V4_RE = re.compile(r"qwen-?4(?![0-9.]*b\b)", re.IGNORECASE)
_OPENROUTER_ROUTE_RE = re.compile(r"(?:^|/)(?:openrouter|open-router)(?:/|$)", re.IGNORECASE)
# Matches qwen3.8-max, qwen3.8-max-preview, qwen-3.8-max, Qwen3.8-Max, ...
_V38_RE = re.compile(r"qwen-?3\.8", re.IGNORECASE)
# Thinking-only SKUs: reasoning cannot be disabled.
_ALWAYS_ON_RE = re.compile(r"thinking", re.IGNORECASE)


def _is_v4(f_val: str) -> bool:
    """True for the Qwen4 generation (effort enum: low / high / xhigh)."""
    return bool(_V4_RE.search(f_val or ""))


def _is_v38(f_val: str) -> bool:
    """True for the Qwen3.8 generation, which publishes a real effort enum."""
    return bool(_V38_RE.search(f_val or ""))


def _is_always_on(f_val: str) -> bool:
    """True for `*-thinking` SKUs, where thinking cannot be turned off."""
    return bool(_ALWAYS_ON_RE.search(f_val or ""))


def _clamp_v4_effort(word: str) -> Optional[str]:
    """Resolve a requested tier onto qwen4-max's published enum (low/high/xhigh).

    Returns None when no specific depth was requested (or the word is not a
    depth at all), in which case the effort field is omitted and the model
    applies its own default of `high`.
    """
    w = (word or "").strip().lower()
    if w in _V4_EFFORTS:
        return w
    return _V4_ALIASES.get(w)


def _clamp_v38_effort(word: str) -> Optional[str]:
    """Resolve a requested tier onto qwen3.8-max's published enum.

    Returns None when no specific depth was requested (or the word is not a
    depth at all), in which case the effort field is omitted and the model
    applies its own default of `xhigh`.
    """
    w = (word or "").strip().lower()
    if w in _V38_EFFORTS:
        return w
    return _V38_ALIASES.get(w)


def _apply(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    """Resolve both axes.

    Runs for EVERY request (contract is `always_applies`) because honoring an
    explicit `off` requires acting when no effort is selected — the registry's
    default gate skips `apply` for off/auto.
    """
    effort = str(ctx.effort or "").strip().lower()

    # Never fabricate a preference the operator did not express.
    if effort in _UNSET_WORDS:
        return payload

    # Always start from a clean slate: Qwen rejects these containers outright.
    values: Dict[str, Any] = {k: None for k in _FORBIDDEN_OBJECTS}

    # ── Explicit OFF ─────────────────────────────────────────────────────
    if effort in _DISABLE_WORDS:
        values["reasoning_effort"] = None
        if _is_always_on(ctx.f_val):
            # Thinking-only SKU: the flag cannot be honored, so omit it
            # rather than send a value the model will ignore.
            values["enable_thinking"] = None
            return prov.apply(payload, contract, "thinking_always_on", values)
        values["enable_thinking"] = False
        return prov.apply(payload, contract, "thinking_off", values)

    # ── Thinking ON ──────────────────────────────────────────────────────
    values["enable_thinking"] = True

    is_v4 = _is_v4(ctx.f_val)
    is_v38 = _is_v38(ctx.f_val)
    if not is_v4 and not is_v38:
        # Hybrid generations (3.7 and earlier) publish no effort enum. The
        # boolean is the ONLY reasoning axis; sending an effort is
        # out-of-contract, so strip any that came in from the client.
        values["reasoning_effort"] = None
        return prov.apply(payload, contract, "enable_thinking_bool", values)

    if effort in _ENABLE_WORDS:
        depth = None
    elif is_v4:
        depth = _clamp_v4_effort(effort)
    else:
        depth = _clamp_v38_effort(effort)

    if depth is None:
        # `enable`/`adaptive`, or an unrecognized word: thinking on at the
        # model's own default depth (high for v4, xhigh for v3.8). Drop any
        # stale/invalid effort.
        values["reasoning_effort"] = None
        return prov.apply(payload, contract, "enable_default_effort", values)

    values["reasoning_effort"] = depth
    rule = "reasoning_effort" if depth == effort else "reasoning_effort_clamped"
    return prov.apply(payload, contract, rule, values)


def _sanitize(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    """Unconditional hygiene — runs even when thinking is off/unset.

    This is the ONLY code path that runs for an unset (`auto`) request, so it
    also has to police a `reasoning_effort` the CLIENT injected: an operator
    who never configured thinking can still receive a 400 if e.g. Claude Code
    forwards its own `reasoning_effort: high`.

    After strips, fill official sampling defaults for keys that are still
    absent. Never override operator/client-set values. Mode is thinking when
    `enable_thinking` is not False; instruct when it is False.
    """
    # When routed via OpenRouter (aggregator contract at priority 95), preserve
    # OpenRouter's normalized `reasoning` object and skip DashScope-only
    # sampling fills (`top_k`/`min_p`/`repetition_penalty`).
    is_openrouter_route = (
        any(r.contract_id == "openrouter" for r in prov.records)
        or bool(_OPENROUTER_ROUTE_RE.search(ctx.f_val or ""))
    )

    removals: Dict[str, Any] = {k: None for k in _FORBIDDEN_SAMPLING}
    for key in _FORBIDDEN_OBJECTS:
        if is_openrouter_route and key == "reasoning":
            continue
        removals[key] = None
    payload = prov.apply(payload, contract, "strip_unsupported", removals)

    # Police a client-supplied effort against the model's published enum.
    # NOTE: deliberately no `require_effort` rule here. Injecting an effort
    # when the operator chose `off` was the bug that made thinking
    # undisableable on hybrid models.
    incoming = payload.get("reasoning_effort")
    if isinstance(incoming, str):
        word = incoming.strip().lower()
        is_v4 = _is_v4(ctx.f_val)
        is_v38 = _is_v38(ctx.f_val)
        if not is_v4 and not is_v38:
            payload = prov.apply(
                payload, contract, "strip_effort_unsupported", {"reasoning_effort": None}
            )
        elif is_v4 and word not in _V4_EFFORTS:
            clamped = _clamp_v4_effort(word)
            payload = prov.apply(
                payload,
                contract,
                "clamp_client_effort",
                {"reasoning_effort": clamped},  # None removes it → model default
            )
        elif (not is_v4) and word not in _V38_EFFORTS:
            clamped = _clamp_v38_effort(word)
            payload = prov.apply(
                payload,
                contract,
                "clamp_client_effort",
                {"reasoning_effort": clamped},  # None removes it → model default
            )

    # Official sampling defaults: fill only keys the client/operator left unset.
    # Thinking mode when enable_thinking is not False (True or absent); instruct
    # when the operator explicitly disabled thinking. Skip DashScope-specific
    # defaults on OpenRouter aggregator routes.
    if not is_openrouter_route:
        defaults = (
            _INSTRUCT_SAMPLING_DEFAULTS
            if payload.get("enable_thinking") is False
            else _THINKING_SAMPLING_DEFAULTS
        )
        fills = {k: v for k, v in defaults.items() if k not in payload}
        if fills:
            payload = prov.apply(payload, contract, "official_sampling_defaults", fills)

    # Upstream Qwen-compatible validators require top_k to be an integer
    # (`int64`). JSON numeric input or intermediate normalization can leave an
    # integral value as a float (e.g. 20.0), which fails with
    # `Mismatch type int64 with value number ... top_k:20.0`. Normalize only
    # finite integral floats; fractional values are left untouched rather than
    # silently rounded.
    top_k = payload.get("top_k")
    if isinstance(top_k, float) and math.isfinite(top_k) and top_k.is_integer():
        payload = prov.apply(
            payload, contract, "normalize_top_k_int", {"top_k": int(top_k)}
        )

    # Qwen3.8-Max sometimes generates prose like "Tool X does not exist"
    # instead of emitting structured tool_calls.  Inject a brief reminder
    # into the first system message when tools are present.
    tools = payload.get("tools")
    messages = payload.get("messages")
    if tools and isinstance(messages, list) and messages:
        reminder = (
            "\n\n[BSL] All tools listed in the tools schema are available and "
            "functional. To use a tool, emit a structured tool_calls JSON. "
            "Do NOT claim tools are unavailable or do not exist."
        )
        first = messages[0]
        if isinstance(first, dict) and first.get("role") == "system":
            content = first.get("content", "")
            if isinstance(content, str) and "[BSL]" not in content:
                first["content"] = content + reminder
                payload["messages"] = messages
                prov.records.append(
                    ProvenanceRecord(
                        contract_id=contract.id,
                        source=contract.source,
                        rule="tool_availability_reminder",
                        fields=["messages[0].content"],
                    )
                )

    return payload


CONTRACTS = [
    Contract(
        id="qwen",
        source=SOURCE,
        priority=50,
        # `qwen(?!coder)` — a negative lookahead, NOT a separate `exclude`.
        # WHY: f_val is "provider/model". The `qwencoder` PROVIDER contains the
        # substring `qwen`, so a bare `qwen` pattern matched every model it
        # served (claude, gpt-5.6, ...). The previous fix bolted on
        # `exclude=r"(?:^|/)qwencoder"`, but that disqualifies the WHOLE match —
        # so `qwencoder/qwen3.8-max` (a REAL Qwen model, enabled in config) was
        # ALSO excluded and silently shipped temperature/top_p to a Qwen
        # endpoint with no reasoning contract. The lookahead only rejects the
        # `qwencoder` token itself: it fails at `^qwencoder` (next chars
        # "coder") but still matches the model at `/qwen3.8-max`. This is the
        # pattern the divergence tests always DOCUMENTED as intended.
        pattern=r"qwen(?!coder)",
        apply=_apply,
        sanitize=_sanitize,
        # Required to honor an explicit `off`: the registry's default gate
        # skips `apply` for off/auto, which is why `off` previously fell
        # through to sanitize's effort injection and meant "max".
        always_applies=True,
    ),
]
