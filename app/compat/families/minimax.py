"""
MiniMax / MiMo family contract.

Version-aware reasoning shapes (verified against official 2026 vendor docs):

  MiniMax-M3.1-Flash / MiniMax-M4 (platform.minimax.io/docs/guides/text-generation):
    * Thinking is ALWAYS ON — sending thinking:{type:disabled} or effort:"none"
      returns HTTP 400 ("requires adaptive thinking").
    * Effort vocabulary: low / medium / high / xhigh / max (default max).
    * Wire field depends on upstream transport:
        - anthropic        -> output_config.effort (no disabled thinking)
        - openai-responses -> reasoning.effort
        - openai (default) -> top-level reasoning_effort
    * Explicit off/none/minimal/disable coerces to "low" (lowest valid tier).
    * Unset/auto/enable/adaptive omits effort (model default max applies), while
      sanitize strips any client-injected thinking:{type:disabled} or
      reasoning_effort:"none" so the upstream never 400s.

  Xiaomi MiMo-V2.6 (mimo.mi.com/docs/en-US/quick-start/usage-guide/text-generation/deep-thinking):
    * Binary thinking toggle ONLY via thinking:{type:"enabled"|"disabled"}
      (enabled by default; no graded effort enum, no adaptive mode).
    * off/none/false/disable -> thinking:{type:"disabled"} (actually disables it).
    * auto/"" -> omit (let model default stand).
    * enable/adaptive/any explicit depth -> thinking:{type:"enabled"}.

  MiniMax-M3 / M2.x & MiMo-V2.5 and older:
    * Legacy switch-word / enabled+output_config.effort shape preserved verbatim
      for characterization parity.
"""
from __future__ import annotations

import re
from typing import Any, Dict

from app.compat.families._base import Contract, Provenance, ThinkingContext
from app.compat.families._effort import coerce_effort

SOURCE = "families/minimax.py"

# MiniMax M3.1-Flash & M4 accept graded effort (always-on).
# ThinkingContext normalizes digit-dash-digit (m3-1 -> m3.1), so this matches
# minimax-m3.1-flash, minimax-m3.1, minimax-m4, minimax/m4, minimaxai-minimax-m3-1-flash.
_MINIMAX_GRADED_RE = re.compile(
    r"minimax[-_/\s]*m?(?:3\.1|4)(?![0-9.])",
    re.IGNORECASE,
)
_MINIMAX_GRADED_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_DISABLE_WORDS = ("off", "none", "false", "disable", "disabled")
_INVALID_GRADED_PASSTHROUGH = _DISABLE_WORDS + ("minimal",)
_UNSET_OR_DEFAULT_WORDS = ("", "auto", "enable", "enabled", "adaptive", "on", "true")

# Xiaomi MiMo-V2.6 series (mimo-v2.6-flash, mimo-v2.6-pro, mimo-2.6-pro, etc.)
_MIMO_V26_RE = re.compile(r"mimo-?v?2\.6", re.IGNORECASE)


def _is_minimax_graded(f_val: str) -> bool:
    return bool(_MINIMAX_GRADED_RE.search(f_val or ""))


def _is_mimo_v26(f_val: str) -> bool:
    return bool(_MIMO_V26_RE.search(f_val or ""))


def _coerce_minimax_graded_effort(raw: str) -> str:
    """Map an explicit effort into MiniMax M3.1-Flash / M4's 5-word vocab."""
    w = (raw or "").strip().lower()
    if w in _DISABLE_WORDS or w == "minimal":
        return "low"
    if w in _MINIMAX_GRADED_EFFORTS:
        return w
    if w == "ultra":
        return "max"
    coerced = coerce_effort(w)
    if coerced in _MINIMAX_GRADED_EFFORTS:
        return coerced
    # Documented default for M3.1-Flash and M4 is max.
    return "max"


def _apply_minimax_graded(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    effort = str(ctx.effort or "").strip().lower()

    # auto/""/enable/adaptive -> omit depth so model default (max) applies.
    if effort in _UNSET_OR_DEFAULT_WORDS:
        return payload

    level = _coerce_minimax_graded_effort(effort)
    rule = "minimax_graded_off_coerced_low" if effort in _DISABLE_WORDS else "minimax_graded_effort"

    if ctx.wire_format == "anthropic":
        oc = payload.get("output_config", {})
        if not isinstance(oc, dict):
            oc = {}
        else:
            oc = dict(oc)
        oc["effort"] = level
        updates: Dict[str, Any] = {
            "output_config": oc,
            "reasoning_effort": None,
        }
        # Never leave a disabled thinking block on MiniMax M3.1-Flash / M4 (HTTP 400).
        existing_thinking = payload.get("thinking")
        if isinstance(existing_thinking, dict) and existing_thinking.get("type") == "disabled":
            updates["thinking"] = None
        return prov.apply(payload, contract, f"{rule}_anthropic", updates)

    if ctx.wire_format == "openai-responses":
        reasoning = payload.get("reasoning", {})
        if not isinstance(reasoning, dict):
            reasoning = {}
        else:
            reasoning = dict(reasoning)
        reasoning["effort"] = level
        return prov.apply(
            payload,
            contract,
            f"{rule}_responses",
            {
                "reasoning": reasoning,
                "reasoning_effort": None,
                "output_config": None,
                "thinking": None,
            },
        )

    # OpenAI-compatible Chat Completions wire (default).
    return prov.apply(
        payload,
        contract,
        f"{rule}_openai",
        {
            "reasoning_effort": level,
            "output_config": None,
            "thinking": None,
        },
    )


def _apply_mimo_v26(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    effort = str(ctx.effort or "").strip().lower()
    if effort in ("", "auto"):
        return payload
    if effort in _DISABLE_WORDS:
        return prov.apply(
            payload,
            contract,
            "mimo_v26_thinking_disabled",
            {
                "thinking": {"type": "disabled"},
                "output_config": None,
                "reasoning_effort": None,
            },
        )
    return prov.apply(
        payload,
        contract,
        "mimo_v26_thinking_enabled",
        {
            "thinking": {"type": "enabled"},
            "output_config": None,
            "reasoning_effort": None,
        },
    )


def _apply(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    if _is_minimax_graded(ctx.f_val):
        return _apply_minimax_graded(payload, ctx, prov, contract)

    if _is_mimo_v26(ctx.f_val):
        return _apply_mimo_v26(payload, ctx, prov, contract)

    # Legacy MiniMax-M3 / M2.x & MiMo-V2.5: only apply on explicit effort.
    if not ctx.effort_is_explicit:
        return payload

    if ctx.effort == "enable":
        return prov.apply(
            payload, contract, "switch_enable", {"thinking": {"type": "enabled"}}
        )

    if ctx.effort == "adaptive":
        return prov.apply(
            payload, contract, "switch_adaptive", {"thinking": {"type": "adaptive"}}
        )

    oc = payload.get("output_config", {})
    if not isinstance(oc, dict):
        oc = {}
    oc["effort"] = coerce_effort(ctx.effort)
    return prov.apply(
        payload,
        contract,
        "enabled_with_effort",
        {"thinking": {"type": "enabled"}, "output_config": oc},
    )


def _sanitize(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    """Protect MiniMax M3.1-Flash/M4 & MiMo-V2.6 from invalid client passthroughs."""
    # If OpenRouter won apply, preserve its normalized aggregator container.
    if any(r.contract_id == "openrouter" for r in prov.records):
        return payload

    if _is_mimo_v26(ctx.f_val):
        mimo_fixes: Dict[str, Any] = {}
        existing_thinking = payload.get("thinking")
        if isinstance(existing_thinking, dict) and existing_thinking.get("type") == "adaptive":
            mimo_fixes["thinking"] = {"type": "enabled"}
        if "reasoning_effort" in payload:
            mimo_fixes["reasoning_effort"] = None
        if "output_config" in payload:
            mimo_fixes["output_config"] = None
        if mimo_fixes:
            payload = prov.apply(payload, contract, "mimo_v26_strip_unsupported", mimo_fixes)
        return payload

    if not _is_minimax_graded(ctx.f_val):
        return payload

    fixes: Dict[str, Any] = {}
    existing_thinking = payload.get("thinking")
    if isinstance(existing_thinking, dict) and existing_thinking.get("type") == "disabled":
        fixes["thinking"] = None

    existing_re = payload.get("reasoning_effort")
    if isinstance(existing_re, str) and existing_re.strip().lower() in _INVALID_GRADED_PASSTHROUGH:
        fixes["reasoning_effort"] = "low" if ctx.wire_format == "openai" else None

    existing_oc = payload.get("output_config")
    if isinstance(existing_oc, dict):
        oc_eff = str(existing_oc.get("effort") or "").strip().lower()
        if oc_eff in _INVALID_GRADED_PASSTHROUGH:
            if ctx.wire_format == "anthropic":
                new_oc = dict(existing_oc)
                new_oc["effort"] = "low"
                fixes["output_config"] = new_oc
            else:
                fixes["output_config"] = None

    existing_reasoning = payload.get("reasoning")
    if isinstance(existing_reasoning, dict):
        r_eff = str(existing_reasoning.get("effort") or "").strip().lower()
        if r_eff in _INVALID_GRADED_PASSTHROUGH:
            if ctx.wire_format == "openai-responses":
                new_r = dict(existing_reasoning)
                new_r["effort"] = "low"
                fixes["reasoning"] = new_r
            else:
                fixes["reasoning"] = None

    if fixes:
        payload = prov.apply(payload, contract, "minimax_graded_strip_disable", fixes)
    return payload


CONTRACTS = [
    Contract(
        id="minimax",
        source=SOURCE,
        priority=40,
        pattern=r"minimax|mimo",
        apply=_apply,
        sanitize=_sanitize,
        # Required so MiniMax-M3.1/M4 can coerce explicit off->low and
        # MiMo-V2.6 can emit thinking:{type:disabled} on explicit off.
        always_applies=True,
    ),
]
