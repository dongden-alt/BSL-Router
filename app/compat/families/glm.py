"""
GLM (Zhipu) family contract.

Effort vocabulary differs BY VERSION within the family, which is the
churn this refactor is designed for:

  GLM-5.3 / GLM-5.4 -> ONLY three accepted words: low / high / max.
                ANY other wire value is an upstream error (code 1210).
                Thinking is ALWAYS ON — the model rejects disabled/adaptive
                and bare enabled-without-effort. Even when the operator
                selects off/auto, the contract forces enabled + low.
                Official GLM-5.4 docs (docs.z.ai/guides/llm/glm-5.4):
                text parameters are consistent with GLM-5.3; thinking.type
                only supports enabled and reasoning_effort supports
                low / high / max (default max).
                Coding-plan mapping into that vocab:
                  none/minimal/low -> low
                  medium/high      -> high
                  xhigh/max        -> max
                  enable/adaptive  -> high (switch words coerced)
                  off/auto/""      -> low  (thinking cannot be disabled)
                Unknown leftovers coerce to high (safe default).

  GLM-5.2  -> accepts max (default), xhigh, high, medium, low, minimal, none.
               Official semantics:
                 none/minimal = model stops thinking
                   -> wire as thinking {type: disabled} WITHOUT reasoning_effort
                      (disabled is the wire-off signal; vendor docs say
                      none/minimal mean the model stops thinking)
                 low/medium   -> high
                 high         -> high
                 xhigh        -> max
                 max          -> max
               Unknown leftovers coerce to high.

  5.1/5.x  -> "enable" / "adaptive" switch words; anything else degrades
               to enabled + output_config.effort.

Kept as ONE contract with an internal branch rather than two, because
GLM-5.2 with a switch word ("enable") must still fall through to the
generic behavior — splitting into two contracts would make the 5.2
contract win and silently drop that path.

`always_applies` is True so the graded path can see the vendor word
"none" (which is otherwise treated as an OFF_VALUE and would skip apply).
GLM-5.3 additionally runs even for off/auto because thinking is
mandatory — the early-return gate must not skip it.
"""
from __future__ import annotations

import re
from typing import Any, Dict

from app.compat.families._base import Contract, Provenance, ThinkingContext
from app.compat.families._effort import coerce_effort

SOURCE = "families/glm.py"

# Versions that accept graded effort words rather than switch words.
_GRADED_EFFORT_VERSIONS = r"glm-5\.[234]"
# GLM-5.3 / GLM-5.4 native wire vocabulary — only these three words are accepted upstream.
_GLM53_EFFORT_WORDS = ("low", "high", "max")


def _is_glm53(f_val: str) -> bool:
    """True for GLM-5.3 and GLM-5.4 (both always-on thinking, low/high/max)."""
    return bool(re.search(r"glm-5\.[34]", f_val, re.IGNORECASE))


def _is_glm52(f_val: str) -> bool:
    return bool(re.search(r"glm-5\.2", f_val, re.IGNORECASE))


def _coerce_glm53_effort(effort: str) -> str:
    """Map any effort into GLM-5.3's three-word vocabulary (low/high/max)."""
    if effort in ("none", "minimal", "low"):
        return "low"
    if effort in ("medium", "high"):
        return "high"
    if effort in ("xhigh", "max"):
        return "max"
    # Garbage / budget words / anything else -> high (safe default).
    return "high"


def _coerce_glm52_effort(effort: str) -> str:
    """Map on-thinking effort into GLM-5.2 effective levels (high/max).

    none/minimal are handled by the caller (thinking off) — they never
    reach this helper.
    """
    if effort in ("low", "medium", "high"):
        return "high"
    if effort in ("xhigh", "max"):
        return "max"
    return "high"


def _apply(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    graded = bool(re.search(_GRADED_EFFORT_VERSIONS, ctx.f_val, re.IGNORECASE))

    # GLM-5.3 / GLM-5.4: thinking is MANDATORY. Even off/auto/"" must produce
    # enabled + valid effort — the upstream rejects disabled/missing thinking
    # with code 1210 ("该模型始终思考，不支持关闭思考").
    # Policy: explicit `off` forces "low"; `auto`/"" preserves & coerces any
    # client-supplied reasoning_effort (e.g. client "max" stays "max"), falling
    # back to "low" when absent. Foreign output_config/reasoning are stripped.
    if graded and _is_glm53(ctx.f_val) and not ctx.effort_is_explicit:
        if ctx.effort in ("auto", ""):
            existing_re = payload.get("reasoning_effort")
            if isinstance(existing_re, str) and existing_re.strip():
                coerced = _coerce_glm53_effort(existing_re.strip().lower())
                return prov.apply(
                    payload,
                    contract,
                    "glm53_preserve_client_effort",
                    {
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": coerced,
                        "output_config": None,
                        "reasoning": None,
                    },
                )
        return prov.apply(
            payload,
            contract,
            "glm53_forced_on",
            {
                "thinking": {"type": "enabled"},
                "reasoning_effort": "low",
                "output_config": None,
                "reasoning": None,
            },
        )

    # auto/off/"" = operator did not pick a level. Leave payload alone.
    # "none" is in OFF_VALUES globally but is a real vendor vocabulary word
    # for graded GLM — it must fall through to the version-specific branch.
    if not ctx.effort_is_explicit and not (graded and ctx.effort == "none"):
        return payload

    if graded and ctx.effort not in ("enable", "adaptive"):
        # ── GLM-5.2: none/minimal stop thinking ──────────────────────────
        # Vendor docs: none/minimal mean the model stops thinking.
        # Assumption: wire-off signal is thinking {type: disabled} and we
        # omit reasoning_effort (a depth knob is meaningless when off).
        if _is_glm52(ctx.f_val) and ctx.effort in ("none", "minimal"):
            return prov.apply(
                payload,
                contract,
                "graded_thinking_off",
                {
                    "thinking": {"type": "disabled"},
                    "reasoning_effort": None,
                },
            )

        if _is_glm52(ctx.f_val):
            effort = _coerce_glm52_effort(ctx.effort)
            updates: Dict[str, Any] = {
                "thinking": {"type": "enabled"},
                "reasoning_effort": effort,
            }
        else:
            # GLM-5.3 / GLM-5.4 (and any future graded match that isn't 5.2):
            # result MUST be one of the three accepted words and foreign
            # containers must be stripped to prevent code 1210.
            effort = _coerce_glm53_effort(ctx.effort)
            updates = {
                "thinking": {"type": "enabled"},
                "reasoning_effort": effort,
                "output_config": None,
                "reasoning": None,
            }

        return prov.apply(
            payload,
            contract,
            "graded_effort",
            updates,
        )

    # GLM-5.3 / GLM-5.4: "enable"/"adaptive" are switch words from older GLM configs.
    # The 5.3/5.4 upstream does NOT accept them — they must be coerced into
    # the three-word vocabulary with thinking always enabled.
    if graded and _is_glm53(ctx.f_val) and ctx.effort in ("enable", "adaptive"):
        return prov.apply(
            payload,
            contract,
            "glm53_switch_coerced",
            {
                "thinking": {"type": "enabled"},
                "reasoning_effort": "high",
                "output_config": None,
                "reasoning": None,
            },
        )

    if ctx.effort == "enable":
        return prov.apply(
            payload, contract, "switch_enable", {"thinking": {"type": "enabled"}}
        )

    if ctx.effort == "adaptive":
        return prov.apply(
            payload, contract, "switch_adaptive", {"thinking": {"type": "adaptive"}}
        )

    # For graded versions: let everything else fall through to generic
    # enabled+output_config (legacy compat).  Non-graded GLM always uses
    # this path.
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


# -- Ox Alpha (GLM-5.3 fingerprint, reseller-served) --
# x-preview-f-free (opencode-zen) and stealth/ox-alpha (vsllm) are
# community-fingerprinted as the unreleased GLM-5.3 family, but served
# via OpenAI-compatible gateways whose validation is more permissive
# than direct GLM-5.3: 4-word vocab (low/medium/high/max), default max.
# Effort rides TOP-LEVEL reasoning_effort (chat/completions wire).
# End-anchored: `x-preview` alone is a substring of qwen3.6-max-preview
# and MUST NOT capture Qwen preview models.

_OX_ALPHA_EFFORT_WORDS = ("low", "medium", "high", "max")


def _coerce_ox_alpha_effort(effort: str) -> str:
    """Map any effort into Ox Alpha 4-word vocab (default max)."""
    if effort in _OX_ALPHA_EFFORT_WORDS:
        return effort
    if effort == "xhigh":
        return "max"
    from app.compat.families._effort import coerce_effort as _ce
    coerced = _ce(effort)
    if coerced in _OX_ALPHA_EFFORT_WORDS:
        return coerced
    return "max"   # documented default; unlike direct GLM-5.3 `high`


def _apply_ox_alpha(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    # Anthropic wire: no OpenAI reasoning keys on /v1/messages
    if ctx.wire_format == "anthropic":
        strip = {k: None for k in ("reasoning_effort", "reasoning", "output_config", "thinking") if k in payload}
        if strip:
            return prov.apply(payload, contract, "anthropic_wire_strip", strip)
        return payload
    if not ctx.effort_is_explicit:
        return payload   # auto/off: model default (max) applies
    return prov.apply(
        payload, contract, "ox_alpha_effort",
        {"reasoning_effort": _coerce_ox_alpha_effort(ctx.effort)},
    )


CONTRACTS = [
    Contract(
        id="glm",
        source=SOURCE,
        priority=40,
        # Hyphen is intentional: matches glm-5.1 / glm-5.2 model ids.
        pattern=r"glm-",
        apply=_apply,
        # So graded "none" (an OFF_VALUE) still reaches version-specific mapping.
        always_applies=True,
    ),
    Contract(
        id="ox-alpha",
        source=SOURCE,
        priority=45,   # above the generic glm- contract (40)
        pattern=r"(?:x-preview-f-free|ox-alpha)$",
        apply=_apply_ox_alpha,
    ),
]
