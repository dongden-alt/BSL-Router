"""
DeepSeek family contract.

DeepSeek V4 / V4.1-Flash (`deepseek-v4-pro`, `deepseek-v4-flash`,
`deepseek-v4.1-flash`, and official alias `deepseek-flash`) accept
`thinking` (`enabled` / `disabled`) and top-level `reasoning_effort`
(`low` / `high` / `max`, default `high`) across both official DeepSeek
and reseller channels.

Official docs (https://api-docs.deepseek.com/guides/thinking_mode):
  - Thinking mode is enabled by default; `{"thinking": {"type": "disabled"}}`
    turns it off.
  - Effort control supports `low`, `high`, `max` (server maps minimal->low,
    medium/xhigh->high, ultra->max).

Historically this contract also emitted `output_config.effort` (the
"triple_shape") because some channels only honor that container. Live
evidence 2026-08-20 against x5m5x / Chinese OpenAI-compatible gateways:

  400 invalid_request_error: "未知请求字段：output_config"
  (unknown request field: output_config)

Those gateways treat unknown top-level fields as hard errors, and the
thinking-fallback detector previously missed the Chinese phrasing so
BSL never degraded-and-retried. Prefer the dual shape
(`thinking` + `reasoning_effort`) which both official DeepSeek and the
reseller channels accept; strip any inherited `output_config`.
"""
from __future__ import annotations

from typing import Any, Dict

from app.compat.families._base import Contract, Provenance, ThinkingContext
from app.compat.families._effort import coerce_effort

SOURCE = "families/deepseek.py"

_DEEPSEEK_EFFORTS = ("low", "high", "max")
_DISABLE_WORDS = ("off", "none", "false", "disable", "disabled")
_ENABLE_WORDS = ("enable", "enabled", "adaptive", "on", "true")
_UNSET_WORDS = ("", "auto")


def _coerce_deepseek_effort(raw: str) -> str:
    """Map effort/budget onto DeepSeek V4/V4.1's 3-word vocab (low/high/max)."""
    w = coerce_effort(raw)
    if w in _DEEPSEEK_EFFORTS:
        return w
    if w == "minimal":
        return "low"
    if w in ("medium", "xhigh"):
        return "high"
    if w == "ultra":
        return "max"
    return "high"


def _apply(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    effort = str(ctx.effort or "").strip().lower()

    # Unset / auto -> express no preference (let upstream default apply).
    if effort in _UNSET_WORDS:
        return payload

    # Explicit OFF -> thinking disabled (required because DeepSeek defaults ON).
    if effort in _DISABLE_WORDS:
        return prov.apply(
            payload,
            contract,
            "thinking_disabled",
            {
                "thinking": {"type": "disabled"},
                "reasoning_effort": None,
                "output_config": None,
            },
        )

    # Switch word enable/adaptive -> thinking enabled at model default (high).
    if effort in _ENABLE_WORDS:
        return prov.apply(
            payload,
            contract,
            "thinking_enabled",
            {
                "thinking": {"type": "enabled"},
                "reasoning_effort": None,
                "output_config": None,
            },
        )

    # Dual shape: thinking + reasoning_effort. Explicitly delete
    # output_config so a stale upstream layer cannot reintroduce the
    # field that Chinese resellers 400 on.
    return prov.apply(
        payload,
        contract,
        "dual_shape",
        {
            "thinking": {"type": "enabled"},
            "reasoning_effort": _coerce_deepseek_effort(effort),
            "output_config": None,
        },
    )


def _sanitize(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    """Unconditional hygiene — strips output_config and polices client reasoning_effort."""
    if any(r.contract_id == "openrouter" for r in prov.records):
        return payload

    fixes: Dict[str, Any] = {}
    if "output_config" in payload:
        fixes["output_config"] = None

    existing_re = payload.get("reasoning_effort")
    if isinstance(existing_re, str):
        w = existing_re.strip().lower()
        if w in _DISABLE_WORDS:
            fixes["thinking"] = {"type": "disabled"}
            fixes["reasoning_effort"] = None
        elif w and w not in _DEEPSEEK_EFFORTS:
            fixes["reasoning_effort"] = _coerce_deepseek_effort(w)

    if fixes:
        payload = prov.apply(payload, contract, "deepseek_sanitize", fixes)
    return payload


CONTRACTS = [
    Contract(
        id="deepseek-v4",
        source=SOURCE,
        priority=60,
        # Covers deepseek-v4-pro, deepseek-v4-flash, deepseek-v4.1-flash,
        # slash-separated reseller slugs (deepseek/v4.1-flash), and the
        # official deepseek-flash alias (served by DeepSeek-V4.1-Flash-1017).
        pattern=r"deepseek[-/](?:v4|flash)",
        apply=_apply,
        sanitize=_sanitize,
        # Required so explicit `off` can emit thinking:{type:disabled} against
        # DeepSeek's default-on thinking mode.
        always_applies=True,
    ),
]
