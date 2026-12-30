"""
Poolside Laguna family contract (`laguna-s-2.1`, `laguna-xs-2.1`,
`laguna-xs-2.1-uncensored:free`, `laguna-m.1`, `laguna-xs.2`, etc.).

Official sources & live verification (2026-12-01):
  - Poolside release notes (https://docs.poolside.ai/release-notes/models):
    "Laguna S 2.1 supports two thinking settings: off and max. Max thinking is
    enabled by default, and low, medium, and high effort controls are not
    available in this release."
    "Laguna XS 2.1: Native reasoning support — interleaved thinking between
    tool calls, with the ability to enable or disable thinking per request."
  - Official HuggingFace `chat_template.jinja` (`poolside/Laguna-S-2.1`,
    `poolside/Laguna-XS-2.1`, `poolside/Laguna-XS.2`, `poolside/Laguna-M.1`):
    All four templates expose ONLY a binary boolean `enable_thinking` that
    prepends `<think>` (when true) or `</think>` (when false) to `<assistant>`.
    Canonical vLLM / OpenAI-SDK invocation from the official model cards:
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    (`extra_body` flattens to top-level `chat_template_kwargs` in HTTP JSON,
    identical to `families/hunyuan.py`; `chat_template_kwargs` is already in
    `THINKING_PAYLOAD_KEYS`).
  - Official model cards document `temperature=1.0, top_k=20, top_p=1` as
    supported sampling parameters, so sampling keys are preserved untouched.
  - Because `Laguna-S-2.1` and vLLM-served `Laguna-XS-2.1` think by default
    when omitted, this contract sets `always_applies=True` so an explicit UI
    `off` emits `chat_template_kwargs={"enable_thinking": False}` (OpenAI
    wire) or `thinking={"type": "disabled"}` (Anthropic wire), while `auto` /
    `""` leaves the payload untouched so the provider default stands.
  - Priority 60 keeps `openrouter` (priority 95) ahead for
    `openrouter/poolside/laguna-*` routes; UI exposes `['off', 'max']`, which
    is both faithful to Poolside docs and valid on OpenRouter's `reasoning`
    schema (`effort: "max"`).
"""
from __future__ import annotations

from typing import Any, Dict

from app.compat.families._base import Contract, Provenance, ThinkingContext

SOURCE = "families/laguna.py"

_DISABLE_WORDS = ("off", "none", "false", "disable", "disabled")
_UNSET_WORDS = ("", "auto")


def _apply(
    payload: Dict[str, Any],
    ctx: ThinkingContext,
    prov: Provenance,
    contract: Contract,
) -> Dict[str, Any]:
    effort = str(ctx.effort or "").strip().lower()

    # Never fabricate a preference the operator did not express.
    if effort in _UNSET_WORDS:
        return payload

    is_off = effort in _DISABLE_WORDS

    if ctx.wire_format == "anthropic":
        if is_off:
            return prov.apply(
                payload,
                contract,
                "thinking_off_anthropic",
                {
                    "thinking": {"type": "disabled"},
                    "chat_template_kwargs": None,
                    "enable_thinking": None,
                    "reasoning_effort": None,
                    "output_config": None,
                    "reasoning": None,
                },
            )
        return prov.apply(
            payload,
            contract,
            "thinking_on_anthropic",
            {
                "thinking": {"type": "enabled"},
                "chat_template_kwargs": None,
                "enable_thinking": None,
                "reasoning_effort": None,
                "output_config": None,
                "reasoning": None,
            },
        )

    if ctx.wire_format == "openai":
        existing_ctk = payload.get("chat_template_kwargs")
        chat_kwargs = dict(existing_ctk) if isinstance(existing_ctk, dict) else {}
        chat_kwargs["enable_thinking"] = not is_off
        rule = (
            "chat_template_kwargs.enable_thinking_false"
            if is_off
            else "chat_template_kwargs.enable_thinking_true"
        )
        return prov.apply(
            payload,
            contract,
            rule,
            {
                "chat_template_kwargs": chat_kwargs,
                "enable_thinking": None,
                "thinking": None,
                "output_config": None,
                "reasoning_effort": None,
                "reasoning": None,
            },
        )

    # Other transports (gemini / openai-responses): leave untouched.
    return payload


CONTRACTS = [
    Contract(
        id="laguna",
        source=SOURCE,
        priority=60,
        pattern=r"\blaguna\b",
        apply=_apply,
        always_applies=True,
    ),
]
