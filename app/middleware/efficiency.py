"""
Middleware.efficiency — Opus-style turn efficiency prompts

Ports the low-risk, stateless pieces of the 9Router Opus Efficiency Middleware:
  - S1: Turn Consolidation prompt injection
  - S5: Tool-call batching correction

Safety contract:
  1. Pure request transformation only; no upstream retries or stateful loops.
  2. Skips models that are already strong at multi-action turns.
  3. Duplicate-safe: never injects the same prompt twice.
  4. Fail-open callers should catch exceptions and keep the original request.
"""

import re
from typing import List, Optional

from app.models import Message


CONSOLIDATION_PROMPT_AGGRESSIVE = """## EXECUTION RULES (MANDATORY — DO NOT IGNORE)
1. Make ALL independent tool calls in the SAME message (parallel batch).
2. Do NOT stop after a single tool call if more work remains in the task.
3. Complete the ENTIRE task in as few turns as possible — ideally ONE.
4. After receiving tool results, CONTINUE working — do NOT summarize and wait.
5. If you need to read 3 files → read ALL 3 in one tool-call batch.
6. If you need to edit 2 files → edit BOTH in one message.
7. NEVER say "let me know if you want me to continue" — just continue.
8. NEVER output partial work and ask for permission to finish.
9. NEVER ask "shall I proceed?" or "would you like me to..." — just DO it.
10. Plan your ENTIRE approach first, then execute ALL steps without pausing."""

CONSOLIDATION_PROMPT_MILD = """## EFFICIENCY GUIDANCE
- When multiple tool calls are independent, make them in parallel (same message).
- Complete the full task without unnecessary pauses between steps.
- After tool results, continue to the next step immediately."""

TOOL_BATCHING_PROMPT = """⚠️ EFFICIENCY: You are making tool calls ONE AT A TIME. Make ALL remaining tool calls in ONE parallel batch NOW.

## TOOL CALL EFFICIENCY (MANDATORY)
- Read multiple files: call read_file/view_file for ALL simultaneously
- Independent searches: batch ALL search calls in one message
- Independent edits (different files): submit ALL edits in one message
- MAXIMUM 2 tool-call rounds per task:
  Round 1: Gather ALL information (parallel reads/searches)
  Round 2: Make ALL changes (parallel edits/writes)
- NEVER: read A → respond → read B → respond → edit A → respond → edit B
- CORRECT: read A+B simultaneously → edit A+B simultaneously → DONE"""

_CONSOLIDATION_MARKER = "EXECUTION RULES (MANDATORY"
_MILD_MARKER = "EFFICIENCY GUIDANCE"
_TOOL_BATCHING_MARKER = "TOOL CALL EFFICIENCY (MANDATORY)"
TOOL_BATCHING_MAX_CONTEXT_TOKENS = 16_000

# Providers with native prefix KV-caching where stateless mid-history tail
# injections on Turn N disappear on Turn N+1 and invalidate the cached suffix.
_NATIVE_CACHE_PROVIDERS = frozenset({
    "anthropic",
    "claude",
    "kilocode",
    "claude_code",
    "openai",
    "codex",
    "openai_codex",
    "azure",
    "opencode-go",
    "gemini",
    "vertex",
    "vertex-partner",
    "vertex_ai",
    "vertex_partner",
})


def _estimate_prompt_tokens(messages: List[Message]) -> int:
    """Fast char/4 prompt token estimate across text content and tool calls."""
    total_chars = 0
    for message in messages or []:
        total_chars += len(_content_text(message))
        for tc in getattr(message, "tool_calls", None) or []:
            fn = getattr(tc, "function", None) or (tc.get("function") if isinstance(tc, dict) else None)
            if isinstance(fn, dict):
                total_chars += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
            elif fn is not None:
                total_chars += len(str(getattr(fn, "name", "") or "")) + len(str(getattr(fn, "arguments", "") or ""))
    return total_chars // 4


def _clone_message(message: Message) -> Message:
    if hasattr(message, "model_copy"):
        return message.model_copy(deep=True)
    return message.copy(deep=True)


def _append_tail_user_nudge(messages: List[Message], prompt: str) -> List[Message]:
    """Attach a transient nudge to the tail without inserting a hoistable system message."""
    new_messages = list(messages)
    if new_messages and new_messages[-1].role == "user":
        last = _clone_message(new_messages[-1])
        if isinstance(last.content, str):
            last.content = f"{last.content}\n\n{prompt}" if last.content else prompt
            new_messages[-1] = last
            return new_messages
        if isinstance(last.content, list):
            last.content = list(last.content) + [{"type": "text", "text": prompt}]
            new_messages[-1] = last
            return new_messages
    new_messages.append(Message(role="user", content=prompt))
    return new_messages


def _is_opus(model_id: str) -> bool:
    return bool(re.search(r"opus|claude-opus", model_id, re.I))


def _is_kimi_thinking(model_id: str) -> bool:
    return bool(re.search(r"kimi.*thinking|k2.*thinking", model_id, re.I))


def classify_for_consolidation(model_id: str) -> Optional[str]:
    """Return the turn-efficiency prompt strength for a model, or None to skip."""
    model = model_id or ""

    # Already strong at multi-action turns; avoid instruction pollution.
    if _is_opus(model) or _is_kimi_thinking(model):
        return None

    if re.search(r"gpt-?[45]|(?:^|[/\-_])o[1-9](?:[\-_.]|$)", model, re.I):
        return "aggressive"
    if re.search(r"claude|sonnet|deepseek|ds-?v4|glm-?[45]|kimi|k2|minimax|(?:^|[/\-_])m3(?:[\-_.]|$)|mimo", model, re.I):
        return "aggressive"
    if re.search(r"gemini|qwen", model, re.I):
        return "mild"

    return None


def _content_text(message: Message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
            else:
                text = getattr(part, "text", None)
            if text:
                parts.append(str(text))
        return "\n".join(parts)
    return ""


def _has_prompt(messages: List[Message], marker: str) -> bool:
    return any(marker in _content_text(message) for message in messages)


def inject_turn_consolidation(messages: List[Message], model_id: str) -> List[Message]:
    """Inject Opus-style single-turn execution guidance when useful."""
    profile = classify_for_consolidation(model_id)
    if profile is None or not messages:
        return list(messages or [])

    marker = _MILD_MARKER if profile == "mild" else _CONSOLIDATION_MARKER
    if _has_prompt(messages, marker):
        return list(messages)

    prompt = CONSOLIDATION_PROMPT_MILD if profile == "mild" else CONSOLIDATION_PROMPT_AGGRESSIVE
    injection = Message(role="system", content=prompt)
    new_messages = list(messages)

    system_idx = next((idx for idx, message in enumerate(new_messages) if message.role == "system"), -1)
    if system_idx >= 0:
        new_messages.insert(system_idx + 1, injection)
    else:
        new_messages.insert(0, injection)

    return new_messages


def inject_tool_batching_tail(
    messages: List[Message],
    model_id: str,
    *,
    max_context_tokens: int = TOOL_BATCHING_MAX_CONTEXT_TOKENS,
    enabled: bool = True,
    provider_name: Optional[str] = None,
    allow_cached_providers: bool = False,
) -> List[Message]:
    """Attach a non-hoisted tail user batching nudge after consecutive single-tool calls.

    KV-Cache Invariants (RC-1):
      - MUST NOT emit `role="system"` (which `apply_static_first_sort` would hoist
        to index 1 of the system prefix, invalidating 100% of upstream KV cache).
      - Skips native prefix-cached providers (`_NATIVE_CACHE_PROVIDERS`) by default
        unless explicitly opted in (`allow_cached_providers=True`), because stateless
        tail nudges on Turn N are absent in client Turn N+1 history and invalidate
        the suffix KV cache from Turn N onward.
      - Skips when estimated prompt tokens >= `max_context_tokens` (default 16k),
        where prefix stability outweighs one additional cached tool turn.
      - Triggers ONLY on >= 2 CONSECUTIVE trailing single-tool assistant turns.
      - Intended to run AFTER `PromptCachingAdapter.apply_static_first_sort`.
    """
    if not enabled or classify_for_consolidation(model_id) is None or not messages:
        return list(messages or [])
    if (
        provider_name
        and not allow_cached_providers
        and provider_name.strip().lower() in _NATIVE_CACHE_PROVIDERS
    ):
        return list(messages)
    if _has_prompt(messages, _TOOL_BATCHING_MARKER):
        return list(messages)
    if max_context_tokens > 0 and _estimate_prompt_tokens(messages) >= max_context_tokens:
        return list(messages)

    assistants = [message for message in messages if message.role == "assistant"]
    consecutive_single_tools = 0
    for message in reversed(assistants):
        if len(message.tool_calls or []) == 1:
            consecutive_single_tools += 1
        else:
            break

    if consecutive_single_tools < 2:
        return list(messages)

    return _append_tail_user_nudge(messages, TOOL_BATCHING_PROMPT)


def inject_tool_batching(
    messages: List[Message],
    model_id: str,
    *,
    max_context_tokens: int = TOOL_BATCHING_MAX_CONTEXT_TOKENS,
    enabled: bool = True,
    provider_name: Optional[str] = None,
    allow_cached_providers: bool = False,
) -> List[Message]:
    """Backward-compatible alias delegating to cache-safe `inject_tool_batching_tail`."""
    return inject_tool_batching_tail(
        messages,
        model_id,
        max_context_tokens=max_context_tokens,
        enabled=enabled,
        provider_name=provider_name,
        allow_cached_providers=allow_cached_providers,
    )
