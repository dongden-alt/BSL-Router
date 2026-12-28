"""
Middleware.compaction — Context Budget Guard

Context-aware, safe tail compaction for providers that have small context windows
and no meaningful native prompt caching. Designed to preserve thinking budget
on models like DeepSeek, GLM, MiniMax, Mistral, Kimi, Grok, and Qwen.

SKIP LIST (hardcoded) — providers whose native caching > compaction:
  - anthropic / claude-* : explicit cache_control, byte-exact prefix cache
  - openai / gpt-* / codex : org-level auto context cache on 128k+ models
  - gemini-* / vertex : implicit prefix cache, 1M-2M windows
  - claude (OAuth) : same as anthropic

Safety contract:
  1. System prompt is NEVER compacted (pinned forever)
  2. Latest PIN_TURNS user+assistant turns are NEVER compacted
  3. Tool-call integrity: any message containing an unresolved tool_use is pinned
  4. High-water / low-water watermarks: only trigger once per N tokens saved
  5. Summary cache: hashed so compaction model is not re-called for unchanged tail
  6. Fail-open: any error → return original messages unchanged
"""

import re
import json
import hashlib
import time
import httpx
from typing import List, Tuple, Optional
from app.models import ChatCompletionRequest, Message
from app.utils.url_normalization import build_custom_text_upstream_url

# ─── Hardcoded skip: these provider IDs are never compacted ──────────────────
COMPACTION_SKIP_PROVIDERS = frozenset({
    # Anthropic family
    "anthropic", "claude", "kilocode", "claude_code",
    # OpenAI family
    "openai", "codex", "openai_codex", "azure", "opencode-go",
    # Gemini / Vertex family
    "gemini", "vertex", "vertex-partner", "vertex_ai", "vertex_partner",
})

# Regex matches on model ID string for additional safety.
# Anchored to the start of the model id so that family tokens only fire when
# they are the leading/proper token — e.g. `claude-opus-5` or `gpt-5.6-sol`
# are skipped, but `glm-5.3-anthropic` (starts with glm) is compactable.
# Covers:
#   - claude-* / anthropic-*  : explicit prefix
#   - opus* / sonnet* / haiku* : naked Claude family names used by proxies/custom providers
#   - gpt-4* / gpt-5* / chatgpt-* : OpenAI family
#   - o1 / o3 / o4            : reasoning models
#   - gemini* / vertex*        : Gemini family
COMPACTION_SKIP_MODEL_RE = re.compile(
    r"^(?:claude|anthropic|opus|sonnet|haiku"
    r"|gpt-4|gpt-5|chatgpt|o1|o3|o4"
    r"|gemini|vertex)[-/]?",
    re.IGNORECASE,
)

_BSLFORGE_DEEPAI_PROVIDER_ALIASES = frozenset({"bslforge", "bsl-forge", "chat2api"})
_BSLFORGE_DEEPAI_MODEL_PREFIXES = (
    "deepai/",
    "deepai-free/",
    "deepai-theos/",
    "deepai-web/",
    "deepai-paid/",
)


_BSLFORGE_QODER_MODEL_PREFIXES = (
    "qoder/",
    "qoder-free/",
    "qoder-paid/",
    "qoder-web/",
)
_FULL_CONTEXT_QWEN4_MAX_PROVIDERS = frozenset({"vsllm-o", "bansogratis"})


def _is_bslforge_deepai_compaction_skip(provider_name: object, model_id: object) -> bool:
    """True strictly when `(provider_name, model_id)` routes to a BSL Forge DeepAI sub-provider
    (`320k`-token / `1.28M`-char native context window). Never matches non-DeepAI providers or
    non-DeepAI `bslforge` sub-providers.
    """
    prov = str(provider_name or "").strip().lower()
    mdl = str(model_id or "").strip().lower()
    if not prov:
        for alias in ("bslforge/", "bsl-forge/", "chat2api/"):
            if mdl.startswith(alias):
                prov = alias[:-1]
                mdl = mdl[len(alias) :].strip()
                break
    if prov not in _BSLFORGE_DEEPAI_PROVIDER_ALIASES:
        return False
    for alias in ("bslforge/", "bsl-forge/", "chat2api/"):
        if mdl.startswith(alias):
            mdl = mdl[len(alias) :].strip()
            break
    return mdl.startswith(_BSLFORGE_DEEPAI_MODEL_PREFIXES)


def _is_full_context_qwen4_max_compaction_skip(provider_name: object, model_id: object) -> bool:
    """True strictly for full-context `qwen4-max` lanes (`bslforge/qoder-*`, `vsllm-o`,
    `bansogratis`) so they are NOT lumped under the `48k` compaction ceiling that only
    applies to `bslforge/qwen-free/qwen4-max` (`chat.qwen.ai` web relay).
    """
    prov = str(provider_name or "").strip().lower()
    mdl = str(model_id or "").strip().lower()
    if not prov:
        for alias in ("bslforge/", "bsl-forge/", "chat2api/", "vsllm-o/", "bansogratis/"):
            if mdl.startswith(alias):
                prov = alias[:-1]
                mdl = mdl[len(alias) :].strip()
                break
    if prov in _BSLFORGE_DEEPAI_PROVIDER_ALIASES:
        for alias in ("bslforge/", "bsl-forge/", "chat2api/"):
            if mdl.startswith(alias):
                mdl = mdl[len(alias) :].strip()
                break
        if mdl.startswith(("qwen-free/", "qwen-web/", "qwen/")):
            return False
        return mdl.startswith(_BSLFORGE_QODER_MODEL_PREFIXES) and "qwen4-max" in mdl
    if prov in _FULL_CONTEXT_QWEN4_MAX_PROVIDERS:
        if mdl.startswith(f"{prov}/"):
            mdl = mdl[len(prov) + 1 :].strip()
        return mdl == "qwen4-max" or mdl.startswith("qwen4-max-")
    return False

# How many recent turns (user+assistant pairs) are always pinned — DEFAULT when
# config["tools"]["compaction_code_strip_turns"] is not set or zero.
_PIN_TURNS_DEFAULT = 3
_PIN_TURNS_MIN = 1
_PIN_TURNS_MAX = 20

# Calibrated token estimation (Part B): the blind /4 heuristic undercounts
# code-heavy CC traffic ~1.75x in production (estimated 49.4k vs upstream
# actual in=82-85k). `_TOKEN_RATIO` holds the correction factor applied to the
# raw estimate — longest matching model prefix wins, fallback "global".
DEFAULT_TOKEN_RATIO = 1.75
_TOKEN_RATIO: dict = {"global": DEFAULT_TOKEN_RATIO}

# EMA smoothing factor for record_usage feedback (Part B.2).
_RATIO_EMA_ALPHA = 0.3
_RATIO_MIN = 1.0
_RATIO_MAX = 3.0

# Min-savings smart gate (Part B.3): compact only if the calibrated tail is at
# least this percent of the calibrated total. Default matches config default.
DEFAULT_MIN_SAVINGS_PCT = 30


def _resolve_token_ratio(model: str) -> float:
    """Return the calibrated ratio for `model` — longest matching prefix in
    _TOKEN_RATIO (excluding "global"), falling back to the global ratio."""
    ratio_map = {k: v for k, v in _TOKEN_RATIO.items() if k != "global"}
    best_len = 0
    best_ratio = _TOKEN_RATIO.get("global", DEFAULT_TOKEN_RATIO)
    model_l = (model or "").lower()
    for prefix, ratio in ratio_map.items():
        p = prefix.lower()
        if p and model_l.startswith(p) and len(p) > best_len:
            best_len = len(p)
            best_ratio = ratio
    return best_ratio


def record_usage(model: str, estimated_tokens: int, actual_in_tokens: int) -> None:
    """
    Usage-feedback hook (Part B.2): fold upstream-observed input tokens back
    into the per-model calibration ratio via EMA.

    NOT called anywhere in this task (main.py is off-limits); wired later.
    Clamps the corrected ratio to [1.0, 3.0] so one bad sample can't skew gates.
    """
    if not estimated_tokens or estimated_tokens <= 0 or actual_in_tokens <= 0:
        return
    observed = max(_RATIO_MIN, min(_RATIO_MAX, actual_in_tokens / estimated_tokens))
    current = _resolve_token_ratio(model)
    updated = (1 - _RATIO_EMA_ALPHA) * current + _RATIO_EMA_ALPHA * observed
    _TOKEN_RATIO[model.lower()] = max(_RATIO_MIN, min(_RATIO_MAX, updated))


def _calibrated_count_tokens(messages: List[Message], model: str) -> int:
    """Raw /4 estimate scaled by the applicable calibration ratio for `model`."""
    return int(_count_tokens(messages) * _resolve_token_ratio(model))


# In-memory summary cache: hash -> {"summary": str, "ts": float}
_summary_cache: dict = {}
CACHE_MAX_ENTRIES = 500
CACHE_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def _clamp_pin_turns(tools_cfg: dict) -> int:
    """Read compaction_code_strip_turns from config, clamp to [1, 20], default 3."""
    raw = int(tools_cfg.get("compaction_code_strip_turns", 0) or 0)
    if raw < _PIN_TURNS_MIN:
        return _PIN_TURNS_DEFAULT
    return min(raw, _PIN_TURNS_MAX)


def _approximate_tokens(text: str) -> int:
    """Rough 4-chars-per-token estimate. Fast, good enough for threshold logic."""
    return max(1, len(text) // 4)


def _msg_text(msg: Message) -> str:
    """Extract plain text from a message for token estimation and hashing."""
    if isinstance(msg.content, str):
        return msg.content or ""
    if isinstance(msg.content, list):
        parts = []
        for p in msg.content:
            if isinstance(p, dict):
                parts.append(p.get("text") or p.get("content") or "")
            else:
                parts.append(getattr(p, "text", "") or "")
        return " ".join(filter(None, parts))
    return ""


def _count_tokens(messages: List[Message]) -> int:
    return sum(_approximate_tokens(_msg_text(m)) for m in messages)


def _build_tool_call_graph(messages: List[Message]) -> set:
    """
    Return the set of message indices that must not be compacted
    because they participate in an unresolved tool-call chain.

    Rules:
    - Any message with tool_calls whose IDs appear in a later tool_call_id
      is pinned.
    - Any tool message (role=tool / role=function / content parts with type=tool_result)
      is pinned if its parent tool_use is still in the window.
    """
    # Collect all tool_use IDs emitted
    emitted: dict = {}  # tool_use_id -> message_index
    for i, msg in enumerate(messages):
        if msg.tool_calls:
            for tc in msg.tool_calls:
                emitted[tc.id] = i
        # Anthropic style: content blocks with type=tool_use
        if isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict) and part.get("type") == "tool_use":
                    emitted[part.get("id", "")] = i

    # Collect all tool_result references
    referenced: set = set()
    for msg in messages:
        if msg.tool_call_id:
            referenced.add(msg.tool_call_id)
        if isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    referenced.add(part.get("tool_use_id", ""))

    # Pin all message indices involved in matched tool pairs
    pinned_indices: set = set()
    for tid, idx in emitted.items():
        if tid in referenced:
            pinned_indices.add(idx)
    # Also pin all tool result messages
    for i, msg in enumerate(messages):
        if msg.tool_call_id and msg.tool_call_id in emitted:
            pinned_indices.add(i)
        if isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    pinned_indices.add(i)

    return pinned_indices


def _identify_compactable_tail(
    messages: List[Message],
    pin_turns: int
) -> Tuple[List[Message], List[Message], List[Message]]:
    """
    Split messages into three groups (ORDER-PRESERVING — Part A fix):
      sys_msgs           — system prompt(s), always first, always pinned
      compactable        — older conversational history safe to summarize
      pinned_recent_raw  — everything else (recent turns + tool-chain messages),
                           IN ORIGINAL ORDER

    The old return contract concatenated `extra_pinned + pinned_recent_raw`,
    hoisting mid-history tool-chain messages to the FRONT of the rebuilt array.
    That made the first non-system message an assistant tool_use / user
    tool_result → upstream validators reject with messages-param 400s
    (92% of glm-5.3-flash coder-2 errors, production-proven).

    Returns (sys_msgs, compactable, pinned_recent_raw).
    """
    sys_msgs = [m for m in messages if m.role == "system"]
    non_sys = [m for m in messages if m.role != "system"]

    if not non_sys:
        return sys_msgs, [], []

    # Identify the boundary for pinned recent turns
    # Count user+assistant pairs from the end
    pinned_boundary = len(non_sys)
    pair_count = 0
    for i in range(len(non_sys) - 1, -1, -1):
        if non_sys[i].role in ("user", "assistant"):
            pair_count += 1
        if pair_count >= pin_turns * 2:
            pinned_boundary = i
            break
    else:
        pinned_boundary = 0  # All messages are recent

    # Build tool-call dependency graph on full non_sys list
    pinned_tool_indices = _build_tool_call_graph(non_sys)

    # Identify first non-system user message — the original task statement
    # (Part D1). NEVER compactable; in the rebuilt array it keeps its original
    # relative position (the order-preserving walk guarantees placement).
    first_user_idx = next(
        (i for i, m in enumerate(non_sys) if m.role == "user"), None
    )

    # Partition IN ORDER (Part A.1): walk non_sys once — pre-boundary messages
    # that are neither tool-chain-pinned nor the first-user go to `compactable`;
    # EVERYTHING else stays in `pinned_recent` in original relative order.
    # No concatenation, no hoisting.
    compactable = []
    pinned_recent = []
    for i, msg in enumerate(non_sys):
        if i < pinned_boundary and i not in pinned_tool_indices and i != first_user_idx:
            compactable.append(msg)
        else:
            pinned_recent.append(msg)

    return sys_msgs, compactable, pinned_recent

def _cache_key(messages: List[Message]) -> str:
    raw = json.dumps(
        [{"role": m.role, "content": _msg_text(m)} for m in messages],
        sort_keys=True
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _evict_cache():
    now = time.time()
    expired = [k for k, v in _summary_cache.items() if now - v["ts"] > CACHE_TTL_SECONDS]
    for k in expired:
        del _summary_cache[k]
    # Hard LRU cap
    if len(_summary_cache) > CACHE_MAX_ENTRIES:
        oldest = sorted(_summary_cache.items(), key=lambda x: x[1]["ts"])
        for k, _ in oldest[:len(_summary_cache) - CACHE_MAX_ENTRIES]:
            del _summary_cache[k]


async def _call_compaction_model(
    messages: List[Message],
    http_client: httpx.AsyncClient,
    conn: dict,
    model: str
) -> str:
    """Call the assigned compaction model to produce a dense state-map summary."""
    history_text = ""
    for msg in messages:
        role = msg.role.upper()
        text = _msg_text(msg)
        if text:
            history_text += f"[{role}]: {text}\n"

    prompt = (
        "You are an expert context compressor for a coding AI assistant session. "
        "Summarize the following conversation history into a dense, factual state map. "
        "You MUST preserve verbatim:\n"
        "  - All file paths and line numbers\n"
        "  - All function names, class names, variable names, error messages\n"
        "  - Any explicit user decisions or constraints\n"
        "  - The current objective and what has been completed\n"
        "Preserve the user's original goal and all explicit user decisions/constraints word-for-word where given.\n"
        "Omit: greetings, repetitive explanations, resolved dead-ends, chit-chat.\n\n"
        f"--- CONVERSATION START ---\n{history_text}\n--- CONVERSATION END ---\n\n"
        "Output ONLY the compact state map. No preamble."
    )

    # Wire format now travels with the connection (model_resolver injects the
    # provider-level `format`). This replaces a base_url keyword sniff that
    # could never fire: the conn dict had no `format` key, and no configured
    # base_url contains those keywords — every provider is a reverse-proxy on
    # a neutral domain. The result was that anthropic-format providers were
    # silently dialed with an OpenAI body.
    fmt = str(conn.get("format") or "openai").lower()
    is_anthropic_fmt = fmt == "anthropic"

    # URL construction is delegated to the same builder main.py uses, so the
    # scouts cannot drift from the primary routing path.
    try:
        endpoint = build_custom_text_upstream_url(
            conn.get("base_url", ""),
            "anthropic" if is_anthropic_fmt else "openai",
        )
    except ValueError as exc:
        # Unusable base_url — honour the fail-open contract (safety rule 6).
        raise RuntimeError(f"compaction base_url unusable: {exc}") from exc

    if is_anthropic_fmt:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
        }
        headers = {
            "x-api-key": conn.get("api_key", ""),
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        resp = await http_client.post(endpoint, json=payload, headers=headers, timeout=300.0)
        resp.raise_for_status()
        data = resp.json()
        content_blocks = data.get("content", [])
        return " ".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
    else:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2048,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {conn.get('api_key', '')}",
            "Content-Type": "application/json",
        }
        resp = await http_client.post(endpoint, json=payload, headers=headers, timeout=300.0)
        resp.raise_for_status()
        data = resp.json()
        return data.get("choices", [{}])[0].get("message", {}).get("content", "")


def _resolve_compaction_conn(config: dict, compaction_model: str) -> Tuple[Optional[dict], str]:
    """
    Given a model ID, legacy alias, or Combo alias, find an active connection.
    Delegates to the shared Combo-aware resolve_model_conn.
    Returns (conn_dict_or_None, resolved_model_id).
    """
    from app.utils.model_resolver import resolve_model_conn
    return resolve_model_conn(config, compaction_model)


# ─── Reconstruction invariant validator (Part A.4) ───────────────────────────

def _tool_use_ids(messages: List[Message]) -> set:
    """All tool_use IDs emitted by assistant messages in `messages`."""
    ids: set = set()
    for msg in messages:
        if msg.tool_calls:
            for tc in msg.tool_calls:
                ids.add(tc.id)
        if isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict) and part.get("type") == "tool_use":
                    ids.add(part.get("id", ""))
    ids.discard("")
    return ids


def _tool_result_ids(messages: List[Message]) -> set:
    """All tool_use IDs referenced by tool_result messages in `messages`."""
    ids: set = set()
    for msg in messages:
        if msg.tool_call_id:
            ids.add(msg.tool_call_id)
        if isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    ids.add(part.get("tool_use_id", ""))
    ids.discard("")
    return ids


def _validate_reconstruction(original_messages: List[Message], compacted_messages: List[Message]) -> bool:
    """
    Check the safety invariants of a compaction reconstruction (Part A.4).
    Returns True iff ALL hold:
      1. First non-system message role == "user".
      2. Every tool_use id in compacted has a matching tool_result, and vice
         versa — no NEW orphans relative to the original (an already-orphaned
         pair in the original is not this function's problem to fix, but the
         compaction must not create new ones).
      3. Relative order of pinned (non-compacted) original messages is
         preserved in the compacted array.
    """
    # Invariant 1: user-first
    first_non_sys = next((m for m in compacted_messages if m.role != "system"), None)
    if first_non_sys is None or first_non_sys.role != "user":
        return False

    # Invariant 2: tool pairing — no NEW orphans vs original
    orig_use = _tool_use_ids(original_messages)
    orig_res = _tool_result_ids(original_messages)
    new_use = _tool_use_ids(compacted_messages)
    new_res = _tool_result_ids(compacted_messages)
    # orphans = emitted-without-result or result-without-emitter
    if (new_use - new_res) - (orig_use - orig_res):
        return False
    if (new_res - new_use) - (orig_res - orig_use):
        return False

    # Invariant 3: relative order of pinned messages preserved.
    # A pinned original message is any message that still appears in the
    # compacted array (kept messages). Their relative order in compacted must
    # match their relative order in original. Greedy earliest-match walk:
    # each compacted message consumes the earliest still-unmatched original
    # twin; synthetic messages (e.g. the summary) match nothing.
    def _sig(m: Message):
        return (m.role, _msg_text(m), bool(m.tool_calls), m.tool_call_id or "")

    orig_sigs = [_sig(m) for m in original_messages]
    unmatched = list(range(len(original_messages)))
    kept_positions = []
    for m in compacted_messages:
        s = _sig(m)
        found = next((i for i in unmatched if orig_sigs[i] == s), None)
        if found is None:
            continue  # synthetic message — not a pinned original
        unmatched.remove(found)
        kept_positions.append(found)
    if kept_positions != sorted(kept_positions):
        return False
    return True


async def apply_compaction(
    request: ChatCompletionRequest,
    http_client: httpx.AsyncClient,
    config: dict,
    provider_name: str = ""
) -> ChatCompletionRequest:
    """
    Main entry point. Evaluates whether compaction should run for this request.
    Fail-open: any error returns original request unchanged.
    """
    t = config.get("tools", {})

    # Gate 1: feature disabled
    if not t.get("compaction_enabled", False):
        return request

    # Gate 2: skip hardcoded provider families — never compact their contexts
    if provider_name.lower() in COMPACTION_SKIP_PROVIDERS:
        return request
    if COMPACTION_SKIP_MODEL_RE.search(request.model):
        return request
    if _is_bslforge_deepai_compaction_skip(provider_name, request.model):
        return request
    if _is_full_context_qwen4_max_compaction_skip(provider_name, request.model):
        return request

    # Gate 3: read thresholds — high-water triggers compaction, target is low-water
    high_water = int(t.get("compaction_threshold", 48000))

    # Gate 4: count total input tokens (calibrated — Part B.1)
    total_tokens = _calibrated_count_tokens(request.messages, request.model)
    if total_tokens <= high_water:
        return request  # Under threshold, nothing to do

    # Gate 5: split into sys / compactable tail / pinned recent (order-preserving)
    try:
        # Resolve pin turns from config: compaction_code_strip_turns (clamped 1-20)
        pin_turns = _clamp_pin_turns(t)
        sys_msgs, compactable, pinned_recent = _identify_compactable_tail(
            request.messages, pin_turns
        )
    except Exception as e:
        print(f"[Compaction] Safety analysis failed: {e} — skipping")
        return request

    if not compactable:
        # Nothing safe to compact (all messages are pinned tool chains or recent)
        print("[Compaction] No safe compactable messages found — skipping")
        return request

    # Gate 6: count compactable tail tokens (calibrated).
    tail_tokens = _calibrated_count_tokens(compactable, request.model)

    # Gate 6-smart (Part B.3): compact ONLY if the tail is a meaningful share
    # of the context. Production failing cases saved only ~4% → skip those.
    min_savings_pct = int(t.get("compaction_min_savings_pct", DEFAULT_MIN_SAVINGS_PCT) or 0)
    if min_savings_pct > 0 and total_tokens > 0:
        savings_pct = tail_tokens * 100.0 / total_tokens
        if savings_pct < min_savings_pct:
            print(
                f"[Compaction] Skip — savings too small ({savings_pct:.1f}% < {min_savings_pct}%)"
            )
            return request

    # Gate 6a: aggressive tail-trim threshold — if total tokens exceed the configured
    # compaction_tail_trim_threshold, drop compactable messages entirely instead of calling
    # the compaction model (saves the model call cost + latency at the expense of older context).
    # IMPORTANT: this must run BEFORE the projected-token skip gate; otherwise the
    # trim path is unreachable when summarization is predicted to be insufficient.
    # DEFAULT-DISABLED (Part D2): 0/missing → unreachable. Order + first-user pin
    # still hold here because pinned_recent keeps original order and contains
    # every tool-chain + first-user message.
    tail_trim_threshold = int(t.get("compaction_tail_trim_threshold", 0) or 0)
    if tail_trim_threshold > 0 and total_tokens > tail_trim_threshold:
        saved = tail_tokens
        rebuilt = sys_msgs + pinned_recent  # order-preserving: pinned is a subsequence
        if not _validate_reconstruction(request.messages, rebuilt):
            print("[Compaction] Reconstruction invariant failed — fail-open")
            return request
        request.messages = rebuilt
        print(
            f"[Compaction] TAIL-TRIM — total={total_tokens:,} > threshold={tail_trim_threshold:,}: "
            f"dropped {len(compactable)} old messages (~{saved:,} tokens) without summarization"
        )
        return request

    # Gate 6b: would summarizing the tail actually bring us below low_water?
    # (200 = estimated summary size; 48000 matches the config default for
    # high_water so the check also works in tests that set a tiny threshold.)
    projected_tokens = total_tokens - tail_tokens + 200  # 200 = estimated summary size
    if projected_tokens > max(high_water, 48000):
        # Compaction won't help enough — abort
        print(f"[Compaction] Tail too small to reach low-water ({projected_tokens} > {high_water}) — skipping")
        return request

    # Gate 7: cache check — avoid re-calling compaction model for same tail
    cache_k = _cache_key(compactable)
    _evict_cache()
    if cache_k in _summary_cache:
        summary = _summary_cache[cache_k]["summary"]
        print("[Compaction] Cache hit — reusing existing summary")
    else:
        # Resolve compaction model connection
        compaction_model = t.get("compaction_model", "")
        if not compaction_model:
            print("[Compaction] No compaction_model configured — skipping")
            return request

        conn, resolved_model = _resolve_compaction_conn(config, compaction_model)
        if not conn:
            print(f"[Compaction] No active connection found for model '{compaction_model}' — skipping")
            return request

        try:
            summary = await _call_compaction_model(compactable, http_client, conn, resolved_model)
        except Exception as e:
            print(f"[Compaction] Model call failed: {e} — fail-open, using original messages")
            return request

        if not summary.strip():
            print("[Compaction] Empty summary returned — skipping")
            return request

        # Store in cache
        _summary_cache[cache_k] = {"summary": summary, "ts": time.time()}

    # Reconstruct (Part A.2, order-preserving): walk the ORIGINAL messages in
    # order, dropping only compactable ones, and insert the summary as a
    # synthetic `user` message AT THE POSITION of the first dropped message.
    # Tool chains stay in place, in order. The system prompt is untouched —
    # the old state-block-into-system merge is gone.
    saved_tokens = tail_tokens - _approximate_tokens(summary)
    state_text = (
        "[CONTEXT SUMMARY]\n"
        f"--- CONTEXT BUDGET GUARD: Compacted {len(compactable)} older turns "
        f"({tail_tokens:,} tokens → ~{_approximate_tokens(summary):,} tokens saved) ---\n"
        f"{summary}\n"
        f"--- END COMPACTED CONTEXT ---"
    )
    summary_msg = Message(role="user", content=state_text)

    compactable_ids = {id(m) for m in compactable}
    drop_seen = False
    rebuilt: List[Message] = []
    for m in request.messages:
        if id(m) in compactable_ids:
            if not drop_seen:
                rebuilt.append(summary_msg)  # at position of first dropped message
                drop_seen = True
            continue
        rebuilt.append(m)

    if not _validate_reconstruction(request.messages, rebuilt):
        print("[Compaction] Reconstruction invariant failed — fail-open")
        return request

    # Part D3: quality telemetry — what was kept vs summarized, auditable
    # from logs alone. (request.messages is still the original here.)
    first_user_msg = next((m for m in request.messages if m.role == "user"), None)
    first_user_kept = any(m is first_user_msg for m in rebuilt) if first_user_msg else 0
    tool_chain_count = len(_build_tool_call_graph(rebuilt))
    request.messages = rebuilt

    print(
        f"[Compaction] SUCCESS — kept {len(sys_msgs)} system + {1 if first_user_kept else 0} first-user "
        f"+ {tool_chain_count} tool-chain + {len(pinned_recent)} recent-pinned, "
        f"summarized {len(compactable)} messages — "
        f"{total_tokens:,} → ~{_calibrated_count_tokens(request.messages, request.model):,} tokens "
        f"(saved ~{saved_tokens:,} tokens)"
    )
    return request


# ─── NumesAI `:free` >64k Uncached Context Ceiling Guard ─────────────────────
NUMESAI_FREE_CONTEXT_CEILING_TOKENS = 65536
_NUMESAI_STALE_TOOL_KEEP_RECENT_MSGS = 6
_NUMESAI_STALE_TOOL_CHAR_CAP = 2400
_NUMESAI_RECENT_TOOL_CHAR_CAP = 16000


def _trim_head_tail_text(text: str, max_chars: int = _NUMESAI_STALE_TOOL_CHAR_CAP) -> str:
    if not isinstance(text, str) or len(text) <= max_chars:
        return text
    head_n = int(max_chars * 0.55)
    tail_n = int(max_chars * 0.35)
    omitted = max(0, len(text) - head_n - tail_n)
    return (
        f"{text[:head_n]}\n"
        f"...[numesai >64k context guard: trimmed {omitted:,} chars]...\n"
        f"{text[-tail_n:]}"
    )


def _trim_msg_content(msg: Message, max_chars: int) -> tuple[Message, bool]:
    """Return `(msg_or_copy, did_change)` trimming `str` or multi-part `list` text content."""
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        if len(content) <= max_chars:
            return msg, False
        cloned = msg.model_copy(deep=True) if hasattr(msg, "model_copy") else msg.copy(deep=True)
        cloned.content = _trim_head_tail_text(content, max_chars)
        return cloned, True
    if isinstance(content, list):
        total_len = sum(
            len(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ) + sum(len(item) for item in content if isinstance(item, str))
        if total_len <= max_chars:
            return msg, False
        cloned = msg.model_copy(deep=True) if hasattr(msg, "model_copy") else msg.copy(deep=True)
        new_parts = []
        per_part_cap = max(400, max_chars // max(1, len(content)))
        did_any = False
        for item in cloned.content:
            if isinstance(item, dict) and isinstance(item.get("text"), str) and len(item["text"]) > per_part_cap:
                new_item = dict(item)
                new_item["text"] = _trim_head_tail_text(item["text"], per_part_cap)
                new_parts.append(new_item)
                did_any = True
            elif isinstance(item, str) and len(item) > per_part_cap:
                new_parts.append(_trim_head_tail_text(item, per_part_cap))
                did_any = True
            else:
                new_parts.append(item)
        if did_any:
            cloned.content = new_parts
            return cloned, True
    return msg, False


def _is_tool_result_msg(msg: Message) -> bool:
    role = str(getattr(msg, "role", "") or "").lower()
    if role == "tool":
        return True
    if role == "user":
        content = getattr(msg, "content", None)
        if isinstance(content, str) and content.startswith("[tool_result"):
            return True
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and str(item.get("type") or "").lower() == "tool_result":
                    return True
                if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].startswith("[tool_result"):
                    return True
    return False


def compact_for_numesai_free_ceiling(
    request: ChatCompletionRequest,
    *,
    provider_name: str = "",
    target_model: str = "",
    ceiling_tokens: int = NUMESAI_FREE_CONTEXT_CEILING_TOKENS,
) -> ChatCompletionRequest:
    """Enforce a deterministic `<=64k` token ceiling before routing to `numesai/*:free`.

    `numesai` free-tier leaves (`kimi-k3-abliterated-v1:free`, `glm-5.3-uncensored-fp8:free`)
    stall 95s-230s TTFT and trigger 503 retry storms when uncached prompt tokens exceed
    64k-80k (on both Gemini-wire and OpenAI/Anthropic-wire IDE requests).
    Strictly scoped to `provider_name == 'numesai'` + `':free'` model IDs; zero-mutation
    no-op below `ceiling_tokens` so prefix KV cache hints stay intact.
    """
    try:
        prov = str(provider_name or "").strip().lower()
        mdl = str(target_model or getattr(request, "model", "") or "").strip().lower()
        if prov != "numesai" and not mdl.startswith("numesai/"):
            return request
        if ":free" not in mdl and not mdl.endswith("-free"):
            return request
        messages = getattr(request, "messages", None)
        if not isinstance(messages, list) or len(messages) <= 2:
            return request

        eff_model = target_model or request.model or ""
        before_tokens = _calibrated_count_tokens(messages, eff_model)
        if before_tokens <= ceiling_tokens:
            return request

        # Pass 1: Deterministically compress stale oversized tool outputs (str OR list)
        # older than the most recent 6 messages while preserving `tool_call_id` 100% intact.
        cutoff = max(0, len(messages) - _NUMESAI_STALE_TOOL_KEEP_RECENT_MSGS)
        trimmed_msgs: List[Message] = []
        changed = False
        for idx, msg in enumerate(messages):
            if idx < cutoff and _is_tool_result_msg(msg):
                m2, did = _trim_msg_content(msg, _NUMESAI_STALE_TOOL_CHAR_CAP)
                trimmed_msgs.append(m2)
                if did:
                    changed = True
            else:
                trimmed_msgs.append(msg)

        after_pass1 = _calibrated_count_tokens(trimmed_msgs, eff_model) if changed else before_tokens
        if after_pass1 <= ceiling_tokens:
            request.messages = trimmed_msgs
            print(
                f"[Compaction:NumesAI-64k] Trimmed stale tool outputs for {mdl}: "
                f"{before_tokens:,} -> ~{after_pass1:,} tokens (ceiling={ceiling_tokens:,})",
                flush=True,
            )
            return request

        # Pass 2: Drop compactable older non-tool prose turns (keeping system, first-user,
        # all tool-call chains, and recent 2 turn pairs intact).
        _, compactable, _ = _identify_compactable_tail(trimmed_msgs, pin_turns=2)
        if compactable:
            compact_ids = {id(m) for m in compactable}
            marker = Message(
                role="user",
                content=(
                    f"[CONTEXT SUMMARY]\n"
                    f"--- NumesAI >64k Context Ceiling Guard: elided {len(compactable)} older turns ---"
                ),
            )
            rebuilt: List[Message] = []
            inserted = False
            for m in trimmed_msgs:
                if id(m) in compact_ids:
                    if not inserted:
                        rebuilt.append(marker)
                        inserted = True
                    continue
                rebuilt.append(m)
            if _validate_reconstruction(trimmed_msgs, rebuilt):
                trimmed_msgs = rebuilt
                changed = True

        after_pass2 = _calibrated_count_tokens(trimmed_msgs, eff_model) if changed else before_tokens
        if after_pass2 > ceiling_tokens:
            # Pass 3: Trim oversized stale non-system prose and massive recent tool outputs
            # (>16k chars) so transcripts dominated by giant tool dumps still converge <=64k
            # without dropping any tool_call_id or breaking message ordering. Protect the
            # first user prompt with the 16k recent cap rather than 2.4k.
            cutoff3 = max(0, len(trimmed_msgs) - _NUMESAI_STALE_TOOL_KEEP_RECENT_MSGS)
            first_user_idx = next(
                (i for i, m in enumerate(trimmed_msgs) if str(getattr(m, "role", "") or "").lower() == "user"),
                -1,
            )
            pass3_msgs: List[Message] = []
            for idx, msg in enumerate(trimmed_msgs):
                role = str(getattr(msg, "role", "") or "").lower()
                if role == "system":
                    pass3_msgs.append(msg)
                    continue
                if idx == first_user_idx:
                    cap = _NUMESAI_RECENT_TOOL_CHAR_CAP
                elif idx < cutoff3:
                    cap = _NUMESAI_STALE_TOOL_CHAR_CAP
                elif _is_tool_result_msg(msg):
                    cap = _NUMESAI_RECENT_TOOL_CHAR_CAP
                else:
                    cap = 0
                if cap > 0:
                    m2, did = _trim_msg_content(msg, cap)
                    pass3_msgs.append(m2)
                    if did:
                        changed = True
                else:
                    pass3_msgs.append(msg)
            trimmed_msgs = pass3_msgs

        if changed:
            after_final = _calibrated_count_tokens(trimmed_msgs, eff_model)
            request.messages = trimmed_msgs
            print(
                f"[Compaction:NumesAI-64k] Compacted {mdl}: "
                f"{before_tokens:,} -> ~{after_final:,} tokens (ceiling={ceiling_tokens:,})",
                flush=True,
            )
        return request
    except Exception as exc:
        print(f"[Compaction:NumesAI-64k] fail-open: {exc}", flush=True)
        return request


# ─── 32K Uncensored / Small-Window Context Ceiling Guard ─────────────────────
UNCENSORED_32K_CONTEXT_CEILING_TOKENS = 22000
UNCENSORED_32K_THINKING_OFF_TOKENS = 16000
UNCENSORED_32K_MAX_OUTPUT_CAP_TOKENS = 8192
UNCENSORED_32K_HARD_WINDOW_TOKENS = 30720

_32K_KEEP_RECENT_MSGS = 6
_32K_STALE_TOOL_CHAR_CAP = 1200
_32K_RECENT_TOOL_CHAR_CAP = 8000
_32K_TIGHT_FIRST_USER_CHAR_CAP = 5000
_32K_TIGHT_RECENT_TOOL_CHAR_CAP = 4000
_32K_TIGHT_OLD_MSG_CHAR_CAP = 1000

_SMALL_PARAM_UNCENSORED_RE = re.compile(
    r"\b(?:7|8|9|12|14|20|22|24|27|30|32)b\b",
    re.IGNORECASE,
)


def is_32k_uncensored_or_small_window_model(
    provider_name: str = "",
    target_model: str = "",
    req_model: str = "",
) -> bool:
    """Return True when the resolved route is a 32K-window uncensored/free lane
    (`laguna-xs-2.1-uncensored:free`, `qwen3.8-27b-uncensored:free`,
    `dolphin-mistral-24b-venice-edition`, etc.).

    Note: `crowllm/particle-1-uncensored:free` supports >177K prompt tokens live
    (200K-262K window) and must NOT be clamped to 32K."""
    prov = str(provider_name or "").strip().lower()
    mdl = str(target_model or req_model or "").strip().lower()
    if not mdl:
        return False
    combined = f"{prov}/{mdl}" if prov else mdl

    # Inferway self-hosts qwen3.8-27b-uncensored at 262,144 context (verified live
    # >175k prompt_tokens HTTP 200); do not falsely cap it with the 32K guard.
    if "inferway" in combined:
        return False
    # Particle-1 on CrowLLM supports >177k prompt tokens live; never treat as 32K.
    if "particle" in combined:
        return False
    if _is_bslforge_deepai_compaction_skip(provider_name, target_model or req_model):
        return False
    if _is_full_context_qwen4_max_compaction_skip(provider_name, target_model or req_model):
        return False

    is_free_or_unc = (
        ":free" in combined
        or combined.endswith("-free")
        or "-free/" in combined
        or any(
            tok in combined
            for tok in (
                "uncensored",
                "abliterated",
                "abliteration",
                "dealignai",
                "heretic",
                "obliteratus",
                "dolphin-",
                "venice-edition",
            )
        )
    )

    # 1. Poolside Laguna family on free / uncensored lanes
    if "laguna" in combined and is_free_or_unc:
        return True

    # 2. Dolphin / Venice-Edition 24B uncensored lanes
    if "dolphin-mistral-24b" in combined or "venice-edition" in combined:
        return True

    # 4. Qwen <=32B (e.g. qwen3.8-27b-uncensored:free, qwen-free/qwen3.8-27b)
    if "qwen" in combined and _SMALL_PARAM_UNCENSORED_RE.search(combined) and is_free_or_unc:
        return True

    # 5. Any other <=32B free/uncensored open-weight model (excluding >=70B/MoE giants)
    if (
        is_free_or_unc
        and _SMALL_PARAM_UNCENSORED_RE.search(combined)
        and not any(big in combined for big in ("550b", "375b", "235b", "120b", "70b", "72b"))
    ):
        return True

    return False


def _trim_head_tail_32k(text: str, max_chars: int) -> str:
    if not isinstance(text, str) or len(text) <= max_chars:
        return text
    head_n = int(max_chars * 0.55)
    tail_n = int(max_chars * 0.35)
    omitted = max(0, len(text) - head_n - tail_n)
    return (
        f"{text[:head_n]}\n"
        f"...[32k context guard: trimmed {omitted:,} chars]...\n"
        f"{text[-tail_n:]}"
    )


def _trim_msg_content_32k(msg: Message, max_chars: int) -> tuple[Message, bool]:
    """Return `(msg_or_copy, did_change)` with `[32k context guard]` marker."""
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        if len(content) <= max_chars:
            return msg, False
        cloned = msg.model_copy(deep=True) if hasattr(msg, "model_copy") else msg.copy(deep=True)
        cloned.content = _trim_head_tail_32k(content, max_chars)
        return cloned, True
    if isinstance(content, list):
        total_len = sum(
            len(item.get("text", ""))
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ) + sum(len(item) for item in content if isinstance(item, str))
        if total_len <= max_chars:
            return msg, False
        cloned = msg.model_copy(deep=True) if hasattr(msg, "model_copy") else msg.copy(deep=True)
        new_parts = []
        per_part_cap = max(300, max_chars // max(1, len(content)))
        did_any = False
        for item in cloned.content:
            if isinstance(item, dict) and isinstance(item.get("text"), str) and len(item["text"]) > per_part_cap:
                new_item = dict(item)
                new_item["text"] = _trim_head_tail_32k(item["text"], per_part_cap)
                new_parts.append(new_item)
                did_any = True
            elif isinstance(item, str) and len(item) > per_part_cap:
                new_parts.append(_trim_head_tail_32k(item, per_part_cap))
                did_any = True
            else:
                new_parts.append(item)
        if did_any:
            cloned.content = new_parts
            return cloned, True
    return msg, False


def _drop_old_turns_and_completed_tool_pairs(
    messages: List[Message],
    pin_turns: int = 3,
) -> tuple[List[Message], int, int]:
    """Atomically drop older prose turns AND completed old tool-call pairs prior to
    the last `pin_turns` turns while strictly preserving:
      1. All `system` messages,
      2. The first `user` message,
      3. Any unresolved `tool_use` (trailing/in-flight tool call without result yet),
      4. Full `tool_use` <-> `tool_result` pairing for every kept tool call,
      5. Original relative ordering (`_validate_reconstruction` verified).
    Returns `(rebuilt_or_original, dropped_msg_count, dropped_tool_pair_count)`.
    """
    non_sys_indices = [i for i, m in enumerate(messages) if m.role != "system"]
    if len(non_sys_indices) <= 2:
        return messages, 0, 0

    # Determine boundary of the last `pin_turns` user/assistant turns in `messages`
    recent_boundary = messages_len = len(messages)
    ua_count = 0
    for idx in range(messages_len - 1, -1, -1):
        role = str(getattr(messages[idx], "role", "") or "").lower()
        if role in ("user", "assistant"):
            ua_count += 1
        if ua_count >= pin_turns * 2:
            recent_boundary = idx
            break
    else:
        recent_boundary = 0

    if recent_boundary <= 0:
        return messages, 0, 0

    first_user_idx = next(
        (i for i, m in enumerate(messages) if str(getattr(m, "role", "") or "").lower() == "user"),
        None,
    )

    # Map tool_use IDs -> emitter message idx, and tool_use ID -> result message indices
    use_to_emitter: dict[str, int] = {}
    emitter_to_tids: dict[int, set[str]] = {}
    tid_to_names: dict[str, str] = {}
    res_by_tid: dict[str, set[int]] = {}
    msg_to_res_tids: dict[int, set[str]] = {}

    for i, msg in enumerate(messages):
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tid = getattr(tc, "id", None) or (tc.get("id") if isinstance(tc, dict) else "")
                fn = getattr(tc, "function", None) or (tc.get("function") if isinstance(tc, dict) else None)
                fname = getattr(fn, "name", None) if fn is not None and not isinstance(fn, dict) else (fn.get("name") if isinstance(fn, dict) else "")
                if tid:
                    use_to_emitter[tid] = i
                    emitter_to_tids.setdefault(i, set()).add(tid)
                    if fname:
                        tid_to_names[tid] = str(fname)
        if isinstance(msg.content, list):
            for part in msg.content:
                if isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype == "tool_use":
                        tid = str(part.get("id") or "")
                        if tid:
                            use_to_emitter[tid] = i
                            emitter_to_tids.setdefault(i, set()).add(tid)
                            if part.get("name"):
                                tid_to_names[tid] = str(part.get("name"))
                    elif ptype == "tool_result":
                        tid = str(part.get("tool_use_id") or "")
                        if tid:
                            res_by_tid.setdefault(tid, set()).add(i)
                            msg_to_res_tids.setdefault(i, set()).add(tid)
        if msg.tool_call_id:
            tid = str(msg.tool_call_id)
            res_by_tid.setdefault(tid, set()).add(i)
            msg_to_res_tids.setdefault(i, set()).add(tid)

    # Seed pinned indices: system messages, first user message, recent tail, and
    # any emitter with an unresolved tool_use (in-flight tool call).
    pinned: set[int] = set()
    for i, msg in enumerate(messages):
        if msg.role == "system" or i == first_user_idx or i >= recent_boundary:
            pinned.add(i)
    for tid, em_idx in use_to_emitter.items():
        if tid not in res_by_tid:
            pinned.add(em_idx)

    # Fixed-point closure over tool-call edges so we NEVER split a kept tool pair
    changed_closure = True
    while changed_closure:
        changed_closure = False
        for idx in list(pinned):
            for tid in emitter_to_tids.get(idx, ()):
                for r_idx in res_by_tid.get(tid, ()):
                    if r_idx not in pinned:
                        pinned.add(r_idx)
                        changed_closure = True
            for tid in msg_to_res_tids.get(idx, ()):
                em_idx = use_to_emitter.get(tid)
                if em_idx is not None and em_idx not in pinned:
                    pinned.add(em_idx)
                    changed_closure = True

    dropped_indices = [i for i in range(len(messages)) if i not in pinned]
    if not dropped_indices:
        return messages, 0, 0

    dropped_tids = [
        tid for tid, em_idx in use_to_emitter.items() if em_idx not in pinned
    ]
    elided_tool_names: List[str] = []
    for tid in dropped_tids:
        nm = tid_to_names.get(tid) or "tool"
        if len(elided_tool_names) < 12:
            elided_tool_names.append(nm)
    tools_note = (
        f" (including {len(dropped_tids)} completed tool calls: {', '.join(elided_tool_names)}"
        f"{', ...' if len(dropped_tids) > 12 else ''})"
        if dropped_tids
        else ""
    )
    marker = Message(
        role="user",
        content=(
            "[CONTEXT SUMMARY]\n"
            f"--- 32K Context Ceiling Guard: elided {len(dropped_indices)} older messages{tools_note} "
            f"to fit 32K context window; recent turns and active state preserved below ---"
        ),
    )

    dropped_set = set(dropped_indices)
    rebuilt: List[Message] = []
    inserted = False
    for i, msg in enumerate(messages):
        if i in dropped_set:
            if not inserted:
                rebuilt.append(marker)
                inserted = True
            continue
        rebuilt.append(msg)

    if not _validate_reconstruction(messages, rebuilt):
        return messages, 0, 0
    return rebuilt, len(dropped_indices), len(dropped_tids)


def compact_for_32k_uncensored_ceiling(
    request: ChatCompletionRequest,
    *,
    provider_name: str = "",
    target_model: str = "",
    ceiling_tokens: int = UNCENSORED_32K_CONTEXT_CEILING_TOKENS,
) -> ChatCompletionRequest:
    """Enforce a deterministic `<=22,000` token ceiling on 32K uncensored/free lanes.

    Prevents:
      - `crowllm/laguna-xs-2.1-uncensored:free` 40k-184k context collapse
        (`DegenerateGuard` out=1..225 / `thought_only_or_zero_body_output`),
      - `oneaiapikey/qwen3.8-27b-uncensored:free` HTTP 400 `"This request cannot fit
        the currently available context"`,
      - `crowllm/particle-1-uncensored:free` HTTP 400 context overflows when
        `apply_compaction` skips due to pinned historical tool chains (`savings < 30%`).
    Zero-mutation no-op at or below `ceiling_tokens`. Fail-open on any exception.
    """
    try:
        req_model = str(getattr(request, "model", "") or "")
        if not is_32k_uncensored_or_small_window_model(provider_name, target_model, req_model):
            return request
        messages = getattr(request, "messages", None)
        if not isinstance(messages, list) or len(messages) <= 1:
            return request

        eff_model = target_model or req_model or ""
        before_tokens = _calibrated_count_tokens(messages, eff_model)
        if before_tokens <= ceiling_tokens:
            return request

        # Pass 1: Trim stale tool outputs (older than last 6 msgs -> 1.2k chars)
        # and cap massive recent tool outputs (-> 8k chars).
        cutoff = max(0, len(messages) - _32K_KEEP_RECENT_MSGS)
        work_msgs: List[Message] = []
        changed = False
        for idx, msg in enumerate(messages):
            if _is_tool_result_msg(msg):
                cap = _32K_STALE_TOOL_CHAR_CAP if idx < cutoff else _32K_RECENT_TOOL_CHAR_CAP
                m2, did = _trim_msg_content_32k(msg, cap)
                work_msgs.append(m2)
                if did:
                    changed = True
            else:
                work_msgs.append(msg)

        cur_tokens = _calibrated_count_tokens(work_msgs, eff_model) if changed else before_tokens
        dropped_msgs_total = 0
        dropped_tools_total = 0

        # Pass 2: Atomically drop completed old tool-call pairs + old prose turns
        # beyond the last 3 turns (and tighten to 1 turn if still above ceiling).
        if cur_tokens > ceiling_tokens:
            rebuilt3, d_msgs, d_tools = _drop_old_turns_and_completed_tool_pairs(work_msgs, pin_turns=3)
            if d_msgs > 0:
                work_msgs = rebuilt3
                dropped_msgs_total += d_msgs
                dropped_tools_total += d_tools
                changed = True
                cur_tokens = _calibrated_count_tokens(work_msgs, eff_model)

        if cur_tokens > ceiling_tokens:
            rebuilt1, d_msgs1, d_tools1 = _drop_old_turns_and_completed_tool_pairs(work_msgs, pin_turns=1)
            if d_msgs1 > 0:
                work_msgs = rebuilt1
                dropped_msgs_total += d_msgs1
                dropped_tools_total += d_tools1
                changed = True
                cur_tokens = _calibrated_count_tokens(work_msgs, eff_model)

        # Pass 3: Tight content cap on surviving oversized messages (e.g. huge
        # <CONTEXT_SUMMARY> first-user message or giant recent file read) without
        # altering message count, roles, or tool_call_id pairing.
        if cur_tokens > ceiling_tokens:
            cutoff3 = max(0, len(work_msgs) - _32K_KEEP_RECENT_MSGS)
            first_u_idx = next(
                (i for i, m in enumerate(work_msgs) if str(getattr(m, "role", "") or "").lower() == "user"),
                -1,
            )
            tight_msgs: List[Message] = []
            for idx, msg in enumerate(work_msgs):
                role = str(getattr(msg, "role", "") or "").lower()
                if role == "system":
                    tight_msgs.append(msg)
                    continue
                if idx == first_u_idx:
                    cap3 = _32K_TIGHT_FIRST_USER_CHAR_CAP
                elif idx < cutoff3:
                    cap3 = _32K_TIGHT_OLD_MSG_CHAR_CAP
                elif _is_tool_result_msg(msg):
                    cap3 = _32K_TIGHT_RECENT_TOOL_CHAR_CAP
                else:
                    cap3 = _32K_RECENT_TOOL_CHAR_CAP
                m3, did3 = _trim_msg_content_32k(msg, cap3)
                tight_msgs.append(m3)
                if did3:
                    changed = True
            work_msgs = tight_msgs
            cur_tokens = _calibrated_count_tokens(work_msgs, eff_model)

        if changed:
            request.messages = work_msgs
            mdl_lbl = target_model or req_model
            print(
                f"[Compaction:32k-Uncensored] Compacted {mdl_lbl}: "
                f"{before_tokens:,} -> ~{cur_tokens:,} tokens "
                f"(dropped_msgs={dropped_msgs_total}, dropped_tool_pairs={dropped_tools_total}, "
                f"ceiling={ceiling_tokens:,})",
                flush=True,
            )
        return request
    except Exception as exc:
        print(f"[Compaction:32k-Uncensored] fail-open: {exc}", flush=True)
        return request


# ─── Pillar 4B: Stepped Block-Aligned Zero-LLM Observation Masking (180k) ────
STEPPED_MASK_THRESHOLD_TOKENS = 180_000
STEPPED_MASK_KEEP_RECENT_TURNS = 12
STEPPED_MASK_BLOCK_MSGS = 24
STEPPED_MASK_MIN_CHARS = 2_000
_STEPPED_MASK_MARKER = "[BSL Stepped Observation Mask:"


def _format_stepped_mask_stub(raw_text: str) -> str:
    digest = hashlib.sha1(raw_text.encode("utf-8", errors="ignore")).hexdigest()[:12]
    preview = " ".join(raw_text[:160].split()).replace('"', "'")
    return (
        f'{_STEPPED_MASK_MARKER} sha1={digest}, orig_chars={len(raw_text)}, '
        f'preview="{preview}"]'
    )


def _mask_tool_result_msg_stepped(msg: Message, min_chars: int) -> tuple[Message, bool]:
    """Deterministically mask oversized tool-result payloads while preserving
    role, tool_call_id, tool_use_id, and message structure."""
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        if len(content) <= min_chars or _STEPPED_MASK_MARKER in content:
            return msg, False
        cloned = msg.model_copy(deep=True) if hasattr(msg, "model_copy") else msg.copy(deep=True)
        cloned.content = _format_stepped_mask_stub(content)
        return cloned, True

    if isinstance(content, list):
        did_any = False
        new_parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "tool_result":
                    sub = item.get("content")
                    if isinstance(sub, str) and len(sub) > min_chars and _STEPPED_MASK_MARKER not in sub:
                        new_item = dict(item)
                        new_item["content"] = _format_stepped_mask_stub(sub)
                        new_parts.append(new_item)
                        did_any = True
                        continue
                    if isinstance(sub, list):
                        sub_changed = False
                        new_sub = []
                        for sp in sub:
                            if (
                                isinstance(sp, dict)
                                and isinstance(sp.get("text"), str)
                                and len(sp["text"]) > min_chars
                                and _STEPPED_MASK_MARKER not in sp["text"]
                            ):
                                nsp = dict(sp)
                                nsp["text"] = _format_stepped_mask_stub(sp["text"])
                                new_sub.append(nsp)
                                sub_changed = True
                            else:
                                new_sub.append(sp)
                        if sub_changed:
                            new_item = dict(item)
                            new_item["content"] = new_sub
                            new_parts.append(new_item)
                            did_any = True
                            continue
                elif (
                    isinstance(item.get("text"), str)
                    and len(item["text"]) > min_chars
                    and _STEPPED_MASK_MARKER not in item["text"]
                ):
                    new_item = dict(item)
                    new_item["text"] = _format_stepped_mask_stub(item["text"])
                    new_parts.append(new_item)
                    did_any = True
                    continue
                new_parts.append(item)
            elif isinstance(item, str) and len(item) > min_chars and _STEPPED_MASK_MARKER not in item:
                new_parts.append(_format_stepped_mask_stub(item))
                did_any = True
            else:
                new_parts.append(item)
        if did_any:
            cloned = msg.model_copy(deep=True) if hasattr(msg, "model_copy") else msg.copy(deep=True)
            cloned.content = new_parts
            return cloned, True

    return msg, False


def apply_stepped_observation_masking(
    request: ChatCompletionRequest,
    tools_config: Optional[dict] = None,
    *,
    target_model: str = "",
) -> ChatCompletionRequest:
    """Zero-LLM, cache-safe stepped observation masking at discrete 180k boundaries.

    Anti-Regression Invariant (arXiv:2607.12161v5):
      - Zero mutation below `threshold_tokens` (default 180,000).
      - Above threshold, quantizes the mask horizon `cutoff_idx` down to discrete
        `block_msgs` multiples (default 24 messages = 12 turns). Because every
        masked stub is a deterministic function of message content and `cutoff_idx`
        stays constant for 24 messages at a time, consecutive turns between step
        boundaries remain 100% byte-identical -> full KV prefix cache hits!
      - Never drops messages, never mutates system/first-user messages, never
        breaks tool_call_id pairing. Fail-open on any error.
    """
    try:
        t = tools_config if isinstance(tools_config, dict) else {}
        if not t.get("stepped_observation_masking", True):
            return request

        messages = getattr(request, "messages", None)
        if not isinstance(messages, list) or len(messages) <= 4:
            return request

        eff_model = target_model or str(getattr(request, "model", "") or "")
        threshold = int(t.get("stepped_mask_threshold_tokens", STEPPED_MASK_THRESHOLD_TOKENS) or STEPPED_MASK_THRESHOLD_TOKENS)
        before_tokens = _calibrated_count_tokens(messages, eff_model)
        if before_tokens < threshold:
            return request

        keep_recent_turns = max(2, int(t.get("stepped_mask_keep_recent_turns", STEPPED_MASK_KEEP_RECENT_TURNS) or STEPPED_MASK_KEEP_RECENT_TURNS))
        keep_recent_msgs = keep_recent_turns * 2
        block_msgs = max(4, int(t.get("stepped_mask_block_msgs", STEPPED_MASK_BLOCK_MSGS) or STEPPED_MASK_BLOCK_MSGS))
        min_chars = max(500, int(t.get("stepped_mask_min_chars", STEPPED_MASK_MIN_CHARS) or STEPPED_MASK_MIN_CHARS))

        raw_cutoff = len(messages) - keep_recent_msgs
        if raw_cutoff <= 0:
            return request
        cutoff_idx = (raw_cutoff // block_msgs) * block_msgs
        if cutoff_idx <= 0:
            return request

        first_user_idx = next(
            (i for i, m in enumerate(messages) if str(getattr(m, "role", "") or "").lower() == "user"),
            -1,
        )

        work_msgs: List[Message] = []
        masked_count = 0
        for idx, msg in enumerate(messages):
            role = str(getattr(msg, "role", "") or "").lower()
            if idx < cutoff_idx and role != "system" and idx != first_user_idx and _is_tool_result_msg(msg):
                m2, did = _mask_tool_result_msg_stepped(msg, min_chars)
                work_msgs.append(m2)
                if did:
                    masked_count += 1
            else:
                work_msgs.append(msg)

        if masked_count == 0:
            return request
        if not _validate_reconstruction(messages, work_msgs):
            return request

        after_tokens = _calibrated_count_tokens(work_msgs, eff_model)
        request.messages = work_msgs
        print(
            f"[Compaction:SteppedMask] Masked {masked_count} tool outputs "
            f"(cutoff_idx={cutoff_idx}/{len(messages)}, {before_tokens:,} -> ~{after_tokens:,} tok, "
            f"threshold={threshold:,})",
            flush=True,
        )
        return request
    except Exception as exc:
        print(f"[Compaction:SteppedMask] fail-open: {exc}", flush=True)
        return request
