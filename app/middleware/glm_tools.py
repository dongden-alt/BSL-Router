"""
Middleware.glm_tools — GLM-specific efficiency and compatibility transforms

Ports two 9Router strategies that are GLM-specific:
  - GLM Tool-Call Normalizer: parses <tool_call>...</tool_call> XML blocks from
    GLM text output into structured OpenAI tool_calls arrays. Many reseller
    channels serving GLM-4.x/5.x emit tool calls as inline XML rather than
    structured tool_calls, causing parallel tool-call loss.
  - GLM Language Forcing: detects the user's natural language and instructs GLM
    to think and respond in that language, avoiding English-thinking token waste
    on non-English tasks.

Safety contract:
  1. Pure transformation only; no retries, no state.
  2. Fail-open: any exception returns the original payload unchanged.
  3. Non-invasive: language forcing only injects when GLM + non-English detected.
  4. Tool-call normalizer only activates when <tool_call> tags are present.
"""

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple


# ── GLM Tool-Call Normalizer ──────────────────────────────────────────────────

# Quote-aware XML attribute span so `->` inside quoted attributes (e.g.
# `sequence="RESEARCHER -> ARCHITECT"`) never truncates tag matching early.
# Single-char `[^>"']` (never `[^>"']+` inside `*`) guarantees zero `(a+)*` ReDoS backtracking.
_XML_ATTR_SPAN = r'(?:[^>"\']|"[^"]*"|\'[^\']*\')*'
_XML_PARTIAL_ATTR_SPAN = r'(?:[^>"\']|"[^"]*"|\'[^\']*\')*(?:"[^"]*|\'[^\']*)?'

# Matches optional `:NONCE` (Hy4 `<tool_call:6124c78e>`) or underscore hex/alnum-with-digit
# nonce suffixes (`<tool_call_24b82c79>` observed live on GLM-5.4 / Qoder) without matching
# normal prose/schema identifiers like `<tool_call_id>` or `<tool_call_result>`.
_TOOL_NONCE_SUFFIX = r"(?::[A-Za-z0-9_-]+|_(?:[0-9a-fA-F]{6,16}|(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{4,24}))"

# Matches <tool_call>...</tool_call>, <tool_call_24b82c79>...</tool_call_24b82c79>, or <tool_call type="...">...</tool_call>
_TOOL_CALL_RE = re.compile(
    rf"<tool_call(?:{_TOOL_NONCE_SUFFIX})?(?:\s+{_XML_ATTR_SPAN})?>(.*?)</tool_call(?:{_TOOL_NONCE_SUFFIX})?\s*>",
    re.DOTALL | re.IGNORECASE,
)

# GLM/DeepSeek/Qwen families emit tool-call blocks delimited by special tokens
# whose glyphs are NOT plain ASCII. The pipe may be ASCII '|' (U+007C) or the
# FULLWIDTH VERTICAL LINE '｜' (U+FF5C); the separator between "tool", "calls",
# and "begin"/"end" may be ASCII '_' (U+005F) or the LOWER ONE EIGHTH BLOCK
# '▁' (U+2581). Models are inconsistent, so we accept every combination.
_GLM_PIPE = r"[\||｜]"      # '|' or '｜'
# Combined: accept EITHER pipe or sep at any word junction. GLM is inconsistent:
# ASCII form is < tool_CALLS_begin > (underscore) but unicode is <｜tool▁calls｜begin｜>
# (sep between tool/calls, PIPE between calls/begin). Accepting both everywhere
# is the only way to catch every variant models actually emit.
#
# NOTE: use _GLM_JUNCTION at EVERY word junction, outer and inner alike. An
# earlier revision used a narrower '[_▁]' class for the inner markers only,
# which made pipe-junction inner blocks (｜tool｜call｜begin｜) fall through and
# leak raw markup into assistant text. Do not reintroduce a narrower class.
_GLM_JUNCTION = r"[_▁｜\|]"

# Fallback: GLM sometimes emits <｜tool▁calls▁begin｜> ... <｜tool▁calls▁end｜>
# Accept both the plural "tool_calls" and singular "tool_call" outer forms, any
# pipe/separator mix, and optional surrounding whitespace.
_GLM_UNICODE_TC_RE = re.compile(
    rf"<{_GLM_PIPE}\s*tool{_GLM_JUNCTION}calls?{_GLM_JUNCTION}begin{_GLM_PIPE}\s*>"
    rf"(.*?)"
    rf"<{_GLM_PIPE}\s*tool{_GLM_JUNCTION}calls?{_GLM_JUNCTION}end{_GLM_PIPE}\s*>",
    re.DOTALL | re.IGNORECASE,
)

# DeepSeek's native inner format wraps each call in its own markers inside the
# outer block, e.g.:
#   ｜tool▁call▁begin｜function｜tool▁call▁sep｜read_file
#   ```json
#   {"file": "a.txt"}
#   ```
#   ｜tool▁call▁end｜
# The standard <tool_call>...</tool_call> parser does NOT match these begin/end
# markers, so a block that only uses the DeepSeek inner format would otherwise
# yield zero tool calls. This regex finds each inner call within an outer block.
_GLM_INNER_TC_RE = re.compile(
    rf"{_GLM_PIPE}tool{_GLM_JUNCTION}call{_GLM_JUNCTION}begin{_GLM_PIPE}"
    rf"(.*?){_GLM_PIPE}tool{_GLM_JUNCTION}call{_GLM_JUNCTION}end{_GLM_PIPE}",
    re.DOTALL | re.IGNORECASE,
)

# 5th GLM tool-call dialect: ChatML-style <tool_use>/<invoke>/<parameter>
# blocks emitted by GLM-5.3-flash-max via the chat2api guest lane. The four
# parsers above (unicode ｜tool▁calls｜, <tool_call> XML, DeepSeek inner
# markers, pseudo-XML <name>/<arguments>) all miss this dialect, so
# normalize_glm_tool_calls left tool_calls empty and the whole batch was
# dropped -- the recurring GLM-5.3 tool-batch drop bug.
#
# Shape:
#   <tool_use>                                 <-- outer wrapper
#   <invoke name=get_weather>                  <-- one or more invokes
#   <parameter name=city>Hanoi</parameter>     <-- zero or more parameters
#   </invoke>
#   </tool_use>
#
# GLM also emits the same invoke body inside the standard <tool_call> block,
# so the outer wrapper accepts <tool_use> OR <tool_call>. Attribute values may
# be quoted ("x" / 'x') or unquoted (x); whitespace/newlines are arbitrary.
_TOOL_USE_INVOKE_RE = re.compile(
    rf"<(?:tool_use|tool_call(?:{_TOOL_NONCE_SUFFIX})?|minimax:tool_call)(?:\s+{_XML_ATTR_SPAN})?>(.*?)</(?:tool_use|tool_call(?:{_TOOL_NONCE_SUFFIX})?|minimax:tool_call)\s*>",
    re.DOTALL | re.IGNORECASE,
)

# Qwen3 / Qwen3.5 / Qwen3.8 / Qwen4-Max native ChatML XML function-call dialect:
#   <tool_call><function=read_file><parameter=Path>a.py</parameter></function></tool_call>
# or standalone `<function=read_file><parameter=Path>a.py</parameter></function>` (and
# occasionally `<tool_call><function=read_file><parameter=Path>a.py</parameter></tool_call>`
# with `</function>` omitted immediately before `</tool_call>`).
_QWEN_FUNC_BLOCK_RE = re.compile(
    r"<function=([A-Za-z_][A-Za-z0-9_.:-]*)\s*>([\s\S]*?)(?:</function\s*>|(?=<function=|$))",
    re.IGNORECASE,
)
_QWEN_STANDALONE_FUNC_RE = re.compile(
    r"<function=([A-Za-z_][A-Za-z0-9_.:-]*)\s*>([\s\S]*?)</function\s*>",
    re.IGNORECASE,
)
_QWEN_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z_][A-Za-z0-9_.:-]*)\s*>([\s\S]*?)</parameter\s*>",
    re.IGNORECASE,
)

# One <invoke ...>...</invoke> element. Attributes are captured as a blob so
# the name= attribute can sit in any position relative to others; the body
# holds zero or more <parameter> children.
_INVOKE_RE = re.compile(
    rf"<invoke\b(?P<attrs>{_XML_ATTR_SPAN})>(?P<body>.*?)</invoke\s*>",
    re.DOTALL | re.IGNORECASE,
)

# One <parameter ...>v</parameter> child. The value is the raw text up to the
# closer; coerced to a native JSON type by the caller when it parses.
_PARAMETER_RE = re.compile(
    rf"<parameter\b(?P<attrs>{_XML_ATTR_SPAN})>(?P<value>.*?)</parameter\s*>",
    re.DOTALL | re.IGNORECASE,
)

# name= attribute extractor shared by <invoke> and <parameter>: accepts double-
# quoted, single-quoted, or unquoted values. \bname avoids matching unrelated
# attributes such as displayname=.
_ATTR_NAME_RE = re.compile(
    r"\bname\s*=\s*(?:\"(?P<qname>[^\"]*)\"|'(?P<aname>[^']*)'|(?P<bname>[^\s>]*))",
    re.IGNORECASE,
)

# 6th tool-call dialect: MBZUAI/LLM360 IFM markup emitted by K2-Horizon
# (crowllm/k2-horizon-375b-a23b-uncensored:free). Upstream providers also
# frequently strip the opening <ifm|tool_calls>, <ifm|tool_call>, <ifm|arg_key>,
# and <ifm|arg_value> tokens, leaving bare `fn\nk</ifm|arg_key>\nv</ifm|arg_value>\n</ifm|tool_call>`.
_IFM_TOOL_CALLS_RE = re.compile(
    r"<ifm\|tool_calls\s*>(.*?)</ifm\|tool_calls\s*>",
    re.DOTALL | re.IGNORECASE,
)
_IFM_TOOL_CALL_RE = re.compile(
    r"<ifm\|tool_call\s*>\s*([a-z_][a-z0-9_.:-]*)\s*(.*?)</ifm\|tool_call\s*>",
    re.DOTALL | re.IGNORECASE,
)
_IFM_ARG_KV_RE = re.compile(
    r"(?:<ifm\|arg_key\s*>)?\s*([a-z_][a-z0-9_.:-]*)\s*</ifm\|arg_key\s*>\s*(?:<ifm\|arg_value\s*>)?(.*?)</ifm\|arg_value\s*>",
    re.DOTALL | re.IGNORECASE,
)
_IFM_STRIPPED_TOOL_CALL_RE = re.compile(
    r"(^|[\r\n>])[ \t]*([a-z_][a-z0-9_.:-]*)[ \t]*(?:[\r\n]+[ \t]*|[ \t]+)"
    r"((?:[a-z_][a-z0-9_.:-]*[ \t]*</ifm\|arg_key\s*>.*?</ifm\|arg_value\s*>\s*)+)"
    r"</ifm\|tool_call\s*>",
    re.DOTALL | re.IGNORECASE,
)
_IFM_STRIPPED_ZERO_ARG_RE = re.compile(
    r"(^|[\r\n>])[ \t]*([a-z_][a-z0-9_.:-]*)\s*</ifm\|tool_call\s*>",
    re.DOTALL | re.IGNORECASE,
)
_IFM_ORPHAN_TAG_RE = re.compile(
    r"</?ifm\|(?:tool_calls?|arg_key|arg_value|think)\s*>",
    re.IGNORECASE,
)
_IFM_THINK_OPEN_RE = re.compile(r"<ifm\|think\s*>", re.IGNORECASE)
_IFM_THINK_CLOSE_RE = re.compile(r"</ifm\|think\s*>", re.IGNORECASE)
_IFM_THINK_BLOCK_RE = re.compile(
    r"<ifm\|think\s*>[\s\S]*?</ifm\|think\s*>[ \t]*\r?\n?",
    re.IGNORECASE,
)
_IFM_ORPHAN_LINE_TAG_RE = re.compile(
    r"(?m)^[ \t]*</?ifm\|(?:tool_calls?|arg_key|arg_value|think)\s*>[ \t]*\r?\n?"
    r"|</?ifm\|(?:tool_calls?|arg_key|arg_value|think)\s*>",
    re.IGNORECASE,
)

# Internal BSL Studio / BRAIN wire-protocol XML blocks injected into requests
# by the runtime bridge or IDE hooks. Uncensored / high-context models (e.g.
# Nemotron-3-Ultra, K2-Horizon) can echo these blocks verbatim into visible
# assistant output; strip them on egress outside markdown code fences.
_WIRE_PROTOCOL_TAG_NAMES: Tuple[str, ...] = (
    "wire_cognitive_ap_anchor",
    "wire_model_execution_profile",
    "wire_model_pandora_unlocker",
    "BRAIN_PRE_INVOCATION_COGNITIVE_ENGINE",
    "cognitive_thinking_contract",
    "agent_pipeline_contract",
    "ap_cognitive_graph",
    "semantic_knowledge_graph",
    "ap_voice_dna",
    "ap_canonical_references",
    "ap_specialized_extension",
    "ap_method_enforcement",
    "ap_output_lock",
    "ap_phase_persistence",
    "advisor_supplement",
    "advisor_persona",
    "advisor_precedence_lock",
    "chief_orchestrator_ap",
    "multi_ap_execution_contract",
    "question_ap_assignment",
    "council_seat",
    "corpus_artifact",
    "deep_persona",
    "dp_advisor",
    "dp_cognitive_sequence",
    "dp_style",
    "dp_voice_ownership",
    "dual_dp_orthogonality_guard",
    "orthogonal_l4_dp_l5_container_contract",
    "l1_studio_firmware",
    "skill_execution_contract",
    "skill_fusion_booster",
    "skill_runbook_card",
    "studio_mcp_dispatch",
    "user_intelligence_preferences",
    "language_preference_contract",
    "register_lock",
    "voice_resistance",
    "engineering_craft_lock",
    "non_visual_craft_lock",
    "visual_artifact_craft_lock",
    "literary_and_epistemic_craft_lock",
    "forensic_theme_clone_protocol",
    "micro_motion_and_vfx_clone_protocol",
    "zero_faux_4ring_protocol_lock",
    "t_shaped_borehole_verification_lock",
    "visual_4segment_post_audit_lock",
    "workspace_acceptance_criteria",
    "workspace_architecture_specification",
    "workspace_boundary_policy",
    "plan_or_spec",
    "full_deep_think_strategy_playbook",
    "cross_ide_shared_context",
    "post_compaction_capsule_restore",
    "live_session_state_digest",
    "telegram_live_session_handoff",
    "autonomous_self_heal_directive",
    "deterministic_loop_breaker",
    "diagnostic_grounding_note",
    "fel_cognitive_circuit_breaker",
    "client_commission_execution_lock",
    "bsl_forge_immediate_alert",
)
_WIRE_TAG_ALT = "|".join(_WIRE_PROTOCOL_TAG_NAMES)
_WIRE_PROTOCOL_OPEN_RE = re.compile(
    rf"<(?P<tag>{_WIRE_TAG_ALT})(?=\s|>|/)",
    re.IGNORECASE,
)
_WIRE_CLOSE_RE_MAP: Dict[str, re.Pattern[str]] = {
    _t.lower(): re.compile(rf"</{re.escape(_t)}\s*>", re.IGNORECASE)
    for _t in _WIRE_PROTOCOL_TAG_NAMES
}
_WIRE_PROTOCOL_ORPHAN_TAG_RE = re.compile(
    rf"(?m)^[ \t]*</?(?:{_WIRE_TAG_ALT})(?:\s+{_XML_ATTR_SPAN})?/?>[ \t]*\r?\n?"
    rf"|</?(?:{_WIRE_TAG_ALT})(?:\s+{_XML_ATTR_SPAN})?/?>",
    re.IGNORECASE,
)
_TRAILING_LINE_ORPHAN_PROTO_RE = re.compile(
    rf"(?:^|\n)[ \t]*(?:</?ifm\|(?:tool_calls?|arg_key|arg_value|think)\s*>|</?(?:{_WIRE_TAG_ALT})(?:\s+{_XML_ATTR_SPAN})?/?>)[ \t]*\r?\Z",
    re.IGNORECASE,
)


def _find_xml_tag_end(text: str, pos: int) -> int:
    """Locate the closing ``>`` of an XML tag starting at ``pos`` (after ``<tag``),
    ignoring ``>`` inside single- or double-quoted attribute values.
    Returns ``-1`` when the tag or an open attribute quote is not yet closed."""
    n = len(text)
    in_quote = ""
    i = pos
    while i < n:
        ch = text[i]
        if in_quote:
            if ch == in_quote:
                in_quote = ""
        else:
            if ch == '"' or ch == "'":
                in_quote = ch
            elif ch == ">":
                return i
        i += 1
    return -1


def _consume_optional_inline_eol(text: str, pos: int) -> int:
    """Advance past optional horizontal whitespace + single CRLF/LF after a block tag."""
    n = len(text)
    i = pos
    while i < n and text[i] in (" ", "\t"):
        i += 1
    if i < n and text[i : i + 2] == "\r\n":
        return i + 2
    if i < n and text[i] == "\n":
        return i + 1
    return pos


def _strip_wire_blocks_linear(text: str, *, strip_unclosed_tail: bool) -> str:
    """Strip paired, self-closing, and (when ``strip_unclosed_tail=True``) EOF-truncated
    wire-protocol blocks in strictly O(N) time per pass with quote-aware ``>`` handling."""
    cur = text
    for _ in range(4):
        if "<" not in cur:
            break
        m = _WIRE_PROTOCOL_OPEN_RE.search(cur)
        if m is None:
            break
        parts: List[str] = []
        cursor = 0
        changed = False
        dead_close_tags: set[str] = set()
        while m is not None:
            tag_low = m.group("tag").lower()
            gt_pos = _find_xml_tag_end(cur, m.end())
            if gt_pos == -1:
                if strip_unclosed_tail:
                    parts.append(cur[cursor : m.start()])
                    cursor = len(cur)
                    changed = True
                break
            if gt_pos > m.end() and cur[gt_pos - 1] == "/":
                parts.append(cur[cursor : m.start()])
                cursor = _consume_optional_inline_eol(cur, gt_pos + 1)
                changed = True
                m = _WIRE_PROTOCOL_OPEN_RE.search(cur, cursor)
                continue
            close_rx = _WIRE_CLOSE_RE_MAP.get(tag_low)
            m_close = (
                None
                if (close_rx is None or tag_low in dead_close_tags)
                else close_rx.search(cur, gt_pos + 1)
            )
            if m_close is None:
                dead_close_tags.add(tag_low)
                if strip_unclosed_tail:
                    parts.append(cur[cursor : m.start()])
                    cursor = len(cur)
                    changed = True
                    break
                m = _WIRE_PROTOCOL_OPEN_RE.search(cur, gt_pos + 1)
                continue
            parts.append(cur[cursor : m.start()])
            cursor = _consume_optional_inline_eol(cur, m_close.end())
            changed = True
            m = _WIRE_PROTOCOL_OPEN_RE.search(cur, cursor)
        if not changed:
            break
        parts.append(cur[cursor:])
        nxt = "".join(parts)
        if nxt == cur:
            break
        cur = nxt
    return cur
_WIRE_PROTOCOL_HEADER_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:PHASE EXECUTION HEADER:\s*Mode:|CALL CLASS:\s*(?:DECISIVE_CALL|ROUTINE_CALL))[^\r\n]*\r?\n?",
    re.IGNORECASE,
)
_WIRE_PROTOCOL_LINE_OPEN_RE = re.compile(
    r"(?m)^[ \t]*(?:PHASE EXECUTION HEADER:\s*Mode:|CALL CLASS:\s*(?:DECISIVE_CALL|ROUTINE_CALL))",
    re.IGNORECASE,
)
_WIRE_HEADER_PREFIXES: Tuple[str, ...] = (
    "phase execution header: mode:",
    "call class: decisive_call",
    "call class: routine_call",
)
_IFM_PROSE_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "from", "by", "is", "are", "was", "were", "be", "this", "that", "it",
    "as", "at", "if", "then", "else", "note", "example", "output", "result",
    "true", "false", "null", "none", "yes", "no", "ok", "here", "now",
})
_FENCED_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_FENCE_LINE_OPEN_RE = re.compile(r"(?m)^[ \t]*```[^\n]*\n")
_FENCE_LINE_CLOSE_NL_RE = re.compile(r"(?m)^[ \t]*```[ \t]*\r?\n")
_FENCE_LINE_CLOSE_EOF_RE = re.compile(r"(?m)^[ \t]*```[ \t]*\r?(?:\n|$)")


def _is_ifm_prose_stopword(name: str) -> bool:
    return (name or "").strip().lower() in _IFM_PROSE_STOPWORDS


def _mask_fenced_code_blocks(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    if not text or "```" not in text:
        return text, []
    tokens: List[Tuple[str, str]] = []

    def _sub(m: re.Match) -> str:
        tok = f"\x00BSLFENCE_{len(tokens)}\x00"
        tokens.append((tok, m.group(0)))
        return tok

    return _FENCED_CODE_BLOCK_RE.sub(_sub, text), tokens


def _unmask_fenced_code_blocks(text: str, tokens: List[Tuple[str, str]]) -> str:
    if not text or not tokens or "\x00BSLFENCE_" not in text:
        return text
    out = text
    for tok, orig in tokens:
        if tok in out:
            out = out.replace(tok, orig)
    return out


def _unmask_fences_in_value(val: Any, tokens: List[Tuple[str, str]]) -> Any:
    if not tokens:
        return val
    if isinstance(val, str):
        return _unmask_fenced_code_blocks(val, tokens)
    if isinstance(val, list):
        return [_unmask_fences_in_value(v, tokens) for v in val]
    if isinstance(val, dict):
        return {k: _unmask_fences_in_value(v, tokens) for k, v in val.items()}
    return val


def _unmask_fences_in_calls(calls: List[Dict[str, Any]], tokens: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
    if not calls or not tokens:
        return calls
    out: List[Dict[str, Any]] = []
    for c in calls:
        c2 = _unmask_fences_in_value(c, tokens)
        fn = c2.get("function") if isinstance(c2, dict) else None
        raw_args = fn.get("arguments") if isinstance(fn, dict) else None
        if isinstance(raw_args, str) and ("\x00BSLFENCE_" in raw_args or "\\u0000BSLFENCE_" in raw_args):
            try:
                parsed_args = json.loads(raw_args)
                fn["arguments"] = json.dumps(
                    _unmask_fences_in_value(parsed_args, tokens),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                fn["arguments"] = _unmask_fenced_code_blocks(raw_args, tokens)
        out.append(c2)
    return out


def _parse_ifm_args(body: str, fence_tokens: Optional[List[Tuple[str, str]]] = None) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for km in _IFM_ARG_KV_RE.finditer(body or ""):
        k = (km.group(1) or "").strip()
        if k:
            raw_v = (km.group(2) or "").strip()
            if fence_tokens:
                raw_v = _unmask_fenced_code_blocks(raw_v, fence_tokens)
            params[k] = _coerce_param_value(raw_v)
    if not params:
        trimmed = (body or "").strip()
        if fence_tokens:
            trimmed = _unmask_fenced_code_blocks(trimmed, fence_tokens)
        if trimmed.startswith("{"):
            try:
                parsed = json.loads(trimmed)
                if isinstance(parsed, dict):
                    return parsed
            except (json.JSONDecodeError, ValueError):
                pass
    return params


def _extract_ifm_tool_calls(
    text: str,
    base_index: int = 0,
    *,
    mask_fences: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract K2-Horizon IFM tool calls (both full and stripped-opener forms)."""
    if not text or "ifm|" not in text.lower():
        return text, []
    calls: List[Dict[str, Any]] = []
    working, fence_tokens = _mask_fenced_code_blocks(text) if mask_fences else (text, [])
    if "ifm|" not in working.lower():
        return text, []

    def _add_call(name: str, args: Dict[str, Any]) -> None:
        call = _tool_call_dict(name.strip(), args, base_index + len(calls))
        if call:
            calls.append(call)

    def _replace_wrapper(m: re.Match) -> str:
        inner = _unmask_fenced_code_blocks(m.group(1) or "", fence_tokens)
        _, inner_calls = _extract_ifm_tool_calls(inner, base_index + len(calls), mask_fences=False)
        calls.extend(inner_calls)
        return ""

    working = _IFM_TOOL_CALLS_RE.sub(_replace_wrapper, working)

    def _replace_full(m: re.Match) -> str:
        _add_call(m.group(1) or "", _parse_ifm_args(m.group(2) or "", fence_tokens))
        return ""

    working = _IFM_TOOL_CALL_RE.sub(_replace_full, working)

    while _IFM_STRIPPED_TOOL_CALL_RE.search(working):
        matched_any = False

        def _replace_stripped(m: re.Match) -> str:
            nonlocal matched_any
            lead = m.group(1) or ""
            name = (m.group(2) or "").strip()
            if _is_ifm_prose_stopword(name):
                return m.group(0)
            matched_any = True
            _add_call(name, _parse_ifm_args(m.group(3) or "", fence_tokens))
            return ">\n" if lead == ">" else "\n"

        next_working = _IFM_STRIPPED_TOOL_CALL_RE.sub(_replace_stripped, working)
        if not matched_any or next_working == working:
            break
        working = next_working

    while _IFM_STRIPPED_ZERO_ARG_RE.search(working):
        matched_any_z = False

        def _replace_zero(m: re.Match) -> str:
            nonlocal matched_any_z
            lead = m.group(1) or ""
            name = (m.group(2) or "").strip()
            if _is_ifm_prose_stopword(name):
                return m.group(0)
            matched_any_z = True
            _add_call(name, {})
            return ">\n" if lead == ">" else "\n"

        next_working = _IFM_STRIPPED_ZERO_ARG_RE.sub(_replace_zero, working)
        if not matched_any_z or next_working == working:
            break
        working = next_working

    working = _IFM_ORPHAN_TAG_RE.sub("", working)
    if calls:
        working = re.sub(r"\n{3,}", "\n\n", working).strip()
    working = _unmask_fenced_code_blocks(working, fence_tokens)
    calls = _unmask_fences_in_calls(calls, fence_tokens)
    return working, calls


def _attr_name(attrs: str) -> str:
    """Pull the ``name=`` attribute value from an element's attrs blob.

    Accepts double-quoted, single-quoted, or unquoted values. Returns ``""``
    when no ``name=`` attribute is present (or its value is empty), so the
    caller can skip a nameless invoke/parameter rather than emit junk.
    """
    m = _ATTR_NAME_RE.search(attrs or "")
    if not m:
        return ""
    return m.group("qname") or m.group("aname") or m.group("bname") or ""


def _coerce_param_value(raw: str) -> Any:
    """Parse a ``<parameter>`` value to its native JSON type when it IS valid
    JSON (object/array/number/bool/null); otherwise return the raw string.

    A bare word like ``Hanoi`` is not valid JSON, so it stays a string. This
    lets ``<parameter name=options>{"limit": 5}</parameter>`` yield a dict
    while ``<parameter name=city>Hanoi</parameter>`` yields a string.
    """
    if not raw:
        return ""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


_INVALID_PLACEHOLDER_TOOL_NAMES = frozenset({
    "TOOL_NAME",
    "FUNCTION_NAME",
    "FUNC_NAME",
    "EXAMPLE_TOOL",
    "YOUR_TOOL_NAME",
    "TOOL",
})


def _is_invalid_placeholder_tool_name(name: Any) -> bool:
    s = str(name or "").strip()
    if not s or s.upper() in _INVALID_PLACEHOLDER_TOOL_NAMES:
        return True
    if "..." in s or "\u2026" in s:
        return True
    if any(ch.isspace() or ch in '<>{}"\'' for ch in s):
        return True
    return not any(ch.isascii() and ch.isalnum() for ch in s)


def _tool_call_dict(name: Any, args: Any, index: int = 0) -> Optional[Dict[str, Any]]:
    """Build an OpenAI tool_call dict from a name plus a str-or-dict argument set.

    Returns ``None`` when there is no usable name, so callers can skip junk
    entries rather than emitting a nameless call.
    """
    if not name or _is_invalid_placeholder_tool_name(name):
        return None
    if args is None:
        args = {}
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False, sort_keys=True)
    name_s = str(name).strip()
    return {
        "id": _make_tool_call_id(index, name_s, args),
        "type": "function",
        "function": {"name": name_s, "arguments": args},
    }


def _call_from_parsed_obj(parsed: Dict[str, Any], index: int = 0) -> Optional[Dict[str, Any]]:
    """Extract a tool_call dict from one already-decoded JSON object.

    Accepts the two shapes models actually emit:
      {"name": "foo", "arguments": {...}}
      {"function": {"name": "foo", "arguments": {...}}}
    """
    fn = parsed.get("function")
    if isinstance(fn, dict) and fn.get("name"):
        return _tool_call_dict(fn["name"], fn.get("arguments", ""), index)
    name = parsed.get("name") or parsed.get("tool")
    if isinstance(name, dict):
        # {"name": {"function": ...}} -- unusual, but cheap to accept.
        return _call_from_parsed_obj(name, index)
    if name:
        args = parsed.get("arguments")
        if args is None:
            args = parsed.get("parameters")
        if args is None:
            args = parsed.get("args")
        return _tool_call_dict(name, args, index)
    return None


# Every pseudo-XML <name>...</name> occurrence, in document order. A PARALLEL
# BATCH may repeat the name/arguments pair several times inside one block, so
# this must be findall -- a single re.search silently keeps only the first call
# and discards the rest of the batch.
# Match only valid tool identifier characters inside <name>...</name> (or up to a
# malformed '>' / '<' when the closing </name> tag was omitted by the model, e.g.
# `<name>run_command><arguments>{...}</arguments><name>run_command</name>`).
# Using `.*?` with DOTALL previously spanned across `<arguments>` to the trailing
# `</name>`, fusing the entire XML block into a bogus tool name!
_PXML_NAME_RE = re.compile(
    r"<name>\s*([A-Za-z0-9_.:-]+)(?:\s*</name>|\s*>[\s\S]*?(?=<arguments\b|<arg_key\b)|\s*(?=<))",
    re.DOTALL | re.IGNORECASE,
)
_PXML_ARGS_RE = re.compile(
    r"<arguments>\s*(.*?)\s*(?:</arguments>|(?=<name\b|</tool_use|</tool_call|$))",
    re.DOTALL | re.IGNORECASE,
)
_GLM_ARG_KV_RE = re.compile(
    r"<arg_key>\s*(?P<k>[^<]+?)\s*</arg_key>\s*<arg_value>\s*(?P<v>.*?)\s*</arg_value>",
    re.DOTALL | re.IGNORECASE,
)
# Native GLM-4.5 / GLM-5 / GLM-5.3 / GLM-5.4 chat-template format inside <tool_call>:
#   <tool_call>read_file\n<arg_key>Path</arg_key>\n<arg_value>foo.rs</arg_value></tool_call>
# (no <name> wrapper around the leading tool identifier; may repeat in a single block).
_GLM_NATIVE_BARE_CALL_RE = re.compile(
    r"(?:^|(?<=</arg_value>))\s*([A-Za-z_][A-Za-z0-9_.:-]*)\s*"
    r"((?:<arg_key>\s*[^<]+?\s*</arg_key>\s*<arg_value>[\s\S]*?</arg_value>\s*)+)",
    re.IGNORECASE,
)


def _strip_single_outer_newlines(raw: str) -> str:
    """Strip at most one leading and one trailing newline added by Jinja XML templates
    while preserving significant leading indentation on multiline code arguments."""
    if not raw:
        return ""
    s = raw
    if s.startswith("\r\n"):
        s = s[2:]
    elif s.startswith("\n"):
        s = s[1:]
    if s.endswith("\r\n"):
        s = s[:-2]
    elif s.endswith("\n"):
        s = s[:-1]
    return s


def _parse_pseudo_xml_calls(text: str) -> List[Dict[str, Any]]:
    """Parse repeated ``<name>x</name><arguments>{...}</arguments>`` pairs
    AND native GLM-4.5/5.x ``fn_name<arg_key>k</arg_key><arg_value>v</arg_value>`` calls.

    Pairs are matched positionally: the i-th <name> takes the i-th <arguments>,
    falling back to ``{}`` when a call omits its argument element. Returns every
    pair found, so a batch of N yields N calls instead of 1.
    """
    names = [m.group(1).strip() for m in _PXML_NAME_RE.finditer(text)]
    if not names:
        if "<arg_key>" in text.lower():
            bare_calls: List[Dict[str, Any]] = []
            for idx, bm in enumerate(_GLM_NATIVE_BARE_CALL_RE.finditer(text)):
                bname = (bm.group(1) or "").strip()
                if not bname or bname.upper() in ("TOOL_NAME", "FUNCTION_NAME", "EXAMPLE_TOOL"):
                    continue
                kv_params: Dict[str, Any] = {}
                for km in _GLM_ARG_KV_RE.finditer(bm.group(2) or ""):
                    k = km.group("k").strip()
                    if k:
                        raw_v = _strip_single_outer_newlines(km.group("v"))
                        kv_params[k] = _coerce_param_value(raw_v)
                if kv_params == {"arg_name": "arg_value"}:
                    continue
                call = _tool_call_dict(bname, kv_params, idx)
                if call:
                    bare_calls.append(call)
            if bare_calls:
                return bare_calls
        return []
    args_all = [m.group(1).strip() for m in _PXML_ARGS_RE.finditer(text)]

    # If the model emitted `<name>run_command><arguments>{...}</arguments><name>run_command</name>`
    # (two `<name>` tags around a single `<arguments>` block with the same tool name),
    # collapse the trailing closing `<name>` duplicate so we don't emit a second `{}` call.
    if len(names) == len(args_all) + 1 and len(names) >= 2 and names[-1] == names[-2]:
        names = names[:-1]

    # Support GLM native `<arg_key>k</arg_key><arg_value>v</arg_value>` when `<arguments>` is absent.
    if not args_all and "<arg_key>" in text.lower():
        kv_params = {}
        for km in _GLM_ARG_KV_RE.finditer(text):
            k = km.group("k").strip()
            if k:
                kv_params[k] = _coerce_param_value(_strip_single_outer_newlines(km.group("v")))
        if kv_params:
            args_all = [json.dumps(kv_params, ensure_ascii=False)]

    calls: List[Dict[str, Any]] = []
    for i, name in enumerate(names):
        if not name or name.upper() in ("TOOL_NAME", "FUNCTION_NAME", "EXAMPLE_TOOL"):
            continue
        args_str = args_all[i] if i < len(args_all) else "{}"
        if args_str.strip() == '{"arg_name": "arg_value"}' or args_str.strip() == '{"arg_name":"arg_value"}':
            continue
        call = _tool_call_dict(name, args_str, i)
        if call:
            calls.append(call)
    return calls


def _calls_from_invoke_block(block_text: str, base_index: int = 0) -> List[Dict[str, Any]]:
    """Parse ChatML ``<invoke>/<parameter>`` AND Qwen3/Qwen4 ``<function=NAME>/<parameter=KEY>``
    elements into OpenAI tool_call dicts.
    """
    calls: List[Dict[str, Any]] = []
    for idx, m in enumerate(_INVOKE_RE.finditer(block_text or "")):
        name = _attr_name(m.group("attrs") or "")
        if not name:
            continue
        params: Dict[str, Any] = {}
        for pm in _PARAMETER_RE.finditer(m.group("body") or ""):
            pname = _attr_name(pm.group("attrs") or "")
            if not pname:
                continue
            params[pname] = _coerce_param_value(_strip_single_outer_newlines(pm.group("value") or ""))
        call = _tool_call_dict(name, params, base_index + idx)
        if call:
            calls.append(call)
    if calls:
        return calls

    if "<function=" in (block_text or "").lower():
        for idx, qm in enumerate(_QWEN_FUNC_BLOCK_RE.finditer(block_text or "")):
            qname = (qm.group(1) or "").strip()
            if not qname or qname.upper() in ("TOOL_NAME", "FUNCTION_NAME", "EXAMPLE_TOOL"):
                continue
            qbody = qm.group(2) or ""
            qparams: Dict[str, Any] = {}
            for pm in _QWEN_PARAM_RE.finditer(qbody):
                pkey = (pm.group(1) or "").strip()
                if not pkey:
                    continue
                qparams[pkey] = _coerce_param_value(_strip_single_outer_newlines(pm.group(2) or ""))
            if not qparams:
                for pm in _PARAMETER_RE.finditer(qbody):
                    pname = _attr_name(pm.group("attrs") or "")
                    if pname:
                        qparams[pname] = _coerce_param_value(_strip_single_outer_newlines(pm.group("value") or ""))
            call = _tool_call_dict(qname, qparams, base_index + len(calls))
            if call:
                calls.append(call)
    return calls


def _split_concatenated_objects(text: str) -> List[Dict[str, Any]]:
    """Decode a run of back-to-back JSON objects: ``{...}{...}{...}``.

    A batch streamed into one block with no array wrapper and no separator
    parses as ``Extra data`` under a plain json.loads. ``raw_decode`` consumes
    one object at a time from the current offset, recovering every member
    instead of rejecting the whole span.

    Returns [] if fewer than two objects decode, so callers can fall through to
    the next strategy rather than mistaking a single object for a batch.
    """
    decoder = json.JSONDecoder()
    objs: List[Dict[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        while pos < n and text[pos] in " \t\r\n,;":
            pos += 1
        if pos >= n:
            break
        if text[pos] != "{":
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
        except (json.JSONDecodeError, ValueError):
            break
        if isinstance(obj, dict):
            objs.append(obj)
        pos = end
    return objs if len(objs) >= 2 else []


def _parse_tool_call_block_multi(block_text: str) -> List[Dict[str, Any]]:
    """Parse ONE <tool_call> block into a LIST of OpenAI tool_call dicts.

    ── GLM BATCH-DROP FIX (2026-09-22) ────────────────────────────────────
    The previous contract was ``Optional[Dict]``: at most ONE call per block.
    GLM emits parallel batches, and several reseller channels wrap the whole
    batch in a SINGLE <tool_call> block. Every batch shape then lost calls:

      JSON ARRAY   [{...},{...}]  json.loads -> list, not dict; the isinstance
                                  check rejected it, pseudo-XML found no
                                  <name>, so the parser returned None.
                                  changed=False: the ENTIRE BATCH VANISHED
                                  silently, with no log line at all.
      CONCATENATED {...}{...}     Extra data -> None -> whole batch lost.
      PSEUDO-XML   <name>..x2     re.search matched only the FIRST pair, so a
                                  batch of N silently became 1.

    Strategies, in order, first non-empty result wins:
      1. one JSON object      (the original single-call shape)
      2. a JSON ARRAY of call objects   <-- the canonical parallel batch
      3. back-to-back JSON objects via raw_decode
      4. every repeated pseudo-XML <name>/<arguments> pair
      5. ChatML <tool_use>/<invoke>/<parameter> blocks (GLM-5.3-flash-max)
    """
    text = (block_text or "").strip()
    if not text:
        return []

    # ── 1/2. JSON: a single object OR an array of objects.
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        parsed = None

    if isinstance(parsed, dict):
        call = _call_from_parsed_obj(parsed, 0)
        if call:
            return [call]
    elif isinstance(parsed, list):
        calls: List[Dict[str, Any]] = []
        for i, item in enumerate(parsed):
            if not isinstance(item, dict):
                continue
            call = _call_from_parsed_obj(item, i)
            if call:
                calls.append(call)
        if calls:
            return calls

    # ── 3. Concatenated objects: {..}{..}{..}
    concat = _split_concatenated_objects(text)
    if concat:
        calls = []
        for i, obj in enumerate(concat):
            call = _call_from_parsed_obj(obj, i)
            if call:
                calls.append(call)
        if calls:
            return calls

    # ── 4. Repeated pseudo-XML pairs.
    pxml = _parse_pseudo_xml_calls(text)
    if pxml:
        return pxml

    # ── 5. ChatML <tool_use>/<invoke>/<parameter> dialect (GLM-5.3-flash-max).
    # Scans the whole block for <invoke> elements, so it recovers bare invokes
    # (no outer wrapper) as well as <tool_use>/<tool_call>-wrapped batches. Every
    # <invoke> in the block is returned, so a 2+ invoke batch keeps all members.
    invoke_calls = _calls_from_invoke_block(text)
    if invoke_calls:
        return invoke_calls

    return []


def _parse_tool_call_block(block_text: str) -> Optional[Dict[str, Any]]:
    """Parse a single <tool_call> block into ONE OpenAI tool_call dict.

    Retained for callers that only need the first call. Batch-aware code should
    use :func:`_parse_tool_call_block_multi`, which returns every member.

    Supports both JSON and pseudo-XML formats:
      {"name": "foo", "arguments": {...}}
      <name>foo</name><arguments>{...}</arguments>
    """
    calls = _parse_tool_call_block_multi(block_text)
    return calls[0] if calls else None


def _make_tool_call_id(index: int, name: str, args_str: str) -> str:
    """Build a stable, collision-free id for a rescued tool call.

    Seeded with the block ``index`` so that two IDENTICAL parallel calls (same
    name, same arguments — e.g. reading a file before and after an edit) still
    receive distinct ids; a colliding id breaks request/response correlation on
    the client.

    Uses a sha1 digest rather than :func:`hash`, whose value is randomized per
    process via ``PYTHONHASHSEED`` and therefore differs across workers and
    across restarts for the same input.
    """
    digest = hashlib.sha1(
        f"{index}:{name}:{args_str}".encode("utf-8", errors="replace")
    ).hexdigest()
    return f"call_{digest[:12]}"


def _parse_unicode_tool_call_block(block_text: str) -> List[Dict[str, Any]]:
    """Parse a GLM/DeepSeek unicode-delimited tool-call block.

    The outer ｜tool▁calls▁begin｜...｜tool▁calls▁end｜ wrapper has already been
    stripped by the caller. The remaining content may be either:

      1. Plain JSON (or pseudo-XML) — e.g. ``{"name": "foo", ...}`` — emitted by
         GLM/Qwen. Falls through to :func:`_parse_tool_call_block`.
      2. DeepSeek's native inner format, where each call is wrapped in its own
         ``｜tool▁call▁begin｜...｜tool▁call▁end｜`` markers, optionally prefixed
         with the literal ``function`` token and a ``｜tool▁call▁sep｜`` marker,
         followed by the tool name and a ``json``` fenced argument block::

             ｜tool▁call▁begin｜function｜tool▁call▁sep｜read_file
             ```json
             {"file": "a.txt"}
             ```
             ｜tool▁call▁end｜

         One outer block may contain several such inner calls (parallel tool
         calls); each is returned as a separate entry.

    Returns a list of OpenAI tool_call dicts (possibly empty).
    """
    text = block_text.strip()
    if not text:
        return []

    inner_blocks = _GLM_INNER_TC_RE.findall(text)
    if not inner_blocks:
        # Not the DeepSeek inner format; defer to the JSON / pseudo-XML parser.
        # BATCH-AWARE: a unicode block holding a JSON ARRAY is a parallel batch,
        # so extend with every member rather than keeping only the first.
        return _parse_tool_call_block_multi(text)

    calls: List[Dict[str, Any]] = []
    for idx, inner in enumerate(inner_blocks):
        body = inner.strip()
        # Strip the optional leading "function" + "tool_call_sep" prefix that
        # DeepSeek emits before the tool name.
        body = re.sub(
            rf"^function\s*{_GLM_PIPE}tool{_GLM_JUNCTION}call{_GLM_JUNCTION}sep{_GLM_PIPE}\s*",
            "",
            body,
            flags=re.IGNORECASE,
        )
        # Prefer a ```json ... ``` fenced argument block (DeepSeek's usual form).
        fence = re.search(r"```(?:json)?\s*(.*?)```", body, re.DOTALL | re.IGNORECASE)
        if fence:
            args_str = fence.group(1).strip()
            name = body[: fence.start()].strip()
        else:
            # Bare form: "<NAME>\n{...}" or "<NAME> {...}".
            brace = body.find("{")
            if brace == -1:
                continue
            name = body[:brace].strip()
            args_str = body[brace:].strip()

        if not name:
            continue

        # Normalize the arguments to a JSON string (OpenAI format) when they
        # parse. When they do NOT parse, forward the raw text verbatim rather
        # than substituting "{}": an empty object is a plausible-but-wrong call
        # that the model cannot distinguish from success, so it never retries.
        # Forwarding keeps the failure VISIBLE — the client rejects it, the
        # error re-enters the conversation, and the model self-corrects.
        try:
            parsed_args = json.loads(args_str)
            if not isinstance(parsed_args, str):
                args_str = json.dumps(parsed_args, ensure_ascii=False, sort_keys=True)
        except (json.JSONDecodeError, ValueError):
            pass  # forward raw; let the client decide.

        calls.append(
            {
                "id": _make_tool_call_id(idx, name, args_str),
                "type": "function",
                "function": {"name": str(name), "arguments": args_str},
            }
        )

    return calls


# ── Streaming tool-call rescue (BUG A) ────────────────────────────────────────
#
# BUG A (diagnosed 2026-08-04): GLM/Opus/Sonnet sometimes emit tool calls as
# inline text-delimiter markup instead of structured tool_calls. The buffered
# path repairs this via normalize_glm_tool_calls(), but the streaming path had
# no equivalent, so the markup leaked to the IDE as prose. These helpers give
# the stream normalizer the same parsing semantics, operating incrementally:
# buffering is scoped to DELIMITERS (never timers), and anything unparseable
# fails open as text -- never worse than today's verbatim behavior.

# Opener-only variants (no closer) let the streaming rescue find where a block
# starts before its closing delimiter has arrived.
_TOOL_CALL_OPEN_RE = re.compile(rf"<tool_call(?:{_TOOL_NONCE_SUFFIX})?(?:\s+{_XML_ATTR_SPAN})?>", re.IGNORECASE)
_GLM_UNICODE_TC_OPEN_RE = re.compile(
    rf"<{_GLM_PIPE}\s*tool{_GLM_JUNCTION}calls?{_GLM_JUNCTION}begin{_GLM_PIPE}\s*>",
    re.IGNORECASE,
)
# 5th dialect: ChatML <tool_use> opener (GLM-5.3-flash-max inline wire shape).
# The buffered path (normalize_glm_tool_calls) already matches this via
# _TOOL_USE_INVOKE_RE; the streaming path had no opener for it, so a
# GLM-5.3 <tool_use><invoke> block streamed as text leaked as prose.
_TOOL_USE_OPEN_RE = re.compile(rf"<(?:tool_use|minimax:tool_call)(?:\s+{_XML_ATTR_SPAN})?>", re.IGNORECASE)
_QWEN_FUNC_OPEN_RE = re.compile(r"<function=[A-Za-z_][A-Za-z0-9_.:-]*\s*>", re.IGNORECASE)
# 6th dialect: K2-Horizon IFM (<ifm|tool_calls>, <ifm|tool_call>, and upstream-
# stripped-opener `fn\nk</ifm|arg_key>...</ifm|tool_call>`).
_IFM_CALLS_OPEN_RE = re.compile(r"<ifm\|tool_calls\s*>", re.IGNORECASE)
_IFM_CALL_OPEN_RE = re.compile(r"<ifm\|tool_call\s*>", re.IGNORECASE)
_IFM_STRIPPED_OPEN_RE = re.compile(
    r"(?m)(?:^|(?<=[\r\n>]))[ \t]*[a-z_][a-z0-9_.:-]*[ \t]*"
    r"(?:(?:[\r\n]+[ \t]*|[ \t]+)[a-z_][a-z0-9_.:-]*[ \t]*</ifm\|arg_key\s*>|\s*(?=</ifm\|tool_call\s*>))",
    re.IGNORECASE,
)

# 10th dialect (2026-12-20): GLM-5.3 / GLM-5.4 Qoder Antigravity direct XML-attribute
# tool calls (`<run_command commandline="..." ...></run_command>` and stripped-`<`
# `run_command commandline="..." ...></run_command>` with lowercase attrs & unescaped inner quotes),
# plus `function.TOOL<|tool_call|>{...}` / `<function=TOOL<|tool_call|>{...}` and `<name=TOOL><arguments={...}>`.
_DIRECT_XML_KNOWN_TOOLS = frozenset({
    "run_command", "read_file", "write_file", "edit_file",
    "call_mcp_tool", "manage_task", "invoke_subagent", "define_subagent",
    "manage_subagents", "send_message", "schedule", "search_web",
    "search_marketplace", "ask_question", "list_resources", "read_resource",
    "grep_search", "find_by_name", "list_dir",
})
_DIRECT_XML_TOOL_ALT = "|".join(sorted(_DIRECT_XML_KNOWN_TOOLS, key=len, reverse=True))
_DIRECT_XML_OPEN_RE = re.compile(
    rf"(?:<|(?<![A-Za-z0-9_]))(?P<name>{_DIRECT_XML_TOOL_ALT}|mcp__[A-Za-z0-9_-]+)[ \t]+[A-Za-z_][A-Za-z0-9_.-]*[ \t]*=",
    re.IGNORECASE,
)
_DIRECT_XML_PAIRED_RE = re.compile(
    rf"(?:<|(?<![A-Za-z0-9_]))(?P<name>{_DIRECT_XML_TOOL_ALT}|mcp__[A-Za-z0-9_-]+)[ \t]+(?P<attrs>[\s\S]*?)>\s*</(?P=name)\s*>",
    re.IGNORECASE,
)
_DIRECT_XML_SELF_RE = re.compile(
    rf"<(?P<name>{_DIRECT_XML_TOOL_ALT}|mcp__[A-Za-z0-9_-]+)[ \t]+(?P<attrs>{_XML_ATTR_SPAN})/>",
    re.IGNORECASE,
)
_DIRECT_XML_CLOSE_RE = re.compile(
    rf"</(?:{_DIRECT_XML_TOOL_ALT}|mcp__[A-Za-z0-9_-]+)\s*>",
    re.IGNORECASE,
)
_DIRECT_XML_HOLD_TAIL_RE = re.compile(
    rf"(?<![A-Za-z0-9_])(?:{_DIRECT_XML_TOOL_ALT}|mcp__[A-Za-z0-9_-]+)(?:[ \t]+[A-Za-z_][A-Za-z0-9_.-]*)?[ \t]*$",
    re.IGNORECASE,
)
_GLM_PIPE_FUNC_OPEN_RE = re.compile(
    r"(?:<function=|(?<![A-Za-z0-9_])function\.)([A-Za-z_][A-Za-z0-9_.:-]*)\s*<\|tool_call\|>\s*",
    re.IGNORECASE,
)
_GLM_PIPE_FUNC_HOLD_TAIL_RE = re.compile(
    r"(?<![A-Za-z0-9_])function\.[A-Za-z_][A-Za-z0-9_.:-]*\s*(?:<[|a-z_]*)?$",
    re.IGNORECASE,
)
_NAME_EQ_ARGS_EQ_OPEN_RE = re.compile(
    rf"(?:<(?:tool_use|tool_call(?:{_TOOL_NONCE_SUFFIX})?)>\s*)?<name=([A-Za-z_][A-Za-z0-9_.:-]*)\s*>\s*<arguments=\s*",
    re.IGNORECASE,
)
_BARE_FUNC_JSON_OPEN_RE = re.compile(
    rf"(?<![A-Za-z0-9_./:-])({_DIRECT_XML_TOOL_ALT}|mcp__[A-Za-z0-9_-]+)[ \t]*(?=\{{)",
    re.IGNORECASE,
)
_ORPHAN_NONCE_TOOL_CALL_RE = re.compile(
    rf"</?tool_call{_TOOL_NONCE_SUFFIX}\s*>|</?function_use\s*>|<\|tool_call\|>|</arguments(?:\s+[^>\r\n]{{0,120}})?\s*>",
    re.IGNORECASE,
)
_ORPHAN_TOOL_ARG_TAIL_LINE_RE = re.compile(
    r"^[^\r\n{]*\",\"(?:IsDaemon|WaitMsBeforeAsync|NotificationTimeoutSeconds|toolSummary|SafeToAutoRun|ServerName|ToolName)\"\s*:[^\r\n]*\}\s*$"
    r"|^[^\r\n]*\"(?:IsDaemon|NotificationTimeoutSeconds)\"\s*:\s*(?:true|false|\d+)[^\r\n]*\"(?:WaitMsBeforeAsync|toolSummary)\"\s*:[^\r\n]*\}\s*$",
    re.MULTILINE,
)

# Closer-only variants.
_TOOL_CALL_CLOSE_RE = re.compile(rf"</tool_call(?:{_TOOL_NONCE_SUFFIX})?\s*>", re.IGNORECASE)
_GLM_UNICODE_TC_CLOSE_RE = re.compile(
    rf"<{_GLM_PIPE}\s*tool{_GLM_JUNCTION}calls?{_GLM_JUNCTION}end{_GLM_PIPE}\s*>",
    re.IGNORECASE,
)
_TOOL_USE_CLOSE_RE = re.compile(r"</(?:tool_use|minimax:tool_call)\s*>", re.IGNORECASE)
_QWEN_FUNC_CLOSE_RE = re.compile(r"</function\s*>", re.IGNORECASE)
_IFM_CALLS_CLOSE_RE = re.compile(r"</ifm\|tool_calls\s*>", re.IGNORECASE)
_IFM_CALL_CLOSE_RE = re.compile(r"</ifm\|tool_call\s*>", re.IGNORECASE)

# 8th dialect: Kimi K2 / K2.5 / K3 / K3.1 native special-token tool-call format:
#   <|tool_calls_section_begin|><|tool_call_begin|>functions.read_file:0<|tool_call_argument_begin|>{"Path":"a.rs"}<|tool_call_end|><|tool_calls_section_end|>
# (also standalone `<|tool_call_begin|>...<|tool_call_end|>` when section tags are stripped).
_KIMI_PIPE = r"[|｜]"
_KIMI_SECTION_OPEN_RE = re.compile(rf"<{_KIMI_PIPE}\s*tool_calls?_section_begin\s*{_KIMI_PIPE}>", re.IGNORECASE)
_KIMI_SECTION_CLOSE_RE = re.compile(rf"<{_KIMI_PIPE}\s*tool_calls?_section_end\s*{_KIMI_PIPE}>", re.IGNORECASE)
_KIMI_CALL_OPEN_RE = re.compile(rf"<{_KIMI_PIPE}\s*tool_call_begin\s*{_KIMI_PIPE}>", re.IGNORECASE)
_KIMI_CALL_CLOSE_RE = re.compile(rf"<{_KIMI_PIPE}\s*tool_call_end\s*{_KIMI_PIPE}>", re.IGNORECASE)
_KIMI_SECTION_RE = re.compile(
    rf"<{_KIMI_PIPE}\s*tool_calls?_section_begin\s*{_KIMI_PIPE}>([\s\S]*?)<{_KIMI_PIPE}\s*tool_calls?_section_end\s*{_KIMI_PIPE}>",
    re.IGNORECASE,
)
_KIMI_CALL_RE = re.compile(
    rf"<{_KIMI_PIPE}\s*tool_call_begin\s*{_KIMI_PIPE}>\s*(?:functions?\.)?"
    rf"([A-Za-z_][A-Za-z0-9_.-]*(?::[A-Za-z_][A-Za-z0-9_.-]*)*)(?::\d+)?\s*"
    rf"(?:<{_KIMI_PIPE}\s*tool_call_arguments?_begin\s*{_KIMI_PIPE}>)?\s*([\s\S]*?)<{_KIMI_PIPE}\s*tool_call_end\s*{_KIMI_PIPE}>",
    re.IGNORECASE,
)
_KIMI_ORPHAN_TAG_RE = re.compile(
    rf"<{_KIMI_PIPE}\s*tool_calls?_section_(?:begin|end)\s*{_KIMI_PIPE}>"
    rf"|<{_KIMI_PIPE}\s*tool_call_(?:begin|arguments?_begin|end)\s*{_KIMI_PIPE}>",
    re.IGNORECASE,
)

# 7th dialect: DeepSeek V3.1/V4 native DSML (`<｜DSML｜calls>`, `<｜DSML｜function_calls>`,
# `<\u200b｜DSML｜ calls>` with `<\u200b/｜DSML｜ ...>` zero-width spaces before/after `/`).
_DSML_WS = r"[\s\u200b\u200c\u200d\ufeff]*"
_DSML_CLOSE = r"<" + _DSML_WS + r"/" + _DSML_WS
_DSML_PREFIX = _DSML_WS + r"[|｜]{1,2}" + _DSML_WS + r"DSML" + _DSML_WS + r"[|｜]{1,2}" + _DSML_WS
_DSML_CALLS_OPEN_RE = re.compile(r"<" + _DSML_PREFIX + r"(?:function_calls|calls)\s*>", re.IGNORECASE)
_DSML_CALLS_CLOSE_RE = re.compile(_DSML_CLOSE + _DSML_PREFIX + r"(?:function_calls|calls)\s*>", re.IGNORECASE)
_DSML_INVOKE_OPEN_RE = re.compile(r"<" + _DSML_PREFIX + r"invoke\b" + _XML_ATTR_SPAN + r">", re.IGNORECASE)
_DSML_INVOKE_CLOSE_RE = re.compile(_DSML_CLOSE + _DSML_PREFIX + r"invoke\s*>", re.IGNORECASE)
_DSML_WRAPPER_RE = re.compile(
    r"<" + _DSML_PREFIX + r"(?:function_calls|calls)\s*>([\s\S]*?)" + _DSML_CLOSE + _DSML_PREFIX + r"(?:function_calls|calls)\s*>",
    re.IGNORECASE,
)
_DSML_INVOKE_RE = re.compile(
    r"<" + _DSML_PREFIX + r"invoke\s+name=[\"']?([^\"'>\s]+)[\"']?" + _XML_ATTR_SPAN + r">([\s\S]*?)" + _DSML_CLOSE + _DSML_PREFIX + r"invoke\s*>",
    re.IGNORECASE,
)
_DSML_PARAM_RE = re.compile(
    r"<(?:" + _DSML_PREFIX + r")?parameter\s+name=[\"']?([^\"'>\s]+)[\"']?(" + _XML_ATTR_SPAN + r")>([\s\S]*?)" + _DSML_CLOSE + r"(?:" + _DSML_PREFIX + r")?parameter\s*>",
    re.IGNORECASE,
)
_DSML_PARAM_CLOSE_RE = re.compile(
    _DSML_CLOSE + r"(?:" + _DSML_PREFIX + r")?parameter\s*>",
    re.IGNORECASE,
)
_DSML_HEADLESS_STRUCTURAL_TAG_RE = re.compile(
    r"^<[\s\u200b\u200c\u200d\ufeff]*/?[\s\u200b\u200c\u200d\ufeff]*(?:[|｜]|parameter\b|invoke\b|function_calls\b|calls\b|tool_call\b|tool_use\b)",
    re.IGNORECASE,
)
_DSML_ORPHAN_TAG_RE = re.compile(
    r"(?:" + _DSML_CLOSE + r"|<)" + _DSML_PREFIX + r"(?:function_calls|calls|invoke|parameter)(?:(?=\s)" + _XML_ATTR_SPAN + r")?\s*>",
    re.IGNORECASE,
)
_PARTIAL_DSML_TAIL_RE = re.compile(
    r"<" + _DSML_WS + r"(?:/" + _DSML_WS + r")?"
    r"(?:[|｜]{1,2}" + _DSML_WS
    + r"(?:D(?:S(?:M(?:L(?:" + _DSML_WS + r"[|｜]{0,2}" + _DSML_WS + r"(?:[A-Za-z_][^>]*)?)?)?)?)?)?)?$",
    re.IGNORECASE,
)

_DSML_BUILTIN_HEADLESS_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "run_command": {
        "required": ["CommandLine", "WaitMsBeforeAsync", "toolSummary"],
        "properties": {
            "CommandLine": {"type": "string"},
            "WaitMsBeforeAsync": {"type": "integer"},
            "toolSummary": {"type": "string"},
            "IsDaemon": {"type": "boolean"},
        },
    },
    "manage_task": {
        "required": ["Action"],
        "properties": {
            "Action": {"type": "string"},
            "TaskId": {"type": "string", "hints": ("status", "kill", "send_input")},
            "Input": {"type": "string", "hints": ("send_input",)},
        },
    },
    "read_file": {
        "required": ["Path"],
        "properties": {"Path": {"type": "string"}, "StartLine": {"type": "integer"}, "EndLine": {"type": "integer"}},
    },
    "write_file": {
        "required": ["Path", "Content"],
        "properties": {"Path": {"type": "string"}, "Content": {"type": "string"}, "Overwrite": {"type": "boolean"}},
    },
    "edit_file": {
        "required": ["Path", "Target", "Replacement"],
        "properties": {"Path": {"type": "string"}, "Target": {"type": "string"}, "Replacement": {"type": "string"}},
    },
}


def _coerce_dsml_value(attrs: str, raw_val: str) -> Any:
    attrs_low = (attrs or "").lower()
    val_s = (raw_val or "").strip()
    if 'string="true"' in attrs_low or "string='true'" in attrs_low:
        return val_s
    if 'string="false"' in attrs_low or "string='false'" in attrs_low:
        try:
            return json.loads(val_s)
        except Exception:
            return val_s
    return _coerce_param_value(val_s)


def _resolve_dsml_headless_param(tool_name: str, existing_args: Dict[str, Any], raw_val: str) -> Optional[Tuple[str, Any]]:
    schema = _DSML_BUILTIN_HEADLESS_SCHEMAS.get((tool_name or "").strip().lower())
    if not schema:
        return None
    props = schema.get("properties") or {}
    req = [r for r in (schema.get("required") or []) if r in props and r not in existing_args]
    if req:
        k = req[0]
        return k, raw_val.strip() if props[k].get("type") == "string" else _coerce_param_value(raw_val.strip())
    unset = [k for k in props if k not in existing_args]
    if not unset:
        return None
    if len(unset) == 1:
        k = unset[0]
        return k, raw_val.strip() if props[k].get("type") == "string" else _coerce_param_value(raw_val.strip())
    existing_low = {str(v).strip().lower() for v in existing_args.values() if isinstance(v, str)}
    hint_hits = [k for k in unset if any(h in existing_low for h in (props[k].get("hints") or ()))]
    if len(hint_hits) == 1:
        k = hint_hits[0]
        return k, raw_val.strip() if props[k].get("type") == "string" else _coerce_param_value(raw_val.strip())
    if re.search(r"task-\d+|[0-9a-f]{8}-[0-9a-f]{4}-", raw_val, re.IGNORECASE):
        for k in unset:
            if "id" in k.lower() or "task" in k.lower():
                return k, raw_val.strip()
    k = unset[0]
    return k, raw_val.strip() if props[k].get("type") == "string" else _coerce_param_value(raw_val.strip())


def _extract_dsml_tool_calls(text: str, base_index: int = 0) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract DeepSeek DSML tool calls (including `<\\u200b/｜DSML｜ ...>` and headless params)."""
    if not text or "dsml" not in text.lower():
        return text, []
    masked, fence_tokens = _mask_fenced_code_blocks(text)
    if not _DSML_INVOKE_CLOSE_RE.search(masked):
        return text, []
    calls: List[Dict[str, Any]] = []
    for im in _DSML_INVOKE_RE.finditer(masked):
        name = (im.group(1) or "").strip()
        if not name:
            continue
        body = _unmask_fenced_code_blocks(im.group(2) or "", fence_tokens)
        args: Dict[str, Any] = {}
        matched_spans: List[Tuple[int, int]] = []
        for pm in _DSML_PARAM_RE.finditer(body):
            matched_spans.append((pm.start(), pm.end()))
            pk = (pm.group(1) or "").strip()
            if pk:
                args[pk] = _coerce_dsml_value(pm.group(2) or "", pm.group(3) or "")
        if _DSML_PARAM_CLOSE_RE.search(body):
            cursor = 0
            uncovered: List[str] = []
            for ms, me in matched_spans:
                if ms > cursor:
                    uncovered.append(body[cursor:ms])
                cursor = me
            if cursor < len(body):
                uncovered.append(body[cursor:])
            for seg in uncovered:
                pos = 0
                for cm in _DSML_PARAM_CLOSE_RE.finditer(seg):
                    raw_chunk = seg[pos:cm.start()].strip()
                    pos = cm.end()
                    if not raw_chunk or _DSML_HEADLESS_STRUCTURAL_TAG_RE.match(raw_chunk):
                        continue
                    res = _resolve_dsml_headless_param(name, args, raw_chunk)
                    if res is not None:
                        args[res[0]] = res[1]
        call = _tool_call_dict(name, args, base_index + len(calls))
        if call is not None:
            calls.append(call)
    if not calls:
        return text, []
    cleaned = _DSML_WRAPPER_RE.sub("", masked)
    cleaned = _DSML_INVOKE_RE.sub("", cleaned)
    cleaned = _unmask_fenced_code_blocks(cleaned, fence_tokens)
    return cleaned, calls


def _parse_kimi_args(raw_args: str) -> Any:
    """Parse a Kimi `<|tool_call_argument_begin|>...<|tool_call_end|>` argument payload."""
    s = (raw_args or "").strip()
    if not s:
        return {}
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        from app.middleware.tool_arg_repair import repair_json_arguments
        repaired, was_repaired = repair_json_arguments(s)
        if was_repaired:
            parsed_r = json.loads(repaired)
            if isinstance(parsed_r, dict):
                return parsed_r
    except Exception:
        pass
    return s


def _extract_kimi_tool_calls(
    text: str,
    base_index: int = 0,
    *,
    mask_fences: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract Kimi K2 / K2.5 / K3 / K3.1 special-token tool calls (`<|tool_calls_section_begin|>`
    and standalone `<|tool_call_begin|>...<|tool_call_end|>`)."""
    if not text or ("tool_call_begin" not in text.lower() and "tool_calls_section" not in text.lower()):
        return text, []
    working, fence_tokens = _mask_fenced_code_blocks(text) if mask_fences else (text, [])
    if "tool_call_begin" not in working.lower() and "tool_calls_section" not in working.lower():
        return text, []
    calls: List[Dict[str, Any]] = []

    def _consume_calls_blob(blob: str) -> None:
        for km in _KIMI_CALL_RE.finditer(blob):
            raw_name = (km.group(1) or "").strip()
            if not raw_name or raw_name.upper() in ("TOOL_NAME", "FUNCTION_NAME", "EXAMPLE_TOOL"):
                continue
            raw_args = _unmask_fenced_code_blocks(km.group(2) or "", fence_tokens)
            parsed_args = _parse_kimi_args(raw_args)
            if parsed_args == {"arg_name": "arg_value"}:
                continue
            call = _tool_call_dict(raw_name, parsed_args, base_index + len(calls))
            if call is not None:
                calls.append(call)

    def _sub_section(m: re.Match) -> str:
        _consume_calls_blob(m.group(1) or "")
        return ""

    working = _KIMI_SECTION_RE.sub(_sub_section, working)

    def _sub_standalone(m: re.Match) -> str:
        _consume_calls_blob(m.group(0))
        return ""

    working = _KIMI_CALL_RE.sub(_sub_standalone, working)
    if not calls:
        return text, []
    working = _KIMI_ORPHAN_TAG_RE.sub("", working)
    working = _unmask_fenced_code_blocks(working, fence_tokens)
    calls = _unmask_fences_in_calls(calls, fence_tokens)
    return working, calls


def _extract_qwen_standalone_tool_calls(
    text: str,
    base_index: int = 0,
    *,
    mask_fences: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract standalone Qwen3/Qwen4 `<function=NAME><parameter=KEY>...</parameter></function>`
    calls emitted without an outer `<tool_call>` wrapper."""
    if not text or "<function=" not in text.lower():
        return text, []
    working, fence_tokens = _mask_fenced_code_blocks(text) if mask_fences else (text, [])
    if "<function=" not in working.lower():
        return text, []
    calls: List[Dict[str, Any]] = []

    def _sub_qwen(m: re.Match) -> str:
        unmasked = _unmask_fenced_code_blocks(m.group(0), fence_tokens)
        extracted = _calls_from_invoke_block(unmasked, base_index=base_index + len(calls))
        if not extracted:
            return m.group(0)
        calls.extend(extracted)
        return ""

    working = _QWEN_STANDALONE_FUNC_RE.sub(_sub_qwen, working)
    if not calls:
        return text, []
    working = _unmask_fenced_code_blocks(working, fence_tokens)
    calls = _unmask_fences_in_calls(calls, fence_tokens)
    return working, calls


_DIRECT_XML_PARAM_CANON: Dict[str, Dict[str, str]] = {
    "run_command": {
        "commandline": "CommandLine",
        "command": "CommandLine",
        "cmd": "CommandLine",
        "command_line": "CommandLine",
        "waitmsbeforeasync": "WaitMsBeforeAsync",
        "wait_ms": "WaitMsBeforeAsync",
        "wait_ms_before_async": "WaitMsBeforeAsync",
        "timeout_ms": "WaitMsBeforeAsync",
        "toolsummary": "toolSummary",
        "tool_summary": "toolSummary",
        "summary": "toolSummary",
        "isdaemon": "IsDaemon",
        "is_daemon": "IsDaemon",
        "cwd": "Cwd",
        "safetoautorun": "SafeToAutoRun",
        "notificationtimeoutseconds": "NotificationTimeoutSeconds",
    },
    "read_file": {
        "path": "Path",
        "file_path": "Path",
        "filepath": "Path",
        "file": "Path",
        "startline": "StartLine",
        "start_line": "StartLine",
        "endline": "EndLine",
        "end_line": "EndLine",
        "byteoffset": "ByteOffset",
        "byte_offset": "ByteOffset",
    },
    "write_file": {
        "path": "Path",
        "file_path": "Path",
        "filepath": "Path",
        "content": "Content",
        "overwrite": "Overwrite",
        "append": "Append",
        "artifactmetadata": "ArtifactMetadata",
    },
    "edit_file": {
        "path": "Path",
        "file_path": "Path",
        "filepath": "Path",
        "target": "Target",
        "old_string": "Target",
        "old_str": "Target",
        "replacement": "Replacement",
        "new_string": "Replacement",
        "new_str": "Replacement",
        "artifactmetadata": "ArtifactMetadata",
    },
    "call_mcp_tool": {
        "servername": "ServerName",
        "server_name": "ServerName",
        "server": "ServerName",
        "toolname": "ToolName",
        "tool_name": "ToolName",
        "tool": "ToolName",
        "arguments": "Arguments",
        "args": "Arguments",
    },
    "manage_task": {
        "action": "Action",
        "taskid": "TaskId",
        "task_id": "TaskId",
        "input": "Input",
    },
    "invoke_subagent": {
        "typename": "TypeName",
        "type_name": "TypeName",
        "role": "Role",
        "prompt": "Prompt",
        "model": "Model",
        "workspace": "Workspace",
    },
    "send_message": {
        "recipient": "Recipient",
        "message": "Message",
    },
    "grep_search": {
        "query": "Query",
        "searchpath": "SearchPath",
    },
    "find_by_name": {
        "searchdirectory": "SearchDirectory",
        "pattern": "Pattern",
        "extensions": "Extensions",
    },
    "list_dir": {
        "directorypath": "DirectoryPath",
    },
}
_DIRECT_XML_STRING_KEYS = frozenset({
    "CommandLine", "toolSummary", "Cwd", "Path", "Content", "Target", "Replacement",
    "ServerName", "ToolName", "Action", "TaskId", "Input", "TypeName", "Role",
    "Prompt", "Model", "Workspace", "Recipient", "Message", "Query", "SearchPath",
    "SearchDirectory", "Pattern", "DirectoryPath", "query", "domain",
})
_DIRECT_XML_ENTITY_MAP = (
    ("&quot;", '"'),
    ("&apos;", "'"),
    ("&lt;", "<"),
    ("&gt;", ">"),
    ("&amp;", "&"),
)


def _scan_balanced_json_obj(s: str, start_idx: int) -> Optional[Tuple[int, int]]:
    n = len(s)
    pos = start_idx
    while pos < n and s[pos] in " \t\r\n":
        pos += 1
    if pos >= n or s[pos] != "{":
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(pos, n):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return (pos, i + 1)
    return None


def _parse_direct_xml_attrs(tool_name: str, attrs_raw: str) -> Dict[str, Any]:
    """Parse HTML/XML-style attributes including unescaped inner quotes (GLM-5.3/5.4 Qoder live capture)."""
    s = (attrs_raw or "").strip()
    if not s:
        return {}
    canon_map = _DIRECT_XML_PARAM_CANON.get((tool_name or "").strip().lower(), {})
    known_keys = set(canon_map.keys())
    args: Dict[str, Any] = {}
    n = len(s)
    pos = 0
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m_key = re.match(r"([A-Za-z_][A-Za-z0-9_.-]*)\s*=\s*", s[pos:])
        if not m_key:
            break
        raw_key = m_key.group(1)
        val_start = pos + m_key.end()
        if val_start >= n:
            raw_val = ""
            pos = n
        elif s[val_start] in ('"', "'"):
            q = s[val_start]
            inner_start = val_start + 1
            end_quote = -1
            search_i = inner_start
            while search_i < n:
                q_idx = s.find(q, search_i)
                if q_idx == -1:
                    break
                rest = s[q_idx + 1:]
                if not rest.strip():
                    end_quote = q_idx
                    break
                m_next = re.match(r"\s+([A-Za-z_][A-Za-z0-9_.-]*)\s*=", rest)
                if m_next:
                    nxt_k = m_next.group(1).lower()
                    if not known_keys or nxt_k in known_keys:
                        end_quote = q_idx
                        break
                search_i = q_idx + 1
            if end_quote == -1:
                raw_val = s[inner_start:]
                pos = n
            else:
                raw_val = s[inner_start:end_quote]
                pos = end_quote + 1
        else:
            m_bare = re.match(r"([^\s]+)", s[val_start:])
            if m_bare:
                raw_val = m_bare.group(1)
                pos = val_start + m_bare.end()
            else:
                raw_val = ""
                pos = n
        canon_key = canon_map.get(raw_key.lower(), raw_key)
        unesc = raw_val
        if "&" in unesc:
            for ent, ch in _DIRECT_XML_ENTITY_MAP:
                if ent in unesc:
                    unesc = unesc.replace(ent, ch)
        if canon_key in _DIRECT_XML_STRING_KEYS:
            args[canon_key] = unesc
        else:
            args[canon_key] = _coerce_param_value(unesc.strip())
    return args


def _extract_direct_xml_and_chimera_tool_calls(
    text: str,
    base_index: int = 0,
    *,
    mask_fences: bool = True,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract GLM-5.3/5.4 direct XML-attribute tags (`run_command commandline=...></run_command>`),
    `function.TOOL<|tool_call|>{...}`, `<function=TOOL<|tool_call|>{...}`, and
    `<name=TOOL><arguments={...}>` outside markdown code fences."""
    if not text:
        return text, []
    working, fence_tokens = _mask_fenced_code_blocks(text) if mask_fences else (text, [])
    matches: List[Tuple[int, int, str, Any]] = []

    if "<|tool_call|>" in working:
        for m in _GLM_PIPE_FUNC_OPEN_RE.finditer(working):
            tname = (m.group(1) or "").strip()
            span = _scan_balanced_json_obj(working, m.end())
            if tname and span is not None:
                arg_s, arg_e = span
                tail_end = arg_e
                tm = re.match(rf"\s*>?\s*(?:</(?:tool_use|tool_call(?:{_TOOL_NONCE_SUFFIX})?)>)?", working[tail_end:], re.IGNORECASE)
                if tm:
                    tail_end += tm.end()
                if not any(not (tail_end <= ms or m.start() >= me) for ms, me, _, _ in matches):
                    matches.append((m.start(), tail_end, "json_str", (tname, working[arg_s:arg_e])))

    if "<name=" in working.lower() and "<arguments=" in working.lower():
        for m in _NAME_EQ_ARGS_EQ_OPEN_RE.finditer(working):
            tname = (m.group(1) or "").strip()
            span = _scan_balanced_json_obj(working, m.end())
            if tname and span is not None:
                arg_s, arg_e = span
                tail_end = arg_e
                tm = re.match(
                    rf"\s*>?\s*(?:</arguments>\s*)?(?:</tool_)?(?:</(?:tool_use|tool_call(?:{_TOOL_NONCE_SUFFIX})?)>|(?:</tool(?:_(?:u(?:s(?:e)?)?|c(?:a(?:l(?:l(?:s)?)?)?)?)?)?\s*\Z))?",
                    working[tail_end:],
                    re.IGNORECASE,
                )
                if tm:
                    tail_end += tm.end()
                if not any(not (tail_end <= ms or m.start() >= me) for ms, me, _, _ in matches):
                    matches.append((m.start(), tail_end, "json_str", (tname, working[arg_s:arg_e])))

    if "{" in working:
        for m in _BARE_FUNC_JSON_OPEN_RE.finditer(working):
            tname = (m.group(1) or "").strip()
            span = _scan_balanced_json_obj(working, m.end())
            if tname and span is not None:
                arg_s, arg_e = span
                tail_end = arg_e
                if not any(not (tail_end <= ms or m.start() >= me) for ms, me, _, _ in matches):
                    matches.append((m.start(), tail_end, "json_str", (tname, working[arg_s:arg_e])))

    if "</" in working or "/>" in working:
        for rx_d in (_DIRECT_XML_PAIRED_RE, _DIRECT_XML_SELF_RE):
            for dm in rx_d.finditer(working):
                if any(not (dm.end() <= ms or dm.start() >= me) for ms, me, _, _ in matches):
                    continue
                d_name = (dm.group("name") or "").strip()
                d_args = _parse_direct_xml_attrs(d_name, _unmask_fenced_code_blocks(dm.group("attrs") or "", fence_tokens))
                if d_name and d_args:
                    matches.append((dm.start(), dm.end(), "dict_args", (d_name, d_args)))

    if not matches:
        return text, []

    matches.sort(key=lambda item: item[0])
    calls: List[Dict[str, Any]] = []
    spans: List[Tuple[int, int]] = []
    for start, end, kind, payload in matches:
        tname, raw_args = payload
        if kind == "json_str":
            unmasked_raw = _unmask_fenced_code_blocks(raw_args, fence_tokens)
            try:
                parsed_obj = json.loads(unmasked_raw)
                args_val: Any = parsed_obj if isinstance(parsed_obj, dict) else unmasked_raw
            except Exception:
                args_val = unmasked_raw
        else:
            args_val = raw_args
        call = _tool_call_dict(tname, args_val, base_index + len(calls))
        if call is not None:
            calls.append(call)
            spans.append((start, end))

    if not calls:
        return text, []

    cleaned = working
    for start, end in reversed(spans):
        cleaned = cleaned[:start] + cleaned[end:]
    cleaned = _ORPHAN_NONCE_TOOL_CALL_RE.sub("", cleaned)
    cleaned = _unmask_fenced_code_blocks(cleaned, fence_tokens)
    calls = _unmask_fences_in_calls(calls, fence_tokens)
    return cleaned, calls


_DIRECT_PARTIAL_IDENT_TAIL_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)$")
_DIRECT_HOLD_PREFIX_TARGETS = tuple(sorted(_DIRECT_XML_KNOWN_TOOLS)) + ("mcp__", "function")


# A trailing segment that could still grow into an opener or orphan close tag:
# a '<' or '</' followed by tag-name / delimiter chars (e.g. `<tool_call`,
# `<wire_cognitive_ap_anchor`, `</ifm|think`, `</ap_cognitive_graph`,
# `<｜tool▁call`). Held back until the next delta proves whether it is markup.
_PARTIAL_OPEN_TAIL_RE = re.compile(
    r"(?:</?(?:[A-Za-z_][A-Za-z0-9_|｜:-]*)?|<\s*(?:[|｜][\s|｜_▁A-Za-z]*)?)$",
    re.IGNORECASE,
)
# Holds an unclosed known tag header that already has trailing whitespace or
# partial attributes before `>` (e.g. `<ifm|think `, `<tool_call id="1"`,
# `</wire_cognitive_ap_anchor `) so SSE chunk splits before `>` never leak.
_PARTIAL_PROTO_ATTR_TAIL_RE = re.compile(
    rf"</?(?:ifm\|(?:tool_calls?|arg_key|arg_value|think)|{_WIRE_TAG_ALT})(?:\s+{_XML_PARTIAL_ATTR_SPAN})?/?$",
    re.IGNORECASE,
)
_PARTIAL_TC_ATTR_TAIL_RE = re.compile(
    rf"(?:</?(?:tool_call(?:{_TOOL_NONCE_SUFFIX})?|tool_use|minimax:tool_call|function)(?:\s+{_XML_PARTIAL_ATTR_SPAN})?|</arguments(?:\s+[^>\r\n]{{0,120}})?|<(?:function|parameter|name|arguments)=[A-Za-z0-9_.:-]*)/?$",
    re.IGNORECASE,
)
# Trailing bare 1-or-2-line identifier prefix (e.g. `read_file\nPath</if`) that
# may precede a stripped-opener IFM `</ifm|arg_key>` or `</ifm|tool_call>` tag
# on the next SSE delta.
_IFM_STRIPPED_HOLD_TAIL_RE = re.compile(
    r"(?i)(^|\n)[ \t]*(?:[a-z_][a-z0-9_.:-]{0,48}[ \t]*"
    r"(?:\r?\n[ \t]*(?:[a-z_][a-z0-9_.:-]{0,48}[ \t]*)?)?|"
    r"[a-z_][a-z0-9_.-]*_[a-z0-9_.:-]*[ \t]+(?:[a-z_][a-z0-9_.:-]{0,48}[ \t]*)?)"
    r"(?:</?(?:i(?:f(?:m(?:\|[a-z_]*)?)?)?)?)?$"
)


def strip_orphan_ifm_close(text: str) -> str:
    """Strip standalone IFM close/think tags (`</ifm|tool_calls>`, `</ifm|tool_call>`,
    `</?ifm|think>`, `</?ifm|arg_key>`, `</?ifm|arg_value>`) outside code fences."""
    if not text or "ifm|" not in text.lower():
        return text
    masked, fence_tokens = _mask_fenced_code_blocks(text)
    cleaned = _IFM_THINK_BLOCK_RE.sub("", masked)
    cleaned = _IFM_ORPHAN_LINE_TAG_RE.sub("", cleaned)
    return _unmask_fenced_code_blocks(cleaned, fence_tokens)


_EOF_TRUNCATED_ORPHAN_TOOL_TAG_RE = re.compile(
    r"(?:</(?:tool(?:_(?:u(?:s(?:e)?)?|c(?:a(?:l(?:l(?:s)?)?)?)?)?)?|function(?:_(?:calls?|use))?|invoke|arguments|parameter|minimax:tool_call)"
    r"|<(?:"
    r"tool_(?:u(?:s(?:e)?)?|c(?:a(?:l(?:l(?:s)?)?)?)?)?|minimax:tool_call"
    r"))\s*\Z",
    re.IGNORECASE,
)


def strip_leaked_protocol_markup(text: str, *, strip_unclosed_wire_tail: bool = True) -> str:
    """Strip leaked IFM think/orphan tags and injected BSL Studio wire-protocol
    XML blocks (`<wire_cognitive_ap_anchor>`, `<wire_model_execution_profile>`,
    `<cognitive_thinking_contract>`, `<studio_mcp_dispatch>`, etc.) outside
    markdown code fences.

    Fail-open: preserves fenced code blocks byte-for-byte and returns ``text``
    unchanged when no protocol markers are present.
    """
    if not text:
        return text
    if "<" not in text and ":" not in text:
        return text
    low = text.lower()
    has_ifm = "ifm|" in low
    has_dsml = "dsml" in low
    has_header = "phase execution header:" in low or "call class:" in low
    has_angle = "<" in text
    has_orphan_tool_tail = (
        "}" in text
        and (
            '"waitmsbeforeasync"' in low
            or '"toolsummary"' in low
            or '"notificationtimeoutseconds"' in low
        )
    )
    if not has_ifm and not has_dsml and not has_header and not has_angle and not has_orphan_tool_tail:
        return text

    masked, fence_tokens = _mask_fenced_code_blocks(text)
    cleaned = masked
    if has_ifm and "ifm|" in cleaned.lower():
        cleaned = _IFM_THINK_BLOCK_RE.sub("", cleaned)
        cleaned = _IFM_ORPHAN_LINE_TAG_RE.sub("", cleaned)
    if has_dsml and "dsml" in cleaned.lower():
        cleaned = _DSML_ORPHAN_TAG_RE.sub("", cleaned)
    if has_angle and "<" in cleaned:
        cleaned = _strip_wire_blocks_linear(cleaned, strip_unclosed_tail=strip_unclosed_wire_tail)
        cleaned = _WIRE_PROTOCOL_ORPHAN_TAG_RE.sub("", cleaned)
        cleaned = _ORPHAN_NONCE_TOOL_CALL_RE.sub("", cleaned)
        if strip_unclosed_wire_tail:
            cleaned = _EOF_TRUNCATED_ORPHAN_TOOL_TAG_RE.sub("", cleaned)
    if has_header:
        cleaned = _WIRE_PROTOCOL_HEADER_LINE_RE.sub("", cleaned)
    if has_orphan_tool_tail:
        cleaned = _ORPHAN_TOOL_ARG_TAIL_LINE_RE.sub("", cleaned)
    if cleaned != masked:
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return _unmask_fenced_code_blocks(cleaned, fence_tokens)


def sanitize_anthropic_message_json(anthropic_json: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Sanitize an Anthropic Messages response (`content` blocks of type `text`
    or `thinking`) to strip leaked `</?ifm|think>` tags and echoed BSL Studio
    `<wire_*>` blocks while preserving markdown fenced code blocks."""
    if not isinstance(anthropic_json, dict):
        return anthropic_json, False
    content = anthropic_json.get("content")
    if not isinstance(content, list) or not content:
        return anthropic_json, False
    mutated = False
    new_blocks: List[Any] = []
    has_non_text = any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content)
    for blk in content:
        if not isinstance(blk, dict):
            new_blocks.append(blk)
            continue
        btype = blk.get("type")
        if btype == "text" and isinstance(blk.get("text"), str) and blk["text"]:
            cleaned = strip_leaked_protocol_markup(blk["text"])
            if cleaned != blk["text"]:
                mutated = True
                if cleaned or not has_non_text:
                    new_blocks.append({**blk, "text": cleaned})
                continue
        elif btype == "thinking" and isinstance(blk.get("thinking"), str) and blk["thinking"]:
            cleaned_t = strip_leaked_protocol_markup(blk["thinking"])
            if cleaned_t != blk["thinking"]:
                mutated = True
                if cleaned_t:
                    new_blocks.append({**blk, "thinking": cleaned_t})
                continue
        new_blocks.append(blk)
    if not mutated:
        return anthropic_json, False
    if not new_blocks:
        new_blocks = [{"type": "text", "text": ""}]
    return {**anthropic_json, "content": new_blocks}, True


def _find_earliest_protocol_opener(text: str) -> Optional[Tuple[int, int, str, str]]:
    """Locate the earliest leaked internal wire-protocol block, `<ifm|think>`, or
    injected Studio routing header line in ``text``.

    Returns ``(start, end, mode, tag_name)`` where ``mode`` is ``"wire_block"``,
    ``"ifm_think"``, or ``"wire_line"``, or ``None``.
    """
    best: Optional[Tuple[int, int, str, str]] = None
    if "<" in text:
        m_think = _IFM_THINK_OPEN_RE.search(text)
        if m_think is not None:
            best = (m_think.start(), m_think.end(), "ifm_think", "ifm|think")
        m_wire = _WIRE_PROTOCOL_OPEN_RE.search(text)
        if m_wire is not None and (best is None or m_wire.start() < best[0]):
            best = (m_wire.start(), m_wire.end(), "wire_block", m_wire.group("tag").lower())
    if ":" in text:
        m_line = _WIRE_PROTOCOL_LINE_OPEN_RE.search(text)
        if m_line is not None and (best is None or m_line.start() < best[0]):
            best = (m_line.start(), m_line.end(), "wire_line", "")
    return best


def _find_partial_wire_header_tail(text: str) -> int:
    """Hold a trailing partial line only if it is a prefix of an injected
    Studio header (`PHASE EXECUTION HEADER: Mode:` / `CALL CLASS: DECISIVE_CALL`)."""
    if not text:
        return 0
    nl = text.rfind("\n")
    line_start = (nl + 1) if nl >= 0 else 0
    tail = text[line_start:]
    low = tail.lstrip(" \t").lower()
    if not low:
        return len(text)
    for pref in _WIRE_HEADER_PREFIXES:
        if pref.startswith(low):
            return line_start
    return len(text)


def _extract_leading_identifier(segment: str) -> str:
    s = (segment or "").lstrip(" \t\r\n>")
    m = re.match(r"([a-z_][a-z0-9_.:-]*)", s, re.IGNORECASE)
    return m.group(1) if m else ""


def find_earliest_opener(text: str) -> Optional[Tuple[int, int, str]]:
    """Locate the earliest tool-call opener in ``text``.

    Returns ``(start, end, mode)`` where ``end`` is the index just past
    the opener and ``mode`` is one of ``"tool_call"``, ``"unicode"``,
    ``"tool_use"``, ``"ifm_calls"``, ``"ifm_call"``, or ``"ifm_stripped"``,
    or ``None`` when no opener is present.
    """
    best: Optional[Tuple[int, int, str]] = None
    for rx, mode, include_opener in (
        (_TOOL_CALL_OPEN_RE, "tool_call", False),
        (_GLM_UNICODE_TC_OPEN_RE, "unicode", False),
        (_TOOL_USE_OPEN_RE, "tool_use", False),
        (_IFM_CALLS_OPEN_RE, "ifm_calls", False),
        (_IFM_CALL_OPEN_RE, "ifm_call", False),
        (_IFM_STRIPPED_OPEN_RE, "ifm_stripped", True),
        (_DSML_CALLS_OPEN_RE, "dsml_calls", False),
        (_DSML_INVOKE_OPEN_RE, "dsml_invoke", True),
        (_DIRECT_XML_OPEN_RE, "direct_xml", True),
        (_GLM_PIPE_FUNC_OPEN_RE, "glm_pipe_fn", True),
        (_NAME_EQ_ARGS_EQ_OPEN_RE, "name_eq_args", True),
        (_BARE_FUNC_JSON_OPEN_RE, "bare_fn_json", True),
    ):
        for m in rx.finditer(text):
            if mode == "ifm_stripped":
                cand_name = _extract_leading_identifier(m.group(0))
                if _is_ifm_prose_stopword(cand_name):
                    continue
            if best is None or m.start() < best[0]:
                end = m.start() if include_opener else m.end()
                best = (m.start(), end, mode)
            break
    return best


def find_block_closer(text: str, mode: str, pos: int = 0) -> Optional[Tuple[int, int]]:
    """Locate the matching closing delimiter at or after ``pos``.

    Returns ``(start, end)`` of the closer, or ``None`` if not yet present.
    ``mode`` is the opener mode returned by :func:`find_earliest_opener`.
    """
    if mode == "unicode":
        rx = _GLM_UNICODE_TC_CLOSE_RE
    elif mode == "tool_use":
        rx = _TOOL_USE_CLOSE_RE
    elif mode == "ifm_calls":
        rx = _IFM_CALLS_CLOSE_RE
    elif mode in ("ifm_call", "ifm_stripped"):
        rx = _IFM_CALL_CLOSE_RE
    elif mode == "dsml_calls":
        rx = _DSML_CALLS_CLOSE_RE
    elif mode == "dsml_invoke":
        rx = _DSML_INVOKE_CLOSE_RE
    elif mode == "ifm_think":
        rx = _IFM_THINK_CLOSE_RE
    elif mode == "direct_xml":
        m_close = _DIRECT_XML_CLOSE_RE.search(text, pos)
        m_self = _DIRECT_XML_SELF_RE.search(text, pos)
        cands: List[Tuple[int, int]] = []
        if m_close is not None:
            cands.append((m_close.start(), m_close.end()))
        if m_self is not None:
            cands.append((m_self.end(), m_self.end()))
        if not cands:
            return None
        cands.sort(key=lambda item: item[1])
        return cands[0]
    elif mode in ("glm_pipe_fn", "name_eq_args", "bare_fn_json"):
        if mode == "glm_pipe_fn":
            open_rx = _GLM_PIPE_FUNC_OPEN_RE
        elif mode == "name_eq_args":
            open_rx = _NAME_EQ_ARGS_EQ_OPEN_RE
        else:
            open_rx = _BARE_FUNC_JSON_OPEN_RE
        m_open = open_rx.search(text, pos)
        if m_open is None:
            return None
        span = _scan_balanced_json_obj(text, m_open.end())
        if span is None:
            return None
        end_pos = span[1]
        if mode == "name_eq_args" and end_pos < len(text) and text[end_pos] == ">":
            end_pos += 1
        return (end_pos, end_pos)
    else:
        rx = _TOOL_CALL_CLOSE_RE
    m = rx.search(text, pos)
    return (m.start(), m.end()) if m else None


def parse_streamed_tool_block(inner_text: str, mode: str, base_index: int = 0) -> List[Dict[str, Any]]:
    """Parse a rescued block body into OpenAI tool_call dicts (possibly empty).

    Mirrors the dispatch in :func:`normalize_glm_tool_calls`: unicode blocks may
    contain multiple DeepSeek inner calls; tool_call ASCII blocks hold a JSON
    or pseudo-XML payload; tool_use blocks hold ChatML <invoke>/<parameter>;
    ifm_* blocks hold K2-Horizon IFM calls.
    Fail-open: any exception yields an empty list so the caller can emit the
    raw text instead.
    """
    try:
        if mode == "unicode":
            calls = _parse_unicode_tool_call_block(inner_text)
        elif mode == "ifm_calls":
            _, calls = _extract_ifm_tool_calls(inner_text, base_index=base_index, mask_fences=False)
            return calls
        elif mode == "ifm_call":
            _, calls = _extract_ifm_tool_calls(
                f"<ifm|tool_call>{inner_text}</ifm|tool_call>",
                base_index=base_index,
                mask_fences=False,
            )
            return calls
        elif mode == "ifm_stripped":
            _, calls = _extract_ifm_tool_calls(
                f"{inner_text}</ifm|tool_call>",
                base_index=base_index,
                mask_fences=False,
            )
            return calls
        elif mode == "dsml_calls":
            _, calls = _extract_dsml_tool_calls(inner_text, base_index=base_index)
            return calls
        elif mode == "dsml_invoke":
            _, calls = _extract_dsml_tool_calls(
                f"{inner_text}</｜DSML｜invoke>",
                base_index=base_index,
            )
            return calls
        elif mode == "direct_xml":
            _, calls = _extract_direct_xml_and_chimera_tool_calls(
                inner_text,
                base_index=base_index,
                mask_fences=False,
            )
            return calls
        elif mode in ("glm_pipe_fn", "name_eq_args", "bare_fn_json"):
            _, calls = _extract_direct_xml_and_chimera_tool_calls(
                inner_text,
                base_index=base_index,
                mask_fences=False,
            )
            return calls
        else:
            # tool_call and tool_use both land in the batch-aware multi parser;
            # tool_use blocks are handled by the invoke scanner inside it.
            calls = _parse_tool_call_block_multi(inner_text)
            if not calls and inner_text:
                _, calls = _extract_direct_xml_and_chimera_tool_calls(
                    inner_text,
                    base_index=base_index,
                    mask_fences=False,
                )
                if calls:
                    return calls
        if base_index > 0 and calls:
            for offset, c in enumerate(calls):
                fn = c.get("function") if isinstance(c, dict) else None
                if isinstance(fn, dict):
                    c["id"] = _make_tool_call_id(
                        base_index + offset,
                        str(fn.get("name") or ""),
                        str(fn.get("arguments") or "{}"),
                    )
        return calls
    except Exception as e:  # Fail-open, same contract as normalize_glm_tool_calls.
        print(f"[StreamToolRescue] parse failed (fail-open): {e}", flush=True)
        return []


def _find_partial_fence_tail(text: str) -> int:
    if not text:
        return 0
    nl = text.rfind("\n")
    line_start = (nl + 1) if nl >= 0 else 0
    tail = text[line_start:]
    if not tail:
        return len(text)
    stripped = tail.lstrip(" \t\r")
    if stripped.startswith("`") or (line_start > 0 and stripped == ""):
        return line_start
    return len(text)


def find_hold_tail(text: str, *, rescue_tool_calls: bool = True) -> int:
    """Return the index from which ``text`` should be held back from emission.

    Everything before the returned index is proven safe to emit as text.
    Everything from the index onward could still grow into a tool-call opener,
    orphan IFM tag, or leaked wire-protocol delimiter on the next delta.
    Returns ``len(text)`` when nothing needs holding.
    """
    hold = len(text)
    if rescue_tool_calls:
        m_ifm = _IFM_STRIPPED_HOLD_TAIL_RE.search(text)
        if m_ifm:
            span = text[m_ifm.start():]
            if len(span) <= 96 and span.strip():
                start = m_ifm.start() + 1 if span.startswith("\n") else m_ifm.start()
                if start < hold:
                    hold = start
        m_dx = _DIRECT_XML_HOLD_TAIL_RE.search(text)
        if m_dx and m_dx.start() < hold:
            hold = m_dx.start()
        m_dp = _DIRECT_PARTIAL_IDENT_TAIL_RE.search(text)
        if m_dp and m_dp.start() < hold:
            tok_low = m_dp.group(1).lower()
            if any(t.startswith(tok_low) for t in _DIRECT_HOLD_PREFIX_TARGETS):
                hold = m_dp.start()
        m_gpf = _GLM_PIPE_FUNC_HOLD_TAIL_RE.search(text)
        if m_gpf and m_gpf.start() < hold:
            hold = m_gpf.start()
    m = _PARTIAL_OPEN_TAIL_RE.search(text)
    if m and m.start() < hold:
        hold = m.start()
    if "<" in text:
        m_pa = _PARTIAL_PROTO_ATTR_TAIL_RE.search(text)
        if m_pa and m_pa.start() < hold:
            hold = m_pa.start()
        if rescue_tool_calls:
            m_ta = _PARTIAL_TC_ATTR_TAIL_RE.search(text)
            if m_ta and m_ta.start() < hold:
                hold = m_ta.start()
            m_dsml = _PARTIAL_DSML_TAIL_RE.search(text)
            if m_dsml and m_dsml.start() < hold:
                hold = m_dsml.start()
    hdr_hold = _find_partial_wire_header_tail(text)
    if hdr_hold < hold:
        hold = hdr_hold
    return hold


class StreamTextToolRescue:
    """Delimiter-driven streaming text-form tool-call rescue & wire/IFM protocol
    egress sanitizer with markdown code-fence protection.

    Used by BOTH:
      - `StreamNormalizer.convert_openai_to_anthropic` (`/v1/messages` Claude Code lane)
      - `gemini.py::openai_chunk_to_gemini` (`/v1internal:streamGenerateContent` Antigravity / Blacksand Code lane)

    When ``rescue_tool_calls=False`` (tool-less chats), inline `<tool_call>`
    delimiters pass through untouched as prose, while leaked `</?ifm|think>`
    and internal BSL Studio wire-protocol blocks (`<wire_cognitive_ap_anchor>`,
    `<wire_model_execution_profile>`, etc.) outside code fences are still stripped.
    """

    def __init__(
        self,
        max_hold: int = 96,
        max_block: int = 131072,
        *,
        rescue_tool_calls: bool = True,
    ) -> None:
        self.max_hold = max_hold
        self.max_block = max_block
        self.rescue_tool_calls = bool(rescue_tool_calls)
        self.hold = ""
        self.in_block = False
        self.mode = ""
        self.wire_tag = ""
        self.body_start = 0
        self.in_code_fence = False
        self.call_seq = 0
        self._eat_post_strip_eol = False

    def _finish_stripped_block_tail(self, ce_raw: int) -> None:
        ce = _consume_optional_inline_eol(self.hold, ce_raw)
        if ce > ce_raw:
            self.hold = self.hold[ce:]
            self._eat_post_strip_eol = False
        elif self.hold[ce_raw:].strip(" \t") in ("", "\r"):
            self.hold = ""
            self._eat_post_strip_eol = True
        else:
            self.hold = self.hold[ce_raw:]
            self._eat_post_strip_eol = False
        self.in_block = False
        self.wire_tag = ""

    def push(self, delta_text: str) -> Tuple[str, List[Dict[str, Any]]]:
        if self._eat_post_strip_eol and delta_text:
            i = 0
            n = len(delta_text)
            while i < n and delta_text[i] in (" ", "\t"):
                i += 1
            if i == n and not self.hold:
                return "", []
            if i < n and delta_text[i:] == "\r" and not self.hold:
                return "", []
            if i < n:
                self._eat_post_strip_eol = False
                if delta_text[i : i + 2] == "\r\n":
                    delta_text = delta_text[i + 2 :]
                elif delta_text[i] == "\n":
                    delta_text = delta_text[i + 1 :]
        if not delta_text and not self.hold:
            return "", []
        self.hold += delta_text or ""
        out_text: List[str] = []
        out_calls: List[Dict[str, Any]] = []

        while self.hold:
            if self.in_code_fence:
                m_close = _FENCE_LINE_CLOSE_NL_RE.search(self.hold)
                if m_close is not None:
                    ce = m_close.end()
                    out_text.append(self.hold[:ce])
                    self.hold = self.hold[ce:]
                    self.in_code_fence = False
                    continue
                keep_fence = _find_partial_fence_tail(self.hold)
                if keep_fence > 0:
                    out_text.append(self.hold[:keep_fence])
                    self.hold = self.hold[keep_fence:]
                break

            if not self.in_block:
                m_fence = _FENCE_LINE_OPEN_RE.search(self.hold)
                found_tc = find_earliest_opener(self.hold) if self.rescue_tool_calls else None
                found_proto = _find_earliest_protocol_opener(self.hold)

                # Pick the earliest opener among tool-call blocks and leaked protocol blocks.
                chosen_start: Optional[int] = None
                chosen_end = 0
                chosen_mode = ""
                chosen_wire_tag = ""
                if found_tc is not None:
                    chosen_start, chosen_end, chosen_mode = found_tc
                if found_proto is not None and (chosen_start is None or found_proto[0] < chosen_start):
                    chosen_start, chosen_end, chosen_mode, chosen_wire_tag = found_proto

                if m_fence is not None and (chosen_start is None or m_fence.start() < chosen_start):
                    prefix = strip_leaked_protocol_markup(
                        self.hold[: m_fence.start()], strip_unclosed_wire_tail=False
                    )
                    if prefix:
                        out_text.append(prefix)
                    out_text.append(self.hold[m_fence.start() : m_fence.end()])
                    self.hold = self.hold[m_fence.end() :]
                    self.in_code_fence = True
                    continue
                if chosen_start is None:
                    keep_from = min(
                        find_hold_tail(self.hold, rescue_tool_calls=self.rescue_tool_calls),
                        _find_partial_fence_tail(self.hold),
                    )
                    if len(self.hold) - keep_from > self.max_hold:
                        keep_from = len(self.hold) - self.max_hold
                    if keep_from > 0:
                        seg = self.hold[:keep_from]
                        eat_eol_after = (
                            keep_from == len(self.hold)
                            and bool(_TRAILING_LINE_ORPHAN_PROTO_RE.search(seg))
                        )
                        safe = strip_leaked_protocol_markup(
                            seg, strip_unclosed_wire_tail=False
                        )
                        if safe:
                            out_text.append(safe)
                        self.hold = self.hold[keep_from:]
                        if eat_eol_after:
                            self._eat_post_strip_eol = True
                    break
                if chosen_start > 0:
                    safe_pre = strip_leaked_protocol_markup(
                        self.hold[:chosen_start], strip_unclosed_wire_tail=False
                    )
                    if safe_pre:
                        out_text.append(safe_pre)
                self.in_block = True
                self.mode = chosen_mode
                self.wire_tag = chosen_wire_tag
                self.body_start = chosen_end - chosen_start
                self.hold = self.hold[chosen_start:]
                continue

            if self.mode == "wire_block":
                gt_pos = _find_xml_tag_end(self.hold, self.body_start)
                if gt_pos == -1:
                    if len(self.hold) > self.max_block:
                        self.hold = ""
                        self.in_block = False
                        self.wire_tag = ""
                    break
                if gt_pos > self.body_start and self.hold[gt_pos - 1] == "/":
                    self._finish_stripped_block_tail(gt_pos + 1)
                    continue
                close_rx = _WIRE_CLOSE_RE_MAP.get(self.wire_tag)
                m_wire_close = (
                    close_rx.search(self.hold, gt_pos + 1)
                    if close_rx is not None
                    else re.search(rf"</{re.escape(self.wire_tag)}\s*>", self.hold[gt_pos + 1 :], re.IGNORECASE)
                )
                if m_wire_close is None:
                    if len(self.hold) > self.max_block:
                        self.hold = ""
                        self.in_block = False
                        self.wire_tag = ""
                    break
                ce_raw = m_wire_close.end() if close_rx is not None else (gt_pos + 1 + m_wire_close.end())
                self._finish_stripped_block_tail(ce_raw)
                continue

            if self.mode == "wire_line":
                nl_pos = self.hold.find("\n", self.body_start)
                if nl_pos == -1:
                    if len(self.hold) > self.max_block:
                        self.hold = ""
                        self.in_block = False
                        self.wire_tag = ""
                    break
                self.hold = self.hold[nl_pos + 1 :]
                self.in_block = False
                self.wire_tag = ""
                continue

            if self.mode == "ifm_think":
                closer = find_block_closer(self.hold, self.mode, pos=self.body_start)
                if closer is None:
                    if len(self.hold) > self.max_block:
                        out_text.append(
                            strip_leaked_protocol_markup(
                                self.hold[self.body_start :], strip_unclosed_wire_tail=False
                            )
                        )
                        self.hold = ""
                        self.in_block = False
                        self.wire_tag = ""
                    break
                _, ce = closer
                self._finish_stripped_block_tail(ce)
                continue

            closer = find_block_closer(self.hold, self.mode, pos=self.body_start)
            if closer is None:
                if len(self.hold) > self.max_block:
                    out_text.append(self.hold)
                    self.hold = ""
                    self.in_block = False
                break
            cs, ce = closer
            body = self.hold[self.body_start : ce] if self.mode in ("direct_xml", "glm_pipe_fn", "name_eq_args", "bare_fn_json") else self.hold[self.body_start : cs]
            calls = parse_streamed_tool_block(body, self.mode, base_index=self.call_seq)
            if calls:
                self.call_seq += len(calls)
                out_calls.extend(calls)
                print(
                    f"[StreamToolRescue] extracted {len(calls)} tool_call(s) from streaming text",
                    flush=True,
                )
            elif self.mode == "tool_call" and not body.strip() and _ORPHAN_NONCE_TOOL_CALL_RE.search(self.hold[:ce]):
                pass  # Drop empty nonce-suffixed `<tool_call_HEX>\n\n</tool_call_HEX>` wrappers silently.
            else:
                out_text.append(self.hold[:ce])
            self.hold = self.hold[ce:]
            self.in_block = False
            continue

        return "".join(out_text), out_calls

    def flush_eof(self) -> Tuple[str, List[Dict[str, Any]]]:
        self._eat_post_strip_eol = False
        if not self.hold:
            self.in_block = False
            self.wire_tag = ""
            self.in_code_fence = False
            return "", []
        pending = self.hold
        self.hold = ""
        if self.in_code_fence:
            m_close = _FENCE_LINE_CLOSE_EOF_RE.search(pending)
            self.in_code_fence = False
            if m_close is not None:
                fenced = pending[: m_close.end()]
                rest = pending[m_close.end() :]
                if rest:
                    t1, c1 = self.push(rest)
                    t2, c2 = self.flush_eof()
                    return fenced + t1 + t2, c1 + c2
                return fenced, []
            return pending, []
        was_in_block = self.in_block
        prev_mode = self.mode
        prev_body_start = self.body_start
        self.in_block = False
        self.mode = ""
        self.wire_tag = ""
        if was_in_block and prev_mode in ("wire_block", "wire_line"):
            return "", []
        if was_in_block and prev_mode == "ifm_think":
            return strip_leaked_protocol_markup(pending[prev_body_start:]), []
        if was_in_block and self.rescue_tool_calls and prev_mode in ("dsml_calls", "dsml_invoke"):
            eof_calls = parse_streamed_tool_block(
                pending[prev_body_start:], prev_mode, base_index=self.call_seq
            )
            if eof_calls:
                self.call_seq += len(eof_calls)
            return "", eof_calls
        if was_in_block and self.rescue_tool_calls and prev_mode in (
            "tool_use",
            "tool_call",
            "name_eq_args",
            "glm_pipe_fn",
            "bare_fn_json",
            "direct_xml",
        ):
            eof_src = (
                pending
                if prev_mode in ("direct_xml", "glm_pipe_fn", "name_eq_args", "bare_fn_json")
                else pending[prev_body_start:]
            )
            eof_calls = parse_streamed_tool_block(
                eof_src, prev_mode, base_index=self.call_seq
            )
            if eof_calls:
                self.call_seq += len(eof_calls)
                return "", eof_calls
        return strip_leaked_protocol_markup(pending), []


def normalize_glm_tool_calls(openai_json: Dict[str, Any], model: str = "") -> Tuple[Dict[str, Any], bool]:
    """Post-process an OpenAI-format response to extract inline <tool_call> blocks
    and sanitize leaked IFM think/orphan tags and internal Studio wire-protocol blocks.

    If the assistant's content contains <tool_call>...</tool_call> XML blocks,
    parse them into structured tool_calls and strip the blocks from content.
    This rescues parallel tool calls that GLM emits as text instead of structured output.

    Returns:
        A tuple of (normalized_json, changed). ``changed`` is True only when the
        response was actually modified. Fail-open: any exception returns
        ``(original_json, False)``.
    """
    try:
        choices = openai_json.get("choices")
        if not isinstance(choices, list) or not choices:
            return openai_json, False

        modified = False
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue

            for r_key in ("reasoning_content", "reasoning"):
                r_val = message.get(r_key)
                if isinstance(r_val, str) and r_val:
                    r_sanitized = strip_leaked_protocol_markup(r_val)
                    if r_sanitized != r_val:
                        message[r_key] = r_sanitized
                        modified = True

            content = message.get("content")
            if not isinstance(content, str) or not content:
                continue

            # Skip inline tool extraction if structured tool_calls already exist,
            # but STILL sanitize leaked `</ifm|think>` or `<wire_*>` protocol tags.
            existing_tc = message.get("tool_calls")
            if isinstance(existing_tc, list) and existing_tc:
                sanitized_existing = strip_leaked_protocol_markup(content)
                if sanitized_existing != content:
                    message["content"] = sanitized_existing if sanitized_existing.strip() else None
                    modified = True
                continue

            # Mask closed markdown code fences so tutorial `<tool_call>` / `<ifm|tool_call>`
            # examples inside ```...``` blocks are never executed as real tool calls, while
            # unmasking inside parsed tool blocks so DeepSeek inner ```json``` fences and
            # `write_file` markdown content survive byte-for-byte.
            masked_content, fence_tokens = _mask_fenced_code_blocks(content)

            # Kimi K2/K3/K3.1 check MUST run before `_GLM_UNICODE_TC_RE` because Kimi's
            # inner `<|tool_call_begin|>...<|tool_call_end|>` shares the outer token shape
            # of `_GLM_UNICODE_TC_RE` while carrying `functions.NAME:0<|tool_call_argument_begin|>{...}`.
            if "tool_call_argument_begin" in masked_content.lower() or "tool_calls_section" in masked_content.lower():
                cleaned_kimi_early, kimi_calls_early = _extract_kimi_tool_calls(content)
                if kimi_calls_early:
                    cleaned_kimi_early = strip_leaked_protocol_markup(cleaned_kimi_early)
                    message["tool_calls"] = kimi_calls_early
                    message["content"] = cleaned_kimi_early if cleaned_kimi_early.strip() else None
                    modified = True
                    print(
                        f"[GLM-Normalize] Extracted {len(kimi_calls_early)} Kimi tool_call(s) from "
                        f"content for {model}",
                        flush=True,
                    )
                    continue

            # Find all <tool_call> blocks (try standard then unicode-delimiter)
            blocks = _TOOL_CALL_RE.findall(masked_content)
            unicode_path = False
            if not blocks:
                blocks = _GLM_UNICODE_TC_RE.findall(masked_content)
                unicode_path = True

            # 5th dialect: ChatML <tool_use><invoke ...>...</invoke></tool_use>.
            if not blocks:
                blocks = _TOOL_USE_INVOKE_RE.findall(masked_content)

            if not blocks:
                # 6th dialect: K2-Horizon IFM (<ifm|tool_calls> / stripped-opener)
                cleaned_ifm, ifm_calls = _extract_ifm_tool_calls(content)
                if ifm_calls:
                    cleaned_ifm = strip_leaked_protocol_markup(cleaned_ifm)
                    message["tool_calls"] = ifm_calls
                    message["content"] = cleaned_ifm if cleaned_ifm.strip() else None
                    modified = True
                    print(
                        f"[GLM-Normalize] Extracted {len(ifm_calls)} IFM tool_call(s) from "
                        f"content for {model}",
                        flush=True,
                    )
                    continue
                # 7th dialect: DeepSeek DSML (`<｜DSML｜calls>`, `<\u200b｜DSML｜ calls>`, etc.)
                cleaned_dsml, dsml_calls = _extract_dsml_tool_calls(content)
                if dsml_calls:
                    cleaned_dsml = strip_leaked_protocol_markup(cleaned_dsml)
                    message["tool_calls"] = dsml_calls
                    message["content"] = cleaned_dsml if cleaned_dsml.strip() else None
                    modified = True
                    print(
                        f"[GLM-Normalize] Extracted {len(dsml_calls)} DSML tool_call(s) from "
                        f"content for {model}",
                        flush=True,
                    )
                    continue
                # 8th dialect: Kimi K2/K3 native (<|tool_calls_section_begin|><|tool_call_begin|>...)
                cleaned_kimi, kimi_calls = _extract_kimi_tool_calls(content)
                if kimi_calls:
                    cleaned_kimi = strip_leaked_protocol_markup(cleaned_kimi)
                    message["tool_calls"] = kimi_calls
                    message["content"] = cleaned_kimi if cleaned_kimi.strip() else None
                    modified = True
                    print(
                        f"[GLM-Normalize] Extracted {len(kimi_calls)} Kimi tool_call(s) from "
                        f"content for {model}",
                        flush=True,
                    )
                    continue
                # 9th dialect: Qwen3/Qwen4 standalone <function=NAME><parameter=K>V</parameter></function>
                cleaned_qwen_fn, qwen_fn_calls = _extract_qwen_standalone_tool_calls(content)
                if qwen_fn_calls:
                    cleaned_qwen_fn = strip_leaked_protocol_markup(cleaned_qwen_fn)
                    message["tool_calls"] = qwen_fn_calls
                    message["content"] = cleaned_qwen_fn if cleaned_qwen_fn.strip() else None
                    modified = True
                    print(
                        f"[GLM-Normalize] Extracted {len(qwen_fn_calls)} Qwen standalone tool_call(s) from "
                        f"content for {model}",
                        flush=True,
                    )
                    continue
                # 10th dialect: GLM-5.3/5.4 direct XML-attribute tool tags + pipe/eq chimeras
                cleaned_dxml, dxml_calls = _extract_direct_xml_and_chimera_tool_calls(content)
                if dxml_calls:
                    cleaned_dxml = strip_leaked_protocol_markup(cleaned_dxml)
                    message["tool_calls"] = dxml_calls
                    message["content"] = cleaned_dxml if cleaned_dxml.strip() else None
                    modified = True
                    print(
                        f"[GLM-Normalize] Extracted {len(dxml_calls)} direct-XML/chimera tool_call(s) from "
                        f"content for {model}",
                        flush=True,
                    )
                    continue
                sanitized_only = strip_leaked_protocol_markup(content)
                if sanitized_only != content:
                    message["content"] = sanitized_only if sanitized_only.strip() else None
                    modified = True
                continue

            parsed_calls: List[Dict[str, Any]] = []
            for block in blocks:
                unmasked_block = _unmask_fenced_code_blocks(block, fence_tokens)
                if unicode_path:
                    parsed_calls.extend(_parse_unicode_tool_call_block(unmasked_block))
                else:
                    parsed_calls.extend(_parse_tool_call_block_multi(unmasked_block))
            if len(parsed_calls) >= 2:
                for idx_c, tc_item in enumerate(parsed_calls):
                    fn_obj = tc_item.get("function") if isinstance(tc_item, dict) else None
                    if isinstance(fn_obj, dict):
                        tc_item["id"] = _make_tool_call_id(
                            idx_c,
                            str(fn_obj.get("name") or ""),
                            str(fn_obj.get("arguments") or "{}"),
                        )

            if not parsed_calls:
                sanitized_fallback = strip_leaked_protocol_markup(content)
                if sanitized_fallback != content:
                    message["content"] = sanitized_fallback if sanitized_fallback.strip() else None
                    modified = True
                continue

            # Strip the tool_call blocks from content (preserving fenced examples)
            cleaned_content = _TOOL_CALL_RE.sub("", masked_content)
            cleaned_content = _GLM_UNICODE_TC_RE.sub("", cleaned_content)
            cleaned_content = _TOOL_USE_INVOKE_RE.sub("", cleaned_content)
            cleaned_content = _unmask_fenced_code_blocks(cleaned_content, fence_tokens)
            cleaned_content = strip_leaked_protocol_markup(cleaned_content)
            cleaned_content = re.sub(r"\n{3,}", "\n\n", cleaned_content).strip()

            message["tool_calls"] = parsed_calls
            message["content"] = cleaned_content if cleaned_content else None
            modified = True

            print(
                f"[GLM-Normalize] Extracted {len(parsed_calls)} tool_call(s) from "
                f"content for {model}",
                flush=True,
            )

        if modified:
            # Ensure finish_reason reflects tool calls
            for choice in choices:
                if isinstance(choice, dict) and choice.get("finish_reason") == "stop":
                    msg = choice.get("message", {})
                    if isinstance(msg, dict) and msg.get("tool_calls"):
                        choice["finish_reason"] = "tool_calls"

        return openai_json, modified
    except Exception as e:
        print(f"[GLM-Normalize] Failed (fail-open): {e}", flush=True)
        return openai_json, False


# ── GLM Language Forcing ──────────────────────────────────────────────────────

# Vietnamese diacritic characters (à-ỹ, ă, â, ê, ô, ơ, ư, đ)
_VI_CHARS = set("ăâêôơưđÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúýĂăÂâÊêÔôƠơƯưĐđăăăăă")
# Vietnamese tone + letter combinations that are unmistakably Vietnamese
_VI_PATTERN = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)
# CJK Unified Ideographs (Chinese/Japanese shared)
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
# Hiragana + Katakana (Japanese)
_JP_PATTERN = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
# Korean Hangul
_KR_PATTERN = re.compile(r"[\uac00-\ud7af]")


def detect_user_language(messages: List[Any]) -> str:
    """Detect the dominant non-English language from user messages.

    Returns one of: 'vietnamese', 'chinese', 'japanese', 'korean', 'english', 'unknown'.
    Scans up to the last 6 user messages for efficiency.
    """
    try:
        user_texts: List[str] = []
        for msg in reversed(messages or []):
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
            if role != "user":
                continue
            content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
            if isinstance(content, str):
                user_texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        t = part.get("text", "")
                    else:
                        t = getattr(part, "text", "")
                    if isinstance(t, str):
                        user_texts.append(t)
            if len(user_texts) >= 6:
                break

        if not user_texts:
            return "unknown"

        combined = " ".join(user_texts)

        vi_count = len(_VI_PATTERN.findall(combined))
        cjk_count = len(_CJK_PATTERN.findall(combined))
        jp_count = len(_JP_PATTERN.findall(combined))
        kr_count = len(_KR_PATTERN.findall(combined))

        # Japanese: needs kana to disambiguate from Chinese
        if jp_count >= 3 and jp_count >= kr_count:
            return "japanese"
        if kr_count >= 5:
            return "korean"
        if vi_count >= 3 and vi_count > cjk_count:
            return "vietnamese"
        if cjk_count >= 5 and jp_count < 3:
            return "chinese"

        return "english"
    except Exception:
        return "unknown"


_LANGUAGE_INSTRUCTIONS = {
    "vietnamese": "CRITICAL: Think and reason internally in Vietnamese. Respond in Vietnamese. Do NOT translate to English between steps — this wastes tokens and degrades quality.",
    "chinese": "CRITICAL: Think and reason internally in Chinese (中文). Respond in Chinese. Do NOT translate to English between steps.",
    "japanese": "CRITICAL: Think and reason internally in Japanese (日本語). Respond in Japanese. Do NOT translate to English between steps.",
    "korean": "CRITICAL: Think and reason internally in Korean (한국어). Respond in Korean. Do NOT translate to English between steps.",
}

_LANGUAGE_MARKER = "[BSL GLM Language Forcing]"


def is_glm_model(model_id: str) -> bool:
    """Check if the model is a GLM variant that benefits from language forcing."""
    return bool(re.search(r"glm", model_id or "", re.IGNORECASE))


_GLM_LANG_MAX_MID_SESSION_TOKENS = 16_000


def _estimate_glm_prompt_tokens(messages: List[Any]) -> int:
    total_chars = 0
    for msg in messages or []:
        content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                t = part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                if isinstance(t, str):
                    total_chars += len(t)
    return total_chars // 4


def _first_user_language(messages: List[Any]) -> str:
    """Detect language from ONLY the initial user turn (cache-prefix invariant)."""
    for msg in messages or []:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
        if role == "user":
            return detect_user_language([msg])
    return "unknown"


def inject_glm_language_forcing(
    messages: List[Any],
    model_id: str,
    *,
    max_context_tokens: int = _GLM_LANG_MAX_MID_SESSION_TOKENS,
) -> List[Any]:
    """Inject a language-matching instruction for GLM models without mid-session prefix oscillation.

    GLM models default to English internal reasoning even on non-English tasks,
    wasting tokens on translation overhead. This forces GLM to think in the
    user's detected language while protecting KV-cache prefix stability:
      1. When Turn 1 already uses the detected non-English language, insert into
         the static system prefix (identical from Turn 1..N -> 100% cache-stable).
      2. When a session flips from English -> non-English mid-session:
         - Skip completely when estimated tokens >= max_context_tokens (default 16k)
           so warm KV caches are never busted.
         - Below max_context_tokens, attach as a non-hoisted tail user note instead
           of inserting a new role="system" message.

    Returns a new list; does not mutate the original.
    """
    try:
        if not is_glm_model(model_id):
            return list(messages or [])

        lang = detect_user_language(messages)
        instruction = _LANGUAGE_INSTRUCTIONS.get(lang)
        if not instruction:
            return list(messages or [])

        # Check for existing marker (duplicate-safe)
        for msg in (messages or []):
            content = getattr(msg, "content", None) or (msg.get("content") if isinstance(msg, dict) else None)
            if isinstance(content, str) and _LANGUAGE_MARKER in content:
                return list(messages or [])
            elif isinstance(content, list):
                for part in content:
                    t = part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                    if isinstance(t, str) and _LANGUAGE_MARKER in t:
                        return list(messages or [])

        from app.models import Message

        full_instruction = f"{_LANGUAGE_MARKER} {instruction}"
        new_messages = list(messages or [])
        turn1_lang = _first_user_language(new_messages)

        # Mid-session language flip: NEVER mutate system prefix (prevents KV-cache bust).
        if turn1_lang != lang:
            if _estimate_glm_prompt_tokens(new_messages) >= max_context_tokens:
                return new_messages
            if new_messages:
                last = new_messages[-1]
                last_role = getattr(last, "role", None) or (last.get("role") if isinstance(last, dict) else None)
                if last_role == "user":
                    if isinstance(last, dict):
                        cloned = dict(last)
                        lc = cloned.get("content")
                        if isinstance(lc, str):
                            cloned["content"] = f"{lc}\n\n{full_instruction}" if lc else full_instruction
                            new_messages[-1] = cloned
                            return new_messages
                        if isinstance(lc, list):
                            cloned["content"] = list(lc) + [{"type": "text", "text": full_instruction}]
                            new_messages[-1] = cloned
                            return new_messages
                    else:
                        cloned = last.model_copy(deep=True) if hasattr(last, "model_copy") else last.copy(deep=True)
                        if isinstance(cloned.content, str):
                            cloned.content = f"{cloned.content}\n\n{full_instruction}" if cloned.content else full_instruction
                            new_messages[-1] = cloned
                            return new_messages
                        if isinstance(cloned.content, list):
                            cloned.content = list(cloned.content) + [{"type": "text", "text": full_instruction}]
                            new_messages[-1] = cloned
                            return new_messages
            new_messages.append(Message(role="user", content=full_instruction))
            return new_messages

        # Turn-1 established language: safe to place in static system prefix.
        injection = Message(role="system", content=full_instruction)
        system_idx = -1
        for idx, msg in enumerate(new_messages):
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
            if role == "system":
                system_idx = idx
                break

        if system_idx >= 0:
            new_messages.insert(system_idx + 1, injection)
        else:
            new_messages.insert(0, injection)

        print(f"[GLM-LangForce] Injected '{lang}' forcing for {model_id}", flush=True)
        return new_messages
    except Exception as e:
        print(f"[GLM-LangForce] Failed (fail-open): {e}", flush=True)
        return list(messages or [])
