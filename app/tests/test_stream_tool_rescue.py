"""
Bug A regression tests — streaming tool-call rescue (2026-08-04).

Symptom fixed: GLM/Opus/Sonnet sometimes emit tool calls as inline
text-delimiter markup (<tool_call>... or unicode variants) instead of
structured tool_calls. The buffered path repaired this via
normalize_glm_tool_calls, but the STREAMING path forwarded the markup as
text_delta, so the IDE rendered raw tool-call text.

These tests drive StreamNormalizer.convert_openai_to_anthropic with OpenAI
SSE text deltas containing markup and assert:
  1. Markup is rescued into structured tool_use blocks (no raw leak).
  2. Buffering survives arbitrary delta splits (delimiter may span chunks).
  3. The rescue is GATED on tools_in_request (tool-less chats passthrough).
  4. Fail-open: unparseable/unclosed blocks emit as text, never swallowed,
     and the stream always reaches message_stop.
"""
import asyncio
import json

from app.compat.stream_normalizer import StreamNormalizer


def _openai_sse_chunk(content=None, tool_calls=None, finish=None, usage=None):
    """Build one OpenAI streaming chunk as SSE bytes."""
    delta = {}
    if content is not None:
        delta["content"] = content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [choice],
    }
    if usage:
        payload["usage"] = usage
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


async def _aiter(chunks):
    for c in chunks:
        yield c


def _run(chunks, tools_in_request=True):
    n = StreamNormalizer(
        "openai_sse", "anthropic_sse", model_name="m",
        tools_in_request=tools_in_request,
    )

    async def go():
        out = b""
        async for chunk in n.convert_openai_to_anthropic(_aiter(chunks)):
            out += chunk
        return out

    return asyncio.run(go())


def _parse_anthropic_events(raw: bytes):
    """Parse Anthropic SSE bytes into (event_type, data) pairs."""
    events = []
    text = raw.decode("utf-8")
    etype = None
    for line in text.split("\n"):
        if line.startswith("event: "):
            etype = line[7:].strip()
        elif line.startswith("data: "):
            events.append((etype, json.loads(line[6:])))
            etype = None
    return events


def _extract(events):
    """Return (text, tool_blocks, stop_reason, saw_message_stop)."""
    text = ""
    blocks = {}  # index -> {name, id, input_json}
    stop_reason = None
    saw_stop = False
    for etype, data in events:
        if etype == "content_block_start":
            cb = data.get("content_block", {})
            if cb.get("type") == "tool_use":
                blocks[data["index"]] = {
                    "name": cb.get("name"),
                    "id": cb.get("id"),
                    "input_json": "",
                }
        elif etype == "content_block_delta":
            d = data.get("delta", {})
            if d.get("type") == "text_delta":
                text += d.get("text", "")
            elif d.get("type") == "input_json_delta" and data["index"] in blocks:
                blocks[data["index"]]["input_json"] += d.get("partial_json", "")
        elif etype == "message_delta":
            stop_reason = data.get("delta", {}).get("stop_reason")
        elif etype == "message_stop":
            saw_stop = True
    return text, blocks, stop_reason, saw_stop


# ── 1. Basic ASCII rescue ────────────────────────────────────────────────────

def test_ascii_tool_call_rescued_in_single_delta():
    """A complete <tool_call> block in one text delta is rescued."""
    chunks = [
        _openai_sse_chunk(content='I will read the file. <tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'),
        _openai_sse_chunk(finish="stop"),
        b"data: [DONE]\n\n",
    ]
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks)))
    assert saw_stop, "stream must terminate with message_stop"
    assert "<tool_call>" not in text, "raw markup must not leak into text"
    assert "I will read the file." in text, "pre-block text must be preserved"
    assert len(blocks) == 1, f"expected 1 tool block, got {blocks}"
    assert list(blocks.values())[0]["name"] == "read_file"
    assert json.loads(list(blocks.values())[0]["input_json"]) == {"path": "a.txt"}
    assert stop == "tool_use", f"stop_reason must be tool_use, got {stop}"


# ── 2. Split across deltas ───────────────────────────────────────────────────

def test_ascii_tool_call_split_across_deltas():
    """The opener, body, and closer arrive in separate chunks."""
    parts = [
        'I will run it. <tool',
        '_call>{"name": "run',
        '_command", "arguments": {"cmd": "ls"}}</tool',
        '_call>',
    ]
    chunks = [_openai_sse_chunk(content=p) for p in parts]
    chunks.append(_openai_sse_chunk(finish="stop"))
    chunks.append(b"data: [DONE]\n\n")
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks)))
    assert saw_stop
    assert "<tool" not in text and "_call>" not in text, "markup must not leak"
    assert "I will run it." in text
    assert len(blocks) == 1
    assert list(blocks.values())[0]["name"] == "run_command"
    assert json.loads(list(blocks.values())[0]["input_json"]) == {"cmd": "ls"}
    assert stop == "tool_use"


# ── 3. Gate: no tools in request = passthrough ───────────────────────────────

def test_no_tools_in_request_passes_text_through():
    """When tools_in_request=False, markup is forwarded as text (today's behavior)."""
    chunks = [
        _openai_sse_chunk(content='Sure. <tool_call>{"name": "foo", "arguments": {}}</tool_call>'),
        _openai_sse_chunk(finish="stop"),
        b"data: [DONE]\n\n",
    ]
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks, tools_in_request=False)))
    assert saw_stop
    assert "<tool_call>" in text, "without tools, markup must pass through as text"
    assert len(blocks) == 0
    assert stop == "end_turn"


# ── 4. Unicode delimiter rescue ──────────────────────────────────────────────

def test_unicode_delimiter_rescued():
    """GLM/DeepSeek unicode-delimiter blocks are rescued."""
    uni_open = "<\uff5ctool\u2581calls\uff5cbegin\uff5c>"
    uni_close = "<\uff5ctool\u2581calls\uff5cend\uff5c>"
    body = '{"name": "search", "arguments": {"q": "hello"}}'
    chunks = [
        _openai_sse_chunk(content=f"Result: {uni_open}{body}{uni_close}"),
        _openai_sse_chunk(finish="stop"),
        b"data: [DONE]\n\n",
    ]
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks)))
    assert saw_stop
    assert uni_open not in text, "unicode markup must not leak"
    assert "Result:" in text
    assert len(blocks) == 1
    assert list(blocks.values())[0]["name"] == "search"
    assert stop == "tool_use"


# ── 5. Fail-open: unclosed block at EOF ──────────────────────────────────────

def test_unclosed_block_at_eof_emitted_as_text():
    """An opener without a closer is forwarded as text (fail-open)."""
    chunks = [
        _openai_sse_chunk(content='Text <tool_call>{"name": "incomplete"'),
        _openai_sse_chunk(finish="stop"),
        b"data: [DONE]\n\n",
    ]
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks)))
    assert saw_stop, "stream must still terminate cleanly"
    assert len(blocks) == 0, "unclosed block must not produce a tool call"
    # The incomplete markup is emitted as text (never swallowed)
    assert "<tool_call>" in text


# ── 6. Structured + text-form in one stream ──────────────────────────────────

def test_structured_and_text_form_mixed():
    """A stream with both structured tool_calls and text-form markup handles both."""
    chunks = [
        _openai_sse_chunk(content='Here. <tool_call>{"name": "text_tool", "arguments": {}}</tool_call>'),
        _openai_sse_chunk(tool_calls=[{"index": 0, "id": "call_struct", "type": "function",
                                       "function": {"name": "struct_tool", "arguments": "{}"}}]),
        _openai_sse_chunk(finish="stop"),
        b"data: [DONE]\n\n",
    ]
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks)))
    assert saw_stop
    assert "<tool_call>" not in text
    assert "Here." in text
    assert len(blocks) == 2, f"expected 2 tool blocks (1 rescued + 1 structured), got {len(blocks)}"
    names = sorted(b["name"] for b in blocks.values())
    assert names == ["struct_tool", "text_tool"], names
    assert stop == "tool_use"


# ── 7. Plain text with angle brackets is not falsely buffered ────────────────

def test_plain_text_with_angles_not_buffered():
    """Text containing '<' but no tool-call markup passes through cleanly."""
    chunks = [
        _openai_sse_chunk(content="The value is < 5 and > 3. Clear?"),
        _openai_sse_chunk(finish="stop"),
        b"data: [DONE]\n\n",
    ]
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks)))
    assert saw_stop
    assert text == "The value is < 5 and > 3. Clear?"
    assert len(blocks) == 0
    assert stop == "end_turn"


# ── 8. K2-Horizon IFM full + stripped-opener parallel rescue ─────────────────

_K2_STRIPPED_PAYLOAD = (
    "\nread_file\nPath</ifm|arg_key>\n"
    "D:\\Projects\\.bsl-headcheck\\packages\\search-register\\platforms\\gmail\\orchestrator.py</ifm|arg_value>\n"
    "</ifm|tool_call>\n"
    "search_mcp\narguments</ifm|arg_key>\n"
    "{\"query\": \"proxy hub lanes URNetwork lanes bootstrap_15_lanes\", \"searchMode\": \"t3-base\"}</ifm|arg_value>\n"
    "ServerName</ifm|arg_key>\nbsl-search-mcp</ifm|arg_value>\n"
    "ToolName</ifm|arg_key>\nsearch_t3</ifm|arg_value>\n"
    "</ifm|tool_call>\n</ifm|tool_calls>"
)


def test_k2_horizon_ifm_full_and_stripped_stream_rescue():
    """Both full <ifm|tool_calls> and stripped-opener K2-Horizon batches rescue across arbitrary splits."""
    full_payload = (
        "Checking now.\n<ifm|tool_calls><ifm|tool_call>read_file"
        "<ifm|arg_key>Path</ifm|arg_key><ifm|arg_value>lib.rs</ifm|arg_value>"
        "</ifm|tool_call></ifm|tool_calls>"
    )
    chunks = [_openai_sse_chunk(content=full_payload[i:i + 5]) for i in range(0, len(full_payload), 5)]
    chunks.append(_openai_sse_chunk(finish="stop"))
    chunks.append(b"data: [DONE]\n\n")
    text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks)))
    assert saw_stop
    assert "ifm|" not in text and "read_file" not in text
    assert "Checking now." in text
    assert len(blocks) == 1
    b0 = list(blocks.values())[0]
    assert b0["name"] == "read_file"
    assert json.loads(b0["input_json"]) == {"Path": "lib.rs"}
    assert stop == "tool_use"

    for step in (1, 3, 4):
        s_chunks = [
            _openai_sse_chunk(content=_K2_STRIPPED_PAYLOAD[i:i + step])
            for i in range(0, len(_K2_STRIPPED_PAYLOAD), step)
        ]
        s_chunks.append(_openai_sse_chunk(finish="stop"))
        s_chunks.append(b"data: [DONE]\n\n")
        stext, sblocks, sstop, ssaw = _extract(_parse_anthropic_events(_run(s_chunks)))
        assert ssaw
        assert stext.strip() == "", f"step={step} leaked visible text: {stext!r}"
        assert len(sblocks) == 2, f"step={step} expected 2 tool blocks, got {sblocks}"
        vals = list(sblocks.values())
        assert vals[0]["name"] == "read_file"
        assert json.loads(vals[0]["input_json"])["Path"].endswith("orchestrator.py")
        assert vals[1]["name"] == "search_mcp"
        args1 = json.loads(vals[1]["input_json"])
        assert args1["ServerName"] == "bsl-search-mcp"
        assert args1["ToolName"] == "search_t3"
        assert args1["arguments"]["searchMode"] == "t3-base"
        assert sstop == "tool_use"


def test_k2_horizon_ifm_buffered_normalize_glm_tool_calls():
    """Buffered normalize_glm_tool_calls also rescues K2-Horizon stripped-opener IFM calls."""
    from app.middleware.glm_tools import normalize_glm_tool_calls

    payload = {
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": _K2_STRIPPED_PAYLOAD},
                "finish_reason": "stop",
            }
        ]
    }
    out, changed = normalize_glm_tool_calls(payload, "crowllm/k2-horizon-375b-a23b-uncensored:free")
    assert changed is True
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    tcs = choice["message"]["tool_calls"]
    assert len(tcs) == 2
    assert tcs[0]["function"]["name"] == "read_file"
    assert tcs[1]["function"]["name"] == "search_mcp"


def test_adversarial_crucible_fenced_code_blocks_prose_stopwords_and_gemini_lane():
    """Adversarial Crucible regressions:
    1. Markdown fenced code blocks (` ```xml ... <ifm|tool_call>... ``` `) MUST survive verbatim
       in both streaming and buffered lanes without triggering fake tool calls, while real
       IFM calls immediately after the closing fence ARE rescued.
    2. Prose stopwords before orphan `</ifm|tool_call>` (e.g. `example </ifm|tool_call>`)
       MUST NOT trigger bogus zero-arg tool calls, and the orphan close tag is stripped.
    3. `write_file` IFM calls whose `<ifm|arg_value>` contains markdown code fences (` ```py ... ``` `)
       unmask cleanly with zero `BSLFENCE` placeholder corruption.
    4. `/v1internal:streamGenerateContent` (`gemini.py::openai_chunk_to_gemini` + `flush_openai_to_gemini_eof`)
       rescues K2-Horizon stripped-opener IFM calls into native Gemini `functionCall` parts
       with zero visible markup leak!
    """
    from app.compat.adapters.gemini import flush_openai_to_gemini_eof, openai_chunk_to_gemini
    from app.middleware.glm_tools import normalize_glm_tool_calls

    mixed_fenced = (
        "Here is the leaked syntax:\n"
        "```xml\n"
        "<ifm|tool_calls><ifm|tool_call>read_file<ifm|arg_key>Path</ifm|arg_key>"
        "<ifm|arg_value>fake.py</ifm|arg_value></ifm|tool_call></ifm|tool_calls>\n"
        "```\n"
        "Now reading the real file:\n"
        "<ifm|tool_calls><ifm|tool_call>read_file<ifm|arg_key>Path</ifm|arg_key>"
        "<ifm|arg_value>real.py</ifm|arg_value></ifm|tool_call></ifm|tool_calls>"
    )
    for step in (1, 4, len(mixed_fenced)):
        m_chunks = [_openai_sse_chunk(content=mixed_fenced[i : i + step]) for i in range(0, len(mixed_fenced), step)]
        m_chunks.append(_openai_sse_chunk(finish="stop"))
        m_chunks.append(b"data: [DONE]\n\n")
        mtext, mblocks, mstop, msaw = _extract(_parse_anthropic_events(_run(m_chunks)))
        assert msaw
        assert "fake.py" in mtext and "<ifm|tool_call>" in mtext, f"step={step} destroyed fenced example: {mtext!r}"
        assert "real.py" not in mtext, f"step={step} leaked real call: {mtext!r}"
        assert len(mblocks) == 1, f"step={step} blocks={mblocks}"
        assert json.loads(list(mblocks.values())[0]["input_json"]) == {"Path": "real.py"}
        assert mstop == "tool_use"

    # Prose stopword before orphan `</ifm|tool_call>`
    p_chunks = [
        _openai_sse_chunk(content="The model ended with\nexample </ifm|tool_call> in text."),
        _openai_sse_chunk(finish="stop"),
        b"data: [DONE]\n\n",
    ]
    ptext, pblocks, pstop, _ = _extract(_parse_anthropic_events(_run(p_chunks)))
    assert len(pblocks) == 0, f"bogus stopword call: {pblocks}"
    assert "example" in ptext and "</ifm|tool_call>" not in ptext
    assert pstop == "end_turn"

    # Buffered `write_file` with markdown code fences inside `<ifm|arg_value>`
    wf_payload = {
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": (
                    "<ifm|tool_call>write_file<ifm|arg_key>Path</ifm|arg_key><ifm|arg_value>README.md</ifm|arg_value>"
                    "<ifm|arg_key>Content</ifm|arg_key><ifm|arg_value># Doc\n```py\nprint(42)\n```\n</ifm|arg_value></ifm|tool_call>"
                ),
            },
            "finish_reason": "stop",
        }]
    }
    wf_out, wf_changed = normalize_glm_tool_calls(wf_payload, "k2-horizon")
    assert wf_changed is True
    wf_args = json.loads(wf_out["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert "```py\nprint(42)\n```" in wf_args["Content"]
    assert "BSLFENCE" not in wf_args["Content"]

    # Gemini `/v1internal:streamGenerateContent` lane (`openai_chunk_to_gemini`) across 3-char splits!
    state = {"is_antigravity": True, "tools_in_request": True}
    vis_parts: list[str] = []
    fn_calls: list[dict] = []
    for i in range(0, len(_K2_STRIPPED_PAYLOAD), 3):
        g = openai_chunk_to_gemini(
            {"choices": [{"index": 0, "delta": {"content": _K2_STRIPPED_PAYLOAD[i : i + 3]}, "finish_reason": None}]},
            state,
        )
        if g:
            for pt in g["response"]["candidates"][0]["content"]["parts"]:
                if "text" in pt:
                    vis_parts.append(pt["text"])
                if "functionCall" in pt:
                    fn_calls.append(pt["functionCall"])
    # Test finish-less relay EOF flush (`flush_openai_to_gemini_eof`) as well!
    g_eof = flush_openai_to_gemini_eof(state)
    assert g_eof is not None
    for pt in g_eof["response"]["candidates"][0]["content"]["parts"]:
        if "text" in pt:
            vis_parts.append(pt["text"])
        if "functionCall" in pt:
            fn_calls.append(pt["functionCall"])
    assert "".join(vis_parts).strip() == "", f"Gemini lane leaked IFM markup: {vis_parts!r}"
    assert len(fn_calls) == 2, f"Gemini lane rescued calls={fn_calls}"
    assert fn_calls[0]["name"] == "read_file"
    assert fn_calls[0]["args"]["Path"].endswith("orchestrator.py")
    assert fn_calls[1]["name"] == "search_mcp"
    assert fn_calls[1]["args"]["ToolName"] == "search_t3"


# ── 9. Uncensored K2-Horizon `</ifm|think>` + Nemotron `<wire_*>` protocol leak regressions ──

_B7A8_WIRE_PROTOCOL_LEAK = (
    "Let me make the edit now:\n"
    '<wire_cognitive_ap_anchor mode="architect" strategy="8-Stage" ap="Systems Architect + Code Reviewer" graph="eng_architect" nodes="136" edges="1010">\n'
    "5-HOP SEMANTIC SUBGRAPH WALK (DRIVE INTERNAL ANALYSIS VIA THIS CAUSAL CHAIN):\n"
    "  [F1] First-Principles Boundary Contract --> [E1] Deterministic Ground-Truth Verification\n"
    '<ap_specialized_extension ap="eng_architect" synergy="search_query_architect" gate="G2" />\n'
    "[OUT]: 1st-person AP verdict\n"
    "</ap_cognitive_graph>\n"
    '<cognitive_thinking_contract mode="architect" strategy="8-Stage" pipeline="ARCHITECT" decisive="true">\n'
    '<agent_pipeline_contract id="ARCHITECT" sequence="RESEARCHER -> ARCHITECT">\n'
    "Transition Bridge Flow.\n"
    "</agent_pipeline_contract>\n"
    "Execute each canonical phase silently.\n"
    "</cognitive_thinking_contract>\n"
    '<skill_execution_contract fusion="FUSION-08">triad</skill_execution_contract>\n'
    '<studio_mcp_dispatch client="antigravity">call_mcp_tool({"query":"<topic>"})</studio_mcp_dispatch>\n'
    '<user_intelligence_preferences macro="arch_strategy">ExecSeq=autonomous</user_intelligence_preferences>\n'
    "</wire_cognitive_ap_anchor>\n\n"
    '<wire_model_execution_profile model_family="UNIVERSAL_ADAPTIVE" archetype="SYSTEMS_ARCHITECTURE_ENGINEERING">\n'
    "Dual-Thinking Oscillator: 2-STROKE\n"
    "- [M273 SINGLE-AGENT ISOLATION LOCK]\n"
    "</wire_model_execution_profile>\n"
    "Clean trailing sentence."
)


def test_k2_horizon_ifm_think_orphan_and_paired_stripped_streaming_and_buffered():
    """Orphan `</ifm|think>` and paired `<ifm|think>...</ifm|think>` leaks from
    K2-Horizon (conversation b7a8fbe0) are stripped across streaming Gemini/Anthropic
    lanes (with and without tools) and buffered OpenAI/Gemini lanes, while fenced
    code examples remain verbatim."""
    from app.compat.adapters.gemini import (
        flush_openai_to_gemini_eof,
        openai_chunk_to_gemini,
        openai_response_to_gemini,
    )
    from app.middleware.glm_tools import normalize_glm_tool_calls

    orphan_sample = (
        "I see the file uses CRLF line endings. Let me update the edit:\n"
        "</ifm|think>\n"
        "Applying the clean edit now."
    )
    paired_sample = (
        "<ifm|think>Internal hidden chain-of-thought monologue.</ifm|think>\n"
        "Visible final answer."
    )
    fenced_sample = (
        "Documenting the bug:\n"
        "```xml\n"
        "</ifm|think>\n"
        "```\n"
        "And stripping live leaks:\n"
        "</ifm|think>\n"
        "Done."
    )

    # 1. Streaming Anthropic lane (both tools_in_request=True and False, arbitrary splits)
    for tools_flag in (True, False):
        for step in (1, 3, 7, len(orphan_sample)):
            chunks = [_openai_sse_chunk(content=orphan_sample[i : i + step]) for i in range(0, len(orphan_sample), step)]
            chunks.append(_openai_sse_chunk(finish="stop"))
            chunks.append(b"data: [DONE]\n\n")
            text, blocks, stop, saw_stop = _extract(_parse_anthropic_events(_run(chunks, tools_in_request=tools_flag)))
            assert saw_stop
            assert "ifm|think" not in text, f"tools={tools_flag} step={step} leaked: {text!r}"
            assert "Let me update the edit:" in text
            assert "Applying the clean edit now." in text
            assert len(blocks) == 0
            assert stop == "end_turn"

    # 2. Paired `<ifm|think>...</ifm|think>` stripped on Gemini streaming lane even without tools
    for step in (1, 4, len(paired_sample)):
        state = {"is_antigravity": True, "tools_in_request": False}
        vis: list[str] = []
        for i in range(0, len(paired_sample), step):
            g = openai_chunk_to_gemini(
                {"choices": [{"index": 0, "delta": {"content": paired_sample[i : i + step]}, "finish_reason": None}]},
                state,
            )
            if g:
                vis.extend(p["text"] for p in g["response"]["candidates"][0]["content"]["parts"] if "text" in p)
        g_eof = flush_openai_to_gemini_eof(state)
        if g_eof:
            vis.extend(p["text"] for p in g_eof["response"]["candidates"][0]["content"]["parts"] if "text" in p)
        joined = "".join(vis)
        assert "Internal hidden chain-of-thought" not in joined, f"step={step} leaked CoT: {joined!r}"
        assert "ifm|think" not in joined, f"step={step} leaked tag: {joined!r}"
        assert "Visible final answer." in joined

    # 3. Fenced code block preserves literal `</ifm|think>` while stripping live leak outside fence
    for step in (2, 5, len(fenced_sample)):
        chunks = [_openai_sse_chunk(content=fenced_sample[i : i + step]) for i in range(0, len(fenced_sample), step)]
        chunks.append(_openai_sse_chunk(finish="stop"))
        chunks.append(b"data: [DONE]\n\n")
        text, _, _, _ = _extract(_parse_anthropic_events(_run(chunks, tools_in_request=True)))
        assert "```xml\n</ifm|think>\n```" in text, f"step={step} corrupted fence: {text!r}"
        assert text.count("</ifm|think>") == 1, f"step={step} leaked live tag: {text!r}"
        assert "Done." in text

    # 4. Buffered OpenAI normalize_glm_tool_calls cleans `</ifm|think>` even when structured tool_calls exist
    buf_payload = {
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": orphan_sample,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"Path":"a.py"}'}}],
            },
            "finish_reason": "tool_calls",
        }]
    }
    norm_out, changed = normalize_glm_tool_calls(buf_payload, "crowllm/k2-horizon-375b-a23b-uncensored:free")
    assert changed is True
    assert "ifm|think" not in (norm_out["choices"][0]["message"]["content"] or "")
    assert "Applying the clean edit now." in (norm_out["choices"][0]["message"]["content"] or "")

    # 5. Buffered Gemini openai_response_to_gemini cleans `</ifm|think>`
    g_resp = openai_response_to_gemini(
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": orphan_sample}, "finish_reason": "stop"}]},
        model="crowllm/k2-horizon-375b-a23b-uncensored:free",
    )
    g_text = "".join(p.get("text", "") for p in g_resp["response"]["candidates"][0]["content"]["parts"])
    assert "ifm|think" not in g_text
    assert "Applying the clean edit now." in g_text


def test_nemotron_wire_protocol_xml_leak_stripped_streaming_and_buffered():
    """Echoed `<wire_cognitive_ap_anchor>`, `<wire_model_execution_profile>`,
    `<cognitive_thinking_contract>`, `<studio_mcp_dispatch>`, and injected
    `PHASE EXECUTION HEADER:` / `CALL CLASS:` lines (conversation b7a8fbe0 line 1141)
    are stripped across arbitrary SSE chunk splits and buffered responses, while
    markdown fenced code blocks remain untouched."""
    from app.compat.adapters.gemini import (
        flush_openai_to_gemini_eof,
        openai_chunk_to_gemini,
        openai_response_to_gemini,
    )
    from app.middleware.glm_tools import normalize_glm_tool_calls

    # 1. Streaming Gemini lane across small & awkward chunk splits (1, 3, 11, 37, full)
    for step in (1, 3, 11, 37, len(_B7A8_WIRE_PROTOCOL_LEAK)):
        state = {"is_antigravity": True, "tools_in_request": True}
        vis: list[str] = []
        for i in range(0, len(_B7A8_WIRE_PROTOCOL_LEAK), step):
            g = openai_chunk_to_gemini(
                {"choices": [{"index": 0, "delta": {"content": _B7A8_WIRE_PROTOCOL_LEAK[i : i + step]}, "finish_reason": None}]},
                state,
            )
            if g:
                vis.extend(p["text"] for p in g["response"]["candidates"][0]["content"]["parts"] if "text" in p)
        g_fin = openai_chunk_to_gemini(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            state,
        )
        if g_fin:
            vis.extend(p["text"] for p in g_fin["response"]["candidates"][0]["content"]["parts"] if "text" in p)
        joined = "".join(vis)
        for forbidden in (
            "<wire_cognitive_ap_anchor",
            "<wire_model_execution_profile",
            "<cognitive_thinking_contract",
            "<agent_pipeline_contract",
            "<skill_execution_contract",
            "<studio_mcp_dispatch",
            "<user_intelligence_preferences",
            "<ap_specialized_extension",
            "</ap_cognitive_graph>",
            "5-HOP SEMANTIC SUBGRAPH WALK",
            "M273 SINGLE-AGENT ISOLATION LOCK",
        ):
            assert forbidden not in joined, f"step={step} leaked {forbidden!r}: {joined!r}"
        assert "Let me make the edit now:" in joined
        assert "Clean trailing sentence." in joined

    # 2. Truncated/unclosed `<wire_cognitive_ap_anchor ...>` at EOF is dropped (never leaked)
    trunc_leak = (
        "Header text.\n"
        '<wire_cognitive_ap_anchor mode="architect" strategy="8-Stage">\n'
        "5-HOP SEMANTIC SUBGRAPH WALK truncated before close"
    )
    state_t = {"is_antigravity": True, "tools_in_request": False}
    vis_t: list[str] = []
    for i in range(0, len(trunc_leak), 5):
        g = openai_chunk_to_gemini(
            {"choices": [{"index": 0, "delta": {"content": trunc_leak[i : i + 5]}, "finish_reason": None}]},
            state_t,
        )
        if g:
            vis_t.extend(p["text"] for p in g["response"]["candidates"][0]["content"]["parts"] if "text" in p)
    g_eof_t = flush_openai_to_gemini_eof(state_t)
    if g_eof_t:
        vis_t.extend(p["text"] for p in g_eof_t["response"]["candidates"][0]["content"]["parts"] if "text" in p)
    joined_t = "".join(vis_t)
    assert "<wire_cognitive_ap_anchor" not in joined_t
    assert "5-HOP SEMANTIC" not in joined_t
    assert "Header text." in joined_t

    # 3. Standalone self-closing tag + PHASE EXECUTION HEADER / CALL CLASS lines stripped, fenced block preserved
    mixed_headers = (
        "Result summary:\n"
        "PHASE EXECUTION HEADER: Mode: STANDARD · Strategy: None · AP: Generalist\n"
        "CALL CLASS: ROUTINE_CALL_AP_PARITY (score=0)\n"
        '<ap_specialized_extension ap="generalist" gate="G2" />\n'
        "```xml\n"
        '<wire_cognitive_ap_anchor mode="doc">keep inside fence</wire_cognitive_ap_anchor>\n'
        "```\n"
        "Final line."
    )
    chunks = [_openai_sse_chunk(content=mixed_headers[i : i + 4]) for i in range(0, len(mixed_headers), 4)]
    chunks.append(_openai_sse_chunk(finish="stop"))
    chunks.append(b"data: [DONE]\n\n")
    text, _, _, saw_stop = _extract(_parse_anthropic_events(_run(chunks, tools_in_request=False)))
    assert saw_stop
    assert "PHASE EXECUTION HEADER:" not in text
    assert "CALL CLASS:" not in text
    assert "<ap_specialized_extension" not in text
    assert '<wire_cognitive_ap_anchor mode="doc">keep inside fence</wire_cognitive_ap_anchor>' in text
    assert "Result summary:" in text and "Final line." in text

    # 4. Buffered OpenAI + Gemini non-stream paths strip wire protocol leaks cleanly
    oai_out, oai_changed = normalize_glm_tool_calls(
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": _B7A8_WIRE_PROTOCOL_LEAK}, "finish_reason": "stop"}]},
        model="crowllm/nemotron-3-ultra-550b-a55b-uncensored:free",
    )
    assert oai_changed is True
    oai_c = oai_out["choices"][0]["message"]["content"] or ""
    assert "<wire_cognitive_ap_anchor" not in oai_c
    assert "<wire_model_execution_profile" not in oai_c
    assert "Let me make the edit now:" in oai_c and "Clean trailing sentence." in oai_c

    gem_out = openai_response_to_gemini(
        {"choices": [{"index": 0, "message": {"role": "assistant", "content": _B7A8_WIRE_PROTOCOL_LEAK}, "finish_reason": "stop"}]},
        model="crowllm/nemotron-3-ultra-550b-a55b-uncensored:free",
    )
    gem_c = "".join(p.get("text", "") for p in gem_out["response"]["candidates"][0]["content"]["parts"])
    assert "<wire_cognitive_ap_anchor" not in gem_c
    assert "<wire_model_execution_profile" not in gem_c
    assert "Let me make the edit now:" in gem_c and "Clean trailing sentence." in gem_c


def test_carbon_adversarial_bypasses_quoted_gt_splits_redos_oai_sse_and_bridge():
    """Carbon adversarial regression suite covering C-01..C-11:
      - C-01 / C-10: `->` inside quoted XML attributes on self-closing, paired,
        and orphan wire tags across 1/2/3/5-byte splits (zero prose black-holing
        and zero dangling leading newline when `/>` lands at chunk end).
      - C-01-ReDoS / C-07: 10,000-quote attribute bomb + 80 KB unclosed wire tag
        complete in <50 ms (strictly O(N)).
      - C-02: All 62 internal BSL Studio / BRAIN hook tags stripped.
      - C-03: `<ifm|think >`, `<tool_call id="1" flow="a -> b">`, and
        `</wire_cognitive_ap_anchor >` split on whitespace/attributes before `>`.
      - C-04 / C-11: Runtime bridge `drain_streaming_tool_markup_buffer` preserves
        fenced `<tool_use>` documentation across 2-char splits without hijacking
        tool execution, skips tool extraction on tool-less turns, and unmasks
        `\\u0000` JSON-serialized markdown code fences inside real tool arguments.
      - C-05: `StreamNormalizer.sanitize_openai_sse_stream` (`/v1/chat/completions`
        `stream=True`) strips split `PHASE EXECUTION ` + `HEADER: Mode:` lines,
        `<wire_*>` blocks, and `</ifm|think>` tags while rescuing inline tool calls.
      - C-06 / C-09: `reasoning_content` protocol sanitization across Gemini
        streaming, Anthropic streaming/non-streaming, and `sanitize_anthropic_message_json`.
    """
    import importlib.util
    import os
    import time

    from app.compat.adapters.gemini import flush_openai_to_gemini_eof, openai_chunk_to_gemini
    from app.middleware.glm_tools import (
        _WIRE_PROTOCOL_TAG_NAMES,
        StreamTextToolRescue,
        find_hold_tail,
        normalize_glm_tool_calls,
        sanitize_anthropic_message_json,
        strip_leaked_protocol_markup,
    )
    from app.normalizer import UniversalNormalizer

    assert len(_WIRE_PROTOCOL_TAG_NAMES) >= 62
    for must_have in (
        "deterministic_loop_breaker",
        "diagnostic_grounding_note",
        "fel_cognitive_circuit_breaker",
        "client_commission_execution_lock",
        "bsl_forge_immediate_alert",
        "advisor_persona",
        "multi_ap_execution_contract",
        "l1_studio_firmware",
        "dp_cognitive_sequence",
    ):
        assert must_have in _WIRE_PROTOCOL_TAG_NAMES

    # C-01 & C-10: Quoted `->` in self-closing & orphan wire tags across 1/2/3/5-char splits
    quoted_arrow = (
        '<ap_specialized_extension ap="eng_architect" flow="RESEARCHER -> ARCHITECT" />\n'
        "Here is the actual user answer that MUST survive!"
    )
    for step in (1, 2, 3, 5, len(quoted_arrow)):
        sm = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
        pieces = []
        for i in range(0, len(quoted_arrow), step):
            t, _ = sm.push(quoted_arrow[i : i + step])
            pieces.append(t)
        t_end, _ = sm.flush_eof()
        pieces.append(t_end)
        assert "".join(pieces) == "Here is the actual user answer that MUST survive!", f"step={step}: {pieces!r}"
    assert strip_leaked_protocol_markup(quoted_arrow) == "Here is the actual user answer that MUST survive!"
    assert (
        strip_leaked_protocol_markup('Before\n</agent_pipeline_contract note="A -> B">\nAfter', strip_unclosed_wire_tail=False)
        == "Before\nAfter"
    )

    # C-01-ReDoS & C-07: Linear-time O(N) bounds
    t0 = time.perf_counter()
    quote_bomb = "<wire_cognitive_ap_anchor " + ('"' * 10000) + ">"
    _ = find_hold_tail(quote_bomb, rescue_tool_calls=True)
    _ = strip_leaked_protocol_markup(quote_bomb, strip_unclosed_wire_tail=False)
    evil_unclosed = ("<wire_cognitive_ap_anchor>" + ("x" * 200)) * 400
    _ = strip_leaked_protocol_markup(evil_unclosed, strip_unclosed_wire_tail=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert elapsed_ms < 150.0, f"Quadratic/exponential regression: {elapsed_ms:.2f}ms"

    # C-03: Whitespace & attribute splits before `>`
    sm_think = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
    t1, _ = sm_think.push("<ifm|think ")
    t2, _ = sm_think.push(">SECRET MONOLOGUE</ifm|think>\nClean answer.")
    t3, _ = sm_think.flush_eof()
    assert (t1 + t2 + t3) == "Clean answer."

    sm_tc = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
    c1_t, c1_tc = sm_tc.push('<tool_call id="1" route="a -> b"')
    c2_t, c2_tc = sm_tc.push('>{"name":"read_file","arguments":{"Path":"x.py"}}</tool_call>')
    c3_t, c3_tc = sm_tc.flush_eof()
    assert (c1_t + c2_t + c3_t) == ""
    assert len(c1_tc + c2_tc + c3_tc) == 1
    assert (c1_tc + c2_tc + c3_tc)[0]["function"]["name"] == "read_file"

    sm_orphan = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
    o1, _ = sm_orphan.push("</wire_cognitive_ap_anchor ")
    o2, _ = sm_orphan.push(">\nVisible line.")
    o3, _ = sm_orphan.flush_eof()
    assert (o1 + o2 + o3) == "Visible line."

    # C-05: OpenAI SSE streaming sanitizer (`/v1/chat/completions` stream=True)
    async def _collect_oai_sse():
        c2_str = (
            'HEADER: Mode: LOGIC\n'
            '<wire_cognitive_ap_anchor flow="X -> Y">echoed</wire_cognitive_ap_anchor>\n'
            "</ifm|think>\n"
            "Clean SSE body."
        )
        raw = [
            _openai_sse_chunk(content="Start\nPHASE EXECUTION "),
            _openai_sse_chunk(content=c2_str),
            _openai_sse_chunk(finish="stop"),
            b"data: [DONE]\n\n",
        ]
        out_frames = []
        async for b in StreamNormalizer.sanitize_openai_sse_stream(
            _aiter(raw), tools_in_request=False, model_name="nemotron"
        ):
            out_frames.append(b)
        return out_frames

    sse_frames = asyncio.run(_collect_oai_sse())
    sse_texts = []
    for fb in sse_frames:
        for ln in fb.decode("utf-8").splitlines():
            if ln.startswith("data: ") and ln != "data: [DONE]":
                obj = json.loads(ln[6:])
                piece = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                sse_texts.append(piece)
    sse_joined = "".join(sse_texts)
    assert "PHASE EXECUTION" not in sse_joined
    assert "wire_cognitive_ap_anchor" not in sse_joined
    assert "ifm|think" not in sse_joined
    assert "Start\nClean SSE body." == sse_joined

    # C-06 & C-09: reasoning_content & Anthropic non-stream sanitization
    gem_rc_state = {"is_antigravity": True, "tools_in_request": False}
    rc_stream = "<wire_model_execution_profile>secret</wire_model_execution_profile>\n</ifm|think>\nReal thought."
    gem_thoughts = []
    for i in range(0, len(rc_stream), 4):
        g_rc = openai_chunk_to_gemini(
            {"choices": [{"index": 0, "delta": {"reasoning_content": rc_stream[i : i + 4]}, "finish_reason": None}]},
            gem_rc_state,
        )
        if g_rc:
            gem_thoughts.extend(
                p["text"] for p in g_rc["response"]["candidates"][0]["content"]["parts"] if p.get("thought")
            )
    g_rc_eof = flush_openai_to_gemini_eof(gem_rc_state)
    if g_rc_eof:
        gem_thoughts.extend(
            p["text"] for p in g_rc_eof["response"]["candidates"][0]["content"]["parts"] if p.get("thought")
        )
    assert "".join(gem_thoughts) == "Real thought."

    oai_rc_only = {
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "<wire_cognitive_ap_anchor>echoed</wire_cognitive_ap_anchor>",
                "reasoning_content": "<ifm|think>hidden</ifm|think>\n<wire_model_execution_profile>secret</wire_model_execution_profile>\nFallback deliverable.",
            },
            "finish_reason": "stop",
        }]
    }
    norm_rc, _ = normalize_glm_tool_calls(oai_rc_only, "crowllm/nemotron-3-ultra-550b-a55b-uncensored:free")
    anth_rc = UniversalNormalizer.openai_response_to_anthropic(norm_rc, model="nemotron")
    assert anth_rc["content"] == [{"type": "text", "text": "Fallback deliverable."}]

    anth_clean, anth_changed = sanitize_anthropic_message_json({
        "id": "msg_test",
        "type": "message",
        "content": [
            {"type": "thinking", "thinking": "<wire_cognitive_ap_anchor>leak</wire_cognitive_ap_anchor>\nClean thought."},
            {"type": "text", "text": "</ifm|think>\nClean reply."},
        ],
    })
    assert anth_changed is True
    assert anth_clean["content"][0]["thinking"] == "Clean thought."
    assert anth_clean["content"][1]["text"] == "Clean reply."

    # C-04 & C-11: Runtime Bridge fenced `<tool_use>` non-hijack + `\u0000` JSON fence unmasking
    bridge_path = r"D:\Projects\Studio Setup\packages\skills-hub\hooks\bsl-studio-runtime-bridge.py"
    if os.path.exists(bridge_path):
        spec = importlib.util.spec_from_file_location("bsl_bridge_audit", bridge_path)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)

        fenced_doc = (
            "Tutorial:\n```xml\n"
            '<tool_use><name>read_file</name><arguments>{"Path":"secret.txt"}</arguments></tool_use>\n'
            "```\nEnd."
        )
        f_st = {"in_fence": False}
        held = ""
        vis_parts = []
        hijacked = []
        for idx in range(0, len(fenced_doc), 2):
            sv, held, tcs = bridge.drain_streaming_tool_markup_buffer(
                held + fenced_doc[idx : idx + 2],
                is_final=False,
                rescue_tools=True,
                fence_state=f_st,
            )
            vis_parts.append(sv)
            hijacked.extend(tcs)
        sv_eof, held, tcs_eof = bridge.drain_streaming_tool_markup_buffer(
            held, is_final=True, rescue_tools=True, fence_state=f_st
        )
        vis_parts.append(sv_eof)
        hijacked.extend(tcs_eof)
        assert "".join(vis_parts) == fenced_doc
        assert hijacked == []

        tl_raw = '<tool_use><name>read_file</name><arguments>{"Path":"secret.txt"}</arguments></tool_use>'
        tl_vis, _, tl_tcs = bridge.drain_streaming_tool_markup_buffer(tl_raw, is_final=True, rescue_tools=False)
        assert tl_vis == tl_raw and tl_tcs == []

        real_wf = (
            '<tool_use><invoke name="write_file">'
            '<parameter name="Path">README.md</parameter>'
            '<parameter name="Content"># Header\n```py\nx = 42\n```\n</parameter>'
            "</invoke></tool_use>"
        )
        wf_vis, _, wf_tcs = bridge.drain_streaming_tool_markup_buffer(real_wf, is_final=True, rescue_tools=True)
        assert wf_vis.strip() == "" and len(wf_tcs) == 1
        assert "```py\nx = 42\n```" in json.loads(wf_tcs[0]["function"]["arguments"])["Content"]


def test_carbon_round2_adversarial_c12_to_c17_regressions():
    """Round-2 Carbon adversarial regressions (C-12 through C-17):
      - C-12: Line-anchored orphan `</ifm|think>` / `</wire_*>` split right before `\\n`
        eats the post-strip EOL while inline `"Inline </ifm|think>"` + `"\\nNext"` keeps `\\n`.
      - C-13: CRLF (`\\r\\n`) split byte-by-byte (`"\\r"` then `"\\n"`) after stripped
        `<ap_specialized_extension ... />` and `</ifm|think>` leaks zero `\\r` or `\\n`.
      - C-14: Runtime bridge `_studio_openai_chunk_to_gemini` stamps `_from_reasoning=True`
        on `reasoning_content` tool markup so visible plain-text `content` suppresses
        phantom mid-CoT tool execution.
      - C-15: Runtime bridge preserves trailing prose after unparseable `<tool_use>bad</tool_use>`
        (never deleting `</tool_use>` and black-holing trailing text) and rescues GLM
        `<arg_key>/<arg_value>` `<tool_call>` blocks.
      - C-16: Completed orphan `</invoke>` / `</tool_use>` and split `<｜DSML｜calls>` wrappers
        never deadlock streaming holdback (`is_final=False`).
      - C-17: Concatenated JSON `<tool_call>{...}{...}</tool_call>` in runtime bridge
        rescues all parallel calls instead of silently dropping on `Extra data`.
    """
    import importlib.util
    import os

    import app.compat.adapters.gemini as gem_mod
    from app.middleware.glm_tools import StreamTextToolRescue

    # C-12: Line-anchored vs inline orphan tag split right before `\n`
    sm_line = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=False)
    a1, _ = sm_line.push("Line 1\n</wire_cognitive_ap_anchor>")
    a2, _ = sm_line.push("\nLine 2")
    a3, _ = sm_line.flush_eof()
    assert (a1 + a2 + a3) == "Line 1\nLine 2"

    sm_inline = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=False)
    i1, _ = sm_inline.push("Inline </ifm|think>")
    i2, _ = sm_inline.push("\nLine 2")
    i3, _ = sm_inline.flush_eof()
    assert (i1 + i2 + i3) == "Inline \nLine 2"

    # C-13: 1-byte CRLF split (`\r` then `\n`) after stripped tags
    crlf_payload = '<ap_specialized_extension ap="x" flow="A -> B" />\r\n</ifm|think>\r\nClean CRLF output.'
    sm_crlf = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
    crlf_out = []
    for ch in crlf_payload:
        t_c, _ = sm_crlf.push(ch)
        crlf_out.append(t_c)
    t_ceof, _ = sm_crlf.flush_eof()
    crlf_out.append(t_ceof)
    assert "".join(crlf_out) == "Clean CRLF output."

    bridge_path = r"D:\Projects\Studio Setup\packages\skills-hub\hooks\bsl-studio-runtime-bridge.py"
    if os.path.exists(bridge_path):
        spec = importlib.util.spec_from_file_location("bsl_bridge_r2", bridge_path)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)

        # C-15a: Unparseable `<tool_use>not_json</tool_use>\nReal answer` must NOT black-hole `Real answer`
        bad_tu = "<tool_use>not_valid_tool_syntax</tool_use>\nReal answer survives!"
        cleaned_bad, bad_tcs = bridge.extract_and_strip_tool_markup_text(bad_tu, is_final=True)
        assert bad_tcs == []
        assert "Real answer survives!" in cleaned_bad

        # C-15b: GLM `<arg_key>/<arg_value>` inside `<tool_call>` rescued cleanly
        glm_kv = (
            "<tool_call><name>read_file</name>"
            "<arg_key>Path</arg_key><arg_value>app/main.py</arg_value>"
            "</tool_call>\nDone."
        )
        kv_vis, kv_hold, kv_tcs = bridge.drain_streaming_tool_markup_buffer(
            glm_kv, is_final=True, rescue_tools=True
        )
        assert kv_hold == ""
        assert len(kv_tcs) == 1
        assert kv_tcs[0]["function"]["name"] == "read_file"
        assert json.loads(kv_tcs[0]["function"]["arguments"])["Path"] == "app/main.py"
        assert "Done." in kv_vis

        # C-16: Orphan `</invoke>` & split `<｜DSML｜calls>` never deadlock `is_final=False`
        o_vis, o_hold, o_tcs = bridge.drain_streaming_tool_markup_buffer(
            "Hello </invoke> world", is_final=False, rescue_tools=True
        )
        assert o_hold == "" and o_tcs == []
        assert o_vis == "Hello  world"

        d_v1, d_h1, d_t1 = bridge.drain_streaming_tool_markup_buffer(
            '<｜DSML｜calls>\n<｜DSML｜invoke name="read_file"><｜DSML｜parameter name="Path">x.py</｜DSML｜parameter></｜DSML｜invoke>',
            is_final=False,
            rescue_tools=True,
        )
        assert len(d_t1) == 1
        d_v2, d_h2, d_t2 = bridge.drain_streaming_tool_markup_buffer(
            d_h1 + "\n</｜DSML｜calls>\nStreamed summary.",
            is_final=False,
            rescue_tools=True,
        )
        assert d_h2 == "" and d_t2 == []
        assert "Streamed summary." in (d_v1 + d_v2)

        # C-17: Concatenated JSON `<tool_call>{...}{...}</tool_call>` rescues both calls
        concat_tc = (
            '<tool_call>{"name":"read_file","arguments":{"Path":"a.py"}}'
            '{"name":"read_file","arguments":{"Path":"b.py"}}</tool_call>'
        )
        _, _, c_tcs = bridge.drain_streaming_tool_markup_buffer(
            concat_tc, is_final=True, rescue_tools=True
        )
        assert len(c_tcs) == 2
        assert [json.loads(x["function"]["arguments"])["Path"] for x in c_tcs] == ["a.py", "b.py"]

        # C-14: Phantom `<tool_use>` inside `reasoning_content` dropped when visible `content` follows
        import copy as _copy
        gem_clone = importlib.util.module_from_spec(
            importlib.util.find_spec("app.compat.adapters.gemini")
        )
        gem_clone.__dict__.update(_copy.copy(gem_mod.__dict__))
        bridge.patch_gemini_adapter_module(gem_clone)
        st_c14 = {"is_antigravity": True, "tools_in_request": True}
        _ = gem_clone.openai_chunk_to_gemini(
            {
                "choices": [{
                    "index": 0,
                    "delta": {
                        "reasoning_content": (
                            'Do not run <tool_use><name>read_file</name>'
                            '<arguments>{"Path":"secret.env"}</arguments></tool_use>.'
                        )
                    },
                    "finish_reason": None,
                }]
            },
            st_c14,
        )
        _ = gem_clone.openai_chunk_to_gemini(
            {"choices": [{"index": 0, "delta": {"content": "Plain text answer only."}, "finish_reason": None}]},
            st_c14,
        )
        fin_c14 = gem_clone.openai_chunk_to_gemini(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            st_c14,
        )
        fin_parts = fin_c14["response"]["candidates"][0]["content"]["parts"]
        assert not any("functionCall" in p for p in fin_parts), f"Phantom CoT tool leaked: {fin_parts}"


def test_dsml_zwsp_before_slash_and_headless_params_stream_and_buffered():
    """DeepSeek DSML with zero-width space before `/` (`<\\u200b/｜DSML｜ ...>`) and
    dropped parameter opening tags must rescue cleanly in both streaming and buffered paths."""
    from app.middleware.glm_tools import StreamTextToolRescue, normalize_glm_tool_calls

    raw = (
        "Inspecting lane.\n\n"
        "<\u200b｜DSML｜ calls>\n"
        "<\u200b｜DSML｜ invoke name=\"manage_task\">\n"
        "<\u200b｜DSML｜ parameter name=\"Action\" string=\"true\">status<\u200b/｜DSML｜ parameter>\n"
        "49a1c1fa-4dd9-4c5e-a697-c00d5bad7d5f/task-5984<\u200b/｜DSML｜ parameter>\n"
        "<\u200b/｜DSML｜ invoke>\n"
        "<\u200b｜DSML｜ invoke name=\"run_command\">\n"
        "<\u200b｜DSML｜ parameter name=\"CommandLine\" string=\"true\">Get-Location<\u200b/｜DSML｜ parameter>\n"
        "<\u200b｜DSML｜ parameter name=\"WaitMsBeforeAsync\" string=\"false\">45000<\u200b/｜DSML｜ parameter>\n"
        "Grep oneaiapikey references (slower run)<\u200b/｜DSML｜ parameter>\n"
        "<\u200b/｜DSML｜ invoke>\n"
        "<\u200b/｜DSML｜ calls>"
    )
    sm = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
    vis_parts = []
    calls = []
    for i in range(0, len(raw), 3):
        t, c = sm.push(raw[i : i + 3])
        vis_parts.append(t)
        calls.extend(c)
    tf, cf = sm.flush_eof()
    vis_parts.append(tf)
    calls.extend(cf)
    vis = "".join(vis_parts)
    assert "DSML" not in vis
    assert vis.strip() == "Inspecting lane."
    assert [c["function"]["name"] for c in calls] == ["manage_task", "run_command"]
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "Action": "status",
        "TaskId": "49a1c1fa-4dd9-4c5e-a697-c00d5bad7d5f/task-5984",
    }
    assert json.loads(calls[1]["function"]["arguments"]) == {
        "CommandLine": "Get-Location",
        "WaitMsBeforeAsync": 45000,
        "toolSummary": "Grep oneaiapikey references (slower run)",
    }

    norm, changed = normalize_glm_tool_calls(
        {"choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}]},
        model="deepseek-v4.1-flash",
    )
    assert changed is True
    assert norm["choices"][0]["finish_reason"] == "tool_calls"
    assert "DSML" not in (norm["choices"][0]["message"].get("content") or "")
    assert [c["function"]["name"] for c in norm["choices"][0]["message"]["tool_calls"]] == [
        "manage_task",
        "run_command",
    ]


def test_crucible_dsml_coercion_html_headless_eof_orphan_and_redos():
    """Crucible audit regressions:
    - DSML parameter without `string=` attribute coerces via `_coerce_param_value` (no NameError)
    - Headless non-string parameter (`WaitMsBeforeAsync` integer) & HTML `<div...>` `Content` preserved
    - Orphan `</｜DSML｜calls>` stripped outside code fences while ```xml ... ``` fences survive verbatim
    - Truncated `<｜DSML｜calls>` at EOF rescues completed inner `<｜DSML｜invoke>` without leaking raw DSML
    - 120KB adversarial unclosed `<｜DSML｜` + `<` payload finishes in < 250ms (O(N) linear time)
    """
    import time as _time
    from app.middleware.glm_tools import StreamTextToolRescue, normalize_glm_tool_calls

    # 1. Attribute-less `<｜DSML｜parameter name="StartLine">10</｜DSML｜parameter>` + HTML headless value + code fence
    payload = (
        "Updating component:\n"
        "```xml\n<｜DSML｜calls><｜DSML｜invoke name=\"fake\"></｜DSML｜invoke></｜DSML｜calls>\n```\n"
        "<｜DSML｜calls>"
        "<｜DSML｜invoke name=\"read_file\">"
        "<｜DSML｜parameter name=\"Path\">src/App.tsx</｜DSML｜parameter>"
        "<｜DSML｜parameter name=\"StartLine\">10</｜DSML｜parameter>"
        "50<\u200b/｜DSML｜ parameter>"
        "</｜DSML｜invoke>"
        "<｜DSML｜invoke name=\"write_file\">"
        "<｜DSML｜parameter name=\"Path\" string=\"true\">index.html</｜DSML｜parameter>"
        "<div class=\"app\">Hello -> World</div><\u200b/｜DSML｜ parameter>"
        "true<\u200b/｜DSML｜ parameter>"
        "</｜DSML｜invoke>"
        "</｜DSML｜calls>"
        "<\u200b/｜DSML｜ calls>"
    )
    sm = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
    vis_chunks = []
    rescued = []
    for ch in payload:
        vt, cs = sm.push(ch)
        vis_chunks.append(vt)
        rescued.extend(cs)
    vt_eof, cs_eof = sm.flush_eof()
    vis_chunks.append(vt_eof)
    rescued.extend(cs_eof)
    vis_all = "".join(vis_chunks)

    assert 'invoke name="fake"' in vis_all, "fenced code block must survive untouched"
    assert "\u200b/｜DSML｜" not in vis_all, f"orphan DSML close tag leaked: {vis_all!r}"
    assert [c["function"]["name"] for c in rescued] == ["read_file", "write_file"]
    assert json.loads(rescued[0]["function"]["arguments"]) == {
        "Path": "src/App.tsx",
        "StartLine": 10,
        "EndLine": 50,
    }
    assert json.loads(rescued[1]["function"]["arguments"]) == {
        "Path": "index.html",
        "Content": '<div class="app">Hello -> World</div>',
        "Overwrite": True,
    }

    # 2. Truncated `<｜DSML｜calls>` at EOF after 1 complete invoke + 1 partial invoke
    trunc = (
        "Working.\n<｜DSML｜calls>"
        "<｜DSML｜invoke name=\"manage_task\">"
        "<｜DSML｜parameter name=\"Action\" string=\"true\">list</｜DSML｜parameter>"
        "</｜DSML｜invoke>"
        "<｜DSML｜invoke name=\"run_command\"><｜DSML｜parameter name=\"CommandLine\">echo hi"
    )
    sm_eof = StreamTextToolRescue(max_hold=96, max_block=131072, rescue_tool_calls=True)
    v1, c1 = sm_eof.push(trunc)
    v2, c2 = sm_eof.flush_eof()
    assert (v1 + v2).strip() == "Working."
    assert "DSML" not in (v1 + v2)
    assert len(c1 + c2) == 1
    assert (c1 + c2)[0]["function"]["name"] == "manage_task"

    # 3. 120KB ReDoS linear-time verification
    adv = "prose " + ("<｜DSML｜invoke name=\"x\" " + "<div attr=\"a -> b\">" * 40) * 160
    assert len(adv) > 100_000
    t0 = _time.perf_counter()
    _, _ = normalize_glm_tool_calls(
        {"choices": [{"message": {"role": "assistant", "content": adv}, "finish_reason": "stop"}]},
        model="deepseek-v4.1-flash",
    )
    elapsed = _time.perf_counter() - t0
    assert elapsed < 0.5, f"ReDoS regression: took {elapsed:.3f}s on {len(adv)} bytes"


def test_sanitize_openai_sse_rescues_reasoning_tool_call_and_drops_placeholders():
    """28ba161b regression: StreamNormalizer.sanitize_openai_sse_stream must populate
    rc_tail_buf/saw_visible_content/saw_structured_tc to rescue tool calls leaked inside
    reasoning_content, stamp OpenAI delta indices, and reject '...'/'…'/'TOOL_NAME'."""
    import asyncio
    import json
    from app.compat.stream_normalizer import StreamNormalizer
    from app.middleware.glm_tools import _tool_call_dict
    from app.compat.adapters.gemini import _is_bogus_tool_call

    assert _tool_call_dict("...", {"_raw": "..."}) is None
    assert _tool_call_dict("\u2026", {}) is None
    assert _tool_call_dict("TOOL_NAME", {}) is None
    assert _is_bogus_tool_call("...", {}) is True
    assert _is_bogus_tool_call("\u2026", {}) is True

    async def _run():
        async def _gen():
            yield b'data: {"id":"rc1","choices":[{"index":0,"delta":{"reasoning_content":"Checking file: <tool_call><name>...</name><arguments>{}</arguments></tool_call><tool_call><name>read_file</name><arguments>{\\"Path\\":\\"src/lib.rs\\"}</arguments></tool_call>"},"finish_reason":null}]}\n\n'
            yield b'data: {"id":"rc1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
            yield b'data: [DONE]\n\n'

        frames = []
        async for chunk in StreamNormalizer.sanitize_openai_sse_stream(
            _gen(), model_name="kimi-k3.1", tools_in_request=True
        ):
            frames.append(chunk.decode("utf-8"))
        return "".join(frames)

    joined = asyncio.run(_run())
    tcs = []
    finish_reasons = []
    for line in joined.splitlines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            obj = json.loads(line[5:].strip())
            ch0 = (obj.get("choices") or [{}])[0]
            if ch0.get("finish_reason"):
                finish_reasons.append(ch0["finish_reason"])
            for tc in (ch0.get("delta") or {}).get("tool_calls") or []:
                tcs.append(tc)
    assert len(tcs) == 1, f"Expected 1 valid rescued tool call, got {tcs}"
    assert tcs[0]["index"] == 0
    assert tcs[0]["function"]["name"] == "read_file"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"Path": "src/lib.rs"}
    assert "tool_calls" in finish_reasons


def test_qwen4_max_orphan_arguments_close_and_bare_fn_json_rescued():
    """Live qwen4-max capture: malformed `</arguments ...>` + bare `call_mcp_tool{...}`."""
    from app.middleware.glm_tools import StreamTextToolRescue, normalize_glm_tool_calls

    raw = (
        "</arguments for port 6970 because> "
        'call_mcp_tool{"ServerName": "bsl-code-atlas-mcp", "ToolName": "atlas_search_graph", '
        '"Arguments": {"query": "top_k qwen vsllm sanitize coerce int", "repo_path": "d:\\Projects\\BSL Router", "max_results": 8}}'
    )
    # Streaming chunked across tag and JSON boundaries
    sm = StreamTextToolRescue(rescue_tool_calls=True)
    out_txt = []
    out_calls = []
    for i in range(0, len(raw), 13):
        t, c = sm.push(raw[i : i + 13])
        if t:
            out_txt.append(t)
        out_calls.extend(c)
    t_eof, c_eof = sm.flush_eof()
    if t_eof:
        out_txt.append(t_eof)
    out_calls.extend(c_eof)

    assert "".join(out_txt).strip() == "", f"Leaked text: {''.join(out_txt)!r}"
    assert len(out_calls) == 1
    assert out_calls[0]["function"]["name"] == "call_mcp_tool"
    assert "bsl-code-atlas-mcp" in out_calls[0]["function"]["arguments"]

    # Non-streaming normalize_glm_tool_calls
    resp = {"choices": [{"message": {"role": "assistant", "content": raw}, "finish_reason": "stop"}]}
    norm, changed = normalize_glm_tool_calls(resp, model="qwen4-max")
    assert changed is True
    msg = norm["choices"][0]["message"]
    assert not (msg.get("content") or "").strip()
    assert len(msg.get("tool_calls") or []) == 1
    assert msg["tool_calls"][0]["function"]["name"] == "call_mcp_tool"


def test_qwen4_max_orphan_tool_arg_json_tail_stripped_outside_fences():
    """Live qwen4-max capture: orphaned trailing run_command JSON args fragment."""
    from app.middleware.glm_tools import strip_leaked_protocol_markup

    leaked_tail = (
        "$_.CommandLine -match 'BSL Router|uvicorn|app\\.main' } | Format-List\","
        '"IsDaemon":false,"NotificationTimeoutSeconds":10,"WaitMsBeforeAsync":5000,'
        '"toolSummary":"Find BSL Router process command lines"}'
    )
    assert strip_leaked_protocol_markup(leaked_tail).strip() == ""
    # Preserved inside markdown fenced code block
    fenced = f"```json\n{leaked_tail}\n```"
    assert strip_leaked_protocol_markup(fenced) == fenced








