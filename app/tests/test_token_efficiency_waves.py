"""Regression & sandbox verification tests for BSL Zero-Waste Harness v7.0
(Wave 1 + Amended Wave 2 in BSL Router).

Verifies:
  - RC-1: `inject_tool_batching_tail` never emits `role="system"`, never
    mutates the static prefix across `apply_static_first_sort`, auto-skips at
    >= 16k estimated tokens, and obeys `enabled=False` kill switch.
  - RC-1 (GLM): `inject_glm_language_forcing` places Turn-1 non-English forcing
    in static system prefix, but NEVER mutates the system prefix on mid-session
    language switches (tail user note < 16k; skipped >= 16k).
  - RC-2: `dedup_viewfile_pairs` invalidates cached reads for a file when a
    mutating file tool (`edit_file`, `write_file`, `replace_file_content`,
    `apply_patch`) modifies that path, preserving fresh post-edit reads and
    maintaining zero orphan `tool_call_id`s through `gemini_request_to_openai`.
  - Pillar 4B: `apply_stepped_observation_masking` performs zero mutation below
    180k calibrated tokens, masks oversized old tool outputs above 180k, and
    keeps consecutive turns between 24-message step boundaries 100%
    byte-identical for KV prefix cache hits.
"""

import copy
import json

from app.compat.adapters.gemini import gemini_request_to_openai
from app.middleware.caching import PromptCachingAdapter
from app.middleware.compaction import (
    STEPPED_MASK_THRESHOLD_TOKENS,
    apply_stepped_observation_masking,
)
from app.middleware.dedup_viewfile import dedup_viewfile_pairs
from app.middleware.efficiency import (
    TOOL_BATCHING_MAX_CONTEXT_TOKENS,
    inject_tool_batching,
    inject_tool_batching_tail,
    inject_turn_consolidation,
)
from app.middleware.glm_tools import inject_glm_language_forcing
from app.models import ChatCompletionRequest, Message, ToolCall, ToolCallFunction


def _single_tool_assistant(call_id: str, name: str = "read_file") -> Message:
    return Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(
                id=call_id,
                type="function",
                function=ToolCallFunction(name=name, arguments='{"path":"a.py"}'),
            )
        ],
    )


def _sys_prefix_dump(messages):
    return [
        (m.role, m.content)
        for m in messages
        if m.role in ("system", "developer")
    ]


# ── RC-1: Tool Batching Prefix Immutability ──────────────────────────────────


def test_rc1_tool_batching_never_emits_system_or_mutates_static_prefix():
    msgs = [
        Message(role="system", content="You are a coding agent."),
        Message(role="user", content="Read a.py and b.py"),
        _single_tool_assistant("tc_1"),
        Message(role="tool", tool_call_id="tc_1", content="file a"),
        _single_tool_assistant("tc_2"),
        Message(role="tool", tool_call_id="tc_2", content="file b"),
        Message(role="user", content="Now check c.py"),
    ]
    msgs = inject_turn_consolidation(msgs, "claude-sonnet-4-6")
    req = ChatCompletionRequest(model="claude-sonnet-4-6", messages=msgs)
    req = PromptCachingAdapter.apply_static_first_sort(req, tools_config={})
    prefix_before = _sys_prefix_dump(req.messages)

    req.messages = inject_tool_batching_tail(req.messages, "claude-sonnet-4-6")
    prefix_after = _sys_prefix_dump(req.messages)
    assert prefix_after == prefix_before, "tool batching MUST NOT alter system prefix"
    assert "TOOL CALL EFFICIENCY (MANDATORY)" in str(req.messages[-1].content)
    assert req.messages[-1].role == "user"

    # Re-sorting must keep the exact same static prefix (never hoisted!)
    req2 = PromptCachingAdapter.apply_static_first_sort(req, tools_config={})
    assert _sys_prefix_dump(req2.messages) == prefix_before


def test_rc1_tool_batching_skips_above_16k_and_honors_kill_switch():
    big_blob = "x" * (TOOL_BATCHING_MAX_CONTEXT_TOKENS * 4 + 400)
    msgs = [
        Message(role="system", content="Base prompt"),
        Message(role="user", content=big_blob),
        _single_tool_assistant("tc_1"),
        Message(role="tool", tool_call_id="tc_1", content="ok"),
        _single_tool_assistant("tc_2"),
        Message(role="tool", tool_call_id="tc_2", content="ok"),
        Message(role="user", content="continue"),
    ]
    out = inject_tool_batching_tail(msgs, "gpt-5.4")
    assert all("TOOL CALL EFFICIENCY" not in str(m.content or "") for m in out)

    small_msgs = [
        Message(role="system", content="Base prompt"),
        Message(role="user", content="short"),
        _single_tool_assistant("tc_1"),
        Message(role="tool", tool_call_id="tc_1", content="ok"),
        _single_tool_assistant("tc_2"),
        Message(role="tool", tool_call_id="tc_2", content="ok"),
        Message(role="user", content="next"),
    ]
    disabled_out = inject_tool_batching(small_msgs, "gpt-5.4", enabled=False)
    assert all("TOOL CALL EFFICIENCY" not in str(m.content or "") for m in disabled_out)

    # Native KV-cache providers skip stateless tail mutation by default (0% Turn N->N+1 suffix miss)
    for cached_prov in ("anthropic", "openai", "gemini"):
        cached_out = inject_tool_batching_tail(small_msgs, "claude-sonnet-4-6", provider_name=cached_prov)
        assert [m.model_dump() for m in cached_out] == [m.model_dump() for m in small_msgs]

    # Non-cached provider gets the tail nudge, AND explicit opt-in allows cached provider
    non_cached_out = inject_tool_batching_tail(small_msgs, "glm-5.3", provider_name="custom_glm")
    assert "TOOL CALL EFFICIENCY (MANDATORY)" in str(non_cached_out[-1].content)
    opt_in_out = inject_tool_batching_tail(
        small_msgs, "claude-sonnet-4-6", provider_name="anthropic", allow_cached_providers=True
    )
    assert "TOOL CALL EFFICIENCY (MANDATORY)" in str(opt_in_out[-1].content)


def test_rc1_tool_batching_requires_consecutive_trailing_single_tool_turns():
    multi_tool = Message(
        role="assistant",
        content="",
        tool_calls=[
            ToolCall(id="m1", type="function", function=ToolCallFunction(name="read_file", arguments='{"path":"a.py"}')),
            ToolCall(id="m2", type="function", function=ToolCallFunction(name="read_file", arguments='{"path":"b.py"}')),
        ],
    )
    # Non-consecutive: [1-tool, 2-tool, 1-tool] -> model already batched in between; MUST NOT trigger
    non_consec = [
        Message(role="system", content="Base"),
        Message(role="user", content="Go"),
        _single_tool_assistant("tc_1"),
        Message(role="tool", tool_call_id="tc_1", content="a"),
        multi_tool,
        Message(role="tool", tool_call_id="m1", content="a"),
        Message(role="tool", tool_call_id="m2", content="b"),
        _single_tool_assistant("tc_3"),
        Message(role="tool", tool_call_id="tc_3", content="c"),
    ]
    out = inject_tool_batching_tail(non_consec, "glm-5.3", provider_name="custom_glm")
    assert all("TOOL CALL EFFICIENCY" not in str(m.content or "") for m in out)


# ── RC-1: GLM Language Forcing Prefix Stability ──────────────────────────────


def test_rc1_glm_language_forcing_turn1_static_vs_mid_session_safe():
    # Turn 1 Vietnamese -> stable static system injection
    t1_vi = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Hãy kiểm tra lỗi kết nối máy chủ này giúp tôi."),
    ]
    out_t1 = inject_glm_language_forcing(t1_vi, "glm-5.3")
    assert len(_sys_prefix_dump(out_t1)) == 2
    assert "[BSL GLM Language Forcing]" in str(out_t1[1].content)

    # Mid-session English -> Vietnamese (<16k): MUST NOT add a system message
    mid_small = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Inspect auth.py and list issues."),
        Message(role="assistant", content="Found 2 issues."),
        Message(role="user", content="Hãy sửa lỗi xác thực người dùng này ngay nhé."),
    ]
    out_mid_small = inject_glm_language_forcing(mid_small, "glm-5.3")
    assert len(_sys_prefix_dump(out_mid_small)) == 1
    assert out_mid_small[-1].role == "user"
    assert "[BSL GLM Language Forcing]" in str(out_mid_small[-1].content)

    # Mid-session English -> Vietnamese (>=16k): skip completely to preserve KV cache
    mid_large = [
        Message(role="system", content="Sys"),
        Message(role="user", content="Inspect repo " + ("a" * 70_000)),
        Message(role="assistant", content="Done."),
        Message(role="user", content="Hãy giải thích nguyên nhân gốc rễ nhé."),
    ]
    out_mid_large = inject_glm_language_forcing(mid_large, "glm-5.3")
    assert len(_sys_prefix_dump(out_mid_large)) == 1
    assert all("[BSL GLM Language Forcing]" not in str(m.content or "") for m in out_mid_large)


# ── RC-2: Edit-Safe view_file Dedup ──────────────────────────────────────────


def _vf_call(path: str, start=None, end=None):
    args = {"AbsolutePath": path}
    if start is not None:
        args["StartLine"] = start
    if end is not None:
        args["EndLine"] = end
    return {"functionCall": {"name": "view_file", "args": args}}


def _vf_resp(text: str):
    return {"functionResponse": {"name": "view_file", "response": {"result": text}}}


def _tool_call(name: str, args: dict):
    return {"functionCall": {"name": name, "args": args}}


def _tool_resp(name: str, result: str = "ok"):
    return {"functionResponse": {"name": name, "response": {"result": result}}}


def test_rc2_dedup_viewfile_preserves_post_edit_reads_and_dedups_re_reads():
    req = {
        "tools": [{"functionDeclarations": [{"name": "view_file"}, {"name": "edit_file"}]}],
        "contents": [
            {"role": "model", "parts": [_vf_call("D:\\Projects\\app.py")]},
            {"role": "user", "parts": [_vf_resp("v1")]},
            # Mutate the same file using forward slashes & lowercase
            {"role": "model", "parts": [_tool_call("edit_file", {"TargetFile": "d:/projects/app.py"})]},
            {"role": "user", "parts": [_tool_resp("edit_file", "edited")]},
            # Post-edit read MUST be preserved!
            {"role": "model", "parts": [_vf_call("D:\\Projects\\app.py")]},
            {"role": "user", "parts": [_vf_resp("v2_updated")]},
            # Redundant 2nd post-edit read with identical content & NO intervening edit -> stripped!
            {"role": "model", "parts": [_vf_call("D:\\Projects\\app.py")]},
            {"role": "user", "parts": [_vf_resp("v2_updated")]},
        ],
    }
    out, stats = dedup_viewfile_pairs(copy.deepcopy(req))
    assert stats["duplicates_removed"] == 1
    vf_results = [
        p["functionResponse"]["response"]["result"]
        for c in out["contents"]
        for p in c.get("parts", [])
        if isinstance(p, dict)
        and "functionResponse" in p
        and p["functionResponse"].get("name") == "view_file"
    ]
    assert vf_results == ["v1", "v2_updated"]

    # End-to-end adapter integrity: zero orphan tool_call_ids
    openai_body = gemini_request_to_openai(out, "glm-5.3")
    declared = set()
    for msg in openai_body["messages"]:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                declared.add(tc["id"])
        elif msg.get("role") == "tool":
            assert msg["tool_call_id"] in declared


def test_rc2_dedup_viewfile_invalidates_on_apply_patch_only_for_patched_file():
    req = {
        "tools": [{"functionDeclarations": [{"name": "view_file"}, {"name": "apply_patch"}]}],
        "contents": [
            {"role": "model", "parts": [_vf_call("/tmp/a.py"), _vf_call("/tmp/b.py")]},
            {"role": "user", "parts": [_vf_resp("a1"), _vf_resp("b1")]},
            {
                "role": "model",
                "parts": [
                    _tool_call(
                        "apply_patch",
                        {"patch": "*** Begin Patch\n*** Update File: /tmp/a.py\n@@\n-old\n+new\n*** End Patch"},
                    )
                ],
            },
            {"role": "user", "parts": [_tool_resp("apply_patch", "patched")]},
            # a.py was mutated -> kept; b.py was untouched with identical content -> deduped!
            {"role": "model", "parts": [_vf_call("/tmp/a.py"), _vf_call("/tmp/b.py")]},
            {"role": "user", "parts": [_vf_resp("a2"), _vf_resp("b1")]},
        ],
    }
    out, stats = dedup_viewfile_pairs(copy.deepcopy(req))
    assert stats["duplicates_removed"] == 1
    vf_results = [
        p["functionResponse"]["response"]["result"]
        for c in out["contents"]
        for p in c.get("parts", [])
        if isinstance(p, dict)
        and "functionResponse" in p
        and p["functionResponse"].get("name") == "view_file"
    ]
    assert vf_results == ["a1", "b1", "a2"]


def test_rc2_dedup_viewfile_invalidates_on_mutating_shell_but_keeps_readonly_shell():
    req = {
        "tools": [{"functionDeclarations": [{"name": "view_file"}, {"name": "run_command"}]}],
        "contents": [
            {"role": "model", "parts": [_vf_call("/tmp/app.py")]},
            {"role": "user", "parts": [_vf_resp("v1")]},
            # Pure read-only shell command -> does NOT invalidate seen
            {"role": "model", "parts": [_tool_call("run_command", {"CommandLine": "git status"})]},
            {"role": "user", "parts": [_tool_resp("run_command", "clean")]},
            # Redundant identical read after RO shell -> deduped
            {"role": "model", "parts": [_vf_call("/tmp/app.py")]},
            {"role": "user", "parts": [_vf_resp("v1")]},
            # Potentially mutating shell command -> invalidates seen
            {"role": "model", "parts": [_tool_call("run_command", {"CommandLine": "python scripts/fix.py"})]},
            {"role": "user", "parts": [_tool_resp("run_command", "updated")]},
            # Post-script read MUST be preserved!
            {"role": "model", "parts": [_vf_call("/tmp/app.py")]},
            {"role": "user", "parts": [_vf_resp("v2_after_shell")]},
        ],
    }
    out, stats = dedup_viewfile_pairs(copy.deepcopy(req))
    assert stats["duplicates_removed"] == 1
    vf_results = [
        p["functionResponse"]["response"]["result"]
        for c in out["contents"]
        for p in c.get("parts", [])
        if isinstance(p, dict)
        and "functionResponse" in p
        and p["functionResponse"].get("name") == "view_file"
    ]
    assert vf_results == ["v1", "v2_after_shell"]


# ── Pillar 4B: Stepped Block-Aligned Observation Masking ─────────────────────


def _build_heavy_tool_history(num_tool_turns: int, payload_chars: int = 8000):
    msgs = [
        Message(role="system", content="System contract."),
        Message(role="user", content="Initial user goal."),
    ]
    for i in range(num_tool_turns):
        tid = f"call_{i}"
        msgs.append(_single_tool_assistant(tid, "run_command"))
        msgs.append(
            Message(
                role="tool",
                tool_call_id=tid,
                content=f"TURN_{i}_OUTPUT: " + (f"line_{i}_data " * (payload_chars // 12)),
            )
        )
    msgs.append(Message(role="user", content="Continue analysis"))
    return msgs


def test_pillar4b_stepped_masking_noop_below_180k_and_cache_stable_above_180k():
    # 1. Below 180k -> strictly zero mutation
    small_msgs = _build_heavy_tool_history(10, payload_chars=3000)
    small_req = ChatCompletionRequest(model="claude-sonnet-4-6", messages=copy.deepcopy(small_msgs))
    out_small = apply_stepped_observation_masking(small_req, tools_config={})
    assert [m.model_dump() for m in out_small.messages] == [m.model_dump() for m in small_msgs]

    # 2. Above 180k calibrated tokens:
    #    30 tool turns * 2 + 3 = 63 messages -> raw_cutoff = 63 - 24 = 39 -> block-aligned cutoff_idx = 24
    #    Wait: with 30 * 16,000 chars = 480k chars -> raw /4 = 120k -> calibrated *1.75 = ~210k > 180k!
    heavy_msgs = _build_heavy_tool_history(30, payload_chars=16_000)
    req_t1 = ChatCompletionRequest(model="claude-sonnet-4-6", messages=copy.deepcopy(heavy_msgs))
    out_t1 = apply_stepped_observation_masking(
        req_t1,
        tools_config={"stepped_mask_threshold_tokens": STEPPED_MASK_THRESHOLD_TOKENS},
    )
    assert len(out_t1.messages) == len(heavy_msgs)
    # System & first user preserved verbatim
    assert out_t1.messages[0].content == "System contract."
    assert out_t1.messages[1].content == "Initial user goal."
    # Old tool outputs (< cutoff_idx=24) masked deterministically
    masked_old = [
        m for idx, m in enumerate(out_t1.messages)
        if idx < 24 and m.role == "tool" and "[BSL Stepped Observation Mask:" in str(m.content)
    ]
    assert len(masked_old) >= 10
    # Recent tool outputs (>= 24) untouched
    recent_unmasked = [
        m for idx, m in enumerate(out_t1.messages)
        if idx >= 24 and m.role == "tool" and "[BSL Stepped Observation Mask:" not in str(m.content)
    ]
    assert len(recent_unmasked) >= 15

    # 3. Cache stability across consecutive turns BEFORE next 24-message step:
    #    Appending 2 messages -> len = 65 -> raw_cutoff = 41 -> cutoff_idx STILL 24!
    #    Prefix [:63] MUST be 100% byte-for-byte identical to out_t1!
    heavy_msgs_next = copy.deepcopy(heavy_msgs) + [
        _single_tool_assistant("call_next", "run_command"),
        Message(role="tool", tool_call_id="call_next", content="fresh output"),
    ]
    req_t2 = ChatCompletionRequest(model="claude-sonnet-4-6", messages=heavy_msgs_next)
    out_t2 = apply_stepped_observation_masking(
        req_t2,
        tools_config={"stepped_mask_threshold_tokens": STEPPED_MASK_THRESHOLD_TOKENS},
    )
    dump_t1 = json.dumps([m.model_dump() for m in out_t1.messages], sort_keys=True)
    dump_t2_prefix = json.dumps([m.model_dump() for m in out_t2.messages[: len(heavy_msgs)]], sort_keys=True)
    assert dump_t2_prefix == dump_t1, "Prefix MUST remain byte-identical between discrete step boundaries!"

    # 4. Kill switch respected
    req_off = ChatCompletionRequest(model="claude-sonnet-4-6", messages=copy.deepcopy(heavy_msgs))
    out_off = apply_stepped_observation_masking(
        req_off,
        tools_config={"stepped_observation_masking": False},
    )
    assert [m.model_dump() for m in out_off.messages] == [m.model_dump() for m in heavy_msgs]


# ─── Full-Stack Wire E2E Harness Tests (through real app.main HTTP handlers) ───


class _WireChunkStream:
    def __init__(self, *chunks: bytes):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        return None


class _WireCapturingClient:
    """Captures exact raw HTTP JSON wire bytes sent upstream by app.main."""

    def __init__(self):
        self.raw_bodies: list[bytes] = []
        self.payloads: list[dict] = []

    def build_request(self, method, url, **kwargs):
        import httpx

        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        import httpx

        raw = bytes(request.content)
        self.raw_bodies.append(raw)
        payload = json.loads(raw.decode("utf-8"))
        self.payloads.append(payload)
        chunk = (
            'data: {"id":"cmpl-wire","object":"chat.completion.chunk","model":"'
            + str(payload.get("model", "m"))
            + '","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            + "data: [DONE]\n\n"
        ).encode("utf-8")
        return httpx.Response(200, request=request, stream=_WireChunkStream(chunk))


def _install_wire_router(monkeypatch, cfg, client):
    import builtins
    import io
    import app.config_state as cs
    import app.main as main

    real_open = builtins.open

    def open_without_forensics(path, *args, **kwargs):
        if str(path).replace("\\", "/").endswith(".brain/logs/outbound_upstream.jsonl"):
            return io.StringIO()
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_without_forensics)
    cs.replace_config(cfg)
    monkeypatch.setattr(main, "_get_client_for_proxy", lambda *_args: client)
    monkeypatch.setattr(main, "get_breaker", lambda: None)
    monkeypatch.setattr(main.obs, "log_request_start", lambda **kwargs: "req-v7-wire")
    monkeypatch.setattr(main.obs, "log_request", lambda **kwargs: None)
    return main


def _wire_cfg(provider_id: str = "openai", model_id: str = "claude-sonnet-4-6", tools_cfg: dict | None = None):
    return {
        "settings": {"combo_infinite_retry": False},
        "error_prevention": {"enabled": False},
        "tools": {
            "output_thinking_squeeze": False,
            "caching_static_sort": True,
            **(tools_cfg or {}),
        },
        "providers": {
            provider_id: {
                "type": "custom",
                "format": "openai",
                "connections": [
                    {"enabled": True, "api_key": "k-wire-test", "base_url": "https://wire.invalid/v1"},
                ],
                "models": [
                    {"id": model_id, "enabled": True, "thinking": "off"},
                ],
            },
        },
        "combos": [{
            "alias": "v7-wire-target",
            "strategy": "fallback",
            "chain": [{"provider": provider_id, "model": model_id}],
        }],
        "aliases": {},
    }


def test_v7_wire_e2e_10turn_native_cache_prefix_byte_identical(monkeypatch):
    """Full-stack wire test through app.main._process_chat_completion:
    10 sequential single-tool turns on a native KV-cache provider MUST produce
    100% byte-identical upstream wire message prefixes with ZERO mid-session
    system-prompt hoists."""
    import asyncio

    client = _WireCapturingClient()
    main = _install_wire_router(monkeypatch, _wire_cfg("openai", "claude-sonnet-4-6"), client)

    async def _run():
        msgs = [
            {"role": "system", "content": "BSL Static System Contract " * 25},
            {"role": "user", "content": "Audit all token efficiency paths."},
        ]
        for turn in range(1, 11):
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": f"call_{turn}",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": f'{{"path":"f{turn}.py"}}'},
                }],
            })
            msgs.append({"role": "tool", "tool_call_id": f"call_{turn}", "content": f"file_body_{turn} " * 40})
            resp = await main._process_chat_completion(
                {"model": "v7-wire-target", "messages": copy.deepcopy(msgs), "stream": True},
                client_wants_anthropic=False,
                client_wants_gemini=False,
            )
            async for _ in resp.body_iterator:
                pass

    asyncio.run(_run())
    assert len(client.payloads) == 10
    for idx in range(1, 10):
        prev_msgs = client.payloads[idx - 1]["messages"]
        curr_msgs = client.payloads[idx]["messages"]
        assert not any(
            m.get("role") == "system" and "EFFICIENCY ALERT" in str(m.get("content", ""))
            for m in curr_msgs
        ), f"Turn {idx + 1} illegally hoisted EFFICIENCY ALERT into system prefix!"
        assert curr_msgs[: len(prev_msgs)] == prev_msgs, (
            f"Turn {idx + 1} broke byte-exact KV-cache wire prefix against Turn {idx}!"
        )


def test_v7_wire_e2e_stepped_masking_above_180k_and_prefix_stability(monkeypatch):
    """Full-stack wire test through app.main._process_chat_completion:
    >= 180k token payload is masked on the actual upstream HTTP wire with >= 30%
    wire byte savings, zero orphan tool_call_ids, and byte-identical prefix on Turn N+1."""
    import asyncio

    client = _WireCapturingClient()
    main = _install_wire_router(monkeypatch, _wire_cfg("openai", "claude-sonnet-4-6"), client)

    heavy = [
        {"role": "system", "content": "Static System Contract."},
        {"role": "user", "content": "Initial user task."},
    ]
    for i in range(30):
        heavy.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": f"wire_call_{i}",
                "type": "function",
                "function": {"name": "run_command", "arguments": "{}"},
            }],
        })
        heavy.append({
            "role": "tool",
            "tool_call_id": f"wire_call_{i}",
            "content": f"WIRE_OUT_{i} " + ("log_payload_data " * 1200),
        })
    heavy.append({"role": "user", "content": "Synthesize."})
    raw_unmasked_bytes = len(json.dumps({"model": "claude-sonnet-4-6", "messages": heavy}).encode("utf-8"))

    heavy_next = copy.deepcopy(heavy) + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "wire_call_next",
                "type": "function",
                "function": {"name": "run_command", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "wire_call_next", "content": "short tail output"},
    ]

    async def _run():
        for payload_msgs in (heavy, heavy_next):
            resp = await main._process_chat_completion(
                {"model": "v7-wire-target", "messages": payload_msgs, "stream": True},
                client_wants_anthropic=False,
                client_wants_gemini=False,
            )
            async for _ in resp.body_iterator:
                pass

    asyncio.run(_run())
    assert len(client.payloads) == 2
    wire_t1_bytes = len(client.raw_bodies[0])
    assert wire_t1_bytes < raw_unmasked_bytes * 0.70, (
        f"Expected >= 30% wire byte reduction above 180k tok, got {wire_t1_bytes} vs {raw_unmasked_bytes}"
    )

    m1 = client.payloads[0]["messages"]
    m2 = client.payloads[1]["messages"]
    # Verify exact tool_call_id pairing on wire
    tc_ids = [
        tc["id"]
        for m in m1
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    ]
    tr_ids = [m["tool_call_id"] for m in m1 if m.get("role") == "tool"]
    assert tc_ids == tr_ids
    # Verify prefix byte-identity between discrete 24-message step boundaries
    assert m2[: len(m1)] == m1, "Consecutive turn within block boundary broke wire KV-cache prefix!"


def test_v7_wire_e2e_gemini_chat_completions_dedup_viewfile_with_edit_and_shell(monkeypatch):
    """Full-stack wire test through app.main.chat_completions (Gemini envelope):
    verifies pre-edit duplicate view_file is stripped on the outbound OpenAI wire,
    while post-edit AND post-shell-mutation view_file reads survive with balanced IDs."""
    import asyncio
    from starlette.requests import Request

    client = _WireCapturingClient()
    main = _install_wire_router(monkeypatch, _wire_cfg("openai", "claude-sonnet-4-6"), client)

    gemini_envelope = {
        "model": "v7-wire-target",
        "userAgent": "antigravity/hub/2.33.0",
        "request": {
            "tools": [{"functionDeclarations": [{"name": "view_file"}, {"name": "edit_file"}, {"name": "run_command"}]}],
            "contents": [
                {"role": "user", "parts": [{"text": "Update app.py"}]},
                {"role": "model", "parts": [_vf_call("D:/repo/app.py")]},
                {"role": "user", "parts": [_vf_resp("v1_initial_content")]},
                {"role": "model", "parts": [_vf_call("D:/repo/app.py")]},
                {"role": "user", "parts": [_vf_resp("v1_initial_content")]},
                {"role": "model", "parts": [{"functionCall": {"name": "edit_file", "args": {"Path": "D:/repo/app.py"}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "edit_file", "response": {"ok": True}}}]},
                {"role": "model", "parts": [_vf_call("D:/repo/app.py")]},
                {"role": "user", "parts": [_vf_resp("v2_after_edit_must_survive")]},
                {"role": "model", "parts": [{"functionCall": {"name": "run_command", "args": {"CommandLine": "python mutate.py"}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "run_command", "response": {"stdout": "rewrote app.py"}}}]},
                {"role": "model", "parts": [_vf_call("D:/repo/app.py")]},
                {"role": "user", "parts": [_vf_resp("v3_after_shell_must_survive")]},
                # Retry after transient read error on cfg.py -> BOTH error and recovered read MUST survive on wire!
                {"role": "model", "parts": [_vf_call("D:/repo/cfg.py")]},
                {"role": "user", "parts": [_vf_resp("transient read error")]},
                {"role": "model", "parts": [_vf_call("D:/repo/cfg.py")]},
                {"role": "user", "parts": [_vf_resp("v4_retry_recovered_cfg")]},
                # External modification on ext.py (no tool edit) -> updated content MUST survive on wire!
                {"role": "model", "parts": [_vf_call("D:/repo/ext.py")]},
                {"role": "user", "parts": [_vf_resp("v5_ext_rev1")]},
                {"role": "model", "parts": [_vf_call("D:/repo/ext.py")]},
                {"role": "user", "parts": [_vf_resp("v5_ext_rev2_updated")]},
            ],
        },
    }
    raw_req = json.dumps(gemini_envelope).encode("utf-8")

    async def _run():
        delivered = False

        async def receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": raw_req, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        req = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "scheme": "http",
                "server": ("127.0.0.1", 6969),
                "client": ("127.0.0.1", 51000),
            },
            receive,
        )
        resp = await main.chat_completions(req)
        async for _ in resp.body_iterator:
            pass

    asyncio.run(_run())
    assert len(client.payloads) == 1
    wire_str = client.raw_bodies[0].decode("utf-8")
    assert wire_str.count("v1_initial_content") == 1, "Pre-edit identical duplicate leaked onto wire!"
    assert "v2_after_edit_must_survive" in wire_str, "Post-edit fresh read was wrongly stripped on wire!"
    assert "v3_after_shell_must_survive" in wire_str, "Post-shell fresh read was wrongly stripped on wire!"
    assert "v4_retry_recovered_cfg" in wire_str, "Recovered retry read after transient error was dropped on wire!"
    assert "v5_ext_rev1" in wire_str and "v5_ext_rev2_updated" in wire_str, "External file change was dropped on wire!"

    wire_msgs = client.payloads[0]["messages"]
    tc_ids = [
        tc["id"]
        for m in wire_msgs
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
    ]
    tr_ids = [m["tool_call_id"] for m in wire_msgs if m.get("role") == "tool"]
    assert tc_ids == tr_ids, f"Orphan tool_call_ids on upstream wire: {tc_ids} != {tr_ids}"
