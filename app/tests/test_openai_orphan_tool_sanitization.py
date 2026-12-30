"""Tests for OpenAI-egress orphan tool-message and typeless content-part hygiene.

Live forensics (2026-12-01) against `numesai/uniboshi/kimi-k3-abliterated-v1:free`:
- Clean user prompts and properly paired `assistant.tool_calls` + `role: "tool"`
  turns return HTTP 200.
- Any orphaned `role: "tool"` message (no matching preceding `assistant.tool_calls[].id`)
  or list-content dict with `{"text": "..."}` missing `"type": "text"` crashes the
  upstream chat-template parser and produces Cloudflare `502: Bad gateway`.
"""

import asyncio
import builtins
import io
import json

import httpx
import app.config_state as cs
import app.main as main


class _RecordingClient:
    def __init__(self):
        self.payload = None

    def build_request(self, method, url, **kwargs):
        return httpx.Request(method, url, **kwargs)

    async def send(self, request, stream=False):
        self.payload = json.loads(request.content)
        return httpx.Response(
            200,
            request=request,
            json={"id": "chatcmpl-test", "choices": [{"message": {"content": "ok"}}]},
        )


def _block_forensics(monkeypatch):
    real_open = builtins.open

    def open_without_forensics(path, *args, **kwargs):
        if str(path).replace("\\", "/").endswith(".brain/logs/outbound_upstream.jsonl"):
            return io.StringIO()
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", open_without_forensics)


def test_paired_tool_messages_are_zero_mutation_noop():
    payload = {
        "model": "uniboshi/kimi-k3-abliterated-v1:free",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Run ping"}]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "pong"},
            {"role": "user", "content": "Thanks"},
        ],
    }
    out = main._sanitize_openai_egress_messages(payload)
    assert out is payload


def test_orphan_tool_messages_degraded_to_user_preserving_paired():
    payload = {
        "model": "uniboshi/kimi-k3-abliterated-v1:free",
        "messages": [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Hi"},
            {"role": "tool", "tool_call_id": "call_orphan_1", "name": "read_file", "content": "orphan output"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_valid_1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_valid_1", "content": "pong"},
            {"role": "tool", "tool_call_id": "call_orphan_2", "content": [{"text": "chunk"}]},
        ],
    }
    out = main._sanitize_openai_egress_messages(payload)
    assert out is not payload
    msgs = out["messages"]
    assert len(msgs) == 6
    # First orphan degraded to user without tool_call_id/name
    assert msgs[2]["role"] == "user"
    assert "tool_call_id" not in msgs[2]
    assert "name" not in msgs[2]
    assert "[tool_result name=read_file id=call_orphan_1]" in msgs[2]["content"]
    assert "orphan output" in msgs[2]["content"]
    # Valid paired tool message preserved verbatim
    assert msgs[4] == {"role": "tool", "tool_call_id": "call_valid_1", "content": "pong"}
    # Second orphan with list content degraded & typeless part fixed
    assert msgs[5]["role"] == "user"
    assert msgs[5]["content"][0] == {"type": "text", "text": "[tool_result id=call_orphan_2]"}
    assert msgs[5]["content"][1] == {"type": "text", "text": "chunk"}


def test_typeless_text_part_backfilled_on_user_message():
    payload = {
        "model": "uniboshi/kimi-k3-abliterated-v1:free",
        "messages": [
            {"role": "user", "content": [{"text": "hello"}, {"type": "text", "text": "world"}]},
        ],
    }
    out = main._sanitize_openai_egress_messages(payload)
    assert out["messages"][0]["content"] == [
        {"type": "text", "text": "hello"},
        {"type": "text", "text": "world"},
    ]


def test_process_chat_completion_repairs_orphans_before_numesai_kimi_k3(monkeypatch):
    client = _RecordingClient()
    _block_forensics(monkeypatch)
    monkeypatch.setattr(main, "_get_client_for_proxy", lambda *_args: client)
    cs.replace_config({
        "tools": {
            "output_thinking_squeeze": False,
            "output_intent_driven": False,
            "caching_enabled": False,
        },
        "upstream_stream_buffer": {"enabled": False},
        "providers": {
            "numesai": {
                "type": "custom",
                "format": "openai",
                "connections": [{"enabled": True, "api_key": "test", "base_url": "https://api.numes.ai/api/v1"}],
                "models": [{"id": "uniboshi/kimi-k3-abliterated-v1:free", "enabled": True, "thinking": "high"}],
            },
        },
        "combos": [],
        "aliases": {},
    })

    resp = asyncio.run(main._process_chat_completion({
        "model": "numesai/uniboshi/kimi-k3-abliterated-v1:free",
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Continue"},
            {"role": "tool", "tool_call_id": "call_orphan_99", "content": '{"output": "prior tool output"}'},
            {"role": "user", "content": [{"text": "Now reply OK"}]},
        ],
        "stream": False,
    }))

    assert resp.status_code == 200
    assert client.payload is not None
    roles = [m["role"] for m in client.payload["messages"]]
    assert "tool" not in roles
    assert any(
        m["role"] == "user" and "[tool_result id=call_orphan_99]" in str(m.get("content", ""))
        for m in client.payload["messages"]
    )
    last_user = client.payload["messages"][-1]
    assert last_user["content"][0]["type"] == "text"
