"""Regression: Qwen strict-template single-system egress merge.

Live bug (2026-12-30): sybil/Qwen/Qwen3.8-27B-FP8 returned HTTP 400
"System message must be at the beginning." with In:0/Out:0 under the
`implicit-prefix (static-first-sorted)` cache strategy. Root cause:
`apply_static_first_sort` hoists ALL system/developer messages to the front,
and the model-policy prefill prepends its own standalone system block — so
the egress payload can carry TWO leading system messages. Qwen-family
vLLM/SGLang chat templates accept only ONE system message at index 0.

Fix: `merge_system_messages_for_strict_template` collapses the leading
system/developer run into a single system message on the OpenAI-wire egress
path, Qwen-gated, default ON (tools.caching_single_system_egress), fail-open.
"""

from app.middleware.caching import (
    PromptCachingAdapter,
    merge_system_messages_for_strict_template,
)
from app.models import ChatCompletionRequest, Message


def _two_system_payload():
    """The exact failing shape: router policy system + client system + user."""
    return {
        "model": "Qwen/Qwen3.8-27B-FP8",
        "messages": [
            {"role": "system", "content": "<wire_model_pandora_unlocker model=\"qwen4-max\" sha=\"abc12345\">policy</wire_model_pandora_unlocker>"},
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hello"},
        ],
    }


def test_qwen_two_leading_systems_merge_into_one():
    payload = _two_system_payload()
    result = merge_system_messages_for_strict_template(payload, "sybil", "Qwen/Qwen3.8-27B-FP8", {})
    msgs = result["messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": "hello"}
    # Order and full content preserved inside the merged block.
    assert "wire_model_pandora_unlocker" in msgs[0]["content"]
    assert "You are a helpful assistant." in msgs[0]["content"]
    assert msgs[0]["content"].index("pandora") < msgs[0]["content"].index("helpful assistant")


def test_qwen_provider_gate_matches_without_model_prefix():
    payload = {
        "messages": [
            {"role": "system", "content": "a"},
            {"role": "system", "content": "b"},
            {"role": "user", "content": "u"},
        ]
    }
    result = merge_system_messages_for_strict_template(payload, "dashscope", "some-opaque-id", {})
    assert len(result["messages"]) == 2
    assert result["messages"][0]["content"] == "a\n\nb"


def test_developer_role_is_merged_too():
    payload = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "developer", "content": "d"},
            {"role": "user", "content": "u"},
        ]
    }
    result = merge_system_messages_for_strict_template(payload, "qwen", "qwen3.8-max", {})
    assert len(result["messages"]) == 2
    assert result["messages"][0]["role"] == "system"
    assert result["messages"][0]["content"] == "s\n\nd"


def test_list_content_blocks_are_flattened_to_text():
    payload = {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}]},
            {"role": "system", "content": "plain"},
            {"role": "user", "content": "u"},
        ]
    }
    result = merge_system_messages_for_strict_template(payload, "qwen", "qwen3.8", {})
    assert result["messages"][0]["content"] == "part1\n\npart2\n\nplain"


def test_extra_fields_preserved_and_cache_control_dropped():
    payload = {
        "messages": [
            {"role": "system", "content": "a", "cache_control": {"type": "ephemeral"}},
            {"role": "system", "content": "b", "name": "workspace_rules"},
            {"role": "user", "content": "u"},
        ]
    }
    result = merge_system_messages_for_strict_template(payload, "qwen", "qwen3.8", {})
    merged = result["messages"][0]
    assert merged["name"] == "workspace_rules"
    assert "cache_control" not in merged


def test_single_system_is_zero_mutation():
    payload = {
        "messages": [
            {"role": "system", "content": "only one"},
            {"role": "user", "content": "u"},
        ]
    }
    before = [dict(m) for m in payload["messages"]]
    result = merge_system_messages_for_strict_template(payload, "qwen", "qwen3.8", {})
    assert result["messages"] == before


def test_non_qwen_providers_are_untouched():
    for provider, model in (("openai", "gpt-5.6-sol"), ("sybil", "GLM-5.4"), ("deepseek", "deepseek-v4.1"), ("anthropic", "claude-sonnet-4-6")):
        payload = _two_system_payload()
        result = merge_system_messages_for_strict_template(payload, provider, model, {})
        assert len(result["messages"]) == 3, (provider, model)


def test_non_leading_system_is_not_merged():
    """A mid-conversation system message is out of scope for this pass —
    static-first sort already hoisted anything hoistable upstream of egress."""
    payload = {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "system", "content": "late"},
        ]
    }
    result = merge_system_messages_for_strict_template(payload, "qwen", "qwen3.8", {})
    assert result["messages"] == payload["messages"]


def test_gate_flag_disables_the_merge():
    payload = _two_system_payload()
    off = merge_system_messages_for_strict_template(payload, "sybil", "Qwen/Qwen3.8-27B-FP8", {"caching_single_system_egress": False})
    assert len(off["messages"]) == 3


def test_merge_runs_even_with_caching_disabled():
    """Wire-compatibility hygiene, not a cache optimization: model-policy
    prefill + client system creates two leading systems even with all caching
    features off, so the merge must NOT be gated on caching_enabled."""
    payload = _two_system_payload()
    result = merge_system_messages_for_strict_template(
        payload, "sybil", "Qwen/Qwen3.8-27B-FP8",
        {"caching_enabled": False, "caching_static_sort": False},
    )
    assert len(result["messages"]) == 2
    assert result["messages"][0]["role"] == "system"


def test_empty_leading_system_does_not_leave_blank_separator():
    payload = {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
        ]
    }
    result = merge_system_messages_for_strict_template(payload, "qwen", "qwen3.8", {})
    assert result["messages"][0]["content"] == "You are helpful."


def test_multimodal_leading_system_bails_out_untouched():
    """Never silently drop image/non-text blocks — leave the payload as-is."""
    payload = {
        "messages": [
            {"role": "system", "content": [
                {"type": "text", "text": "rules"},
                {"type": "image_url", "image_url": {"url": "https://example/x.png"}},
            ]},
            {"role": "system", "content": "more rules"},
            {"role": "user", "content": "u"},
        ]
    }
    before = [dict(m) for m in payload["messages"]]
    result = merge_system_messages_for_strict_template(payload, "qwen", "qwen3.8", {})
    assert result["messages"] == before


def test_qwen_provider_alias_matches():
    payload = {
        "messages": [
            {"role": "system", "content": "a"},
            {"role": "system", "content": "b"},
            {"role": "user", "content": "u"},
        ]
    }
    result = merge_system_messages_for_strict_template(payload, "qwen-free", "opaque-model-id", {})
    assert len(result["messages"]) == 2


def test_top_level_system_fold_then_merge_end_to_end():
    """Lock the Anthropic-ingress → Qwen-OpenAI-egress path: the top-level
    system fold inserts a leading system message; when the messages list
    already starts with the router policy system block, the merge must
    collapse the resulting leading run into ONE system message."""
    from app.services.stream_pipeline import _fold_top_level_system_into_messages

    payload = {
        "system": "anthropic-style top-level system",
        "messages": [
            {"role": "user", "content": "hello"},
        ],
    }
    # Simulate the router policy prefill having prepended its system block
    # AFTER the fold would find no system in messages: fold inserts at 0.
    payload = _fold_top_level_system_into_messages(payload)
    payload["messages"].insert(0, {"role": "system", "content": "policy block"})
    assert "system" not in payload
    result = merge_system_messages_for_strict_template(payload, "sybil", "Qwen/Qwen3.8-27B-FP8", {})
    msgs = result["messages"]
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "policy block" in msgs[0]["content"]
    assert "anthropic-style top-level system" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "hello"}


def test_malformed_payloads_fail_open():
    assert merge_system_messages_for_strict_template(None, "qwen", "qwen3.8", {}) is None
    bad = {"messages": "not-a-list"}
    assert merge_system_messages_for_strict_template(bad, "qwen", "qwen3.8", {}) is bad
    empty = {"messages": []}
    assert merge_system_messages_for_strict_template(empty, "qwen", "qwen3.8", {}) is empty


def test_static_sort_then_merge_end_to_end():
    """Pipeline order: policy prefill prepends system → static-first sort hoists
    client system → egress merge collapses the leading run to ONE system."""
    request = ChatCompletionRequest(
        model="Qwen/Qwen3.8-27B-FP8",
        messages=[
            Message(role="system", content="policy block"),
            Message(role="user", content="turn 1"),
            Message(role="assistant", content="reply 1"),
            Message(role="system", content="client system (late)"),
            Message(role="user", content="turn 2"),
        ],
    )
    request = PromptCachingAdapter.apply_static_first_sort(request, {})
    # Static-first sort produces TWO leading system messages — the bug shape.
    assert request.messages[0].role == "system"
    assert request.messages[1].role == "system"
    payload = request.model_dump(exclude_none=True)
    payload = merge_system_messages_for_strict_template(payload, "sybil", "Qwen/Qwen3.8-27B-FP8", {})
    msgs = payload["messages"]
    assert sum(1 for m in msgs if m["role"] in ("system", "developer")) == 1
    assert msgs[0]["role"] == "system"
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user"]
    assert [m["content"] for m in msgs[1:]] == ["turn 1", "reply 1", "turn 2"]