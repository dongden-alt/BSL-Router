"""Regression: strict-gateway unsupported-field egress strip (bypassed.sh 400).

Live bug (2026-12-31): bypassed-sh/deepseek-v4.1-flash-unlocked-free returned
HTTP 400 "Request contains an unsupported field." Controlled single-field
bisect against the live gateway: thinking / prompt_cache_key / metadata /
user / store / verbosity / safety_identifier / service_tier each flip
200 -> 400 alone; stream_options / reasoning_effort / temperature / top_p
pass. Fix: opt-in per-provider `unsupported_fields` strip at OpenAI egress,
after cache-key propagation. Default: zero-mutation no-op. Fail-open.
"""

from app.services.stream_pipeline import strip_unsupported_openai_fields

REJECTED = [
    "thinking", "prompt_cache_key", "metadata", "user",
    "store", "verbosity", "safety_identifier", "service_tier",
]


def _payload():
    return {
        "model": "deepseek-v4.1-flash-unlocked-free",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "high",
        "max_tokens": 8,
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "prompt_cache_key": "client-session-key",
        "metadata": {"bsl": "x"},
        "user": "u1",
        "store": False,
        "verbosity": "medium",
        "safety_identifier": "s1",
        "service_tier": "auto",
    }


def test_strips_all_configured_fields_and_keeps_supported_ones():
    cfg = {"unsupported_fields": REJECTED}
    out = strip_unsupported_openai_fields(_payload(), cfg)
    for f in REJECTED:
        assert f not in out, f
    # Supported fields survive untouched.
    assert out["stream_options"] == {"include_usage": True}
    assert out["reasoning_effort"] == "high"
    assert out["max_tokens"] == 8
    assert out["messages"] == [{"role": "user", "content": "hi"}]


def test_absent_config_is_zero_mutation():
    p = _payload()
    assert strip_unsupported_openai_fields(p, {}) is p
    assert strip_unsupported_openai_fields(p, {"name": "x"}) is p
    assert strip_unsupported_openai_fields(p, None) is p


def test_empty_list_is_zero_mutation():
    p = _payload()
    assert strip_unsupported_openai_fields(p, {"unsupported_fields": []}) is p


def test_no_matching_fields_is_zero_mutation():
    p = {"model": "m", "messages": [], "stream": True}
    assert strip_unsupported_openai_fields(p, {"unsupported_fields": REJECTED}) is p


def test_only_listed_fields_are_stripped():
    p = _payload()
    out = strip_unsupported_openai_fields(p, {"unsupported_fields": ["prompt_cache_key"]})
    assert "prompt_cache_key" not in out
    assert out["thinking"] == p["thinking"]
    assert out["user"] == "u1"


def test_malformed_inputs_fail_open():
    assert strip_unsupported_openai_fields(None, {"unsupported_fields": REJECTED}) is None
    p = _payload()
    assert strip_unsupported_openai_fields(p, {"unsupported_fields": "not-a-list"}) is p
    assert strip_unsupported_openai_fields(p, {"unsupported_fields": [1, None]}) is p


def test_original_payload_not_mutated():
    p = _payload()
    out = strip_unsupported_openai_fields(p, {"unsupported_fields": REJECTED})
    assert out is not p
    assert "prompt_cache_key" in p  # caller's dict untouched


def test_live_bypassed_sh_config_shape():
    """Lock the exact live config list so a config edit cannot silently
    re-arm the 400 (config.yaml is gitignored; this is the tracked guard)."""
    cfg = {"unsupported_fields": [
        "thinking", "prompt_cache_key", "metadata", "user",
        "store", "verbosity", "safety_identifier", "service_tier",
    ]}
    out = strip_unsupported_openai_fields(_payload(), cfg)
    assert set(out.keys()) == {"model", "messages", "stream", "stream_options", "reasoning_effort", "max_tokens"}


def test_strip_survives_deepseek_single_writer_reinjection():
    """Ordering regression (reviewer catch, 2026-12-31): the DeepSeek family
    contract (always_applies=True) re-injects `thinking` AFTER an early
    egress strip whenever effort is explicit. The strip MUST run at the
    final wire boundary — exercise the real resolve_thinking writer, then
    strip, and assert the wire body is clean while reasoning_effort (which
    the live gateway accepts) survives."""
    from app.compat.families import resolve_thinking

    cfg = {
        "format": "openai",
        "unsupported_fields": [
            "thinking", "prompt_cache_key", "metadata", "user",
            "store", "verbosity", "safety_identifier", "service_tier",
        ],
    }
    payload = {
        "model": "deepseek-v4.1-flash-unlocked-free",
        "messages": [{"role": "user", "content": "ping"}],
        "stream": True,
    }
    resolved, _prov = resolve_thinking(
        payload, "deepseek-v4.1-flash-unlocked-free", "high", wire_format="openai"
    )
    # The single writer DID inject thinking for explicit effort...
    assert "thinking" in resolved, "precondition: DeepSeek contract must inject thinking"
    # ...and the final-boundary strip removes it without touching accepted fields.
    wire = strip_unsupported_openai_fields(resolved, cfg)
    assert "thinking" not in wire
    assert wire.get("reasoning_effort") == "high"