"""Poolside Laguna family contract & UI thinking-menu parity tests."""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.compat.families import resolve_thinking


LAGUNA_IDS = [
    "crowllm/laguna-xs-2.1-uncensored:free",
    "crowllm/laguna-xs-2.1:free",
    "kilocode/poolside/laguna-s-2.1:free",
    "kilocode/poolside/laguna-xs-2.1:free",
    "aihubmix/laguna-s-2.1",
    "aihubmix/laguna-xs-2.1",
    "unorouter/laguna-xs-2.1:free",
    "poolside/laguna-m.1",
    "poolside/laguna-xs.2",
]


@pytest.mark.parametrize("f_val", LAGUNA_IDS)
@pytest.mark.parametrize("on_word", ["max", "enable", "enabled", "high", "medium", "low", "xhigh", "adaptive"])
def test_laguna_openai_on_emits_chat_template_kwargs_true(f_val, on_word):
    p, prov = resolve_thinking(
        {
            "temperature": 1.0,
            "top_p": 1.0,
            "reasoning_effort": "high",
            "thinking": {"type": "enabled"},
            "output_config": {"effort": "high"},
            "chat_template_kwargs": {"preserve_thinking": True},
        },
        f_val,
        on_word,
        wire_format="openai",
    )
    assert p["chat_template_kwargs"] == {"preserve_thinking": True, "enable_thinking": True}
    assert p["temperature"] == 1.0
    assert p["top_p"] == 1.0
    assert "enable_thinking" not in p
    assert "reasoning_effort" not in p
    assert "thinking" not in p
    assert "output_config" not in p
    assert "reasoning" not in p
    assert any(
        r.contract_id == "laguna" and r.rule == "chat_template_kwargs.enable_thinking_true"
        for r in prov.records
    )


@pytest.mark.parametrize("f_val", LAGUNA_IDS)
@pytest.mark.parametrize("off_word", ["off", "none", "false", "disable", "disabled"])
def test_laguna_openai_explicit_off_emits_chat_template_kwargs_false(f_val, off_word):
    p, prov = resolve_thinking(
        {"reasoning_effort": "max", "thinking": {"type": "enabled"}},
        f_val,
        off_word,
        wire_format="openai",
    )
    assert p["chat_template_kwargs"] == {"enable_thinking": False}
    assert "enable_thinking" not in p
    assert "reasoning_effort" not in p
    assert "thinking" not in p
    assert "output_config" not in p
    assert any(
        r.contract_id == "laguna" and r.rule == "chat_template_kwargs.enable_thinking_false"
        for r in prov.records
    )


@pytest.mark.parametrize("f_val", LAGUNA_IDS)
@pytest.mark.parametrize("unset_word", ["auto", ""])
def test_laguna_auto_leaves_payload_untouched(f_val, unset_word):
    p, prov = resolve_thinking({}, f_val, unset_word, wire_format="openai")
    assert p == {}
    assert prov.records == []


def test_laguna_anthropic_wire():
    p_on, prov_on = resolve_thinking(
        {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "max"},
        "crowllm/laguna-xs-2.1-uncensored:free",
        "max",
        wire_format="anthropic",
    )
    assert p_on["thinking"] == {"type": "enabled"}
    assert "chat_template_kwargs" not in p_on
    assert "reasoning_effort" not in p_on
    assert "output_config" not in p_on
    assert any(r.contract_id == "laguna" and r.rule == "thinking_on_anthropic" for r in prov_on.records)

    p_off, prov_off = resolve_thinking(
        {"chat_template_kwargs": {"enable_thinking": True}},
        "crowllm/laguna-xs-2.1-uncensored:free",
        "off",
        wire_format="anthropic",
    )
    assert p_off["thinking"] == {"type": "disabled"}
    assert "chat_template_kwargs" not in p_off
    assert any(r.contract_id == "laguna" and r.rule == "thinking_off_anthropic" for r in prov_off.records)


def test_openrouter_still_outranks_laguna():
    p, prov = resolve_thinking(
        {},
        "openrouter/poolside/laguna-s-2.1:free",
        "max",
        wire_format="openai",
    )
    assert p["reasoning"] == {"effort": "max", "exclude": False}
    assert "chat_template_kwargs" not in p
    assert any(r.contract_id == "openrouter" for r in prov.records)


def test_app_js_get_thinking_spec_exposes_laguna_binary_menu():
    app_js = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "static",
        "app.js",
    )
    with open(app_js, "r", encoding="utf-8") as fh:
        src = fh.read()
    m = re.search(
        r"if\s*\(/\\blaguna\\b/\.test\(id\)\)\s*return\s*\{\s*effort:\s*\[([^\]]+)\]",
        src,
    )
    assert m is not None, "getThinkingSpec missing laguna branch in app/static/app.js"
    for lvl in ("'off'", "'max'"):
        assert lvl in m.group(1)
    for bad in ("'low'", "'medium'", "'high'", "'xhigh'"):
        assert bad not in m.group(1)
