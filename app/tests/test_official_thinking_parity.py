"""
Official vendor thinking-parameter parity locks (GLM + Grok).

Authoritative mappings supplied 2026-08-20 from vendor docs. These tests
pin the Coding Plan / request-vocabulary behavior so a future edit cannot
silently re-widen a version-specific coerce path.

Run:
  python -m pytest app/tests/test_official_thinking_parity.py -v
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.compat.families import resolve_thinking

_GLM53_ACCEPTED = frozenset({"low", "high", "max"})


def _payload(**extra):
    body = {"model": "x", "messages": [], "max_tokens": 8192}
    body.update(extra)
    return body


# ─────────────────────────────────────────────────────────────────────────
# GLM-5.3 — only low/high/max accepted upstream
# ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("f_val", [
    "glm-5.3",
    "iamhc/glm-5.3",
    "hcnsec-vip/glm-5.3-anthropic",
])
@pytest.mark.parametrize("effort,expected", [
    ("none", "low"),
    ("minimal", "low"),
    ("low", "low"),
    ("medium", "high"),
    ("high", "high"),
    ("xhigh", "max"),
    ("max", "max"),
    ("garbage", "high"),
    ("banana", "high"),
    ("32k", "high"),
])
def test_glm53_effort_mapping(f_val, effort, expected):
    out, _ = resolve_thinking(_payload(), f_val, effort)
    assert out.get("thinking") == {"type": "enabled"}
    assert out.get("reasoning_effort") == expected
    assert out["reasoning_effort"] in _GLM53_ACCEPTED


@pytest.mark.parametrize("f_val", [
    "glm-5.3",
    "iamhc/glm-5.3",
    "glm-5.3-anthropic",
])
@pytest.mark.parametrize("effort", [
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "nope",
])
def test_glm53_reasoning_effort_always_in_accepted_vocab(f_val, effort):
    out, _ = resolve_thinking(_payload(), f_val, effort)
    assert out["reasoning_effort"] in _GLM53_ACCEPTED


# ─────────────────────────────────────────────────────────────────────────
# GLM-5.2 — none/minimal disable thinking; low/medium -> high; xhigh -> max
# ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("effort", ["none", "minimal"])
def test_glm52_none_minimal_disables_thinking(effort):
    out, _ = resolve_thinking(_payload(), "iamhc/glm-5.2", effort)
    assert out.get("thinking") == {"type": "disabled"}
    assert "reasoning_effort" not in out


@pytest.mark.parametrize("effort,expected", [
    ("low", "high"),
    ("medium", "high"),
    ("high", "high"),
    ("xhigh", "max"),
    ("max", "max"),
    ("garbage", "high"),
])
def test_glm52_on_thinking_effort_mapping(effort, expected):
    out, _ = resolve_thinking(_payload(), "f_val/glm-5.2", effort)
    assert out.get("thinking") == {"type": "enabled"}
    assert out.get("reasoning_effort") == expected


# ─────────────────────────────────────────────────────────────────────────
# Grok-4.6 — full vocab; unknown -> high; strip incompatible sampling
# ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_grok46_valid_effort_unchanged(effort):
    out, _ = resolve_thinking(_payload(), "xai/grok-4.6", effort)
    assert out.get("reasoning_effort") == effort


@pytest.mark.parametrize("effort", ["banana", "none", "off", "minimal", "32k"])
def test_grok46_unknown_effort_defaults_to_high(effort):
    out, _ = resolve_thinking(_payload(), "xai/grok-4.6", effort)
    assert out.get("reasoning_effort") == "high"


def test_grok46_strips_presence_frequency_stop():
    src = _payload(
        presence_penalty=0.5,
        frequency_penalty=0.25,
        stop=["\n"],
        temperature=0.7,
    )
    out, prov = resolve_thinking(src, "xai/grok-4.6", "high")
    assert "presence_penalty" not in out
    assert "frequency_penalty" not in out
    assert "stop" not in out
    # Thinking fields intact.
    assert out.get("reasoning_effort") == "high"
    # Unrelated sampling left alone.
    assert out.get("temperature") == 0.7
    # Provenance recorded for every stripped key.
    stripped = []
    for rec in prov.records:
        stripped.extend(rec.fields)
    for key in ("-presence_penalty", "-frequency_penalty", "-stop"):
        assert key in stripped, f"missing provenance for {key}: {prov.summary()}"


# ─────────────────────────────────────────────────────────────────────────
# Grok-4.5 — xhigh -> high; garbage -> high
# ─────────────────────────────────────────────────────────────────────────

def test_grok45_xhigh_coerces_to_high():
    out, _ = resolve_thinking(_payload(), "xai/grok-4.5", "xhigh")
    assert out.get("reasoning_effort") == "high"


def test_grok45_garbage_defaults_to_high():
    out, _ = resolve_thinking(_payload(), "xai/grok-4.5", "banana")
    assert out.get("reasoning_effort") == "high"


def test_grok45_strips_incompatible_params():
    out, _ = resolve_thinking(
        _payload(presence_penalty=1.0, frequency_penalty=1.0, stop="END"),
        "xai/grok-4.5",
        "medium",
    )
    assert "presence_penalty" not in out
    assert "frequency_penalty" not in out
    assert "stop" not in out
    assert out.get("reasoning_effort") == "medium"


# ─────────────────────────────────────────────────────────────────────────
# Grok-4.20-multi-agent — version parse (4,20) >= (4,6) keeps xhigh
# ─────────────────────────────────────────────────────────────────────────

def test_grok420_multi_agent_xhigh_retained():
    out, _ = resolve_thinking(_payload(), "xai/grok-4.20-multi-agent", "xhigh")
    assert out.get("reasoning_effort") == "xhigh"


# ─────────────────────────────────────────────────────────────────────────
# Hunyuan Hy3 — official sampling defaults (fill-when-absent)
# ─────────────────────────────────────────────────────────────────────────

def test_hunyuan_fills_official_sampling_when_absent():
    out, prov = resolve_thinking(_payload(), "tencent/hunyuan-hy3", "high")
    assert out.get("temperature") == 0.9
    assert out.get("top_p") == 1.0
    assert any(r.rule == "official_sampling_defaults" for r in prov.records), (
        f"missing official_sampling_defaults provenance: {prov.summary()}"
    )


def test_hunyuan_never_overrides_client_temperature():
    out, _ = resolve_thinking(
        _payload(temperature=0.3),
        "tencent/hunyuan-hy3",
        "high",
    )
    assert out.get("temperature") == 0.3
    # top_p still filled when absent
    assert out.get("top_p") == 1.0


# ─────────────────────────────────────────────────────────────────────────
# Muse Spark 1.1 — thinking + output_config.effort
# ─────────────────────────────────────────────────────────────────────────

_MUSE11 = "meta/muse-spark-1.1"


@pytest.mark.parametrize("effort", ["auto", "enable", ""])
def test_muse11_auto_enable_adaptive_only(effort):
    out, _ = resolve_thinking(_payload(), _MUSE11, effort)
    assert out.get("thinking") == {"type": "adaptive"}
    assert "output_config" not in out
    assert "reasoning_effort" not in out


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_muse11_explicit_depth_sets_output_config(effort):
    out, _ = resolve_thinking(_payload(), _MUSE11, effort)
    assert out.get("thinking") == {"type": "adaptive"}
    assert out.get("output_config") == {"effort": effort}
    assert "reasoning_effort" not in out


@pytest.mark.parametrize("effort", ["off", "none", "minimal", "disable"])
def test_muse11_off_coerced_to_low(effort):
    out, prov = resolve_thinking(_payload(), _MUSE11, effort)
    assert out.get("thinking") == {"type": "adaptive"}
    assert out.get("output_config") == {"effort": "low"}
    assert any(r.rule == "off_coerced_to_low" for r in prov.records), prov.summary()


@pytest.mark.parametrize("effort", ["max", "ultra", "garbage", "banana"])
def test_muse11_unknown_coerces_to_xhigh(effort):
    out, _ = resolve_thinking(_payload(), _MUSE11, effort)
    assert out.get("thinking") == {"type": "adaptive"}
    assert out.get("output_config") == {"effort": "xhigh"}


def test_muse11_budget_tokens_compat_with_depth():
    src = _payload(thinking={"type": "enabled", "budget_tokens": 2048})
    out, _ = resolve_thinking(src, _MUSE11, "high")
    assert out.get("thinking") == {"type": "enabled", "budget_tokens": 2048}
    assert out.get("output_config") == {"effort": "high"}


def test_muse11_display_passthrough():
    src = _payload(display="summarized")
    out, _ = resolve_thinking(src, _MUSE11, "high")
    assert out.get("display") == "summarized"
    assert out.get("thinking") == {"type": "adaptive"}
    assert out.get("output_config") == {"effort": "high"}


# ─────────────────────────────────────────────────────────────────────────
# Muse Spark 1.2 — reasoning_effort OpenAI-compatible wire
# ─────────────────────────────────────────────────────────────────────────

_MUSE12 = "meta/muse-spark-1.2"


@pytest.mark.parametrize("effort", ["auto", ""])
def test_muse12_auto_omits_reasoning_effort(effort):
    out, _ = resolve_thinking(_payload(), _MUSE12, effort)
    assert "reasoning_effort" not in out


@pytest.mark.parametrize("effort", [
    "minimal", "low", "medium", "high", "xhigh", "ultra",
])
def test_muse12_vocab_passthrough(effort):
    out, _ = resolve_thinking(_payload(), _MUSE12, effort)
    assert out.get("reasoning_effort") == effort


@pytest.mark.parametrize("effort", ["none", "off", "disable"])
def test_muse12_off_coerced_to_minimal(effort):
    out, prov = resolve_thinking(_payload(), _MUSE12, effort)
    assert out.get("reasoning_effort") == "minimal"
    assert any(r.rule == "off_coerced_to_minimal" for r in prov.records), prov.summary()


def test_muse12_max_to_xhigh():
    out, _ = resolve_thinking(_payload(), _MUSE12, "max")
    assert out.get("reasoning_effort") == "xhigh"


def test_muse12_garbage_to_xhigh():
    out, _ = resolve_thinking(_payload(), _MUSE12, "banana")
    assert out.get("reasoning_effort") == "xhigh"


# ─────────────────────────────────────────────────────────────────────────
# Unversioned muse-spark → 1.2 wire (latest default)
# ─────────────────────────────────────────────────────────────────────────

def test_muse_unversioned_behaves_as_12_none_to_minimal():
    out, _ = resolve_thinking(_payload(), "meta/muse-spark", "none")
    assert out.get("reasoning_effort") == "minimal"


def test_muse_unversioned_behaves_as_12_auto_omitted():
    out, _ = resolve_thinking(_payload(), "meta/muse-spark", "auto")
    assert "reasoning_effort" not in out


# ─────────────────────────────────────────────────────────────────────────
# Muse Spark numeric version routing (<1.1 → 1.1 wire; >1.2 → 1.2 wire)
# ─────────────────────────────────────────────────────────────────────────

def test_muse_spark_10_behaves_as_11_high_effort():
    """muse-spark-1.0 is pre-1.1 → 1.1 wire: high → thinking adaptive + effort."""
    out, _ = resolve_thinking(_payload(), "meta/muse-spark-1.0", "high")
    assert out.get("thinking") == {"type": "adaptive"}
    assert out.get("output_config") == {"effort": "high"}
    assert "reasoning_effort" not in out


def test_muse_spark_13_behaves_as_12_none_to_minimal():
    """muse-spark-1.3 is post-1.2 → 1.2 wire until contract update."""
    out, _ = resolve_thinking(_payload(), "meta/muse-spark-1.3", "none")
    assert out.get("reasoning_effort") == "minimal"
    assert "output_config" not in out


def test_muse_spark_13_behaves_as_12_auto_omitted():
    out, _ = resolve_thinking(_payload(), "meta/muse-spark-1.3", "auto")
    assert "reasoning_effort" not in out


def test_muse_spark_20_behaves_as_12_none_to_minimal():
    """muse-spark-2.0 is post-1.2 → 1.2 wire until contract update."""
    out, _ = resolve_thinking(_payload(), "meta/muse-spark-2.0", "none")
    assert out.get("reasoning_effort") == "minimal"


def test_muse_spark_20_behaves_as_12_auto_omitted():
    out, _ = resolve_thinking(_payload(), "meta/muse-spark-2.0", "auto")
    assert "reasoning_effort" not in out


# ─────────────────────────────────────────────────────────────────────────
# 2026 Newly Released Models — Official Vendor Parity Locks
#   - GLM-5.4 (Z.ai): always-on, low/high/max (default max)
#   - Kimi K3.1 Pro (Moonshot): always-on, low/high/max (default max)
#   - MiniMax M3.1-Flash & M4 (MiniMax): always-on, low/medium/high/xhigh/max,
#       transport-aware (openai -> reasoning_effort, anthropic -> output_config.effort,
#       openai-responses -> reasoning.effort), off/none -> low (no 400)
#   - Xiaomi MiMo-V2.6 (Xiaomi): binary thinking enabled/disabled (off -> disabled)
#   - DeepSeek V4.1-Flash & deepseek-flash (DeepSeek): off -> disabled, low/high/max
#   - Tencent Hy4 / Hy4-Flash (Hunyuan): chat_template_kwargs.reasoning_effort
# ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("f_val", [
    "z-ai/glm-5.4",
    "aihubmix/coding-glm-5.4",
    "aihubmix/coding-glm-5.4-free",
    "glm-5-4",
])
@pytest.mark.parametrize("effort,expected", [
    ("off", "low"),
    ("auto", "low"),
    ("", "low"),
    ("none", "low"),
    ("minimal", "low"),
    ("low", "low"),
    ("medium", "high"),
    ("high", "high"),
    ("enable", "high"),
    ("adaptive", "high"),
    ("xhigh", "max"),
    ("max", "max"),
])
def test_glm54_effort_mapping_always_on(f_val, effort, expected):
    out, _ = resolve_thinking(_payload(), f_val, effort)
    assert out.get("thinking") == {"type": "enabled"}
    assert out.get("reasoning_effort") == expected
    assert out["reasoning_effort"] in _GLM53_ACCEPTED
    assert "output_config" not in out


@pytest.mark.parametrize("f_val", [
    "moonshotai/kimi-k3.1-pro",
    "aihubmix/coding-kimi-k3.1-pro-highspeed",
    "kimi-k3-1-pro",
    "qoder-paid/kimi-k3.1",
])
@pytest.mark.parametrize("effort,expected", [
    ("low", "low"),
    ("high", "high"),
    ("max", "max"),
    ("medium", "max"),
    ("off", "max"),
])
def test_kimi_k31_pro_effort_and_sampling_strip(f_val, effort, expected):
    src = _payload(temperature=0.7, top_p=0.9, n=1, thinking={"type": "enabled"})
    out, _ = resolve_thinking(src, f_val, effort)
    assert out.get("reasoning_effort") == expected
    for banned in ("temperature", "top_p", "n", "thinking"):
        assert banned not in out


@pytest.mark.parametrize("f_val", [
    "minimax/minimax-m3.1-flash",
    "aihubmix/coding-minimax-m3.1-flash",
    "minimaxai-minimax-m3-1-flash:free",
    "minimax/minimax-m4",
    "minimax/m4",
])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_minimax_m31_and_m4_wire_specific_effort(f_val, effort):
    oai, _ = resolve_thinking(_payload(), f_val, effort, wire_format="openai")
    assert oai.get("reasoning_effort") == effort
    assert "output_config" not in oai
    assert "thinking" not in oai

    anth, _ = resolve_thinking(_payload(), f_val, effort, wire_format="anthropic")
    assert anth.get("output_config") == {"effort": effort}
    assert "reasoning_effort" not in anth

    resp, _ = resolve_thinking(_payload(), f_val, effort, wire_format="openai-responses")
    assert resp.get("reasoning") == {"effort": effort}
    assert "reasoning_effort" not in resp
    assert "output_config" not in resp


@pytest.mark.parametrize("f_val", ["minimax/minimax-m3.1-flash", "minimax/minimax-m4"])
@pytest.mark.parametrize("effort", ["off", "none", "minimal", "disable"])
def test_minimax_m31_and_m4_never_disable_thinking(f_val, effort):
    """MiniMax M3.1-Flash & M4 HTTP 400 on thinking:disabled or effort:none."""
    src = _payload(thinking={"type": "disabled"})
    oai, _ = resolve_thinking(src, f_val, effort, wire_format="openai")
    assert oai.get("reasoning_effort") == "low"
    assert "thinking" not in oai

    anth, _ = resolve_thinking(_payload(thinking={"type": "disabled"}), f_val, effort, wire_format="anthropic")
    assert anth.get("output_config") == {"effort": "low"}
    assert "thinking" not in anth


def test_minimax_m31_auto_strips_client_disabled_and_none():
    out, _ = resolve_thinking(
        _payload(thinking={"type": "disabled"}, reasoning_effort="none"),
        "minimax/minimax-m3.1-flash",
        "auto",
        wire_format="openai",
    )
    assert "thinking" not in out
    assert out.get("reasoning_effort") == "low"


@pytest.mark.parametrize("f_val", [
    "xiaomi/mimo-v2.6-pro",
    "xiaomi/mimo-v2.6-flash",
    "deepai-free/mimo-2.6-pro",
    "mimo-v2-6-pro",
])
def test_mimo_v26_binary_toggle(f_val):
    off_out, _ = resolve_thinking(_payload(output_config={"effort": "high"}), f_val, "off")
    assert off_out.get("thinking") == {"type": "disabled"}
    assert "output_config" not in off_out
    assert "reasoning_effort" not in off_out

    for effort in ("enable", "adaptive", "high", "max"):
        on_out, _ = resolve_thinking(_payload(), f_val, effort)
        assert on_out.get("thinking") == {"type": "enabled"}
        assert "output_config" not in on_out
        assert "reasoning_effort" not in on_out

    auto_out, _ = resolve_thinking(_payload(), f_val, "auto")
    assert "thinking" not in auto_out


@pytest.mark.parametrize("f_val", [
    "deepseek/deepseek-v4.1-flash",
    "aibox/ds/deepseek-flash",
    "vsllm-o/deepseek-flash",
    "nvidia-deepseek-v4-1-flash:free",
])
@pytest.mark.parametrize("effort,expected_thinking,expected_effort", [
    ("off", {"type": "disabled"}, None),
    ("none", {"type": "disabled"}, None),
    ("enable", {"type": "enabled"}, None),
    ("minimal", {"type": "enabled"}, "low"),
    ("low", {"type": "enabled"}, "low"),
    ("medium", {"type": "enabled"}, "high"),
    ("high", {"type": "enabled"}, "high"),
    ("xhigh", {"type": "enabled"}, "high"),
    ("max", {"type": "enabled"}, "max"),
    ("ultra", {"type": "enabled"}, "max"),
    ("32k", {"type": "enabled"}, "max"),
])
def test_deepseek_v41_and_flash_contract(f_val, effort, expected_thinking, expected_effort):
    out, _ = resolve_thinking(_payload(output_config={"effort": "high"}), f_val, effort)
    assert out.get("thinking") == expected_thinking
    assert out.get("reasoning_effort") == expected_effort
    assert "output_config" not in out


@pytest.mark.parametrize("f_val", [
    "tencent/hy4",
    "tencent/hy4-flash",
    "tencent/hy4-preview",
    "freepi-free/hy4-flash",
])
def test_hunyuan_hy4_matches_contract(f_val):
    high_out, _ = resolve_thinking(_payload(), f_val, "high")
    assert high_out["chat_template_kwargs"]["reasoning_effort"] == "high"
    assert high_out["chat_template_kwargs"]["interleaved_thinking"] is True
    assert high_out["temperature"] == 0.9
    assert high_out["top_p"] == 1.0

    off_out, _ = resolve_thinking(_payload(), f_val, "off")
    assert off_out["chat_template_kwargs"]["reasoning_effort"] == "no_think"


def test_ui_get_thinking_spec_2026_models():
    """Verify app/static/app.js getThinkingSpec matches backend 2026 model contracts."""
    import json
    import re
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    source = (root / "app" / "static" / "app.js").read_text(encoding="utf-8-sig")
    m = re.search(r"function getThinkingSpec\(modelId\) \{.*?\n\}", source, re.S)
    assert m is not None, "getThinkingSpec not found in app/static/app.js"

    models = [
        "z-ai/glm-5.4",
        "coding-glm-5.4",
        "qwen/qwen4-max",
        "qwen/qwen-4-max",
        "qwen/qwen3.8-max",
        "moonshotai/kimi-k3.1-pro",
        "openai/gpt-6.2-astra",
        "openai/gpt-6.2-sol",
        "minimax/minimax-m3.1-flash",
        "minimax/minimax-m4",
        "minimax/minimax-m3",
        "xiaomi/mimo-v2.6-pro",
        "deepseek/deepseek-v4.1-flash",
        "deepseek/deepseek-flash",
        "tencent/hy4-flash",
        "google/gemini-4-carbon",
        "x-ai/grok-4.7",
        "meta/muse-spark-1.3",
    ]
    script = (
        m.group(0)
        + "\nconsole.log(JSON.stringify("
        + json.dumps(models)
        + ".map(id => [id, getThinkingSpec(id)])));"
    )
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    specs = dict(json.loads(proc.stdout))

    assert specs["z-ai/glm-5.4"] == {"effort": ["low", "high", "max"], "mandatory": True}
    assert specs["coding-glm-5.4"] == {"effort": ["low", "high", "max"], "mandatory": True}
    assert specs["qwen/qwen4-max"] == {"effort": ["off", "enable", "low", "high", "xhigh"]}
    assert specs["qwen/qwen-4-max"] == {"effort": ["off", "enable", "low", "high", "xhigh"]}
    assert specs["qwen/qwen3.8-max"] == {"effort": ["off", "enable", "low", "medium", "xhigh"]}
    assert specs["moonshotai/kimi-k3.1-pro"] == {"effort": ["low", "high", "max"], "mandatory": True}
    assert specs["openai/gpt-6.2-astra"] == {"effort": ["low", "medium", "high", "xhigh", "max"], "mandatory": True}
    assert specs["openai/gpt-6.2-sol"] == {"effort": ["low", "medium", "high", "xhigh", "max"], "mandatory": True}
    assert specs["minimax/minimax-m3.1-flash"] == {"effort": ["low", "medium", "high", "xhigh", "max"], "mandatory": True}
    assert specs["minimax/minimax-m4"] == {"effort": ["low", "medium", "high", "xhigh", "max"], "mandatory": True}
    assert specs["minimax/minimax-m3"] == {"effort": ["off", "enable", "adaptive"]}
    assert specs["xiaomi/mimo-v2.6-pro"] == {"effort": ["off", "enable"]}
    assert specs["deepseek/deepseek-v4.1-flash"] == {"effort": ["off", "low", "high", "max"]}
    assert specs["deepseek/deepseek-flash"] == {"effort": ["off", "low", "high", "max"]}
    assert specs["tencent/hy4-flash"] == {"effort": ["no_think", "low", "high"]}
    assert specs["google/gemini-4-carbon"] == {"effort": ["off", "low", "medium", "high", "max"]}
    assert specs["x-ai/grok-4.7"] == {"effort": ["low", "medium", "high", "xhigh"], "mandatory": True}
    assert specs["meta/muse-spark-1.3"] == {"effort": ["minimal", "low", "medium", "high", "xhigh", "ultra"], "mandatory": True}


# ─────────────────────────────────────────────────────────────────────────
# Track 1 Hardening — Carbon + Astra Converged Audit Regression Locks
# ─────────────────────────────────────────────────────────────────────────

def test_minimax_m4_auto_sanitizes_responses_wire_and_minimal():
    """openai-responses reasoning.effort='none'/'minimal' and openai 'minimal' must coerce to 'low'."""
    resp, _ = resolve_thinking(
        _payload(reasoning={"effort": "none"}),
        "minimax/minimax-m4",
        "auto",
        wire_format="openai-responses",
    )
    assert resp.get("reasoning") == {"effort": "low"}

    resp_min, _ = resolve_thinking(
        _payload(reasoning={"effort": "minimal"}),
        "minimax/minimax-m3.1-flash",
        "auto",
        wire_format="openai-responses",
    )
    assert resp_min.get("reasoning") == {"effort": "low"}

    oai_min, _ = resolve_thinking(
        _payload(reasoning_effort="minimal", output_config={"effort": "none"}),
        "minimax/minimax-m3.1-flash",
        "auto",
        wire_format="openai",
    )
    assert oai_min.get("reasoning_effort") == "low"
    assert "output_config" not in oai_min

    # Separator-less minimax4 matches graded M4 (aligned with UI getThinkingSpec).
    m4_slug, _ = resolve_thinking(_payload(), "reseller/minimax4", "xhigh", wire_format="openai")
    assert m4_slug.get("reasoning_effort") == "xhigh"
    assert "output_config" not in m4_slug


def test_glm54_auto_preserves_client_effort_and_strips_foreign_containers():
    """auto preserves/coerces valid client reasoning_effort; explicit off forces low; output_config stripped."""
    # Client sent max while BSL dropdown is auto -> preserve max (do NOT downgrade to low).
    auto_max, _ = resolve_thinking(
        _payload(reasoning_effort="max", output_config={"effort": "medium"}),
        "z-ai/glm-5.4",
        "auto",
    )
    assert auto_max.get("thinking") == {"type": "enabled"}
    assert auto_max.get("reasoning_effort") == "max"
    assert "output_config" not in auto_max

    # Client sent medium while BSL dropdown is auto -> coerce to valid GLM-5.4 'high'.
    auto_med, _ = resolve_thinking(_payload(reasoning_effort="medium"), "z-ai/glm-5.4", "auto")
    assert auto_med.get("reasoning_effort") == "high"

    # Explicit operator 'off' overrides client effort to 'low' (always-on floor).
    off_out, _ = resolve_thinking(
        _payload(reasoning_effort="max", output_config={"effort": "max"}),
        "z-ai/glm-5.4",
        "off",
    )
    assert off_out.get("reasoning_effort") == "low"
    assert "output_config" not in off_out

    # Explicit graded effort also strips foreign output_config / reasoning.
    max_out, _ = resolve_thinking(
        _payload(output_config={"effort": "medium"}, reasoning={"effort": "low"}),
        "z-ai/glm-5.4",
        "max",
    )
    assert max_out.get("reasoning_effort") == "max"
    assert "output_config" not in max_out
    assert "reasoning" not in max_out


def test_openrouter_qwen4_preserves_reasoning_and_excludes_qwen_4b():
    """OpenRouter's normalized reasoning object must survive qwen._sanitize; qwen-4b is not qwen4-max."""
    or_out, _ = resolve_thinking(_payload(), "openrouter/qwen/qwen4-max", "high")
    assert or_out.get("reasoning") == {"effort": "high", "exclude": False}
    assert "top_k" not in or_out
    assert "min_p" not in or_out

    # qwen-4b must NOT match _V4_RE (it is boolean-only hybrid, not qwen4-max).
    q4b, _ = resolve_thinking(_payload(), "qwen/qwen-4b", "medium")
    assert q4b.get("enable_thinking") is True
    assert "reasoning_effort" not in q4b


def test_deepseek_and_mimo_v26_auto_passthrough_and_slugs():
    """auto passthrough strips foreign containers and invalid words; slash slugs match."""
    ds_auto, _ = resolve_thinking(
        _payload(output_config={"effort": "high"}, reasoning_effort="medium"),
        "deepseek/v4.1-flash",
        "auto",
    )
    assert "output_config" not in ds_auto
    assert ds_auto.get("reasoning_effort") == "high"

    ds_off_client, _ = resolve_thinking(
        _payload(reasoning_effort="none"),
        "deepseek/v4.1-flash",
        "auto",
    )
    assert ds_off_client.get("thinking") == {"type": "disabled"}
    assert "reasoning_effort" not in ds_off_client

    mimo_auto, _ = resolve_thinking(
        _payload(thinking={"type": "adaptive"}, reasoning_effort="high", output_config={"effort": "high"}),
        "xiaomi/mimo-v2.6-pro",
        "auto",
    )
    assert mimo_auto.get("thinking") == {"type": "enabled"}
    assert "reasoning_effort" not in mimo_auto
    assert "output_config" not in mimo_auto


def test_kimi_k3_hyphenless_and_gpt6_astra_and_sol_guards():
    """moonshotai/kimik3.1-pro hits kimi-k3; Astra strips client 'none'; agentrouter/gpt-6-sol sets none on tools."""
    k3, _ = resolve_thinking(_payload(temperature=0.7), "moonshotai/kimik3.1-pro", "high")
    assert k3.get("reasoning_effort") == "high"
    assert "enable_thinking" not in k3
    assert "temperature" not in k3

    astra_none, _ = resolve_thinking(
        _payload(reasoning_effort="none", reasoning={"effort": "none"}),
        "openai/gpt-6.2-astra",
        "auto",
    )
    assert "reasoning_effort" not in astra_none
    assert "reasoning" not in astra_none

    sol_tools, _ = resolve_thinking(
        _payload(tools=[{"type": "function", "function": {"name": "ping"}}]),
        "agentrouter/gpt-6-sol",
        "high",
    )
    assert sol_tools.get("reasoning_effort") == "none"
    assert "reasoning" not in sol_tools
