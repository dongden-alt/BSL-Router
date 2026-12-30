"""
Model conformance table.

Adding a model = adding a ROW here. Each row asserts the exact reasoning
payload BSL will send, so a contract regression is caught at test time
rather than as an upstream 400 in production.

This is the test that answers "does GLM behave the same through every
provider that serves it?" — CROSS_PROVIDER_MODELS below asserts that
identical model ids resolve identically regardless of which reseller
carries them, which was NOT true before this refactor.

Run:
  .venv\\Scripts\\python -m pytest app/tests/test_family_conformance.py -q
"""
import os
import sys

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.compat.families import resolve_thinking


def _payload():
    return {"model": "x", "messages": [], "max_tokens": 8192}


# ─────────────────────────────────────────────────────────────────────
# Conformance rows: (f_val, effort, expected reasoning fields)
# Only reasoning-owned keys are asserted; max_tokens is checked only
# where a contract deliberately raises it.
# ─────────────────────────────────────────────────────────────────────
CONFORMANCE = [
    # ── OpenAI ──
    ("vsllm-gpt/gpt-5.5", "high",
     {"reasoning_effort": "high", "reasoning": {"effort": "high"}}),

    # ── OpenRouter (aggregator normalizes everything) ──
    ("openrouter/anthropic/claude-sonnet-4", "max",
     {"reasoning": {"effort": "max", "exclude": False}}),

    # ── Gemini: shape depends on generation AND transport.
    # Rows below use the OpenAI-compatible gateway (the default and the
    # most common in config.yaml). Native + anthropic transports are
    # asserted in test_family_divergences.py.
    ("google/gemini-3.1-pro", "high", {"reasoning_effort": "high"}),
    ("google/gemini-2.5-pro", "32k", {"reasoning_effort": "medium"}),

    # ── Anthropic: three contract generations ──
    ("pix4k/claude-opus-4.8-thinking", "max",
     {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}),
    ("vsllm-a/claude-opus-4-6-antigravity", "32k",
     {"thinking": {"type": "enabled", "budget_tokens": 32768}}),
    ("pix4k/claude-sonnet-5-thinking", "high",
     {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
    ("pix4k/fable-5", "max",
     {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}),
    # Fable/Mythos 5.1 (claude-next-51): adaptive-only, effort vocab
    # low/medium/high/xhigh/max with NO off. Full lock: test_fable_51_thinking.py.
    ("tokenrouter/anthropic/claude-fable-5.1", "xhigh",
     {"thinking": {"type": "adaptive"}, "output_config": {"effort": "xhigh"}}),
    # off/auto clamp to the documented default 'high' (thinking always-on).
    ("tokenrouter/anthropic/claude-fable-5.1", "off",
     {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
    # Claude 3.x: budget vocabulary -> enabled + budget_tokens
    ("anthropic/claude-3-5-sonnet-20241022", "32k",
     {"thinking": {"type": "enabled", "budget_tokens": 32768}}),
    # Claude 3.x with a non-budget word falls back to bare adaptive
    ("anthropic/claude-3-5-sonnet-20241022", "max",
     {"thinking": {"type": "adaptive"}}),

    # ── Grok ──
    ("xai/grok-4.5", "high", {"reasoning_effort": "high"}),

    # ── DeepSeek V4 / V4.1-Flash / deepseek-flash: dual shape (no output_config).
    ("iamhc/DeepSeek-V4-Pro", "high",
     {"thinking": {"type": "enabled"}, "reasoning_effort": "high"}),
    ("deepseek/deepseek-v4.1-flash", "max",
     {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}),
    ("aibox/ds/deepseek-flash", "off",
     {"thinking": {"type": "disabled"}}),

    # ── Kimi: SAME VENDOR, INCOMPATIBLE CONTRACTS ──
    ("moonshot/kimi-k3", "high", {"reasoning_effort": "high"}),
    ("moonshotai/kimi-k3.1-pro", "max", {"reasoning_effort": "max"}),
    # K3 / K3.1 reject 'medium' with a 400 — a stale value must be coerced to 'max'.
    ("moonshot/kimi-k3", "medium", {"reasoning_effort": "max"}),
    ("moonshotai/kimi-k3.1-pro", "medium", {"reasoning_effort": "max"}),
    ("iamhc/kimi-k2.7-code", "max", {"enable_thinking": True}),

    # ── Qwen — TWO axes, version-dependent (see families/qwen.py) ──
    # 3.7 and older: HYBRID boolean; no effort enum is published, so an
    # effort must NOT be sent. (Previously this row sent reasoning_effort=max
    # to a boolean-only model — the bug this revision fixes.)
    ("hcnsec-vip/Qwen3.7-Max", "max", {"enable_thinking": True}),
    # 3.8-max: enable_thinking + reasoning_effort {low, medium, xhigh}; xhigh
    # is the published default AND ceiling.
    ("vsllm-gpt/qwen3.8-max", "xhigh",
     {"enable_thinking": True, "reasoning_effort": "xhigh"}),
    ("vsllm-gpt/qwen3.8-max", "medium",
     {"enable_thinking": True, "reasoning_effort": "medium"}),
    # qwen4-max: enable_thinking + reasoning_effort {low, high, xhigh}; default high.
    ("qwen/qwen4-max", "high",
     {"enable_thinking": True, "reasoning_effort": "high"}),
    ("qwen/qwen4-max", "xhigh",
     {"enable_thinking": True, "reasoning_effort": "xhigh"}),

    # ── GLM: version-dependent effort vocabulary ──
    ("z-ai/glm-5.4", "max",
     {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}),
    ("z-ai/glm-5.4", "off",
     {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}),
    ("iamhc/glm-5.2", "max",
     {"thinking": {"type": "enabled"}, "reasoning_effort": "max"}),
    ("hcnsec-vip/glm-5.1", "enable", {"thinking": {"type": "enabled"}}),
    ("hcnsec-vip/glm-5.1", "adaptive", {"thinking": {"type": "adaptive"}}),

    # ── Ox Alpha (GLM-5.3 fingerprint, reseller-served; 4-word vocab, default max) ──
    # Live-verified 2026-08-24 vs opencode-zen: top-level reasoning_effort
    # accepted; medium returns live reasoning_content (unlike direct GLM-5.3
    # which rejects medium with 1210). Lock: test_ox_alpha_thinking.py.
    ("opencode-zen/x-preview-f-free", "max", {"reasoning_effort": "max"}),
    ("vsllm-o/stealth/ox-alpha", "medium", {"reasoning_effort": "medium"}),
    ("vsllm-o/stealth/ox-alpha", "xhigh", {"reasoning_effort": "max"}),

    # ── MiniMax & Xiaomi MiMo ──
    ("iamhc/Minimax-M3", "enable", {"thinking": {"type": "enabled"}}),
    ("minimax/minimax-m3.1-flash", "xhigh", {"reasoning_effort": "xhigh"}),
    ("minimax/minimax-m4", "off", {"reasoning_effort": "low"}),
    ("xiaomi/mimo-v2.6-pro", "off", {"thinking": {"type": "disabled"}}),
    ("xiaomi/mimo-v2.6-pro", "enable", {"thinking": {"type": "enabled"}}),

    # ── Doubao: own vocabulary (minimal/low/medium/high) ──
    ("volcengine/doubao-2.0-pro", "high", {"reasoning_effort": "high"}),

    # ── Hunyuan Hy3 / Hy4: effort nested in chat_template_kwargs; interleaved_thinking
    # defaulted True (families/hunyuan.py official docs, 2026-08-20).
    ("tencent/hunyuan-hy3", "high",
     {"chat_template_kwargs": {"reasoning_effort": "high", "interleaved_thinking": True}}),
    ("tencent/hy4-flash", "high",
     {"chat_template_kwargs": {"reasoning_effort": "high", "interleaved_thinking": True}}),

    # ── Kat-Coder: undocumented vocabulary, pass-through ──
    ("blackbox/kat-coder-pro-v2.5", "high", {"reasoning_effort": "high"}),

    # ── Muse Spark: extended vocabulary incl. xhigh ──
    ("meta/muse-spark-1.2", "xhigh", {"reasoning_effort": "xhigh"}),

    # ── StepFun step-5 (documented vocab low/medium/high; out-of-vocab
    # efforts clamp to high — the gateway 400s unknown values; step-3.x
    # flash models are out of scope, legacy parity). Full lock:
    # test_stepfun_reasoning.py + test_family_divergences.py. ──
    ("iamhc/step-5-preview", "high", {"reasoning_effort": "high"}),
    ("iamhc/step-5-preview", "max", {"reasoning_effort": "high"}),
    ("hcnsec/step-5-preview", "enable", {"reasoning_effort": "high"}),

    # ── Particle-1 family (crowllm/particle-1-uncensored:free, particle-1:free,
    # kilocode-free/particle-ai/particle-1:free, freepi-free/particle).
    # Live-verified 2026-11-25: none/low/medium/high/xhigh/max; explicit UI
    # 'off' maps to reasoning_effort='none'. Lock: test_particle_thinking.py. ──
    ("crowllm/particle-1-uncensored:free", "off", {"reasoning_effort": "none"}),
    ("crowllm/particle-1-uncensored:free", "low", {"reasoning_effort": "low"}),
    ("crowllm/particle-1-uncensored:free", "high", {"reasoning_effort": "high"}),
    ("crowllm/particle-1-uncensored:free", "xhigh", {"reasoning_effort": "xhigh"}),
    ("crowllm/particle-1-uncensored:free", "max", {"reasoning_effort": "max"}),

    # ── NVIDIA Nemotron 3 / 3.5 reasoning family & K2-Horizon (2026-11-26) ──
    # Live-verified vs crowllm:
    # - Nemotron: none/low/medium/high/xhigh; 'max' clamps to 'high' (vLLM max fallback fix).
    # - K2-Horizon: none/low/high; auto/medium/xhigh/max clamp to 'high' (<ifm|think> leak fix).
    # Lock: test_nemotron_k2_horizon_thinking.py.
    ("crowllm/nemotron-3-ultra-550b-a55b-uncensored:free", "off", {"reasoning_effort": "none"}),
    ("crowllm/nemotron-3-ultra-550b-a55b-uncensored:free", "high", {"reasoning_effort": "high"}),
    ("crowllm/nemotron-3-ultra-550b-a55b-uncensored:free", "xhigh", {"reasoning_effort": "xhigh"}),
    ("crowllm/nemotron-3-ultra-550b-a55b-uncensored:free", "max", {"reasoning_effort": "high"}),
    ("crowllm/k2-horizon-375b-a23b-uncensored:free", "off", {"reasoning_effort": "none"}),
    ("crowllm/k2-horizon-375b-a23b-uncensored:free", "low", {"reasoning_effort": "low"}),
    ("crowllm/k2-horizon-375b-a23b-uncensored:free", "high", {"reasoning_effort": "high"}),
    ("crowllm/k2-horizon-375b-a23b-uncensored:free", "max", {"reasoning_effort": "high"}),

    # ── Poolside Laguna family (laguna-s-2.1, laguna-xs-2.1, laguna-xs-2.1-uncensored:free) ──
    # Official Poolside docs & HF chat_template.jinja (2026-12-01): binary toggle ONLY
    # via chat_template_kwargs.enable_thinking (off -> False, max/enable -> True).
    # Lock: test_laguna_thinking.py.
    ("crowllm/laguna-xs-2.1-uncensored:free", "off",
     {"chat_template_kwargs": {"enable_thinking": False}}),
    ("crowllm/laguna-xs-2.1-uncensored:free", "max",
     {"chat_template_kwargs": {"enable_thinking": True}}),
    ("kilocode/poolside/laguna-s-2.1:free", "max",
     {"chat_template_kwargs": {"enable_thinking": True}}),
]


@pytest.mark.parametrize("f_val,effort,expected", CONFORMANCE)
def test_conformance(f_val, effort, expected):
    out, prov = resolve_thinking(_payload(), f_val, effort)
    for key, want in expected.items():
        assert key in out, f"{f_val}: missing {key}. Got: {out}"
        assert out[key] == want, (
            f"{f_val} {key}: expected {want}, got {out[key]}"
        )
    assert prov.records, f"{f_val}: no provenance recorded"


# ─────────────────────────────────────────────────────────────────────
# Cross-provider consistency.
#
# The original complaint: "the same model behaves differently depending
# on which provider serves it." These assert that is no longer possible
# for the reasoning axis. Transport (format: anthropic|openai|kiro)
# legitimately still varies per provider and is declared in config.yaml.
# ─────────────────────────────────────────────────────────────────────
CROSS_PROVIDER_MODELS = [
    ("glm-5.2", ["iamhc", "hcnsec-vip", "vsllm-gpt", "pix4k", "vietapi-a"], "max"),
    ("kimi-k3", ["iamhc", "hcnsec-vip", "moonshot"], "high"),
    ("Qwen3.7-Max", ["iamhc", "hcnsec-vip"], "max"),
    ("DeepSeek-V4-Pro", ["iamhc", "hcnsec-vip", "vietapi-a"], "high"),
]


@pytest.mark.parametrize("model_id,providers,effort", CROSS_PROVIDER_MODELS)
def test_same_model_resolves_identically_across_providers(model_id, providers, effort):
    results = {}
    for p in providers:
        out, prov = resolve_thinking(_payload(), f"{p}/{model_id}", effort)
        reasoning_only = {
            k: v for k, v in out.items() if k not in ("model", "messages", "max_tokens")
        }
        results[p] = (reasoning_only, {r.contract_id for r in prov.records})

    first_provider = providers[0]
    first_payload, first_contracts = results[first_provider]
    for p in providers[1:]:
        payload, contracts = results[p]
        assert payload == first_payload, (
            f"{model_id} diverges by provider — the exact bug this refactor fixes.\n"
            f"  {first_provider}: {first_payload}\n"
            f"  {p}: {payload}"
        )
        assert contracts == first_contracts, (
            f"{model_id} resolved via different contracts:\n"
            f"  {first_provider}: {first_contracts}\n"
            f"  {p}: {contracts}"
        )


def test_every_contract_has_a_conformance_row():
    """A contract with no row can regress silently."""
    from app.compat.families import CONTRACTS

    covered = set()
    for f_val, effort, _expected in CONFORMANCE:
        _out, prov = resolve_thinking(_payload(), f_val, effort)
        covered.update(r.contract_id for r in prov.records)

    all_ids = {c.id for c in CONTRACTS}
    missing = all_ids - covered
    assert not missing, (
        f"Contracts with no conformance row: {sorted(missing)}. "
        "Add a row to CONFORMANCE above."
    )


def test_k3_rejects_sampling_params_even_when_thinking_off():
    """K3 sanitization must not be gated on the thinking setting.

    Regression guard: if K3 strips were ever moved into the effort-gated
    apply path, an effort=off request would ship temperature to a model
    that rejects it with a 400.

    Qwen NO LONGER shares this lock. Official qwen3.8-max sampling parity
    (2026-08-20) replaced the unconditional temperature/top_p strip with
    fill-if-absent mode defaults; see test_qwen_thinking_levels.py
    (test_official_sampling_defaults_*, test_unpublished_sampling_params_still_stripped).
    """
    f_val = "moonshot/kimi-k3"
    payload = {
        "model": "x", "messages": [], "max_tokens": 8192,
        "temperature": 0.7, "top_p": 0.9, "n": 1,
    }
    out, _prov = resolve_thinking(payload, f_val, "off")
    for banned in ("temperature", "top_p", "n"):
        assert banned not in out, (
            f"{f_val} with thinking=off still sent {banned} — would 400 upstream"
        )
    # K3 is a THINKING-ONLY model: it cannot disable reasoning, so even at
    # 'off' it must carry an effort.
    assert "reasoning_effort" in out, (
        f"{f_val}: always-on model dropped reasoning_effort at off"
    )


def test_qwen_off_keeps_published_sampling_strips_only_unpublished():
    """Qwen hybrid off: keep published sampling, strip only frequency_penalty/n.

    Moved out of the shared K3 strip lock after official sampling parity
    (2026-08-20). temperature/top_p/presence_penalty are supported defaults;
    operator values must not be stripped. Full default-fill coverage lives in
    test_qwen_thinking_levels.py.
    """
    f_val = "hcnsec-vip/Qwen3.7-Max"
    payload = {
        "model": "x", "messages": [], "max_tokens": 8192,
        "temperature": 0.7, "top_p": 0.9, "n": 1,
        "frequency_penalty": 0.0,
    }
    out, _prov = resolve_thinking(payload, f_val, "off")
    assert out.get("temperature") == 0.7
    assert out.get("top_p") == 0.9
    assert "n" not in out
    assert "frequency_penalty" not in out
    assert "reasoning_effort" not in out, (
        f"{f_val}: hybrid model injected reasoning_effort at off — "
        "'off' would silently mean 'on'"
    )
    assert out.get("enable_thinking") is False


# ─────────────────────────────────────────────────────────────────────
# AgentRouter Bedrock lanes — thinking and output_config are mutually
# exclusive upstream (InvokeModelWithResponseStream ValidationException,
# 2026-09-30). The strip is gated to the two LIVE agentrouter egress
# wires (anthropic for `agentrouter`, openai-responses for `agentrouter-o`
# — no live agentrouter route uses the bare openai wire). Non-agentrouter
# providers keep the co-emitted adaptive+effort shape the rows above lock.
# ─────────────────────────────────────────────────────────────────────
def test_agentrouter_modern_never_co_emits_output_config():
    for f_val in ("agentrouter/claude-opus-5", "agentrouter-o/claude-opus-4-8"):
        for wire in ("anthropic", "openai-responses"):
            out, _ = resolve_thinking(_payload(), f_val, "max", wire_format=wire)
            assert out.get("thinking") == {"type": "adaptive"}
            assert "output_config" not in out, (
                f"{f_val}/{wire}: output_config co-emitted with thinking — "
                f"Bedrock 400 ValidationException (2026-09-30): {out}"
            )


def test_non_agentrouter_modern_keeps_output_config():
    for wire in ("openai", "anthropic"):
        out, _ = resolve_thinking(_payload(), "pix4k/claude-opus-4.8-thinking", "max",
                                  wire_format=wire)
        assert out.get("thinking") == {"type": "adaptive"}
        assert out.get("output_config") == {"effort": "max"}


def test_gpt6_astra_tools_suppress_reasoning_controls():
    """gpt-6-astra + function tools on /v1/chat/completions must carry no
    reasoning_effort/reasoning (AgentRouter 400, 2026-09-30). Full lock:
    test_gpt6_astra.py TestToolsSuppressReasoning."""
    payload = _payload()
    payload["tools"] = [{"type": "function", "function": {"name": "x"}}]
    payload["reasoning_effort"] = "max"  # client-supplied, must be stripped
    out, _ = resolve_thinking(payload, "agentrouter-o/gpt-6-astra", "max")
    assert "reasoning_effort" not in out
    assert "reasoning" not in out
