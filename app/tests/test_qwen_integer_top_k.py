"""Regression tests for Qwen integer ``top_k`` normalization.

Upstream Qwen-compatible validators require ``top_k`` to be an ``int64``.
JSON payloads or intermediate normalization can leave an integral value as a
float (for example ``top_k: 20.0``), which fails with::

    Mismatch type int64 with value number at index ... top_k:20.0

Run:
  .venv311\\Scripts\\python -m pytest app/tests/test_qwen_integer_top_k.py -q
  .venv312\\Scripts\\python -m pytest app/tests/test_qwen_integer_top_k.py -q
"""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.compat.families import resolve_thinking

QWEN_ROUTES = [
    "vsllm-o/qwen4-max",
    "qwencoder/qwen3.8-max",
    "qwen/qwen3.7-max",
]


def _payload(**extra):
    payload = {
        "model": "qwen4-max",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8192,
    }
    payload.update(extra)
    return payload


def _normalize_records(prov):
    return [
        record
        for record in prov.records
        if record.rule == "normalize_top_k_int"
    ]


@pytest.mark.parametrize("f_val", QWEN_ROUTES)
@pytest.mark.parametrize("effort", ["auto", "enable", "off", "high"])
def test_json_integral_float_top_k_becomes_int_and_serializes_as_int(f_val, effort):
    """JSON 20.0 must become int 20 and serialize without a decimal point."""
    payload = json.loads(
        json.dumps(_payload(top_k=20.0))
    )
    assert type(payload["top_k"]) is float

    out, prov = resolve_thinking(payload, f_val, effort)

    assert type(out["top_k"]) is int
    assert out["top_k"] == 20

    encoded = json.dumps(out)
    assert '"top_k": 20.0' not in encoded
    decoded = json.loads(encoded)
    assert type(decoded["top_k"]) is int
    assert decoded["top_k"] == 20

    normalize = _normalize_records(prov)
    assert normalize, f"{f_val}/{effort}: expected normalize_top_k_int provenance"
    assert normalize[-1].source == "families/qwen.py"
    assert normalize[-1].fields == ["top_k"]


@pytest.mark.parametrize("f_val", QWEN_ROUTES)
@pytest.mark.parametrize("effort", ["auto", "enable", "off", "high"])
def test_official_default_top_k_is_int_and_serializes_without_float(f_val, effort):
    """Fill-if-absent defaults must stay integer 20, not float 20.0."""
    out, prov = resolve_thinking(_payload(), f_val, effort)

    assert type(out["top_k"]) is int
    assert out["top_k"] == 20
    encoded = json.dumps(out)
    assert '"top_k": 20' in encoded
    assert '"top_k": 20.0' not in encoded
    assert not _normalize_records(prov)


def test_vsllm_o_accepted_json_float_serializes_as_int():
    """Exact failing route from app.out.log: vsllm-o qwen4-max."""
    payload = json.loads(
        '{"model":"qwen4-max","messages":[{"role":"user","content":"hi"}],'
        '"max_tokens":8192,"top_k":20.0}'
    )
    assert type(payload["top_k"]) is float

    out, prov = resolve_thinking(payload, "vsllm-o/qwen4-max", "high")

    assert type(out["top_k"]) is int
    assert out["top_k"] == 20
    assert '"top_k": 20.0' not in json.dumps(out)
    assert _normalize_records(prov)


@pytest.mark.parametrize("f_val", QWEN_ROUTES)
@pytest.mark.parametrize("top_k", [20.5, 0.25, -1.5])
def test_fractional_top_k_is_preserved_and_never_silently_rounded(f_val, top_k):
    """Fractional caller values must not be coerced or rounded."""
    out, prov = resolve_thinking(_payload(top_k=top_k), f_val, "auto")

    assert type(out["top_k"]) is float
    assert out["top_k"] == top_k
    assert not _normalize_records(prov)


@pytest.mark.parametrize("top_k", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_top_k_is_left_unchanged(top_k):
    """Only finite integral floats are eligible for int normalization."""
    out, prov = resolve_thinking(_payload(top_k=top_k), "vsllm-o/qwen4-max", "auto")

    assert type(out["top_k"]) is float
    if math.isnan(top_k):
        assert math.isnan(out["top_k"])
    else:
        assert out["top_k"] == top_k
    assert not _normalize_records(prov)


def test_caller_integer_top_k_is_not_rewritten_or_recorded():
    """A genuine int top_k stays an int with no normalization provenance."""
    out, prov = resolve_thinking(_payload(top_k=7), "vsllm-o/qwen4-max", "off")

    assert type(out["top_k"]) is int
    assert out["top_k"] == 7
    assert not _normalize_records(prov)


def test_openrouter_route_normalizes_integral_float_top_k():
    """OpenRouter skips defaults, but an explicit float top_k is still fixed."""
    out, prov = resolve_thinking(
        _payload(top_k=20.0, reasoning={"effort": "high"}),
        "openrouter/qwen/qwen4-max",
        "auto",
    )

    assert type(out["top_k"]) is int
    assert out["top_k"] == 20
    assert out["reasoning"] == {"effort": "high"}
    assert _normalize_records(prov)
