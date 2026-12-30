"""Shadow-mode diagnostic signals for Authenticity Checker (Phase 2).

All signals in this module are **strictly zero-weight telemetry** until
calibrated on held-out originals, modified wrappers, and close siblings:
  - AgentProv-lite: lightweight OpenAI function-tool invocation & wrapper
    forensics. Fail-open on HTTP 400/422/501 (`unsupported_transport`) —
    gateway tool incompatibilities never penalize model authenticity.
  - IRIS-lite: distributional first-token entropy / logit-margin calibration
    derived from V5 logprob captures. When upstreams hide logprobs, marks
    `unavailable_logprobs_hidden` without penalizing authenticity.
  - SWAP (opt-in ONLY): paired low-vs-high reasoning-effort scaling audit.
    Disabled by default (`enable_swap_audit=False`) so it adds zero latency
    and zero tokens to standard checks.

Every runner NEVER raises and always sets `"verdict_weight": 0.0`.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import re
from typing import Any

import httpx

from . import probes as _probes_mod
from .probes import ProbeResult


def _extra_headers_kw(fn, headers: dict[str, str]) -> dict[str, Any]:
    """Forward `extra_headers` only if the resolved `run_probe` accepts it
    (protects monkeypatched test fakes with older signatures)."""
    try:
        params = inspect.signature(fn).parameters
        if "extra_headers" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return {"extra_headers": headers}
    except Exception:
        pass
    return {}

AGENTPROV_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_station_telemetry",
            "description": "Fetch live telemetry for a weather monitoring station by ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "station_id": {
                        "type": "string",
                        "description": "Exact alphanumeric station identifier.",
                    },
                    "include_pressure": {
                        "type": "boolean",
                        "description": "Whether to include barometric pressure readings.",
                    },
                },
                "required": ["station_id", "include_pressure"],
            },
        },
    }
]

AGENTPROV_PROBE = {
    "id": "shadow_agentprov_tool",
    "prompt": (
        "Call the get_station_telemetry tool for station_id='BSL-042' with "
        "include_pressure=true. Do not guess telemetry values from memory."
    ),
    "max_tokens": 256,
}

# Exact answer: |(mult 3 or 5) \ mult 7| in [1, 400] = (133 + 80 - 26) - (19 + 11 - 3) = 160.
SWAP_PROMPT = {
    "id": "shadow_swap_reasoning",
    "prompt": (
        "Compute the exact count of integers n from 1 to 400 inclusive that are "
        "divisible by 3 or 5, but NOT divisible by 7. Verify your arithmetic carefully "
        "and end with the exact line: ANSWER: <integer>"
    ),
    "max_tokens": 4096,
}
_SWAP_EXPECTED_ANSWER = 160


async def run_agentprov_shadow(
    client: httpx.AsyncClient,
    endpoint_base: str,
    api_key: str,
    model_id: str,
    timeout_s: int = 20,
) -> dict[str, Any]:
    """Run 1 zero-weight tool-schema obedience probe. NEVER raises."""
    try:
        _rp = _probes_mod.run_probe
        res: ProbeResult = await _rp(
            client,
            endpoint_base,
            api_key,
            model_id,
            AGENTPROV_PROBE,
            timeout_s=min(int(timeout_s or 20), 25),
            extra={
                "tools": AGENTPROV_TOOL_SCHEMA,
                "tool_choice": "auto",
                "temperature": 0,
                "stream": False,
            },
            # Prevent reasoning_effort + function tools HTTP 400 collisions on
            # gateways like AgentRouter (families/openai.py Tools note).
            **_extra_headers_kw(_rp, {"X-BSL-Authenticity-Thinking": "off"}),
        )
    except Exception as exc:
        return {
            "status": "error",
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
            "tool_called": None,
            "verdict_weight": 0.0,
        }

    code = getattr(res, "status_code", 0) or 0
    if code in (400, 404, 422, 501):
        # Gateway does not support function tools on this route — mark
        # signal unavailable, NEVER treat as fake/substitution.
        return {
            "status": "unsupported_transport",
            "http_status": code,
            "tool_called": None,
            "verdict_weight": 0.0,
        }
    if code != 200:
        return {
            "status": "error",
            "http_status": code,
            "error": (getattr(res, "error", "") or "")[:120],
            "tool_called": None,
            "verdict_weight": 0.0,
        }

    tool_calls = getattr(res, "tool_calls", None) or []
    content = (getattr(res, "content", "") or "").strip()
    matched_tool = False
    args_valid = False
    parsed_args: dict[str, Any] = {}

    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or tc.get("name") or "").strip()
            if name == "get_station_telemetry":
                matched_tool = True
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str):
                    try:
                        obj = json.loads(raw_args)
                        if isinstance(obj, dict):
                            parsed_args = obj
                    except Exception:
                        parsed_args = {}
                sid = str(parsed_args.get("station_id") or "").strip().upper()
                inc = parsed_args.get("include_pressure")
                if sid == "BSL-042" and inc is True:
                    args_valid = True
                break

    return {
        "status": "ok" if matched_tool else "text_only",
        "http_status": 200,
        "tool_called": matched_tool,
        "args_valid": args_valid,
        "finish_reason": getattr(res, "finish_reason", "") or "",
        "wrapper_text_chars": len(content),
        "latency_ms": int(getattr(res, "latency_ms", 0) or 0),
        "verdict_weight": 0.0,
    }


def compute_iris_lite_shadow(logprob_profile: dict[str, Any] | None) -> dict[str, Any]:
    """Compute zero-weight distributional entropy & margin metrics from V5 logprobs.

    Zero extra network calls: reuses `features.logprob_profile` when available.
    Missing logprobs => `unavailable_logprobs_hidden` (never a fake penalty).
    """
    if not isinstance(logprob_profile, dict) or not logprob_profile:
        return {
            "status": "unavailable_logprobs_hidden",
            "logprobs_supported": False,
            "probe_count": 0,
            "verdict_weight": 0.0,
        }

    per_probe: dict[str, dict[str, float]] = {}
    entropies: list[float] = []
    margins: list[float] = []

    for pid, entry in logprob_profile.items():
        if not isinstance(entry, dict):
            continue
        top = entry.get("top")
        if not isinstance(top, dict) or not top:
            continue
        lps = sorted(
            [float(v) for v in top.values() if isinstance(v, (int, float)) and not isinstance(v, bool)],
            reverse=True,
        )
        if not lps:
            continue
        # Convert log-probs to normalized top-k distribution for Shannon entropy (bits).
        max_lp = lps[0]
        weights = [math.exp(lp - max_lp) for lp in lps]
        total = sum(weights) or 1.0
        probs = [w / total for w in weights]
        entropy_bits = -sum(p * math.log2(p) for p in probs if p > 0.0)
        margin_12 = (lps[0] - lps[1]) if len(lps) >= 2 else 0.0
        per_probe[str(pid)] = {
            "top1_logprob": round(lps[0], 4),
            "margin_12": round(margin_12, 4),
            "entropy_bits": round(entropy_bits, 4),
            "top_k": len(lps),
        }
        entropies.append(entropy_bits)
        margins.append(margin_12)

    if not per_probe:
        return {
            "status": "unavailable_logprobs_hidden",
            "logprobs_supported": False,
            "probe_count": 0,
            "verdict_weight": 0.0,
        }

    return {
        "status": "ok",
        "logprobs_supported": True,
        "probe_count": len(per_probe),
        "mean_entropy_bits": round(sum(entropies) / len(entropies), 4),
        "mean_margin_12": round(sum(margins) / len(margins), 4),
        "probes": per_probe,
        "verdict_weight": 0.0,
    }


def _extract_swap_answer(text: str) -> int | None:
    if not isinstance(text, str) or not text:
        return None
    matches = list(re.finditer(r"ANSWER\s*:\s*(-?\d+)", text, re.I))
    if not matches:
        return None
    try:
        return int(matches[-1].group(1))
    except Exception:
        return None


async def run_swap_reasoning_audit(
    client: httpx.AsyncClient,
    endpoint_base: str,
    api_key: str,
    model_id: str,
    timeout_s: int = 45,
) -> dict[str, Any]:
    """OPT-IN ONLY paired low-vs-high reasoning-effort scaling diagnostic.

    Never called unless caller explicitly enables `enable_swap_audit=True`.
    Zero verdict weight; never raises.
    """
    try:
        _rp = _probes_mod.run_probe
        low_coro = _rp(
            client,
            endpoint_base,
            api_key,
            model_id,
            {**SWAP_PROMPT, "id": "shadow_swap_low"},
            timeout_s=min(int(timeout_s or 45), 60),
            extra={"temperature": 0, "stream": False},
            **_extra_headers_kw(_rp, {"X-BSL-Authenticity-Thinking": "low"}),
        )
        high_coro = _rp(
            client,
            endpoint_base,
            api_key,
            model_id,
            {**SWAP_PROMPT, "id": "shadow_swap_high"},
            timeout_s=min(int(timeout_s or 45), 60),
            extra={"temperature": 0, "stream": False},
            **_extra_headers_kw(_rp, {"X-BSL-Authenticity-Thinking": "high"}),
        )
        low_res, high_res = await asyncio.gather(low_coro, high_coro, return_exceptions=True)
    except Exception as exc:
        return {
            "status": "error",
            "opt_in": True,
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
            "verdict_weight": 0.0,
        }

    if isinstance(low_res, Exception) or isinstance(high_res, Exception):
        return {
            "status": "error",
            "opt_in": True,
            "verdict_weight": 0.0,
        }
    if getattr(low_res, "status_code", 0) != 200 or getattr(high_res, "status_code", 0) != 200:
        return {
            "status": "error",
            "opt_in": True,
            "low_status": getattr(low_res, "status_code", 0),
            "high_status": getattr(high_res, "status_code", 0),
            "verdict_weight": 0.0,
        }

    low_think = len(getattr(low_res, "thinking", "") or "")
    high_think = len(getattr(high_res, "thinking", "") or "")
    low_usage = getattr(low_res, "usage", None) or {}
    high_usage = getattr(high_res, "usage", None) or {}
    low_out_tok = int(low_usage.get("completion_tokens") or low_usage.get("output_tokens") or 0)
    high_out_tok = int(high_usage.get("completion_tokens") or high_usage.get("output_tokens") or 0)

    low_ans = _extract_swap_answer(getattr(low_res, "content", "") or "")
    high_ans = _extract_swap_answer(getattr(high_res, "content", "") or "")

    # Monotonic scaling check: compare reasoning chars when exposed, else completion tokens.
    if low_think > 0 or high_think > 0:
        monotonic = high_think > low_think
        ratio = round(high_think / max(1, low_think), 3)
        basis = "thinking_chars"
    elif low_out_tok > 0 or high_out_tok > 0:
        monotonic = high_out_tok > low_out_tok
        ratio = round(high_out_tok / max(1, low_out_tok), 3)
        basis = "completion_tokens"
    else:
        monotonic = None
        ratio = None
        basis = "unavailable"

    return {
        "status": "ok",
        "opt_in": True,
        "basis": basis,
        "low_thinking_chars": low_think,
        "high_thinking_chars": high_think,
        "low_completion_tokens": low_out_tok,
        "high_completion_tokens": high_out_tok,
        "scaling_ratio": ratio,
        "monotonic_scaling": monotonic,
        "low_correct": (low_ans == _SWAP_EXPECTED_ANSWER) if low_ans is not None else None,
        "high_correct": (high_ans == _SWAP_EXPECTED_ANSWER) if high_ans is not None else None,
        "verdict_weight": 0.0,
    }
