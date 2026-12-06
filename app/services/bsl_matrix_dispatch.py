"""BSL Matrix multi-tier dispatchers (Phase 3 Step 3.5).

Extracted from ``app/main.py``:
- ``_bsl_matrix_dispatch`` (``blacksand-chat``)
- ``_bsl_lite_dispatch`` (``blacksand-lite``)
- ``_bsl_agentic_dispatch`` (``blacksand-agentic``)
- ``_bsl_agentic_ultra_dispatch`` (``blacksand-agentic-ultra``)
- ``_bsl_agentic_max_dispatch`` (``blacksand-agentic-max``)

All mutable globals and orchestration hooks resolve via ``_hook()`` against
``app.main`` so existing monkeypatch-based router tests stay 100% compatible.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from datetime import datetime
from typing import Optional

from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.antifreeze import afz_guard, next_stream_id
from app.config_state import get_config as cs_get_config
from app.middleware.bsl_agentic_max_router import route_bsl_agentic_max
from app.middleware.bsl_agentic_router import route_bsl_agentic
from app.middleware.bsl_agentic_ultra_router import route_bsl_agentic_ultra
from app.middleware.bsl_chat_router import _extract_route, _get_bsl_cfg, route_bsl_chat
from app.middleware.bsl_lite_router import route_bsl_lite
from app.middleware.bsl_orchestrator_engine import (
    AmbiguousPhase,
    build_balanced_plan,
    finish_phase,
    phase_headers,
)
from app.middleware.quality import _extract_assistant_text
from app.normalizer import UniversalNormalizer
import app.observability as obs
from app.routing.combo_resolver import (
    resolve_combo_chain_segment as _resolve_combo_chain_segment,
)

_DEFAULT_RECOVERABLE = {402, 403, 404, 408, 413, 429, 500, 502, 503, 504, 529}


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


async def _bsl_matrix_dispatch(
    body: dict,
    client_wants_anthropic: bool = False,
    client_wants_gemini: bool = False,
    request: Optional[Request] = None,
):
    """Dispatch a bsl-chat request across its matrix entries in order."""
    config = _hook("cs_get_config", cs_get_config)()
    bsl_decision = _hook("route_bsl_chat", route_bsl_chat)(
        UniversalNormalizer.normalize_to_openai(body), config
    )
    bsl_cfg = _get_bsl_cfg(config)
    # Extract GLF via _extract_route() to handle both bare string and 3-slot dict.
    # This prevents a dict from entering the chain and being sent as body["model"].
    _glf_raw = bsl_cfg.get("global_last_fallback", "")
    _glf_primary, _glf_chain = _extract_route(_glf_raw) if _glf_raw else ("", [])
    matrix_chain = [
        bsl_decision.selected_model,
        *bsl_decision.fallback_chain,
        _glf_primary,
        *_glf_chain,
    ]
    _seen = set()
    matrix_chain = [entry for entry in matrix_chain if entry and not (entry in _seen or _seen.add(entry))]
    if not matrix_chain:
        return JSONResponse(
            {"error": "Blacksand-Chat has no configured route and no global_last_fallback."},
            status_code=503,
        )

    print(
        f"[blacksand-chat Matrix] chain={' -> '.join(matrix_chain)} "
        f"category={bsl_decision.category} "
        f"complexity={bsl_decision.complexity_level} "
        f"source={bsl_decision.source}",
        flush=True,
    )
    from app.middleware.route_registry import build_route_registry

    route_registry = build_route_registry(config, visible_only=True)
    _first_entry = matrix_chain[0] if matrix_chain else None

    # ── Recursive combo resolution for full chain observability ──
    # Resolves: matrix_entry > [combo_alias > sub_combo > ...] > provider/model
    _chain_labels, model_id = _hook("_resolve_combo_chain_segment", _resolve_combo_chain_segment)(
        _first_entry or "", config, route_registry
    )

    _chain_str = " > ".join(_chain_labels) if _chain_labels else ""

    canonical_line = (
        f"Blacksand-Chat > {bsl_decision.selected_model}"
        + (f" > {_chain_str}" if _chain_str else "")
        + f" > {model_id} + {bsl_decision.category} + {bsl_decision.complexity_bucket}"
    )
    _obs = _hook("obs", obs)
    _route_id = f"bsl_{time.time_ns()}"
    _ts = datetime.now().isoformat()
    _entry = {"event": "bsl_chat_route", "text": canonical_line, "timestamp": _ts, "request_id": _route_id}
    try:
        _obs.console_logs.append(_entry)
        if len(_obs.console_logs) > 10000:
            _obs.console_logs.pop(0)
        _obs._persist_entry(_obs._CONSOLE_LOG_PATH, _entry)
    except Exception as _e:
        print(f"[bsl_chat_route] obs persist failed: {_e}", flush=True)
    print(canonical_line, flush=True)

    _process_fn = _hook("_process_chat_completion", None)
    _recoverable = _hook("_RECOVERABLE", _DEFAULT_RECOVERABLE)

    for idx, entry in enumerate(matrix_chain):
        iter_body = copy.deepcopy(body)
        iter_body["model"] = entry
        iter_body["_bsl_original_model"] = "blacksand-chat"
        result = await _process_fn(
            iter_body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )
        if (
            isinstance(result, JSONResponse)
            and result.status_code in _recoverable
            and idx < len(matrix_chain) - 1
        ):
            print(
                f"[blacksand-chat Matrix] '{entry}' returned HTTP {result.status_code}; "
                f"advancing to '{matrix_chain[idx + 1]}'",
                flush=True,
            )
            continue
        return result

    return JSONResponse(
        {"error": "Blacksand-Chat matrix contains no selectable entries."},
        status_code=503,
    )


async def _bsl_lite_dispatch(
    body: dict,
    client_wants_anthropic: bool = False,
    client_wants_gemini: bool = False,
    request: Optional[Request] = None,
):
    """Dispatch a bsl-lite request through the 8-agent matrix.

    BSL-Lite is the non-agentic single-task router: pure task-route
    (classify -> agent -> model). No complexity estimation, no buckets.
    Chain: [primary, *fallbacks, global_last_fallback], deduped.
    Advances on recoverable errors only.
    """
    config = _hook("cs_get_config", cs_get_config)()
    lite_decision = _hook("route_bsl_lite", route_bsl_lite)(
        UniversalNormalizer.normalize_to_openai(body), config
    )
    lite_chain = [lite_decision.selected_model, *lite_decision.fallback_chain]
    _seen = set()
    lite_chain = [e for e in lite_chain if e and not (e in _seen or _seen.add(e))]
    if not lite_chain:
        return JSONResponse(
            {"error": "Blacksand-Lite has no configured route and no global_last_fallback."},
            status_code=503,
        )

    print(
        f"[blacksand-lite] chain={' -> '.join(lite_chain)} source={lite_decision.source}",
        flush=True,
    )

    from app.middleware.route_registry import build_route_registry

    route_registry = build_route_registry(config, visible_only=True)
    _first_entry = lite_chain[0] if lite_chain else None

    _chain_labels, model_id = _hook("_resolve_combo_chain_segment", _resolve_combo_chain_segment)(
        _first_entry or "", config, route_registry
    )

    _chain_str = " > ".join(_chain_labels) if _chain_labels else ""

    canonical_line = (
        f"Blacksand-Lite > {lite_decision.selected_model}"
        + (f" > {_chain_str}" if _chain_str else "")
        + f" > {model_id} + {lite_decision.source}"
    )
    _obs = _hook("obs", obs)
    _route_id = f"bsl_lite_{time.time_ns()}"
    _ts = datetime.now().isoformat()
    _entry = {"event": "bsl_lite_route", "text": canonical_line, "timestamp": _ts, "request_id": _route_id}
    try:
        _obs.console_logs.append(_entry)
        if len(_obs.console_logs) > 10000:
            _obs.console_logs.pop(0)
        _obs._persist_entry(_obs._CONSOLE_LOG_PATH, _entry)
    except Exception as _e:
        print(f"[bsl_lite_route] obs persist failed: {_e}", flush=True)
    print(canonical_line, flush=True)

    _process_fn = _hook("_process_chat_completion", None)
    _recoverable = _hook("_RECOVERABLE", _DEFAULT_RECOVERABLE)

    for idx, entry in enumerate(lite_chain):
        iter_body = copy.deepcopy(body)
        iter_body["model"] = entry
        iter_body["_bsl_original_model"] = "blacksand-lite"
        result = await _process_fn(
            iter_body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )
        if (
            isinstance(result, JSONResponse)
            and result.status_code in _recoverable
            and idx < len(lite_chain) - 1
        ):
            print(
                f"[blacksand-lite] '{entry}' returned HTTP {result.status_code}; "
                f"advancing to '{lite_chain[idx + 1]}'",
                flush=True,
            )
            continue
        _routing_hdrs = {
            "X-BSL-Lite-Category": str(lite_decision.category),
            "X-BSL-Lite-Source": str(lite_decision.source),
            "X-BSL-Lite-Selected": str(lite_decision.selected_model),
        }
        if lite_chain:
            _routing_hdrs["X-BSL-Lite-Chain"] = " → ".join(lite_chain)
        try:
            for _hk, _hv in _routing_hdrs.items():
                result.headers[_hk] = _hv
        except Exception:
            pass
        return result

    _routing_hdrs = {
        "X-BSL-Lite-Category": str(lite_decision.category),
        "X-BSL-Lite-Source": str(lite_decision.source),
        "X-BSL-Lite-Selected": str(lite_decision.selected_model),
    }
    if lite_chain:
        _routing_hdrs["X-BSL-Lite-Chain"] = " → ".join(lite_chain)
    return JSONResponse(
        {"error": "Blacksand-Lite contains no selectable entries."},
        status_code=503,
        headers={k: str(v) for k, v in _routing_hdrs.items()},
    )


async def _bsl_agentic_dispatch(
    body: dict,
    client_wants_anthropic: bool = False,
    client_wants_gemini: bool = False,
    request: Optional[Request] = None,
):
    """Dispatch a blacksand-agentic request through the fast-tier agent matrix.

    Scout-first routing: classify -> agent -> 3-slot chain. Vision requests
    get a vision pre-flight chain prepended (vision models try first; if they
    fail recoverably the next agent in the chain self-answers). Advances on
    recoverable errors only. Always on - no flag gates.
    """
    config = _hook("cs_get_config", cs_get_config)()
    agentic_decision = _hook("route_bsl_agentic", route_bsl_agentic)(
        UniversalNormalizer.normalize_to_openai(body), config
    )
    agentic_chain = [agentic_decision.selected_model, *agentic_decision.fallback_chain]
    _seen = set()
    agentic_chain = [e for e in agentic_chain if e and not (e in _seen or _seen.add(e))]
    if not agentic_chain:
        return JSONResponse(
            {"error": "Blacksand-Agentic has no configured route and no global_last_fallback."},
            status_code=503,
        )

    print(
        f"[BSLAgentic] chain={' -> '.join(agentic_chain)} source={agentic_decision.source}",
        flush=True,
    )

    from app.middleware.route_registry import build_route_registry

    route_registry = build_route_registry(config, visible_only=True)
    _first_entry = agentic_chain[0] if agentic_chain else None

    _chain_labels, model_id = _hook("_resolve_combo_chain_segment", _resolve_combo_chain_segment)(
        _first_entry or "", config, route_registry
    )

    _chain_str = " > ".join(_chain_labels) if _chain_labels else ""

    canonical_line = (
        f"Blacksand-Agentic > {agentic_decision.selected_model}"
        + (f" > {_chain_str}" if _chain_str else "")
        + f" > {model_id} + {agentic_decision.source}"
    )
    _obs = _hook("obs", obs)
    _route_id = f"bsl_agentic_{time.time_ns()}"
    _ts = datetime.now().isoformat()
    _entry = {"event": "bsl_agentic_route", "text": canonical_line, "timestamp": _ts, "request_id": _route_id}
    try:
        _obs.console_logs.append(_entry)
        if len(_obs.console_logs) > 10000:
            _obs.console_logs.pop(0)
        _obs._persist_entry(_obs._CONSOLE_LOG_PATH, _entry)
    except Exception as _e:
        print(f"[bsl_agentic_route] obs persist failed: {_e}", flush=True)
    print(canonical_line, flush=True)

    _process_fn = _hook("_process_chat_completion", None)
    _recoverable = _hook("_RECOVERABLE", _DEFAULT_RECOVERABLE)

    for idx, entry in enumerate(agentic_chain):
        iter_body = copy.deepcopy(body)
        iter_body["model"] = entry
        iter_body["_bsl_original_model"] = "blacksand-agentic"
        result = await _process_fn(
            iter_body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )
        if (
            isinstance(result, JSONResponse)
            and result.status_code in _recoverable
            and idx < len(agentic_chain) - 1
        ):
            print(
                f"[BSLAgentic] '{entry}' returned HTTP {result.status_code}; "
                f"advancing to '{agentic_chain[idx + 1]}'",
                flush=True,
            )
            continue
        _routing_hdrs = {
            "X-BSL-Agentic-Category": str(agentic_decision.category),
            "X-BSL-Agentic-Source": str(agentic_decision.source),
            "X-BSL-Agentic-Selected": str(agentic_decision.selected_model),
        }
        if agentic_chain:
            _routing_hdrs["X-BSL-Agentic-Chain"] = " > ".join(agentic_chain)
        try:
            for _hk, _hv in _routing_hdrs.items():
                result.headers[_hk] = _hv
        except Exception:
            pass
        return result

    _routing_hdrs = {
        "X-BSL-Agentic-Category": str(agentic_decision.category),
        "X-BSL-Agentic-Source": str(agentic_decision.source),
        "X-BSL-Agentic-Selected": str(agentic_decision.selected_model),
    }
    if agentic_chain:
        _routing_hdrs["X-BSL-Agentic-Chain"] = " > ".join(agentic_chain)
    return JSONResponse(
        {"error": "Blacksand-Agentic contains no selectable entries."},
        status_code=503,
        headers={k: str(v) for k, v in _routing_hdrs.items()},
    )


async def _bsl_agentic_ultra_dispatch(
    body: dict,
    client_wants_anthropic: bool = False,
    client_wants_gemini: bool = False,
    request: Optional[Request] = None,
):
    """Dispatch a blacksand-agentic-ultra request through the balanced tier.

    Mimics Blacksand Code balanced mode: Scout answers trivial questions
    (scout_direct); classified agent tasks get the lead route with the consult
    route prepended. Vision requests get a vision pre-flight chain prepended.
    Advances on recoverable errors only. Always on - no flag gates.
    """
    config = _hook("cs_get_config", cs_get_config)()
    ultra_decision = _hook("route_bsl_agentic_ultra", route_bsl_agentic_ultra)(
        UniversalNormalizer.normalize_to_openai(body), config
    )
    _user_query = ""
    for _msg in reversed(body.get("messages", [])):
        if isinstance(_msg, dict) and _msg.get("role") == "user":
            _content = _msg.get("content", "")
            if isinstance(_content, list):
                _user_query = " ".join(
                    p.get("text", "") for p in _content if isinstance(p, dict)
                )
            else:
                _user_query = str(_content)
            break
    try:
        orchestration = build_balanced_plan(
            query=_user_query,
            category=ultra_decision.category,
        )
        orchestration_state = orchestration.state
    except (ValueError, TypeError) as exc:
        print(f"[BSLAgenticUltra] orchestration admission failed: {exc}", flush=True)
        orchestration_state = None
    ultra_chain = [ultra_decision.selected_model, *ultra_decision.fallback_chain]
    _seen = set()
    ultra_chain = [e for e in ultra_chain if e and not (e in _seen or _seen.add(e))]
    if not ultra_chain:
        return JSONResponse(
            {"error": "Blacksand-Agentic-Ultra has no configured route and no global_last_fallback."},
            status_code=503,
        )

    print(
        f"[BSLAgenticUltra] chain={' -> '.join(ultra_chain)} source={ultra_decision.source} "
        f"complexity={ultra_decision.complexity_level} consulted={ultra_decision.consulted}",
        flush=True,
    )

    from app.middleware.route_registry import build_route_registry

    route_registry = build_route_registry(config, visible_only=True)
    _first_entry = ultra_chain[0] if ultra_chain else None

    _chain_labels, model_id = _hook("_resolve_combo_chain_segment", _resolve_combo_chain_segment)(
        _first_entry or "", config, route_registry
    )

    _chain_str = " > ".join(_chain_labels) if _chain_labels else ""

    canonical_line = (
        f"Blacksand-Agentic-Ultra > {ultra_decision.selected_model}"
        + (f" > {_chain_str}" if _chain_str else "")
        + f" > {model_id} + {ultra_decision.source}"
    )
    _obs = _hook("obs", obs)
    _route_id = f"bsl_agentic_ultra_{time.time_ns()}"
    _ts = datetime.now().isoformat()
    _entry = {"event": "bsl_agentic_ultra_route", "text": canonical_line, "timestamp": _ts, "request_id": _route_id}
    try:
        _obs.console_logs.append(_entry)
        if len(_obs.console_logs) > 10000:
            _obs.console_logs.pop(0)
        _obs._persist_entry(_obs._CONSOLE_LOG_PATH, _entry)
    except Exception as _e:
        print(f"[bsl_agentic_ultra_route] obs persist failed: {_e}", flush=True)
    print(canonical_line, flush=True)

    from app.middleware.blacksand_orchestrator import run_balanced
    from app.middleware.bsl_agentic_ultra_router import _get_bsl_agentic_ultra_cfg

    _process_fn = _hook("_process_chat_completion", None)
    _recoverable = _hook("_RECOVERABLE", _DEFAULT_RECOVERABLE)

    _ultra_cfg = _get_bsl_agentic_ultra_cfg(config)
    if _ultra_cfg.get("agent_routes"):

        async def execute_upstream(model_alias, messages, max_tokens, timeout):
            """One internal upstream call for an orchestration phase."""
            _chain = [model_alias]
            for _cell in (_ultra_cfg.get("agent_routes") or {}).values():
                if isinstance(_cell, dict) and _cell.get("primary") == model_alias:
                    for _slot in ("fallback_1", "fallback_2"):
                        _v = _cell.get(_slot)
                        if isinstance(_v, str) and _v:
                            _chain.append(_v)
                    break
            _glf = _ultra_cfg.get("global_last_fallback")
            if _glf:
                _chain.append(_glf)
            _seen_x = set()
            _chain = [e for e in _chain if e and not (e in _seen_x or _seen_x.add(e))]
            for _entry in _chain:
                _phase_body = copy.deepcopy(body)
                _phase_body["model"] = _entry
                _phase_body["messages"] = messages
                _phase_body["stream"] = False
                _phase_body.pop("stream_options", None)
                _phase_body.pop("tools", None)
                _phase_body.pop("tool_choice", None)
                if max_tokens:
                    _phase_body["max_tokens"] = max_tokens
                _phase_body["_bsl_original_model"] = "blacksand-agentic-ultra"
                _res = await _process_fn(_phase_body, request=request)
                if isinstance(_res, JSONResponse) and _res.status_code in _recoverable:
                    print(
                        f"[BSLAgenticUltra] internal '{_entry}' returned HTTP "
                        f"{_res.status_code}; advancing",
                        flush=True,
                    )
                    continue
                try:
                    _data = _res.json() if hasattr(_res, "json") else {}
                    _usage = _data.get("usage") or {}
                    return {
                        "text": _extract_assistant_text(_data) or "",
                        "tokens_in": int(_usage.get("prompt_tokens") or 0),
                        "tokens_out": int(_usage.get("completion_tokens") or 0),
                    }
                except Exception:
                    return {"text": "", "tokens_in": 0, "tokens_out": 0}
            return {"text": "", "tokens_in": 0, "tokens_out": 0}

        _orch = None
        try:
            _orch = await run_balanced(
                UniversalNormalizer.normalize_to_openai(body), config, execute_upstream
            )
        except Exception as _orch_exc:
            print(
                f"[BSLAgenticUltra] orchestration loop failed: {_orch_exc} "
                f"— falling back to single chain",
                flush=True,
            )
        if _orch is not None and _orch.final_text.strip():
            for _t in _orch.trace:
                print(
                    f"[BSLAgenticUltra] phase {_t.phase_idx}/{_orch.phases_total} "
                    f"role={_t.sub_role} model={_t.model} "
                    f"boundary={_t.boundary or '-'}{' member' if _t.member else ''} "
                    f"{_t.tokens_in}in/{_t.tokens_out}out {_t.ms:.0f}ms",
                    flush=True,
                )
            _routing_hdrs = {
                "X-BSL-Agentic-Ultra-Category": str(ultra_decision.category),
                "X-BSL-Agentic-Ultra-Source": "balanced_orchestrator",
                "X-BSL-Agentic-Ultra-Selected": "blacksand-agentic-ultra",
                "X-BSL-Agentic-Ultra-Phases": str(_orch.phases_total),
                "X-BSL-Agentic-Ultra-Capped": str(_orch.capped),
                "X-BSL-Agentic-Ultra-Template": _orch.template_id,
                "X-BSL-Agentic-Ultra-Degraded": ",".join(_orch.degraded)[:500],
            }
            _cid = f"chatcmpl-ultra-{int(time.time() * 1000)}"
            if body.get("stream"):

                async def _ultra_sse():
                    _pieces = [
                        _orch.final_text[i : i + 200]
                        for i in range(0, len(_orch.final_text), 200)
                    ] or [""]
                    for _piece in _pieces:
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "id": _cid,
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": "blacksand-agentic-ultra",
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": _piece},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                            + "\n\n"
                        ).encode("utf-8")
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "id": _cid,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": "blacksand-agentic-ultra",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": _orch.tokens_in,
                                    "completion_tokens": _orch.tokens_out,
                                    "total_tokens": _orch.tokens_in + _orch.tokens_out,
                                },
                            }
                        )
                        + "\n\n"
                    ).encode("utf-8")
                    yield b"data: [DONE]\n\n"

                _ultra_sid = _hook("next_stream_id", next_stream_id)()
                return StreamingResponse(
                    _hook("afz_guard", afz_guard)(_ultra_sse(), _ultra_sid, protocol="openai", deadline_s=0),
                    media_type="text/event-stream",
                    headers=_routing_hdrs,
                )
            return JSONResponse(
                {
                    "id": _cid,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "blacksand-agentic-ultra",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": _orch.final_text,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": _orch.tokens_in,
                        "completion_tokens": _orch.tokens_out,
                        "total_tokens": _orch.tokens_in + _orch.tokens_out,
                    },
                },
                status_code=200,
                headers=_routing_hdrs,
            )

    for idx, entry in enumerate(ultra_chain):
        iter_body = copy.deepcopy(body)
        iter_body["model"] = entry
        iter_body["_bsl_original_model"] = "blacksand-agentic-ultra"
        result = await _process_fn(
            iter_body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )
        if (
            isinstance(result, JSONResponse)
            and result.status_code in _recoverable
            and idx < len(ultra_chain) - 1
        ):
            print(
                f"[BSLAgenticUltra] '{entry}' returned HTTP {result.status_code}; "
                f"advancing to '{ultra_chain[idx + 1]}'",
                flush=True,
            )
            continue
        if orchestration_state is not None:
            try:
                finish_phase(
                    orchestration_state,
                    status="success" if getattr(result, "status_code", 500) < 400 else "error",
                    summary="Balanced phase completed",
                    model=entry,
                )
            except AmbiguousPhase:
                print("[BSLAgenticUltra] phase requires Scout reassessment", flush=True)
            except Exception as exc:
                print(f"[BSLAgenticUltra] orchestration completion failed: {exc}", flush=True)
        _routing_hdrs = {
            "X-BSL-Agentic-Ultra-Category": str(ultra_decision.category),
            "X-BSL-Agentic-Ultra-Source": str(ultra_decision.source),
            "X-BSL-Agentic-Ultra-Selected": str(ultra_decision.selected_model),
            "X-BSL-Agentic-Ultra-Complexity": str(ultra_decision.complexity_level),
            "X-BSL-Agentic-Ultra-Consulted": str(ultra_decision.consulted),
        }
        if orchestration_state is not None:
            _routing_hdrs.update(phase_headers(orchestration_state))
        if ultra_chain:
            _routing_hdrs["X-BSL-Agentic-Ultra-Chain"] = " > ".join(ultra_chain)
        try:
            for _hk, _hv in _routing_hdrs.items():
                result.headers[_hk] = _hv
        except Exception:
            pass
        return result

    _routing_hdrs = {
        "X-BSL-Agentic-Ultra-Category": str(ultra_decision.category),
        "X-BSL-Agentic-Ultra-Source": str(ultra_decision.source),
        "X-BSL-Agentic-Ultra-Selected": str(ultra_decision.selected_model),
        "X-BSL-Agentic-Ultra-Complexity": str(ultra_decision.complexity_level),
        "X-BSL-Agentic-Ultra-Consulted": str(ultra_decision.consulted),
    }
    if ultra_chain:
        _routing_hdrs["X-BSL-Agentic-Ultra-Chain"] = " > ".join(ultra_chain)
    if orchestration_state is not None:
        try:
            finish_phase(
                orchestration_state,
                status="error",
                summary="All models in chain returned recoverable errors",
                model=" -> ".join(ultra_chain),
            )
        except AmbiguousPhase:
            print("[BSLAgenticUltra] exhausted chain requires Scout reassessment", flush=True)
        except Exception as exc:
            print(f"[BSLAgenticUltra] orchestration completion failed on exhausted chain: {exc}", flush=True)
    return JSONResponse(
        {"error": "Blacksand-Agentic-Ultra contains no selectable entries."},
        status_code=503,
        headers={k: str(v) for k, v in _routing_hdrs.items()},
    )


async def _bsl_agentic_max_dispatch(
    body: dict,
    client_wants_anthropic: bool = False,
    client_wants_gemini: bool = False,
    request: Optional[Request] = None,
):
    """Dispatch a blacksand-agentic-max request through dual-domain fusion.

    Fuses the bsl-agentic coding matrix with the bsl-chat matrix:
    dual-classify, pick the winning domain under the configured merge
    strategy, route through that domain, and append the losing domain's
    route as a cross-domain fallback. Always on - no flag gates.
    """
    config = _hook("cs_get_config", cs_get_config)()
    max_decision = _hook("route_bsl_agentic_max", route_bsl_agentic_max)(
        UniversalNormalizer.normalize_to_openai(body), config
    )
    _user_query = ""
    for _msg in reversed(body.get("messages", [])):
        if isinstance(_msg, dict) and _msg.get("role") == "user":
            _content = _msg.get("content", "")
            if isinstance(_content, list):
                _user_query = " ".join(
                    p.get("text", "") for p in _content if isinstance(p, dict)
                )
            else:
                _user_query = str(_content)
            break
    _plan_category = (
        max_decision.coding_category
        if max_decision.domain == "coding"
        else max_decision.chat_category
    )
    try:
        orchestration = build_balanced_plan(
            query=_user_query,
            category=_plan_category,
        )
        orchestration_state = orchestration.state
    except (ValueError, TypeError) as exc:
        print(f"[BSLAgenticMax] orchestration admission failed: {exc}", flush=True)
        orchestration_state = None
    max_chain = [max_decision.selected_model, *max_decision.fallback_chain]
    _seen = set()
    max_chain = [e for e in max_chain if e and not (e in _seen or _seen.add(e))]
    if not max_chain:
        return JSONResponse(
            {"error": "Blacksand-Agentic-Max has no configured route and no global_last_fallback."},
            status_code=503,
        )

    print(
        f"[BSLAgenticMax] chain={' -> '.join(max_chain)} domain={max_decision.domain} "
        f"source={max_decision.source} merge={max_decision.merge_strategy}",
        flush=True,
    )

    from app.middleware.route_registry import build_route_registry

    route_registry = build_route_registry(config, visible_only=True)
    _first_entry = max_chain[0] if max_chain else None

    _chain_labels, model_id = _hook("_resolve_combo_chain_segment", _resolve_combo_chain_segment)(
        _first_entry or "", config, route_registry
    )

    _chain_str = " > ".join(_chain_labels) if _chain_labels else ""

    canonical_line = (
        f"Blacksand-Agentic-Max > {max_decision.selected_model}"
        + (f" > {_chain_str}" if _chain_str else "")
        + f" > {model_id} + {max_decision.domain} + {max_decision.merge_strategy} + {max_decision.source}"
    )
    _obs = _hook("obs", obs)
    _route_id = f"bsl_agentic_max_{time.time_ns()}"
    _ts = datetime.now().isoformat()
    _entry = {"event": "bsl_agentic_max_route", "text": canonical_line, "timestamp": _ts, "request_id": _route_id}
    try:
        _obs.console_logs.append(_entry)
        if len(_obs.console_logs) > 10000:
            _obs.console_logs.pop(0)
        _obs._persist_entry(_obs._CONSOLE_LOG_PATH, _entry)
    except Exception as _e:
        print(f"[bsl_agentic_max_route] obs persist failed: {_e}", flush=True)
    print(canonical_line, flush=True)

    from app.middleware.blacksand_orchestrator import run_balanced
    from app.middleware.bsl_agentic_max_router import _build_effective_cfg

    _process_fn = _hook("_process_chat_completion", None)
    _recoverable = _hook("_RECOVERABLE", _DEFAULT_RECOVERABLE)

    _max_effective = _build_effective_cfg(config)
    if max_decision.domain == "coding" and _max_effective.get("agent_routes"):

        async def execute_upstream(model_alias, messages, max_tokens, timeout):
            """One internal upstream call for an orchestration phase."""
            _chain = [model_alias]
            for _cell in (_max_effective.get("agent_routes") or {}).values():
                if isinstance(_cell, dict) and _cell.get("primary") == model_alias:
                    for _slot in ("fallback_1", "fallback_2"):
                        _v = _cell.get(_slot)
                        if isinstance(_v, str) and _v:
                            _chain.append(_v)
                    break
            _glf = _max_effective.get("global_last_fallback")
            if _glf:
                _chain.append(_glf)
            _seen_x = set()
            _chain = [e for e in _chain if e and not (e in _seen_x or _seen_x.add(e))]
            for _entry in _chain:
                _phase_body = copy.deepcopy(body)
                _phase_body["model"] = _entry
                _phase_body["messages"] = messages
                _phase_body["stream"] = False
                _phase_body.pop("stream_options", None)
                _phase_body.pop("tools", None)
                _phase_body.pop("tool_choice", None)
                if max_tokens:
                    _phase_body["max_tokens"] = max_tokens
                _phase_body["_bsl_original_model"] = "blacksand-agentic-max"
                _res = await _process_fn(_phase_body, request=request)
                if isinstance(_res, JSONResponse) and _res.status_code in _recoverable:
                    print(
                        f"[BSLAgenticMax] internal '{_entry}' returned HTTP "
                        f"{_res.status_code}; advancing",
                        flush=True,
                    )
                    continue
                try:
                    _data = _res.json() if hasattr(_res, "json") else {}
                    _usage = _data.get("usage") or {}
                    return {
                        "text": _extract_assistant_text(_data) or "",
                        "tokens_in": int(_usage.get("prompt_tokens") or 0),
                        "tokens_out": int(_usage.get("completion_tokens") or 0),
                    }
                except Exception:
                    return {"text": "", "tokens_in": 0, "tokens_out": 0}
            return {"text": "", "tokens_in": 0, "tokens_out": 0}

        _orch = None
        try:
            _orch = await run_balanced(
                UniversalNormalizer.normalize_to_openai(body),
                config,
                execute_upstream,
                cfg=_max_effective,
            )
        except Exception as _orch_exc:
            print(
                f"[BSLAgenticMax] orchestration loop failed: {_orch_exc} "
                f"-- falling back to single chain",
                flush=True,
            )
        if _orch is not None and _orch.final_text.strip():
            for _t in _orch.trace:
                print(
                    f"[BSLAgenticMax] phase {_t.phase_idx}/{_orch.phases_total} "
                    f"role={_t.sub_role} model={_t.model} "
                    f"boundary={_t.boundary or '-'}{' member' if _t.member else ''} "
                    f"{_t.tokens_in}in/{_t.tokens_out}out {_t.ms:.0f}ms",
                    flush=True,
                )
            _routing_hdrs = {
                "X-BSL-Agentic-Max-Domain": str(max_decision.domain),
                "X-BSL-Agentic-Max-Source": "balanced_orchestrator",
                "X-BSL-Agentic-Max-Selected": "blacksand-agentic-max",
                "X-BSL-Agentic-Max-Phases": str(_orch.phases_total),
                "X-BSL-Agentic-Max-Capped": str(_orch.capped),
                "X-BSL-Agentic-Max-Template": _orch.template_id,
                "X-BSL-Agentic-Max-Degraded": ",".join(_orch.degraded)[:500],
            }
            _cid = f"chatcmpl-max-{int(time.time() * 1000)}"
            if body.get("stream"):

                async def _max_sse():
                    _pieces = [
                        _orch.final_text[i : i + 200]
                        for i in range(0, len(_orch.final_text), 200)
                    ] or [""]
                    for _piece in _pieces:
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "id": _cid,
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": "blacksand-agentic-max",
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": _piece},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                            + "\n\n"
                        ).encode("utf-8")
                    yield (
                        "data: "
                        + json.dumps(
                            {
                                "id": _cid,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": "blacksand-agentic-max",
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {
                                    "prompt_tokens": _orch.tokens_in,
                                    "completion_tokens": _orch.tokens_out,
                                    "total_tokens": _orch.tokens_in + _orch.tokens_out,
                                },
                            }
                        )
                        + "\n\n"
                    ).encode("utf-8")
                    yield b"data: [DONE]\n\n"

                _max_sid = _hook("next_stream_id", next_stream_id)()
                return StreamingResponse(
                    _hook("afz_guard", afz_guard)(_max_sse(), _max_sid, protocol="openai", deadline_s=0),
                    media_type="text/event-stream",
                    headers=_routing_hdrs,
                )
            return JSONResponse(
                {
                    "id": _cid,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "blacksand-agentic-max",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": _orch.final_text,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": _orch.tokens_in,
                        "completion_tokens": _orch.tokens_out,
                        "total_tokens": _orch.tokens_in + _orch.tokens_out,
                    },
                },
                status_code=200,
                headers=_routing_hdrs,
            )

    for idx, entry in enumerate(max_chain):
        iter_body = copy.deepcopy(body)
        iter_body["model"] = entry
        iter_body["_bsl_original_model"] = "blacksand-agentic-max"
        result = await _process_fn(
            iter_body,
            client_wants_anthropic=client_wants_anthropic,
            client_wants_gemini=client_wants_gemini,
            request=request,
        )
        if (
            isinstance(result, JSONResponse)
            and result.status_code in _recoverable
            and idx < len(max_chain) - 1
        ):
            print(
                f"[BSLAgenticMax] '{entry}' returned HTTP {result.status_code}; "
                f"advancing to '{max_chain[idx + 1]}'",
                flush=True,
            )
            continue
        if orchestration_state is not None:
            try:
                finish_phase(
                    orchestration_state,
                    status="success" if getattr(result, "status_code", 500) < 400 else "error",
                    summary="Balanced phase completed",
                    model=entry,
                )
            except AmbiguousPhase:
                print("[BSLAgenticMax] phase requires Scout reassessment", flush=True)
            except Exception as exc:
                print(f"[BSLAgenticMax] orchestration completion failed: {exc}", flush=True)
        _routing_hdrs = {
            "X-BSL-Agentic-Max-Domain": str(max_decision.domain),
            "X-BSL-Agentic-Max-Merge-Strategy": str(max_decision.merge_strategy),
            "X-BSL-Agentic-Max-Coding-Category": str(max_decision.coding_category),
            "X-BSL-Agentic-Max-Chat-Category": str(max_decision.chat_category),
            "X-BSL-Agentic-Max-Source": str(max_decision.source),
            "X-BSL-Agentic-Max-Selected": str(max_decision.selected_model),
        }
        if orchestration_state is not None:
            _routing_hdrs.update(phase_headers(orchestration_state))
        if max_chain:
            _routing_hdrs["X-BSL-Agentic-Max-Chain"] = " > ".join(max_chain)
        try:
            for _hk, _hv in _routing_hdrs.items():
                result.headers[_hk] = _hv
        except Exception:
            pass
        return result

    _routing_hdrs = {
        "X-BSL-Agentic-Max-Domain": str(max_decision.domain),
        "X-BSL-Agentic-Max-Merge-Strategy": str(max_decision.merge_strategy),
        "X-BSL-Agentic-Max-Coding-Category": str(max_decision.coding_category),
        "X-BSL-Agentic-Max-Chat-Category": str(max_decision.chat_category),
        "X-BSL-Agentic-Max-Source": str(max_decision.source),
        "X-BSL-Agentic-Max-Selected": str(max_decision.selected_model),
    }
    if max_chain:
        _routing_hdrs["X-BSL-Agentic-Max-Chain"] = " > ".join(max_chain)
    if orchestration_state is not None:
        try:
            finish_phase(
                orchestration_state,
                status="error",
                summary="All models in chain returned recoverable errors",
                model=" -> ".join(max_chain),
            )
        except AmbiguousPhase:
            print("[BSLAgenticMax] exhausted chain requires Scout reassessment", flush=True)
        except Exception as exc:
            print(f"[BSLAgenticMax] orchestration completion failed on exhausted chain: {exc}", flush=True)
    return JSONResponse(
        {"error": "Blacksand-Agentic-Max contains no selectable entries."},
        status_code=503,
        headers={k: str(v) for k, v in _routing_hdrs.items()},
    )
