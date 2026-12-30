"""Model catalog namespacing, lightweight capability detection, and Antigravity model probes (Phase 3 Step 3.3).

Extracted from ``app/main.py`` with full monkeypatch compatibility via ``_hook()``
against ``app.main``.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time

from fastapi.responses import JSONResponse

from app.circuit_breaker import get_breaker
from app.config_state import get_config as cs_get_config
from app.core.http_pool import _get_antigravity_egress_client
from app.oauth import ensure_fresh_token
import app.observability as obs
from app.routing.model_normalizer import maybe_fuzzy_normalize_model
from app.services.integrations_sync import (
    _antigravity_integration_settings,
    _is_known_antigravity_mapping_target,
)
from app.utils.model_resolver import resolve_active_connection


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


def _provider_namespace_info(prov_id: str):
    """Return (namespace, is_explicit) for a provider.

    Null-safe: a bare `providers:` key or provider block in YAML parses to
    None, so a malformed config falls back to the provider key, never raises.
    """
    config = _hook("cs_get_config", cs_get_config)()
    providers = config.get("providers") if isinstance(config, dict) else None
    prov = providers.get(prov_id) if isinstance(providers, dict) else None
    ns = prov.get("namespace") if isinstance(prov, dict) else None
    if isinstance(ns, str) and ns.strip():
        return ns.strip(), True
    return prov_id, False


def _provider_namespace(prov_id: str) -> str:
    """Return the effective public namespace for a provider (key by default)."""
    return _provider_namespace_info(prov_id)[0]


def _detect_capabilities_lite(
    model_entry: dict, model_id_lower: str
) -> tuple[bool, bool, bool]:
    """Lightweight capability detection for /v1/models publication."""
    vision = (
        bool(model_entry.get("vision", False))
        if isinstance(model_entry, dict)
        else False
    )
    tools = (
        bool(model_entry.get("tools", True))
        if isinstance(model_entry, dict)
        else True
    )
    reasoning = (
        "-non-reasoning" not in model_id_lower and "-minimal" not in model_id_lower
    )
    if not vision:
        for prefix in (
            "claude-opus",
            "claude-sonnet",
            "gpt-5",
            "gpt-6",
            "gpt-4o",
            "gemini",
            "4-argon",
            "grok",
            "mimo-v2-omni",
            "kimi",
            "k3",
            "glm-5",
            "deepseek-v4",
            "v4.",
            "v4-",
            "minimax-m3",
            "m3.1",
            "qwen3",
            "seed-2-0",
        ):
            if model_id_lower.startswith(prefix):
                vision = True
                break
    return vision, tools, reasoning


def _public_model_id(prov_id: str, raw_id: str) -> str:
    """Compute the published (globally unique) catalog ID for a provider model."""
    ns = _provider_namespace(prov_id)
    if not raw_id:
        return raw_id
    if raw_id == ns or raw_id.startswith(f"{ns}/"):
        return raw_id
    return f"{ns}/{raw_id}"


def _resolve_namespaced_model(model: str):
    """Resolve a published namespaced ID to (provider_key, raw_model_id).

    Null-safe: a bare `providers:` key in YAML parses to None (not {}), and a
    provider block can itself be null, so every hop is type-checked — a
    hand-edited config must resolve to "not found", never raise and 500."""
    config = _hook("cs_get_config", cs_get_config)()
    if not isinstance(model, str) or "/" not in model:
        return None, None
    providers = config.get("providers") if isinstance(config, dict) else None
    if not isinstance(providers, dict):
        return None, None
    for prov_id, prov_data in providers.items():
        if not isinstance(prov_data, dict) or prov_data.get("hidden"):
            continue
        models = prov_data.get("models")
        if not isinstance(models, list):
            continue
        for m in models:
            if not isinstance(m, dict):
                continue
            raw_id = m.get("id")
            if raw_id and _public_model_id(prov_id, raw_id) == model:
                return prov_id, raw_id
    for prov_id, prov_data in providers.items():
        if not isinstance(prov_data, dict) or prov_data.get("hidden"):
            continue
        ns, explicit = _provider_namespace_info(prov_id)
        if explicit and model.startswith(f"{ns}/"):
            return prov_id, model[len(ns) + 1 :]
    return None, None


async def _probe_antigravity_native_once(egress_client, model: str, token: str):
    """Probe a native antigravity OAuth model through the production Cloud Code wrapper."""
    from app.compat.adapters.antigravity_upstream import (
        wrap_antigravity_upstream_client,
    )

    probe_body = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
        "max_tokens": 8,
        "temperature": 0,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    wrapped = wrap_antigravity_upstream_client(egress_client, model)
    validate_url_fn = _hook("_validated_antigravity_native_base_url", None)
    base_url = validate_url_fn() if validate_url_fn else "https://daily-cloudcode-pa.googleapis.com"
    upstream_request = wrapped.build_request(
        "POST",
        f"{base_url}/chat/completions",
        headers=headers,
        content=json.dumps(probe_body).encode("utf-8"),
    )
    upstream_response = await wrapped.send(upstream_request)
    try:
        return upstream_response.status_code, upstream_response.content
    finally:
        try:
            await upstream_response.aclose()
        except Exception:
            pass


async def _test_antigravity_model_native(
    provider: str, model: str, token: str, config: dict, request_id, t0: float
):
    """Probe a native Antigravity OAuth model directly against Google Cloud Code."""
    _obs = _hook("obs", obs)
    if not model or not all(ch.isalnum() or ch in "._-" for ch in model):
        err = f"Invalid native model id: {model!r}"
        _obs.log_request(
            provider, model, 400, time.time() - t0, 0, 0, 0, config,
            error_msg=err, request_id=request_id,
        )
        return JSONResponse({"ok": False, "error": err}, status_code=400)

    try:
        client = _hook("_get_antigravity_egress_client", _get_antigravity_egress_client)()
        status, body = await _hook("_probe_antigravity_native_once", _probe_antigravity_native_once)(
            client, model, token
        )
    except Exception as exc:
        err = f"Native Google probe failed: {type(exc).__name__}"
        print(f"[AntigravityTest] {err}", flush=True)
        _obs.log_request(
            provider, model, 502, time.time() - t0, 0, 0, 0, config,
            error_msg=err, request_id=request_id,
        )
        return JSONResponse({"ok": False, "status": 502, "error": err}, status_code=502)

    t1 = time.time()
    if status >= 400:
        detail = (
            body.decode("utf-8", errors="replace")[:800]
            if isinstance(body, (bytes, bytearray))
            else str(body)[:800]
        )
        _obs.log_request(
            provider, model, status, t1 - t0, 0, 0, 0, config,
            error_msg=detail, request_id=request_id,
        )
        return JSONResponse({"ok": False, "status": status, "error": detail}, status_code=status)

    in_tokens = out_tokens = 0
    reply = ""
    try:
        j = json.loads(body)
        usage = j.get("usageMetadata") or j.get("usage") or {}
        in_tokens = int(usage.get("promptTokenCount") or usage.get("prompt_tokens") or 0)
        out_tokens = int(
            usage.get("candidatesTokenCount") or usage.get("completion_tokens") or 0
        )
        candidates = j.get("candidates") or []
        choices = j.get("choices") or []
        if candidates and isinstance(candidates, list):
            parts = (candidates[0].get("content") or {}).get("parts") or []
            reply = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        elif choices and isinstance(choices, list):
            message = choices[0].get("message") or {}
            reply = str(message.get("content") or "")
    except Exception:
        pass

    _obs.log_request(
        provider, model, status, t1 - t0, in_tokens, out_tokens,
        in_tokens + out_tokens, config, request_id=request_id,
    )
    return JSONResponse(
        {
            "ok": True,
            "status": status,
            "route": "native",
            "in_tokens": in_tokens,
            "out_tokens": out_tokens,
            "total_tokens": in_tokens + out_tokens,
            "reply": reply[:100],
        }
    )


async def _test_antigravity_model(provider: str, model: str):
    """Two-phase test: (1) OAuth auth, (2) real inference."""
    config = _hook("cs_get_config", cs_get_config)()
    _obs = _hook("obs", obs)
    _req_id = _obs.log_request_start(
        provider, model, config, stream=False, client="antigravity-test"
    )
    _t0 = time.time()
    resolve_conn = _hook("resolve_active_connection", resolve_active_connection)
    get_brk = _hook("get_breaker", get_breaker)
    from app import oauth as _oauth_mod

    ensure_tok = _oauth_mod.ensure_fresh_token
    ag_settings_fn = _hook(
        "_antigravity_integration_settings", _antigravity_integration_settings
    )
    fuzzy_fn = _hook("maybe_fuzzy_normalize_model", maybe_fuzzy_normalize_model)
    is_known_target_fn = _hook(
        "_is_known_antigravity_mapping_target", _is_known_antigravity_mapping_target
    )
    test_native_fn = _hook(
        "_test_antigravity_model_native", _test_antigravity_model_native
    )
    process_fn = _hook("_process_chat_completion", None)

    try:
        prov = config.get("providers", {}).get(provider)
        if not prov:
            err = "Antigravity provider not configured"
            _obs.log_request(
                provider, model, 404, 0, 0, 0, 0, config,
                error_msg=err, request_id=_req_id,
            )
            return JSONResponse({"ok": False, "error": err}, status_code=404)

        active_conn = None
        active_idx = None
        _used_custom_resolver = False
        try:
            active_conn, active_idx = resolve_conn(
                config, provider, model, breaker=get_brk()
            )
        except TypeError:
            _used_custom_resolver = True
            active_conn, active_idx = resolve_conn(config, provider, model)
        if not active_conn:
            err = "Antigravity has no active connections"
            _obs.log_request(
                provider, model, 500, 0, 0, 0, 0, config,
                error_msg=err, request_id=_req_id,
            )
            return JSONResponse({"ok": False, "error": err}, status_code=500)

        token = await ensure_tok(provider, active_conn, prov)
        if not token:
            err = "Antigravity has no stored OAuth token"
            _obs.log_request(
                provider, model, 500, 0, 0, 0, 0, config,
                error_msg=err, request_id=_req_id,
            )
            return JSONResponse({"ok": False, "error": err}, status_code=500)

        integration = ag_settings_fn()
        combo_alias = integration.get("mappings", {}).get(model)
        if not combo_alias:
            _fz_key, _fz_note = fuzzy_fn(
                model, {"aliases": dict.fromkeys(integration.get("mappings", {}) or {})}
            )
            if _fz_note and _fz_key in integration.get("mappings", {}):
                print(_fz_note, flush=True)
                combo_alias = integration["mappings"][_fz_key]
        if combo_alias and not is_known_target_fn(config, combo_alias):
            print(
                f"[AntigravityTest] dropping dead mapping target {combo_alias!r} "
                f"for {model!r}; treating slot as native.",
                flush=True,
            )
            combo_alias = None

        if not combo_alias:
            if not is_known_target_fn(config, model):
                native_resp = await test_native_fn(
                    provider, model, token, config, _req_id, _t0
                )
                _n_status = getattr(native_resp, "status_code", 200)
                if (
                    _n_status in (401, 403, 429)
                    and active_idx is not None
                    and not _used_custom_resolver
                ):
                    _raw_err = getattr(native_resp, "body", b"")
                    _err_txt = (
                        _raw_err.decode("utf-8", errors="replace")
                        if isinstance(_raw_err, (bytes, bytearray))
                        else str(_raw_err)
                    )
                    _cb = get_brk()
                    if _cb is not None:
                        _cb.record_outcome(
                            provider, model, active_idx, _n_status, error_msg=_err_txt
                        )
                    _tried_indices = {active_idx}
                    _conns_list = (
                        prov.get("connections") if isinstance(prov, dict) else []
                    )
                    for _ in range(max(0, len(_conns_list or []) - 1)):
                        try:
                            _next_conn, _next_idx = resolve_conn(
                                config, provider, model, breaker=_cb
                            )
                        except TypeError:
                            break
                        if (
                            not _next_conn
                            or _next_idx is None
                            or _next_idx in _tried_indices
                        ):
                            break
                        _tried_indices.add(_next_idx)
                        _next_tok = await ensure_tok(provider, _next_conn, prov)
                        if not _next_tok:
                            continue
                        native_resp = await test_native_fn(
                            provider, model, _next_tok, config, _req_id, _t0
                        )
                        _n_status = getattr(native_resp, "status_code", 200)
                        if _n_status < 400:
                            break
                        if _n_status in (401, 403, 429) and _cb is not None:
                            _raw_err2 = getattr(native_resp, "body", b"")
                            _err_txt2 = (
                                _raw_err2.decode("utf-8", errors="replace")
                                if isinstance(_raw_err2, (bytes, bytearray))
                                else str(_raw_err2)
                            )
                            _cb.record_outcome(
                                provider,
                                model,
                                _next_idx,
                                _n_status,
                                error_msg=_err_txt2,
                            )
                return native_resp
            combo_alias = model

        probe_body = {
            "model": combo_alias,
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 8,
            "temperature": 0,
            "stream": False,
        }
        try:
            resp = await asyncio.wait_for(process_fn(probe_body), timeout=45.0)
        except asyncio.TimeoutError:
            _t1 = time.time()
            detail = "Probe timed out after 45s"
            _obs.log_request(
                provider, model, 504, _t1 - _t0, 0, 0, 0, config,
                error_msg=detail, request_id=_req_id,
            )
            return JSONResponse(
                {"ok": False, "status": 504, "error": detail}, status_code=504
            )
        status = getattr(resp, "status_code", 200)
        _t1 = time.time()

        if status >= 400:
            raw = getattr(resp, "body", b"")
            try:
                detail = (
                    raw.decode("utf-8", errors="replace")
                    if isinstance(raw, (bytes, bytearray))
                    else str(raw)
                )
            except Exception:
                detail = f"HTTP {status}"
            _obs.log_request(
                provider, model, status, _t1 - _t0, 0, 0, 0, config,
                error_msg=detail[:800], request_id=_req_id,
            )
            return JSONResponse(
                {"ok": False, "status": status, "error": detail[:800]}, status_code=status
            )

        in_tokens = out_tokens = 0
        reply = ""
        try:
            raw = getattr(resp, "body", b"")
            if raw:
                j = json.loads(raw)
                usage = j.get("usage", {}) or j.get("usageMetadata", {})
                in_tokens = (
                    usage.get("prompt_tokens")
                    or usage.get("promptTokenCount")
                    or usage.get("input_tokens")
                    or 0
                )
                out_tokens = (
                    usage.get("completion_tokens")
                    or usage.get("candidatesTokenCount")
                    or usage.get("output_tokens")
                    or 0
                )
                if isinstance(in_tokens, str):
                    try:
                        in_tokens = int(in_tokens)
                    except ValueError:
                        in_tokens = 0
                if isinstance(out_tokens, str):
                    try:
                        out_tokens = int(out_tokens)
                    except ValueError:
                        out_tokens = 0
                choices = j.get("choices", [])
                if choices and isinstance(choices, list):
                    reply = choices[0].get("message", {}).get("content", "") or ""
        except Exception:
            pass

        _obs.log_request(
            provider, model, status, _t1 - _t0,
            in_tokens, out_tokens, in_tokens + out_tokens,
            config, request_id=_req_id,
        )
        return JSONResponse(
            {
                "ok": True,
                "status": status,
                "combo_alias": combo_alias,
                "in_tokens": in_tokens,
                "out_tokens": out_tokens,
                "total_tokens": in_tokens + out_tokens,
                "reply": reply[:100],
            }
        )
    except Exception as e:
        _obs.log_request(
            provider, model, 500, time.time() - _t0, 0, 0, 0, config,
            error_msg=str(e), request_id=_req_id,
        )
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)
