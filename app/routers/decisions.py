"""Decisions API pass-through for Google's decision models (gemini-decision-1 et al.).

Decision models answer typed yes/no (noul), multiple-choice (choice) and rubric
(score) questions with calibrated probabilities. They emit zero output tokens and
expose a single method, createDecision, so they cannot be served by
/v1/chat/completions and never appear in a chat-only model probe.

Standalone by design: nothing here imports app.main at module level (helpers are
resolved through sys.modules at call time), so a failed load of this file cannot
take the router down. It becomes reachable only once app.main includes its router.

Wire contract (Google's REST shape, 1:1):
    POST /v1/decisions
    {"model": "gemini-decision-1", "input": "...", "questions": {...}}
"""
import sys

import httpx
from fastapi import APIRouter
from fastapi.responses import JSONResponse, Response
from starlette.requests import Request

router = APIRouter()

# Google's documented Decisions API endpoint (v1beta). Pinned rather than derived
# from the connection base_url: that base is the OpenAI-compat root
# (/v1beta/openai/), which does not host /decisions.
DECISIONS_UPSTREAM_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"


def _main_mod():
    """Return the loaded app.main module, or None when it is not imported yet."""
    return sys.modules.get("app.main")


def _hook(name, fallback=None):
    """Resolve a helper from app.main (parity with the other inference routers)."""
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


def _body_error(body) -> str | None:
    """Return a client-facing message when the body is not a valid Decisions request."""
    if not isinstance(body, dict):
        return "Request body must be a JSON object."
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        return "'model' must be a non-empty string."
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        return "'input' must be a non-empty string."
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        return "'questions' must be a non-empty object."
    return None


@router.post("/v1/decisions")
async def decisions_proxy(request: Request):
    """Pass Decisions requests to Google, sharing the gemini provider's keys and breaker."""
    config = _hook("cs_get_config")()
    body = await _hook("_safe_request_json")(request)
    problem = _body_error(body)
    if problem:
        return JSONResponse({"detail": problem}, status_code=400)

    provider_name, target_model = _hook("_resolve_namespaced_model")(body["model"])
    if not provider_name:
        provider_name = _hook("find_provider_for_model")(body["model"], config)
        target_model = body["model"]

    # Only ids the operator listed under this provider may be proxied: the
    # namespace fallback in _resolve_namespaced_model would otherwise let any
    # "<ns>/<anything>" string through.
    # A bare `models:` key in YAML parses to None (not []), and a hand-edited
    # config can leave `providers` or the provider block null as well, so every
    # hop is type-checked before iteration: a malformed config must 404, not 500.
    providers = config.get("providers") if isinstance(config, dict) else None
    provider_cfg = providers.get(provider_name) if isinstance(providers, dict) else None
    models = provider_cfg.get("models") if isinstance(provider_cfg, dict) else None
    listed = any(
        m.get("id") == target_model
        for m in (models if isinstance(models, list) else ())
        if isinstance(m, dict)
    )
    if not provider_name or not listed:
        return JSONResponse(
            {"detail": f"Decision model '{body['model']}' is not configured on any provider."},
            status_code=404,
        )

    get_breaker = _hook("get_breaker")
    breaker = get_breaker() if get_breaker else None
    active_conn, conn_index = _hook("resolve_active_connection")(
        config, provider_name, target_model, breaker
    )
    if not active_conn:
        return JSONResponse(
            {"detail": f"No available connection for '{target_model}'."},
            status_code=503,
        )

    if breaker is not None:
        try:
            breaker.record_selection(provider_name, target_model, conn_index)
        except Exception:
            pass

    headers = {
        "x-goog-api-key": (active_conn.get("api_key") or "").strip(),
        "Content-Type": "application/json",
        "User-Agent": _hook("_STEALTH_USER_AGENTS", {}).get(provider_name) or "google-api-nodejs-client/9.15.1",
    }
    payload = dict(body)
    payload["model"] = target_model
    client = _hook("_get_client_for_proxy")(
        _hook("_effective_egress_proxy")(active_conn, provider_name)
    )
    try:
        upstream = await client.post(
            DECISIONS_UPSTREAM_URL,
            headers=_hook("_strip_bsl_identity_headers")(headers),
            json=payload,
        )
    except (httpx.TransportError, httpx.InvalidURL) as exc:
        if breaker is not None:
            try:
                breaker.record_outcome(provider_name, target_model, conn_index, 502, str(exc)[:400])
            except Exception:
                pass
        return JSONResponse({"detail": f"Decisions upstream unreachable: {exc}"}, status_code=502)
    if breaker is not None:
        try:
            breaker.record_outcome(
                provider_name,
                target_model,
                conn_index,
                upstream.status_code,
                "" if upstream.status_code == 200 else upstream.text[:400],
            )
        except Exception:
            pass
    # Raw pass-through (no JSON re-encoding): non-JSON upstream bodies such as
    # proxy HTML error pages or empty 204s reach the client byte-for-byte.
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "application/json"),
    )
