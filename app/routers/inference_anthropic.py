"""Anthropic Messages API router (/anthropic/v1/messages, /v1/messages) (Phase 3 Step 3.5).

Extracted from ``app/main.py`` preserving 100% monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import fnmatch
import sys

from fastapi import APIRouter, Request

from app.config_state import get_config as cs_get_config
from app.ls_components import (
    apply_ls_components_to_anthropic_body as _apply_ls_components_to_anthropic_body,
    get_ls_components_from_config as _get_ls_components_from_config,
)
from app.normalizer import UniversalNormalizer
from app.routers.inference_openai import _safe_request_json
from app.services.integrations_sync import _resolve_claude_code_alias

router = APIRouter()


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback=None):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return globals().get(name, fallback)


def _preserve_anthropic_prompt_cache_key(anthropic_body: dict, openai_body: dict) -> dict:
    """D2 prompt_cache_key passthrough (anthropic-wire ingress).

    normalize_to_openai_from_anthropic rebuilds the payload field-by-field and
    drops prompt_cache_key; carry it explicitly so key-bound cache routing
    (Kimi / GPT-5.6) survives the Anthropic→OpenAI wire hop. Passthrough only:
    never generates or overwrites. Fail-open.
    """
    try:
        if isinstance(anthropic_body, dict) and isinstance(openai_body, dict):
            key = anthropic_body.get("prompt_cache_key")
            if isinstance(key, str) and key:
                openai_body["prompt_cache_key"] = key
    except Exception:
        pass  # fail-open
    return openai_body


@router.post("/anthropic/v1/messages")
@router.post("/v1/messages")
async def anthropic_messages(request: Request):
    cs_get_config = _hook("cs_get_config")
    _process_chat_completion = _hook("_process_chat_completion")
    config = cs_get_config()
    body = await _safe_request_json(request)

    # ── Claude Code Alias Resolution ──
    # Maps Claude Code's hardcoded model names (claude-sonnet-*, claude-opus-*, etc)
    # to BSL combo/provider models defined in config.yaml.
    # This endpoint is only hit by Claude Code (no other client sends Anthropic format).
    model_aliases = config.get("claude_code_aliases", {})
    raw_model = body.get("model", "")
    _raw_prefix = str(raw_model or "").split("/", 1)[0] if "/" in str(raw_model or "") else ""
    _is_explicit_provider_model = bool(_raw_prefix and _raw_prefix in (config.get("providers") or {}))
    if not _is_explicit_provider_model:
        integration_target = _resolve_claude_code_alias(config, raw_model)
        if integration_target:
            body["model"] = integration_target
        elif raw_model in model_aliases:
            body["model"] = model_aliases[raw_model]
        else:
            # Wildcard match (e.g. "*sonnet*" -> combo_sonnet)
            for pattern, alias in model_aliases.items():
                if fnmatch.fnmatch(raw_model.lower(), pattern.lower()):
                    body["model"] = alias
                    break

    # Unified 4-Plane Modular Switchboard for Claude Code (/v1/messages):
    # 0.0ms fast-path when `apply_claude_code` is OFF or all Plane 1/3/4 wire flags are ON.
    _apply_ls_components_to_anthropic_body(body, _get_ls_components_from_config(config))

    openai_body = UniversalNormalizer.normalize_to_openai_from_anthropic(body)
    openai_body = _preserve_anthropic_prompt_cache_key(body, openai_body)
    openai_body["_bsl_original_model"] = raw_model
    return await _hook("_process_chat_completion", _process_chat_completion)(openai_body, client_wants_anthropic=True, request=request)

