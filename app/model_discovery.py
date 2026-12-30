"""
Dynamic model discovery: probes upstream /v1/models endpoints for providers
that support OpenAI-compatible model listing.
"""
import time
import logging
from typing import Any
import httpx

logger = logging.getLogger(__name__)

# Cache: provider_id -> (timestamp, models_list)
_discovered_cache: dict[str, tuple[float, list[dict]]] = {}
_CACHE_TTL = 300  # 5 minutes

# Providers that do NOT support upstream /v1/models probing
# Kiro uses CodeWhisperer protocol, no models endpoint
_STATIC_ONLY_PROVIDERS = {"kiro", "ollama", "cursor"}


def _get_probe_url(base_url: str, provider_format: str) -> str | None:
    """Build the models probe URL for a provider based on its format."""
    base = base_url.rstrip("/")
    provider_format = (provider_format or "").lower()
    
    if provider_format in ("openai", "openai-responses", ""):
        # Most providers use /v1/models
        if "/v1" in base:
            return f"{base}/models"
        return f"{base}/v1/models"
    elif provider_format == "anthropic":
        if "/v1" in base:
            return f"{base}/models"
        return f"{base}/v1/models"
    elif provider_format == "gemini":
        # Google Generative Language API (AI Studio). The router default base is
        # the OpenAI-compat surface (.../v1beta/openai); models.list lives on the
        # native surface one level up. Accept an explicit connection base_url in
        # any of these shapes without ever doubling the version segment.
        _native = base
        if _native.endswith("/openai"):
            _native = _native[: -len("/openai")]
        if _native.endswith(("/v1beta", "/v1alpha", "/v1")):
            return f"{_native}/models"
        return f"{_native}/v1beta/models"
    elif provider_format == "kiro":
        return None  # No models endpoint
    else:
        return None


def _get_auth_headers(provider_id: str, provider_config: dict) -> dict[str, str]:
    """Extract auth + identity headers from provider config.

    Uses the same header_profile injection as live egress so gated providers
    (AgentRouter / Claude Code identity) do not 401 on /models probes.
    """
    headers = {"Content-Type": "application/json", "Accept": "application/json"}

    # Try first enabled connection
    # Guard: provider_config / connections may be malformed (None, bare string,
    # non-dict entries). Skip unusable shapes instead of crashing the probe.
    if not isinstance(provider_config, dict):
        provider_config = {}
    connections = provider_config.get("connections", []) or []
    if not isinstance(connections, list):
        connections = []
    active_conn: dict = {}
    for conn in connections:
        if not isinstance(conn, dict):
            continue
        if not conn.get("enabled", True):
            continue
        api_key = conn.get("api_key", "")
        if api_key:
            # Connections persist secrets as the Fernet/DPAPI ``enc:`` envelope.
            # Decrypt before the key leaves the process; plaintext passes through
            # unchanged. Without this the ciphertext itself is sent upstream and
            # every provider answers 400/401 "API key not valid".
            try:
                from app.crypto import decrypt_value

                api_key = decrypt_value(str(api_key))
            except Exception:
                pass
            if isinstance(api_key, str) and api_key.startswith("enc:"):
                # Still ciphertext: decryptor unavailable/failed. Never leak the
                # envelope upstream — report a config error instead.
                return headers
            # Determine auth scheme by provider_id / wire format
            if provider_id in ("claude", "anthropic"):
                headers["x-api-key"] = api_key
                headers["anthropic-version"] = "2023-06-01"
            elif (provider_config.get("format") or "").lower() == "gemini":
                # Google Generative Language API authenticates API keys through
                # x-goog-api-key; "Authorization: Bearer" is for OAuth2 access
                # tokens only, so a Bearer-only probe gets 401/403 from Google.
                headers["x-goog-api-key"] = api_key
                _gemini_base = (_get_provider_base_url(provider_id, provider_config) or "").lower()
                if "googleapis.com" not in _gemini_base:
                    # Non-Google Gemini-format proxy: keep Bearer as well.
                    headers["Authorization"] = f"Bearer {api_key}"
            else:
                headers["Authorization"] = f"Bearer {api_key}"
            active_conn = conn
        break

    try:
        from app.main import _inject_provider_headers, _STEALTH_USER_AGENTS
        _inject_provider_headers(headers, provider_id or "", active_conn or {}, provider_config or {})
        if "User-Agent" not in headers:
            _ua = _STEALTH_USER_AGENTS.get(provider_id or "")
            if _ua:
                headers["User-Agent"] = _ua
    except Exception:
        # Fail-open: keep basic auth headers if main import fails in isolation.
        pass

    return headers


def _get_stealth_ua(provider_id: str, main_module=None) -> str | None:
    """Get stealth User-Agent for a provider."""
    # Import from main to avoid duplication
    try:
        if main_module is None:
            from app.main import _STEALTH_USER_AGENTS
        else:
            from app.main import _STEALTH_USER_AGENTS
        return _STEALTH_USER_AGENTS.get(provider_id)
    except Exception:
        return None


def _get_provider_base_url(provider_id: str, provider_config: dict, main_module=None) -> str:
    """Resolve the base URL for a provider."""
    # Guard: provider_config / connections may be malformed (None, bare string,
    # non-dict entries). Normalise so URL resolution cannot raise.
    if not isinstance(provider_config, dict):
        provider_config = {}
    _conns = provider_config.get("connections", []) or []
    # Check connections for base_url
    for conn in (_conns if isinstance(_conns, list) else []):
        if not isinstance(conn, dict):
            continue
        if conn.get("enabled", True) and conn.get("base_url"):
            return conn["base_url"]
    
    # Check provider-level base_url
    if provider_config.get("base_url"):
        return provider_config["base_url"]
    
    # Fall back to PROVIDER_DEFAULT_URLS
    try:
        if main_module is None:
            from app.main import PROVIDER_DEFAULT_URLS
        else:
            from app.main import PROVIDER_DEFAULT_URLS
        return PROVIDER_DEFAULT_URLS.get(provider_id, "")
    except Exception:
        return ""


async def discover_models(
    provider_id: str,
    provider_config: dict,
    http_client: httpx.AsyncClient,
    main_module=None,
) -> dict[str, Any]:
    """
    Probe upstream /v1/models endpoint for a provider.
    
    Returns:
        {
            "provider": provider_id,
            "discovered": True/False,
            "models": [{"id": "...", "object": "model", "owned_by": provider_id}],
            "error": "error message" or None,
            "source": "upstream" or "static" or "cache"
        }
    """
    # Check cache first
    cached = _discovered_cache.get(provider_id)
    if cached and (time.time() - cached[0]) < _CACHE_TTL:
        return {
            "provider": provider_id,
            "discovered": True,
            "models": cached[1],
            "error": None,
            "source": "cache"
        }
    
    # Static-only providers (no upstream models endpoint)
    if provider_id in _STATIC_ONLY_PROVIDERS:
        # Return models from config
        static_models = []
        _static_rows = provider_config.get("models", []) or []
        for m in (_static_rows if isinstance(_static_rows, list) else []):
            if isinstance(m, dict) and m.get("enabled", True):
                static_models.append({"id": m.get("id"), "object": "model", "owned_by": provider_id})
        return {
            "provider": provider_id,
            "discovered": False,
            "models": static_models,
            "error": None,
            "source": "static"
        }
    
    # Resolve base URL
    base_url = _get_provider_base_url(provider_id, provider_config, main_module)
    if not base_url:
        return {
            "provider": provider_id,
            "discovered": False,
            "models": [],
            "error": f"No base URL configured for provider '{provider_id}'",
            "source": "error"
        }
    
    # Build probe URL
    provider_format = provider_config.get("format", "openai")
    probe_url = _get_probe_url(base_url, provider_format)
    if not probe_url:
        return {
            "provider": provider_id,
            "discovered": False,
            "models": [],
            "error": f"Provider format '{provider_format}' does not support model discovery",
            "source": "error"
        }
    
    # Build auth headers
    headers = _get_auth_headers(provider_id, provider_config)
    stealth_ua = _get_stealth_ua(provider_id, main_module)
    if stealth_ua:
        headers["User-Agent"] = stealth_ua
    
    try:
        _is_gemini = (provider_format or "").lower() == "gemini"
        resp = await http_client.get(
            probe_url,
            headers=headers,
            timeout=15.0,
            params={"pageSize": 1000} if _is_gemini else None,
        )
        if resp.status_code != 200:
            return {
                "provider": provider_id,
                "discovered": False,
                "models": [],
                "error": f"Upstream returned {resp.status_code}",
                "source": "error"
            }
        
        data = resp.json()
        # Gemini models.list is paginated (nextPageToken; default page size 50):
        # follow every page so discovery returns the complete upstream catalogue.
        if _is_gemini and isinstance(data, dict):
            _page_token = data.get("nextPageToken")
            _pages = 0
            while isinstance(_page_token, str) and _page_token and _pages < 20:
                _pages += 1
                _next = await http_client.get(
                    probe_url,
                    headers=headers,
                    timeout=15.0,
                    params={"pageSize": 1000, "pageToken": _page_token},
                )
                if _next.status_code != 200:
                    break
                _page = _next.json()
                if not isinstance(_page, dict) or not isinstance(_page.get("models"), list):
                    break
                data.setdefault("models", []).extend(_page["models"])
                _page_token = _page.get("nextPageToken")
        models = []
        
        # OpenAI format: {"data": [{"id": "..."}, ...]}
        if isinstance(data, dict) and "data" in data:
            for m in data["data"]:
                model_id = m.get("id") if isinstance(m, dict) else str(m)
                if model_id:
                    entry = {"id": model_id, "object": "model", "owned_by": provider_id}
                    if isinstance(m, dict) and isinstance(m.get("owned_by"), str) and m["owned_by"].strip():
                        entry["upstream_owned_by"] = m["owned_by"].strip()
                    models.append(entry)
        
        # Gemini format: {"models": [{"name": "models/gemini-pro"}, ...]}
        elif isinstance(data, dict) and "models" in data:
            _seen_ids: set[str] = set()
            for m in data["models"]:
                model_name = m.get("name", "") if isinstance(m, dict) else str(m)
                # Strip "models/" prefix
                if model_name.startswith("models/"):
                    model_name = model_name[7:]
                if model_name and model_name not in _seen_ids:
                    _seen_ids.add(model_name)
                    models.append({"id": model_name, "object": "model", "owned_by": provider_id})
        
        # Cache results
        _discovered_cache[provider_id] = (time.time(), models)
        
        return {
            "provider": provider_id,
            "discovered": True,
            "models": models,
            "error": None,
            "source": "upstream"
        }
    
    except Exception as e:
        logger.warning(f"Model discovery failed for {provider_id}: {e}")
        return {
            "provider": provider_id,
            "discovered": False,
            "models": [],
            "error": str(e),
            "source": "error"
        }


def clear_discovery_cache(provider_id: str | None = None):
    """Clear the discovery cache for a provider, or all providers if None."""
    if provider_id:
        _discovered_cache.pop(provider_id, None)
    else:
        _discovered_cache.clear()
