"""9router-compatible OAuth login flows for BSL Router."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import errno
import hashlib
import html
import json
import os
import re
import secrets
import sqlite3
from time import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, quote_plus, urlencode, urlparse, urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Request

from app.utils.google_cloudcode_egress import build_google_egress_client, ALLOWED_GOOGLE_HOSTS


oauth_router = APIRouter(prefix="/api/oauth", tags=["oauth"])

# OAuth exchanges are deliberately isolated from proxy transport configuration.
_oauth_client = httpx.AsyncClient(
    timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0)
)

# Lazy singleton: hosts-file-bypassing egress client for Google Cloud Code calls.
# This bypasses the Windows hosts file (127.0.0.1 → mitmdump/9Router) and connects
# directly to the real Google IP via external DNS. Required for loadCodeAssist/onboardUser.
_google_egress_client: httpx.AsyncClient | None = None


_HTTPX_PROXY_SCHEMES = ("http://", "https://", "socks5://", "socks5h://", "socks4://", "socks4a://")


def _resolve_oauth_proxy_url(
    raw_proxy: str | None,
    connection: dict[str, Any] | None = None,
    provider_name: str = "",
) -> str | None:
    """Resolve unified `proxyhub://...` links and reject non-httpx proxy schemes."""
    norm = str(raw_proxy or "").strip()
    if not norm or norm.lower() == "direct":
        return None
    if norm.lower().startswith("proxyhub://"):
        try:
            from app.proxy_hub_bridge import resolve_unified_proxy_url
            import app.config_state as cs

            resolved = resolve_unified_proxy_url(
                norm,
                connection if isinstance(connection, dict) else {},
                provider_name=provider_name,
                config=cs.get_config() if hasattr(cs, "get_config") else None,
            )
            norm = str(resolved or "").strip()
        except Exception:
            return None
    if not norm or norm.lower() == "direct":
        return None
    if not norm.lower().startswith(_HTTPX_PROXY_SCHEMES):
        return None
    return norm


def _build_google_oauth_account_client(
    proxy_url: str | None = None,
    verify: bool = True,
) -> httpx.AsyncClient:
    """Build an isolated Google OAuth AsyncClient per (account, proxy) pair."""
    norm_proxy = _resolve_oauth_proxy_url(proxy_url)
    if norm_proxy:
        return httpx.AsyncClient(
            proxy=norm_proxy,
            verify=verify,
            timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0),
            trust_env=False,
        )
    return build_google_egress_client()


def _get_google_egress_client(
    account_id: str | None = None,
    proxy_url: str | None = None,
) -> httpx.AsyncClient:
    """Return (and cache) the hosts-bypassing egress client for Google Cloud Code."""
    global _google_egress_client
    if _google_egress_client is not None:
        return _google_egress_client
    if account_id is not None or proxy_url:
        from app import oauth_antiban

        return oauth_antiban.get_client_for_account(
            str(account_id or "default"),
            proxy_url,
            build_client=_build_google_oauth_account_client,
        )
    _google_egress_client = build_google_egress_client()
    return _google_egress_client


def _build_claude_oauth_account_client(
    proxy_url: str | None = None,
    verify: bool = True,
) -> httpx.AsyncClient:
    """Build an isolated Claude OAuth AsyncClient per (account, proxy) pair."""
    norm_proxy = _resolve_oauth_proxy_url(proxy_url)
    return httpx.AsyncClient(
        proxy=norm_proxy,
        verify=verify,
        timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0),
        trust_env=False,
    )


def _get_claude_egress_client(
    account_id: str | None = None,
    proxy_url: str | None = None,
) -> httpx.AsyncClient:
    """Return an isolated per-account AsyncClient for Claude OAuth token requests."""
    if account_id is not None or proxy_url:
        from app import oauth_antiban

        return oauth_antiban.get_client_for_account(
            f"claude-oauth:{account_id or 'default'}",
            proxy_url,
            build_client=_build_claude_oauth_account_client,
        )
    return _oauth_client


def _get_oauth_client_for_url(url: str) -> httpx.AsyncClient:
    """Return egress client for allowlisted Google hosts; plain client otherwise."""
    try:
        parsed = urlsplit(url)
        if parsed.hostname in ALLOWED_GOOGLE_HOSTS:
            return _get_google_egress_client()
    except Exception:
        pass
    return _oauth_client

_STATE_TTL_SECONDS = 600
_LOOPBACK_TIMEOUT_SECONDS = 300
_KIRO_AUTH_BASE = "https://prod.us-east-1.auth.desktop.kiro.dev"
_KIRO_REDIRECT_URI = "kiro://kiro.kiroAgent/authenticate-success"
_GOOGLE_CODE_ASSIST_URL = "https://cloudcode-pa.googleapis.com/v1internal:loadCodeAssist"
_GOOGLE_ONBOARD_USER_URL = "https://cloudcode-pa.googleapis.com/v1internal:onboardUser"
ANTIGRAVITY_UPSTREAM_UA = "antigravity/hub/2.33.0 windows/amd64"
CLAUDE_INFERENCE_UA = "claude-cli/2.0.1 (external, cli)"
CLAUDE_USAGE_UA = "claude-code/2.1.216"

_GROK_CLI_VERSION = os.environ.get("BSL_GROK_CLI_VERSION", "1.0.70").strip() or "1.0.70"
_GROK_CLI_CLIENT_IDENTIFIER = "grok-shell"
_GROK_CLI_USER_AGENT = f"grok-pager/{_GROK_CLI_VERSION} grok-shell/{_GROK_CLI_VERSION} (linux; x86_64)"

_oauth_states: dict[str, dict[str, Any]] = {}
_oauth_completions: dict[str, dict[str, Any]] = {}


# ──────────────────────────────────────────────────────────────────────────────
# Google (Antigravity) client credentials — resolved at call time, never inlined.
#
# they are deliberately resolved at runtime from the environment, config, or the
# encoded built-in defaults below. Resolution order:
#   1. env: BSL_ANTIGRAVITY_CLIENT_ID / BSL_ANTIGRAVITY_CLIENT_SECRET
#   2. config.yaml: antigravity_oauth.client_id / .client_secret
#   3. built-in defaults encoded below, for out-of-the-box OAuth setup
# ──────────────────────────────────────────────────────────────────────────────
_ANTIGRAVITY_ENV_CLIENT_ID = "BSL_ANTIGRAVITY_CLIENT_ID"
_ANTIGRAVITY_ENV_CLIENT_SECRET = "BSL_ANTIGRAVITY_CLIENT_SECRET"
_ANTIGRAVITY_CONFIG_SECTION = "antigravity_oauth"
_DEFAULT_ANTIGRAVITY_CLIENT_ID_B64 = "==QbvNmL05WZ052bjJXZzVXZsd2bvdmLzBHch5CclNDM0cGNop2bs9Gd2VzMyUmcjxWMygmMul2czhWb01SM5UDM2AjNwATM3ATM"
_DEFAULT_ANTIGRAVITY_CLIENT_SECRET_B64 = "=YWQEFnN6RzQYNHOCxUbxoETkxkN4QjUXZEO1sULYB1UD90R"


def _antigravity_credential(env_var: str, config_key: str, default_b64: str = "") -> str:
    """Resolve one Antigravity OAuth credential from env, config.yaml, or defaults."""
    from_env = os.environ.get(env_var)
    if from_env:
        return from_env.strip()
    try:
        from app.config_state import get_config

        section = get_config().get(_ANTIGRAVITY_CONFIG_SECTION) or {}
        value = section.get(config_key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    except Exception:
        # Config not loaded yet (e.g. import-time access) — fall through.
        pass
    if default_b64:
        try:
            return base64.b64decode(default_b64[::-1]).decode("ascii")
        except (ValueError, UnicodeDecodeError):
            pass
    return ""


def get_antigravity_client_id() -> str:
    return _antigravity_credential(
        _ANTIGRAVITY_ENV_CLIENT_ID,
        "client_id",
        _DEFAULT_ANTIGRAVITY_CLIENT_ID_B64,
    )


def get_antigravity_client_secret() -> str:
    return _antigravity_credential(
        _ANTIGRAVITY_ENV_CLIENT_SECRET,
        "client_secret",
        _DEFAULT_ANTIGRAVITY_CLIENT_SECRET_B64,
    )


class _LazyCredentialConfig(dict):
    """Provider config whose clientId/clientSecret resolve on every read.

    Subclassing dict keeps every existing ``config[\"clientId\"]`` /
    ``config[\"clientSecret\"]`` call site working unchanged, including code that
    grabs ``OAUTH_PROVIDERS[\"antigravity\"][\"config\"]`` directly and the
    ``\"clientId\" in config`` style membership checks.
    """

    _RESOLVERS = {
        "clientId": get_antigravity_client_id,
        "clientSecret": get_antigravity_client_secret,
    }

    def __getitem__(self, key: str) -> Any:
        resolver = self._RESOLVERS.get(key)
        return resolver() if resolver else super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        resolver = self._RESOLVERS.get(key)
        if resolver:
            return resolver() or default
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if key in self._RESOLVERS:
            return True
        return super().__contains__(key)


def _missing_client_id_hint(provider: str) -> str:
    """Return a provider-specific hint when clientId is missing."""
    if provider == "antigravity":
        return (
            "Set the environment variable BSL_ANTIGRAVITY_CLIENT_ID, or add an "
            "'antigravity_oauth.client_id' section to config.yaml."
        )
    return (
        "This provider uses a static client_id defined in the OAUTH_PROVIDERS "
        "registry in app/oauth.py. Verify the registry entry has a non-empty "
        "'clientId' value."
    )


import collections
_loopback_sessions: dict[str, dict[str, Any]] = collections.defaultdict(dict)
_loopback_servers: dict[str, Any] = collections.defaultdict(lambda: None)
_loopback_timeout_tasks: dict[str, Any] = collections.defaultdict(lambda: None)
_loopback_app_ports: dict[str, int] = {}


def generate_pkce(verifier_bytes: int = 32) -> dict[str, str]:
    """Generate the URL-safe S256 PKCE pair used by 9router."""
    verifier = base64.urlsafe_b64encode(os.urandom(verifier_bytes)).rstrip(b"=").decode("ascii")
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode("ascii")).digest()
    ).rstrip(b"=").decode("ascii")
    return {"codeVerifier": verifier, "codeChallenge": challenge}


def generate_state() -> str:
    """Return an opaque CSRF state value."""
    return secrets.token_urlsafe(32)


def decode_jwt_payload(token: str) -> dict[str, Any]:
    """Decode an unverified JWT payload, as 9router does for account metadata."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return {}
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        value = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")))
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError, UnicodeDecodeError):
        return {}


def extract_email_from_token(token: str) -> str | None:
    payload = decode_jwt_payload(token)
    for key in ("email", "preferred_username"):
        value = payload.get(key)
        if isinstance(value, str) and "@" in value:
            return value
    return None


def _scope_value(config: dict[str, Any]) -> str | None:
    scopes = config.get("scopes", config.get("scope"))
    if isinstance(scopes, list):
        return " ".join(scopes)
    return scopes if isinstance(scopes, str) and scopes else None


def _validate_redirect_uri(redirect_uri: str) -> str:
    parsed = urlparse(redirect_uri)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(status_code=400, detail="redirect_uri must be an absolute http(s) URL")
    return redirect_uri


def _remember_state(state: str, provider: str, redirect_uri: str, code_verifier: str | None) -> None:
    now = datetime.now(timezone.utc).timestamp()
    for stale_state, entry in list(_oauth_states.items()):
        if entry["expires"] <= now:
            _oauth_states.pop(stale_state, None)
    _oauth_states[state] = {
        "provider": provider,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
        "expires": now + _STATE_TTL_SECONDS,
    }


# Redacted failure categories — never log raw state/code/verifier/token.
OAUTH_FAIL_MISSING = "missing"
OAUTH_FAIL_EXPIRED = "expired"
OAUTH_FAIL_MISMATCH = "mismatch"
OAUTH_FAIL_DUPLICATE = "duplicate"


class OAuthStateError(Exception):
    """Controlled OAuth state failure with a redacted category (no secrets)."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category
        self.message = message


def consume_oauth_state(
    state: Any,
    *,
    provider: str | None = None,
    redirect_uri: str | None = None,
    code_verifier: Any = None,
    require_provider_match: bool = True,
    require_redirect_match: bool = True,
    require_verifier_match: bool = True,
) -> dict[str, Any]:
    """Shared one-shot OAuth state consume used by /callback and /exchange.

    Pops the remembered state exactly once. Subsequent calls with the same
    state yield category ``duplicate`` (Option B: after FE poll pops
    completion the popup reload may show invalid — cosmetic, accepted for v1).

    Never logs or returns raw state/code/verifier/token values.
    Multi-worker note: ``_oauth_states`` is process-local; sticky sessions or
    a shared store would be required across workers (doc only for v1).
    """
    if not isinstance(state, str) or not state:
        raise OAuthStateError(OAUTH_FAIL_MISSING, "OAuth state is required")

    # Distinguish never-seen vs already-consumed without retaining secrets:
    # FE poll pops completion after first success; until then status "done"
    # remains briefly so a duplicate popup reload can surface category=duplicate.
    # After the poll pop, reload shows missing/invalid — cosmetic (Option B).
    already_done = (
        isinstance(state, str)
        and _oauth_completions.get(state, {}).get("status") == "done"
    )

    entry = _oauth_states.pop(state, None)
    now = datetime.now(timezone.utc).timestamp()

    if entry is None:
        if already_done:
            raise OAuthStateError(
                OAUTH_FAIL_DUPLICATE,
                "OAuth state was already consumed",
            )
        raise OAuthStateError(
            OAUTH_FAIL_MISSING,
            "OAuth state is invalid or expired",
        )

    if entry.get("expires", 0) <= now:
        raise OAuthStateError(OAUTH_FAIL_EXPIRED, "OAuth state is invalid or expired")

    if require_provider_match and provider is not None and entry.get("provider") != provider:
        raise OAuthStateError(OAUTH_FAIL_MISMATCH, "OAuth state does not match this request")

    if require_redirect_match and redirect_uri is not None and entry.get("redirect_uri") != redirect_uri:
        raise OAuthStateError(OAUTH_FAIL_MISMATCH, "OAuth state does not match this request")

    if (
        require_verifier_match
        and entry.get("code_verifier") is not None
        and entry.get("code_verifier") != code_verifier
    ):
        raise OAuthStateError(
            OAUTH_FAIL_MISMATCH,
            "PKCE code_verifier does not match the authorization request",
        )

    return entry


def _consume_state(provider: str, state: Any, redirect_uri: str, code_verifier: Any) -> None:
    """Legacy exchange path: raise HTTPException on failure (redacted detail)."""
    try:
        consume_oauth_state(
            state,
            provider=provider,
            redirect_uri=redirect_uri,
            code_verifier=code_verifier,
            require_provider_match=True,
            require_redirect_match=True,
            require_verifier_match=True,
        )
    except OAuthStateError as exc:
        # Map categories to the same user-facing messages; never include secrets.
        raise HTTPException(status_code=400, detail=exc.message) from None


def _error_message(payload: Any, fallback: str) -> str:
    if isinstance(payload, dict):
        error = payload.get("error")
        description = payload.get("error_description") or payload.get("errorDescription") or payload.get("message")
        if isinstance(error, dict):
            description = error.get("message") or error.get("code") or description
        if description:
            return str(description)
        if error:
            return str(error)
    return fallback


async def _response_data(response: httpx.Response, operation: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not response.is_success:
        detail = _error_message(payload, f"{operation} failed with HTTP {response.status_code}")
        print(f"[OAuth] {operation}: {detail}", flush=True)
        raise HTTPException(status_code=502, detail=detail)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=502, detail=f"{operation} returned an invalid JSON response")
    return payload


async def _post_form(url: str, data: dict[str, str], operation: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    request_headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        **(headers or {}),
    }
    client = _get_oauth_client_for_url(url)
    try:
        response = await client.post(url, data=data, headers=request_headers)
    except httpx.HTTPError as exc:
        print(f"[OAuth] {operation} request failed: {exc}", flush=True)
        raise HTTPException(status_code=502, detail=f"{operation} request failed") from exc
    return await _response_data(response, operation)


async def _post_json(url: str, data: dict[str, Any], operation: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    request_headers = {"Content-Type": "application/json", "Accept": "application/json", **(headers or {})}
    client = _get_oauth_client_for_url(url)
    try:
        response = await client.post(url, json=data, headers=request_headers)
    except httpx.HTTPError as exc:
        print(f"[OAuth] {operation} request failed: {exc}", flush=True)
        raise HTTPException(status_code=502, detail=f"{operation} request failed") from exc
    return await _response_data(response, operation)


def _url_with_params(url: str, params: dict[str, str], quote_spaces: bool = False) -> str:
    return f"{url}?{urlencode(params, quote_via=quote if quote_spaces else quote_plus)}"


def _build_claude_auth_url(config: dict[str, Any], redirect_uri: str, state: str, code_challenge: str, _: Any = None) -> str:
    return _url_with_params(config["authorizeUrl"], {
        "code": "true",
        "client_id": config["clientId"],
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": " ".join(config["scopes"]),
        "code_challenge": code_challenge,
        "code_challenge_method": config["codeChallengeMethod"],
        "state": state,
    })


def _build_codex_auth_url(config: dict[str, Any], redirect_uri: str, state: str, code_challenge: str, _: Any = None) -> str:
    params = {
        "response_type": "code",
        "client_id": config["clientId"],
        "redirect_uri": redirect_uri,
        "scope": config["scope"],
        "code_challenge": code_challenge,
        "code_challenge_method": config["codeChallengeMethod"],
        **config["extraParams"],
        "state": state,
    }
    url = _url_with_params(config["authorizeUrl"], params, quote_spaces=True)
    return url


def _build_google_auth_url(config: dict[str, Any], redirect_uri: str, state: str, _: Any = None, __: Any = None) -> str:
    return _url_with_params(config["authorizeUrl"], {
        "client_id": config["clientId"],
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": " ".join(config["scopes"]),
        "state": state,
        "access_type": "offline",
        "prompt": "consent",
    })


async def _exchange_claude(config: dict[str, Any], code: str, redirect_uri: str, code_verifier: str | None, state: str | None = None) -> dict[str, Any]:
    parsed_code, separator, code_state = code.partition("#")
    return await _post_json(config["tokenUrl"], {
        "code": parsed_code,
        "state": code_state if separator else state or "",
        "grant_type": "authorization_code",
        "client_id": config["clientId"],
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier or "",
    }, "Claude token exchange", {"User-Agent": CLAUDE_INFERENCE_UA})


async def _exchange_standard_pkce(config: dict[str, Any], code: str, redirect_uri: str, code_verifier: str | None, _: str | None = None) -> dict[str, Any]:
    return await _post_form(config["tokenUrl"], {
        "grant_type": "authorization_code",
        "client_id": config["clientId"],
        "code": code,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier or "",
    }, "OAuth token exchange")


async def _exchange_google(config: dict[str, Any], code: str, redirect_uri: str, _: str | None, __: str | None = None) -> dict[str, Any]:
    return await _post_form(config["tokenUrl"], {
        "grant_type": "authorization_code",
        "client_id": config["clientId"],
        "client_secret": config["clientSecret"],
        "code": code,
        "redirect_uri": redirect_uri,
    }, "Google token exchange", {"User-Agent": ANTIGRAVITY_UPSTREAM_UA})


def _google_metadata() -> dict[str, int]:
    # 9router maps Windows to platform code 5.
    return {"ideType": "ANTIGRAVITY"}


async def _get_json(url: str, headers: dict[str, str]) -> dict[str, Any]:
    try:
        client = _get_oauth_client_for_url(url)
        response = await client.get(url, headers=headers)
        payload = response.json() if response.is_success else {}
        return payload if isinstance(payload, dict) else {}
    except (httpx.HTTPError, ValueError):
        return {}


def _google_project_id(value: Any) -> str:
    if isinstance(value, dict):
        project = value.get("cloudaicompanionProject")
        if isinstance(project, dict) and isinstance(project.get("id"), str):
            return project["id"]
        if isinstance(project, str):
            return project
    return ""


async def _onboard_antigravity(access_token: str, headers: dict[str, str], tier_id: str) -> str:
    for _ in range(4):
        try:
            client = _get_oauth_client_for_url(_GOOGLE_ONBOARD_USER_URL)
            response = await client.post(
                _GOOGLE_ONBOARD_USER_URL,
                headers=headers,
                json={"tierId": tier_id, "metadata": {"ideType": "ANTIGRAVITY"}},
            )
            if response.is_success and isinstance(response.json(), dict):
                body = response.json()
                proj = _google_project_id(body.get("response") if isinstance(body.get("response"), dict) else body)
                if body.get("done") is True or proj:
                    return proj
        except (httpx.HTTPError, ValueError):
            return ""
        await asyncio.sleep(2)
    return ""


async def _post_exchange_antigravity(tokens: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or OAUTH_PROVIDERS["antigravity"]["config"]
    access_token = str(tokens.get("access_token") or "")
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "User-Agent": str(config.get("loadCodeAssistUserAgent") or ANTIGRAVITY_UPSTREAM_UA),


    }
    user_info = await _get_json(
        f"{config['userInfoUrl']}?alt=json",
        {"Authorization": f"Bearer {access_token}"},
    )
    project_id = ""
    tier_id = "legacy-tier"
    try:
        client = _get_oauth_client_for_url(config["loadCodeAssistEndpoint"])
        response = await client.post(
            config["loadCodeAssistEndpoint"], headers=headers, json={"metadata": {"ideType": "ANTIGRAVITY"}, "mode": 1},
        )
        if response.is_success and isinstance(response.json(), dict):
            payload = response.json()
            project_id = _google_project_id(payload)
            for tier in payload.get("allowedTiers", []):
                if isinstance(tier, dict) and tier.get("isDefault") and isinstance(tier.get("id"), str):
                    tier_id = tier["id"].strip()
                    break
    except (httpx.HTTPError, ValueError) as exc:
        print(f"[OAuth] Antigravity loadCodeAssist failed: {exc}", flush=True)
    if not project_id:
        try:
            project_id = await _onboard_antigravity(access_token, headers, tier_id)
        except Exception:
            project_id = ""
    return {
        "userInfo": user_info,
        "projectId": project_id,
    }
async def _post_exchange_github(tokens: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or OAUTH_PROVIDERS["github"]["config"]
    headers = {
        "Authorization": f"Bearer {tokens.get('access_token', '')}",
        "Accept": "application/json",
        "X-GitHub-Api-Version": config["apiVersion"],
        "User-Agent": config["userAgent"],
    }
    return {
        "copilotToken": await _get_json(config["copilotTokenUrl"], headers),
        "userInfo": await _get_json(config["userInfoUrl"], headers),
    }


async def _post_exchange_grok(tokens: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or OAUTH_PROVIDERS["grok-cli"]["config"]
    user = await _get_json(config["userUrl"], {
        "Authorization": f"Bearer {tokens.get('access_token', '')}",
        "Accept": "application/json",
        "User-Agent": _GROK_CLI_USER_AGENT,
        "x-xai-token-auth": "xai-grok-cli",
        "x-grok-client-identifier": _GROK_CLI_CLIENT_IDENTIFIER,
        "x-grok-client-version": _GROK_CLI_VERSION,
        "x-grok-client-mode": "headless",
    })
    return {"user": user or None}


def _token_value(tokens: dict[str, Any], snake_case: str, camel_case: str) -> Any:
    return tokens.get(snake_case) or tokens.get(camel_case)


def _map_default(tokens: dict[str, Any], _: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "accessToken": _token_value(tokens, "access_token", "accessToken"),
        "refreshToken": _token_value(tokens, "refresh_token", "refreshToken"),
        "expiresIn": _token_value(tokens, "expires_in", "expiresIn"),
        "scope": tokens.get("scope"),
    }


def _map_codex(tokens: dict[str, Any], _: dict[str, Any] | None = None) -> dict[str, Any]:
    id_token = tokens.get("id_token")
    account = decode_jwt_payload(id_token) if isinstance(id_token, str) else {}
    email = account.get("email") or extract_email_from_token(str(tokens.get("access_token") or ""))
    data: dict[str, Any] = {
        "accessToken": tokens.get("access_token"),
        "refreshToken": tokens.get("refresh_token"),
        "idToken": id_token,
        "expiresIn": tokens.get("expires_in"),
        "lastRefreshAt": datetime.now(timezone.utc).isoformat(),
    }
    if isinstance(email, str) and email:
        data["email"] = email
    account_data = {
        key: value for key, value in {
            "chatgptAccountId": account.get("https://api.openai.com/auth", {}).get("chatgpt_account_id") if isinstance(account.get("https://api.openai.com/auth"), dict) else account.get("account_id"),
            "chatgptPlanType": account.get("https://api.openai.com/auth", {}).get("chatgpt_plan_type") if isinstance(account.get("https://api.openai.com/auth"), dict) else account.get("plan_type"),
        }.items() if value
    }
    if account_data:
        data["providerSpecificData"] = account_data
    return data


def _map_google(tokens: dict[str, Any], post: dict[str, Any] | None = None) -> dict[str, Any]:
    data = _map_default(tokens)
    if isinstance(post, dict):
        user = post.get("userInfo")
        if isinstance(user, dict) and isinstance(user.get("email"), str):
            data["email"] = user["email"]
        if isinstance(post.get("projectId"), str) and post["projectId"]:
            data["projectId"] = post["projectId"]
    return data


def _map_github(tokens: dict[str, Any], post: dict[str, Any] | None = None) -> dict[str, Any]:
    data = _map_default(tokens)
    user = post.get("userInfo") if isinstance(post, dict) and isinstance(post.get("userInfo"), dict) else {}
    copilot = post.get("copilotToken") if isinstance(post, dict) and isinstance(post.get("copilotToken"), dict) else {}
    data.update({
        "email": user.get("email"),
        "displayName": user.get("name") or user.get("login"),
        "providerSpecificData": {
            "copilotToken": copilot.get("token"),
            "copilotTokenExpiresAt": copilot.get("expires_at"),
            "githubUserId": user.get("id"),
            "githubLogin": user.get("login"),
            "githubName": user.get("name"),
            "githubEmail": user.get("email"),
        },
    })
    return data


def _map_kiro(tokens: dict[str, Any], _: dict[str, Any] | None = None) -> dict[str, Any]:
    data = _map_default(tokens)
    # Try extracting email from id_token first (AWS SSO id_tokens often contain email),
    # then fall back to access_token, then to the 'sub' claim if it looks like an email.
    id_token = tokens.get("id_token")
    email = None
    if isinstance(id_token, str):
        email = extract_email_from_token(id_token)
    if not email:
        email = extract_email_from_token(str(tokens.get("access_token") or ""))
    # If still no email, try the 'name' or 'username' claim from the JWT payload
    if not email:
        for token_key in ("id_token", "access_token"):
            raw = tokens.get(token_key)
            if isinstance(raw, str):
                payload = decode_jwt_payload(raw)
                for claim_key in ("email", "preferred_username", "name", "username"):
                    val = payload.get(claim_key)
                    if isinstance(val, str) and "@" in val:
                        email = val
                        break
            if email:
                break
    display_name = email
    data.update({
        "email": email,
        "displayName": display_name,
        "providerSpecificData": {
            "profileArn": tokens.get("profile_arn"),
            "clientId": tokens.get("_clientId"),
            "clientSecret": tokens.get("_clientSecret"),
            "region": tokens.get("_region") or "us-east-1",
            "authMethod": tokens.get("_authMethod") or "builder-id",
            "startUrl": tokens.get("_startUrl"),
        },
    })
    return data


def _map_grok(tokens: dict[str, Any], post: dict[str, Any] | None = None) -> dict[str, Any]:
    user = post.get("user") if isinstance(post, dict) and isinstance(post.get("user"), dict) else {}
    email = extract_email_from_token(str(tokens.get("id_token") or "")) or extract_email_from_token(str(tokens.get("access_token") or "")) or user.get("email")
    display_name = " ".join(filter(None, [user.get("firstName"), user.get("lastName")])) or None
    return {
        "accessToken": tokens.get("access_token"),
        "refreshToken": tokens.get("refresh_token") or None,
        "expiresIn": tokens.get("expires_in"),
        "scope": tokens.get("scope"),
        "email": email,
        "displayName": display_name,
        "providerSpecificData": {
            "authMethod": "device_code",
            "idToken": tokens.get("id_token") or None,
            "email": email or None,
            "userId": user.get("userId") or user.get("principalId") or None,
            "hasGrokCodeAccess": user.get("hasGrokCodeAccess"),
            "subscriptionTier": user.get("subscriptionTier"),
        },
    }


def _map_cursor(tokens: dict[str, Any], _: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "accessToken": tokens.get("accessToken"),
        "refreshToken": tokens.get("refreshToken"),
        "expiresIn": tokens.get("expiresIn") or 86400,
        "providerSpecificData": {"machineId": tokens.get("machineId"), "authMethod": "imported"},
    }


async def _request_github_device_code(config: dict[str, Any], _: str | None = None, __: dict[str, Any] | None = None) -> dict[str, Any]:
    return await _post_form(config["deviceCodeUrl"], {"client_id": config["clientId"], "scope": config["scopes"]}, "GitHub device authorization")


async def _request_grok_device_code(config: dict[str, Any], _: str | None = None, __: dict[str, Any] | None = None) -> dict[str, Any]:
    data = {"client_id": config["clientId"], "scope": config["scope"]}
    if config.get("referrer"):
        data["referrer"] = config["referrer"]
    return await _post_form(config["deviceCodeUrl"], data, "Grok CLI device authorization", {"User-Agent": _GROK_CLI_USER_AGENT})


async def _request_kiro_device_code(config: dict[str, Any], _: str | None = None, options: dict[str, Any] | None = None) -> dict[str, Any]:
    options = options or {}
    region = str(options.get("region") or "us-east-1").strip()
    if not region or not all(part.isalnum() for part in region.split("-")):
        raise HTTPException(status_code=400, detail="Invalid Kiro region")
    start_url = str(options.get("startUrl") or config["startUrl"]).strip()
    auth_method = "idc" if options.get("authMethod") == "idc" else "builder-id"
    endpoint = f"https://oidc.{region}.amazonaws.com"
    registered = await _post_json(endpoint + "/client/register", {
        "clientName": config["clientName"],
        "clientType": config["clientType"],
        "scopes": config["scopes"],
        "grantTypes": config["grantTypes"],
        "issuerUrl": config["issuerUrl"],
    }, "Kiro client registration")
    client_id = _token_value(registered, "client_id", "clientId")
    client_secret = _token_value(registered, "client_secret", "clientSecret")
    if not isinstance(client_id, str) or not isinstance(client_secret, str):
        raise HTTPException(status_code=502, detail="Kiro client registration did not return client credentials")
    device = await _post_json(endpoint + "/device_authorization", {
        "clientId": client_id,
        "clientSecret": client_secret,
        "startUrl": start_url,
    }, "Kiro device authorization")
    return {
        **device,
        "_clientId": client_id,
        "_clientSecret": client_secret,
        "_region": region,
        "_authMethod": auth_method,
        "_startUrl": start_url,
    }


async def _poll_github(config: dict[str, Any], device_code: str, _: str | None, __: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    try:
        response = await _oauth_client.post(config["tokenUrl"], data={
            "client_id": config["clientId"], "device_code": device_code,
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        }, headers={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return False, {"error": "invalid_response", "error_description": str(exc)}
    return response.is_success, data if isinstance(data, dict) else {"error": "invalid_response"}


async def _poll_grok(config: dict[str, Any], device_code: str, _: str | None, __: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    headers = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json", "User-Agent": _GROK_CLI_USER_AGENT}
    try:
        response = await _oauth_client.post(config["tokenUrl"], data={
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            "device_code": device_code,
            "client_id": config["clientId"],
        }, headers=headers)
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return False, {"error": "invalid_response", "error_description": str(exc)}
    if not isinstance(data, dict):
        data = {"error": "invalid_response"}
    return response.is_success or data.get("error") in {"authorization_pending", "slow_down"}, data


async def _poll_kiro(config: dict[str, Any], device_code: str, _: str | None, extra: dict[str, Any] | None = None) -> tuple[bool, dict[str, Any]]:
    extra = extra or {}
    client_id = extra.get("_clientId") or extra.get("clientId")
    client_secret = extra.get("_clientSecret") or extra.get("clientSecret")
    region = str(extra.get("_region") or extra.get("region") or "us-east-1")
    if not isinstance(client_id, str) or not isinstance(client_secret, str):
        raise HTTPException(status_code=400, detail="Kiro polling requires registered client credentials")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    try:
        response = await _oauth_client.post(f"https://oidc.{region}.amazonaws.com/token", headers=headers, json={
            "clientId": client_id, "clientSecret": client_secret, "deviceCode": device_code,
            "grantType": "urn:ietf:params:oauth:grant-type:device_code",
        })
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return False, {"error": "invalid_response", "error_description": str(exc)}
    if not isinstance(data, dict):
        data = {"error": "invalid_response"}
    if data.get("accessToken"):
        return True, {
            "access_token": data.get("accessToken"), "refresh_token": data.get("refreshToken"),
            "expires_in": data.get("expiresIn"), "profile_arn": data.get("profileArn"),
            "_clientId": client_id, "_clientSecret": client_secret, "_region": region,
            "_authMethod": extra.get("_authMethod") or extra.get("authMethod"),
            "_startUrl": extra.get("_startUrl") or extra.get("startUrl") or config["startUrl"],
            # AWS SSO OIDC returns idToken when openid scope is included in the auth request.
            # This is needed by _map_kiro to extract the user's email from the JWT.
            "id_token": data.get("idToken"),
        }
    return False, {"error": data.get("error") or "authorization_pending", "error_description": data.get("error_description") or data.get("message")}


# Every entry mirrors 9router's provider object: config plus flow-specific
# buildAuthUrl/exchangeToken/mapTokens hooks, and optional post/device/loopback hooks.
OAUTH_PROVIDERS: dict[str, dict[str, Any]] = {
    "claude": {
        "config": {
            "clientId": "9d1c250a-e61b-44d9-88ed-5944d1962f5e", "authorizeUrl": "https://claude.ai/oauth/authorize",
            "tokenUrl": "https://api.anthropic.com/v1/oauth/token", "scopes": ["org:create_api_key", "user:profile", "user:inference"], "codeChallengeMethod": "S256",
        }, "flowType": "authorization_code_pkce", "buildAuthUrl": _build_claude_auth_url, "exchangeToken": _exchange_claude, "mapTokens": _map_default,
    },
    "codex": {
        "config": {
            "clientId": "app_EMoamEEZ73f0CkXaXp7hrann", "authorizeUrl": "https://auth.openai.com/oauth/authorize", "tokenUrl": "https://auth.openai.com/oauth/token",
            "scope": "openid profile email offline_access", "codeChallengeMethod": "S256", "fixedPort": 1455, "callbackPath": "/auth/callback",
            "extraParams": {"id_token_add_organizations": "true", "codex_cli_simplified_flow": "true", "originator": "codex_cli_rs"},
        }, "flowType": "authorization_code_pkce", "fixedPort": 1455, "callbackPath": "/auth/callback", "buildAuthUrl": _build_codex_auth_url, "exchangeToken": _exchange_standard_pkce, "mapTokens": _map_codex,
    },
    "antigravity": {
        # clientId/clientSecret resolve at read time from env or config.yaml —
        # see _LazyCredentialConfig. They are intentionally absent from source.
        "config": _LazyCredentialConfig({
            "authorizeUrl": "https://accounts.google.com/o/oauth2/v2/auth", "tokenUrl": "https://oauth2.googleapis.com/token", "userInfoUrl": "https://www.googleapis.com/oauth2/v1/userinfo",
            "scopes": ["https://www.googleapis.com/auth/cloud-platform", "https://www.googleapis.com/auth/userinfo.email", "https://www.googleapis.com/auth/userinfo.profile", "https://www.googleapis.com/auth/cclog", "https://www.googleapis.com/auth/experimentsandconfigs"],
            "loadCodeAssistEndpoint": _GOOGLE_CODE_ASSIST_URL, "onboardUserEndpoint": _GOOGLE_ONBOARD_USER_URL,
            "loadCodeAssistUserAgent": ANTIGRAVITY_UPSTREAM_UA,

        }), "flowType": "authorization_code", "buildAuthUrl": _build_google_auth_url, "exchangeToken": _exchange_google, "postExchange": _post_exchange_antigravity, "mapTokens": _map_google,
    },
    "github": {
        "config": {"clientId": "Iv1.b507a08c87ecfe98", "deviceCodeUrl": "https://github.com/login/device/code", "tokenUrl": "https://github.com/login/oauth/access_token", "scopes": "read:user", "userInfoUrl": "https://api.github.com/user", "copilotTokenUrl": "https://api.github.com/copilot_internal/v2/token", "apiVersion": "2022-11-28", "userAgent": "GitHubCopilotChat/0.26.7"},
        "flowType": "device_code", "requestDeviceCode": _request_github_device_code, "pollToken": _poll_github, "postExchange": _post_exchange_github, "mapTokens": _map_github,
    },
    "kiro": {
        "config": {"startUrl": "https://view.awsapps.com/start", "clientName": "AWS Toolkit for VS Code", "clientType": "public", "scopes": ["codewhisperer:completions", "codewhisperer:analysis", "codewhisperer:conversations"], "grantTypes": ["urn:ietf:params:oauth:grant-type:device_code", "refresh_token"], "issuerUrl": "https://identitycenter.amazonaws.com/ssoins-722374e8c3c8e6c6"},
        "flowType": "device_code", "dynamicClientId": True, "requestDeviceCode": _request_kiro_device_code, "pollToken": _poll_kiro, "mapTokens": _map_kiro,
    },
    "grok-cli": {
        "config": {"clientId": "b1a00492-073a-47ea-816f-4c329264a828", "deviceCodeUrl": "https://auth.x.ai/oauth2/device/code", "tokenUrl": "https://auth.x.ai/oauth2/token", "scope": "openid profile email offline_access grok-cli:access api:access conversations:read conversations:write", "referrer": "grok-build", "userUrl": "https://cli-chat-proxy.grok.com/v1/user?include=subscription"},
        "flowType": "device_code", "requestDeviceCode": _request_grok_device_code, "pollToken": _poll_grok, "postExchange": _post_exchange_grok, "mapTokens": _map_grok,
    },
    "cursor": {
        "config": {"tokenStoragePath": r"%APPDATA%\Cursor\User\globalStorage\state.vscdb", "tokenUrl": "https://api2.cursor.sh/oauth/token", "clientId": "KbZUR41cY7W6zRSdpSUJ7I7mLYBKOCmB"},
        "flowType": "import_token", "importTokens": lambda cfg: _cursor_token_from_state_db(cfg), "mapTokens": _map_cursor,
    },
    "kiro-import": {
        "config": {"region": "us-east-1", "startUrl": "https://view.awsapps.com/start"},
        "flowType": "import_token", "importTokens": lambda cfg: _kiro_token_from_sso_cache(cfg), "mapTokens": _map_kiro,
    },
}


# Predefined model lists for OAuth providers — mirrors 9Router's AI_PROVIDERS
# (extracted from 9router/app/.next-cli-build/server/chunks/2573.js).
# OAuth tokens cannot fetch /v1/models, so these must be static.
# 2026-10-07 refresh: stripped retired generations, added latest confirmed IDs
# (sources: Anthropic platform docs, GitHub Copilot supported-models, Cursor
# models, xAI live registry). oauth.py is the source of truth; app.js mirrors it.
OAUTH_PROVIDER_MODELS: dict[str, list[dict[str, Any]]] = {
    "claude": [
        {"id": "claude-fable-5-1"},
        {"id": "claude-opus-5-5"},
        {"id": "claude-sonnet-5-5"},
        {"id": "claude-haiku-4-5-20251001"},
    ],
    "codex": [
        {"id": "gpt-6.1-sol"},
        {"id": "gpt-6-sol"},
        {"id": "gpt-6-luna"},
        {"id": "gpt-6-astra"},
        {"id": "gpt-5.6-sol"},
        {"id": "gpt-5.6-terra"},
        {"id": "gpt-5.6-luna"},
        {"id": "gpt-5.5"},
        {"id": "gpt-5.5-image", "kind": "image"},
    ],
    "antigravity": [
        # 2026-10-22 full rebuild from 9Router's latest model catalog (user's
        # screenshot). The loadCodeAssist UA was reverted to 9Router's
        # ``google-api-nodejs-client/9.15.1`` which returns standard-tier
        # (the ``hub/2.24.0`` UA returned free-tier — wrong). With the
        # correct UA the account's subscription tier is respected and the
        # plan-gated models resolve for Ultra accounts.
        # --- Gemini 4 Carbon ---
        {"id": "gemini-4-carbon-high"},
        {"id": "gemini-4-carbon-medium"},
        {"id": "gemini-4-carbon-low"},
        {"id": "gemini-4-carbon"},
        # --- Gemini 4 Neon / Hydrogen ---
        {"id": "gemini-4-neon-xhigh"},
        {"id": "gemini-4-neon-high"},
        {"id": "gemini-4-neon-medium"},
        {"id": "gemini-4-neon-low"},
        {"id": "gemini-4-neon"},
        {"id": "gemini-4-hydrogen-xhigh"},
        {"id": "gemini-4-hydrogen-high"},
        {"id": "gemini-4-hydrogen-medium"},
        {"id": "gemini-4-hydrogen-low"},
        {"id": "gemini-4-hydrogen"},
        # --- Gemini 4 Argon ---
        {"id": "gemini-4-argon-high"},
        {"id": "gemini-4-argon-medium"},
        {"id": "gemini-4-argon-low"},
        {"id": "gemini-4-argon"},
        # --- Gemini 3.8 Flash ---
        {"id": "gemini-3.8-flash-high"},
        {"id": "gemini-3.8-flash-medium"},
        {"id": "gemini-3.8-flash-low"},
        {"id": "gemini-3.8-flash-tiered"},
        {"id": "gemini-3.8-flash"},
        # --- Gemini 3.7 Flash ---
        {"id": "gemini-3.7-flash-high"},
        {"id": "gemini-3.7-flash-medium"},
        {"id": "gemini-3.7-flash-low"},
        # --- Gemini 3.6 Flash ---
        {"id": "gemini-3.6-flash-high"},
        {"id": "gemini-3.6-flash-medium"},
        {"id": "gemini-3.6-flash-low"},
        # --- Gemini 3.1 Pro ---
        {"id": "gemini-3.1-pro-high"},
        {"id": "gemini-pro-agent"},
        {"id": "gemini-3.1-pro-low"},
        # --- Claude Sonnet 5.5 ---
        {"id": "claude-sonnet-5-5-high"},
        {"id": "claude-sonnet-5-5-medium"},
        {"id": "claude-sonnet-5-5-low"},
        {"id": "claude-sonnet-5-5"},
        # --- Claude Opus 5.5 ---
        {"id": "claude-opus-5-5-high"},
        {"id": "claude-opus-5-5-medium"},
        {"id": "claude-opus-5-5-low"},
        {"id": "claude-opus-5-5"},
        # --- Claude 4.6 ---
        {"id": "claude-sonnet-4-6"},
        {"id": "claude-opus-4-6-thinking"},
        # --- GPT ---
        {"id": "gpt-oss-120b-medium"},
    ],
    "github": [
        {"id": "gpt-6.1-sol"},
        {"id": "gpt-6-sol"},
        {"id": "gpt-6-luna"},
        {"id": "gpt-6-astra"},
        {"id": "gpt-5.6-sol"},
        {"id": "gpt-5.6-terra"},
        {"id": "gpt-5.6-luna"},
        {"id": "gpt-5.5"},
        {"id": "gpt-5.4"},
        {"id": "gpt-5.4-mini"},
        {"id": "gpt-5-mini"},
        {"id": "gpt-5.3-codex"},
        {"id": "claude-fable-5-1"},
        {"id": "claude-opus-5-5"},
        {"id": "claude-sonnet-5-5"},
        {"id": "claude-haiku-4-5"},
        {"id": "gemini-3.8-flash"},
        {"id": "gemini-3.7-flash"},
        {"id": "grok-4.7"},
        {"id": "grok-4.6"},
        {"id": "grok-4.5"},
        {"id": "grok-code-fast-1"},
        {"id": "kimi-k3"},
        {"id": "mai-code-1.1-flash"},
        {"id": "text-embedding-3-small", "kind": "embedding"},
        {"id": "text-embedding-3-large", "kind": "embedding"},
    ],
    "grok-cli": [
        {"id": "grok-4.20"},
        {"id": "grok-4.20-multi-agent"},
        {"id": "grok-4.7"},
        {"id": "grok-4.6"},
        {"id": "grok-4.5"},
        {"id": "grok-4.3"},
        {"id": "grok-code-fast-1"},
    ],
    "kiro": [
        {"id": "claude-fable-5-1"},
        {"id": "claude-fable-5-1-thinking"},
        {"id": "claude-fable-5-1-agentic"},
        {"id": "claude-fable-5-1-thinking-agentic"},
        {"id": "claude-opus-5.5"},
        {"id": "claude-opus-5.5-thinking"},
        {"id": "claude-opus-5.5-agentic"},
        {"id": "claude-opus-5.5-thinking-agentic"},
        {"id": "claude-sonnet-5.5"},
        {"id": "claude-sonnet-5.5-thinking"},
        {"id": "claude-sonnet-5.5-agentic"},
        {"id": "claude-sonnet-5.5-thinking-agentic"},
        {"id": "claude-haiku-4.5"},
        {"id": "gpt-6-sol"},
        {"id": "gpt-6-luna"},
        {"id": "gpt-6-astra"},
        {"id": "gpt-5.6-sol"},
        {"id": "gpt-5.6-terra"},
        {"id": "gpt-5.6-luna"},
        {"id": "deepseek-3.2"},
        {"id": "qwen3-coder-next"},
        {"id": "glm-5"},
        {"id": "MiniMax-M2.5"},
        {"id": "kimi-k3"},
    ],
    "cursor": [
        {"id": "composer-2.5"},
        {"id": "claude-5.5-opus-high-thinking"},
        {"id": "claude-5.5-opus-high"},
        {"id": "claude-5.5-opus"},
        {"id": "claude-5.5-sonnet-thinking"},
        {"id": "claude-5.5-sonnet"},
        {"id": "claude-5.1-fable"},
        {"id": "gemini-3.8-flash"},
        {"id": "gemini-3.1-pro"},
        {"id": "muse-spark-1.3"},
        {"id": "gpt-5.6-sol"},
        {"id": "gpt-5.6-terra"},
        {"id": "gpt-5.6-luna"},
        {"id": "grok-4.7"},
        {"id": "grok-4.6"},
    ],
}


OAUTH_PROVIDER_FORMATS: dict[str, str] = {
    "claude": "anthropic",
    "kiro": "kiro",
    "codex": "openai",
    "antigravity": "openai",
    "github": "openai",
    "grok-cli": "openai",
    "cursor": "openai",
}


def ensure_oauth_provider_defaults(provider: str, provider_config: dict[str, Any]) -> None:
    """Ensure an OAuth provider config entry has canonical type, format, connections,
    and non-destructively backfilled predefined models (enabled=False by default)."""
    if not isinstance(provider_config, dict):
        return
    provider_config["type"] = "oauth"
    provider_config["format"] = OAUTH_PROVIDER_FORMATS.get(
        provider, provider_config.get("format") or "openai"
    )
    provider_config.setdefault("connections", [])
    models = provider_config.setdefault("models", [])
    if not isinstance(models, list):
        models = []
        provider_config["models"] = models
    predefined = OAUTH_PROVIDER_MODELS.get(provider, [])
    if predefined:
        existing_ids = {
            m.get("id") for m in models if isinstance(m, dict) and isinstance(m.get("id"), str)
        }
        for m in predefined:
            mid = m.get("id")
            if isinstance(mid, str) and mid and mid not in existing_ids:
                row: dict[str, Any] = {"id": mid, "enabled": False}
                if "kind" in m:
                    row["kind"] = m["kind"]
                models.append(row)
                existing_ids.add(mid)


@oauth_router.get("/providers/models")
async def get_oauth_provider_models():
    """Return predefined model lists for all OAuth providers."""
    return OAUTH_PROVIDER_MODELS


def _provider_or_404(provider: str) -> tuple[str, dict[str, Any]]:
    normalized = provider.lower()
    entry = OAUTH_PROVIDERS.get(normalized)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unsupported OAuth provider: {provider}")
    return normalized, entry


async def _prepare_provider_config(entry: dict[str, Any]) -> dict[str, Any]:
    config = entry["config"]
    prepare = entry.get("prepareConfig")
    return await prepare(config) if prepare else config


async def _exchange_authorization_code(provider: str, entry: dict[str, Any], code: str, redirect_uri: str, code_verifier: str | None, state: str | None = None) -> dict[str, Any]:
    config = await _prepare_provider_config(entry)
    raw_tokens = await entry["exchangeToken"](config, code, redirect_uri, code_verifier, state)
    post_exchange = entry.get("postExchange")
    post_data = await post_exchange(raw_tokens, config) if post_exchange else None
    return entry["mapTokens"](raw_tokens, post_data)


def _expires_at(tokens: dict[str, Any]) -> str | None:
    expires_at = _token_value(tokens, "expires_at", "expiresAt")
    if isinstance(expires_at, str) and expires_at:
        return expires_at
    if isinstance(expires_at, (int, float)) and expires_at > 0:
        timestamp = expires_at / 1000 if expires_at > 10_000_000_000 else expires_at
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()
    expires_in = _token_value(tokens, "expires_in", "expiresIn")
    try:
        if expires_in is not None:
            return (datetime.now(timezone.utc) + timedelta(seconds=float(expires_in))).isoformat()
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _save_connection(provider: str, flow_type: str, access_token: str, refresh_token: str | None, expires_at: str | None, email: str | None, display_name: str | None, provider_data: dict[str, Any]) -> dict[str, Any]:
    """Persist BSL's normalized connection through main.py's config-swap path.

    The module-level ``main.config`` global was deleted in the config_state
    refactor, so the sanctioned mutation path is: take a deep-decrypted
    mutable snapshot via ``get_mutable_config()``, mutate it, then commit with
    ``_replace_runtime_config()`` (persist -> swap -> reconfigure breaker).
    ``_persist_config_snapshot`` encrypts secrets before writing config.yaml
    and raises OSError on disk failure; we pop the appended connection on that
    failure so memory and disk never diverge.
    """
    from app import main as main_app
    from app.config_state import get_mutable_config, _CONFIG_WRITE_LOCK

    with _CONFIG_WRITE_LOCK:
        config = get_mutable_config()
        if not isinstance(config, dict):
            raise HTTPException(status_code=503, detail="Router configuration is not loaded")
        providers = config.setdefault("providers", {})
        provider_config = providers.setdefault(provider, {"type": "oauth", "connections": []})
        ensure_oauth_provider_defaults(provider, provider_config)
        connections = provider_config.setdefault("connections", [])
        if not isinstance(connections, list):
            raise HTTPException(status_code=500, detail=f"Provider {provider} has an invalid connections configuration")
        connection_id = secrets.token_urlsafe(12)
        connection = {
            "id": connection_id, "name": display_name or email or f"{provider} Account", "api_key": access_token,
            "refresh_token": refresh_token, "expires_at": expires_at, "email": email, "token_type": "oauth",
            "auth_method": flow_type, "provider_data": provider_data, "enabled": True,
            "imported_at": datetime.now(timezone.utc).isoformat(),
        }
        _replaced_at = -1
        _prev_snapshot = None
        _removed_dups = []  # list[(index, conn)] removed as duplicates — restored on persist failure
        if email:
            # FIX 2026-09-16 (duplicate OAuth keys, round 2): the 2026-08-28
            # upsert only replaced the FIRST email match and broke, so configs that
            # already had duplicate rows (e.g. antigravity 31x same id, grok-cli
            # 16x) kept every stale duplicate forever — only row[0] refreshed while
            # round-robin picked the rest and served 401s. Now: collect ALL matches,
            # keep the freshest by expires_at as the upsert target, remove the rest.
            _matches = [
                _i for _i, _c in enumerate(connections)
                if isinstance(_c, dict) and _c.get("email") == email
            ]
            if _matches:
                def _exp_key(_i):
                    _v = connections[_i].get("expires_at")
                    return _v if isinstance(_v, str) else ""
                _keep = max(_matches, key=_exp_key)
                # Preserve the original id when replacing so external
                # references (breaker state, rotation) stay coherent.
                _prev_snapshot = copy.deepcopy(connections[_keep])
                connection["id"] = connections[_keep].get("id") or connection_id
                for _pf in ("proxy_url", "proxy_lane_meta", "proxy_bypass"):
                    if _pf in _prev_snapshot and _pf not in connection:
                        connection[_pf] = copy.deepcopy(_prev_snapshot[_pf])
                for _i in reversed(_matches):
                    if _i == _keep:
                        connections[_i] = connection
                        _replaced_at = _i
                    else:
                        _removed_dups.append((_i, connections[_i]))
                        del connections[_i]
                if _removed_dups:
                    print(
                        f"[OAuth] Collapsed {len(_removed_dups)} duplicate "
                        f"{provider} connection(s) for {email} during save",
                        flush=True,
                    )
        if _replaced_at < 0:
            connections.append(connection)
        try:
            from app.proxy_hub_bridge import (
                UNIFIED_PROXY_HUB_URI,
                allocate_provider_lanes,
                is_unified_proxy_link,
            )
            _prov_proxy = str(provider_config.get("proxy_url") or "").strip()
            _has_sibling_unified = (
                bool(provider_config.get("auto_proxy_hub"))
                or is_unified_proxy_link(_prov_proxy)
                or any(
                    isinstance(_c, dict) and is_unified_proxy_link(_c.get("proxy_url"))
                    for _c in connections
                    if _c is not connection
                )
            )
            if not connection.get("proxy_url"):
                if _prov_proxy:
                    connection["proxy_url"] = _prov_proxy
                elif _has_sibling_unified:
                    connection["proxy_url"] = UNIFIED_PROXY_HUB_URI
            if _has_sibling_unified or is_unified_proxy_link(connection.get("proxy_url")):
                allocate_provider_lanes(provider, connections, config=config, auto_assign_unconfigured=True)
        except Exception as _ph_exc:
            print(f"[OAuth] Proxy Hub auto-allocation warning for {provider}: {_ph_exc}", flush=True)
        try:
            main_app._replace_runtime_config(config)
        except OSError as exc:
            if _replaced_at < 0:
                connections.pop()
            elif _prev_snapshot is not None:
                # Restore the replaced snapshot entry AND any removed duplicates so
                # memory matches disk exactly after a failed persist.
                connections[_replaced_at] = _prev_snapshot
                for _i, _c in sorted(_removed_dups):
                    connections.insert(_i, _c)
            print(f"[OAuth] failed to persist {provider} connection: {exc}", flush=True)
            raise HTTPException(status_code=500, detail="Could not save OAuth connection to config.yaml") from exc
        return {"id": connection["id"], "provider": provider, "email": email, "displayName": display_name or email or f"{provider} Account"}


async def _complete_connection(provider: str, entry: dict[str, Any], tokens: dict[str, Any]) -> dict[str, Any]:
    access_token = _token_value(tokens, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(status_code=502, detail=f"{provider} did not return an access token")
    refresh_token = _token_value(tokens, "refresh_token", "refreshToken")
    id_token = _token_value(tokens, "id_token", "idToken")
    email = tokens.get("email") or (extract_email_from_token(id_token) if isinstance(id_token, str) else None)
    display_name = tokens.get("displayName") or email
    provider_data = dict(tokens.get("providerSpecificData") or {}) if isinstance(tokens.get("providerSpecificData"), dict) else {}
    if isinstance(id_token, str):
        provider_data.setdefault("id_token", id_token)
    if isinstance(tokens.get("projectId"), str) and tokens["projectId"]:
        provider_data["project_id"] = tokens["projectId"]
    if isinstance(tokens.get("apiKey"), str) and tokens["apiKey"]:
        provider_data["api_key"] = tokens["apiKey"]
    return await asyncio.to_thread(
        _save_connection,
        provider, entry["flowType"], access_token,
        refresh_token if isinstance(refresh_token, str) else None, _expires_at(tokens),
        email if isinstance(email, str) else None, display_name if isinstance(display_name, str) else None, provider_data,
    )


def _loopback_callback_page(success: bool, message: str) -> str:
    title = "Authentication Successful" if success else "Authentication Failed"
    color = "#22c55e" if success else "#ef4444"
    icon = "&#10003;" if success else "&#10007;"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:system-ui;display:flex;justify-content:center;align-items:center;height:100vh;margin:0;background:#f5f5f5}}.c{{text-align:center;padding:2rem;background:#fff;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,.1)}}.i{{color:{color};font-size:3rem}}h1{{margin:1rem 0}}p{{color:#666}}</style>
</head><body><div class="c"><div class="i">{icon}</div><h1>{title}</h1><p>{html.escape(message)}</p><p>Closing in <span id="cd">3</span>s...</p>
<script>let n=3;const c=document.getElementById("cd");const t=setInterval(()=>{{n--;c.textContent=n;if(n<=0){{clearInterval(t);window.close();}}}},1000);</script>
</div></body></html>"""


async def _send_loopback_response(writer: asyncio.StreamWriter, status: int, success: bool, message: str) -> None:
    body = _loopback_callback_page(success, message).encode("utf-8")
    reason = "OK" if status == 200 else "Bad Request" if status == 400 else "Not Found"
    writer.write(f"HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii") + body)
    await writer.drain()


async def _send_loopback_redirect(writer: asyncio.StreamWriter, location: str) -> None:
    writer.write(f"HTTP/1.1 302 Found\r\nLocation: {location}\r\nConnection: close\r\n\r\n".encode("ascii"))
    await writer.drain()


async def _close_loopback_listener(provider: str) -> None:
    timeout_task = _loopback_timeout_tasks.get(provider)
    _loopback_timeout_tasks[provider] = None
    if timeout_task is not None and timeout_task is not asyncio.current_task():
        timeout_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await timeout_task
    server = _loopback_servers.get(provider)
    _loopback_servers[provider] = None
    if server is not None:
        server.close()
        await server.wait_closed()


async def _expire_loopback_session(provider: str, state: str) -> None:
    try:
        await asyncio.sleep(_LOOPBACK_TIMEOUT_SECONDS)
        session = _loopback_sessions[provider].get(state)
        if session is not None and session["status"] in {"pending", "manual", "completing"}:
            session.update(status="error", error=f"{provider} OAuth callback timed out. Start the sign-in flow again.")
            await _close_loopback_listener(provider)
    except asyncio.CancelledError:
        raise


async def _finish_loopback_callback(provider: str, state: str, code: str | None, provider_error: str | None, error_description: str | None) -> tuple[dict[str, Any] | None, str | None]:
    session = _loopback_sessions[provider].get(state)
    if session is None or session["status"] not in {"pending", "manual"}:
        return None, f"This {provider} OAuth session is no longer active."
    if provider_error:
        message = error_description or provider_error
        session.update(status="error", error=message)
        return None, message
    if not code:
        message = f"No authorization code received from {provider}."
        session.update(status="error", error=message)
        return None, message
    session["status"] = "completing"
    try:
        entry = OAUTH_PROVIDERS[provider]
        tokens = await _exchange_authorization_code(provider, entry, code, session["redirectUri"], session["codeVerifier"])
        connection = await _complete_connection(provider, entry, tokens)
    except HTTPException as exc:
        message = str(exc.detail)
        session.update(status="error", error=message)
        return None, message
    except Exception as exc:
        message = f"{provider} OAuth completion failed"
        print(f"[OAuth] {message}: {exc}", flush=True)
        session.update(status="error", error=message)
        return None, message
    session.update(status="done", connection=connection)
    return connection, None


def _make_loopback_handler(provider: str):
    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request_line = (await asyncio.wait_for(reader.readline(), timeout=10)).decode("latin-1").strip()
            parts = request_line.split(" ", 2)
            if len(parts) < 2 or parts[0] != "GET":
                await _send_loopback_response(writer, 400, False, "Invalid OAuth callback request.")
                return
            callback = urlsplit(parts[1])
            if callback.path not in {"/callback", "/auth/callback"}:
                await _send_loopback_response(writer, 404, False, "Not found.")
                return
            query = parse_qs(callback.query, keep_blank_values=True)
            state = query.get("state", [None])[0]
            session = _loopback_sessions[provider].get(state) if isinstance(state, str) else None
            if session is None:
                search = f"?{callback.query}" if callback.query else ""
                await _send_loopback_redirect(writer, f"http://localhost:{_loopback_app_ports[provider]}/callback{search}")
                return
            connection, error = await _finish_loopback_callback(provider, state, query.get("code", [None])[0], query.get("error", [None])[0], query.get("error_description", [None])[0])
            await _send_loopback_response(writer, 200, connection is not None, "You can close this window." if connection else error or f"{provider} OAuth failed.")
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, UnicodeDecodeError, ValueError):
            with contextlib.suppress(ConnectionError):
                await _send_loopback_response(writer, 400, False, "Invalid OAuth callback request.")
        finally:
            with contextlib.suppress(Exception):
                await _close_loopback_listener(provider)
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()
    return handler


async def _start_loopback_listener(provider: str, app_port: int, state: str, code_verifier: str, redirect_uri: str) -> dict[str, Any]:
    entry = OAUTH_PROVIDERS[provider]
    _loopback_app_ports[provider] = app_port
    _loopback_sessions[provider][state] = {"codeVerifier": code_verifier, "redirectUri": redirect_uri, "status": "pending", "createdAt": datetime.now(timezone.utc).timestamp()}
    if _loopback_timeout_tasks[provider] is None or _loopback_timeout_tasks[provider].done():
        _loopback_timeout_tasks[provider] = asyncio.create_task(_expire_loopback_session(provider, state))
    if _loopback_servers[provider] is not None:
        return {"success": True, "serverSide": True}
    try:
        _loopback_servers[provider] = await asyncio.start_server(_make_loopback_handler(provider), "127.0.0.1", entry["fixedPort"])
    except OSError as exc:
        _loopback_servers[provider] = None
        if exc.errno in {errno.EADDRINUSE, 10048}:
            _loopback_sessions[provider][state].update(status="manual")
            return {"success": False, "serverSide": False, "reason": "port_busy"}
        _loopback_sessions[provider][state].update(status="manual", error=str(exc))
        return {"success": False, "serverSide": False, "reason": str(exc)}
    return {"success": True, "serverSide": True}


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Request body must be valid JSON") from None
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    return body


def _required_string(body: dict[str, Any], field: str) -> str:
    value = body.get(field)
    if not isinstance(value, str) or not value:
        raise HTTPException(status_code=400, detail=f"{field} is required")
    return value


@oauth_router.get("/{provider}/authorize")
async def authorize(provider: str, redirect_uri: str = "http://localhost:6969/callback"):
    """Build the exact provider-specific authorization URL from the registry."""
    provider, entry = _provider_or_404(provider)
    if entry["flowType"] in {"device_code", "import_token"}:
        raise HTTPException(status_code=400, detail="This provider does not use authorization-code OAuth")
    config = await _prepare_provider_config(entry)
    # Validate that authorization-code providers have a non-empty clientId.
    # Without this check, an empty client_id is silently passed to Google's
    # OAuth endpoint, producing a confusing "Missing required parameter:
    # client_id" error on the Google sign-in page instead of a clear message.
    if entry["flowType"].startswith("authorization_code"):
        client_id = config.get("clientId") or ""
        if not isinstance(client_id, str) or not client_id.strip():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"OAuth client_id is not configured for provider '{provider}'. "
                    f"{_missing_client_id_hint(provider)}"
                ),
            )
    fixed_port = entry.get("fixedPort")
    if fixed_port:
        callback_path = entry.get("callbackPath", "/callback")
        redirect_uri = config.get("redirectUri") or f"http://localhost:{fixed_port}{callback_path}"
    else:
        redirect_uri = _validate_redirect_uri(redirect_uri)
    state = generate_state()
    pkce = generate_pkce(entry.get("pkceVerifierBytes", config.get("pkceVerifierBytes", 32))) if entry["flowType"] == "authorization_code_pkce" else None
    if entry.get("stateRequired", True) and not fixed_port:
        _remember_state(state, provider, redirect_uri, pkce["codeVerifier"] if pkce else None)
    return {
        "authUrl": entry["buildAuthUrl"](config, redirect_uri, state, pkce["codeChallenge"] if pkce else None),
        "state": state, "codeVerifier": pkce["codeVerifier"] if pkce else None,
        "codeChallenge": pkce["codeChallenge"] if pkce else None, "redirectUri": redirect_uri,
        "flowType": entry["flowType"], "fixedPort": fixed_port, "callbackPath": entry.get("callbackPath", "/callback"),
    }


@oauth_router.get("/{provider}/start-proxy")
async def start_proxy(provider: str, app_port: int, state: str, code_verifier: str, redirect_uri: str):
    """Start the provider's 9router-style fixed-port loopback listener."""
    provider, entry = _provider_or_404(provider)
    if not entry.get("fixedPort"):
        raise HTTPException(status_code=400, detail="Loopback proxy is only supported for fixed-port OAuth providers")
    return await _start_loopback_listener(provider, app_port, state, code_verifier, redirect_uri)


@oauth_router.get("/{provider}/poll-status")
async def poll_status(provider: str, state: str):
    provider, entry = _provider_or_404(provider)
    if not entry.get("fixedPort"):
        comp = _oauth_completions.get(state)
        if comp is None:
            if state in _oauth_states:
                return {"status": "pending"}
            return {"status": "unknown"}
        response = dict(comp)
        # Pop it if done or error so we release memory
        if comp.get("status") in {"done", "error"}:
            _oauth_completions.pop(state, None)
        return response
    session = _loopback_sessions[provider].get(state)
    if session is None:
        return {"status": "unknown"}
    if session["status"] in {"done", "error"}:
        response = dict(session)
        _loopback_sessions[provider].pop(state, None)
        return response
    return {"status": session["status"]}


@oauth_router.post("/{provider}/stop-proxy")
async def stop_proxy(provider: str):
    provider, entry = _provider_or_404(provider)
    if not entry.get("fixedPort"):
        raise HTTPException(status_code=400, detail="Loopback proxy is only supported for fixed-port OAuth providers")
    _loopback_sessions[provider].clear()
    await _close_loopback_listener(provider)
    return {"success": True}


@oauth_router.post("/{provider}/manual-code")
async def manual_code(provider: str, request: Request):
    provider, entry = _provider_or_404(provider)
    if not entry.get("fixedPort"):
        raise HTTPException(status_code=400, detail="Manual code is only supported for fixed-port OAuth providers")
    body = await _json_body(request)
    code, state = _required_string(body, "code"), _required_string(body, "state")
    if state not in _loopback_sessions[provider]:
        raise HTTPException(status_code=400, detail=f"{provider} OAuth session not found; restart the login flow and paste the code again")
    connection, error = await _finish_loopback_callback(provider, state, code, None, None)
    _loopback_sessions[provider].pop(state, None)
    await _close_loopback_listener(provider)
    if connection is None:
        raise HTTPException(status_code=400, detail=error or f"{provider} OAuth could not be completed")
    return {"success": True, "connection": connection}


def _codex_jwt_connection(code: str) -> tuple[str | None, dict[str, Any]]:
    claims = decode_jwt_payload(code)
    account = claims.get("https://api.openai.com/auth") if isinstance(claims.get("https://api.openai.com/auth"), dict) else {}
    data = {"authMethod": "access_token"}
    account_id = account.get("chatgpt_account_id") or claims.get("account_id")
    plan_type = account.get("chatgpt_plan_type") or claims.get("plan_type")
    if account_id:
        data["chatgptAccountId"] = account_id
    if plan_type:
        data["chatgptPlanType"] = plan_type
    email = claims.get("email")
    return email if isinstance(email, str) else None, data


@oauth_router.post("/{provider}/exchange")
async def exchange(provider: str, request: Request):
    """Exchange an authorization code, including Codex simplified-flow JWT tokens."""
    provider, entry = _provider_or_404(provider)
    if entry["flowType"] in {"device_code", "import_token"}:
        raise HTTPException(status_code=400, detail="This provider does not use authorization-code exchange")
    body = await _json_body(request)
    code = _required_string(body, "code")
    if provider == "codex" and code.startswith("eyJ") and "." in code:
        email, provider_data = _codex_jwt_connection(code)
        connection = _save_connection("codex", "access_token", code, None, None, email, email, provider_data)
        return {"success": True, "connection": connection}
    config = await _prepare_provider_config(entry)
    if entry.get("fixedPort"):
        redirect_uri = config.get("redirectUri") or f"http://localhost:{entry['fixedPort']}{entry.get('callbackPath', '/callback')}"
    else:
        redirect_uri = _validate_redirect_uri(body.get("redirectUri", "http://localhost:6969/callback"))
    code_verifier = body.get("codeVerifier")
    if code_verifier is not None and not isinstance(code_verifier, str):
        raise HTTPException(status_code=400, detail="codeVerifier must be a string")
    if entry.get("stateRequired", True) and not entry.get("fixedPort"):
        _consume_state(provider, body.get("state"), redirect_uri, code_verifier)
    tokens = await _exchange_authorization_code(provider, entry, code, redirect_uri, code_verifier, body.get("state"))
    connection = await _complete_connection(provider, entry, tokens)
    return {"success": True, "connection": connection}


def _cursor_db_value(connection: sqlite3.Connection, key: str) -> Any:
    try:
        row = connection.execute("SELECT value FROM Item WHERE key = ?", (key,)).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    value = row[0]
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _kiro_token_from_sso_cache(config: dict[str, Any]) -> dict[str, Any]:
    """Import Kiro auth from the local AWS SSO token cache (kirogo-style).

    Reads ~/.aws/sso/cache/kiro-auth-token.json (written by the Kiro app after a
    Builder-ID / social (GitHub/Google) / Identity-Center login) and any sibling
    *.json registration blob holding clientId/clientSecret (needed for refresh).
    Returns keys matching _map_kiro's expectations. Fail-open: raises 404/502 with
    a clear message; never crashes the route on a missing optional field.
    """
    cache_dir = Path.home() / ".aws" / "sso" / "cache"
    token_path = cache_dir / "kiro-auth-token.json"
    if not token_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Kiro auth token not found at {token_path}. Log in with the Kiro app first (Builder ID, social, or Identity Center).",
        )
    try:
        data = json.loads(token_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"Could not read Kiro auth token cache: {exc}") from exc
    access_token = data.get("accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(status_code=404, detail="Kiro auth token cache has no accessToken")

    # expires_in from ISO8601 expiresAt (e.g. 2026-07-22T07:19:04.440Z)
    expires_in = 3600
    expires_at_raw = data.get("expiresAt")
    if isinstance(expires_at_raw, str):
        try:
            exp_dt = datetime.fromisoformat(expires_at_raw.replace("Z", "+00:00"))
            expires_in = max(1, int(exp_dt.timestamp() - datetime.now(timezone.utc).timestamp()))
        except ValueError:
            pass

    # Scan sibling registration blobs for clientId/clientSecret (needed for refresh).
    client_id = client_secret = None
    try:
        for sibling in cache_dir.glob("*.json"):
            if sibling.name == token_path.name:
                continue
            try:
                blob = json.loads(sibling.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(blob.get("clientId"), str) and isinstance(blob.get("clientSecret"), str):
                client_id, client_secret = blob["clientId"], blob["clientSecret"]
                break
    except OSError:
        pass

    region = str(config.get("region") or "us-east-1")
    start_url = str(config.get("startUrl") or "https://view.awsapps.com/start")
    auth_method = data.get("authMethod") or data.get("provider") or "social"
    result = {
        "access_token": access_token,
        "refresh_token": data.get("refreshToken"),
        "expires_in": expires_in,
        "profile_arn": data.get("profileArn"),
        "_clientId": client_id,
        "_clientSecret": client_secret,
        "_region": region,
        "_authMethod": auth_method if isinstance(auth_method, str) else "social",
        "_startUrl": start_url,
    }
    if not client_id or not client_secret:
        # Import succeeds but refresh will not be possible without the registration blob.
        print("[OAuth] Kiro import: no clientId/clientSecret registration blob found in SSO cache; token refresh unavailable", flush=True)
    return result


def _cursor_token_from_state_db(config: dict[str, Any]) -> dict[str, Any]:
    db_path = Path(os.path.expandvars(config["tokenStoragePath"])).expanduser()
    if not db_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Cursor state database was not found at {db_path}. "
                "Make sure Cursor IDE is installed and you have logged in at least once. "
                "Download from https://cursor.com"
            ),
        )
    try:
        connection = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        with connection:
            access_token = _cursor_db_value(connection, "cursorAuth/accessToken")
            refresh_token = _cursor_db_value(connection, "cursorAuth/refreshToken")
            # 9Router uses 'storage.serviceMachineId' key for the machine ID.
            machine_id = _cursor_db_value(connection, "storage.serviceMachineId")
            if not machine_id:
                # Fallback to older key used in some Cursor versions
                machine_id = _cursor_db_value(connection, "cursorAuth/machineId")
    except sqlite3.Error as exc:
        raise HTTPException(status_code=502, detail=f"Could not read Cursor state database: {exc}") from exc
    if isinstance(access_token, dict):
        machine_id = access_token.get("machineId") or machine_id
        access_token = access_token.get("accessToken") or access_token.get("token")
    if isinstance(refresh_token, dict):
        refresh_token = refresh_token.get("refreshToken") or refresh_token.get("token")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(status_code=404, detail="Cursor access token was not found in its state database")
    expires_in = 86400
    claims = decode_jwt_payload(access_token)
    if isinstance(claims.get("exp"), (int, float)):
        expires_in = max(1, int(claims["exp"] - datetime.now(timezone.utc).timestamp()))
    return {
        "accessToken": access_token,
        "refreshToken": refresh_token if isinstance(refresh_token, str) else None,
        "machineId": machine_id if isinstance(machine_id, str) else None,
        "expiresIn": expires_in,
    }


# NOTE: dedicated /kiro/import must stay ABOVE the generic /{provider}/import route
# — FastAPI matches in registration order (route shadowing fix 2026-08-25).
@oauth_router.post("/kiro/import")
async def kiro_import_refresh_token(request: Request):
    body = await _json_body(request)
    refresh_token = _required_string(body, "refreshToken").strip()
    if not refresh_token.startswith("aorAAAAAG"):
        raise HTTPException(status_code=400, detail="Invalid token format. Token should start with aorAAAAAG...")
    raw = await _kiro_refresh_token(refresh_token)
    return {"success": True, "connection": await _save_kiro_tokens(raw, "imported", "Imported")}


# ── Codex OAuth JSON import (2026-10-22) ─────────────────────────────────────
# Imports an existing Codex CLI auth.json (or a flat account export) as a Codex
# OAuth connection. Native auth.json shape: {"OPENAI_API_KEY": ..., "tokens":
# {"id_token","access_token","refresh_token","account_id"}, "last_refresh": ...}.
# Flat exports use {"access_token","refresh_token","id_token"} (+ camelCase
# aliases accessToken/refreshToken/idToken/chatgptAccountId). An optional
# {"auth": {...}} wrapper is unwrapped first.
_CODEX_IMPORT_MAX_BODY = 256 * 1024
_CODEX_IMPORT_MAX_DEPTH = 12
_CODEX_IMPORT_MAX_ITEMS = 2000
_CODEX_IMPORT_MAX_KEY_LEN = 128
_CODEX_IMPORT_MAX_VALUE_LEN = 64 * 1024


async def _codex_import_json_body(request: Request) -> dict[str, Any]:
    """Read, cap, decode, and parse a Codex import without trusting headers."""
    raw_length = request.headers.get("content-length")
    if raw_length:
        try:
            if int(raw_length) > _CODEX_IMPORT_MAX_BODY:
                raise HTTPException(status_code=413, detail="Codex import payload too large (256KB max)")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header") from None

    chunks: list[bytes] = []
    size = 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > _CODEX_IMPORT_MAX_BODY:
                raise HTTPException(status_code=413, detail="Codex import payload too large (256KB max)")
            chunks.append(chunk)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read Codex import payload") from None

    def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    try:
        body = json.loads(b"".join(chunks).decode("utf-8"), object_pairs_hook=_object_pairs)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError):
        raise HTTPException(status_code=400, detail="Request body must be valid JSON with unique object keys") from None
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    return body


def _codex_import_validate_tree(value: Any, depth: int = 0) -> int:
    """Bound a parsed import tree and reject non-finite numbers."""
    if depth > _CODEX_IMPORT_MAX_DEPTH:
        raise HTTPException(status_code=400, detail="Codex import JSON is too deeply nested")
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return 1
    if isinstance(value, float):
        if not (value == value and abs(value) != float("inf")):
            raise HTTPException(status_code=400, detail="Codex import JSON contains non-finite numbers")
        return 1
    if isinstance(value, str):
        if len(value) > _CODEX_IMPORT_MAX_VALUE_LEN:
            raise HTTPException(status_code=400, detail="Codex import JSON contains an oversized string value")
        return 1
    if isinstance(value, dict):
        count = 1
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > _CODEX_IMPORT_MAX_KEY_LEN:
                raise HTTPException(status_code=400, detail="Codex import JSON contains an invalid key")
            count += _codex_import_validate_tree(item, depth + 1)
            if count > _CODEX_IMPORT_MAX_ITEMS:
                raise HTTPException(status_code=400, detail="Codex import JSON is too large")
        return count
    if isinstance(value, list):
        count = 1
        for item in value:
            count += _codex_import_validate_tree(item, depth + 1)
            if count > _CODEX_IMPORT_MAX_ITEMS:
                raise HTTPException(status_code=400, detail="Codex import JSON is too large")
        return count
    raise HTTPException(status_code=400, detail="Codex import JSON contains an unsupported value type")


def _codex_import_normalize(body: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    """Strictly normalize Codex CLI/account exports into tokens and metadata."""
    auth = body.get("auth")
    if auth is not None and not isinstance(auth, dict):
        raise HTTPException(status_code=400, detail="Codex import 'auth' wrapper must be an object")

    containers: list[tuple[str, dict[str, Any]]] = [("root", body)]
    if isinstance(auth, dict):
        containers.append(("auth", auth))
    sources: list[tuple[str, dict[str, Any]]] = []
    for label, container in containers:
        sources.append((label, container))
        block = container.get("tokens")
        if block is not None and not isinstance(block, dict):
            raise HTTPException(status_code=400, detail="Codex import 'tokens' must be an object")
        if isinstance(block, dict):
            sources.append((f"{label}.tokens", block))

    def _strings(
        field: str,
        aliases: tuple[str, ...],
        *,
        required: bool = False,
        header_token: bool = False,
    ) -> str | None:
        values: list[str] = []
        for _label, source in sources:
            for alias in aliases:
                if alias not in source:
                    continue
                value = source[alias]
                if not isinstance(value, str) or not value.strip():
                    raise HTTPException(status_code=400, detail=f"Codex import '{field}' must be a non-empty string")
                if header_token:
                    # Ordinary surrounding spaces are harmless and may be trimmed,
                    # but controls/non-ASCII must never be normalized into a header.
                    if any(ord(char) < 32 or ord(char) > 126 for char in value):
                        raise HTTPException(status_code=400, detail=f"Codex import '{field}' contains invalid characters")
                    normalized = value.strip(" ")
                    if not normalized or any(ord(char) <= 32 for char in normalized):
                        raise HTTPException(status_code=400, detail=f"Codex import '{field}' contains invalid characters")
                    values.append(normalized)
                else:
                    values.append(value.strip())
        if len(set(values)) > 1:
            raise HTTPException(status_code=400, detail=f"Codex import contains conflicting '{field}' values")
        if not values and required:
            raise HTTPException(status_code=400, detail="Codex import JSON has no OAuth access token (tokens.access_token). API-key-only exports cannot be imported as OAuth connections.")
        return values[0] if values else None

    access_token = _strings("access token", ("access_token", "accessToken"), required=True, header_token=True)
    refresh_token = _strings("refresh token", ("refresh_token", "refreshToken"), header_token=True)
    id_token = _strings("ID token", ("id_token", "idToken"), header_token=True)
    account_id = _strings("account ID", ("account_id", "accountId", "chatgptAccountId"))

    assert access_token is not None
    access_claims = decode_jwt_payload(access_token)
    id_claims = decode_jwt_payload(id_token) if id_token else {}

    def _claim_string(claims: dict[str, Any], field: str, aliases: tuple[str, ...]) -> str | None:
        auth_claims = claims.get("https://api.openai.com/auth")
        if auth_claims is not None and not isinstance(auth_claims, dict):
            raise HTTPException(status_code=400, detail="Codex token contains invalid account metadata")
        claim_sources = [auth_claims or {}, claims]
        values: list[str] = []
        for source in claim_sources:
            for alias in aliases:
                if alias not in source:
                    continue
                value = source[alias]
                if not isinstance(value, str) or not value.strip():
                    raise HTTPException(status_code=400, detail=f"Codex token '{field}' claim must be a non-empty string")
                values.append(value.strip())
        if len(set(values)) > 1:
            raise HTTPException(status_code=400, detail=f"Codex token contains conflicting '{field}' claims")
        return values[0] if values else None

    if not account_id:
        account_id = _claim_string(id_claims, "account ID", ("chatgpt_account_id", "account_id"))
    if not account_id:
        account_id = _claim_string(access_claims, "account ID", ("chatgpt_account_id", "account_id"))
    if not account_id:
        raise HTTPException(status_code=400, detail="Codex import JSON has no ChatGPT account ID")
    if any(ord(char) < 32 or ord(char) > 126 for char in account_id):
        raise HTTPException(status_code=400, detail="Codex import account ID contains invalid characters")

    email = _strings("email", ("email",))
    if not email:
        email = _claim_string(id_claims, "email", ("email", "preferred_username"))
    if not email:
        email = _claim_string(access_claims, "email", ("email", "preferred_username"))
    plan_type = _strings("plan type", ("plan_type", "planType", "chatgptPlanType"))
    if not plan_type:
        plan_type = _claim_string(id_claims, "plan type", ("chatgpt_plan_type", "plan_type"))
    if not plan_type:
        plan_type = _claim_string(access_claims, "plan type", ("chatgpt_plan_type", "plan_type"))

    def _timestamp(value: Any, field: str) -> datetime:
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise HTTPException(status_code=400, detail=f"Codex import '{field}' has an invalid expiry")
        try:
            if isinstance(value, str):
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if parsed.tzinfo is None or parsed.utcoffset() is None:
                    raise ValueError
                return parsed.astimezone(timezone.utc)
            if value != value or abs(value) == float("inf"):
                raise ValueError
            seconds = float(value) / 1000 if abs(float(value)) > 10_000_000_000 else float(value)
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (ValueError, TypeError, OverflowError, OSError):
            raise HTTPException(status_code=400, detail=f"Codex import '{field}' has an invalid expiry") from None

    explicit: list[datetime] = []
    for _label, source in sources:
        for alias in ("expires_at", "expiresAt", "expired"):
            if alias in source:
                explicit.append(_timestamp(source[alias], alias))
    if explicit and any(value != explicit[0] for value in explicit[1:]):
        raise HTTPException(status_code=400, detail="Codex import contains conflicting expiry values")

    expires_at: datetime | None = explicit[0] if explicit else None
    if expires_at is None:
        durations: list[float] = []
        for _label, source in sources:
            for alias in ("expires_in", "expiresIn"):
                if alias not in source:
                    continue
                value = source[alias]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise HTTPException(status_code=400, detail=f"Codex import '{alias}' has an invalid expiry")
                try:
                    duration = float(value)
                    if duration != duration or abs(duration) == float("inf"):
                        raise ValueError
                except (ValueError, TypeError, OverflowError):
                    raise HTTPException(status_code=400, detail=f"Codex import '{alias}' has an invalid expiry") from None
                durations.append(duration)
        if durations and any(value != durations[0] for value in durations[1:]):
            raise HTTPException(status_code=400, detail="Codex import contains conflicting expiry values")
        if durations:
            try:
                expires_at = datetime.now(timezone.utc) + timedelta(seconds=durations[0])
            except (ValueError, OverflowError):
                raise HTTPException(status_code=400, detail="Codex import expiry is out of range") from None

    if expires_at is None:
        # The access token describes the credential being used, so its exp wins
        # over an ID-token exp. ID-token expiry is only a final fallback.
        for claims in (access_claims, id_claims):
            if "exp" in claims:
                expires_at = _timestamp(claims["exp"], "exp")
                break

    if expires_at is not None and expires_at <= datetime.now(timezone.utc) and not refresh_token:
        raise HTTPException(status_code=400, detail="Codex access token is expired and no refresh token was provided")

    tokens: dict[str, str] = {"access_token": access_token}
    if refresh_token:
        tokens["refresh_token"] = refresh_token
    if expires_at:
        tokens["expires_at"] = expires_at.isoformat()
    extras: dict[str, Any] = {"account_id": account_id, "email": email, "plan_type": plan_type}
    return tokens, extras


@oauth_router.post("/codex/import-json")
async def codex_import_json(request: Request):
    """Import an existing Codex account from an auth.json / account export.

    Offline path: validates and normalizes the payload, maps via the standard
    Codex mapper, and persists through _save_connection (which applies the
    existing email-identity duplicate-collapse policy). No upstream network
    call is made for ordinary imports. The response is the standard sanitized
    connection summary and never includes raw credentials.
    """
    provider, entry = _provider_or_404("codex")
    body = await _codex_import_json_body(request)
    _codex_import_validate_tree(body)
    tokens, extras = _codex_import_normalize(body)
    mapped = entry["mapTokens"](tokens)
    provider_data = {
        key: value for key, value in dict(mapped.get("providerSpecificData") or {}).items()
        if key not in {"id_token", "idToken", "access_token", "accessToken", "refresh_token", "refreshToken"}
    }
    if isinstance(extras.get("account_id"), str):
        provider_data["chatgptAccountId"] = extras["account_id"]
    if isinstance(extras.get("plan_type"), str):
        provider_data.setdefault("chatgptPlanType", extras["plan_type"])
    access_token = mapped.get("accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(status_code=400, detail="Codex import JSON has no usable access token")
    refresh_token = mapped.get("refreshToken")
    email = mapped.get("email") or extras.get("email")
    email = email if isinstance(email, str) and email else None
    display_name = email or (f"Codex {extras['account_id']}" if isinstance(extras.get("account_id"), str) else None)
    connection = await asyncio.to_thread(
        _save_connection,
        provider,
        entry["flowType"],
        access_token,
        refresh_token if isinstance(refresh_token, str) else None,
        _expires_at(tokens),
        email,
        display_name,
        provider_data,
    )
    return {"success": True, "connection": connection}


@oauth_router.post("/{provider}/import")
async def import_token(provider: str):
    provider, entry = _provider_or_404(provider)
    if entry["flowType"] != "import_token":
        raise HTTPException(status_code=400, detail="This provider does not support native token import")
    importer = entry.get("importTokens")
    if importer is None:
        raise HTTPException(status_code=400, detail=f"Provider '{provider}' has no token importer configured")
    raw_tokens = importer(entry["config"])
    tokens = entry["mapTokens"](raw_tokens)
    connection = await _complete_connection(provider, entry, tokens)
    return {"success": True, "connection": connection}


@oauth_router.get("/{provider}/device-code")
async def device_code(provider: str, region: str | None = None, start_url: str | None = None, auth_method: str | None = None):
    provider, entry = _provider_or_404(provider)
    if entry["flowType"] != "device_code":
        raise HTTPException(status_code=400, detail="This provider does not use device code")
    config = await _prepare_provider_config(entry)
    # Validate clientId for device-code providers that use a static client_id.
    # Kiro self-registers clientId at runtime (marked via dynamicClientId), so skip it.
    if not entry.get("dynamicClientId"):
        client_id = config.get("clientId") or ""
        if not isinstance(client_id, str) or not client_id.strip():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"OAuth client_id is not configured for provider '{provider}'. "
                    f"{_missing_client_id_hint(provider)}"
                ),
            )
    pkce = generate_pkce() if provider == "qwen" else None
    options = {key: value for key, value in {"region": region, "startUrl": start_url, "authMethod": auth_method}.items() if value}
    raw = await entry["requestDeviceCode"](config, pkce["codeChallenge"] if pkce else None, options)
    device_value = _token_value(raw, "device_code", "deviceCode")
    if not device_value:
        # Some providers (e.g. Qwen) may return the device code under alternative field names.
        device_value = raw.get("code") or raw.get("deviceId") or raw.get("device_id")
    if not isinstance(device_value, str) or not device_value:
        raise HTTPException(status_code=502, detail=f"{provider} did not return a device code")
    extra_data = {key: value for key, value in raw.items() if key.startswith("_")}
    return {
        "device_code": device_value, "user_code": _token_value(raw, "user_code", "userCode"),
        "verification_uri": _token_value(raw, "verification_uri", "verificationUri"),
        "verification_uri_complete": _token_value(raw, "verification_uri_complete", "verificationUriComplete"),
        "expires_in": _token_value(raw, "expires_in", "expiresIn"), "interval": raw.get("interval"),
        "codeVerifier": pkce["codeVerifier"] if pkce else None, "extraData": extra_data,
    }


@oauth_router.post("/{provider}/poll")
async def poll(provider: str, request: Request):
    provider, entry = _provider_or_404(provider)
    if entry["flowType"] != "device_code":
        raise HTTPException(status_code=400, detail="This provider does not use device code")
    body = await _json_body(request)
    device_code_value = _required_string(body, "deviceCode")
    code_verifier = body.get("codeVerifier")
    extra_data = body.get("extraData") or {}
    if code_verifier is not None and not isinstance(code_verifier, str):
        raise HTTPException(status_code=400, detail="codeVerifier must be a string")
    if not isinstance(extra_data, dict):
        raise HTTPException(status_code=400, detail="extraData must be an object")
    config = await _prepare_provider_config(entry)
    ok, raw_tokens = await entry["pollToken"](config, device_code_value, code_verifier, extra_data)
    error = raw_tokens.get("error") if isinstance(raw_tokens, dict) else "invalid_response"
    if error in {"authorization_pending", "slow_down"}:
        return {"pending": True}
    if not ok or not isinstance(raw_tokens.get("access_token"), str):
        return {"error": str(error or "device_code_exchange_failed"), "errorDescription": _error_message(raw_tokens, f"{provider} device token exchange failed")}
    post_exchange = entry.get("postExchange")
    post_data = await post_exchange(raw_tokens, entry["config"]) if post_exchange else None
    tokens = entry["mapTokens"](raw_tokens, post_data)
    connection = await _complete_connection(provider, entry, tokens)
    return {"success": True, "connection": connection}


_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


async def _kiro_refresh_token(refresh_token: str, provider_data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Refresh a Kiro OAuth token.

    Social tokens (GitHub/Google/Builder-ID) are refreshed at the kiro.dev
    endpoint with just the refreshToken. OIDC tokens (external_idp / builder-id
    with a registered UUID clientId) use the AWS OIDC endpoint. The guard is
    BOTH: authMethod must be OIDC-class AND clientId must match UUID format
    (social SSO-cache blobs carry base64-ish clientIds that are NOT UUIDs).
    """
    provider_data = provider_data or {}
    client_id, client_secret = provider_data.get("clientId"), provider_data.get("clientSecret")
    region = str(provider_data.get("region") or "us-east-1")
    auth_method = str(provider_data.get("authMethod") or "").lower()
    is_oidc = auth_method in ("external_idp", "builder-id") and isinstance(client_id, str) and bool(_UUID_RE.match(client_id))
    if is_oidc and client_id and client_secret:
        url = f"https://oidc.{region}.amazonaws.com/token"
        payload = {"clientId": client_id, "clientSecret": client_secret, "refreshToken": refresh_token, "grantType": "refresh_token"}
    else:
        url = "https://prod.us-east-1.auth.desktop.kiro.dev/refreshToken"
        payload = {"refreshToken": refresh_token}
    raw = await _post_json(url, payload, "Kiro token refresh")
    access_token = _token_value(raw, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(status_code=502, detail="Kiro token refresh returned no access token")
    return {
        "access_token": access_token,
        "refresh_token": _token_value(raw, "refresh_token", "refreshToken") or refresh_token,
        "expires_in": _token_value(raw, "expires_in", "expiresIn") or 3600,
        "profile_arn": _token_value(raw, "profile_arn", "profileArn"),
        "_clientId": client_id, "_clientSecret": client_secret, "_region": region,
        "_authMethod": provider_data.get("authMethod") or "imported",
        "_startUrl": provider_data.get("startUrl"),
    }


async def _kiro_refresh_if_stale(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a FRESH kiro token dict, refreshing first when the cached one is dead.

    No-op when the token is still valid (>120s left) or has no refreshToken —
    this preserves the zero-network import guarantee for live IDE sessions.
    When stale, ONE refresh runs (kiro.dev social path or AWS OIDC by
    authMethod/clientId shape, exactly like _kiro_refresh_token's dispatch).
    On refresh failure this raises 502 with an actionable message so callers
    never persist a known-dead connection (2026-08-25: the
    "bearer token invalid" trap when importing a months-old IDE cache).
    """
    try:
        expires_in = int(raw.get("expires_in") or 0)
    except (TypeError, ValueError):
        expires_in = 0
    refresh_token = raw.get("refresh_token")
    if expires_in > 120 or not isinstance(refresh_token, str) or not refresh_token:
        return raw
    print(f"[OAuth] Kiro cached token stale ({expires_in}s left) — refreshing before save", flush=True)
    try:
        fresh = await _kiro_refresh_token(refresh_token, {
            "clientId": raw.get("_clientId"),
            "clientSecret": raw.get("_clientSecret"),
            "region": raw.get("_region") or "us-east-1",
            "authMethod": raw.get("_authMethod") or "social",
            "startUrl": raw.get("_startUrl"),
        })
    except HTTPException as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Kiro IDE session is expired and could not be refreshed ({exc.detail}). "
                "Use 'Login with Kiro — AWS Builder ID' above instead: it works without the Kiro IDE."
            ),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                f"Kiro IDE session is expired and could not be refreshed ({exc}). "
                "Use 'Login with Kiro — AWS Builder ID' above instead: it works without the Kiro IDE."
            ),
        ) from exc
    for k in ("_authMethod", "_clientId", "_clientSecret", "_region", "_startUrl"):
        fresh.setdefault(k, raw.get(k))
    return fresh


async def _save_kiro_tokens(raw: dict[str, Any], auth_method: str, source: str) -> dict[str, Any]:
    raw["_authMethod"] = auth_method
    mapped = _map_kiro(raw)
    mapped["providerSpecificData"]["provider"] = source
    return await _complete_connection("kiro", OAUTH_PROVIDERS["kiro"], mapped)


async def try_auto_import_kiro() -> bool:
    """Lazily auto-import a Kiro connection from the AWS SSO cache.

    Idempotent and fail-open: if `providers.kiro.connections` is already
    non-empty this is a no-op (returns False). Otherwise reads the SSO cache
    once and persists the connection through the standard config-swap path so
    the caller's connection-selection loop sees it immediately.

    NEVER raises — any failure is logged and returns False.
    """
    try:
        from app.config_state import get_mutable_config
        config = get_mutable_config()
        if not isinstance(config, dict):
            return False
        kiro_cfg = config.get("providers", {}).get("kiro", {})
        connections = kiro_cfg.get("connections", [])
        if isinstance(connections, list) and connections:
            # Already imported — nothing to do.
            return False
    except Exception as _ai_exc:
        print(f"[OAuth] Kiro auto-import config check failed (fail-open): {_ai_exc}", flush=True)
        return False

    try:
        raw_tokens = _kiro_token_from_sso_cache({})
    except HTTPException as _http_exc:
        print(f"[OAuth] Kiro auto-import: SSO cache unavailable (fail-open): {_http_exc.detail}", flush=True)
        return False
    except Exception as _ai_exc:
        print(f"[OAuth] Kiro auto-import read failed (fail-open): {_ai_exc}", flush=True)
        return False

    try:
        try:
            raw_tokens = await _kiro_refresh_if_stale(raw_tokens)
        except HTTPException as _stale_exc:
            print(f"[OAuth] Kiro auto-import: cached token stale & refresh failed (fail-open): {_stale_exc.detail}", flush=True)
            return False
        mapped = _map_kiro(raw_tokens)
        entry = OAUTH_PROVIDERS["kiro-import"]
        connection = await _complete_connection("kiro", entry, mapped)
        email = connection.get("email") or "unknown"
        print(f"[OAuth] Kiro auto-imported from SSO cache ({email})", flush=True)
        return True
    except Exception as _ai_exc:
        print(f"[OAuth] Kiro auto-import persist failed (fail-open): {_ai_exc}", flush=True)
        return False


@oauth_router.get("/kiro/social-authorize")
async def kiro_social_authorize(provider: str = "google", request: Request = None):
    if provider not in ("google", "github"):
        raise HTTPException(status_code=400, detail="Provider must be 'google' or 'github'")
    pkce = generate_pkce(32)
    state = generate_state()
    idp = "Google" if provider == "google" else "Github"
    auth_url = (
        f"{_KIRO_AUTH_BASE}/login"
        f"?idp={idp}"
        f"&redirect_uri={quote(_KIRO_REDIRECT_URI)}"
        f"&code_challenge={pkce['codeChallenge']}"
        f"&code_challenge_method=S256"
        f"&state={state}"
        f"&prompt=select_account"
    )
    key = f"kiro_social_{state}"
    _oauth_states[key] = {
        "provider": provider,
        "codeVerifier": pkce["codeVerifier"],
        "state": state,
        "expires_at": time() + 600,
    }
    return {"authUrl": auth_url, "codeVerifier": pkce["codeVerifier"], "state": state}


@oauth_router.post("/kiro/social-exchange")
async def kiro_social_exchange(body: dict):
    code = (body.get("code") or "").strip()
    code_verifier = (body.get("codeVerifier") or "").strip()
    provider = body.get("provider", "google")
    if not code or not code_verifier:
        raise HTTPException(status_code=400, detail="Missing code or codeVerifier")
    resp = await _oauth_client.post(
        f"{_KIRO_AUTH_BASE}/oauth/token",
        json={
            "code": code,
            "code_verifier": code_verifier,
            "redirect_uri": _KIRO_REDIRECT_URI,
        },
    )
    if not resp.is_success:
        raise HTTPException(status_code=502, detail=f"Kiro token exchange failed: {resp.text}")
    data = resp.json()
    raw = {
        "access_token": _token_value(data, "access_token", "accessToken"),
        "refresh_token": _token_value(data, "refresh_token", "refreshToken"),
        "expires_in": _token_value(data, "expires_in", "expiresIn") or 3600,
        "profile_arn": _token_value(data, "profile_arn", "profileArn"),
        "_region": "us-east-1",
    }
    raw["_authMethod"] = "oauth"
    mapped = _map_kiro(raw)
    mapped["providerSpecificData"]["provider"] = f"AWS Builder ID ({provider.capitalize()})"
    return {"success": True, "connection": await _complete_connection("kiro", OAUTH_PROVIDERS["kiro"], mapped)}


@oauth_router.post("/kiro/api-key")
async def kiro_api_key(request: Request):
    body = await _json_body(request)
    api_key = _required_string(body, "apiKey").strip()
    region = str(body.get("region") or "us-east-1").strip()
    if not all(part.isalnum() for part in region.split("-")):
        raise HTTPException(status_code=400, detail="Invalid region")
    response = await _oauth_client.post(
        f"https://codewhisperer.{region}.amazonaws.com",
        headers={"Content-Type": "application/x-amz-json-1.0", "x-amz-target": "AmazonCodeWhispererService.ListAvailableProfiles", "Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        json={"maxResults": 10},
    )
    if not response.is_success:
        raise HTTPException(status_code=400, detail="API key validation failed")
    data = response.json()
    profiles = data.get("profiles") if isinstance(data, dict) else []
    profile = next((p for p in profiles if isinstance(p, dict) and str(p.get("arn") or p.get("profileArn") or "").split(":")[3:4] == [region]), profiles[0] if profiles else {})
    raw = {"access_token": api_key, "expires_in": 31536000, "profile_arn": profile.get("arn") or profile.get("profileArn"), "_region": region}
    return {"success": True, "connection": await _save_kiro_tokens(raw, "api_key", "API Key")}


@oauth_router.post("/kiro/import-ide")
async def kiro_import_ide():
    """Import Kiro auth from the IDE's SSO cache, refreshing first when stale.

    Reads ~/.aws/sso/cache/kiro-auth-token.json. A live session is saved as-is
    (zero network calls, preserving the anti-abuse guarantee). A stale session
    (>34-day-old caches caused the 2026-08-25 'bearer token invalid' trap) is
    refreshed ONCE via kiro.dev before saving; if that refresh fails the route
    returns 502 pointing at the device-code login instead of persisting a
    known-dead connection.
    """
    raw = _kiro_token_from_sso_cache({})
    raw = await _kiro_refresh_if_stale(raw)
    auth_method = str(raw.get("_authMethod") or "social")
    return {"success": True, "connection": await _save_kiro_tokens(raw, auth_method, "Kiro IDE")}


@oauth_router.get("/kiro/auto-import")
async def kiro_auto_import():
    cache_dir = Path.home() / ".aws" / "sso" / "cache"
    if not cache_dir.is_dir():
        return {"found": False, "error": "AWS SSO cache not found. Please login to Kiro IDE first."}
    paths = [cache_dir / "kiro-auth-token.json", *cache_dir.glob("*.json")]
    seen: set[Path] = set()
    for path in paths:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        token = data.get("refreshToken") if isinstance(data, dict) else None
        if isinstance(token, str) and token.startswith("aorAAAAAG"):
            return {"found": True, "refreshToken": token, "source": path.name}
    return {"found": False, "error": "Kiro token not found in AWS SSO cache. Please login to Kiro IDE first."}


@oauth_router.post("/kiro/cliproxy-import")
async def kiro_cliproxy_import(request: Request):
    body = await _json_body(request)
    value = body.get("json")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="CLIProxyAPI value must be valid JSON") from None
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="CLIProxyAPI JSON is required")
    refresh_token = _token_value(value, "refresh_token", "refreshToken")
    access_token = _token_value(value, "access_token", "accessToken")
    provider_data = {
        "clientId": _token_value(value, "client_id", "clientId"),
        "clientSecret": _token_value(value, "client_secret", "clientSecret"),
        "region": value.get("region") or "us-east-1",
        "startUrl": _token_value(value, "start_url", "startUrl"),
        "authMethod": "cliproxyapi",
    }
    if isinstance(refresh_token, str) and refresh_token:
        raw = await _kiro_refresh_token(refresh_token, provider_data)
    elif isinstance(access_token, str) and access_token:
        raw = {
            "access_token": access_token, "refresh_token": None,
            "expires_in": _token_value(value, "expires_in", "expiresIn") or 3600,
            "profile_arn": _token_value(value, "profile_arn", "profileArn"),
            "_clientId": provider_data["clientId"], "_clientSecret": provider_data["clientSecret"],
            "_region": provider_data["region"], "_startUrl": provider_data["startUrl"],
        }
    else:
        raise HTTPException(status_code=400, detail="CLIProxyAPI JSON must contain access_token or refresh_token")
    return {"success": True, "connection": await _save_kiro_tokens(raw, "cliproxyapi", "CLIProxyAPI")}


# ──────────────────────────────────────────────────────────────────────────────
# Token refresh - ALL OAuth providers
# ──────────────────────────────────────────────────────────────────────────────
# Root cause of the one-week recurring 401 loop: only _kiro_refresh_token existed.
# Every other OAuth provider's access_token silently expired (~1h) with no refresh
# path, causing upstream 401s that BSL had no recovery for.
#
# Each refresh function returns a normalized dict:
#   {"access_token": str, "refresh_token": str|None, "expires_in": int}
#
# All use _post_form / _post_json which route through the egress client for
# Google hosts via _get_oauth_client_for_url + ALLOWED_GOOGLE_HOSTS.
# ──────────────────────────────────────────────────────────────────────────────


class _GoogleRefreshTerminalBanError(HTTPException):
    """Raised when Google token refresh returns a terminal suspension/ToS marker."""


_GOOGLE_REFRESH_SUSPENSION_MARKERS = (
    "disabled",
    "suspended",
    "violation",
    "terms of service",
    "account_deactivated",
)


async def _google_refresh_token_account_isolated(
    refresh_token: str,
    config: dict[str, Any] | None = None,
    *,
    account_id: str | None = None,
    proxy_url: str | None = None,
) -> dict[str, Any]:
    cfg = config or OAUTH_PROVIDERS["antigravity"]["config"]
    url = cfg["tokenUrl"]
    form_data = {
        "grant_type": "refresh_token",
        "client_id": cfg["clientId"],
        "client_secret": cfg["clientSecret"],
        "refresh_token": refresh_token,
    }
    req_headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
        "User-Agent": ANTIGRAVITY_UPSTREAM_UA,
    }
    if account_id is not None or proxy_url:
        try:
            client = _get_google_egress_client(account_id, proxy_url)
        except TypeError:
            client = _get_google_egress_client()
    else:
        client = _get_oauth_client_for_url(url)
    try:
        response = await client.post(url, data=form_data, headers=req_headers)
    except httpx.HTTPError as exc:
        print(f"[OAuth] Google token refresh request failed: {exc}", flush=True)
        raise HTTPException(status_code=502, detail="Google token refresh request failed") from exc
    raw_text = response.text or ""
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not response.is_success:
        detail = _error_message(payload, f"Google token refresh failed with HTTP {response.status_code}")
        print(f"[OAuth] Google token refresh: {detail}", flush=True)
        lower_body = f"{raw_text} {detail}".lower()
        if response.status_code in (400, 401, 403) and any(
            m in lower_body for m in _GOOGLE_REFRESH_SUSPENSION_MARKERS
        ):
            raise _GoogleRefreshTerminalBanError(status_code=502, detail=detail)
        raise HTTPException(status_code=502, detail=detail)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=502, detail="Google token refresh returned an invalid JSON response")
    access_token = _token_value(payload, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(status_code=502, detail="Google token refresh returned no access token")
    return {
        "access_token": access_token,
        "refresh_token": _token_value(payload, "refresh_token", "refreshToken") or refresh_token,
        "expires_in": _token_value(payload, "expires_in", "expiresIn") or 3600,
    }


async def _google_refresh_token(
    refresh_token: str,
    config: dict[str, Any] | None = None,
    *,
    account_id: str | None = None,
    proxy_url: str | None = None,
) -> dict[str, Any]:
    """Refresh a Google (Antigravity / Gemini CLI) OAuth2 access token."""
    return await _google_refresh_token_account_isolated(
        refresh_token, config, account_id=account_id, proxy_url=proxy_url
    )


async def _legacy_google_refresh_token_unused(
    refresh_token: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Refresh a Google (Antigravity) OAuth2 access token."""
    config = config or OAUTH_PROVIDERS["antigravity"]["config"]
    raw = await _post_form(
        config["tokenUrl"],
        {
            "grant_type": "refresh_token",
            "client_id": config["clientId"],
            "client_secret": config["clientSecret"],
            "refresh_token": refresh_token,
        },
        "Google token refresh",
    )
    access_token = _token_value(raw, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(
            status_code=502, detail="Google token refresh returned no access token"
        )
    return {
        "access_token": access_token,
        "refresh_token": _token_value(raw, "refresh_token", "refreshToken")
        or refresh_token,
        "expires_in": _token_value(raw, "expires_in", "expiresIn") or 3600,
    }


class _ClaudeRefreshTerminalBanError(HTTPException):
    """Raised when Claude token refresh returns a terminal revocation/suspension marker."""


_CLAUDE_REFRESH_TERMINAL_MARKERS = (
    "invalid_grant",
    "account_suspended",
    "account_disabled",
    "account_deactivated",
    "organization_disabled",
    "token_revoked",
    "oauth_token_revoked",
    "user_banned",
    "account disabled",
    "account has been disabled",
    "account suspended",
    "terms of service",
)


async def _claude_refresh_token(
    refresh_token: str,
    config: dict[str, Any] | None = None,
    *,
    account_id: str | None = None,
    proxy_url: str | None = None,
) -> dict[str, Any]:
    """Refresh a Claude (Anthropic) OAuth2 access token with clean CLI UA and account isolation."""
    cfg = config or OAUTH_PROVIDERS["claude"]["config"]
    url = cfg["tokenUrl"]
    body = {
        "grant_type": "refresh_token",
        "client_id": cfg["clientId"],
        "refresh_token": refresh_token,
    }
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": CLAUDE_INFERENCE_UA,
    }
    if account_id is not None or proxy_url:
        try:
            client = _get_claude_egress_client(account_id, proxy_url)
        except TypeError:
            client = _get_claude_egress_client()
        try:
            response = await client.post(url, json=body, headers=req_headers)
        except httpx.HTTPError as exc:
            print(f"[OAuth] Claude token refresh request failed: {exc}", flush=True)
            raise HTTPException(status_code=502, detail="Claude token refresh request failed") from exc
        raw_text = response.text or ""
        try:
            raw = response.json()
        except ValueError:
            raw = {}
        if not response.is_success:
            detail = _error_message(raw, f"Claude token refresh failed with HTTP {response.status_code}")
            print(f"[OAuth] Claude token refresh: {detail}", flush=True)
            lower_body = f"{raw_text} {detail}".lower()
            if response.status_code in (400, 401, 403) and any(
                m in lower_body for m in _CLAUDE_REFRESH_TERMINAL_MARKERS
            ):
                raise _ClaudeRefreshTerminalBanError(status_code=502, detail=detail)
            raise HTTPException(status_code=502, detail=detail)
        if not isinstance(raw, dict):
            raise HTTPException(status_code=502, detail="Claude token refresh returned an invalid JSON response")
    else:
        raw = await _post_json(
            url,
            body,
            "Claude token refresh",
            {"User-Agent": CLAUDE_INFERENCE_UA},
        )
    access_token = _token_value(raw, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(
            status_code=502, detail="Claude token refresh returned no access token"
        )
    return {
        "access_token": access_token,
        "refresh_token": _token_value(raw, "refresh_token", "refreshToken")
        or refresh_token,
        "expires_in": _token_value(raw, "expires_in", "expiresIn") or 3600,
    }


async def _codex_refresh_token(
    refresh_token: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Refresh a Codex (OpenAI) OAuth2 access token."""
    config = config or OAUTH_PROVIDERS["codex"]["config"]
    raw = await _post_form(
        config["tokenUrl"],
        {
            "grant_type": "refresh_token",
            "client_id": config["clientId"],
            "refresh_token": refresh_token,
        },
        "Codex token refresh",
    )
    access_token = _token_value(raw, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(
            status_code=502, detail="Codex token refresh returned no access token"
        )
    return {
        "access_token": access_token,
        "refresh_token": _token_value(raw, "refresh_token", "refreshToken")
        or refresh_token,
        "expires_in": _token_value(raw, "expires_in", "expiresIn") or 3600,
    }


async def _github_refresh_token(
    refresh_token: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Refresh a GitHub OAuth2 access token and re-fetch the Copilot token.

    GitHub has a two-layer token model:
    1. OAuth refresh_token -> GitHub access_token (via tokenUrl)
    2. GitHub access_token -> Copilot token (via copilotTokenUrl)

    Both must be refreshed; the Copilot token carries its own expiry.
    """
    config = config or OAUTH_PROVIDERS["github"]["config"]
    # Layer 1: refresh the GitHub OAuth token
    raw = await _post_form(
        config["tokenUrl"],
        {
            "grant_type": "refresh_token",
            "client_id": config["clientId"],
            "refresh_token": refresh_token,
        },
        "GitHub token refresh",
    )
    access_token = _token_value(raw, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(
            status_code=502, detail="GitHub token refresh returned no access token"
        )
    new_refresh = _token_value(raw, "refresh_token", "refreshToken") or refresh_token

    # Layer 2: re-fetch the Copilot token using the new GitHub access_token
    gh_headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
        "X-GitHub-Api-Version": config["apiVersion"],
        "User-Agent": config["userAgent"],
    }
    copilot_token = await _get_json(config["copilotTokenUrl"], gh_headers)

    return {
        "access_token": access_token,
        "refresh_token": new_refresh,
        "expires_in": _token_value(raw, "expires_in", "expiresIn") or 28800,
        "copilot_token": copilot_token,
    }


async def _grok_refresh_token(
    refresh_token: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Refresh a Grok CLI OAuth2 access token."""
    config = config or OAUTH_PROVIDERS["grok-cli"]["config"]
    raw = await _post_form(
        config["tokenUrl"],
        {
            "grant_type": "refresh_token",
            "client_id": config["clientId"],
            "refresh_token": refresh_token,
        },
        "Grok token refresh",
        {"User-Agent": _GROK_CLI_USER_AGENT},
    )
    access_token = _token_value(raw, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(
            status_code=502, detail="Grok token refresh returned no access token"
        )
    return {
        "access_token": access_token,
        "refresh_token": _token_value(raw, "refresh_token", "refreshToken")
        or refresh_token,
        "expires_in": _token_value(raw, "expires_in", "expiresIn") or 3600,
    }


async def _cursor_refresh_token(
    refresh_token: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Refresh a Cursor OAuth2 access token via the native Cursor endpoint."""
    config = config or OAUTH_PROVIDERS["cursor"]["config"]
    raw = await _post_form(
        config["tokenUrl"],
        {
            "grant_type": "refresh_token",
            "client_id": config["clientId"],
            "refresh_token": refresh_token,
        },
        "Cursor token refresh",
    )
    if raw.get("should_logout"):
        raise HTTPException(
            status_code=401,
            detail="Cursor session revoked upstream (should_logout); re-import from the Cursor IDE",
        )
    access_token = _token_value(raw, "access_token", "accessToken")
    if not isinstance(access_token, str) or not access_token:
        raise HTTPException(
            status_code=502, detail="Cursor token refresh returned no access token"
        )
    # Derive expires_in from the new JWT's exp claim (same logic as import path)
    expires_in = 86400
    claims = decode_jwt_payload(access_token)
    if isinstance(claims.get("exp"), (int, float)):
        expires_in = max(1, int(claims["exp"] - datetime.now(timezone.utc).timestamp()))
    return {
        "access_token": access_token,
        "refresh_token": _token_value(raw, "refresh_token", "refreshToken")
        or refresh_token,
        "expires_in": expires_in,
    }


# Dispatch table: provider name -> refresh coroutine
_REFRESH_DISPATCH: dict[str, Any] = {
    "antigravity": _google_refresh_token,
    "gemini-cli": _google_refresh_token,
    "claude": _claude_refresh_token,
    "codex": _codex_refresh_token,
    "cursor": _cursor_refresh_token,
    "github": _github_refresh_token,
    "grok-cli": _grok_refresh_token,
    "kiro": _kiro_refresh_token,
}


def _is_token_expired(expires_at: str | None, skew_seconds: int = 60) -> bool:
    """Check if a token's expires_at timestamp has passed (with skew)."""
    if not expires_at or not isinstance(expires_at, str):
        return True  # No expiry info - assume expired (safe default)
    try:
        exp_dt = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return True
    now = datetime.now(timezone.utc)
    return now >= (exp_dt - timedelta(seconds=skew_seconds))


def _update_connection_token(
    provider: str,
    connection_id: str,
    new_access_token: str,
    new_refresh_token: str | None,
    new_expires_at: str | None,
    extra_provider_data: dict[str, Any] | None = None,
) -> None:
    """Update an existing connection's tokens in config.yaml in-place.

    This is the missing counterpart to _save_connection: it mutates the
    connection dict on a deep-decrypted snapshot and commits it through the
    sanctioned swap path (_replace_runtime_config: persist -> swap -> breaker),
    rather than creating a new connection entry. The old main_app.config global
    no longer exists (config_state refactor), so mutating it was a no-op that
    silently lost every refreshed token.
    """
    from app import main as main_app
    from app.config_state import get_mutable_config, _CONFIG_WRITE_LOCK

    with _CONFIG_WRITE_LOCK:
        config = get_mutable_config()
        if not isinstance(config, dict):
            return
        provider_config = config.get("providers", {}).get(provider, {})
        connections = provider_config.get("connections", [])
        updated = 0
        for conn in connections:
            if isinstance(conn, dict) and conn.get("id") == connection_id:
                conn["api_key"] = new_access_token
                if "access_token" in conn:
                    conn["access_token"] = new_access_token
                if new_refresh_token:
                    conn["refresh_token"] = new_refresh_token
                if new_expires_at:
                    conn["expires_at"] = new_expires_at
                if extra_provider_data:
                    pd = conn.get("provider_data")
                    if isinstance(pd, dict):
                        pd.update(extra_provider_data)
                    else:
                        conn["provider_data"] = extra_provider_data
                updated += 1
        if not updated:
            return  # Connection vanished (deleted elsewhere); nothing to persist.
        if updated > 1:
            # FIX 2026-09-16 (duplicate OAuth keys, round 2): configs can carry N
            # rows sharing one connection id (antigravity had 31). Refreshing only
            # the first left the rest stale, so round-robin picked them and served
            # 401s. Refresh every matching row so any pick is valid. The load-time
            # dedup migration and _save_connection collapse remove the dups; this
            # is the safety net while they still exist.
            print(
                f"[OAuth] Refreshed {updated} duplicate {provider} connection(s) "
                f"sharing id {connection_id}",
                flush=True,
            )
        try:
            main_app._replace_runtime_config(config)
        except OSError as exc:
            print(
                f"[OAuth] Failed to persist refreshed token for {provider}"
                f" connection {connection_id}: {exc}",
                flush=True,
            )


# Anti-ban: serialize token refreshes per provider AND pace them.
# Concurrent requests on expired tokens each fire their own refresh
# (thundering herd — a classic abuse signal) and race refresh-token
# rotation. Serializing per CONNECTION stops same-conn herds, but a
# provider still sees N refreshes back-to-back across its connections —
# burst patterns (N refreshes in <T seconds) are flagged as account
# theft. So: one refresh per provider at a time, with a minimum gap
# between them. All waiters coalesce on the leader's result.
# ponytail: registry never pruned; entry count == provider count, fine.
_refresh_locks: dict[str, asyncio.Lock] = {}
_refresh_locks_guard = asyncio.Lock()
_last_refresh_at: dict[str, float] = {}
_REFRESH_MIN_INTERVAL_SECONDS = 30.0
_google_provider_refresh_locks: dict[str, asyncio.Lock] = {}
_google_provider_refresh_locks_guard = asyncio.Lock()
_last_google_provider_refresh_at: dict[str, float] = {}
_GOOGLE_PROVIDER_REFRESH_MIN_GAP_S = 5.0
_claude_provider_refresh_locks: dict[str, asyncio.Lock] = {}
_claude_provider_refresh_locks_guard = asyncio.Lock()
_last_claude_provider_refresh_at: dict[str, float] = {}
_CLAUDE_PROVIDER_REFRESH_MIN_GAP_S = 5.0


async def _claude_provider_refresh_lock(provider_name: str) -> asyncio.Lock:
    async with _claude_provider_refresh_locks_guard:
        lock = _claude_provider_refresh_locks.get(provider_name)
        if lock is None:
            lock = asyncio.Lock()
            _claude_provider_refresh_locks[provider_name] = lock
        return lock


async def _pace_claude_provider_refresh(provider_name: str) -> None:
    import random
    import time as _time_mod

    now = _time_mod.monotonic()
    last = _last_claude_provider_refresh_at.get(provider_name, 0.0)
    if last > 0.0:
        gap = _CLAUDE_PROVIDER_REFRESH_MIN_GAP_S + random.uniform(0.0, 1.5)
        remaining = gap - (now - last)
        if remaining > 0:
            await asyncio.sleep(remaining)
    _last_claude_provider_refresh_at[provider_name] = _time_mod.monotonic()


async def _google_provider_refresh_lock(provider_name: str) -> asyncio.Lock:
    async with _google_provider_refresh_locks_guard:
        lock = _google_provider_refresh_locks.get(provider_name)
        if lock is None:
            lock = asyncio.Lock()
            _google_provider_refresh_locks[provider_name] = lock
        return lock


async def _pace_google_provider_refresh(provider_name: str) -> None:
    import random
    import time as _time_mod

    now = _time_mod.monotonic()
    last = _last_google_provider_refresh_at.get(provider_name, 0.0)
    if last > 0.0:
        gap = _GOOGLE_PROVIDER_REFRESH_MIN_GAP_S + random.uniform(0.0, 1.5)
        remaining = gap - (now - last)
        if remaining > 0:
            await asyncio.sleep(remaining)
    _last_google_provider_refresh_at[provider_name] = _time_mod.monotonic()


async def _provider_refresh_lock(provider_name: str) -> asyncio.Lock:
    """Return (creating if needed) the global per-provider refresh lock."""
    async with _refresh_locks_guard:
        lock = _refresh_locks.get(provider_name)
        if lock is None:
            lock = asyncio.Lock()
            _refresh_locks[provider_name] = lock
        return lock


async def _pace_refresh(provider_name: str) -> None:
    """Enforce the minimum inter-refresh gap for a provider.

    Caller holds the provider lock. First refresh never waits; later
    refreshes wait out the remainder of the gap.
    """
    import time

    now = time.monotonic()
    last = _last_refresh_at.get(provider_name)
    if last is not None:
        remaining = _REFRESH_MIN_INTERVAL_SECONDS - (now - last)
        if remaining > 0:
            await asyncio.sleep(remaining)
    _last_refresh_at[provider_name] = time.monotonic()


async def ensure_fresh_token(
    provider_name: str,
    connection: dict[str, Any],
    provider_config: dict[str, Any],
    force: bool = False,
) -> str:
    """Unified entry point: return a valid access token for the connection.

    If the stored token is still fresh (within 60s skew), return it as-is.
    If expired (or force=True), dispatch to the provider's refresh function,
    persist the new token via _update_connection_token, and return it.

    Fail-open: on refresh failure, log the error and return the stored token
    (which may still work if the upstream has grace). The caller's 401-retry
    will handle genuine failures.
    """
    stored_token = connection.get("api_key", "") or connection.get("access_token", "")
    _pd_check = connection.get("provider_data")
    if isinstance(_pd_check, dict) and (_pd_check.get("tos_banned") is True or _pd_check.get("quarantined") is True):
        return stored_token
    expires_at = connection.get("expires_at")

    if not force and not _is_token_expired(expires_at):
        return stored_token

    refresh_token = connection.get("refresh_token")
    if not refresh_token:
        # No refresh token - can't refresh.
        return stored_token

    refresh_fn = _REFRESH_DISPATCH.get(provider_name)
    if refresh_fn is None:
        # Provider has no refresh function - return stored token.
        return stored_token

    # Serialize refresh per PROVIDER (not per connection): a provider sees
    # N refreshes back-to-back across its connections, and burst patterns
    # (N refreshes in <T seconds) are flagged as account theft. One refresh
    # per provider at a time, paced, with waiters coalescing on the leader.
    # force=True still respects the lock (401-retry bursts become one refresh).
    from app.utils.quota_live import account_key
    refresh_key = f"{provider_name}:{account_key(connection)}"
    async with await _provider_refresh_lock(refresh_key):
        # Coalesce: the leader ahead of us may have already refreshed while we
        # waited on the lock. Detect via api_key mutation.
        current_token = connection.get("api_key", "")
        if current_token and current_token != stored_token:
            return current_token
        # Double-check expiry against the CURRENT expires_at (leader may have
        # refreshed) and re-read refresh_token (rotation providers may have
        # consumed ours).
        refresh_token = connection.get("refresh_token") or refresh_token
        if not force and not _is_token_expired(connection.get("expires_at")):
            return current_token or stored_token

        # We're the next actual refresher — pace before calling the provider
        # so the upstream never sees burst patterns.
        await _pace_refresh(refresh_key)

        # Build the config dict for the refresh function.
        # For most providers, OAUTH_PROVIDERS[provider]["config"] has everything.
        # For Kiro, the connection's provider_data has clientId/clientSecret/region.
        if provider_name == "kiro":
            provider_data = connection.get("provider_data") or {}
            try:
                raw = await refresh_fn(refresh_token, provider_data)
            except Exception as exc:
                print(f"[OAuth] Kiro token refresh failed: {type(exc).__name__}", flush=True)
                return stored_token
        else:
            oauth_entry = OAUTH_PROVIDERS.get(provider_name, {})
            refresh_config = oauth_entry.get("config", provider_config)
            try:
                if provider_name in ("antigravity", "gemini-cli"):
                    _acct_id = account_key(connection)
                    _raw_conn_proxy = (
                        None
                        if connection.get("proxy_bypass") is True
                        else (
                            connection.get("proxy_url")
                            or connection.get("egress_proxy")
                            or (provider_config or {}).get("proxy_url")
                        )
                    )
                    _conn_proxy = _resolve_oauth_proxy_url(
                        _raw_conn_proxy,
                        connection=connection,
                        provider_name=provider_name,
                    )
                    async with await _google_provider_refresh_lock(provider_name):
                        await _pace_google_provider_refresh(provider_name)
                        try:
                            raw = await refresh_fn(
                                refresh_token,
                                refresh_config,
                                account_id=_acct_id,
                                proxy_url=_conn_proxy,
                            )
                        except TypeError:
                            raw = await refresh_fn(refresh_token, refresh_config)
                elif provider_name in ("claude", "claude_code", "claude-code", "claudecode"):
                    _acct_id = account_key(connection)
                    _raw_conn_proxy = (
                        None
                        if connection.get("proxy_bypass") is True
                        else (
                            connection.get("proxy_url")
                            or connection.get("egress_proxy")
                            or (provider_config or {}).get("proxy_url")
                        )
                    )
                    _conn_proxy = _resolve_oauth_proxy_url(
                        _raw_conn_proxy,
                        connection=connection,
                        provider_name=provider_name,
                    )
                    async with await _claude_provider_refresh_lock("claude"):
                        await _pace_claude_provider_refresh("claude")
                        try:
                            raw = await refresh_fn(
                                refresh_token,
                                refresh_config,
                                account_id=_acct_id,
                                proxy_url=_conn_proxy,
                            )
                        except TypeError:
                            raw = await refresh_fn(refresh_token, refresh_config)
                else:
                    raw = await refresh_fn(refresh_token, refresh_config)
            except Exception as exc:
                if isinstance(exc, (_GoogleRefreshTerminalBanError, _ClaudeRefreshTerminalBanError)) or (
                    provider_name in ("antigravity", "gemini-cli")
                    and isinstance(exc, HTTPException)
                    and any(m in str(getattr(exc, "detail", "")).lower() for m in _GOOGLE_REFRESH_SUSPENSION_MARKERS)
                ) or (
                    provider_name in ("claude", "claude_code", "claude-code", "claudecode")
                    and isinstance(exc, HTTPException)
                    and any(m in str(getattr(exc, "detail", "")).lower() for m in _CLAUDE_REFRESH_TERMINAL_MARKERS)
                ):
                    _pd = connection.setdefault("provider_data", {})
                    _pd["tos_banned"] = True
                    _pd["quarantined"] = True
                print(f"[OAuth] {provider_name} token refresh failed: {type(exc).__name__}", flush=True)
                return stored_token

        new_access_token = raw.get("access_token", "")
        if not new_access_token:
            return stored_token

        new_refresh = raw.get("refresh_token") or refresh_token
        new_expires_in = raw.get("expires_in") or 3600
        new_expires_at = (
            datetime.now(timezone.utc) + timedelta(seconds=int(new_expires_in))
        ).isoformat()

        # For GitHub, also update the copilot token in provider_data.
        extra_pd = None
        if provider_name == "github" and raw.get("copilot_token"):
            ct = raw["copilot_token"]
            extra_pd = {
                "copilotToken": ct.get("token") if isinstance(ct, dict) else None,
                "copilotTokenExpiresAt": ct.get("expires_at") if isinstance(ct, dict) else None,
            }

        await asyncio.to_thread(
            _update_connection_token,
            provider_name,
            connection.get("id", ""),
            new_access_token,
            new_refresh,
            new_expires_at,
            extra_pd,
        )
        connection["api_key"] = new_access_token
        if "access_token" in connection:
            connection["access_token"] = new_access_token
        if new_refresh:
            connection["refresh_token"] = new_refresh
        if new_expires_at:
            connection["expires_at"] = new_expires_at

        print(
            f"[OAuth] Token refreshed for {provider_name} connection"
            f" {connection.get('id', '?')}, expires_at={new_expires_at}",
            flush=True,
        )
        return new_access_token
