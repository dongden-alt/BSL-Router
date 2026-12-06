"""Pure ASGI admin-auth + loopback ``Connection: close`` middleware (Phase 3).

Extracted from ``app/main.py`` under the Strangler-Fig decomposition plan.
Every public helper and session container is re-exported in ``app.main``, and
runtime hook lookups check ``app.main`` first so existing test monkeypatches
(e.g. ``monkeypatch.setattr(main, "_is_admin_auth_enabled", ...)``) remain
100% transparent.
"""
from __future__ import annotations

import secrets as _secrets
import sys
import time
from typing import Dict, Optional

from fastapi import Request
from fastapi.responses import JSONResponse, Response

from app.config_state import get_config as cs_get_config

# ── Admin Auth (Session Store) ───────────────────────────────────────────────
# In-memory session store: token -> {"created": float, "expires": float}
# Service restart clears all sessions, forcing re-authentication.
_admin_sessions: Dict[str, dict] = {}
_ADMIN_SESSION_TTL = 86400  # 24 hours


def _hook(name: str, fallback):
    """Resolve hook via ``app.main`` when loaded so test monkeypatches apply."""
    main_mod = sys.modules.get("app.main")
    if main_mod is not None and hasattr(main_mod, name):
        return getattr(main_mod, name)
    return fallback


def _get_config():
    fn = _hook("cs_get_config", cs_get_config)
    return fn()


def _is_admin_auth_enabled() -> bool:
    """Check if password protection is enabled."""
    config = _get_config()
    admin_cfg = config.get("admin", {}) if isinstance(config, dict) else {}
    return bool(admin_cfg.get("password_enabled", False))


def _validate_admin_password(password: str) -> bool:
    """Validate admin password against config using constant-time comparison."""
    if not isinstance(password, str):
        return False
    config = _get_config()
    admin_cfg = config.get("admin", {}) if isinstance(config, dict) else {}
    expected = admin_cfg.get("password", "123456")
    if expected is None:
        return False
    # P2-3 FIX: YAML may parse a numeric password as int/float; encode as UTF-8
    # bytes so non-ASCII password attempts never crash compare_digest with TypeError.
    if not isinstance(expected, str):
        expected = str(expected)
    return _secrets.compare_digest(password.encode("utf-8"), expected.encode("utf-8"))


def _create_admin_session() -> str:
    """Create a new admin session token."""
    token = _secrets.token_urlsafe(32)
    now = time.time()
    if len(_admin_sessions) > 64:
        expired = [k for k, v in list(_admin_sessions.items()) if now > v.get("expires", 0)]
        for k in expired:
            _admin_sessions.pop(k, None)
    _admin_sessions[token] = {
        "created": now,
        "expires": now + _ADMIN_SESSION_TTL,
    }
    return token


def _is_valid_admin_session(token: Optional[str]) -> bool:
    """Check if a session token is valid and not expired."""
    if not token:
        return False
    session = _admin_sessions.get(token)
    if not session:
        return False
    if time.time() > session["expires"]:
        del _admin_sessions[token]
        return False
    return True


def _invalidate_admin_session(token: str) -> None:
    """Remove a session token from the store."""
    _admin_sessions.pop(token, None)


# Paths that ALWAYS bypass admin auth:
#  - /health, /favicon.ico: infrastructure
#  - /admin: static files (HTML/CSS/JS must load to render login overlay)
#  - /v1/, /anthropic/, /gemini/, /v1internal:: proxy traffic (protected by API key)
#  - /api/auth/: login/logout/status must be reachable without session
_PUBLIC_PATHS = {
    "/health",
    "/favicon.ico",
    "/callback",
    "/GetAvailableModels",
    "/api/antifreeze/status",
    "/api/system/handover-exit",
    "/api/studio-bridge/handover-exit",
}
_PUBLIC_PREFIXES = (
    "/admin",
    "/v1/",
    "/v1beta/",
    "/v1alpha/",
    "/anthropic/",
    "/gemini/",
    "/v1internal:",
    "/v1internal/",
    "/api/auth/",
)


def _is_public_path(path: str) -> bool:
    if path in _PUBLIC_PATHS:
        return True
    for prefix in _PUBLIC_PREFIXES:
        if path.startswith(prefix):
            return True
    return False


def _should_set_loopback_close(path: str, client_host: str) -> bool:
    is_loopback = client_host in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1", "testclient")
    return bool(
        path.startswith("/v1internal")
        or path == "/GetAvailableModels"
        or (
            is_loopback
            and (
                path.startswith("/v1/")
                or path.startswith("/v1beta/")
                or path.startswith("/v1alpha/")
                or path.startswith("/anthropic/")
                or path.startswith("/gemini/")
                or path.startswith("/api/system/")
                or path.startswith("/api/version/")
                or path.startswith("/api/studio-bridge/")
                or path == "/health"
            )
        )
    )


def _with_loopback_close_header(request: Request, response: Response) -> Response:
    """Prevent Go/Node/Python loopback clients (e.g. Antigravity/Blacksand/Studio
    language_server_windows_x64.exe) from pooling idle HTTP/1.1 Keep-Alive sockets
    across router PID restarts, which otherwise trigger WSAECONNRESET (WinError 10054)
    or premature EOF on the next POST request."""
    try:
        path = request.url.path or ""
        client_host = (request.client.host if request.client else "") or ""
        if _hook("_should_set_loopback_close", _should_set_loopback_close)(path, client_host):
            response.headers["Connection"] = "close"
    except Exception:
        pass
    return response


async def admin_auth_middleware(request: Request, call_next):
    """Gate management API routes behind password auth when enabled.

    Kept as a direct-callable helper for existing unit tests; the live ASGI
    middleware stack uses :class:`AdminAuthASGIMiddleware` below to avoid
    Starlette BaseHTTPMiddleware stream buffering and disconnect crashes.
    """
    is_enabled = _hook("_is_admin_auth_enabled", _is_admin_auth_enabled)
    is_public = _hook("_is_public_path", _is_public_path)
    is_valid = _hook("_is_valid_admin_session", _is_valid_admin_session)

    if not is_enabled():
        return _with_loopback_close_header(request, await call_next(request))

    path = request.url.path
    if is_public(path):
        return _with_loopback_close_header(request, await call_next(request))

    # Gate management API routes
    if path.startswith("/api/"):
        session_token = request.cookies.get("bsl_admin_session")
        if is_valid(session_token):
            return _with_loopback_close_header(request, await call_next(request))
        return JSONResponse(
            {"error": "Unauthorized", "auth_required": True},
            status_code=401,
        )

    return _with_loopback_close_header(request, await call_next(request))


class AdminAuthASGIMiddleware:
    """Pure ASGI admin-auth + loopback ``Connection: close`` middleware.

    Eliminates Starlette BaseHTTPMiddleware per-request task groups and stream
    buffering (which caused ``RuntimeError: No response returned.`` crashes on
    client disconnects during long SSE streams).
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        is_enabled = _hook("_is_admin_auth_enabled", _is_admin_auth_enabled)
        is_public = _hook("_is_public_path", _is_public_path)
        is_valid = _hook("_is_valid_admin_session", _is_valid_admin_session)
        should_close = _hook("_should_set_loopback_close", _should_set_loopback_close)

        path = scope.get("path") or ""
        if is_enabled() and not is_public(path) and path.startswith("/api/"):
            session_token = Request(scope).cookies.get("bsl_admin_session")
            if not is_valid(session_token):
                resp = JSONResponse(
                    {"error": "Unauthorized", "auth_required": True},
                    status_code=401,
                )
                await resp(scope, receive, send)
                return

        client = scope.get("client")
        client_host = (client[0] if client else "") or ""
        if should_close(path, client_host):
            async def _send_with_close(message):
                if message.get("type") == "http.response.start":
                    headers = [
                        (k, v) for k, v in message.get("headers", [])
                        if k.lower() != b"connection"
                    ]
                    headers.append((b"connection", b"close"))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, _send_with_close)
            return

        await self.app(scope, receive, send)
