"""Admin authentication routes (Phase 3 Step 3.1 extraction)."""
from __future__ import annotations

import sys

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.middleware import (
    _ADMIN_SESSION_TTL,
    _create_admin_session,
    _invalidate_admin_session,
    _is_admin_auth_enabled,
    _is_valid_admin_session,
    _validate_admin_password,
)

auth_router = APIRouter()


def _hook(name: str, fallback):
    main_mod = sys.modules.get("app.main")
    if main_mod is not None and hasattr(main_mod, name):
        return getattr(main_mod, name)
    return fallback


@auth_router.post("/api/auth/login")
async def auth_login(request: Request):
    """Validate password and create admin session."""
    try:
        body = await request.json()
        password = body.get("password", "")
    except Exception:
        return JSONResponse({"error": "Invalid request body"}, status_code=400)

    if not _hook("_is_admin_auth_enabled", _is_admin_auth_enabled)():
        # Protection not enabled — consider authenticated
        return JSONResponse({"authenticated": True, "auth_required": False})

    if not _hook("_validate_admin_password", _validate_admin_password)(password):
        return JSONResponse({"error": "Invalid password"}, status_code=401)

    token = _hook("_create_admin_session", _create_admin_session)()
    response = JSONResponse({"authenticated": True, "auth_required": True})
    response.set_cookie(
        "bsl_admin_session",
        token,
        httponly=True,
        samesite="lax",
        max_age=_hook("_ADMIN_SESSION_TTL", _ADMIN_SESSION_TTL),
        path="/",
    )
    return response


@auth_router.post("/api/auth/logout")
async def auth_logout(request: Request):
    """Invalidate admin session and clear cookie."""
    session_token = request.cookies.get("bsl_admin_session")
    if session_token:
        _hook("_invalidate_admin_session", _invalidate_admin_session)(session_token)
    response = JSONResponse({"authenticated": False})
    response.delete_cookie("bsl_admin_session", path="/")
    return response


@auth_router.get("/api/auth/status")
async def auth_status(request: Request):
    """Check if admin auth is required and if current session is valid."""
    if not _hook("_is_admin_auth_enabled", _is_admin_auth_enabled)():
        return JSONResponse({"auth_required": False, "authenticated": True})
    session_token = request.cookies.get("bsl_admin_session")
    authenticated = _hook("_is_valid_admin_session", _is_valid_admin_session)(session_token)
    return JSONResponse({"auth_required": True, "authenticated": authenticated})
