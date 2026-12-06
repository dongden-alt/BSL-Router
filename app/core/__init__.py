"""Core runtime infrastructure for BSL Router (Phase 3 Strangler-Fig extraction).

Note: avoid re-exporting a variable with the exact name of a submodule
(``loop_watchdog``) at package level so ``import app.core.loop_watchdog as mod``
always resolves to the module rather than the singleton instance.
"""
from app.core.loop_watchdog import (
    DisconnectTelemetry,
    EventLoopWatchdog,
    disconnect_telemetry,
    loop_watchdog as event_loop_watchdog,
    record_disconnect,
)
from app.core.middleware import (
    AdminAuthASGIMiddleware,
    _ADMIN_SESSION_TTL,
    _PUBLIC_PATHS,
    _PUBLIC_PREFIXES,
    _admin_sessions,
    _create_admin_session,
    _invalidate_admin_session,
    _is_admin_auth_enabled,
    _is_public_path,
    _is_valid_admin_session,
    _should_set_loopback_close,
    _validate_admin_password,
    _with_loopback_close_header,
    admin_auth_middleware,
)

__all__ = [
    "AdminAuthASGIMiddleware",
    "DisconnectTelemetry",
    "EventLoopWatchdog",
    "_ADMIN_SESSION_TTL",
    "_PUBLIC_PATHS",
    "_PUBLIC_PREFIXES",
    "_admin_sessions",
    "_create_admin_session",
    "_invalidate_admin_session",
    "_is_admin_auth_enabled",
    "_is_public_path",
    "_is_valid_admin_session",
    "_should_set_loopback_close",
    "_validate_admin_password",
    "_with_loopback_close_header",
    "admin_auth_middleware",
    "disconnect_telemetry",
    "event_loop_watchdog",
    "record_disconnect",
]
