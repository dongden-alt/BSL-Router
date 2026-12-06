"""Shared httpx AsyncClient pool governance, TCP keepalive hardening, and proxy routing (Phase 3 Step 3.4).

Extracted from ``app/main.py`` with full monkeypatch compatibility via late
attribute resolution against ``app.main``.

Connection-reset hardening (Phase 3.4):
- Env-tunable ``httpx.Limits`` (``BSL_HTTP_MAX_CONNECTIONS``,
  ``BSL_HTTP_MAX_KEEPALIVE``, ``BSL_HTTP_KEEPALIVE_EXPIRY_S``) with proactive
  30s idle-socket eviction and transport-level connect retries.
- Conservative TCP keepalive socket options (``SO_KEEPALIVE``, ``TCP_KEEPIDLE``,
  ``TCP_KEEPINTVL``, ``TCP_KEEPCNT``) to detect dead upstream peers early.
- ``get_http_pool_stats()`` exposes live pool sizing and client-cache counts for
  ``/api/system/diagnostics``.
"""
from __future__ import annotations

import json
import math
import os
import socket as _socket
import sys
import time
from typing import Any, Dict, Optional

import httpx

from app.config_state import get_config as cs_get_config
from app.utils.google_cloudcode_egress import build_google_egress_client


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


def _env_int(name: str, default: int, minimum: int) -> int:
    try:
        return max(minimum, int(os.environ.get(name, str(default))))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float, minimum: float) -> float:
    try:
        val = float(os.environ.get(name, str(default)))
        if not math.isfinite(val):
            return default
        return max(minimum, val)
    except (TypeError, ValueError):
        return default


# ── Antigravity / Google Cloud Code Egress Clients ────────────────────────────

_ANTIGRAVITY_EGRESS_CLIENT: Optional[httpx.AsyncClient] = None
_ROUTER_ANTIGRAVITY_EGRESS_CLIENT: Optional[httpx.AsyncClient] = None
_ROUTER_ANTIGRAVITY_ACCOUNT_CLIENTS: Dict[str, httpx.AsyncClient] = {}
_ANTIGRAVITY_ACCOUNT_PROJECTS: Dict[str, str] = {}
google_egress_client: Optional[httpx.AsyncClient] = None
_BG_CLOSE_TASKS: set = set()


def _close_evicted_client(client: Optional[httpx.AsyncClient]) -> None:
    """Best-effort async close for evicted httpx.AsyncClient pool entries."""
    if client is None or getattr(client, "is_closed", False):
        return
    aclose_fn = getattr(client, "aclose", None)
    if not callable(aclose_fn):
        return
    try:
        import asyncio
        loop = asyncio.get_running_loop()
        coro = aclose_fn()
        if asyncio.iscoroutine(coro):
            task = loop.create_task(coro)
            _BG_CLOSE_TASKS.add(task)
            task.add_done_callback(_BG_CLOSE_TASKS.discard)
    except Exception:
        pass


def _get_antigravity_egress_client() -> httpx.AsyncClient:
    """Return the hosts-file-bypassing httpx client for native Google fallback."""
    override = _hook("google_egress_client", google_egress_client)
    if override is not None:
        return override
    global _ANTIGRAVITY_EGRESS_CLIENT
    m = _main_mod()
    current = getattr(m, "_ANTIGRAVITY_EGRESS_CLIENT", _ANTIGRAVITY_EGRESS_CLIENT) if m is not None else _ANTIGRAVITY_EGRESS_CLIENT
    if current is None or getattr(current, "is_closed", False):
        builder = _hook("build_google_egress_client", build_google_egress_client)
        current = builder()
        _ANTIGRAVITY_EGRESS_CLIENT = current
        if m is not None:
            setattr(m, "_ANTIGRAVITY_EGRESS_CLIENT", current)
    return current


def _reset_antigravity_egress_client() -> None:
    """Clear ONLY the cached native Google egress client in both http_pool and app.main.

    Preserves isolation of ``_ROUTER_ANTIGRAVITY_EGRESS_CLIENT`` so native transport
    failures never disrupt router-model egress pools.
    """
    global _ANTIGRAVITY_EGRESS_CLIENT
    _ANTIGRAVITY_EGRESS_CLIENT = None
    m = _main_mod()
    if m is not None and hasattr(m, "_ANTIGRAVITY_EGRESS_CLIENT"):
        setattr(m, "_ANTIGRAVITY_EGRESS_CLIENT", None)


def _reset_all_antigravity_egress_clients() -> None:
    """Clear both native and router Google egress singleton clients (shutdown / teardown only)."""
    global _ANTIGRAVITY_EGRESS_CLIENT, _ROUTER_ANTIGRAVITY_EGRESS_CLIENT
    _ANTIGRAVITY_EGRESS_CLIENT = None
    _ROUTER_ANTIGRAVITY_EGRESS_CLIENT = None
    m = _main_mod()
    if m is not None:
        if hasattr(m, "_ANTIGRAVITY_EGRESS_CLIENT"):
            setattr(m, "_ANTIGRAVITY_EGRESS_CLIENT", None)
        if hasattr(m, "_ROUTER_ANTIGRAVITY_EGRESS_CLIENT"):
            setattr(m, "_ROUTER_ANTIGRAVITY_EGRESS_CLIENT", None)


def _get_router_antigravity_egress_client(
    account_key: Optional[str] = None,
    proxy_url: Optional[str] = None,
) -> httpx.AsyncClient:
    """Return a per-account egress client for router-model upstream traffic."""
    override = _hook("google_egress_client", google_egress_client)
    if override is not None:
        return override
    acct = str(account_key or "").strip()
    norm_proxy = str(proxy_url or "").strip()
    use_proxy = bool(norm_proxy and norm_proxy.lower() != "direct")
    if acct or use_proxy:
        acct_clients = _hook("_ROUTER_ANTIGRAVITY_ACCOUNT_CLIENTS", _ROUTER_ANTIGRAVITY_ACCOUNT_CLIENTS)
        cache_key = f"{acct or 'anon'}|{norm_proxy if use_proxy else 'direct'}"
        client = acct_clients.get(cache_key)
        if client is None or getattr(client, "is_closed", False):
            if use_proxy:
                client = _hook("_build_hardened_client", _build_hardened_client)(norm_proxy)
            else:
                client = _hook("build_google_egress_client", build_google_egress_client)()
            acct_clients[cache_key] = client
            while len(acct_clients) > 32:
                oldest_k = next(iter(acct_clients))
                if oldest_k == cache_key:
                    break
                _close_evicted_client(acct_clients.pop(oldest_k, None))
        return client
    global _ROUTER_ANTIGRAVITY_EGRESS_CLIENT
    m = _main_mod()
    current = (
        getattr(m, "_ROUTER_ANTIGRAVITY_EGRESS_CLIENT", _ROUTER_ANTIGRAVITY_EGRESS_CLIENT)
        if m is not None
        else _ROUTER_ANTIGRAVITY_EGRESS_CLIENT
    )
    if current is None or getattr(current, "is_closed", False):
        current = _hook("build_google_egress_client", build_google_egress_client)()
        _ROUTER_ANTIGRAVITY_EGRESS_CLIENT = current
        if m is not None:
            setattr(m, "_ROUTER_ANTIGRAVITY_EGRESS_CLIENT", current)
    return current


def _resolve_antigravity_conn_project(conn: Optional[dict], account_id: str = "") -> str:
    """Resolve the Cloud Code companion project ID for one Antigravity connection."""
    if isinstance(conn, dict):
        pd = conn.get("provider_data")
        if isinstance(pd, dict):
            proj = str(pd.get("project_id") or pd.get("projectId") or "").strip()
            if proj:
                return proj
        proj = str(conn.get("project_id") or conn.get("projectId") or "").strip()
        if proj:
            return proj
        tok = str(conn.get("api_key") or conn.get("access_token") or "").strip()
        if tok:
            sub_map = _hook("_ANTIGRAVITY_SUB_CACHE", None)
            if isinstance(sub_map, dict):
                cached = sub_map.get(tok[:32])
                if isinstance(cached, tuple) and len(cached) >= 2 and isinstance(cached[1], dict):
                    cp = cached[1].get("cloudaicompanionProject")
                    if isinstance(cp, dict) and cp.get("id"):
                        proj = str(cp["id"]).strip()
                    elif isinstance(cp, str) and cp.strip():
                        proj = cp.strip()
                    if proj:
                        if isinstance(pd, dict):
                            pd["project_id"] = proj
                        return proj
    projects = _hook("_ANTIGRAVITY_ACCOUNT_PROJECTS", _ANTIGRAVITY_ACCOUNT_PROJECTS)
    if account_id and account_id in projects:
        return projects[account_id]
    return ""


# ── General Upstream HTTP Pool & Proxy Caches ─────────────────────────────────

_proxy_clients: Dict[str, httpx.AsyncClient] = {}
_ssl_disabled_clients: Dict[str, httpx.AsyncClient] = {}

_UPSTREAM_TIMEOUT = httpx.Timeout(connect=120.0, read=None, write=None, pool=30.0)
_KEEPALIVE_EXPIRY = _env_float("BSL_HTTP_KEEPALIVE_EXPIRY_S", 30.0, 5.0)
_POOL_RETRIES = _env_int("BSL_HTTP_POOL_RETRIES", 2, 0)
_POOL_MAX_CONNECTIONS = _env_int("BSL_HTTP_MAX_CONNECTIONS", 200, 16)
_POOL_MAX_KEEPALIVE = _env_int("BSL_HTTP_MAX_KEEPALIVE", 100, 8)


async def _conn_trace_hook(response: "httpx.Response") -> None:
    """Opt-in instrumentation (tools.conn_trace) for keep-alive socket visibility."""
    config = _hook("cs_get_config", cs_get_config)()
    try:
        if not (config or {}).get("tools", {}).get("conn_trace", False):
            return
        sock_id = "?"
        stream = response.extensions.get("network_stream") if response.extensions else None
        if stream is not None:
            raw = stream.get_extra_info("socket")
            if raw is not None:
                try:
                    sock_id = str(raw.getsockname())
                except Exception:
                    sock_id = "?"
        print(
            f"[ConnTrace] status={response.status_code} sock={sock_id} "
            f"url={response.request.url}",
            flush=True,
        )
    except Exception:
        pass


def _tcp_keepalive_options():
    """Return conservative TCP keepalive options supported by this OS."""
    options = []
    if hasattr(_socket, "SO_KEEPALIVE"):
        options.append((_socket.SOL_SOCKET, _socket.SO_KEEPALIVE, 1))
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 15), ("TCP_KEEPCNT", 4)):
        option = getattr(_socket, name, None)
        if option is not None:
            options.append((_socket.IPPROTO_TCP, option, value))
    return options


def _build_hardened_client(proxy_url: Optional[str] = None, verify: bool = True) -> httpx.AsyncClient:
    """Construct an AsyncClient whose transport recycles stale sockets and retries
    connection-level faults.
    """
    keepalive_expiry = _hook("_KEEPALIVE_EXPIRY", _KEEPALIVE_EXPIRY)
    pool_retries = _hook("_POOL_RETRIES", _POOL_RETRIES)
    max_conns = _hook("_POOL_MAX_CONNECTIONS", _POOL_MAX_CONNECTIONS)
    max_keepalive = _hook("_POOL_MAX_KEEPALIVE", _POOL_MAX_KEEPALIVE)
    timeout = _hook("_UPSTREAM_TIMEOUT", _UPSTREAM_TIMEOUT)
    trace_hook = _hook("_conn_trace_hook", _conn_trace_hook)
    keepalive_opts = _hook("_tcp_keepalive_options", _tcp_keepalive_options)()

    limits = httpx.Limits(
        max_keepalive_connections=min(max_keepalive, max_conns),
        max_connections=max_conns,
        keepalive_expiry=keepalive_expiry,
    )
    transport = httpx.AsyncHTTPTransport(
        retries=pool_retries,
        limits=limits,
        proxy=proxy_url,
        socket_options=keepalive_opts,
        verify=verify,
    )
    return httpx.AsyncClient(
        timeout=timeout,
        transport=transport,
        event_hooks={"response": [trace_hook]},
    )


def _dump_upstream_failure(provider, model, url, headers, payload, status, err_text):
    """Diagnostic (gated by tools.conn_trace): dump failing 4xx request (auth redacted)."""
    config = _hook("cs_get_config", cs_get_config)()
    try:
        if not (config or {}).get("tools", {}).get("conn_trace", False):
            return
        if not (400 <= int(status) < 500):
            return
        _redact = ("authorization", "x-goog-api-key", "x-api-key")
        safe_headers = {
            k: ("<redacted>" if k.lower() in _redact else v)
            for k, v in dict(headers or {}).items()
        }
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "provider": provider,
            "model": model,
            "url": url,
            "status": status,
            "headers": safe_headers,
            "payload_keys": sorted(payload.keys()) if isinstance(payload, dict) else None,
            "payload": payload,
            "error": (err_text or "")[:600],
        }
        os.makedirs(".brain/logs", exist_ok=True)
        path = ".brain/logs/upstream_failures.jsonl"
        try:
            if os.path.exists(path) and os.path.getsize(path) >= 50 * 1024 * 1024:
                os.replace(path, path + ".1")
        except Exception:
            pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        print(
            f"[UpstreamDump] wrote failing {status} for {provider}/{model} "
            f"-> .brain/logs/upstream_failures.jsonl",
            flush=True,
        )
    except Exception as _e:
        print(f"[UpstreamDump] dump failed (non-blocking): {_e}", flush=True)


def _get_client_for_proxy(proxy_url: Optional[str] = None) -> httpx.AsyncClient:
    if not proxy_url:
        return _hook("http_client", None)
    clients = _hook("_proxy_clients", _proxy_clients)
    existing = clients.get(proxy_url)
    if existing is None or getattr(existing, "is_closed", False):
        clients[proxy_url] = _hook("_build_hardened_client", _build_hardened_client)(proxy_url)
        while len(clients) > 64:
            oldest_k = next(iter(clients))
            if oldest_k == proxy_url:
                break
            _close_evicted_client(clients.pop(oldest_k, None))
    return clients[proxy_url]


def _get_ssl_disabled_client(proxy_url: Optional[str] = None) -> httpx.AsyncClient:
    """Return a cached httpx client with TLS verification disabled (ssl_verify: false only)."""
    _key = proxy_url or ""
    clients = _hook("_ssl_disabled_clients", _ssl_disabled_clients)
    existing = clients.get(_key)
    if existing is None or getattr(existing, "is_closed", False):
        clients[_key] = _hook("_build_hardened_client", _build_hardened_client)(
            proxy_url=proxy_url, verify=False
        )
        while len(clients) > 64:
            oldest_k = next(iter(clients))
            if oldest_k == _key:
                break
            _close_evicted_client(clients.pop(oldest_k, None))
    return clients[_key]


def _connection_wants_proxy_bypass(active_conn: Optional[dict]) -> bool:
    """Coerce a connection's proxy_bypass flag to bool (validation on read)."""
    if not isinstance(active_conn, dict):
        return False
    raw = active_conn.get("proxy_bypass")
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(raw, (int, float)):
        return raw != 0
    return False


def _effective_egress_proxy(
    active_conn: Optional[dict], provider_name: str = ""
) -> Optional[str]:
    """Return the proxy URL the egress layer should use for this connection."""
    proxy_url = active_conn.get("proxy_url") if isinstance(active_conn, dict) else None
    if _hook("_connection_wants_proxy_bypass", _connection_wants_proxy_bypass)(active_conn):
        if proxy_url:
            print(
                f"[ProxyBypass] provider={provider_name or '?'}: connection proxy "
                f"{proxy_url} suppressed - connecting DIRECT (proxy_bypass: true)",
                flush=True,
            )
        return None
    get_cfg = _hook("cs_get_config", cs_get_config)
    if isinstance(proxy_url, str) and proxy_url.strip():
        from app.proxy_hub_bridge import is_unified_proxy_link, resolve_unified_proxy_url

        if is_unified_proxy_link(proxy_url):
            try:
                return resolve_unified_proxy_url(
                    proxy_url,
                    active_conn,
                    provider_name=provider_name,
                    config=get_cfg(),
                )
            except Exception as _ph_err:
                print(
                    f"[ProxyHub] resolve fail-open for provider={provider_name or '?'}: {_ph_err}",
                    flush=True,
                )
                return None
    elif isinstance(active_conn, dict) and provider_name:
        try:
            cfg = get_cfg()
            prov_cfg = (cfg.get("providers") or {}).get(provider_name) if isinstance(cfg, dict) else None
            if isinstance(prov_cfg, dict):
                prov_proxy = str(prov_cfg.get("proxy_url") or "").strip()
                if prov_proxy:
                    from app.proxy_hub_bridge import is_unified_proxy_link, resolve_unified_proxy_url

                    if is_unified_proxy_link(prov_proxy):
                        return resolve_unified_proxy_url(
                            prov_proxy,
                            active_conn,
                            provider_name=provider_name,
                            config=cfg,
                        )
                    return prov_proxy
                if prov_cfg.get("auto_proxy_hub") is True:
                    from app.proxy_hub_bridge import UNIFIED_PROXY_HUB_URI, resolve_unified_proxy_url

                    return resolve_unified_proxy_url(
                        UNIFIED_PROXY_HUB_URI,
                        active_conn,
                        provider_name=provider_name,
                        config=cfg,
                    )
        except Exception:
            pass
    return proxy_url


def get_http_pool_stats() -> Dict[str, Any]:
    """Return lightweight snapshot of httpx client pools for /api/system/diagnostics."""
    proxy_clients = _hook("_proxy_clients", _proxy_clients)
    ssl_clients = _hook("_ssl_disabled_clients", _ssl_disabled_clients)
    ag_clients = _hook("_ROUTER_ANTIGRAVITY_ACCOUNT_CLIENTS", _ROUTER_ANTIGRAVITY_ACCOUNT_CLIENTS)
    return {
        "max_connections": _hook("_POOL_MAX_CONNECTIONS", _POOL_MAX_CONNECTIONS),
        "max_keepalive_connections": _hook("_POOL_MAX_KEEPALIVE", _POOL_MAX_KEEPALIVE),
        "keepalive_expiry_s": _hook("_KEEPALIVE_EXPIRY", _KEEPALIVE_EXPIRY),
        "pool_retries": _hook("_POOL_RETRIES", _POOL_RETRIES),
        "proxy_client_count": len(proxy_clients) if isinstance(proxy_clients, dict) else 0,
        "ssl_disabled_client_count": len(ssl_clients) if isinstance(ssl_clients, dict) else 0,
        "antigravity_account_client_count": len(ag_clients) if isinstance(ag_clients, dict) else 0,
    }
