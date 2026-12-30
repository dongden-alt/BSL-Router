"""Provider-scoped rate limiting and bounded concurrency for authenticity probes.

Replaces the legacy process-wide `_last_call` floor with per-upstream-provider
pacing buckets so simultaneous checks against distinct providers (routed via the
local self-endpoint `127.0.0.1:6969`) do not serialize behind one global lock,
while probes targeting the SAME upstream host stay conservatively paced (2-3
in-flight) with adaptive 429 cooldown.

Event-loop safe: asyncio primitives (`Lock`, `Semaphore`) are scoped per
running event loop via a WeakKeyDictionary so multi-loop test suites never hit
cross-loop RuntimeErrors.
"""
from __future__ import annotations

import asyncio
import contextvars
import os
import time
import weakref
from dataclasses import dataclass
from urllib.parse import urlparse

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]", "0.0.0.0"})

_ACTIVE_ROUTER_CONFIG: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "bsl_auth_active_router_config", default=None
)


def set_active_router_config(router_config: dict | None) -> contextvars.Token:
    """Bind `router_config` for the current async task tree so nested probe
    lanes resolve per-provider buckets without altering lane signatures."""
    return _ACTIVE_ROUTER_CONFIG.set(router_config if isinstance(router_config, dict) else None)


def reset_active_router_config(token: contextvars.Token) -> None:
    _ACTIVE_ROUTER_CONFIG.reset(token)


def get_active_router_config() -> dict | None:
    return _ACTIVE_ROUTER_CONFIG.get()


def _default_interval() -> float:
    raw = os.environ.get("BSL_AUTH_BUCKET_INTERVAL")
    if raw is not None:
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            pass
    # Default 0.25s per provider bucket (down from 0.75s global wall).
    return 0.25


def _default_concurrency() -> int:
    raw = os.environ.get("BSL_AUTH_BUCKET_CONCURRENCY")
    if raw is not None:
        try:
            return max(1, min(6, int(raw)))
        except (TypeError, ValueError):
            pass
    # Conservative default (3 in-flight per upstream host) to avoid reseller 429 bursts.
    return 3


def resolve_provider_bucket(
    model_id: str,
    endpoint_base: str,
    router_config: dict | None = None,
) -> str:
    """Resolve the upstream rate-limit bucket key for an authenticity probe.

    Because the Authenticity UI routes through this router's own local endpoint
    (`127.0.0.1:6969` with `.bsl_key`), keying solely by `(endpoint_base, api_key)`
    would collapse every unrelated provider into a single global queue. Instead,
    resolve the target provider/upstream host from `model_id` + `router_config`.
    """
    ep = (endpoint_base or "").strip()
    parsed_ep = urlparse(ep if "://" in ep else f"http://{ep}") if ep else None
    ep_host = (parsed_ep.hostname or "").lower() if parsed_ep else ""
    ep_netloc = (parsed_ep.netloc or ep).lower().rstrip("/")
    is_local_self = ep_host in _LOCAL_HOSTS

    mid = (model_id or "").strip()
    provider_prefix = mid.split("/", 1)[0].strip() if "/" in mid else ""

    if provider_prefix and isinstance(router_config, dict):
        providers = router_config.get("providers") or {}
        if isinstance(providers, dict):
            p_cfg = providers.get(provider_prefix)
            if p_cfg is None:
                pl = provider_prefix.lower()
                for k, v in providers.items():
                    if isinstance(k, str) and k.lower() == pl:
                        p_cfg = v
                        break
            if isinstance(p_cfg, dict):
                base_url = str(p_cfg.get("base_url") or "").strip()
                if not base_url:
                    conns = p_cfg.get("connections") or []
                    if conns and isinstance(conns[0], dict):
                        base_url = str(conns[0].get("base_url") or "").strip()
                if base_url:
                    up = urlparse(base_url if "://" in base_url else f"https://{base_url}")
                    up_host = (up.netloc or base_url).lower().rstrip("/")
                    return f"provider:{provider_prefix.lower()}@{up_host}"
                return f"provider:{provider_prefix.lower()}"

    if is_local_self and provider_prefix:
        return f"provider:{provider_prefix.lower()}"

    if ep_netloc:
        return f"endpoint:{ep_netloc}"
    return f"provider:{provider_prefix.lower()}" if provider_prefix else "default"


@dataclass
class _BucketState:
    next_slot: float = 0.0
    interval: float = 0.25
    throttles: int = 0


class ProviderRateLimiter:
    """Async per-bucket token pacer + adaptive 429 cooldown + bounded semaphore."""

    def __init__(
        self,
        base_interval: float | None = None,
        max_interval: float = 2.0,
        default_concurrency: int | None = None,
    ) -> None:
        self._base_interval = _default_interval() if base_interval is None else max(0.0, float(base_interval))
        self._max_interval = max(self._base_interval, float(max_interval))
        self._default_concurrency = (
            _default_concurrency() if default_concurrency is None else max(1, int(default_concurrency))
        )
        self._states: dict[str, _BucketState] = {}
        self._loop_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
            weakref.WeakKeyDictionary()
        )
        self._loop_sems: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple[str, int], asyncio.Semaphore]] = (
            weakref.WeakKeyDictionary()
        )

    def _state(self, bucket: str) -> _BucketState:
        b = bucket or "default"
        st = self._states.get(b)
        if st is None:
            st = _BucketState(next_slot=0.0, interval=self._base_interval, throttles=0)
            self._states[b] = st
        return st

    def _lock_for(self, bucket: str) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        per_loop = self._loop_locks.get(loop)
        if per_loop is None:
            per_loop = {}
            self._loop_locks[loop] = per_loop
        b = bucket or "default"
        lock = per_loop.get(b)
        if lock is None:
            lock = asyncio.Lock()
            per_loop[b] = lock
        return lock

    def semaphore(self, bucket: str, limit: int | None = None) -> asyncio.Semaphore:
        """Return a per-loop, per-bucket bounded concurrency Semaphore."""
        loop = asyncio.get_running_loop()
        per_loop = self._loop_sems.get(loop)
        if per_loop is None:
            per_loop = {}
            self._loop_sems[loop] = per_loop
        eff_limit = max(1, int(limit if limit is not None else self._default_concurrency))
        key = (bucket or "default", eff_limit)
        sem = per_loop.get(key)
        if sem is None:
            sem = asyncio.Semaphore(eff_limit)
            per_loop[key] = sem
        return sem

    async def pace(self, bucket: str = "default", min_interval: float | None = None) -> float:
        """Reserve the next monotonic dispatch slot for `bucket` and sleep until due.

        Returns the sleep duration in seconds (0.0 when no wait was needed).
        """
        if min_interval is not None and min_interval <= 0:
            return 0.0
        st = self._state(bucket)
        eff_interval = max(st.interval, float(min_interval)) if min_interval is not None else st.interval
        if eff_interval <= 0:
            return 0.0

        lock = self._lock_for(bucket)
        async with lock:
            now = time.monotonic()
            slot = max(now, st.next_slot)
            st.next_slot = slot + eff_interval
            wait = slot - now
        if wait > 0:
            await asyncio.sleep(wait)
        return wait

    def note_429(self, bucket: str = "default") -> float:
        """Record an HTTP 429 throttle on `bucket` and back off its spacing."""
        st = self._state(bucket)
        st.throttles += 1
        floor = max(st.interval, self._base_interval, 0.25)
        st.interval = min(self._max_interval, round(floor * 2.0, 4))
        st.next_slot = max(st.next_slot, time.monotonic() + st.interval)
        return st.interval

    def note_ok(self, bucket: str = "default") -> float:
        """Smoothly decay backoff toward base_interval after successful responses."""
        st = self._state(bucket)
        if st.interval > self._base_interval:
            st.interval = max(self._base_interval, round(st.interval * 0.85, 4))
        return st.interval

    def snapshot(self) -> dict[str, dict]:
        """Diagnostic view of current buckets and adaptive intervals."""
        return {
            b: {
                "interval_s": round(st.interval, 4),
                "throttles": st.throttles,
            }
            for b, st in self._states.items()
        }

    def reset(self) -> None:
        self._states.clear()
        self._loop_locks.clear()
        self._loop_sems.clear()


_GLOBAL_LIMITER: ProviderRateLimiter | None = None


def get_rate_limiter() -> ProviderRateLimiter:
    global _GLOBAL_LIMITER
    if _GLOBAL_LIMITER is None:
        _GLOBAL_LIMITER = ProviderRateLimiter()
    return _GLOBAL_LIMITER


def reset_rate_limiter() -> None:
    global _GLOBAL_LIMITER
    if _GLOBAL_LIMITER is not None:
        _GLOBAL_LIMITER.reset()
    _GLOBAL_LIMITER = None
