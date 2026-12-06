"""Event-loop stall watchdog & structured disconnect telemetry (Phase 3).

Monitors asyncio event-loop responsiveness by measuring drift on a periodic
``asyncio.sleep(interval_s)`` probe. When drift exceeds the configured stall
threshold (default 150 ms), records a bounded stall sample with active task
context and logs a rate-limited diagnostic warning.

Also maintains a bounded in-memory disconnect ring buffer (client disconnects,
upstream EOFs, deadline timeouts, loop stalls, WinError 64/10054 events) so
``GET /api/system/diagnostics`` can pinpoint connection self-resets immediately
without writing unbounded disk logs (AGENTS.md §2).
"""
from __future__ import annotations

import asyncio
import collections
import math
import os
import threading
import time
from typing import Any, Deque, Dict, List, Optional


def _env_float(name: str, default: float, minimum: float) -> float:
    try:
        val = float(os.environ.get(name, str(default)))
        if not math.isfinite(val):
            return default
        return max(minimum, val)
    except (TypeError, ValueError):
        return default


class DisconnectTelemetry:
    """Thread-safe bounded ring buffer of connection reset / disconnect causes."""

    def __init__(self, maxlen: int = 100) -> None:
        self._lock = threading.Lock()
        self._events: Deque[Dict[str, Any]] = collections.deque(maxlen=max(10, int(maxlen)))
        self._counts: Dict[str, int] = {}
        self._total: int = 0

    def record(
        self,
        reason: str,
        *,
        path: str = "",
        provider: str = "",
        model: str = "",
        status: Optional[int] = None,
        detail: str = "",
    ) -> Dict[str, Any]:
        key = str(reason or "unknown").strip().lower() or "unknown"
        try:
            clean_status = int(status) if status is not None else None
        except (TypeError, ValueError):
            clean_status = None
        event = {
            "ts": round(time.time(), 3),
            "reason": key,
            "path": str(path or "")[:160],
            "provider": str(provider or "")[:80],
            "model": str(model or "")[:120],
            "status": clean_status,
            "detail": str(detail or "")[:240],
        }
        with self._lock:
            self._total += 1
            self._counts[key] = self._counts.get(key, 0) + 1
            self._events.append(event)
        return event

    def snapshot(self, limit: int = 20) -> Dict[str, Any]:
        lim = max(1, min(int(limit), 100))
        with self._lock:
            recent = list(self._events)[-lim:]
            return {
                "total": self._total,
                "counts": dict(self._counts),
                "recent": recent,
            }

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            self._counts.clear()
            self._total = 0


class EventLoopWatchdog:
    """Periodic asyncio event-loop drift sampler and stall detector."""

    def __init__(
        self,
        *,
        telemetry: Optional[DisconnectTelemetry] = None,
        sample_window: int = 240,
        stall_window: int = 50,
    ) -> None:
        self._lock = threading.Lock()
        self._telemetry = telemetry
        self._samples: Deque[float] = collections.deque(maxlen=max(16, int(sample_window)))
        self._recent_stalls: Deque[Dict[str, Any]] = collections.deque(maxlen=max(10, int(stall_window)))
        self._current_ms: float = 0.0
        self._max_ms: float = 0.0
        self._stall_count: int = 0
        self._total_samples: int = 0
        self._last_warn_mono: float = 0.0
        self._task: Optional[asyncio.Task] = None
        self._started_at: Optional[float] = None

    def interval_seconds(self) -> float:
        return _env_float("BSL_LOOP_WATCHDOG_INTERVAL_S", 0.25, 0.05)

    def warn_threshold_ms(self) -> float:
        return _env_float("BSL_LOOP_WATCHDOG_WARN_MS", 150.0, 10.0)

    def start(self) -> Optional[asyncio.Task]:
        """Start the background probe task on the running asyncio event loop."""
        loop = asyncio.get_running_loop()
        if (
            self._task is not None
            and not self._task.done()
            and self._task.get_loop() is loop
        ):
            return self._task
        self._started_at = time.time()
        self._task = loop.create_task(self._probe_loop(), name="bsl-loop-watchdog")
        return self._task

    async def stop(self) -> None:
        """Cancel and cleanly await the background probe task."""
        task = self._task
        self._task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    def _capture_active_task_summary(self) -> tuple[int, List[str]]:
        try:
            tasks = list(asyncio.all_tasks())
        except RuntimeError:
            return 0, []
        names: List[str] = []
        for t in tasks:
            if t.done():
                continue
            try:
                name = t.get_name()
            except Exception:
                name = "task"
            if name != "bsl-loop-watchdog":
                names.append(name)
        return len(tasks), names[:8]

    def record_sample(self, lag_ms: float, *, active_tasks: int = 0, top_tasks: Optional[List[str]] = None) -> bool:
        """Record one observed loop drift sample (ms). Returns True if it exceeded stall threshold."""
        clean_lag = max(0.0, float(lag_ms))
        threshold = self.warn_threshold_ms()
        is_stall = clean_lag >= threshold
        should_log = False
        now_mono = time.monotonic()

        with self._lock:
            self._total_samples += 1
            self._current_ms = clean_lag
            self._samples.append(clean_lag)
            if clean_lag > self._max_ms:
                self._max_ms = clean_lag
            if is_stall:
                self._stall_count += 1
                stall_entry = {
                    "ts": round(time.time(), 3),
                    "lag_ms": round(clean_lag, 2),
                    "active_tasks": int(active_tasks),
                    "top_tasks": list(top_tasks or [])[:8],
                }
                self._recent_stalls.append(stall_entry)
                if now_mono - self._last_warn_mono >= 5.0:
                    self._last_warn_mono = now_mono
                    should_log = True

        if is_stall:
            if self._telemetry is not None:
                self._telemetry.record(
                    "loop_stall",
                    detail=f"lag={clean_lag:.1f}ms active_tasks={active_tasks}",
                )
            if should_log:
                tasks_preview = ", ".join((top_tasks or [])[:5]) or "none"
                print(
                    f"[LoopWatchdog] event-loop lag {clean_lag:.1f}ms "
                    f"(threshold={threshold:.0f}ms, active_tasks={active_tasks}, tasks=[{tasks_preview}])",
                    flush=True,
                )
        return is_stall

    async def _probe_loop(self) -> None:
        while True:
            interval = self.interval_seconds()
            expected = time.perf_counter() + interval
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                raise
            lag_ms = max(0.0, (time.perf_counter() - expected) * 1000.0)
            if lag_ms >= self.warn_threshold_ms():
                active_cnt, top_tasks = self._capture_active_task_summary()
            else:
                active_cnt, top_tasks = 0, []
            self.record_sample(lag_ms, active_tasks=active_cnt, top_tasks=top_tasks)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            vals = sorted(self._samples)
            n = len(vals)
            p50 = vals[int(0.50 * (n - 1))] if n else 0.0
            p95 = vals[int(0.95 * (n - 1))] if n else 0.0
            return {
                "running": bool(self._task is not None and not self._task.done()),
                "started_at": self._started_at,
                "interval_ms": round(self.interval_seconds() * 1000.0, 1),
                "warn_threshold_ms": round(self.warn_threshold_ms(), 1),
                "samples": self._total_samples,
                "window_samples": n,
                "current_ms": round(self._current_ms, 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "max_ms": round(self._max_ms, 2),
                "stall_count": self._stall_count,
                "recent_stalls": list(self._recent_stalls)[-10:],
            }

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._recent_stalls.clear()
            self._current_ms = 0.0
            self._max_ms = 0.0
            self._stall_count = 0
            self._total_samples = 0
            self._last_warn_mono = 0.0


disconnect_telemetry = DisconnectTelemetry(maxlen=100)
loop_watchdog = EventLoopWatchdog(telemetry=disconnect_telemetry)


def record_disconnect(
    reason: str,
    *,
    path: str = "",
    provider: str = "",
    model: str = "",
    status: Optional[int] = None,
    detail: str = "",
) -> Dict[str, Any]:
    """Record a structured disconnect / reset event in the shared ring buffer."""
    return disconnect_telemetry.record(
        reason,
        path=path,
        provider=provider,
        model=model,
        status=status,
        detail=detail,
    )
