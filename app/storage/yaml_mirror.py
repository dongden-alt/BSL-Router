"""Debounced background YAML mirror coordinator for SQLite WAL mode (Phase 2).

When SQLite WAL (``bsl_state.db``) is the primary transactional store, every
granular mutation commits durably to SQLite in < 2 ms and schedules a coalesced
background export to ``config.yaml`` (default 5s debounce). This keeps external
YAML readers (``dualstack_serve.py``, ``bslrouter.ps1``, human backup inspection)
in sync without stalling UI saves or creating Windows ``os.replace`` contention.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Callable, Optional

from app.config_state import _CONFIG_WRITE_LOCK
from app.storage.sqlite_store import get_state_store, is_sqlite_enabled


class YamlMirrorCoordinator:
    """Coalesces rapid SQLite commits into one off-loop background YAML write."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._dirty: bool = False
        self._dirty_seq: int = 0
        self._last_flush_ts: float = 0.0
        self._last_error: Optional[str] = None
        self._persist_fn: Optional[Callable[[dict], None]] = None
        self._get_config_fn: Optional[Callable[[], dict]] = None
        self._yaml_path_fn: Optional[Callable[[], str]] = None

    def _debounce_seconds(self) -> float:
        try:
            return max(0.1, float(os.environ.get("BSL_YAML_MIRROR_DEBOUNCE_S", "5.0")))
        except (TypeError, ValueError):
            return 5.0

    def configure(
        self,
        *,
        persist_fn: Callable[[dict], None],
        get_config_fn: Callable[[], dict],
        yaml_path_fn: Callable[[], str],
    ) -> None:
        with self._lock:
            self._persist_fn = persist_fn
            self._get_config_fn = get_config_fn
            self._yaml_path_fn = yaml_path_fn

    def schedule(self) -> None:
        """Mark config.yaml dirty and (re-)arm the debounced background timer."""
        with self._lock:
            self._dirty = True
            self._dirty_seq += 1
            # Never spawn background timers that could outlive tmp_path under pytest
            # unless explicitly enabled by the dedicated timer test.
            if (
                os.environ.get("BSL_TEST_ISOLATION") == "1"
                and os.environ.get("BSL_YAML_MIRROR_ALLOW_TIMER_IN_TESTS") != "1"
            ):
                return
            if self._timer is not None:
                self._timer.cancel()
            delay = self._debounce_seconds()
            timer = threading.Timer(delay, self._timer_fire)
            timer.daemon = True
            timer.name = "bsl-yaml-mirror-debounce"
            self._timer = timer
            timer.start()

    def _timer_fire(self) -> None:
        with self._lock:
            self._timer = None
        self.flush_now()

    def flush_now(self, *, force: bool = False) -> bool:
        """Flush a pending YAML mirror immediately under ``_CONFIG_WRITE_LOCK``."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if not self._dirty and not force:
                return False
            persist_fn = self._persist_fn
            get_config_fn = self._get_config_fn
            yaml_path_fn = self._yaml_path_fn

        if persist_fn is None or get_config_fn is None:
            return False

        try:
            with _CONFIG_WRITE_LOCK:
                with self._lock:
                    captured_seq = self._dirty_seq
                snapshot = get_config_fn()
                if not isinstance(snapshot, dict) or not isinstance(snapshot.get("providers"), dict):
                    return False
                persist_fn(snapshot)
                if is_sqlite_enabled() and yaml_path_fn is not None:
                    yp = yaml_path_fn()
                    try:
                        get_state_store(yp).record_yaml_sync_stat(yp)
                    except Exception:
                        pass
            with self._lock:
                self._dirty = self._dirty_seq != captured_seq
                self._last_flush_ts = time.time()
                self._last_error = None
            return True
        except Exception as exc:
            with self._lock:
                self._dirty = True
                self._last_error = f"{type(exc).__name__}: {exc}"
            print(f"[YamlMirror] Background config.yaml mirror failed: {exc}", flush=True)
            return False

    def cancel(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._dirty = False

    def status(self) -> dict:
        with self._lock:
            return {
                "pending": self._dirty,
                "last_flush_ts": self._last_flush_ts,
                "last_error": self._last_error,
                "debounce_s": self._debounce_seconds(),
            }


yaml_mirror = YamlMirrorCoordinator()
