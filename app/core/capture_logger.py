"""Capped async inbound capture & Codex response tee logging (Phase 3 Step 3.4).

Extracted from ``app/main.py`` preserving every ``AGENTS.md §2`` invariant:
- Async queue writer (`asyncio.to_thread`) with drop-on-full (never blocks inference).
- 50 MB atomic rotation (`path -> path + ".1"`) on all capture/MITM/tee log files.
- Metadata-only capture by default (`BSL_CAPTURE_INBOUND=1` opts into full payloads).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading as _threading
import time
from datetime import datetime


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


_REPO_ROOT_FALLBACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_FULL_CAPTURE = os.environ.get("BSL_CAPTURE_INBOUND", "") == "1"
_CAPTURE_PATH = os.path.join(_REPO_ROOT_FALLBACK, ".brain", "logs", "antigravity_inbound.jsonl")
_CAPTURE_MITM_LOG_PATH = os.path.join(_REPO_ROOT_FALLBACK, ".brain", "logs", "mitm_egress_frames.jsonl")
_CAPTURE_MITM_DEBUG_LOG_PATH = os.path.join(_REPO_ROOT_FALLBACK, ".brain", "logs", "mitm_live_debug.log")
_CAPTURE_CAP_BYTES = 50 * 1024 * 1024
_capture_queue: "asyncio.Queue | None" = None
_CAPTURE_QUEUE_MAX = 256
_CODEX_RESPONSE_TEE_PATH = os.path.join(_REPO_ROOT_FALLBACK, ".brain", "logs", "codex_response_tee.jsonl")
_CODEX_RESPONSE_TEE_CAP_BYTES = 50 * 1024 * 1024
_CODEX_RESPONSE_TEE_LOCK = _threading.Lock()


def _codex_response_tee_enabled() -> bool:
    return os.environ.get("BSL_CODEX_RESPONSE_TEE") == "1"


def _write_codex_response_tee(record: dict) -> None:
    """Append one capped diagnostic record; never raise to the stream."""
    try:
        tee_path = _hook("_CODEX_RESPONSE_TEE_PATH", _CODEX_RESPONSE_TEE_PATH)
        tee_cap = _hook("_CODEX_RESPONSE_TEE_CAP_BYTES", _CODEX_RESPONSE_TEE_CAP_BYTES)
        tee_lock = _hook("_CODEX_RESPONSE_TEE_LOCK", _CODEX_RESPONSE_TEE_LOCK)
        rotate_fn = _hook("_rotate_capped_file", _rotate_capped_file)
        os.makedirs(os.path.dirname(tee_path), exist_ok=True)
        with tee_lock:
            rotate_fn(tee_path, tee_cap)
            with open(tee_path, "a", encoding="utf-8") as _tee_file:
                _tee_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as _tee_err:
        print(f"[CodexTee] write failed (non-blocking): {_tee_err}", flush=True)


async def _flush_codex_response_tee(client: str, model: str, head: str, total_bytes: int) -> None:
    if not _hook("_codex_response_tee_enabled", _codex_response_tee_enabled)():
        return
    try:
        await asyncio.to_thread(
            _hook("_write_codex_response_tee", _write_codex_response_tee),
            {
                "ts": datetime.now().isoformat(),
                "client": client,
                "model": model,
                "bytes_head": head,
                "total_bytes": total_bytes,
            },
        )
    except Exception as _tee_err:
        print(f"[CodexTee] flush failed (non-blocking): {_tee_err}", flush=True)


def _build_capture_record(
    path,
    query,
    alias,
    body,
    openai_body,
    headers,
    full: bool,
    body_bytes: "int | None" = None,
) -> dict:
    """PURE record builder — no I/O, safe to unit-test and call on the hot path."""
    if body_bytes is None:
        body_bytes = len(body) if isinstance(body, (bytes, str)) else len(json.dumps(body, default=str))
    rec = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "path": path,
        "query": query,
        "model_alias": alias,
        "body_bytes": body_bytes,
    }
    if not full:
        return rec
    _redacted = {
        key: value
        for key, value in dict(headers).items()
        if key.lower() not in ("authorization", "x-goog-api-key", "x-api-key", "cookie")
    }
    rec["headers"] = _redacted
    rec["raw_body"] = body
    rec["converted_openai_body"] = openai_body
    return rec


def _rotate_capped_file(path: str, cap: int) -> None:
    """Rotate path -> path+'.1' once it reaches cap bytes. Windows-safe. Never raises."""
    try:
        if os.path.exists(path) and os.path.getsize(path) >= cap:
            os.replace(path, path + ".1")
    except Exception:
        pass


def _capture_write_direct(rec: dict) -> None:
    """Blocking append with rotation; runs in a worker thread, never raises."""
    try:
        capture_path = _hook("_CAPTURE_PATH", _CAPTURE_PATH)
        cap_bytes = _hook("_CAPTURE_CAP_BYTES", _CAPTURE_CAP_BYTES)
        rotate_fn = _hook("_rotate_capped_file", _rotate_capped_file)
        os.makedirs(os.path.dirname(capture_path), exist_ok=True)
        rotate_fn(capture_path, cap_bytes)
        with open(capture_path, "a", encoding="utf-8") as capture_file:
            capture_file.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def _get_or_init_capture_queue() -> asyncio.Queue:
    global _capture_queue
    m = _main_mod()
    q = getattr(m, "_capture_queue", _capture_queue) if m is not None else _capture_queue
    if q is None:
        q = asyncio.Queue(maxsize=_hook("_CAPTURE_QUEUE_MAX", _CAPTURE_QUEUE_MAX))
        _capture_queue = q
        if m is not None:
            setattr(m, "_capture_queue", q)
    return q


async def _capture_writer_task():
    """Background drain: queue -> to_thread(direct write)."""
    q = _get_or_init_capture_queue()
    while True:
        rec = await q.get()
        try:
            await asyncio.to_thread(_hook("_capture_write_direct", _capture_write_direct), rec)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass


def _capture_line(rec: dict) -> None:
    """Non-blocking enqueue for the hot path (drop-on-full; direct write if no loop)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        _hook("_capture_write_direct", _capture_write_direct)(rec)
        return
    q = _get_or_init_capture_queue()
    try:
        q.put_nowait(rec)
    except asyncio.QueueFull:
        pass  # drop — capture must never stall the request
