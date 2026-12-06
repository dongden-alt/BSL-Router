"""System health, diagnostics, versioning, restart/handover, and tunnel routes (Phase 3 Step 3.1).

Extracted from ``app/main.py`` with full monkeypatch compatibility via late
attribute resolution against ``app.main``.
"""
from __future__ import annotations

import asyncio
import json as _json
import os
import re
import subprocess as _subprocess
import sys
import threading as _threading
import time
from pathlib import Path as _Path
from typing import Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from app.antifreeze import active_stream_count
from app.config_state import get_config as cs_get_config
from app.core.http_pool import get_http_pool_stats
from app.core.loop_watchdog import disconnect_telemetry, loop_watchdog
from app.core.middleware import _is_admin_auth_enabled, _is_valid_admin_session
from app.storage.sqlite_store import get_state_store, is_sqlite_enabled, resolve_state_db_path
from app.storage.yaml_mirror import yaml_mirror

system_router = APIRouter()

_REPO_ROOT_FALLBACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_BSL_VERSION_FILE = os.path.join(_REPO_ROOT_FALLBACK, "VERSION")
_BSL_GITHUB_REPO = "dongden-alt/BSL-Router"


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


def _effective_repo_root() -> str:
    """Resolve repo root from ``app.main.__file__`` so tests patching
    ``main.__file__`` (e.g. handover lock isolation tests) are honored."""
    m = _main_mod()
    main_file = getattr(m, "__file__", None) if m is not None else None
    if main_file:
        return os.path.dirname(os.path.dirname(os.path.abspath(main_file)))
    return _REPO_ROOT_FALLBACK


def _effective_config() -> dict:
    return _hook("cs_get_config", cs_get_config)()


# ── Basic Health, Favicon & Runtime Diagnostics ──────────────────────────────


@system_router.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(content=b"", media_type="image/x-icon", status_code=204)


@system_router.get("/health")
async def health():
    snap = loop_watchdog.snapshot()
    return {
        "status": "ok",
        "pid": os.getpid(),
        "loop_lag_ms": snap["current_ms"],
        "loop_stalls": snap["stall_count"],
    }


@system_router.get("/api/system/diagnostics")
async def system_diagnostics():
    """Live runtime diagnostics for event-loop lag, disconnect telemetry,
    active streams, HTTP client pools, and storage backend health."""
    m = _main_mod()
    cfg_path = getattr(m, "_CONFIG_YAML_PATH", os.path.join(_REPO_ROOT_FALLBACK, "config.yaml")) if m else os.path.join(_REPO_ROOT_FALLBACK, "config.yaml")
    sqlite_on = is_sqlite_enabled()
    storage_info: dict = {
        "backend": "sqlite" if sqlite_on else "yaml",
        "config_yaml_path": os.path.abspath(cfg_path),
        "sqlite_db_path": resolve_state_db_path(cfg_path),
        "yaml_mirror": yaml_mirror.status(),
    }
    if sqlite_on:
        try:
            st = get_state_store(cfg_path)
            storage_info["config_rev"] = st.get_config_rev()
            storage_info["sqlite_initialized"] = st.is_initialized()
        except Exception as exc:
            storage_info["sqlite_error"] = str(exc)

    http_client_obj = getattr(m, "http_client", None) if m is not None else None
    pool_stats = get_http_pool_stats()

    return JSONResponse(
        {
            "pid": os.getpid(),
            "version": _hook("_read_version_file", _read_version_file)() or _hook("_get_bsl_version", _get_bsl_version)(),
            "active_streams": _hook("active_stream_count", active_stream_count)(),
            "event_loop": loop_watchdog.snapshot(),
            "disconnects": disconnect_telemetry.snapshot(limit=25),
            "http_pool": {
                "default_client_initialized": http_client_obj is not None,
                **pool_stats,
            },
            "storage": storage_info,
        }
    )


# ── Version & Auto-Update ────────────────────────────────────────────────────


def _compare_versions(v1: str, v2: str) -> int:
    """Compare two semantic version strings. Returns >0 if v1>v2, 0 if equal, <0 if v1<v2."""
    try:
        parts1 = [int(x) for x in v1.split(".")]
        parts2 = [int(x) for x in v2.split(".")]
        for a, b in zip(parts1, parts2):
            if a != b:
                return a - b
        return len(parts1) - len(parts2)
    except Exception:
        return 0


def _git_version() -> str:
    """Return git describe version, or 'unknown'."""
    try:
        result = _subprocess.run(
            ["git", "describe", "--tags", "--always"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=_effective_repo_root(),
        )
        return result.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


_update_state: dict = {
    "phase": "idle",          # idle | downloading | extracting | writing | finalizing | done | error
    "progress": 0,
    "files_updated": 0,
    "files_total": 0,
    "files_skipped": 0,
    "current_file": None,
    "error": None,
}


def _read_version_file() -> str | None:
    """Read the VERSION file at project root. Returns None if missing."""
    try:
        _version_path = os.path.join(_effective_repo_root(), "VERSION")
        with open(_version_path, "r", encoding="utf-8") as f:
            return f.read().strip() or None
    except Exception:
        return None


def _get_bsl_version() -> str:
    """Read current version from VERSION file."""
    try:
        vfile = _hook("_BSL_VERSION_FILE", _BSL_VERSION_FILE)
        with open(vfile, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return "0.0.0"


_SEMVER_TAG_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def _highest_semver_tag(names) -> str | None:
    """Highest vX.Y.Z from raw tag names; non-semver tags (e.g. snapshot names) ignored.

    Order-independent: scans every entry and keeps the max via _compare_versions,
    so it never depends on the order GitHub returns tags in.
    """
    cmp_fn = _hook("_compare_versions", _compare_versions)
    best = None
    for raw in names or []:
        m = _SEMVER_TAG_RE.match(str(raw or "").strip())
        if not m:
            continue
        cand = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
        if best is None or cmp_fn(cand, best) > 0:
            best = cand
    return best


async def _resolve_latest_version(github_repo: str, rel_tag: str, release_url: str) -> tuple[str, str]:
    """Resolve latest as the max semver of the Release tag AND repo tags.

    Tag fallback (2026-09-22): a tag-only "post-tag wave" release has no
    Release object, so /releases/latest stays stale (v1.0.5 shipped this
    way). Shared by /api/version/check and /api/check-update so the two
    generations cannot drift. Returns (latest, release_url). Fail-open: a
    failed/blocked tags fetch degrades silently to release-only behavior.
    """
    client = _hook("http_client", None)
    cmp_fn = _hook("_compare_versions", _compare_versions)
    highest_fn = _hook("_highest_semver_tag", _highest_semver_tag)

    tag_latest = ""
    try:
        tresp = await client.get(
            f"https://api.github.com/repos/{github_repo}/tags?per_page=100",
            timeout=10.0,
            headers={"Accept": "application/vnd.github+json"},
        )
        if tresp.status_code == 200:
            tag_latest = highest_fn(
                [t.get("name", "") for t in tresp.json()]
            ) or ""
    except Exception:
        # Best-effort: a failed/blocked tags fetch must never break the
        # release path — fall through to release-only behavior.
        pass

    latest = rel_tag
    if tag_latest and cmp_fn(tag_latest, rel_tag or "0.0.0") > 0:
        latest = tag_latest
        # A bare tag has no Release page; point at the tag list instead
        # so the pill's link is not dead.
        release_url = release_url or f"https://github.com/{github_repo}/tags"
    return latest, release_url


# Update check cache: avoid hammering GitHub from the sidebar probe
_VERSION_CHECK_CACHE: dict = {"ts": 0.0, "payload": None}
_VERSION_CHECK_CACHE_TTL = 300.0  # matches config update.auto_check_interval


@system_router.get("/api/version/check")
async def version_check():
    """Frontend auto-update probe. Returns current version + update status."""
    current = _hook("_read_version_file", _read_version_file)() or _hook("_git_version", _git_version)()
    now = time.time()
    cache = _hook("_VERSION_CHECK_CACHE", _VERSION_CHECK_CACHE)
    ttl = _hook("_VERSION_CHECK_CACHE_TTL", _VERSION_CHECK_CACHE_TTL)
    if (
        cache["payload"] is not None
        and now - cache["ts"] < ttl
    ):
        payload = dict(cache["payload"])
        payload["currentVersion"] = current  # always fresh
        return payload

    payload = {
        "currentVersion": current,
        "hasUpdate": False,
        "latestVersion": None,
        "releaseUrl": "",
        "error": "",
    }
    try:
        cfg = _effective_config().get("update", {}) or {}
        github_repo = (cfg.get("github_repo") or "").strip() or "dongden-alt/BSL-Router"
        client = _hook("http_client", None)
        resolve_fn = _hook("_resolve_latest_version", _resolve_latest_version)
        cmp_fn = _hook("_compare_versions", _compare_versions)
        if cfg.get("check_enabled", True) and github_repo:
            resp = await client.get(
                f"https://api.github.com/repos/{github_repo}/releases/latest",
                timeout=10.0,
                headers={"Accept": "application/vnd.github+json"},
            )
            rel_tag, release_url = "", ""
            if resp.status_code == 200:
                rel = resp.json()
                rel_tag = (rel.get("tag_name") or "").lstrip("v")
                release_url = rel.get("html_url", "") or ""
            else:
                # 404 = no releases yet; not an error worth surfacing
                payload["error"] = "" if resp.status_code == 404 else f"GitHub API {resp.status_code}"

            latest, release_url = await resolve_fn(github_repo, rel_tag, release_url)
            payload["latestVersion"] = latest or None
            payload["hasUpdate"] = bool(latest) and cmp_fn(latest, current) > 0
            payload["releaseUrl"] = release_url
    except Exception as e:
        payload["error"] = str(e)
    cache["ts"] = now
    cache["payload"] = dict(payload)
    return dict(payload)


@system_router.post("/api/version/update")
async def trigger_update():
    """Trigger a self-update (download + extract + overwrite).

    Currently a stub — no update source is configured (no git remote, no
    GitHub Releases repo). Returns a clear message so the frontend can
    surface it to the user instead of silently failing.
    """
    state = _hook("_update_state", _update_state)
    if state["phase"] not in ("idle", "done", "error"):
        return {"error": "Update already in progress"}

    state.update(
        phase="error",
        progress=0,
        error="No update source configured. Add a git remote or set a release URL in config.yaml to enable self-update.",
    )
    return {"error": state["error"]}


@system_router.get("/api/version/update/status")
async def update_status():
    """Poll update progress. Called every 1s by the frontend modal."""
    return _hook("_update_state", _update_state)


@system_router.get("/api/check-update")
async def check_update_endpoint():
    """Check GitHub for newer BSL Router releases."""
    try:
        github_repo = _effective_config().get("update", {}).get("github_repo", _BSL_GITHUB_REPO)
        if not github_repo:
            return JSONResponse({"update_available": False, "error": "No GitHub repo configured"})
        client = _hook("http_client", None)
        resolve_fn = _hook("_resolve_latest_version", _resolve_latest_version)
        cmp_fn = _hook("_compare_versions", _compare_versions)
        ver_fn = _hook("_get_bsl_version", _get_bsl_version)

        url = f"https://api.github.com/repos/{github_repo}/releases/latest"
        resp = await client.get(url, timeout=15.0, headers={"Accept": "application/vnd.github.v3+json"})
        if resp.status_code != 200:
            return JSONResponse({"update_available": False, "error": f"GitHub API returned {resp.status_code}"})
        release = resp.json()
        rel_tag = release.get("tag_name", "").lstrip("v")
        latest_tag, release_url = await resolve_fn(
            github_repo, rel_tag, release.get("html_url", "") or ""
        )
        from_tags = latest_tag != rel_tag
        current = ver_fn()
        update_available = cmp_fn(latest_tag, current) > 0
        return JSONResponse({
            "update_available": update_available,
            "current_version": current,
            "latest_version": latest_tag,
            "release_url": release_url,
            "release_notes": "" if from_tags else release.get("body", "")[:500],
            "published_at": "" if from_tags else release.get("published_at", ""),
        })
    except Exception as e:
        return JSONResponse({"update_available": False, "error": str(e)})


@system_router.post("/api/trigger-update")
async def trigger_update_endpoint():
    """Trigger the auto-update process. Downloads latest release and restarts."""
    try:
        github_repo = _effective_config().get("update", {}).get("github_repo", _BSL_GITHUB_REPO)
        if not github_repo:
            return JSONResponse({"ok": False, "error": "No GitHub repo configured"})

        client = _hook("http_client", None)
        url = f"https://api.github.com/repos/{github_repo}/releases/latest"
        resp = await client.get(url, timeout=15.0, headers={"Accept": "application/vnd.github.v3+json"})
        if resp.status_code != 200:
            return JSONResponse({"ok": False, "error": f"GitHub API returned {resp.status_code}"})
        release = resp.json()
        latest_tag = release.get("tag_name", "").lstrip("v")

        assets = release.get("assets", [])
        update_zip_url = None
        for asset in assets:
            if asset.get("name", "").endswith(".zip") and "update" in asset.get("name", "").lower():
                update_zip_url = asset.get("browser_download_url")
                break
        if not update_zip_url and assets:
            update_zip_url = release.get("zipball_url")

        if not update_zip_url:
            return JSONResponse({"ok": False, "error": "No update package found in latest release"})

        updater_path = os.path.join(_effective_repo_root(), "scripts", "update_bsl_router.py")
        if not os.path.exists(updater_path):
            return JSONResponse({"ok": False, "error": "Updater script not found"})

        creation_flags = 0x08000000  # CREATE_NO_WINDOW
        if hasattr(_subprocess, "DETACHED_PROCESS"):
            creation_flags |= 0x00000008  # DETACHED_PROCESS

        _subprocess.Popen(
            [sys.executable, updater_path, "--url", update_zip_url, "--version", latest_tag],
            creationflags=creation_flags,
            stdout=_subprocess.DEVNULL,
            stderr=_subprocess.DEVNULL,
            stdin=_subprocess.DEVNULL,
        )

        return JSONResponse({
            "ok": True,
            "message": "Update process started. BSL Router will restart automatically.",
            "target_version": latest_tag,
        })
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})


@system_router.get("/api/version")
async def get_version_endpoint():
    """Return current BSL Router version."""
    return JSONResponse({"version": _hook("_get_bsl_version", _get_bsl_version)()})


# ── Prewarm Handover, Restart & Shutdown ─────────────────────────────────────

_HANDOVER_READY_EVENT = _threading.Event()
_HANDOVER_SPAWN_LOCK = _threading.Lock()


def _should_wait_for_handover_sync(request: Request) -> bool:
    """Return True when a CLI/agent caller invoked a restart/shutdown endpoint synchronously
    (e.g. via `run_command` curl/Invoke-RestMethod) so the HTTP response is held until the
    pre-warmed replacement process has finished `config.load()` and triggered handover-exit.
    Browser UI (`Mozilla/5.0`) and `TestClient` (`BSL_TEST_ISOLATION=1` / `ua=testclient`)
    return immediately unless `?wait=1` is passed."""
    try:
        if request.query_params.get("wait") in ("1", "true"):
            return True
        if request.query_params.get("async") in ("1", "true"):
            return False
        if os.environ.get("BSL_TEST_ISOLATION") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
            return False
        ua = (request.headers.get("user-agent") or "").lower()
        if not ua or "testclient" in ua or "mozilla/" in ua:
            return False
        return True
    except Exception:
        return False


async def _await_handover_ready(timeout_s: float = 18.0) -> bool:
    """Wait asynchronously until `system_handover_exit` signals `_HANDOVER_READY_EVENT`."""
    ev = _hook("_HANDOVER_READY_EVENT", _HANDOVER_READY_EVENT)
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if ev.is_set():
            return True
        await asyncio.sleep(0.04)
    return ev.is_set()


def _spawn_prewarm_handover_restart(port: int = 6969) -> int:
    """Spawn `python -m app.prewarm_handover --old-pid <my_pid> --port <port>` in an
    isolated WMI process tree so the current router stays alive serving :6969 during the
    ~5s module import phase, drains active streams, and hands over [::]:6969 in <15ms.
    Coalesces concurrent restart requests via `.brain/logs/handover-{port}.lock`."""
    import base64 as _b64

    my_pid = os.getpid()
    if os.environ.get("BSL_TEST_ISOLATION") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return my_pid

    _root = _effective_repo_root()
    _lock_dir = os.path.join(_root, ".brain", "logs")
    _handover_lock = os.path.join(_lock_dir, f"handover-{int(port)}.lock")

    with _HANDOVER_SPAWN_LOCK:
        try:
            os.makedirs(_lock_dir, exist_ok=True)
            if os.path.exists(_handover_lock):
                with open(_handover_lock, "r", encoding="utf-8") as _lf:
                    _ldata = _json.loads(_lf.read() or "{}")
                if (
                    int(_ldata.get("old_pid", 0) or 0) == my_pid
                    and (time.time() - float(_ldata.get("ts", 0.0) or 0.0)) < 18.0
                ):
                    return my_pid
        except Exception:
            pass
        try:
            with open(_handover_lock, "w", encoding="utf-8") as _lf:
                _json.dump({"old_pid": my_pid, "ts": time.time(), "port": int(port)}, _lf)
        except Exception:
            pass

    _venv_py = os.path.join(_root, ".venv", "Scripts", "python.exe")
    if not os.path.exists(_venv_py):
        _venv_py = sys.executable

    cmd_line = f'"{_venv_py}" -m app.prewarm_handover --old-pid {my_pid} --port {int(port)}'
    ps_cmd = cmd_line.replace("'", "''")
    ps_cwd = _root.replace("'", "''")
    ps_script = (
        "$s = ([wmiclass]'Win32_ProcessStartup').CreateInstance(); "
        "$s.ShowWindow = 12; "
        f"([wmiclass]'Win32_Process').Create('{ps_cmd}', '{ps_cwd}', $s) | Out-Null"
    )
    encoded = _b64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")

    spawned = False
    if os.name == "nt":
        try:
            res = _subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                cwd=_root,
                capture_output=True,
                timeout=20,
            )
            if res.returncode == 0:
                spawned = True
        except Exception:
            spawned = False

    if not spawned:
        _env = os.environ.copy()
        _env.pop("BSL_HANDOVER_SUPERVISED", None)
        _env.pop("BSL_SUPERVISED", None)
        _flags = (0x08000000 | _subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008) if os.name == "nt" else 0
        _subprocess.Popen(
            [_venv_py, "-m", "app.prewarm_handover", "--old-pid", str(my_pid), "--port", str(int(port))],
            cwd=_root,
            env=_env,
            creationflags=_flags,
            stdout=_subprocess.DEVNULL,
            stderr=_subprocess.DEVNULL,
            stdin=_subprocess.DEVNULL,
            close_fds=True,
        )
    return my_pid


def _collect_router_kill_pids() -> list[int]:
    """Walk UP from our own PID collecting every python/uvicorn ancestor so a
    restart or shutdown terminates the full router process tree (including venv
    stub launcher and watchdog supervisor) without touching external shells."""
    my_pid = os.getpid()
    pid_info = {}
    try:
        wmic = _subprocess.run(
            ["wmic", "process", "get", "ProcessId,ParentProcessId,Name", "/format:csv"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        for row in wmic.stdout.splitlines():
            cols = row.strip().split(",")
            if len(cols) >= 4 and cols[3].strip().isdigit() and cols[2].strip().isdigit():
                pid_v = int(cols[3].strip())
                ppid_v = int(cols[2].strip())
                name_v = cols[1].strip().lower()
                pid_info[pid_v] = (ppid_v, name_v)
    except Exception:
        pid_info = {}
    if not pid_info:
        try:
            ps = _subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    'Get-CimInstance Win32_Process | ForEach-Object { "$($_.ProcessId),$($_.ParentProcessId),$($_.Name)" }',
                ],
                capture_output=True,
                text=True,
                timeout=8,
            )
            for row in ps.stdout.splitlines():
                cols = row.strip().split(",")
                if len(cols) >= 3 and cols[0].strip().isdigit() and cols[1].strip().isdigit():
                    pid_info[int(cols[0].strip())] = (int(cols[1].strip()), cols[2].strip().lower())
        except Exception:
            pass
    kill_pids = [my_pid]
    cur = my_pid
    for _ in range(10):
        entry = pid_info.get(cur)
        if not entry:
            break
        ppid, _name = entry
        parent = pid_info.get(ppid)
        if parent and ("python" in parent[1] or "uvicorn" in parent[1]):
            kill_pids.append(ppid)
            cur = ppid
        else:
            break
    return kill_pids


@system_router.post("/api/version/restart")
async def restart_server(request: Request):
    """Restart the BSL Router server process via zero-downtime pre-warmed socket handover."""
    try:
        _audit = _Path(".brain/logs/restart_audit.log")
        _audit.parent.mkdir(parents=True, exist_ok=True)
        _ua = request.headers.get("user-agent", "?")
        with open(_audit, "a", encoding="utf-8") as _fh:
            _fh.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} RESTART client="
                f"{request.client.host if request.client else '?'} ua={_ua[:80]}\n"
            )
    except Exception:
        pass

    _port = 6969
    try:
        _cfg_port = (_effective_config() or {}).get("server", {}).get("port")
        if isinstance(_cfg_port, int) and _cfg_port > 0:
            _port = _cfg_port
    except Exception:
        pass

    _waiting = _hook("active_stream_count", active_stream_count)()
    spawn_fn = _hook("_spawn_prewarm_handover_restart", _spawn_prewarm_handover_restart)
    old_pid = os.getpid()
    if _should_wait_for_handover_sync(request):
        _threading.Thread(target=lambda: spawn_fn(_port), daemon=True).start()
        await _await_handover_ready(timeout_s=18.0)
    else:
        old_pid = spawn_fn(_port)
    return {
        "ok": True,
        "mode": "prewarm_handover",
        "old_pid": old_pid,
        "draining": bool(_waiting),
        "active_streams": _waiting,
    }


@system_router.post("/api/system/handover-exit")
async def system_handover_exit(request: Request):
    """Loopback-only clean exit endpoint invoked by `app.prewarm_handover` once the new
    router instance has finished `config.load()` and drained all active streams."""
    client_host = (request.client.host if request.client else "") or ""
    if client_host not in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1", "testclient"):
        return JSONResponse({"error": "Forbidden"}, status_code=403)

    expected_pid_raw = (request.query_params.get("expected_pid") or "").strip()
    if not expected_pid_raw.isdigit() or int(expected_pid_raw) != os.getpid():
        return JSONResponse(
            {
                "ok": False,
                "error": "pid_mismatch",
                "current_pid": os.getpid(),
                "expected_pid": int(expected_pid_raw) if expected_pid_raw.isdigit() else None,
            },
            status_code=409,
        )

    _hook("_HANDOVER_READY_EVENT", _HANDOVER_READY_EVENT).set()
    if os.environ.get("BSL_TEST_ISOLATION") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return JSONResponse({"ok": True, "exiting_pid": os.getpid(), "isolated": True})

    def _do_clean_handover_exit():
        time.sleep(0.06)
        try:
            _root = _effective_repo_root()
            _port = 6969
            try:
                _cfg_port = (_effective_config() or {}).get("server", {}).get("port")
                if isinstance(_cfg_port, int) and _cfg_port > 0:
                    _port = _cfg_port
            except Exception:
                pass
            _lock = os.path.join(_root, ".brain", "logs", f"router-{_port}.lock")
            if os.path.exists(_lock):
                os.unlink(_lock)
        except Exception:
            pass
        os._exit(0)

    _threading.Thread(target=_do_clean_handover_exit, daemon=True).start()
    return JSONResponse({"ok": True, "exiting_pid": os.getpid()})


@system_router.post("/api/system/restart")
async def system_restart(request: Request):
    """Restart the BSL Router backend via zero-downtime pre-warmed socket handover
    so active Blacksand Code streams and loopback connections never drop."""
    try:
        _audit = _Path(".brain/logs/restart_audit.log")
        _audit.parent.mkdir(parents=True, exist_ok=True)
        _ua = request.headers.get("user-agent", "?")
        with open(_audit, "a", encoding="utf-8") as _fh:
            _fh.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} SYSTEM_RESTART client="
                f"{request.client.host if request.client else '?'} ua={_ua[:80]}\n"
            )
    except Exception:
        pass
    if _hook("_is_admin_auth_enabled", _is_admin_auth_enabled)():
        session_token = request.cookies.get("bsl_admin_session")
        if not _hook("_is_valid_admin_session", _is_valid_admin_session)(session_token):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)

    _port = 6969
    try:
        _cfg_port = (_effective_config() or {}).get("server", {}).get("port")
        if isinstance(_cfg_port, int) and _cfg_port > 0:
            _port = _cfg_port
    except Exception:
        pass

    spawn_fn = _hook("_spawn_prewarm_handover_restart", _spawn_prewarm_handover_restart)
    old_pid = os.getpid()
    _threading.Thread(target=lambda: spawn_fn(_port), daemon=True).start()
    if _should_wait_for_handover_sync(request):
        await _await_handover_ready(timeout_s=18.0)
    return JSONResponse({
        "status": "restarting",
        "mode": "prewarm_handover",
        "old_pid": old_pid,
        "active_streams": _hook("active_stream_count", active_stream_count)(),
        "message": "BSL Router is pre-warming replacement instance (zero-downtime handover).",
    })


@system_router.post("/api/system/shutdown")
async def system_shutdown(request: Request):
    """Shutdown the BSL Router backend process safely.

    Only kills the current Python process (uvicorn worker). Does NOT
    touch sibling applications, MITM proxy, or any other processes.
    When invoked by an IDE agent CLI tool without `?confirm_offline=1`, converts
    into a zero-downtime pre-warmed handover so the IDE's next turn does not
    fail with ECONNREFUSED.
    """
    try:
        _audit = _Path(".brain/logs/restart_audit.log")
        _audit.parent.mkdir(parents=True, exist_ok=True)
        _ua = request.headers.get("user-agent", "?")
        with open(_audit, "a", encoding="utf-8") as _fh:
            _fh.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} SHUTDOWN client="
                f"{request.client.host if request.client else '?'} ua={_ua[:80]}\n"
            )
    except Exception:
        pass
    if _hook("_is_admin_auth_enabled", _is_admin_auth_enabled)():
        session_token = request.cookies.get("bsl_admin_session")
        if not _hook("_is_valid_admin_session", _is_valid_admin_session)(session_token):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)

    if os.environ.get("BSL_TEST_ISOLATION") == "1" or "PYTEST_CURRENT_TEST" in os.environ:
        return JSONResponse({"status": "shutting_down", "isolated": True, "message": "BSL Router shutdown isolated in test mode."})

    if request.query_params.get("confirm_offline") not in ("1", "true") and _should_wait_for_handover_sync(request):
        _port = 6969
        try:
            _cfg_port = (_effective_config() or {}).get("server", {}).get("port")
            if isinstance(_cfg_port, int) and _cfg_port > 0:
                _port = _cfg_port
        except Exception:
            pass
        spawn_fn = _hook("_spawn_prewarm_handover_restart", _spawn_prewarm_handover_restart)
        old_pid = os.getpid()
        _threading.Thread(target=lambda: spawn_fn(_port), daemon=True).start()
        await _await_handover_ready(timeout_s=18.0)
        return JSONResponse({
            "status": "shutting_down",
            "mode": "prewarm_handover_protected",
            "old_pid": old_pid,
            "message": "Old BSL Router PID stopped via zero-downtime handover to protect active IDE session.",
        })

    def _delayed_shutdown():
        time.sleep(1.0)
        import tempfile as _tempfile

        kill_pids = _collect_router_kill_pids()
        bat_path = os.path.join(_tempfile.gettempdir(), "bsl_kill.bat")
        try:
            with open(bat_path, "w", encoding="utf-8") as f:
                f.write("@echo off\n")
                f.write("timeout /t 1 /nobreak >nul\n")
                f.write(f"taskkill /F /T /PID {kill_pids[-1]} 2>nul\n")
                for pid in kill_pids:
                    f.write(f"taskkill /F /PID {pid} 2>nul\n")
                f.write('del "%~f0"\n')
            _subprocess.Popen(
                ["cmd", "/c", bat_path],
                creationflags=0x08000000,  # CREATE_NO_WINDOW
                stdout=_subprocess.DEVNULL,
                stderr=_subprocess.DEVNULL,
                stdin=_subprocess.DEVNULL,
            )
        except Exception:
            pass

        os._exit(0)

    _threading.Thread(target=_delayed_shutdown, daemon=True).start()
    return JSONResponse({"status": "shutting_down", "message": "BSL Router is shutting down."})


# ── Cloudflare Tunnel & Tailscale ────────────────────────────────────────────

_tunnel_process = None
_tunnel_url: str = ""


@system_router.post("/api/tunnel/cloudflare/start")
async def tunnel_start():
    config = _effective_config()
    global _tunnel_process, _tunnel_url
    if _tunnel_process and _tunnel_process.poll() is None:
        return JSONResponse({"ok": True, "url": _tunnel_url, "already_running": True})
    try:
        port = config.get("server", {}).get("port", 6969)
        _tunnel_process = _subprocess.Popen(
            ["cloudflared", "tunnel", "--url", f"http://localhost:{port}"],
            stdout=_subprocess.PIPE,
            stderr=_subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        _tunnel_url = ""
        for _ in range(60):  # up to ~60 lines
            line = _tunnel_process.stdout.readline()
            if not line:
                break
            match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if match:
                _tunnel_url = match.group(0)
                break
        if not _tunnel_url:
            return JSONResponse({"ok": False, "error": "Tunnel started but URL not detected yet. Check cloudflared is installed."})
        return JSONResponse({"ok": True, "url": _tunnel_url})
    except FileNotFoundError:
        return JSONResponse(
            {"ok": False, "error": "cloudflared not found. Install from: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"},
            status_code=500,
        )
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@system_router.post("/api/tunnel/cloudflare/stop")
async def tunnel_stop():
    global _tunnel_process, _tunnel_url
    if _tunnel_process:
        _tunnel_process.terminate()
        _tunnel_process = None
        _tunnel_url = ""
    return JSONResponse({"ok": True})


@system_router.get("/api/tunnel/cloudflare/status")
async def tunnel_status():
    running = _tunnel_process is not None and _tunnel_process.poll() is None
    return JSONResponse({"running": running, "url": _tunnel_url if running else ""})


@system_router.get("/api/tunnel/tailscale/status")
async def tailscale_status():
    """Get Tailscale status and this machine's Tailscale IP/hostname."""
    config = _effective_config()
    try:
        result = _subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return JSONResponse({"ok": False, "error": "Tailscale not running or not installed."})
        data = _json.loads(result.stdout)
        port = config.get("server", {}).get("port", 6969)
        self_node = data.get("Self", {})
        ts_ip = (self_node.get("TailscaleIPs") or [""])[0]
        hostname = self_node.get("DNSName", "").rstrip(".")
        url = f"http://{hostname}:{port}/v1" if hostname else (f"http://{ts_ip}:{port}/v1" if ts_ip else "")
        return JSONResponse({"ok": True, "ip": ts_ip, "hostname": hostname, "url": url})
    except FileNotFoundError:
        return JSONResponse({"ok": False, "error": "Tailscale CLI not found."})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)})
