"""MITM proxy status, hosts reconciliation, watchdog, and lifecycle routes (Phase 3 Step 3.1).

Extracted from ``app/main.py`` with late attribute dispatch against ``app.main``
so existing monkeypatch tests in ``app/tests/test_mitm_lifecycle.py`` continue
to intercept helpers transparently without modifying test mocks.
"""
from __future__ import annotations

import asyncio
import json
import os as _os
import platform as _platform
import re
import subprocess as _subprocess
import sys
import threading as _threading
import time
from typing import Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.config_state import get_config as cs_get_config
from app.models import MitmRuntimeStatus

mitm_router = APIRouter()


def _hook(name: str, fallback):
    main_mod = sys.modules.get("app.main")
    if main_mod is not None and hasattr(main_mod, name):
        return getattr(main_mod, name)
    return fallback


def _mitmproxy_cert_path() -> str:
    home = _os.path.expanduser("~")
    return _os.path.join(home, ".mitmproxy", "mitmproxy-ca-cert.pem")


def _project_root() -> str:
    return _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


def _classify_mitm_owner(process: dict) -> dict:
    """Return safe listener diagnostics with fail-closed BSL classification."""
    pid = int(process.get("ProcessId") or process.get("pid") or 0)
    name = str(process.get("Name") or process.get("name") or "unknown")
    lowered_name = name.lower()
    command_line = str(process.get("CommandLine") or "").lower()
    executable_path = str(process.get("ExecutablePath") or "").lower()
    evidence = f"{command_line} {executable_path}"
    root_fn = _hook("_project_root", _project_root)
    root = (root_fn() if callable(root_fn) else str(root_fn)).lower()

    is_node = lowered_name in {"node", "node.exe"}
    is_mitmdump = lowered_name in {"mitmdump", "mitmdump.exe"}
    is_python = lowered_name in {"python", "python.exe", "pythonw", "pythonw.exe"}
    root_variants = {root, root.replace("\\", "/")}
    attributable = any(candidate in evidence for candidate in root_variants) and (
        "mitmdump" in evidence or "app\\mitm.py" in evidence or "app/mitm.py" in evidence
    )

    # Elevated process metadata can be unreadable. The dedicated mitmdump process
    # name is then accepted as the narrow fallback; generic Python remains
    # unverified and therefore non-BSL.
    metadata_available = bool(command_line.strip() or executable_path.strip())
    is_bsl_mitm = bool(
        not is_node and (
            (is_mitmdump and (attributable or not metadata_available))
            or (is_python and attributable)
        )
    )
    parent_pid = int(process.get("ParentProcessId") or process.get("parent_pid") or 0) or None
    parent_chain = process.get("ParentChain") or process.get("parent_chain") or []
    return {
        "pid": pid,
        "name": name,
        "parent_pid": parent_pid,
        "parent_chain": parent_chain if isinstance(parent_chain, list) else [],
        "is_bsl_mitm": is_bsl_mitm,
    }


def _listener_owners(port: int) -> list:
    """Return unique process owners listening on a Windows TCP port.

    Inspection failures are raised so callers cannot confuse an unknown state
    with an empty port.
    """
    script = (
        f"$pids = @(Get-NetTCPConnection -State Listen -ErrorAction Stop | "
        f"Where-Object {{ $_.LocalPort -eq {int(port)} }} | "
        "Select-Object -ExpandProperty OwningProcess -Unique); "
        "$items = foreach ($pidValue in $pids) { "
        "$proc = Get-CimInstance Win32_Process -Filter \"ProcessId=$pidValue\" -ErrorAction SilentlyContinue; "
        "$chain = @(); $cursor = $proc; $depth = 0; "
        "while ($cursor -and $cursor.ParentProcessId -gt 0 -and $depth -lt 8) { "
        "$parent = Get-CimInstance Win32_Process -Filter \"ProcessId=$($cursor.ParentProcessId)\" -ErrorAction SilentlyContinue; "
        "if (-not $parent) { break }; "
        "$chain += [pscustomobject]@{ pid=[int]$parent.ProcessId; name=$parent.Name }; "
        "$cursor = $parent; $depth++ }; "
        "if ($proc) { [pscustomobject]@{ ProcessId=[int]$proc.ProcessId; Name=$proc.Name; "
        "ParentProcessId=[int]$proc.ParentProcessId; ParentChain=@($chain); "
        "ExecutablePath=$proc.ExecutablePath; CommandLine=$proc.CommandLine } } "
        "else { [pscustomobject]@{ ProcessId=[int]$pidValue; Name='unknown'; ParentProcessId=$null; ParentChain=@(); ExecutablePath=$null; CommandLine=$null } } }; "
        "ConvertTo-Json -InputObject @($items) -Depth 5 -Compress"
    )
    try:
        result = _subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        raise RuntimeError(f"Port {port} inspection failed: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "PowerShell returned no diagnostics").strip()
        raise RuntimeError(f"Port {port} inspection failed: {detail[:600]}")
    try:
        raw = json.loads(result.stdout.strip() or "[]")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Port {port} inspection returned invalid JSON") from exc
    processes = raw if isinstance(raw, list) else [raw]
    classify_fn = _hook("_classify_mitm_owner", _classify_mitm_owner)
    owners = {}
    for process in processes:
        owner = classify_fn(process)
        if owner["pid"] > 0:
            owners[owner["pid"]] = owner
    return list(owners.values())


_MITM_SUPERVISOR_LOCK = _threading.Lock()
_MITM_SUPERVISOR = {
    "desired_running": False,
    "tracked_pid": None,
    "last_state": None,
    "events": [],
}


def _record_mitm_transition(previous: Optional[str], current: str, runtime: dict) -> Optional[str]:
    if previous == current:
        return None
    transition = f"{previous or 'initial'}->{current}"
    _MITM_SUPERVISOR["events"].append({
        "ts": time.time(),
        "transition": transition,
        "owners": [{"pid": owner["pid"], "name": owner["name"]} for owner in runtime.get("owners", [])],
    })
    _MITM_SUPERVISOR["events"] = _MITM_SUPERVISOR["events"][-20:]
    return transition


def _reconcile_mitm_runtime(runtime: dict) -> dict:
    """Passively reconcile observed owners against the last verified BSL PID."""
    with _MITM_SUPERVISOR_LOCK:
        desired = bool(_MITM_SUPERVISOR["desired_running"])
        tracked_pid = _MITM_SUPERVISOR["tracked_pid"]
        bsl_pids = [owner["pid"] for owner in runtime.get("owners", []) if owner.get("is_bsl_mitm")]
        exclusive = bool(runtime.get("server")) and runtime.get("conflict") is False and len(bsl_pids) == 1
        tracked_owned = exclusive and (tracked_pid is None or tracked_pid == bsl_pids[0])
        ownership_lost = desired and not tracked_owned and runtime.get("state") != "unknown"

        if runtime.get("state") == "unknown":
            state = "unknown"
        elif tracked_owned:
            state = "owned"
        elif ownership_lost:
            state = "ownership-lost"
        elif runtime.get("port_occupied"):
            state = "foreign-owned"
        else:
            state = "stopped"

        previous = _MITM_SUPERVISOR["last_state"]
        transition = _record_mitm_transition(previous, state, runtime)
        _MITM_SUPERVISOR["last_state"] = state
        return {
            **runtime,
            "state": state,
            "desired_running": desired,
            "tracked_pid": tracked_pid,
            "ownership_verified": tracked_owned,
            "ownership_lost": ownership_lost,
            "transition": transition,
            "observed_at": time.time(),
            "lifecycle_events": list(_MITM_SUPERVISOR["events"]),
        }


def _set_mitm_supervisor_target(desired_running: bool, runtime: dict) -> dict:
    with _MITM_SUPERVISOR_LOCK:
        _MITM_SUPERVISOR["desired_running"] = desired_running
        bsl_pids = [owner["pid"] for owner in runtime.get("owners", []) if owner.get("is_bsl_mitm")]
        _MITM_SUPERVISOR["tracked_pid"] = bsl_pids[0] if desired_running and len(bsl_pids) == 1 else None
    return _reconcile_mitm_runtime(runtime)


def _mitm_runtime_status(port: Optional[int] = None) -> dict:
    config = _hook("cs_get_config", cs_get_config)()
    mitm_port = int(port if port is not None else config.get("mitm_port", 443))
    try:
        owners = _hook("_listener_owners", _listener_owners)(mitm_port)
    except Exception as exc:
        return {
            "state": "unknown",
            "inspection_error": str(exc),
            "server": False,
            "port_occupied": None,
            "owners": [],
            "conflict": None,
            "port": mitm_port,
        }
    server = any(owner["is_bsl_mitm"] for owner in owners)
    non_bsl_present = any(not owner["is_bsl_mitm"] for owner in owners)
    return {
        "state": "running" if server else ("occupied" if owners else "stopped"),
        "inspection_error": None,
        "server": server,
        "port_occupied": bool(owners),
        "owners": owners,
        "conflict": bool(owners) and (not server or non_bsl_present),
        "port": mitm_port,
    }


def _is_cert_trusted_windows() -> bool:
    """Check if the mitmproxy CA cert is installed in the Windows trust store."""
    try:
        result = _subprocess.run(
            ["certutil", "-verifystore", "Root", "mitmproxy"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0
    except Exception:
        return False


@mitm_router.get("/api/mitm/status")
async def mitm_status():
    status_fn = _hook("_mitm_runtime_status", _mitm_runtime_status)
    trust_fn = _hook("_is_cert_trusted_windows", _is_cert_trusted_windows)
    cert_fn = _hook("_mitmproxy_cert_path", _mitmproxy_cert_path)
    runtime, cert_trusted = await asyncio.gather(
        asyncio.to_thread(status_fn),
        asyncio.to_thread(trust_fn) if _platform.system() == "Windows" else asyncio.to_thread(lambda: _os.path.exists(cert_fn())),
    )
    cert_path = cert_fn()
    cert_exists = _os.path.exists(cert_path)
    runtime = _hook("_reconcile_mitm_runtime", _reconcile_mitm_runtime)(runtime)
    validated = MitmRuntimeStatus.model_validate(runtime).model_dump()
    return JSONResponse({
        "cert": cert_exists,
        "trusted": cert_trusted,
        "cert_path": cert_path,
        **validated,
    })


# ─── Hosts File Auto-Edit ─────────────────────────────────────────────────────

HOSTS_PATH = r"C:\Windows\System32\drivers\etc\hosts" if _platform.system() == "Windows" else "/etc/hosts"

AG_INTERCEPT_DOMAINS = ["daily-cloudcode-pa.googleapis.com"]
BSL_HOSTS_TAG = "# bsl-router"


def _reconcile_hosts_from_status(_status: dict) -> str:
    """Decide and apply the Antigravity hosts hijack from a MITM runtime status.

    INVARIANT (see lifespan boot block): the hijack exists iff a verified BSL
    MITM listener is alive. ``inspection_error`` is treated as INCONCLUSIVE -- a
    transient probe failure must not strip a valid hijack, so when the probe
    errored we leave the hosts file untouched and report that explicitly.
    """
    if _status.get("inspection_error"):
        return (
            f"inspection inconclusive ({_status['inspection_error']}); "
            "hosts unchanged"
        )
    _mitm_live = bool(_status.get("server", False))
    return _hook("_sync_antigravity_hosts", _sync_antigravity_hosts)(_mitm_live)


def _sync_antigravity_hosts(present: bool) -> str:
    """Reconcile the hosts file so the Antigravity intercept hijack matches ``present``."""
    hosts_path = _hook("HOSTS_PATH", HOSTS_PATH)
    try:
        with open(hosts_path, "r") as handle:
            lines = handle.readlines()
    except PermissionError:
        return "permission_denied"
    except Exception as exc:
        return f"error:{exc}"

    if present:
        mapped = {
            ln.split()[1]
            for ln in lines
            if ln.strip() and not ln.startswith("#") and len(ln.split()) >= 2
        }
        to_add = [d for d in AG_INTERCEPT_DOMAINS if d not in mapped]
        if not to_add:
            return "already_present"
        for domain in to_add:
            lines.append(f"127.0.0.1 {domain} {BSL_HOSTS_TAG}\n")
        note = f"added:{','.join(to_add)}"
    else:
        kept = [
            ln for ln in lines
            if not (BSL_HOSTS_TAG in ln and any(d in ln for d in AG_INTERCEPT_DOMAINS))
        ]
        removed = len(lines) - len(kept)
        if removed == 0:
            return "already_absent"
        lines = kept
        note = f"removed:{removed}"

    try:
        with open(hosts_path, "w") as handle:
            handle.writelines(lines)
        return note
    except PermissionError:
        return "permission_denied"
    except Exception as exc:
        return f"error:{exc}"


@mitm_router.post("/api/mitm/hosts")
async def edit_hosts(request: Request):
    """Add or remove hosts file entries for a given IDE's domains."""
    hosts_path = _hook("HOSTS_PATH", HOSTS_PATH)
    try:
        body = await request.json()
        ide = body.get("ide")  # "antigravity" | "copilot" | "kiro"
        action = body.get("action", "add")  # "add" | "remove"

        IDE_DOMAINS = {
            "antigravity": ["daily-cloudcode-pa.googleapis.com"],
            "copilot": ["api.individual.githubcopilot.com"],
            "kiro": [
                "runtime.us-east-1.kiro.dev",
                "q.us-east-1.amazonaws.com",
                "codewhisperer.us-east-1.amazonaws.com",
            ],
        }
        domains = IDE_DOMAINS.get(ide)
        if not domains:
            return JSONResponse({"ok": False, "error": f"Unknown IDE: {ide}"}, status_code=400)

        try:
            with open(hosts_path, "r") as f:
                lines = f.readlines()
        except PermissionError:
            return JSONResponse(
                {"ok": False, "error": "Permission denied — run BSL Router as Administrator to edit hosts file."},
                status_code=403,
            )

        BSL_TAG = "# bsl-router"
        modified = False

        if action == "add":
            existing = {
                line.split()[1]
                for line in lines
                if line.strip() and not line.startswith("#") and len(line.split()) >= 2
            }
            for domain in domains:
                if domain not in existing:
                    lines.append(f"127.0.0.1 {domain} {BSL_TAG}\n")
                    modified = True
        elif action == "remove":
            original_len = len(lines)
            lines = [l for l in lines if not (BSL_TAG in l and any(d in l for d in domains))]
            if len(lines) != original_len:
                modified = True

        if not modified:
            return JSONResponse({"ok": True, "domains": domains, "action": action, "note": "already present"})

        try:
            with open(hosts_path, "w") as f:
                f.writelines(lines)
            return JSONResponse({"ok": True, "domains": domains, "action": action})
        except PermissionError:
            return JSONResponse(
                {"ok": False, "error": "Permission denied — run BSL Router as Administrator."},
                status_code=403,
            )

    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


# ─── MITM Process Lifecycle (verified via bslrouter.ps1) ──────────────────────

_MITM_LAUNCH_TIMEOUT_SECONDS = 45
_MITM_VERIFY_TIMEOUT_SECONDS = 8.0
_MITM_VERIFY_INTERVAL_SECONDS = 0.25
_MITM_LIFECYCLE_LOCK = asyncio.Lock()


def _mitm_launcher_path() -> str:
    root_fn = _hook("_project_root", _project_root)
    root = root_fn() if callable(root_fn) else str(root_fn)
    return _os.path.join(root, "scripts", "bslrouter.ps1")


def _mitm_is_admin() -> bool:
    """Return whether this API process can safely control the privileged port."""
    if _platform.system() != "Windows":
        return True
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _run_mitm_launcher(action: str, *extra_args):
    """Run the PowerShell lifecycle command without inheriting its output pipes.

    `Start-Process -Background` returns after it launches mitmdump, but Windows
    descendants can retain inherited capture handles. Waiting on `communicate()`
    would then wait for the long-lived proxy rather than the bounded launcher.
    Temporary files preserve staged launcher diagnostics without that pipe leak.
    """
    import tempfile

    launcher = _hook("_mitm_launcher_path", _mitm_launcher_path)()
    if not _os.path.exists(launcher):
        raise FileNotFoundError(f"Launcher not found: {launcher}")
    cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
        "-File", launcher, action, "-Mitm",
    ]
    if extra_args:
        cmd.extend(extra_args)
    if action in {"start", "restart"}:
        cmd.append("-Background")
    root_fn = _hook("_project_root", _project_root)
    root = root_fn() if callable(root_fn) else str(root_fn)
    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stdout_file,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr_file,
    ):
        process = _subprocess.Popen(
            cmd,
            cwd=root,
            stdout=stdout_file,
            stderr=stderr_file,
            creationflags=0x08000000 if _platform.system() == "Windows" else 0,
        )
        try:
            returncode = process.wait(timeout=_MITM_LAUNCH_TIMEOUT_SECONDS)
        except _subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=5)
            except _subprocess.TimeoutExpired:
                pass
            raise
        stdout_file.seek(0)
        stderr_file.seek(0)
        return _subprocess.CompletedProcess(
            cmd,
            returncode,
            stdout=stdout_file.read(),
            stderr=stderr_file.read(),
        )


def _poll_mitm_runtime(expected_running: bool) -> dict:
    status_fn = _hook("_mitm_runtime_status", _mitm_runtime_status)
    deadline = time.monotonic() + _MITM_VERIFY_TIMEOUT_SECONDS
    status = status_fn()
    while time.monotonic() < deadline:
        if status["state"] == "unknown":
            return status
        verified = status["server"] and not status["conflict"] if expected_running else not status["port_occupied"]
        if verified:
            return status
        time.sleep(_MITM_VERIFY_INTERVAL_SECONDS)
        status = status_fn()
    return status


def _stage_error(code: str, message: str, runtime: dict, status_code: int = 500) -> JSONResponse:
    if runtime.get("inspection_error"):
        message = runtime["inspection_error"]
        status_code = 503
    return JSONResponse(
        {"ok": False, "code": code, "error": message, **runtime},
        status_code=status_code,
    )


def _admin_required(runtime: dict) -> JSONResponse:
    return _stage_error(
        "admin_required",
        "MITM lifecycle requires BSL Router to run as Administrator.",
        runtime,
        status_code=403,
    )


def _launcher_failure(result, runtime: dict) -> JSONResponse:
    output = (result.stderr or result.stdout or "MITM launcher failed").strip()
    stage_match = re.search(r"ERROR\[([a-z_]+)\]", output)
    code = stage_match.group(1) if stage_match else (
        "port_not_empty" if runtime.get("port_occupied") else "launch_failed"
    )
    if runtime.get("owners"):
        owner_text = ", ".join(f"{owner['name']} (PID {owner['pid']})" for owner in runtime["owners"])
        output = f"{output} Current owners: {owner_text}"
    return _stage_error(code, output[:1200], runtime)


async def _start_mitm_locked(evict_foreign: bool = False) -> JSONResponse:
    """Clear the MITM port, launch BSL, then verify ownership.

    ``evict_foreign`` is the CONSENT GATE. When False (the watchdog's path) a
    foreign owner of the port — e.g. 9Router's node.exe — is left strictly
    alone: we refuse to start rather than steal the port. Only an explicit user
    action (the Start Integration button) passes True, which forwards
    ``-EvictForeign`` to the launcher and permits eviction.
    """
    status_fn = _hook("_mitm_runtime_status", _mitm_runtime_status)
    is_admin_fn = _hook("_mitm_is_admin", _mitm_is_admin)
    run_launcher_fn = _hook("_run_mitm_launcher", _run_mitm_launcher)
    poll_fn = _hook("_poll_mitm_runtime", _poll_mitm_runtime)
    set_target_fn = _hook("_set_mitm_supervisor_target", _set_mitm_supervisor_target)

    runtime = await asyncio.to_thread(status_fn)
    if runtime.get("inspection_error"):
        return _stage_error("ownership_not_verified", "MITM port state is unknown.", runtime)

    if runtime["server"] and not runtime["conflict"]:
        runtime = await asyncio.to_thread(set_target_fn, True, runtime)
        return JSONResponse({"ok": True, "message": "BSL MITM already verified running.", **runtime})

    # Admin gate FIRST: never kill anything we cannot restart (audit F6).
    if not is_admin_fn():
        return _admin_required(runtime)

    # Consent gate: never evict a foreign proxy without an explicit user action.
    if not evict_foreign:
        foreign = [o for o in runtime.get("owners") or [] if not o.get("is_bsl_mitm")]
        if foreign:
            names = ", ".join(f"{o.get('name')}({o.get('pid')})" for o in foreign)
            return _stage_error(
                "foreign_owner_present",
                f"Port {runtime.get('port')} is held by another process ({names}). "
                "Refusing to evict it without explicit consent. "
                "Press Start Integration to take over.",
                runtime,
                status_code=409,
            )

    with _MITM_SUPERVISOR_LOCK:
        prior_desired = bool(_MITM_SUPERVISOR["desired_running"])
        prior_tracked = _MITM_SUPERVISOR["tracked_pid"]

    def _restore_supervisor() -> None:
        with _MITM_SUPERVISOR_LOCK:
            _MITM_SUPERVISOR["desired_running"] = prior_desired
            _MITM_SUPERVISOR["tracked_pid"] = prior_tracked

    if evict_foreign and runtime.get("port_occupied"):
        from app.utils import mitm_kill as _mitm_kill_mod
        kill_ok, kill_detail = await asyncio.to_thread(
            _mitm_kill_mod.force_kill_mitm_port, runtime.get("port", 443)
        )
        if not kill_ok:
            _restore_supervisor()
            verified = await asyncio.to_thread(status_fn)
            return _stage_error(
                "kill_failed",
                f"Could not clear port {runtime.get('port', 443)} before starting MITM: {kill_detail}",
                verified,
            )
        runtime = await asyncio.to_thread(status_fn)

    try:
        launcher_args = ("-EvictForeign",) if evict_foreign else ()
        result = await asyncio.to_thread(run_launcher_fn, "start", *launcher_args)
        if result.returncode != 0:
            _restore_supervisor()
            verified = await asyncio.to_thread(status_fn)
            return _launcher_failure(result, verified)
        verified = await asyncio.to_thread(poll_fn, True)
        if not verified["server"] or verified["conflict"]:
            _restore_supervisor()
            return _stage_error(
                "ownership_not_verified",
                "BSL MITM did not acquire exclusive ownership of the configured port.",
                verified,
            )
        verified = await asyncio.to_thread(set_target_fn, True, verified)
        return JSONResponse({"ok": True, "message": "BSL MITM verified running.", **verified})
    except _subprocess.TimeoutExpired:
        _restore_supervisor()
        verified = await asyncio.to_thread(status_fn)
        return _stage_error("launch_failed", "MITM launcher timed out.", verified)
    except Exception as exc:
        _restore_supervisor()
        verified = await asyncio.to_thread(status_fn)
        return _stage_error("launch_failed", str(exc), verified)


async def _mitm_watchdog_loop():
    """Background task: restart BSL's OWN mitmdump if it dies.

    HARD RULE: the watchdog NEVER takes the MITM port away from another
    process. If a foreign proxy (e.g. 9Router's node.exe) owns the port, the
    watchdog stands down and clears ``desired_running`` so it stops contending
    every 5 seconds. Only an explicit user action (the Start Integration
    button, which calls ``/api/mitm/start``) may evict a foreign owner.
    """
    _WATCHDOG_INTERVAL = 5  # seconds between checks
    print("[MitmWatchdog] started", flush=True)
    while True:
        try:
            await asyncio.sleep(_WATCHDOG_INTERVAL)
            with _MITM_SUPERVISOR_LOCK:
                desired = bool(_MITM_SUPERVISOR.get("desired_running", False))
            if not desired:
                continue
            status_fn = _hook("_mitm_runtime_status", _mitm_runtime_status)
            runtime = await asyncio.to_thread(status_fn)
            if runtime.get("inspection_error"):
                continue  # unknown state: never act on a guess
            if runtime.get("server") and not runtime.get("conflict"):
                continue  # still healthy

            foreign = [
                o for o in runtime.get("owners") or [] if not o.get("is_bsl_mitm")
            ]
            if foreign:
                names = ", ".join(
                    f"{o.get('name')}({o.get('pid')})" for o in foreign
                )
                print(
                    f"[MitmWatchdog] port {runtime.get('port')} is now owned by "
                    f"another process ({names}) — standing down. BSL will NOT "
                    f"reclaim it. Press Start Integration to take over.",
                    flush=True,
                )
                with _MITM_SUPERVISOR_LOCK:
                    _MITM_SUPERVISOR["desired_running"] = False
                    _MITM_SUPERVISOR["tracked_pid"] = None
                continue

            print("[MitmWatchdog] BSL MITM process died — restarting...", flush=True)
            async with _MITM_LIFECYCLE_LOCK:
                await _start_mitm_locked(evict_foreign=False)
        except asyncio.CancelledError:
            print("[MitmWatchdog] cancelled", flush=True)
            break
        except Exception as exc:
            print(f"[MitmWatchdog] error: {exc}", flush=True)


@mitm_router.post("/api/mitm/start")
async def mitm_start():
    """Atomically clear the MITM port, launch BSL, and verify exclusive ownership."""
    async with _MITM_LIFECYCLE_LOCK:
        with _MITM_SUPERVISOR_LOCK:
            _MITM_SUPERVISOR["desired_running"] = False
        return await _start_mitm_locked(evict_foreign=True)


@mitm_router.post("/api/mitm/stop")
async def mitm_stop(force: bool = False):
    """Stop MITM. When force=True, directly kills ALL listeners on the MITM port
    using raw taskkill before the standard stop flow."""
    status_fn = _hook("_mitm_runtime_status", _mitm_runtime_status)
    is_admin_fn = _hook("_mitm_is_admin", _mitm_is_admin)
    run_launcher_fn = _hook("_run_mitm_launcher", _run_mitm_launcher)
    poll_fn = _hook("_poll_mitm_runtime", _poll_mitm_runtime)
    set_target_fn = _hook("_set_mitm_supervisor_target", _set_mitm_supervisor_target)
    sync_hosts_fn = _hook("_sync_antigravity_hosts", _sync_antigravity_hosts)

    async with _MITM_LIFECYCLE_LOCK:
        if force:
            if not is_admin_fn():
                runtime = await asyncio.to_thread(status_fn)
                return _admin_required(runtime)
            with _MITM_SUPERVISOR_LOCK:
                _MITM_SUPERVISOR["desired_running"] = False
                _MITM_SUPERVISOR["tracked_pid"] = None
            from app.utils import mitm_kill as _mitm_kill_mod
            kill_ok, kill_detail = await asyncio.to_thread(_mitm_kill_mod.force_kill_mitm_port)
            if not kill_ok:
                return _stage_error("kill_failed", f"Could not force-kill port: {kill_detail}", {})

        runtime = await asyncio.to_thread(status_fn)
        if runtime.get("inspection_error"):
            return _stage_error("ownership_not_verified", "MITM port state is unknown.", runtime)
        if not runtime["port_occupied"]:
            runtime = await asyncio.to_thread(set_target_fn, False, runtime)
            hosts_note = await asyncio.to_thread(sync_hosts_fn, False)
            return JSONResponse({
                "ok": True,
                "message": "MITM port verified empty.",
                "hosts": hosts_note,
                **runtime,
            })
        if (runtime["conflict"] or not runtime["server"]) and not force:
            return _stage_error(
                "ownership_not_verified",
                "Stop requires exclusive verified BSL MITM ownership of the configured port.",
                runtime,
            )
        if not is_admin_fn():
            return _admin_required(runtime)

        try:
            args = ("stop", "-ForceKill") if force else ("stop",)
            result = await asyncio.to_thread(run_launcher_fn, *args)
            verified = await asyncio.to_thread(poll_fn, False)
            if result.returncode != 0:
                return _launcher_failure(result, verified)
            if verified["port_occupied"] is not False:
                return _stage_error(
                    "port_not_empty",
                    "Configured MITM port still has listener processes after stop.",
                    verified,
                )
            verified = await asyncio.to_thread(set_target_fn, False, verified)
            hosts_note = await asyncio.to_thread(sync_hosts_fn, False)
            return JSONResponse({
                "ok": True,
                "message": "MITM port verified empty.",
                "hosts": hosts_note,
                **verified,
            })
        except _subprocess.TimeoutExpired:
            verified = await asyncio.to_thread(status_fn)
            return _stage_error("kill_failed", "MITM stop launcher timed out.", verified)
        except Exception as exc:
            verified = await asyncio.to_thread(status_fn)
            return _stage_error("kill_failed", str(exc), verified)
