"""Shared fixtures for the BSL Router test suite.

Exists to close an isolation hole found by the 2026-08-30 capture-log audit.

The inbound capture logger keeps MODULE-GLOBAL state (`main._capture_queue`
plus the four log path constants). Two consequences made the suite unsafe:

1. **Production log pollution.** Any test that boots the FastAPI lifespan
   (`TestClient(main.app)`) spawns the real `_capture_writer_task`, and any test
   that drives the Antigravity request path enqueues real records. Because the
   writer drains through `asyncio.to_thread` *after* the test function returns,
   per-test `monkeypatch.setattr(builtins, "open", ...)` guards cannot intercept
   it — the write happens once the patch is already undone. Verified by deleting
   `.brain/logs/antigravity_inbound.jsonl`, running the suite with no live
   traffic, and watching the file come back.

2. **Order-dependent failure.** `_capture_queue` survives between tests, so
   `test_capture_line_direct_write_fallback_no_running_loop` passed in isolation
   and failed in a full-suite run, where an earlier test had left a populated
   queue in the module global.

A second member of the same class surfaced in the 2026-09-12 CI mirror: the
in-flight usage registry (observability._INFLIGHT_REQUESTS) is also a module
global. Any test that boots the lifespan and drives a request path can
register an in-flight entry whose completion never fires (the fake upstream
aborts mid-flight), and that entry then leaks into every later test file —
test_usage_inflight's exact counts asserted against a registry already
holding six foreign requests.

The autouse fixture below fixes the class of bug rather than the known
instances: no test can reach the real log directory, no test inherits queue
state from another, and no test inherits in-flight registry state either. Modules that need their own paths (e.g.
`test_capture_log_rotation.py`) still monkeypatch on top of this — their patch
is applied later and therefore wins.
"""
import atexit
import os
import shutil
import sys
import tempfile

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO_ROOT)

# ---------------------------------------------------------------------------
# Bug 3 (2026-09-29): config.yaml WRITE isolation -- the reason this bug was
# "fixed twice" and kept coming back.
#
# _persist_config_snapshot resolved its target as the BARE relative string
# "config.yaml", i.e. against the process CWD. pytest is launched from the repo
# root, so the suite read AND WROTE the live production config: load_config()'s
# dedup loop marks the config dirty, _replace_runtime_config persists it, and
# 36+ TestClient(main.app) boots across 10 test files each replayed that cycle.
# Measured effect: the live 536 KB config rewriting itself mid-run, rotating
# away its own .bak recovery snapshots, and re-seeding the duplicate rows the
# fix had just removed. Every "green suite" was therefore evidence about a
# config the suite was concurrently mutating.
#
# app.main now resolves the path ONCE at import time from BSL_CONFIG_PATH, so
# the env var must be set BEFORE this import. That also covers subprocess-based
# tests (the migration-script test), which a monkeypatched module attribute
# cannot reach.
# ---------------------------------------------------------------------------
_TEST_CONFIG_DIR = tempfile.mkdtemp(prefix="bsl-test-config-")
_TEST_CONFIG_PATH = os.path.join(_TEST_CONFIG_DIR, "config.yaml")
_TEST_STATE_DB_PATH = os.path.join(_TEST_CONFIG_DIR, "bsl_state.db")

_EXAMPLE_PATH = os.path.join(_REPO_ROOT, "config.example.yaml")
_LIVE_CONFIG_PATH = os.path.join(_REPO_ROOT, "config.yaml")
if os.path.exists(_LIVE_CONFIG_PATH):
    # Prefer the live shape (many providers, encrypted keys) so tests exercise
    # realistic dedup/rotation paths. Copied once per session, never written back.
    shutil.copyfile(_LIVE_CONFIG_PATH, _TEST_CONFIG_PATH)
elif os.path.exists(_EXAMPLE_PATH):
    shutil.copyfile(_EXAMPLE_PATH, _TEST_CONFIG_PATH)

os.environ["BSL_CONFIG_PATH"] = _TEST_CONFIG_PATH
# Derive default SQLite DB path from BSL_CONFIG_PATH rather than pinning
# BSL_STATE_DB_PATH globally, so tests that monkeypatch BSL_CONFIG_PATH to an
# isolated tmp_path get their own sibling bsl_state.db automatically.
os.environ.pop("BSL_STATE_DB_PATH", None)
os.environ["BSL_TEST_ISOLATION"] = "1"
os.environ.setdefault("BSL_AUTH_BUCKET_INTERVAL", "0")

import app.error_prevention as ep  # noqa: E402
import app.main as main  # noqa: E402
import app.mitm as mitm  # noqa: E402
import app.observability as obs  # noqa: E402
from app.storage.sqlite_store import (  # noqa: E402
    close_state_stores_under,
    reset_state_store_cache,
    resolve_state_db_path,
)

assert main._CONFIG_YAML_PATH == _TEST_CONFIG_PATH, (
    "config isolation FAILED: app.main resolved config.yaml to "
    f"{main._CONFIG_YAML_PATH!r} instead of the test copy {_TEST_CONFIG_PATH!r}. "
    "The suite would read/write the LIVE production config. Refusing to run."
)
assert resolve_state_db_path() == os.path.abspath(_TEST_STATE_DB_PATH), (
    "SQLite state DB isolation FAILED: resolved to "
    f"{resolve_state_db_path()!r} instead of {_TEST_STATE_DB_PATH!r}. "
    "The suite would mutate the LIVE production bsl_state.db. Refusing to run."
)


def _atexit_cleanup_test_config_dir() -> None:
    try:
        reset_state_store_cache()
    except Exception:
        pass
    shutil.rmtree(_TEST_CONFIG_DIR, ignore_errors=True)


atexit.register(_atexit_cleanup_test_config_dir)


@pytest.fixture(autouse=True, scope="session")
def _cleanup_isolated_config():
    """Delete the isolated config copy when the session ends.

    The copy is seeded from the LIVE config.yaml so tests exercise realistic
    provider/connection shapes, which means it carries the same Fernet-encrypted
    credentials. Leaving it behind in %TEMP% would leave a credential-bearing
    config outside the repo, where nothing gitignores it. Removed on teardown.
    """
    yield
    _atexit_cleanup_test_config_dir()


# ---------------------------------------------------------------------------
# Fresh-checkout config seeding (CI green fix, 2026-09-12).
#
# config.yaml is gitignored (live credentials), so a fresh clone — every CI
# runner included — has no config until the documented first-run copy. The
# app refuses to boot without one (init_config raises FileNotFoundError with
# setup guidance), which made every lifespan-booting test fail on CI while
# passing on dev machines that already had a config. Seed config.yaml from
# the tracked example for the duration of the session when it is absent,
# then remove the seed afterwards so the checkout stays pristine. A real
# developer config.yaml is never touched (seed only happens when absent).
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True, scope="session")
def _seed_config_for_fresh_checkouts():
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(repo_root, "config.yaml")
    example_path = os.path.join(repo_root, "config.example.yaml")
    seeded = False
    if not os.path.exists(config_path) and os.path.exists(example_path):
        shutil.copyfile(example_path, config_path)
        seeded = True
    yield
    if seeded:
        try:
            os.remove(config_path)
        except OSError:
            pass


@pytest.fixture(autouse=True, scope="session")
def _neutralize_host_wmi_boot_probes():
    """Keep lifespan boots off the host WMI/PowerShell inspection path.

    The boot-time hosts-hijack reconcile calls ``_mitm_runtime_status()``,
    which shells out to PowerShell ``Get-NetTCPConnection`` /
    ``Get-CimInstance Win32_Process``. On loaded Windows dev boxes a single
    ``Get-NetTCPConnection`` can take >10s (measured 10.5s), blowing the
    pytest.ini 10s per-test budget inside ``TestClient.__enter__`` ->
    ``wait_startup`` and timing out every lifespan-booting test even though
    the code is correct. Tests must not depend on host WMI latency: report a
    verified-empty MITM state with no inspection error, which is exactly the
    fresh-CI shape (no listener, hosts untouched). Tests that exercise the
    real probe monkeypatch it themselves (later patch wins).
    """
    if hasattr(main, "_mitm_runtime_status"):
        _orig = main._mitm_runtime_status
        main._mitm_runtime_status = lambda *a, **k: {
            "server": False,
            "inspection_error": None,
            "listeners": [],
            "desired_running": False,
        }
        yield
        main._mitm_runtime_status = _orig
    else:
        yield


@pytest.fixture(autouse=True)
def _isolate_capture_logs(tmp_path, monkeypatch):
    """Redirect every capture/telemetry log into tmp_path and reset the queue.

    Autouse so it also covers tests written before this guard existed, and any
    future test that boots the lifespan without knowing the capture logger has
    global state.
    """
    log_dir = tmp_path / "capture-logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(main, "_CAPTURE_PATH", str(log_dir / "antigravity_inbound.jsonl"))
    monkeypatch.setattr(main, "_CAPTURE_MITM_LOG_PATH", str(log_dir / "mitm_egress_frames.jsonl"))
    monkeypatch.setattr(main, "_CAPTURE_MITM_DEBUG_LOG_PATH", str(log_dir / "mitm_live_debug.log"))
    monkeypatch.setattr(mitm, "_TELEMETRY_PATH", str(log_dir / "mitm_egress_frames.jsonl"))
    monkeypatch.setattr(mitm, "_DEBUG_LOG", str(log_dir / "mitm_live_debug.log"))
    monkeypatch.setattr(ep, "_AEP_SIDECAR_PATH", str(log_dir / "aep_runtime.json"))

    # A queue left over from an earlier test would make queue-state assertions
    # order-dependent, so start every test from the unset default.
    monkeypatch.setattr(main, "_capture_queue", None)

    # Same class of bug for the in-flight usage registry (2026-09-12 CI
    # mirror): a request registered by an earlier test whose completion
    # never fired survives in the module global and corrupts every later
    # inflight assertion. Every test starts from an empty registry.
    obs._INFLIGHT_REQUESTS.clear()

    yield

    # Drop anything still queued BEFORE monkeypatch restores the real paths, so
    # a writer task draining during teardown cannot land in .brain/logs.
    # monkeypatch's own finalizer runs after this fixture's teardown, because it
    # was created earlier in the setup order.
    queue = getattr(main, "_capture_queue", None)
    if queue is not None:
        while not queue.empty():
            try:
                queue.get_nowait()
            except Exception:
                break
    main._capture_queue = None
    close_state_stores_under(str(tmp_path))
