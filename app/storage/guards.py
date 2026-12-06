"""Config persistence guards, two-phase connection dedup, and runtime config loader (Phase 3 Step 3.3).

Extracted verbatim from ``app/main.py`` preserving every ``AGENTS.md §7`` and ``§8`` invariant:
- Repo-root anchored config write target via ``app.main._CONFIG_YAML_PATH`` (never a bare
  CWD-relative write target).
- Atomic ``mkstemp(dir=dirname(target))`` + ``fsync`` + 5-slot rotating ``.bak-*`` + Windows
  retry-on-PermissionError ``os.replace``.
- Two-phase ``_dedup_connection_rows`` (Phase 1 hard identity; Phase 2 conditional name union
  only when blank-key row present; Class B distinct-key rows preserved; same-name scoped blank
  prune).
- Stale-save merge guards for connections, models, and combo alias renames/deletes.
"""
from __future__ import annotations

import builtins as _builtins_mod
import copy
import datetime as _datetime
import glob as _glob
import os
import shutil
import sys
import tempfile
import time
from typing import Dict

import yaml

from app.circuit_breaker import init_breaker, reconfigure_breaker
from app.config_state import (
    _CONFIG_WRITE_LOCK as cs_write_lock,
    _YAML_DUMPER as _CS_YAML_DUMPER,
    _YAML_LOADER as _CS_YAML_LOADER,
    get_config as cs_get_config,
    init_config,
    replace_config,
)
from app.services.integrations_sync import (
    _validate_antigravity_integration_config,
    _validate_claude_code_integration_config,
)
from app.storage.sqlite_store import (
    get_state_store as _get_state_store,
    is_sqlite_enabled as _is_sqlite_enabled,
)
from app.storage.yaml_mirror import yaml_mirror as _yaml_mirror

_REPO_ROOT_FALLBACK = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_CONFIG_YAML_PATH = os.environ.get(
    "BSL_CONFIG_PATH",
    os.path.join(_REPO_ROOT_FALLBACK, "config.yaml"),
)

_ORIG_BUILTIN_OPEN = _builtins_mod.open
_PERSIST_DISK_COUNTS_CACHE: Dict[tuple, tuple] = {}


def _main_mod():
    return sys.modules.get("app.main")


def _hook(name: str, fallback):
    m = _main_mod()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    return fallback


# Default base URLs per provider — base only, NO path suffix.
# Backend URL builder appends /messages (anthropic fmt) or /chat/completions (openai fmt).
# Special providers (kiro, ollama) have their path handled explicitly in the URL builder.
PROVIDER_DEFAULT_URLS = {
    # OAuth
    "claude": "https://api.anthropic.com/v1",
    "antigravity": "https://daily-cloudcode-pa.googleapis.com",
    "codex": "https://chatgpt.com/backend-api/codex",
    "github": "https://api.githubcopilot.com",
    "cursor": "https://api2.cursor.sh",
    "kilocode": "https://api.kilo.ai/api/openrouter",
    "cline": "https://api.cline.bot/api/v1",
    "xai": "https://api.x.ai/v1",
    "grok-cli": "https://cli-chat-proxy.grok.com/v1",
    "kiro": "https://runtime.us-east-1.kiro.dev",
    # Free / FreeTier
    "mimo-free": "https://api.xiaomimimo.com/api/free-ai/openai",
    "qoder": "https://api3.qoder.sh/algo/api/v2/service/pro/sse",
    "openrouter": "https://openrouter.ai/api/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "ollama": "https://ollama.com/api",
    "vertex": "https://aiplatform.googleapis.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "cloudflare-ai": "https://api.cloudflare.com/client/v4/accounts/{accountId}/ai/v1",
    "byteplus": "https://ark.ap-southeast.bytepluses.com/api/coding/v3",
    # API key
    "alicode": "https://coding.dashscope.aliyuncs.com/v1",
    "alicode-intl": "https://coding-intl.dashscope.aliyuncs.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "blackbox": "https://api.blackbox.ai",
    "cerebras": "https://api.cerebras.ai/v1",
    "chutes": "https://llm.chutes.ai/v1",
    "cohere": "https://api.cohere.ai/v1",
    "commandcode": "https://api.commandcode.ai",
    "deepseek": "https://api.deepseek.com",
    "fireworks": "https://api.fireworks.ai/inference/v1",
    "glm": "https://api.z.ai/api/anthropic/v1",
    "glm-cn": "https://open.bigmodel.cn/api/coding/paas/v4",
    "groq": "https://api.groq.com/openai/v1",
    "hyperbolic": "https://api.hyperbolic.xyz/v1",
    "kimi": "https://api.kimi.com/coding/v1",
    "minimax": "https://api.minimax.io/anthropic/v1",
    "minimax-cn": "https://api.minimaxi.com/anthropic/v1",
    "mistral": "https://api.mistral.ai/v1",
    "nebius": "https://api.studio.nebius.ai/v1",
    "ollama-local": "http://localhost:11434/api",
    "openai": "https://api.openai.com/v1",
    "opencode-go": "https://opencode.ai/zen/go/v1",
    "perplexity": "https://api.perplexity.ai",
    "siliconflow": "https://api.siliconflow.com/v1",
    "together": "https://api.together.xyz/v1",
    "vercel-ai-gateway": "https://ai-gateway.vercel.sh/v1",
    "vertex-partner": "https://aiplatform.googleapis.com",
    "volcengine-ark": "https://ark.cn-beijing.volces.com/api/coding/v3",
    "xiaomi-mimo": "https://api.xiaomimimo.com/v1",
    "xiaomi-tokenplan": "https://token-plan-sgp.xiaomimimo.com/v1",
}


def _dedup_conn_freshness(conn):
    """Higher = fresher. expires_at / imported_at ISO strings sort lexicographically."""
    exp = conn.get("expires_at")
    if isinstance(exp, str) and exp:
        return (2, exp)
    imp = conn.get("imported_at")
    if isinstance(imp, str) and imp:
        return (1, imp)
    return (0, "")


def _dedup_connection_rows(provider_cfg):
    """Collapse duplicate connection rows in-place (TWO-PHASE union, AGENTS.md §8).

    Phase 1: unambiguous identity (id, oauth email, non-empty api_key).
    Phase 2: case-normalised name ONLY when the name group contains at least one
    blank-key row (Class A collapsed; Class B distinct-key rows preserved).
    Backstop prune: same-name scoped blank-row prune (lone blanks preserved).
    """
    conns = provider_cfg.get("connections")
    if not isinstance(conns, list) or len(conns) < 2:
        return 0

    n = len(conns)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    def _dedup_group_keys_phase1(c):
        if not isinstance(c, dict):
            return []
        keys = []
        cid = c.get("id")
        if isinstance(cid, str) and cid.strip():
            keys.append(("id", cid.strip()))
        if c.get("token_type") == "oauth":
            em = c.get("email")
            if isinstance(em, str) and em.strip():
                keys.append(("email", em.strip()))
        k = str(c.get("api_key") or "").strip()
        if k:
            keys.append(("key", k))
        return keys

    first_by_key = {}
    for i, c in enumerate(conns):
        for gk in _dedup_group_keys_phase1(c):
            if gk in first_by_key:
                union(first_by_key[gk], i)
            else:
                first_by_key[gk] = i

    # Phase 2: conditional name union ONLY when group has a blank-key row.
    name_to_indexes = {}
    for i, c in enumerate(conns):
        if not isinstance(c, dict):
            continue
        nm = str(c.get("name") or "").strip()
        if nm:
            name_to_indexes.setdefault(nm.lower(), []).append(i)

    for _nm, members in name_to_indexes.items():
        if len(members) < 2:
            continue
        group_has_blank = any(
            not str(conns[idx].get("api_key") or "").strip() for idx in members
        )
        if group_has_blank:
            for idx in members[1:]:
                union(members[0], idx)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    def _dedup_survivor_score(idx):
        c = conns[idx]
        if not isinstance(c, dict):
            return (-1, (0, ""), -1, -idx)
        has_key = 1 if str(c.get("api_key") or "").strip() else 0
        fresh = _dedup_conn_freshness(c)
        populated = sum(
            1
            for v in c.values()
            if v is not None and v != "" and v != [] and v != {}
        )
        return (has_key, fresh, populated, idx)

    survivor_of = {}
    removed = set()
    for members in groups.values():
        if len(members) <= 1:
            continue
        best = members[0]
        best_score = _dedup_survivor_score(best)
        for cand in members[1:]:
            cand_score = _dedup_survivor_score(cand)
            if cand_score > best_score:
                best = cand
                best_score = cand_score
        survivor_of[find(members[0])] = best
        for m in members:
            if m != best:
                removed.add(m)

    # Same-name scoped blank-row prune (AGENTS.md §8)
    keyed_names = {
        str(c.get("name") or "").strip().lower()
        for c in conns
        if isinstance(c, dict)
        and str(c.get("api_key") or "").strip()
        and str(c.get("name") or "").strip()
    }
    for i, c in enumerate(conns):
        if i in removed or not isinstance(c, dict):
            continue
        if str(c.get("api_key") or "").strip():
            continue
        cid = c.get("id")
        if isinstance(cid, str) and cid.strip():
            continue
        nm = str(c.get("name") or "").strip().lower()
        if nm and nm in keyed_names:
            removed.add(i)

    if not removed:
        return 0

    old_to_new = {}
    new_conns = []
    for i, c in enumerate(conns):
        if i in removed:
            continue
        old_to_new[i] = len(new_conns)
        new_conns.append(c)

    final_remap = {}
    for root, surv in survivor_of.items():
        surv_new = old_to_new.get(surv)
        if surv_new is None:
            continue
        for m in groups[root]:
            if m in removed:
                final_remap[m] = surv_new

    provider_cfg["connections"] = new_conns

    for m in provider_cfg.get("models", []) or []:
        if not isinstance(m, dict):
            continue
        ci = m.get("connection_indexes")
        if not isinstance(ci, list):
            continue
        new_ci = []
        seen = set()
        for idx in ci:
            if not isinstance(idx, int):
                continue
            if idx in final_remap:
                mapped = final_remap[idx]
            elif idx in old_to_new:
                mapped = old_to_new[idx]
            else:
                continue
            if mapped not in seen:
                seen.add(mapped)
                new_ci.append(mapped)
        new_ci.sort()
        m["connection_indexes"] = new_ci

    return len(removed)


def _persist_config_snapshot(updated_config: dict) -> None:
    """Write config.yaml atomically, refusing writes that would destroy it."""

    def _count_nonblank_secrets(cfg_dict) -> int:
        total = 0
        _provs = (cfg_dict or {}).get("providers") or {}
        for _p in _provs.values():
            if not isinstance(_p, dict):
                continue
            for _c in _p.get("connections") or []:
                if not isinstance(_c, dict):
                    continue
                for _f in ("api_key", "refresh_token", "access_token"):
                    if str(_c.get(_f) or ""):
                        total += 1
        return total

    write_lock = _hook("cs_write_lock", cs_write_lock)
    counts_cache = _hook("_PERSIST_DISK_COUNTS_CACHE", _PERSIST_DISK_COUNTS_CACHE)
    orig_open = _hook("_ORIG_BUILTIN_OPEN", _ORIG_BUILTIN_OPEN)

    with write_lock:
        target = _hook("_CONFIG_YAML_PATH", _DEFAULT_CONFIG_YAML_PATH)

        # --- Protection 2: refuse degenerate snapshots -------------------------
        providers = (updated_config or {}).get("providers") or {}
        if not providers:
            try:
                existing_size = os.path.getsize(target) if os.path.exists(target) else 0
            except OSError:
                existing_size = 0
            if existing_size > 8:
                print(
                    "[CONFIG-GUARD] refused to persist a snapshot with no providers "
                    f"over an existing {existing_size}-byte config.yaml — "
                    "this is the 2026-08-03 wipe signature",
                    flush=True,
                )
                return

        # --- Protection 2b + 2c: provider-count & key-count regression gates ---
        _pre_stat_key = None
        _use_stat_cache = _builtins_mod.open is orig_open
        _new_keys_cached = None
        if providers:
            try:
                if os.path.exists(target):
                    _abs_target = os.path.abspath(target)
                    _cached_counts = None
                    if _use_stat_cache:
                        try:
                            _st = os.stat(target)
                            _pre_stat_key = (
                                _abs_target,
                                _st.st_mtime_ns,
                                _st.st_size,
                                _st.st_ino,
                            )
                            _cached_counts = counts_cache.get(_pre_stat_key)
                        except OSError:
                            _pre_stat_key = None
                    if _cached_counts is not None:
                        _existing_count, _disk_keys = _cached_counts
                    else:
                        with open(target, "r", encoding="utf-8") as _f:
                            _existing = yaml.load(_f, Loader=_CS_YAML_LOADER) or {}
                        _existing_provs = _existing.get("providers") or {}
                        _existing_count = len(_existing_provs)
                        _disk_keys = _count_nonblank_secrets(_existing)
                        if _use_stat_cache and _pre_stat_key is not None:
                            if len(counts_cache) > 16:
                                counts_cache.clear()
                            counts_cache[_pre_stat_key] = (_existing_count, _disk_keys)

                    _new_count = len(providers)
                    if _existing_count >= 10 and _new_count < _existing_count * 0.5:
                        print(
                            "[CONFIG-GUARD] refused to persist a snapshot with "
                            f"{_new_count} providers over an existing "
                            f"{_existing_count}-provider config.yaml - "
                            "this is the 2026-08-10 wipe signature "
                            "(in-memory config regression)",
                            flush=True,
                        )
                        return

                    _new_keys = _count_nonblank_secrets(updated_config)
                    _new_keys_cached = _new_keys
                    if _disk_keys >= 10 and _new_keys * 2 <= _disk_keys:
                        print(
                            f"[CONFIG-GUARD] refused to persist: secret count would drop "
                            f"from {_disk_keys} to {_new_keys} ({_disk_keys - _new_keys} lost, "
                            f">= 50%). "
                            "This is the 2026-09-24 stale-tab blank-key wipe signature. "
                            "If intentional, blank the keys in config.yaml manually first.",
                            flush=True,
                        )
                        return
                    if _disk_keys >= 10 and _new_keys < _disk_keys * 0.9:
                        print(
                            f"[CONFIG-GUARD] WARNING: secret count dropping "
                            f"{_disk_keys} -> {_new_keys} ({_disk_keys - _new_keys} lost). "
                            "Allowed (<50% loss) but verify this was intentional.",
                            flush=True,
                        )
            except Exception as _kc_err:
                print(
                    f"[CONFIG-GUARD] sanity/key-count gate failed (proceeding): {_kc_err}",
                    flush=True,
                )

        # --- Protection 1: atomic write ----------------------------------------
        directory = os.path.dirname(os.path.abspath(target)) or "."
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                    from app.crypto import clone_config_for_encryption, encrypt_config_secrets

                    enc_config = encrypt_config_secrets(
                        clone_config_for_encryption(updated_config)
                    )
                    yaml.dump(
                        enc_config,
                        tmp_file,
                        Dumper=_CS_YAML_DUMPER,
                        default_flow_style=False,
                        sort_keys=False,
                    )
                    tmp_file.flush()
                    os.fsync(tmp_file.fileno())
            except Exception:
                raise

            if os.path.exists(target):
                try:
                    shutil.copy2(target, target + ".bak")
                    ts = _datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
                    backup_path = f"{target}.bak-{ts}"
                    shutil.copy2(target, backup_path)
                    existing = sorted(_glob.glob(target + ".bak-*"))
                    while len(existing) > 5:
                        oldest = existing.pop(0)
                        try:
                            os.remove(oldest)
                        except OSError:
                            pass
                except Exception:
                    pass

            _replaced = False
            _last_exc = None
            for _attempt in range(10):
                try:
                    os.replace(tmp_path, target)
                    _replaced = True
                    break
                except PermissionError as _pe:
                    _last_exc = _pe
                    time.sleep(0.05 * (_attempt + 1))
                except OSError as _oe:
                    _last_exc = _oe
                    break

            if _replaced:
                tmp_path = None
                if providers and _use_stat_cache:
                    try:
                        _post_st = os.stat(target)
                        _post_key = (
                            os.path.abspath(target),
                            _post_st.st_mtime_ns,
                            _post_st.st_size,
                            _post_st.st_ino,
                        )
                        if _pre_stat_key is not None:
                            counts_cache.pop(_pre_stat_key, None)
                        if len(counts_cache) > 16:
                            counts_cache.clear()
                        counts_cache[_post_key] = (
                            len(providers),
                            _new_keys_cached
                            if _new_keys_cached is not None
                            else _count_nonblank_secrets(updated_config),
                        )
                    except OSError:
                        pass
            else:
                print(
                    f"[CONFIG-GUARD] FAILED to persist config.yaml after 10 attempts: "
                    f"{type(_last_exc).__name__}: {_last_exc} — "
                    f"in-memory config is UNSAVED and will be lost on restart",
                    flush=True,
                )
                raise OSError(
                    f"could not replace config.yaml after 10 attempts: {_last_exc}"
                ) from _last_exc
        except Exception as exc:
            print(
                f"[CONFIG-GUARD] atomic persist failed: {type(exc).__name__}: {exc}",
                flush=True,
            )
            raise
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass


_ORIG_PERSIST_CONFIG_SNAPSHOT = _persist_config_snapshot


def _replace_runtime_config(new_config: dict) -> None:
    """The ONLY sanctioned runtime config-swap path.

    Atomically: persist -> swap canonical -> reconfigure breaker.
    """
    write_lock = _hook("cs_write_lock", cs_write_lock)
    get_cfg = _hook("cs_get_config", cs_get_config)
    replace_cfg = _hook("replace_config", replace_config)
    reconfig_brk = _hook("reconfigure_breaker", reconfigure_breaker)
    persist_fn = _hook("_persist_config_snapshot", _persist_config_snapshot)
    orig_persist = _hook("_ORIG_PERSIST_CONFIG_SNAPSHOT", _ORIG_PERSIST_CONFIG_SNAPSHOT)
    is_sqlite_fn = _hook("_is_sqlite_enabled", _is_sqlite_enabled)
    get_store_fn = _hook("_get_state_store", _get_state_store)
    cfg_path = _hook("_CONFIG_YAML_PATH", _DEFAULT_CONFIG_YAML_PATH)
    mirror = _hook("_yaml_mirror", _yaml_mirror)

    with write_lock:
        if isinstance(new_config, dict):
            _deletion = new_config.pop("_deleted_provider", None)
            new_config.pop("_deleted_connection", None)
            try:
                _live = get_cfg()
                _live_prov = (_live or {}).get("providers") or {}
                _new_prov = new_config.setdefault("providers", {})
                if isinstance(_live_prov, dict) and isinstance(_new_prov, dict):
                    for _pid, _pconf in _live_prov.items():
                        if _pid in _new_prov or not isinstance(_pconf, dict):
                            continue
                        _conns = _pconf.get("connections")
                        if not (isinstance(_conns, list) and _conns):
                            continue
                        if isinstance(_deletion, dict) and _deletion.get("id") == _pid:
                            continue
                        if _pid == "chat2api" and (
                            "bslforge" in _new_prov or "bslforge" in _live_prov
                        ):
                            continue
                        _new_prov[_pid] = _pconf
                        print(
                            f"[CONFIG-GUARD] runtime swap restored provider={_pid} "
                            "(missing from caller snapshot - stale-view protection)",
                            flush=True,
                        )
            except Exception as _guard_err:
                print(
                    f"[CONFIG-GUARD] stale-snapshot guard failed (proceeding): {_guard_err}",
                    flush=True,
                )

        if isinstance(new_config, dict):
            try:
                _live_cfg = get_cfg()
                _live_providers = (_live_cfg or {}).get("providers") or {}
                _new_providers = new_config.setdefault("providers", {})
                for _pid, _new_prov in _new_providers.items():
                    _live_prov = _live_providers.get(_pid)
                    if not isinstance(_live_prov, dict) or not isinstance(_new_prov, dict):
                        continue
                    _live_conns = _live_prov.get("connections") or []
                    _new_conns = _new_prov.get("connections") or []
                    if not isinstance(_live_conns, list) or not isinstance(_new_conns, list):
                        continue
                    for _idx, _new_conn in enumerate(_new_conns):
                        if not isinstance(_new_conn, dict):
                            continue
                        _new_key = str(_new_conn.get("api_key") or "")
                        if _new_key:
                            continue
                        _conn_name = str(_new_conn.get("name") or "").strip()
                        if not _conn_name:
                            continue
                        _matches = [
                            _lc
                            for _lc in _live_conns
                            if isinstance(_lc, dict)
                            and str(_lc.get("name") or "").strip() == _conn_name
                        ]
                        if len(_matches) != 1:
                            continue
                        _live_key = str(_matches[0].get("api_key") or "")
                        if _live_key:
                            _new_conn["api_key"] = _live_key
                            print(
                                f"[CONFIG-GUARD] provider={_pid} conn[{_idx}] "
                                f"blank api_key restored from live runtime "
                                f"(stale-client blank-key wipe protection)",
                                flush=True,
                            )
            except Exception as _bkg_err:
                print(
                    f"[CONFIG-GUARD] blank-key guard failed (proceeding): {_bkg_err}",
                    flush=True,
                )

        _persist_patched = persist_fn is not orig_persist
        _use_live_sqlite_async_mirror = (
            is_sqlite_fn()
            and not _persist_patched
            and os.environ.get("BSL_TEST_ISOLATION") != "1"
            and os.environ.get("BSL_YAML_MIRROR_SYNC") != "1"
        )
        if _use_live_sqlite_async_mirror:

            def _count_live_secrets(cfg_d) -> int:
                tot = 0
                for _p in ((cfg_d or {}).get("providers") or {}).values():
                    if not isinstance(_p, dict):
                        continue
                    for _c in _p.get("connections") or []:
                        if not isinstance(_c, dict):
                            continue
                        for _f in ("api_key", "refresh_token", "access_token"):
                            if str(_c.get(_f) or ""):
                                tot += 1
                return tot

            _provs = (new_config or {}).get("providers") or {}
            _live_before = get_cfg() or {}
            _live_before_provs = _live_before.get("providers") or {}
            _live_secrets = _count_live_secrets(_live_before)
            _new_secrets = _count_live_secrets(new_config)
            if not _provs and len(_live_before_provs) > 0:
                print(
                    "[CONFIG-GUARD] refused to persist degenerate empty-providers snapshot to SQLite",
                    flush=True,
                )
                return
            elif len(_live_before_provs) >= 10 and len(_provs) < len(_live_before_provs) * 0.5:
                print(
                    f"[CONFIG-GUARD] refused to persist provider-count regression "
                    f"({len(_provs)} < 50% of {len(_live_before_provs)}) to SQLite",
                    flush=True,
                )
                return
            elif _live_secrets >= 10 and _new_secrets * 2 <= _live_secrets:
                print(
                    f"[CONFIG-GUARD] refused to persist secret-count regression "
                    f"({_live_secrets} -> {_new_secrets}) to SQLite",
                    flush=True,
                )
                return
            else:
                get_store_fn(cfg_path).save_full_config(new_config)
                replace_cfg(new_config)
                reconfig_brk(get_cfg())
                mirror.schedule()
                return

        persist_fn(new_config)
        if is_sqlite_fn() and not _persist_patched:
            try:
                get_store_fn(cfg_path).save_full_config(
                    new_config,
                    yaml_sync_path=cfg_path,
                )
            except Exception as _sq_sync_err:
                print(f"[SQLiteStore] Dual-write sync warning: {_sq_sync_err}", flush=True)
        replace_cfg(new_config)
        reconfig_brk(get_cfg())


def load_config():
    cfg_path = _hook("_CONFIG_YAML_PATH", _DEFAULT_CONFIG_YAML_PATH)
    _hook("init_config", init_config)(cfg_path)
    config = _hook("cs_get_config", cs_get_config)()
    _dirty = False
    for _pid, _pcfg in (config.get("providers") or {}).items():
        if isinstance(_pcfg, dict):
            _removed = _dedup_connection_rows(_pcfg)
            if _removed:
                print(
                    f"[Dedup] {_pid}: collapsed {_removed} duplicate connection row(s)",
                    flush=True,
                )
                _dirty = True
    for _pid, _pcfg in (config.get("providers") or {}).items():
        if not isinstance(_pcfg, dict):
            continue
        _conns = _pcfg.get("connections", [])
        _all_enabled = [
            i
            for i, c in enumerate(_conns)
            if isinstance(c, dict) and c.get("enabled", True)
        ]
        if len(_all_enabled) <= 1:
            continue
        for _m in _pcfg.get("models", []):
            if isinstance(_m, dict) and _m.get("connection_indexes") == [0]:
                _m["connection_indexes"] = list(_all_enabled)
                _dirty = True
            _orphan_added = False
            _ci = _m.get("connection_indexes")
            if isinstance(_ci, list) and _ci and all(isinstance(x, int) for x in _ci):
                _top = max(_ci)
                for _i in _all_enabled:
                    if _i > _top and _i not in _ci:
                        _ci.append(_i)
                        _orphan_added = True
                if _orphan_added:
                    _ci.sort()
                    _dirty = True
    if _dirty:
        _hook("_replace_runtime_config", _replace_runtime_config)(config)
    _hook("init_breaker", init_breaker)(config)
    config = _hook(
        "_validate_antigravity_integration_config",
        _validate_antigravity_integration_config,
    )(config)
    config = _hook(
        "_validate_claude_code_integration_config",
        _validate_claude_code_integration_config,
    )(config)
    _hook("replace_config", replace_config)(config)
    try:
        from app.middleware.compaction import COMPACTION_SKIP_MODEL_RE

        _total = _skip = 0
        for _pid, _pcfg in (config.get("providers") or {}).items():
            if not isinstance(_pcfg, dict):
                continue
            for _m in _pcfg.get("models", []):
                if isinstance(_m, dict) and _m.get("enabled", True):
                    _total += 1
                    if COMPACTION_SKIP_MODEL_RE.search(_m.get("id", "")):
                        _skip += 1
        print(
            f"[Compaction] eligibility: {_total - _skip}/{_total} enabled models compactable (skip-regex anchored 2026-08-26)"
        )
    except Exception as _e:
        print(f"[Compaction] eligibility report failed: {_e}")


def _connection_identity(conn):
    """Stable KEY-INDEPENDENT identity for matching a connection across snapshots."""
    if not isinstance(conn, dict):
        return None
    cid = str(conn.get("id") or "").strip()
    if cid:
        return ("id", cid)
    name = str(conn.get("name") or "").strip()
    if name:
        return ("name", name.lower())
    email = str(conn.get("email") or "").strip()
    if email:
        return ("email", email.lower())
    return None


def _apply_connections_stale_save_guard(old_config, new_config) -> None:
    """Merge-guard providers.<id>.connections against stale client saves."""
    if not isinstance(old_config, dict) or not isinstance(new_config, dict):
        return
    old_providers = old_config.get("providers") or {}
    new_providers = new_config.get("providers") or {}
    if not isinstance(old_providers, dict) or not isinstance(new_providers, dict):
        return
    deletion = new_config.get("_deleted_connection") or {}
    if not isinstance(deletion, dict):
        deletion = {}
    del_provider = deletion.get("provider")
    del_api_key = str(deletion.get("api_key") or "").strip()
    del_access_token = str(deletion.get("access_token") or "").strip()
    del_id = str(deletion.get("id") or "").strip()
    del_name = str(deletion.get("name") or "").strip().lower()

    for prov_id, old_prov in old_providers.items():
        if not isinstance(old_prov, dict):
            continue
        new_prov = new_providers.get(prov_id)
        if not isinstance(new_prov, dict):
            deleted_provider = new_config.get("_deleted_provider")
            if isinstance(deleted_provider, dict) and deleted_provider.get("id") == prov_id:
                continue
            if prov_id == "chat2api" and (
                "bslforge" in new_providers or "bslforge" in old_providers
            ):
                continue
            old_conns_check = old_prov.get("connections")
            if isinstance(old_conns_check, list) and old_conns_check:
                new_providers[prov_id] = old_prov
                print(
                    f"[CONFIG-GUARD] provider={prov_id} was missing from "
                    "client save — restored (stale-tab protection for "
                    "server-imported providers)",
                    flush=True,
                )
            continue
        old_conns = old_prov.get("connections")
        if not isinstance(old_conns, list) or not old_conns:
            continue
        body_conns = new_prov.get("connections")
        if not isinstance(body_conns, list):
            body_conns = []
            new_prov["connections"] = body_conns

        def is_delete_target(c):
            if prov_id != del_provider or not isinstance(c, dict):
                return False
            if del_api_key and str(c.get("api_key") or "").strip() == del_api_key:
                return True
            if del_access_token and str(c.get("access_token") or "").strip() == del_access_token:
                return True
            if del_id and str(c.get("id") or "").strip() == del_id:
                return True
            if del_name and not del_api_key and not del_access_token and not del_id:
                if str(c.get("name") or "").strip().lower() == del_name:
                    return True
            return False

        old_by_id = {}
        for old_conn in old_conns:
            if not isinstance(old_conn, dict) or is_delete_target(old_conn):
                continue
            oid = _connection_identity(old_conn)
            if oid is not None and oid not in old_by_id:
                old_by_id[oid] = old_conn

        merged = []
        seen = set()
        restored_keys = 0
        restored_conns = 0

        for body_conn in body_conns:
            if not isinstance(body_conn, dict):
                continue
            bid = _connection_identity(body_conn)
            if bid is None or bid in seen:
                continue
            old_match = old_by_id.get(bid)
            if old_match is not None:
                if not str(body_conn.get("api_key") or "").strip() and str(
                    old_match.get("api_key") or ""
                ).strip():
                    body_conn["api_key"] = old_match["api_key"]
                    restored_keys += 1
                if not str(body_conn.get("access_token") or "").strip() and str(
                    old_match.get("access_token") or ""
                ).strip():
                    body_conn["access_token"] = old_match["access_token"]
                if not str(body_conn.get("refresh_token") or "").strip() and str(
                    old_match.get("refresh_token") or ""
                ).strip():
                    body_conn["refresh_token"] = old_match["refresh_token"]
                if (
                    "proxy_lane_meta" not in body_conn
                    and isinstance(old_match.get("proxy_lane_meta"), dict)
                    and str(body_conn.get("proxy_url") or "").strip()
                    == str(old_match.get("proxy_url") or "").strip()
                ):
                    body_conn["proxy_lane_meta"] = copy.deepcopy(
                        old_match["proxy_lane_meta"]
                    )
            merged.append(body_conn)
            seen.add(bid)

        for old_conn in old_conns:
            if not isinstance(old_conn, dict):
                merged.append(old_conn)
                continue
            if is_delete_target(old_conn):
                continue
            oid = _connection_identity(old_conn)
            if oid is not None and oid in seen:
                continue
            merged.append(old_conn)
            if oid is not None:
                seen.add(oid)
            restored_conns += 1

        new_prov["connections"] = merged

        if restored_conns > 0:
            print(
                f"[CONFIG-GUARD] provider={prov_id} restored "
                f"{restored_conns} connections (stale client save)",
                flush=True,
            )
        if restored_keys > 0:
            print(
                f"[CONFIG-GUARD] provider={prov_id} restored {restored_keys} "
                "emptied api_key(s) (stale client save)",
                flush=True,
            )


def _apply_models_stale_save_guard(old_config, new_config) -> None:
    """Merge-guard providers.<id>.models against stale client saves."""
    if not isinstance(new_config, dict):
        return
    deletion_single = new_config.pop("_deleted_model", None)
    deletion_bulk = new_config.pop("_deleted_models", None)
    if not isinstance(old_config, dict):
        return
    old_providers = old_config.get("providers") or {}
    new_providers = new_config.get("providers") or {}
    if not isinstance(old_providers, dict) or not isinstance(new_providers, dict):
        return

    flagged = set()
    if isinstance(deletion_single, dict):
        pid = str(deletion_single.get("provider") or "")
        mid = str(deletion_single.get("model") or "").strip()
        if pid and mid:
            flagged.add((pid, mid))
    if isinstance(deletion_bulk, dict):
        pid = str(deletion_bulk.get("provider") or "")
        mids = deletion_bulk.get("models")
        if pid and isinstance(mids, list):
            for mid in mids:
                mid = str(mid or "").strip()
                if mid:
                    flagged.add((pid, mid))

    for prov_id, old_prov in old_providers.items():
        if not isinstance(old_prov, dict):
            continue
        new_prov = new_providers.get(prov_id)
        if not isinstance(new_prov, dict):
            continue
        old_models = old_prov.get("models")
        if not isinstance(old_models, list) or not old_models:
            continue
        body_models = new_prov.get("models")
        if not isinstance(body_models, list):
            continue

        body_ids = set()
        for body_model in body_models:
            if isinstance(body_model, dict):
                mid = str(body_model.get("id") or "").strip()
                if mid:
                    body_ids.add(mid)

        restored = []
        restored_ids = set()
        for old_model in old_models:
            if not isinstance(old_model, dict):
                continue
            mid = str(old_model.get("id") or "").strip()
            if not mid or mid in body_ids or mid in restored_ids:
                continue
            if (prov_id, mid) in flagged:
                continue
            restored.append(old_model)
            restored_ids.add(mid)

        if restored:
            body_models.extend(restored)
            print(
                f"[CONFIG-GUARD] provider={prov_id} restored "
                f"{len(restored)} model(s) (stale client save)",
                flush=True,
            )


def _reconcile_combo_alias_changes(old_config: dict, new_config: dict) -> None:
    """Migrate references only for proven renames and deliberate deletions."""
    explicit_rename = new_config.pop("_renamed_combo", None)
    old_combos = old_config.get("combos", [])
    new_combos = new_config.get("combos", [])

    def aliases(combos):
        return (
            {
                c["alias"]
                for c in combos
                if isinstance(c, dict) and isinstance(c.get("alias"), str)
            }
            if isinstance(combos, list)
            else set()
        )

    old_aliases, new_aliases = aliases(old_combos), aliases(new_combos)
    renames: dict[str, str] = {}
    if isinstance(explicit_rename, dict):
        src, dst = explicit_rename.get("from"), explicit_rename.get("to")
        if (
            isinstance(src, str)
            and isinstance(dst, str)
            and src in old_aliases
            and dst in new_aliases
            and src != dst
            and src not in new_aliases
        ):
            renames[src] = dst
    if (
        isinstance(old_combos, list)
        and isinstance(new_combos, list)
        and len(old_combos) == len(new_combos)
    ):
        candidates = []
        for old, new in zip(old_combos, new_combos):
            if not isinstance(old, dict) or not isinstance(new, dict):
                continue
            src, dst = old.get("alias"), new.get("alias")
            if (
                isinstance(src, str)
                and isinstance(dst, str)
                and src != dst
                and src not in new_aliases
                and dst not in old_aliases
            ):
                candidates.append((src, dst))
        for src, dst in candidates:
            if (
                sum(s == src for s, _ in candidates) == 1
                and sum(d == dst for _, d in candidates) == 1
                and dst not in renames.values()
            ):
                renames.setdefault(src, dst)
    deleted = (
        old_aliases - new_aliases - set(renames) if "combos" in new_config else set()
    )

    def migrate(value):
        return renames.get(value, value) if isinstance(value, str) else value

    def entries(section, key, prune=False):
        rows = section.get(key)
        if not isinstance(rows, list):
            return
        if prune:
            rows = [
                r for r in rows if not isinstance(r, dict) or r.get("target") not in deleted
            ]
            section[key] = rows
        for row in rows:
            if isinstance(row, dict):
                row["target"] = migrate(row.get("target"))
                if row.get("display_name") in renames:
                    row["display_name"] = renames[row["display_name"]]

    ag = new_config.get("antigravity_integration")
    if isinstance(ag, dict):
        mappings = ag.get("mappings")
        if isinstance(mappings, dict):
            ag["mappings"] = {k: migrate(v) for k, v in mappings.items()}
        entries(ag, "custom_models", True)
        if isinstance(ag.get("quota_saver"), dict):
            entries(ag["quota_saver"], "fallback_models")
    cc = new_config.get("claude_code_integration")
    if isinstance(cc, dict):
        if "default_model" in cc:
            cc["default_model"] = (
                "" if cc["default_model"] in deleted else migrate(cc["default_model"])
            )
        if isinstance(cc.get("tier_slots"), dict):
            cc["tier_slots"] = {
                k: "" if v in deleted else migrate(v) for k, v in cc["tier_slots"].items()
            }
        entries(cc, "custom_models", True)
    for key in ("aliases", "claude_code_aliases"):
        if isinstance(new_config.get(key), dict):
            new_config[key] = {k: migrate(v) for k, v in new_config[key].items()}
    for combo in new_combos if isinstance(new_combos, list) else []:
        if not isinstance(combo, dict) or not isinstance(combo.get("chain"), list):
            continue
        chain = []
        for item in combo["chain"]:
            if isinstance(item, str):
                item = migrate(item)
            elif isinstance(item, dict) and not item.get("provider"):
                item = dict(item, model=migrate(item.get("model")))
            chain.append(item)
        kept = [
            item
            for item in chain
            if not (isinstance(item, str) and item in deleted)
            and not (
                isinstance(item, dict)
                and not item.get("provider")
                and item.get("model") in deleted
            )
        ]
        combo["chain"] = kept or chain
