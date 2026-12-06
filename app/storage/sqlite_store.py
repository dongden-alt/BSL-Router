"""SQLite WAL state store for BSL Router configuration & model catalog (Phase 2).

Splits the monolithic ~927 KB config.yaml into normalized, indexed SQLite tables
running in WAL mode:
  - ``settings_sections``: top-level non-provider sections (server, admin, combos, tools, ...)
  - ``providers``: provider metadata (excluding connections & models)
  - ``provider_connections``: encrypted per-connection rows (preserves duplicate names/IDs losslessly)
  - ``provider_models``: isolated 5,000+ model catalog rows (73.7% of YAML bytes)
  - ``error_prevention_state``: single-row atomic ban/streak state

Key guarantees:
  1. Repo-root / ``BSL_CONFIG_PATH`` / ``BSL_STATE_DB_PATH`` anchored (never a bare relative path).
  2. Secrets stay encrypted at rest with the exact same Fernet + DPAPI ``enc:`` envelope
     from :mod:`app.crypto`.
  3. Granular provider / connection / model / section writes touch only the affected row(s)
     (< 2 ms on Windows NTFS) with optimistic revision checks (``expected_rev``).
  4. Full-config sync is diff-aware so unchanged ``provider_models`` (5,000+ rows) are
     skipped automatically.
  5. Instant rollback: set ``BSL_STORAGE_BACKEND=yaml`` to bypass SQLite completely.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from app.crypto import (
    clone_config_for_encryption,
    decrypt_config_secrets,
    decrypt_value,
    encrypt_config_secrets,
    encrypt_value,
    is_encrypted,
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SCHEMA_VERSION = "1"
_SENSITIVE_CONN_FIELDS = ("api_key", "refresh_token", "access_token")


class RevisionConflictError(RuntimeError):
    """Raised when an optimistic revision check fails on a concurrent edit."""

    def __init__(self, message: str, current_rev: int, latest: Any = None):
        super().__init__(message)
        self.current_rev = int(current_rev)
        self.latest = latest


def is_sqlite_enabled() -> bool:
    """Return True unless explicitly disabled via ``BSL_STORAGE_BACKEND=yaml``."""
    raw = str(os.environ.get("BSL_STORAGE_BACKEND", "sqlite") or "sqlite").strip().lower()
    return raw not in ("yaml", "0", "false", "off", "disabled")


def resolve_state_db_path(config_yaml_path: Optional[str] = None) -> str:
    """Resolve the absolute SQLite state DB path with full test-isolation parity.

    Priority:
      1. Explicit ``BSL_STATE_DB_PATH`` env var (unless ``config_yaml_path`` explicitly
         targets a DIFFERENT directory than ``BSL_CONFIG_PATH``, e.g. a unit test
         monkeypatching ``main._CONFIG_YAML_PATH`` to ``tmp_path``).
      2. Sibling ``bsl_state.db`` beside ``config_yaml_path`` (when provided).
      3. Sibling ``bsl_state.db`` beside ``BSL_CONFIG_PATH`` (when set, e.g. conftest).
      4. Repo-root ``bsl_state.db``.
    """
    env_db = str(os.environ.get("BSL_STATE_DB_PATH") or "").strip()
    env_cfg = str(os.environ.get("BSL_CONFIG_PATH") or "").strip()

    if config_yaml_path:
        cfg_dir = os.path.dirname(os.path.abspath(config_yaml_path))
        if env_db and env_cfg and os.path.normcase(cfg_dir) == os.path.normcase(os.path.dirname(os.path.abspath(env_cfg))):
            return os.path.abspath(env_db)
        if env_db and not env_cfg and os.path.normcase(cfg_dir) == os.path.normcase(_REPO_ROOT):
            return os.path.abspath(env_db)
        return os.path.join(cfg_dir, "bsl_state.db")

    if env_db:
        return os.path.abspath(env_db)
    if env_cfg:
        return os.path.join(os.path.dirname(os.path.abspath(env_cfg)), "bsl_state.db")
    return os.path.join(_REPO_ROOT, "bsl_state.db")


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _canonical_json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_conns_digest(conns: List[Any]) -> str:
    """Hash canonical decrypted connection dicts so fresh Fernet IVs never force rewrites."""
    parts = [
        _canonical_json_dumps(_decrypt_conn_copy(c))
        if isinstance(c, dict)
        else _canonical_json_dumps(c)
        for c in (conns or [])
    ]
    return _sha256_str("\n".join(parts))


def _canonical_meta_digest(meta: Any) -> str:
    if isinstance(meta, dict):
        return _sha256_str(_canonical_json_dumps(_decrypt_provider_meta_copy(meta)))
    return _sha256_str(_canonical_json_dumps(meta))


def _encrypt_conn_copy(conn: dict) -> dict:
    out = dict(conn) if isinstance(conn, dict) else {}
    for field in _SENSITIVE_CONN_FIELDS:
        val = out.get(field)
        if val and isinstance(val, str) and not is_encrypted(val):
            out[field] = encrypt_value(val)
    return out


def _decrypt_conn_copy(conn: dict) -> dict:
    out = dict(conn) if isinstance(conn, dict) else {}
    for field in _SENSITIVE_CONN_FIELDS:
        val = out.get(field)
        if val and isinstance(val, str) and is_encrypted(val):
            out[field] = decrypt_value(val)
    return out


def _encrypt_provider_meta_copy(meta: dict) -> dict:
    out = dict(meta) if isinstance(meta, dict) else {}
    val = out.get("api_key")
    if val and isinstance(val, str) and not is_encrypted(val):
        out["api_key"] = encrypt_value(val)
    return out


def _decrypt_provider_meta_copy(meta: dict) -> dict:
    out = dict(meta) if isinstance(meta, dict) else {}
    val = out.get("api_key")
    if val and isinstance(val, str) and is_encrypted(val):
        out["api_key"] = decrypt_value(val)
    return out


def _encrypt_section_copy(section: str, value: Any) -> Any:
    if section == "admin" and isinstance(value, dict):
        out = dict(value)
        pw = out.get("password")
        if pw and isinstance(pw, str) and not is_encrypted(pw):
            out["password"] = encrypt_value(pw)
        return out
    return value


def _decrypt_section_copy(section: str, value: Any) -> Any:
    if section == "admin" and isinstance(value, dict):
        out = dict(value)
        pw = out.get("password")
        if pw and isinstance(pw, str) and is_encrypted(pw):
            out["password"] = decrypt_value(pw)
        return out
    return value


class SQLiteConfigStore:
    """Thread-safe SQLite WAL backend for BSL Router runtime config & catalog."""

    def __init__(self, db_path: str):
        self.db_path = os.path.abspath(db_path)
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        # Per-provider serialized payload hashes for diff-aware full syncs.
        self._models_digest: Dict[str, str] = {}
        self._conns_digest: Dict[str, str] = {}
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(
            self.db_path,
            timeout=5.0,
            isolation_level=None,  # explicit BEGIN IMMEDIATE / COMMIT
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        self._conn = conn
        return conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _ensure_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings_sections (
                    section TEXT PRIMARY KEY,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    json_val TEXT NOT NULL,
                    rev INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS providers (
                    id TEXT PRIMARY KEY,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    meta_json TEXT NOT NULL,
                    has_connections_key INTEGER NOT NULL DEFAULT 0,
                    has_models_key INTEGER NOT NULL DEFAULT 0,
                    rev INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS provider_connections (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider_id TEXT NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    conn_id TEXT NOT NULL DEFAULT '',
                    conn_json TEXT NOT NULL,
                    rev INTEGER NOT NULL DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_provider_connections_order
                    ON provider_connections(provider_id, sort_order, seq);
                CREATE INDEX IF NOT EXISTS idx_provider_connections_id
                    ON provider_connections(provider_id, conn_id);
                CREATE TABLE IF NOT EXISTS provider_models (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider_id TEXT NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    model_id TEXT NOT NULL DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    model_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_provider_models_order
                    ON provider_models(provider_id, sort_order, seq);
                CREATE INDEX IF NOT EXISTS idx_provider_models_id
                    ON provider_models(provider_id, model_id);
                CREATE TABLE IF NOT EXISTS error_prevention_state (
                    state_key TEXT PRIMARY KEY,
                    json_val TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )

    def _get_meta(self, conn: sqlite3.Connection, key: str, default: str = "") -> str:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: Any) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )

    def _bump_config_rev(self, conn: sqlite3.Connection, *, record_config_write: bool = True) -> int:
        cur = int(self._get_meta(conn, "config_rev", "0") or 0) + 1
        self._set_meta(conn, "config_rev", str(cur))
        if record_config_write:
            self._set_meta(conn, "last_db_write_ns", str(time.time_ns()))
        self._set_meta(conn, "schema_version", _SCHEMA_VERSION)
        return cur

    def is_initialized(self) -> bool:
        with self._lock:
            conn = self._connect()
            return bool(self._get_meta(conn, "initialized", ""))

    def get_config_rev(self) -> int:
        with self._lock:
            conn = self._connect()
            return int(self._get_meta(conn, "config_rev", "0") or 0)

    def get_provider_revs(self) -> Dict[str, int]:
        with self._lock:
            conn = self._connect()
            rows = conn.execute("SELECT id, rev FROM providers").fetchall()
            return {str(r["id"]): int(r["rev"]) for r in rows}

    def record_yaml_sync_stat(self, yaml_path: str) -> None:
        """Record the stat of config.yaml right after importing or mirroring it."""
        if not yaml_path or not os.path.exists(yaml_path):
            return
        try:
            st = os.stat(yaml_path)
        except OSError:
            return
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                self._set_meta(conn, "yaml_sync_path", os.path.abspath(yaml_path))
                self._set_meta(conn, "yaml_sync_mtime_ns", str(st.st_mtime_ns))
                self._set_meta(conn, "yaml_sync_size", str(st.st_size))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def should_import_yaml(self, yaml_path: str) -> bool:
        """Return True if SQLite is uninitialized OR config.yaml was edited externally."""
        with self._lock:
            conn = self._connect()
            if not self._get_meta(conn, "initialized", ""):
                return True
            if not yaml_path or not os.path.exists(yaml_path):
                return False
            try:
                st = os.stat(yaml_path)
            except OSError:
                return False
            synced_path = self._get_meta(conn, "yaml_sync_path", "")
            synced_mtime = int(self._get_meta(conn, "yaml_sync_mtime_ns", "0") or 0)
            synced_size = int(self._get_meta(conn, "yaml_sync_size", "-1") or -1)
            last_db_write = int(self._get_meta(conn, "last_db_write_ns", "0") or 0)
            if synced_path and os.path.normcase(synced_path) != os.path.normcase(os.path.abspath(yaml_path)):
                return True
            if st.st_mtime_ns == synced_mtime and st.st_size == synced_size:
                return False
            # YAML differs from last recorded mirror. Re-import ONLY if YAML was
            # modified strictly AFTER our last SQLite write (hand-edit / test seed),
            # not when SQLite is ahead of an unflushed debounced mirror after a crash.
            if st.st_mtime_ns > last_db_write:
                return True
            return False

    # ------------------------------------------------------------------
    # Full config read & diff-aware write
    # ------------------------------------------------------------------

    def load_full_config(self, decrypt: bool = True) -> Dict[str, Any]:
        """Reconstruct the canonical config dict from SQLite tables."""
        with self._lock:
            conn = self._connect()
            # 1. Load providers + connections + models
            prov_rows = conn.execute(
                "SELECT id, meta_json, has_connections_key, has_models_key "
                "FROM providers ORDER BY sort_order ASC, id ASC"
            ).fetchall()
            providers: Dict[str, Any] = {}
            for r in prov_rows:
                pid = str(r["id"])
                meta = json.loads(r["meta_json"]) if r["meta_json"] else {}
                if not isinstance(meta, dict):
                    meta = {}
                if r["has_connections_key"]:
                    meta["connections"] = []
                if r["has_models_key"]:
                    meta["models"] = []
                providers[pid] = meta

            conn_rows = conn.execute(
                "SELECT provider_id, conn_json FROM provider_connections "
                "ORDER BY provider_id ASC, sort_order ASC, seq ASC"
            ).fetchall()
            for r in conn_rows:
                pid = str(r["provider_id"])
                if pid in providers and isinstance(providers[pid], dict):
                    c_obj = json.loads(r["conn_json"])
                    providers[pid].setdefault("connections", []).append(c_obj)

            model_rows = conn.execute(
                "SELECT provider_id, model_json FROM provider_models "
                "ORDER BY provider_id ASC, sort_order ASC, seq ASC"
            ).fetchall()
            for r in model_rows:
                pid = str(r["provider_id"])
                if pid in providers and isinstance(providers[pid], dict):
                    m_obj = json.loads(r["model_json"])
                    providers[pid].setdefault("models", []).append(m_obj)

            # 2. Load top-level settings sections in original order
            sec_rows = conn.execute(
                "SELECT section, json_val FROM settings_sections ORDER BY sort_order ASC, section ASC"
            ).fetchall()
            cfg: Dict[str, Any] = {}
            has_providers_placeholder = False
            for r in sec_rows:
                sec = str(r["section"])
                if sec == "__providers_placeholder__":
                    cfg["providers"] = providers
                    has_providers_placeholder = True
                else:
                    cfg[sec] = json.loads(r["json_val"])
            if not has_providers_placeholder:
                # Place providers first for YAML compatibility
                cfg = {"providers": providers, **cfg}

            # 3. Load error_prevention_state if present
            ep_rows = conn.execute(
                "SELECT state_key, json_val FROM error_prevention_state ORDER BY state_key ASC"
            ).fetchall()
            if ep_rows or self._get_meta(conn, "has_ep_state_key", "") == "1":
                cfg["error_prevention_state"] = {
                    str(r["state_key"]): json.loads(r["json_val"]) for r in ep_rows
                }

            return decrypt_config_secrets(cfg) if decrypt else cfg

    def save_full_config(
        self,
        config: Dict[str, Any],
        *,
        already_encrypted: bool = False,
        yaml_sync_path: Optional[str] = None,
    ) -> int:
        """Persist a full config dict into SQLite in one diff-aware WAL transaction.

        Unchanged ``provider_models`` and ``provider_connections`` are skipped by
        per-provider digest comparison so even full-config saves stay fast.
        """
        if not isinstance(config, dict):
            raise ValueError("config must be a dict")
        enc_cfg = (
            config
            if already_encrypted
            else encrypt_config_secrets(clone_config_for_encryption(config))
        )
        raw_provs = config.get("providers")
        if not isinstance(raw_provs, dict):
            raw_provs = {}
        now = time.time()

        with self._lock:
            conn = self._connect()
            next_conns_digest = dict(self._conns_digest)
            next_models_digest = dict(self._models_digest)
            conn.execute("BEGIN IMMEDIATE")
            try:
                # 1. Settings sections (preserve top-level key ordering)
                existing_secs = {
                    str(r["section"]): (str(r["json_val"]), int(r["sort_order"]), int(r["rev"]))
                    for r in conn.execute("SELECT section, json_val, sort_order, rev FROM settings_sections").fetchall()
                }
                seen_secs = set()
                sort_i = 0
                for key, val in enc_cfg.items():
                    if key == "error_prevention_state":
                        continue
                    sec_name = "__providers_placeholder__" if key == "providers" else str(key)
                    seen_secs.add(sec_name)
                    payload = "null" if sec_name == "__providers_placeholder__" else _json_dumps(val)
                    prev = existing_secs.get(sec_name)
                    if prev is None:
                        conn.execute(
                            "INSERT INTO settings_sections(section, sort_order, json_val, rev, updated_at) "
                            "VALUES (?, ?, ?, 1, ?)",
                            (sec_name, sort_i, payload, now),
                        )
                    else:
                        sec_diff = prev[0] != payload
                        if sec_diff and sec_name == "admin":
                            try:
                                prev_obj = _decrypt_section_copy("admin", json.loads(prev[0]))
                                cur_obj = _decrypt_section_copy("admin", val)
                                sec_diff = _canonical_json_dumps(prev_obj) != _canonical_json_dumps(cur_obj)
                            except Exception:
                                sec_diff = True
                        if sec_diff or prev[1] != sort_i:
                            conn.execute(
                                "UPDATE settings_sections SET sort_order = ?, json_val = ?, rev = rev + 1, updated_at = ? "
                                "WHERE section = ?",
                                (sort_i, payload, now, sec_name),
                            )
                    sort_i += 1
                for stale_sec in set(existing_secs.keys()) - seen_secs:
                    conn.execute("DELETE FROM settings_sections WHERE section = ?", (stale_sec,))

                # 2. Providers, connections, models
                provs = enc_cfg.get("providers")
                if not isinstance(provs, dict):
                    provs = {}
                existing_provs = {
                    str(r["id"]): (
                        int(r["sort_order"]),
                        str(r["meta_json"]),
                        int(r["has_connections_key"]),
                        int(r["has_models_key"]),
                    )
                    for r in conn.execute(
                        "SELECT id, sort_order, meta_json, has_connections_key, has_models_key FROM providers"
                    ).fetchall()
                }
                seen_pids = set()
                for p_idx, (pid, pdata) in enumerate(provs.items()):
                    pid_s = str(pid)
                    seen_pids.add(pid_s)
                    raw_pdata = raw_provs.get(pid)
                    if isinstance(pdata, dict):
                        has_conns = 1 if "connections" in pdata else 0
                        has_models = 1 if "models" in pdata else 0
                        conns_list = pdata.get("connections") if isinstance(pdata.get("connections"), list) else []
                        models_list = pdata.get("models") if isinstance(pdata.get("models"), list) else []
                        meta_only = {
                            k: v for k, v in pdata.items() if k not in ("connections", "models")
                        }
                    else:
                        has_conns = 0
                        has_models = 0
                        conns_list = []
                        models_list = []
                        meta_only = {}
                    raw_conns_list = (
                        raw_pdata.get("connections")
                        if isinstance(raw_pdata, dict) and isinstance(raw_pdata.get("connections"), list)
                        else conns_list
                    )
                    raw_meta_only = (
                        {k: v for k, v in raw_pdata.items() if k not in ("connections", "models")}
                        if isinstance(raw_pdata, dict)
                        else meta_only
                    )
                    meta_json = _json_dumps(meta_only)
                    prev_p = existing_provs.get(pid_s)
                    meta_changed = False
                    if prev_p is None:
                        conn.execute(
                            "INSERT INTO providers(id, sort_order, meta_json, has_connections_key, has_models_key, rev, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, 1, ?)",
                            (pid_s, p_idx, meta_json, has_conns, has_models, now),
                        )
                    else:
                        prev_meta_diff = prev_p[1] != meta_json
                        if prev_meta_diff:
                            try:
                                prev_meta_obj = json.loads(prev_p[1]) if prev_p[1] else {}
                                prev_meta_diff = _canonical_meta_digest(prev_meta_obj) != _canonical_meta_digest(raw_meta_only)
                            except Exception:
                                prev_meta_diff = True
                        if prev_p[0] != p_idx or prev_meta_diff or prev_p[2] != has_conns or prev_p[3] != has_models:
                            meta_changed = True
                            conn.execute(
                                "UPDATE providers SET sort_order = ?, meta_json = ?, has_connections_key = ?, "
                                "has_models_key = ?, rev = rev + 1, updated_at = ? WHERE id = ?",
                                (p_idx, meta_json, has_conns, has_models, now, pid_s),
                            )

                    # Diff-aware connections sync per provider using canonical decrypted digest
                    # so fresh Fernet IVs never trigger false rewrites or reset connection revs.
                    conns_dig = _canonical_conns_digest(raw_conns_list)
                    if prev_p is not None and pid_s not in next_conns_digest:
                        next_conns_digest[pid_s] = self._compute_db_conns_digest_locked(conn, pid_s)
                    conns_changed = prev_p is None or next_conns_digest.get(pid_s) != conns_dig
                    if conns_changed:
                        existing_conn_rows = []
                        if prev_p is not None:
                            existing_conn_rows = conn.execute(
                                "SELECT seq, sort_order, conn_id, conn_json, rev FROM provider_connections "
                                "WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
                                (pid_s,),
                            ).fetchall()
                        prev_by_id: Dict[str, collections.deque] = collections.defaultdict(collections.deque)
                        prev_by_idx: Dict[int, sqlite3.Row] = {}
                        used_prev_seqs = set()
                        for r_idx, erow in enumerate(existing_conn_rows):
                            prev_by_idx[r_idx] = erow
                            if erow["conn_id"]:
                                prev_by_id[str(erow["conn_id"])].append(erow)

                        conns_serialized = [_json_dumps(c) for c in conns_list]
                        insert_rows = []
                        for c_idx, (c, c_json) in enumerate(zip(conns_list, conns_serialized)):
                            cid_s = str(c.get("id") or "") if isinstance(c, dict) else ""
                            matched_row = None
                            if cid_s and prev_by_id.get(cid_s):
                                q = prev_by_id[cid_s]
                                while q and int(q[0]["seq"]) in used_prev_seqs:
                                    q.popleft()
                                if q:
                                    matched_row = q.popleft()
                            if matched_row is None:
                                cand_row = prev_by_idx.get(c_idx)
                                if cand_row is not None and int(cand_row["seq"]) not in used_prev_seqs:
                                    matched_row = cand_row
                            c_rev = 1
                            if matched_row is not None:
                                used_prev_seqs.add(int(matched_row["seq"]))
                                old_rev = int(matched_row["rev"] or 1)
                                raw_c = raw_conns_list[c_idx] if c_idx < len(raw_conns_list) else c
                                try:
                                    old_dec = _decrypt_conn_copy(json.loads(matched_row["conn_json"]))
                                    new_dec = _decrypt_conn_copy(raw_c) if isinstance(raw_c, dict) else raw_c
                                    c_rev = old_rev if _canonical_json_dumps(old_dec) == _canonical_json_dumps(new_dec) else old_rev + 1
                                except Exception:
                                    c_rev = old_rev + 1
                            insert_rows.append((pid_s, c_idx, cid_s, c_json, c_rev, now))

                        conn.execute("DELETE FROM provider_connections WHERE provider_id = ?", (pid_s,))
                        if insert_rows:
                            conn.executemany(
                                "INSERT INTO provider_connections(provider_id, sort_order, conn_id, conn_json, rev, updated_at) "
                                "VALUES (?, ?, ?, ?, ?, ?)",
                                insert_rows,
                            )
                        next_conns_digest[pid_s] = conns_dig

                    # Diff-aware models sync per provider (skips 5,000+ unchanged models!)
                    models_serialized = [_json_dumps(m) for m in models_list]
                    models_dig = _sha256_str("\n".join(models_serialized))
                    if prev_p is not None and pid_s not in next_models_digest:
                        next_models_digest[pid_s] = self._compute_db_models_digest_locked(conn, pid_s)
                    models_changed = prev_p is None or next_models_digest.get(pid_s) != models_dig
                    if models_changed:
                        conn.execute("DELETE FROM provider_models WHERE provider_id = ?", (pid_s,))
                        if models_list:
                            conn.executemany(
                                "INSERT INTO provider_models(provider_id, sort_order, model_id, enabled, model_json) "
                                "VALUES (?, ?, ?, ?, ?)",
                                [
                                    (
                                        pid_s,
                                        m_idx,
                                        str(m.get("id") or "") if isinstance(m, dict) else "",
                                        1 if (not isinstance(m, dict) or m.get("enabled", True)) else 0,
                                        m_json,
                                    )
                                    for m_idx, (m, m_json) in enumerate(zip(models_list, models_serialized))
                                ],
                            )
                        next_models_digest[pid_s] = models_dig

                    # Bump providers.rev whenever connections or models changed even if meta did not,
                    # so optimistic concurrency checks (expected_rev) detect full-save edits.
                    if prev_p is not None and not meta_changed and (conns_changed or models_changed):
                        conn.execute(
                            "UPDATE providers SET rev = rev + 1, updated_at = ? WHERE id = ?",
                            (now, pid_s),
                        )

                for stale_pid in set(existing_provs.keys()) - seen_pids:
                    conn.execute("DELETE FROM providers WHERE id = ?", (stale_pid,))
                    next_conns_digest.pop(stale_pid, None)
                    next_models_digest.pop(stale_pid, None)

                # 3. Error prevention state
                has_ep = "error_prevention_state" in enc_cfg
                self._set_meta(conn, "has_ep_state_key", "1" if has_ep else "0")
                ep_dict = enc_cfg.get("error_prevention_state") if has_ep else {}
                if not isinstance(ep_dict, dict):
                    ep_dict = {}
                existing_ep = {
                    str(r["state_key"]): str(r["json_val"])
                    for r in conn.execute("SELECT state_key, json_val FROM error_prevention_state").fetchall()
                }
                for sk, sv in ep_dict.items():
                    sk_s = str(sk)
                    sv_json = _json_dumps(sv)
                    if existing_ep.get(sk_s) != sv_json:
                        conn.execute(
                            "INSERT INTO error_prevention_state(state_key, json_val, updated_at) "
                            "VALUES (?, ?, ?) ON CONFLICT(state_key) DO UPDATE SET json_val = excluded.json_val, updated_at = excluded.updated_at",
                            (sk_s, sv_json, now),
                        )
                for stale_sk in set(existing_ep.keys()) - {str(k) for k in ep_dict.keys()}:
                    conn.execute("DELETE FROM error_prevention_state WHERE state_key = ?", (stale_sk,))

                self._set_meta(conn, "initialized", "1")
                rev = self._bump_config_rev(conn)
                if yaml_sync_path and os.path.exists(yaml_sync_path):
                    try:
                        st = os.stat(yaml_sync_path)
                        self._set_meta(conn, "yaml_sync_path", os.path.abspath(yaml_sync_path))
                        self._set_meta(conn, "yaml_sync_mtime_ns", str(st.st_mtime_ns))
                        self._set_meta(conn, "yaml_sync_size", str(st.st_size))
                    except OSError:
                        pass
                conn.execute("COMMIT")
                self._conns_digest = next_conns_digest
                self._models_digest = next_models_digest
                return rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------
    # Granular single-row operations (< 2 ms each)
    # ------------------------------------------------------------------

    def get_provider(self, provider_id: str, include_models: bool = True, decrypt: bool = True) -> Optional[Tuple[Dict[str, Any], int]]:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT meta_json, has_connections_key, has_models_key, rev FROM providers WHERE id = ?",
                (provider_id,),
            ).fetchone()
            if row is None:
                return None
            meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
            if decrypt:
                meta = _decrypt_provider_meta_copy(meta)
            c_rows = conn.execute(
                "SELECT conn_json FROM provider_connections WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
                (provider_id,),
            ).fetchall()
            if c_rows or row["has_connections_key"]:
                conns = [json.loads(r["conn_json"]) for r in c_rows]
                meta["connections"] = [_decrypt_conn_copy(c) for c in conns] if decrypt else conns
            if include_models:
                m_rows = conn.execute(
                    "SELECT model_json FROM provider_models WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
                    (provider_id,),
                ).fetchall()
                if m_rows or row["has_models_key"]:
                    meta["models"] = [json.loads(r["model_json"]) for r in m_rows]
            return meta, int(row["rev"])

    def patch_provider(
        self,
        provider_id: str,
        patch: Dict[str, Any],
        *,
        expected_rev: Optional[int] = None,
        connection_updates: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """Atomically patch metadata fields (and optional connection proxy updates)
        of a single provider in one transaction without touching models."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT meta_json, rev FROM providers WHERE id = ?",
                    (provider_id,),
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                cur_rev = int(row["rev"])
                if expected_rev is not None and int(expected_rev) != cur_rev:
                    conn.execute("ROLLBACK")
                    latest = self.get_provider(provider_id, include_models=False, decrypt=True)
                    raise RevisionConflictError(
                        f"Provider '{provider_id}' revision conflict (expected {expected_rev}, current {cur_rev})",
                        current_rev=cur_rev,
                        latest=latest[0] if latest else None,
                    )
                meta = json.loads(row["meta_json"]) if row["meta_json"] else {}
                clean_patch = {
                    k: v for k, v in (patch or {}).items()
                    if k not in ("connections", "models", "_rev", "expected_rev", "_propagate_proxy")
                }
                for k, v in clean_patch.items():
                    if v is None and k in ("proxy_url", "auto_proxy_hub", "header_profile", "header_custom", "namespace"):
                        meta.pop(k, None)
                    else:
                        meta[k] = v
                enc_meta = _encrypt_provider_meta_copy(meta)
                if connection_updates is not None:
                    c_rows = conn.execute(
                        "SELECT seq, conn_json FROM provider_connections "
                        "WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
                        (provider_id,),
                    ).fetchall()
                    for idx, crow in enumerate(c_rows):
                        if idx >= len(connection_updates) or not isinstance(connection_updates[idx], dict):
                            continue
                        existing_c = _decrypt_conn_copy(json.loads(crow["conn_json"]))
                        upd_c = connection_updates[idx]
                        for ck in ("proxy_url", "proxy_lane_meta"):
                            if ck in upd_c:
                                if upd_c[ck] is None:
                                    existing_c.pop(ck, None)
                                else:
                                    existing_c[ck] = upd_c[ck]
                        enc_c = _encrypt_conn_copy(existing_c)
                        conn.execute(
                            "UPDATE provider_connections SET conn_id = ?, conn_json = ?, rev = rev + 1, updated_at = ? "
                            "WHERE seq = ?",
                            (str(enc_c.get("id") or ""), _json_dumps(enc_c), now, int(crow["seq"])),
                        )
                new_rev = cur_rev + 1
                conn.execute(
                    "UPDATE providers SET meta_json = ?, rev = ?, updated_at = ? WHERE id = ?",
                    (_json_dumps(enc_meta), new_rev, now, provider_id),
                )
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                if connection_updates is not None:
                    self._refresh_conns_digest_locked(conn, provider_id)
                return _decrypt_provider_meta_copy(enc_meta), new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def create_provider(self, provider_id: str, provider_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """Insert a new provider row (plus optional connections/models)."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                exists = conn.execute("SELECT 1 FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if exists is not None:
                    conn.execute("ROLLBACK")
                    raise ValueError(f"Provider '{provider_id}' already exists")
                max_row = conn.execute("SELECT COALESCE(MAX(sort_order), -1) AS m FROM providers").fetchone()
                next_order = int(max_row["m"]) + 1
                pdata = dict(provider_data or {})
                conns_list = pdata.pop("connections", None)
                models_list = pdata.pop("models", None)
                has_conns = 1 if isinstance(conns_list, list) else 0
                has_models = 1 if isinstance(models_list, list) else 0
                enc_meta = _encrypt_provider_meta_copy(pdata)
                conn.execute(
                    "INSERT INTO providers(id, sort_order, meta_json, has_connections_key, has_models_key, rev, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 1, ?)",
                    (provider_id, next_order, _json_dumps(enc_meta), has_conns, has_models, now),
                )
                next_conns_dig: Optional[str] = None
                next_models_dig: Optional[str] = None
                if isinstance(conns_list, list):
                    valid_conns = [c for c in conns_list if isinstance(c, dict)]
                    enc_conns = [_encrypt_conn_copy(c) for c in valid_conns]
                    conns_ser = [_json_dumps(c) for c in enc_conns]
                    conn.executemany(
                        "INSERT INTO provider_connections(provider_id, sort_order, conn_id, conn_json, rev, updated_at) "
                        "VALUES (?, ?, ?, ?, 1, ?)",
                        [
                            (provider_id, idx, str(c.get("id") or ""), cj, now)
                            for idx, (c, cj) in enumerate(zip(enc_conns, conns_ser))
                        ],
                    )
                    next_conns_dig = _canonical_conns_digest(valid_conns)
                if isinstance(models_list, list):
                    models_ser = [_json_dumps(m) for m in models_list]
                    conn.executemany(
                        "INSERT INTO provider_models(provider_id, sort_order, model_id, enabled, model_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [
                            (
                                provider_id,
                                idx,
                                str(m.get("id") or "") if isinstance(m, dict) else "",
                                1 if (not isinstance(m, dict) or m.get("enabled", True)) else 0,
                                mj,
                            )
                            for idx, (m, mj) in enumerate(zip(models_list, models_ser))
                        ],
                    )
                    next_models_dig = _sha256_str("\n".join(models_ser))
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                if next_conns_dig is not None:
                    self._conns_digest[provider_id] = next_conns_dig
                if next_models_dig is not None:
                    self._models_digest[provider_id] = next_models_dig
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            res = self.get_provider(provider_id, include_models=True, decrypt=True)
            assert res is not None
            return res

    def delete_provider(self, provider_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute("DELETE FROM providers WHERE id = ?", (provider_id,))
                deleted = cur.rowcount > 0
                if deleted:
                    self._bump_config_rev(conn)
                conn.execute("COMMIT")
                if deleted:
                    self._conns_digest.pop(provider_id, None)
                    self._models_digest.pop(provider_id, None)
                return deleted
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def _find_connection_row(self, conn: sqlite3.Connection, provider_id: str, conn_ref: Any) -> Optional[sqlite3.Row]:
        rows = conn.execute(
            "SELECT seq, sort_order, conn_id, conn_json, rev FROM provider_connections "
            "WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
            (provider_id,),
        ).fetchall()
        if not rows:
            return None
        # Match by explicit conn_id first
        ref_str = str(conn_ref)
        for r in rows:
            if r["conn_id"] and str(r["conn_id"]) == ref_str:
                return r
        # Fallback: numeric list index (legacy connections without an id)
        try:
            idx = int(conn_ref)
            if 0 <= idx < len(rows):
                return rows[idx]
        except (TypeError, ValueError):
            pass
        return None

    def _compute_db_conns_digest_locked(self, conn: sqlite3.Connection, provider_id: str) -> str:
        rows = conn.execute(
            "SELECT conn_json FROM provider_connections WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
            (provider_id,),
        ).fetchall()
        objs: List[Any] = []
        for r in rows:
            try:
                objs.append(json.loads(r["conn_json"]))
            except Exception:
                objs.append(str(r["conn_json"]))
        return _canonical_conns_digest(objs)

    def _compute_db_models_digest_locked(self, conn: sqlite3.Connection, provider_id: str) -> str:
        rows = conn.execute(
            "SELECT model_json FROM provider_models WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
            (provider_id,),
        ).fetchall()
        return _sha256_str("\n".join(str(r["model_json"]) for r in rows))

    def _refresh_conns_digest_locked(self, conn: sqlite3.Connection, provider_id: str) -> None:
        self._conns_digest[provider_id] = self._compute_db_conns_digest_locked(conn, provider_id)

    def _refresh_models_digest_locked(self, conn: sqlite3.Connection, provider_id: str) -> None:
        self._models_digest[provider_id] = self._compute_db_models_digest_locked(conn, provider_id)

    def _remap_model_connection_indexes_locked(
        self,
        conn: sqlite3.Connection,
        provider_id: str,
        transform,
    ) -> bool:
        """Transform ``model.connection_indexes`` on any model row that carries one."""
        m_rows = conn.execute(
            "SELECT seq, model_json FROM provider_models "
            "WHERE provider_id = ? AND model_json LIKE '%\"connection_indexes\"%'",
            (provider_id,),
        ).fetchall()
        changed = False
        for mr in m_rows:
            try:
                m_obj = json.loads(mr["model_json"])
            except Exception:
                continue
            if not isinstance(m_obj, dict) or not isinstance(m_obj.get("connection_indexes"), list):
                continue
            old_ci = list(m_obj["connection_indexes"])
            new_ci = transform(old_ci)
            if new_ci != old_ci:
                m_obj["connection_indexes"] = new_ci
                conn.execute(
                    "UPDATE provider_models SET model_json = ? WHERE seq = ?",
                    (_json_dumps(m_obj), int(mr["seq"])),
                )
                changed = True
        return changed

    def add_connection(self, provider_id: str, conn_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """Append a single connection row to a provider in < 2 ms."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                cnt_row = conn.execute(
                    "SELECT COUNT(*) AS c, COALESCE(MAX(sort_order), -1) AS m "
                    "FROM provider_connections WHERE provider_id = ?",
                    (provider_id,),
                ).fetchone()
                new_list_idx = int(cnt_row["c"])
                next_order = int(cnt_row["m"]) + 1
                item = dict(conn_data or {})
                if not item.get("id"):
                    item["id"] = secrets.token_urlsafe(12)
                enc_item = _encrypt_conn_copy(item)
                conn.execute(
                    "INSERT INTO provider_connections(provider_id, sort_order, conn_id, conn_json, rev, updated_at) "
                    "VALUES (?, ?, ?, ?, 1, ?)",
                    (provider_id, next_order, str(enc_item["id"]), _json_dumps(enc_item), now),
                )
                # Orphan-key coverage: extend every model's connection_indexes allow-list
                models_remapped = self._remap_model_connection_indexes_locked(
                    conn,
                    provider_id,
                    lambda ci: sorted(set(ci) | {new_list_idx}),
                )
                new_rev = int(prow["rev"]) + 1
                conn.execute(
                    "UPDATE providers SET has_connections_key = 1, rev = ?, updated_at = ? WHERE id = ?",
                    (new_rev, now, provider_id),
                )
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                self._refresh_conns_digest_locked(conn, provider_id)
                if models_remapped:
                    self._refresh_models_digest_locked(conn, provider_id)
                return _decrypt_conn_copy(enc_item), new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def patch_connection(
        self,
        provider_id: str,
        conn_ref: Any,
        patch: Dict[str, Any],
        *,
        expected_rev: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """Patch fields on a single connection row without touching siblings or models."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                cur_rev = int(prow["rev"])
                if expected_rev is not None and int(expected_rev) != cur_rev:
                    conn.execute("ROLLBACK")
                    latest = self.get_provider(provider_id, include_models=False, decrypt=True)
                    raise RevisionConflictError(
                        f"Provider '{provider_id}' revision conflict (expected {expected_rev}, current {cur_rev})",
                        current_rev=cur_rev,
                        latest=latest[0] if latest else None,
                    )
                crow = self._find_connection_row(conn, provider_id, conn_ref)
                if crow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Connection '{conn_ref}' not found in provider '{provider_id}'")
                existing = _decrypt_conn_copy(json.loads(crow["conn_json"]))
                for k, v in (patch or {}).items():
                    if k in ("_rev", "expected_rev"):
                        continue
                    # Guard: never overwrite an existing non-empty secret with an accidental blank/null
                    # unless caller explicitly passes _allow_blank_key=True
                    if k in _SENSITIVE_CONN_FIELDS and v in ("", None) and existing.get(k) and not patch.get("_allow_blank_key"):
                        continue
                    if k == "_allow_blank_key":
                        continue
                    if v is None and k in ("proxy_url", "proxy_lane_meta"):
                        existing.pop(k, None)
                    else:
                        existing[k] = v
                enc_item = _encrypt_conn_copy(existing)
                conn.execute(
                    "UPDATE provider_connections SET conn_id = ?, conn_json = ?, rev = rev + 1, updated_at = ? "
                    "WHERE seq = ?",
                    (str(enc_item.get("id") or ""), _json_dumps(enc_item), now, int(crow["seq"])),
                )
                new_rev = cur_rev + 1
                conn.execute(
                    "UPDATE providers SET rev = ?, updated_at = ? WHERE id = ?",
                    (new_rev, now, provider_id),
                )
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                self._refresh_conns_digest_locked(conn, provider_id)
                return _decrypt_conn_copy(enc_item), new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def delete_connection(self, provider_id: str, conn_ref: Any) -> Tuple[bool, int]:
        """Delete a single connection row and re-pack sort_order."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                crow = self._find_connection_row(conn, provider_id, conn_ref)
                if crow is None:
                    conn.execute("ROLLBACK")
                    return False, int(prow["rev"])
                all_before = conn.execute(
                    "SELECT seq FROM provider_connections WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
                    (provider_id,),
                ).fetchall()
                deleted_idx = next(
                    (i for i, r in enumerate(all_before) if int(r["seq"]) == int(crow["seq"])),
                    None,
                )
                conn.execute("DELETE FROM provider_connections WHERE seq = ?", (int(crow["seq"]),))
                remaining = conn.execute(
                    "SELECT seq FROM provider_connections WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
                    (provider_id,),
                ).fetchall()
                for idx, r in enumerate(remaining):
                    conn.execute("UPDATE provider_connections SET sort_order = ? WHERE seq = ?", (idx, int(r["seq"])))
                models_remapped = False
                if deleted_idx is not None:
                    models_remapped = self._remap_model_connection_indexes_locked(
                        conn,
                        provider_id,
                        lambda ci, di=deleted_idx: [
                            (x - 1 if isinstance(x, int) and x > di else x)
                            for x in ci
                            if x != di
                        ],
                    )
                new_rev = int(prow["rev"]) + 1
                conn.execute("UPDATE providers SET rev = ?, updated_at = ? WHERE id = ?", (new_rev, now, provider_id))
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                self._refresh_conns_digest_locked(conn, provider_id)
                if models_remapped:
                    self._refresh_models_digest_locked(conn, provider_id)
                return True, new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def reorder_connections(self, provider_id: str, order: List[Any]) -> Tuple[List[Dict[str, Any]], int]:
        """Reorder a provider's connections by list of conn_ids or original 0-based indices."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                rows = conn.execute(
                    "SELECT seq, conn_id, conn_json FROM provider_connections "
                    "WHERE provider_id = ? ORDER BY sort_order ASC, seq ASC",
                    (provider_id,),
                ).fetchall()
                if not rows:
                    conn.execute("COMMIT")
                    return [], int(prow["rev"])
                import collections
                used_seqs = set()
                ordered_rows: List[sqlite3.Row] = []
                by_id: Dict[str, collections.deque] = collections.defaultdict(collections.deque)
                for r in rows:
                    if r["conn_id"]:
                        by_id[str(r["conn_id"])].append(r)
                for ref in (order or []):
                    r = None
                    if isinstance(ref, int) and not isinstance(ref, bool):
                        if 0 <= ref < len(rows):
                            r = rows[ref]
                    else:
                        q = by_id.get(str(ref))
                        while q and int(q[0]["seq"]) in used_seqs:
                            q.popleft()
                        if q:
                            r = q.popleft()
                        elif isinstance(ref, str) and ref.isdigit():
                            idx = int(ref)
                            if 0 <= idx < len(rows):
                                r = rows[idx]
                    if r is not None and int(r["seq"]) not in used_seqs:
                        ordered_rows.append(r)
                        used_seqs.add(int(r["seq"]))
                # Append any unreferenced rows at the tail so reorder never deletes connections
                for r in rows:
                    if int(r["seq"]) not in used_seqs:
                        ordered_rows.append(r)
                        used_seqs.add(int(r["seq"]))
                old_idx_by_seq = {int(r["seq"]): i for i, r in enumerate(rows)}
                idx_remap = {}
                for new_idx, r in enumerate(ordered_rows):
                    old_idx = old_idx_by_seq.get(int(r["seq"]))
                    if old_idx is not None:
                        idx_remap[old_idx] = new_idx
                    conn.execute(
                        "UPDATE provider_connections SET sort_order = ? WHERE seq = ?",
                        (new_idx, int(r["seq"])),
                    )
                models_remapped = False
                if any(k != v for k, v in idx_remap.items()):
                    models_remapped = self._remap_model_connection_indexes_locked(
                        conn,
                        provider_id,
                        lambda ci, rm=idx_remap: [rm.get(x, x) for x in ci],
                    )
                new_rev = int(prow["rev"]) + 1
                conn.execute("UPDATE providers SET rev = ?, updated_at = ? WHERE id = ?", (new_rev, now, provider_id))
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                self._refresh_conns_digest_locked(conn, provider_id)
                if models_remapped:
                    self._refresh_models_digest_locked(conn, provider_id)
                return [_decrypt_conn_copy(json.loads(r["conn_json"])) for r in ordered_rows], new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def patch_model(self, provider_id: str, model_id: str, patch: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], int]:
        """Update a single model row in < 1 ms (never touches the other 5,113 models)."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                rows = conn.execute(
                    "SELECT seq, model_json FROM provider_models WHERE provider_id = ? AND model_id = ?",
                    (provider_id, model_id),
                ).fetchall()
                if not rows:
                    conn.execute("ROLLBACK")
                    return None, int(prow["rev"])
                updated_obj = None
                for r in rows:
                    m_obj = json.loads(r["model_json"])
                    if isinstance(m_obj, dict):
                        for k, v in (patch or {}).items():
                            if k not in ("_rev", "expected_rev"):
                                m_obj[k] = v
                        enabled_flag = 1 if m_obj.get("enabled", True) else 0
                        conn.execute(
                            "UPDATE provider_models SET model_id = ?, enabled = ?, model_json = ? WHERE seq = ?",
                            (str(m_obj.get("id") or model_id), enabled_flag, _json_dumps(m_obj), int(r["seq"])),
                        )
                        updated_obj = m_obj
                new_rev = int(prow["rev"]) + 1
                conn.execute("UPDATE providers SET rev = ?, updated_at = ? WHERE id = ?", (new_rev, now, provider_id))
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                self._refresh_models_digest_locked(conn, provider_id)
                return updated_obj, new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def upsert_model(self, provider_id: str, model_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        """Insert or update a single model entry in a provider's catalog."""
        now = time.time()
        m_id = str((model_data or {}).get("id") or "").strip()
        if not m_id:
            raise ValueError("model_data.id is required")
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                existing = conn.execute(
                    "SELECT seq, model_json FROM provider_models WHERE provider_id = ? AND model_id = ? LIMIT 1",
                    (provider_id, m_id),
                ).fetchone()
                if existing is not None:
                    m_obj = json.loads(existing["model_json"])
                    if not isinstance(m_obj, dict):
                        m_obj = {}
                    m_obj.update(model_data)
                    enabled_flag = 1 if m_obj.get("enabled", True) else 0
                    conn.execute(
                        "UPDATE provider_models SET enabled = ?, model_json = ? WHERE seq = ?",
                        (enabled_flag, _json_dumps(m_obj), int(existing["seq"])),
                    )
                else:
                    max_row = conn.execute(
                        "SELECT COALESCE(MAX(sort_order), -1) AS m FROM provider_models WHERE provider_id = ?",
                        (provider_id,),
                    ).fetchone()
                    next_order = int(max_row["m"]) + 1
                    m_obj = dict(model_data)
                    enabled_flag = 1 if m_obj.get("enabled", True) else 0
                    conn.execute(
                        "INSERT INTO provider_models(provider_id, sort_order, model_id, enabled, model_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (provider_id, next_order, m_id, enabled_flag, _json_dumps(m_obj)),
                    )
                new_rev = int(prow["rev"]) + 1
                conn.execute(
                    "UPDATE providers SET has_models_key = 1, rev = ?, updated_at = ? WHERE id = ?",
                    (new_rev, now, provider_id),
                )
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                self._refresh_models_digest_locked(conn, provider_id)
                return m_obj, new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def delete_model(self, provider_id: str, model_id: str) -> Tuple[bool, int]:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                cur = conn.execute(
                    "DELETE FROM provider_models WHERE provider_id = ? AND model_id = ?",
                    (provider_id, model_id),
                )
                deleted = cur.rowcount > 0
                new_rev = int(prow["rev"])
                if deleted:
                    new_rev += 1
                    conn.execute("UPDATE providers SET rev = ?, updated_at = ? WHERE id = ?", (new_rev, now, provider_id))
                    self._bump_config_rev(conn)
                conn.execute("COMMIT")
                if deleted:
                    self._refresh_models_digest_locked(conn, provider_id)
                return deleted, new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def replace_provider_models(self, provider_id: str, models: List[Dict[str, Any]]) -> int:
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                prow = conn.execute("SELECT rev FROM providers WHERE id = ?", (provider_id,)).fetchone()
                if prow is None:
                    conn.execute("ROLLBACK")
                    raise KeyError(f"Provider '{provider_id}' not found")
                conn.execute("DELETE FROM provider_models WHERE provider_id = ?", (provider_id,))
                models_ser = [_json_dumps(m) for m in (models or [])]
                if models:
                    conn.executemany(
                        "INSERT INTO provider_models(provider_id, sort_order, model_id, enabled, model_json) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [
                            (
                                provider_id,
                                idx,
                                str(m.get("id") or "") if isinstance(m, dict) else "",
                                1 if (not isinstance(m, dict) or m.get("enabled", True)) else 0,
                                mj,
                            )
                            for idx, (m, mj) in enumerate(zip(models, models_ser))
                        ],
                    )
                new_rev = int(prow["rev"]) + 1
                conn.execute(
                    "UPDATE providers SET has_models_key = 1, rev = ?, updated_at = ? WHERE id = ?",
                    (new_rev, now, provider_id),
                )
                next_models_dig = _sha256_str("\n".join(models_ser))
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                self._models_digest[provider_id] = next_models_dig
                return new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def patch_section(
        self,
        section: str,
        value: Any,
        *,
        merge: bool = True,
        expected_rev: Optional[int] = None,
    ) -> Tuple[Any, int]:
        """Update a single top-level settings section (e.g. tools, admin, combos, aliases)."""
        if section in ("providers", "error_prevention_state", "__providers_placeholder__"):
            raise ValueError(f"Section '{section}' must use its dedicated endpoint")
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT json_val, rev FROM settings_sections WHERE section = ?",
                    (section,),
                ).fetchone()
                cur_rev = int(row["rev"]) if row is not None else 0
                if expected_rev is not None and int(expected_rev) != cur_rev:
                    conn.execute("ROLLBACK")
                    latest_val = _decrypt_section_copy(section, json.loads(row["json_val"])) if row else None
                    raise RevisionConflictError(
                        f"Section '{section}' revision conflict (expected {expected_rev}, current {cur_rev})",
                        current_rev=cur_rev,
                        latest=latest_val,
                    )
                if merge and row is not None and isinstance(value, dict):
                    existing = _decrypt_section_copy(section, json.loads(row["json_val"]))
                    if isinstance(existing, dict):
                        merged = dict(existing)
                        merged.update(value)
                        new_val = merged
                    else:
                        new_val = value
                else:
                    new_val = value
                enc_val = _encrypt_section_copy(section, new_val)
                payload = _json_dumps(enc_val)
                new_rev = cur_rev + 1
                if row is None:
                    max_row = conn.execute("SELECT COALESCE(MAX(sort_order), 0) AS m FROM settings_sections").fetchone()
                    conn.execute(
                        "INSERT INTO settings_sections(section, sort_order, json_val, rev, updated_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (section, int(max_row["m"]) + 1, payload, new_rev, now),
                    )
                else:
                    conn.execute(
                        "UPDATE settings_sections SET json_val = ?, rev = ?, updated_at = ? WHERE section = ?",
                        (payload, new_rev, now, section),
                    )
                self._bump_config_rev(conn)
                conn.execute("COMMIT")
                return _decrypt_section_copy(section, enc_val), new_rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def upsert_error_prevention_entry(self, state_key: str, entry: Optional[Dict[str, Any]]) -> int:
        """Atomically upsert or delete a single error_prevention_state entry (< 1 ms)."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                if entry is None:
                    conn.execute("DELETE FROM error_prevention_state WHERE state_key = ?", (state_key,))
                else:
                    self._set_meta(conn, "has_ep_state_key", "1")
                    conn.execute(
                        "INSERT INTO error_prevention_state(state_key, json_val, updated_at) VALUES (?, ?, ?) "
                        "ON CONFLICT(state_key) DO UPDATE SET json_val = excluded.json_val, updated_at = excluded.updated_at",
                        (state_key, _json_dumps(entry), now),
                    )
                self._set_meta(conn, "last_ep_write_ns", str(time.time_ns()))
                rev = self._bump_config_rev(conn, record_config_write=False)
                conn.execute("COMMIT")
                return rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    def clear_error_prevention_state(self) -> int:
        with self._lock:
            conn = self._connect()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM error_prevention_state")
                self._set_meta(conn, "has_ep_state_key", "1")
                self._set_meta(conn, "last_ep_write_ns", str(time.time_ns()))
                rev = self._bump_config_rev(conn, record_config_write=False)
                conn.execute("COMMIT")
                return rev
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise


_STORE_LOCK = threading.Lock()
_STORE_CACHE: Dict[str, SQLiteConfigStore] = {}


def get_state_store(config_yaml_path: Optional[str] = None) -> SQLiteConfigStore:
    """Return the singleton :class:`SQLiteConfigStore` for the resolved DB path."""
    db_path = resolve_state_db_path(config_yaml_path)
    key = os.path.normcase(db_path)
    with _STORE_LOCK:
        store = _STORE_CACHE.get(key)
        if store is None:
            store = SQLiteConfigStore(db_path)
            _STORE_CACHE[key] = store
        return store


def close_state_stores_under(directory: str) -> None:
    """Close and evict cached SQLite stores rooted inside ``directory``."""
    prefix = os.path.normcase(os.path.abspath(directory))
    if not prefix.endswith(os.sep):
        prefix = prefix + os.sep
    with _STORE_LOCK:
        for key, store in list(_STORE_CACHE.items()):
            if key.startswith(prefix):
                store.close()
                _STORE_CACHE.pop(key, None)


def reset_state_store_cache() -> None:
    """Close and clear cached SQLite store instances (used by test teardown)."""
    with _STORE_LOCK:
        for store in list(_STORE_CACHE.values()):
            store.close()
        _STORE_CACHE.clear()
