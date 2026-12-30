import time
import json
import os
import sqlite3
import threading
import hashlib
import stat as _stat_module
import httpx
from collections import OrderedDict
from datetime import datetime
from contextlib import contextmanager

# Append-only JSONL persistence paths (survive server restarts).
# In-memory lists below remain the hot read path; every new entry is also
# appended to disk, and the tail is reloaded on startup.
_DEFAULT_USAGE_LOG_PATH = "data/usage_stats.jsonl"
_DEFAULT_CONSOLE_LOG_PATH = "data/console_logs.jsonl"
_DEFAULT_USAGE_DB_PATH = "data/usage_stats.sqlite3"
_USAGE_LOG_PATH = _DEFAULT_USAGE_LOG_PATH
_CONSOLE_LOG_PATH = _DEFAULT_CONSOLE_LOG_PATH

_NON_USAGE_PROVIDERS = frozenset({"authenticity"})


def _is_non_usage_provider(provider) -> bool:
    return str(provider or "").strip().lower() in _NON_USAGE_PROVIDERS


def _is_pytest_default_path(path: str, default_path: str) -> bool:
    if "PYTEST_CURRENT_TEST" not in os.environ:
        return False
    try:
        return os.path.abspath(path or "") == os.path.abspath(default_path or "")
    except Exception:
        return False

# ── Log rotation guard ───────────────────────────────────────────────────────
# Prevents unbounded JSONL growth. When a log file exceeds _MAX_LOG_FILE_SIZE,
# it is rewritten with only the most recent _MAX_LOG_ENTRIES entries.
_MAX_LOG_FILE_SIZE = 5_000_000  # 5 MB
_MAX_LOG_ENTRIES = 5_000        # Keep last 5k entries after rotation (console)

# Usage history retention (in-memory list + JSONL archive). Separate from the
# console-log 5k/5 MB policy so rotation cannot silently collapse usage history.
_USAGE_RETENTION = 100_000
_USAGE_MAX_LOG_FILE_SIZE = 50_000_000  # 50 MB — room for ~100k compact JSONL rows


def _rotate_log_file(path, max_entries=_MAX_LOG_ENTRIES):
    """Rewrite a JSONL file keeping only the tail entries. Fail-open."""
    try:
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
        if len(all_lines) <= max_entries:
            return
        tail_lines = all_lines[-max_entries:]
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(tail_lines)
        print(f"[Observability] Rotated '{path}': kept last {max_entries}/{len(all_lines)} entries.", flush=True)
    except Exception as _err:
        print(f"[Observability] rotate failed (non-blocking): {_err}", flush=True)


def _persist_entry(path, entry, max_file_size=_MAX_LOG_FILE_SIZE, max_entries=_MAX_LOG_ENTRIES):
    """Append a single entry as one JSON line to a JSONL file. Fail-open.

    Includes automatic log rotation: if the file exceeds `max_file_size`
    after appending, it is rewritten with only the most recent `max_entries`.
    Optional kwargs preserve the console 5k/5 MB defaults for two-arg callers
    while allowing usage JSONL to retain up to _USAGE_RETENTION entries.
    """
    if _is_pytest_default_path(path, _DEFAULT_USAGE_LOG_PATH) or _is_pytest_default_path(path, _DEFAULT_CONSOLE_LOG_PATH):
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        # Check if rotation is needed after append
        try:
            if os.path.getsize(path) > max_file_size:
                _rotate_log_file(path, max_entries=max_entries)
        except OSError:
            pass
    except Exception as _err:
        # Persistence must NEVER break request logging.
        try:
            print(f"[Observability] persist_entry failed (non-blocking): {_err}", flush=True)
        except UnicodeEncodeError:
            print("[Observability] persist_entry failed (non-blocking): " + str(_err).encode('ascii', 'replace').decode('ascii'), flush=True)


def _load_persisted(path, max_entries=10000):
    """Read up to `max_entries` most-recent entries from a JSONL file. Fail-open.

    Reads the tail of the file so the latest entries are kept when truncating
    to `max_entries`. Corrupt / empty lines are skipped.
    """
    try:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
    except Exception as _err:
        print(f"[Observability] load_persisted failed (non-blocking): {_err}", flush=True)
        return []

    # Keep only the most recent `max_entries` lines before parsing.
    tail_lines = all_lines[-max_entries:] if len(all_lines) > max_entries else all_lines
    entries = []
    for line in tail_lines:
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except (json.JSONDecodeError, ValueError):
            # Skip corrupt lines; fail-open on a per-line basis.
            continue
    return entries


# ── SQLite Usage Store ───────────────────────────────────────────────────────
# Scalable replacement for the in-memory / JSONL usage history.
# Path overridable via `usage_db_path` module global (tests).

_USAGE_DB_PATH = "data/usage_stats.sqlite3"
usage_db_path: str = _USAGE_DB_PATH  # Overridable by tests

_USABLE_SCHEMA = """\
CREATE TABLE IF NOT EXISTS usage_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    ts_epoch REAL NOT NULL,
    provider TEXT,
    model TEXT,
    ttft_ms REAL,
    total_time_ms REAL,
    in_cached INTEGER,
    cache_write_tokens INTEGER,
    in_uncached INTEGER,
    out INTEGER,
    cost REAL,
    savings REAL,
    pricing_version TEXT DEFAULT 'v1',
    error TEXT,
    fel TEXT,
    refusal_class TEXT
);
CREATE TABLE IF NOT EXISTS usage_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_ts_id ON usage_events(ts_epoch DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_usage_provider ON usage_events(provider);
CREATE INDEX IF NOT EXISTS idx_usage_model ON usage_events(model);
CREATE INDEX IF NOT EXISTS idx_usage_provider_model ON usage_events(provider, model);
"""


def _get_usage_db_path() -> str:
    """Return the current SQLite path, falling back to defaults."""
    p = usage_db_path or _USAGE_DB_PATH
    if p:
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    return p


_usage_tls = threading.local()
_USAGE_CONN_CACHE_OVERRIDE: bool | None = None


def _should_cache_usage_conn() -> bool:
    """Cache thread-local SQLite WAL connections in production (~100x faster).

    Under pytest on Windows, legacy tests routinely call ``os.remove(db_path)``
    between calls without closing handles (which triggers WinError 32 if open),
    so caching defaults to off there unless explicitly overridden.
    """
    if _USAGE_CONN_CACHE_OVERRIDE is not None:
        return _USAGE_CONN_CACHE_OVERRIDE
    if "PYTEST_CURRENT_TEST" in os.environ and os.name == "nt":
        return False
    return True


def close_usage_conn() -> None:
    """Close this thread's cached SQLite usage connection, if open."""
    conn = getattr(_usage_tls, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _usage_tls.conn = None
    _usage_tls.path = None
    _usage_tls.inode = None


import atexit as _atexit
_atexit.register(close_usage_conn)


def _get_or_open_usage_conn(db_path: str) -> sqlite3.Connection:
    """Return a per-thread cached SQLite WAL connection for ``db_path``.

    Configures WAL PRAGMAs once per connection instead of reopening and
    re-running 3 PRAGMAs on every request (~100x faster). Auto-reopens
    when ``usage_db_path`` changes or the backing file is replaced.
    """
    abs_path = os.path.abspath(db_path)
    try:
        st = os.stat(abs_path)
        cur_inode = (st.st_dev, st.st_ino)
    except OSError:
        cur_inode = None

    conn = getattr(_usage_tls, "conn", None)
    cached_path = getattr(_usage_tls, "path", None)
    cached_inode = getattr(_usage_tls, "inode", None)

    if conn is not None and cached_path == abs_path:
        if cur_inode is not None and (cached_inode is None or cached_inode == cur_inode):
            return conn
        close_usage_conn()
    elif conn is not None:
        close_usage_conn()

    db = sqlite3.connect(abs_path, timeout=5.0)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA foreign_keys=ON")
    try:
        st = os.stat(abs_path)
        new_inode = (st.st_dev, st.st_ino)
    except OSError:
        new_inode = None
    _usage_tls.conn = db
    _usage_tls.path = abs_path
    _usage_tls.inode = new_inode
    return db


@contextmanager
def _usage_conn():
    """Yield an auto-commit SQLite connection configured for WAL mode."""
    db_path = _get_usage_db_path()
    if _should_cache_usage_conn():
        db = _get_or_open_usage_conn(db_path)
        try:
            yield db
            db.commit()
        except Exception:
            try:
                db.rollback()
            except Exception:
                close_usage_conn()
            raise
        return
    db = sqlite3.connect(db_path, timeout=5.0)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA foreign_keys=ON")
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _ensure_error_column():
    """D1: add usage_events.error column in place if missing. Idempotent."""
    try:
        with _usage_conn() as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(usage_events)").fetchall()]
            if "error" not in cols:
                conn.execute("ALTER TABLE usage_events ADD COLUMN error TEXT")
    except Exception as _e:
        print(f"[UsageStore] error-column migration failed (non-blocking): {_e}", flush=True)


def _ensure_fel_columns():
    """FEL-3: add usage_events.fel / refusal_class columns in place if missing.

    fel           — family tag ("cn"|"gpt"|"claude"|"gemini"|"other") when the
                    Faithful Execution Layer engaged on the request, else NULL.
    refusal_class — opaque numeric verdict code on the final response
                    ("0"=clean, "1"=recovered, "2"=declined, "3"=policy_gate,
                    "4"=filter_gate, "9"=unknown), else NULL.
    Same guarded-ALTER pattern as _ensure_error_column. Idempotent. Fail-open.
    """
    try:
        with _usage_conn() as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(usage_events)").fetchall()]
            if "fel" not in cols:
                conn.execute("ALTER TABLE usage_events ADD COLUMN fel TEXT")
            if "refusal_class" not in cols:
                conn.execute("ALTER TABLE usage_events ADD COLUMN refusal_class TEXT")
    except Exception as _e:
        print(f"[UsageStore] fel-column migration failed (non-blocking): {_e}", flush=True)


def init_usage_store():
    """Create usage_tables and perform one-shot JSONL migration. Idempotent."""
    try:
        _RECENT_REQUEST_ROW_IDS.clear()
        with _usage_conn() as conn:
            conn.executescript(_USABLE_SCHEMA)
        _ensure_error_column()
        _ensure_fel_columns()
        _migrate_jsonl_once()
    except Exception as _e:
        print(f"[UsageStore] init failed (non-blocking): {_e}", flush=True)


def _jsonl_fingerprint(path: str):
    """Compute (mtime, size, md5_hex) fingerprint for a file."""
    try:
        s = os.stat(path)
        h = hashlib.md5()
        try:
            with open(path, "rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
        except OSError:
            pass
        return (s[_stat_module.ST_MTIME], s[_stat_module.ST_SIZE], h.hexdigest())
    except Exception:
        return None


def _meta_get(conn, key, default=None):
    try:
        cur = conn.execute("SELECT value FROM usage_meta WHERE key=?", (key,))
        row = cur.fetchone()
        return row[0] if row else default
    except Exception:
        return default


def _meta_put(conn, key, value):
    try:
        conn.execute(
            "INSERT OR REPLACE INTO usage_meta(key, value) VALUES (?, ?)",
            (key, value),
        )
    except Exception:
        pass


def _migrate_jsonl_once():
    """One-time import of surviving lines from the usage JSONL archive."""
    src = _USAGE_LOG_PATH  # direct module-level ref (works inside this module)
    fp = _jsonl_fingerprint(src)
    if fp is None:
        try:
            with _usage_conn() as conn:
                existing = _meta_get(conn, "jsonl_migrated")
                if existing is None:
                    _meta_put(conn, "jsonl_migrated", "none")
        except Exception:
            pass
        return
    try:
        with _usage_conn() as conn:
            existing = _meta_get(conn, "jsonl_migrated")
            if existing is not None and existing != "none":
                # One-shot guard: the JSONL archive keeps growing (log_request
                # appends to it on every request), so a fingerprint match is
                # never stable. Once a real import has completed (marker is a
                # fingerprint JSON, not the "none" placeholder), skip re-import
                # to avoid duplicating history on every restart. New events are
                # written to SQLite live, so the growing tail needs no backfill.
                # The "none" placeholder (JSONL absent at init) still permits a
                # first-time import once the archive appears.
                return
            count = 0
            with open(src, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue  # Skip corrupt
                    try:
                        ts_raw = entry.get("timestamp", "")
                        if ts_raw:
                            # Keep the offset: aware datetimes convert to
                            # epoch correctly on any host TZ, while naive
                            # ones keep the local-time convention used by
                            # the writer.
                            dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
                        else:
                            dt = datetime.now()
                        epoch = dt.timestamp()
                        conn.execute(
                            """INSERT INTO usage_events
                               (ts, ts_epoch, provider, model, ttft_ms, total_time_ms,
                                in_cached, cache_write_tokens, in_uncached, out, cost, savings, error)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                            (
                                entry.get("timestamp", dt.isoformat()),
                                epoch,
                                entry.get("provider"),
                                entry.get("model"),
                                entry.get("ttft_ms"),
                                entry.get("total_time_ms"),
                                entry.get("in_cached"),
                                entry.get("cache_write_tokens"),
                                entry.get("in_uncached"),
                                entry.get("out"),
                                entry.get("cost"),
                                entry.get("savings"),
                                entry.get("error"),
                            ),
                        )
                        count += 1
                    except Exception:
                        continue  # Skip per-row corrupt
            _meta_put(conn, "jsonl_migrated", json.dumps({
                "path": src,
                "fingerprint": str(fp),
                "count": count,
            }))
    except Exception as _e:
        print(f"[UsageStore] JSONL migration failed (non-blocking): {_e}", flush=True)


# Public API helpers -----------------------------------------------------------


REFUSAL_CLASS_CODES: dict[str, str] = {
    "0": "0",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
    "9": "9",
    "clean": "0",
    "recovered": "1",
    "refusal": "2",
    "tos_lecture": "3",
    "filter_block": "4",
    "blocked": "4",
    "unknown": "9",
}


def encode_refusal_class(value) -> str | None:
    """Normalize any refusal_class label to a compact opaque numeric code."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    return REFUSAL_CLASS_CODES.get(s, "9")


def append_usage_event(entry: dict) -> None:
    """Insert a usage event into SQLite. Fail-open: never raises.

    FEL-3: accepts optional ``fel`` (family tag) and ``refusal_class``
    (classifier verdict) keys — absent keys insert NULL, so pre-FEL callers
    and old JSONL rows keep working unchanged.
    """
    if not isinstance(entry, dict) or _is_non_usage_provider(entry.get("provider")):
        return
    try:
        if _is_pytest_default_path(_get_usage_db_path(), _DEFAULT_USAGE_DB_PATH):
            return
        rid = str(entry.get("request_id") or "").strip()
        rc_code = encode_refusal_class(entry.get("refusal_class"))
        with _usage_conn() as conn:
            cur = conn.execute(
                """INSERT INTO usage_events
                   (ts, ts_epoch, provider, model, ttft_ms, total_time_ms,
                    in_cached, cache_write_tokens, in_uncached, out, cost, savings, error,
                    fel, refusal_class)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    entry.get("timestamp", datetime.now().isoformat()),
                    _safe_ts_epoch(entry.get("timestamp")),
                    entry.get("provider"),
                    entry.get("model"),
                    entry.get("ttft_ms"),
                    entry.get("total_time_ms"),
                    entry.get("in_cached"),
                    entry.get("cache_write_tokens"),
                    entry.get("in_uncached"),
                    entry.get("out"),
                    entry.get("cost"),
                    entry.get("savings"),
                    entry.get("error"),
                    entry.get("fel"),
                    rc_code,
                ),
            )
            if rid and getattr(cur, "lastrowid", None):
                _RECENT_REQUEST_ROW_IDS[rid] = int(cur.lastrowid)
                if len(_RECENT_REQUEST_ROW_IDS) > _RECENT_ROW_IDS_MAX:
                    for _old in list(_RECENT_REQUEST_ROW_IDS.keys())[:200]:
                        _RECENT_REQUEST_ROW_IDS.pop(_old, None)
    except Exception as _e:
        print(f"[UsageStore] append failed (non-blocking): {_e}", flush=True)


# ── FEL request context (FEL-3 analytics plumbing) ───────────────────────────
# FEL stage code (pre-flight/egress/recovery/stream-final in app/main.py) notes
# per-request signals here; log_request attaches them to the usage row it
# writes for that request_id and pops the entry. Fail-open everywhere: the
# registry must never affect request handling, only enrich telemetry.

_FEL_REQUEST_CONTEXT: dict = {}
_FEL_CONTEXT_MAX = 5000
_RECENT_REQUEST_ROW_IDS: dict = {}
_RECENT_ROW_IDS_MAX = 2000


def note_fel_context(request_id, fel=None, refusal_class=None) -> None:
    """Record FEL signals for a request_id (merge — later notes win per key).

    Called from FEL wiring stages in app/main.py. Never raises; unknown/bad
    input is ignored. Bounded: oldest entries evicted past _FEL_CONTEXT_MAX.
    If log_request already committed the SQLite row for request_id (streaming
    outer-wrapper order), updates the committed row in place and cleans up.
    """
    try:
        rid = str(request_id or "").strip()
        if not rid:
            return
        rc_code = encode_refusal_class(refusal_class)
        rec = _FEL_REQUEST_CONTEXT.get(rid)
        if rec is None:
            rec = {}
            _FEL_REQUEST_CONTEXT[rid] = rec
        if fel:
            rec["fel"] = str(fel)[:32]
        if rc_code:
            rec["refusal_class"] = rc_code
        if len(_FEL_REQUEST_CONTEXT) > _FEL_CONTEXT_MAX:
            for _old in list(_FEL_REQUEST_CONTEXT.keys())[:200]:
                _FEL_REQUEST_CONTEXT.pop(_old, None)

        row_id = _RECENT_REQUEST_ROW_IDS.get(rid)
        if row_id and not _is_pytest_default_path(_get_usage_db_path(), _DEFAULT_USAGE_DB_PATH):
            try:
                with _usage_conn() as conn:
                    if fel and rc_code:
                        conn.execute(
                            "UPDATE usage_events SET fel = COALESCE(fel, ?), refusal_class = ? WHERE id = ?",
                            (str(fel)[:32], rc_code, row_id),
                        )
                    elif rc_code:
                        conn.execute(
                            "UPDATE usage_events SET refusal_class = ? WHERE id = ?",
                            (rc_code, row_id),
                        )
                    elif fel:
                        conn.execute(
                            "UPDATE usage_events SET fel = COALESCE(fel, ?) WHERE id = ?",
                            (str(fel)[:32], row_id),
                        )
            except Exception:
                pass
            for _u in reversed(usage_stats):
                if isinstance(_u, dict) and _u.get("request_id") == rid:
                    if fel and not _u.get("fel"):
                        _u["fel"] = str(fel)[:32]
                    if rc_code:
                        _u["refusal_class"] = rc_code
                    break
            _FEL_REQUEST_CONTEXT.pop(rid, None)
    except Exception:
        pass


def _take_fel_context(request_id):
    """Pop the FEL context recorded for request_id (None when absent)."""
    try:
        rid = str(request_id or "").strip()
        if not rid:
            return None
        return _FEL_REQUEST_CONTEXT.pop(rid, None)
    except Exception:
        return None


def _apply_fel_context(entry: dict, fel_ctx) -> None:
    """Copy fel/refusal_class from a taken context dict onto a usage entry."""
    try:
        if isinstance(fel_ctx, dict):
            if fel_ctx.get("fel"):
                entry["fel"] = fel_ctx["fel"]
            if fel_ctx.get("refusal_class"):
                entry["refusal_class"] = encode_refusal_class(fel_ctx["refusal_class"])
    except Exception:
        pass


def _safe_ts_epoch(ts_str):
    """Convert an ISO timestamp string to a POSIX float epoch.

    The offset must be PRESERVED: an aware datetime converts to epoch
    correctly on any host TZ. The old parser stripped "+00:00" right after
    inserting it for "Z", so the datetime became naive and .timestamp()
    reinterpreted UTC strings as LOCAL time — shifting query bounds back by
    the host's UTC offset (7h here) and hiding the newest rows. Naive
    strings (log_request writes datetime.now().isoformat()) stay naive, so
    .timestamp() keeps the existing local-time convention for written data.
    """
    if not ts_str:
        return time.time()
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return time.time()


def query_usage_events(start=None, end=None, provider=None, model=None, q=None,
                       limit=500, offset=None, before_id=None, before_ts=None):
    """Paginated query over usage_events using keyset cursor (newest-first).

    Returns {entries, total, has_more, next_before_id, next_before_ts}.
    """
    where_clauses = ["LOWER(COALESCE(provider, '')) != 'authenticity'"]
    params = []

    if start:
        epoch = _safe_ts_epoch(start)
        where_clauses.append("ts_epoch >= ?")
        params.append(epoch)
    if end:
        epoch = _safe_ts_epoch(end)
        where_clauses.append("ts_epoch <= ?")
        params.append(epoch)

    if provider:
        if provider.endswith("*"):
            prefix = provider[:-1]
            where_clauses.append("provider LIKE ?")
            params.append(prefix + "%")
        else:
            where_clauses.append("provider = ?")
            params.append(provider)

    if model:
        if model.endswith("*"):
            prefix = model[:-1]
            where_clauses.append("model LIKE ?")
            params.append(prefix + "%")
        else:
            where_clauses.append("model = ?")
            params.append(model)

    if q:
        where_clauses.append("(LOWER(provider) LIKE ? OR LOWER(model) LIKE ?)")
        like_q = "%" + q.lower() + "%"
        params.extend([like_q, like_q])

    # Keyset cursor: fetch rows BEFORE the given (ts_epoch, id) tuple.
    # Falsy / invalid cursors ("0", "", None) mean "start from newest" — no cursor filter.
    _bid_int = None
    if before_id is not None and before_id != "":
        try:
            _bid_int = int(before_id)
        except (TypeError, ValueError):
            _bid_int = None
    if _bid_int is not None and _bid_int > 0:
        if before_ts is not None:
            where_clauses.append("(ts_epoch, id) < (?, ?)")
            params.extend([_safe_ts_epoch(before_ts), _bid_int])
        else:
            where_clauses.append("id < ?")
            params.append(_bid_int)
    elif before_id is not None and before_id != "" and before_id != "0":
        # String was not a valid integer — ignore it; treat as no cursor.
        pass

    clause = " AND ".join(where_clauses) if where_clauses else "1=1"
    order = "ORDER BY ts_epoch DESC, id DESC"

    try:
        with _usage_conn() as conn:
            # Count total
            count_cur = conn.execute(
                f"SELECT COUNT(*) FROM usage_events WHERE {clause}", params
            ).fetchone()
            total = count_cur[0] if count_cur else 0

            # Page query
            page_limit = min(limit, 500)
            sql = f"SELECT * FROM usage_events WHERE {clause} {order} LIMIT ?"
            cur_params = [*params, page_limit]
            if offset is not None and offset > 0 and _bid_int is None:
                # Apply SQL OFFSET for legacy offset queries when no keyset cursor.
                sql += " OFFSET ?"
                cur_params.append(offset)
            cur = conn.execute(sql, cur_params)
            columns = [desc[0] for desc in cur.description]
            rows = [dict(zip(columns, r)) for r in cur.fetchall()]

            # Normalize: expose API-compatible 'timestamp' key alongside DB column 'ts'.
            for row in rows:
                if "ts" in row and "timestamp" not in row:
                    row["timestamp"] = row["ts"]

            has_more = len(rows) >= page_limit and (total > page_limit)
            if has_more and rows:
                last = rows[-1]
                next_before_id = last.get("id")
                next_before_ts = last.get("ts")
            else:
                if total > len(rows):
                    has_more = True
                    extra_cur = conn.execute(
                        f"SELECT id, ts FROM usage_events WHERE {clause} {order} LIMIT 1 OFFSET ?",
                        [*params, page_limit],
                    )
                    extra_row = extra_cur.fetchone()
                    next_before_id = extra_row[0] if extra_row else None
                    next_before_ts = extra_row[1] if extra_row else None
                else:
                    has_more = False
                    next_before_id = None
                    next_before_ts = None

            return {
                "entries": rows,
                "total": total,
                "has_more": has_more,
                "next_before_id": next_before_id,
                "next_before_ts": next_before_ts,
            }
    except Exception as _e:
        print(f"[UsageStore] query failed (non-blocking): {_e}", flush=True)
        return {"entries": [], "total": 0, "has_more": False,
                "next_before_id": None, "next_before_ts": None}


def _nearest_rank_percentile(sorted_vals, p):
    """Nearest-rank percentile over an ascending list. Int-rounded, None if empty."""
    if not sorted_vals:
        return None
    n = len(sorted_vals)
    rank = (p * n + 99) // 100  # ceil(p/100 * n) for integers
    idx = max(0, min(n - 1, rank - 1))
    return int(round(sorted_vals[idx]))


def query_usage_summary(start=None, end=None, provider=None, model=None, q=None,
                        timeframe=None):
    """Server-side aggregate summary for cards/charts/buckets. Never returns raw rows."""
    where_clauses = ["LOWER(COALESCE(provider, '')) != 'authenticity'"]
    params = []

    if start:
        epoch = _safe_ts_epoch(start)
        where_clauses.append("ts_epoch >= ?")
        params.append(epoch)
    if end:
        epoch = _safe_ts_epoch(end)
        where_clauses.append("ts_epoch <= ?")
        params.append(epoch)

    if provider:
        if provider.endswith("*"):
            where_clauses.append("provider LIKE ?")
            params.append(provider[:-1] + "%")
        else:
            where_clauses.append("provider = ?")
            params.append(provider)

    if model:
        if model.endswith("*"):
            where_clauses.append("model LIKE ?")
            params.append(model[:-1] + "%")
        else:
            where_clauses.append("model = ?")
            params.append(model)

    if q:
        where_clauses.append("(LOWER(provider) LIKE ? OR LOWER(model) LIKE ?)")
        like_q = "%" + q.lower() + "%"
        params.extend([like_q, like_q])

    clause = " AND ".join(where_clauses) if where_clauses else "1=1"

    result = {
        "totals": {},
        "providers": [],
        "models": [],
        "buckets": [],
        "row_count": 0,
        "db_bytes": 0,
        "latency": {
            "ttft_p50_ms": None, "ttft_p95_ms": None,
            "total_p50_ms": None, "total_p95_ms": None, "n_timed": 0,
        },
        "errors": {"count": 0, "rate": 0.0},
        "fel": {"applied": 0, "refusals": {}, "recovered": 0, "by_family": {}, "by_model": {}},
    }

    try:
        with _usage_conn() as conn:
            # Total counts/tokens/cost/savings
            cnt = conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM(in_cached),0), COALESCE(SUM(cache_write_tokens),0), "
                f"COALESCE(SUM(in_uncached),0), COALESCE(SUM(out),0), "
                f"COALESCE(SUM(cost),0.0), COALESCE(SUM(savings),0.0) "
                f"FROM usage_events WHERE {clause}", params
            ).fetchone()
            result["totals"] = {
                "requests": cnt[0],
                "in_cached": cnt[1],
                "cache_write_tokens": cnt[2],
                "in_uncached": cnt[3],
                "out": cnt[4],
                "cost": round(cnt[5], 6),
                "savings": round(cnt[6], 6),
            }
            result["row_count"] = cnt[0]

            # D1 delta: latency percentiles (nearest-rank) + error rate.
            try:
                lat_rows = conn.execute(
                    f"SELECT ttft_ms, total_time_ms FROM usage_events WHERE {clause}", params
                ).fetchall()
                ttfts = sorted(r[0] for r in lat_rows if r[0] is not None)
                tots = sorted(r[1] for r in lat_rows if r[1] is not None)
                result["latency"] = {
                    "n_timed": len(ttfts),
                    "ttft_p50_ms": _nearest_rank_percentile(ttfts, 50),
                    "ttft_p95_ms": _nearest_rank_percentile(ttfts, 95),
                    "total_p50_ms": _nearest_rank_percentile(tots, 50),
                    "total_p95_ms": _nearest_rank_percentile(tots, 95),
                }
                err_cnt = conn.execute(
                    f"SELECT COUNT(*) FROM usage_events WHERE {clause} AND error IS NOT NULL", params
                ).fetchone()[0]
                rc = result["row_count"] or 0
                result["errors"] = {
                    "count": err_cnt,
                    "rate": round(err_cnt / rc, 4) if rc else 0.0,
                }
            except Exception:
                pass  # delta aggregates are best-effort

            # FEL-3: refusal analytics over the persisted fel/refusal_class
            # columns (opaque numeric codes: '0'=clean, '1'=recovered, '2'/'3'=declined, '4'=filter).
            try:
                _fel_hard = "('2','3')"
                applied_cnt = conn.execute(
                    f"SELECT COUNT(*) FROM usage_events WHERE {clause} AND fel IS NOT NULL", params
                ).fetchone()[0]
                class_rows = conn.execute(
                    f"SELECT refusal_class, COUNT(*) FROM usage_events "
                    f"WHERE {clause} AND refusal_class IS NOT NULL GROUP BY refusal_class",
                    params,
                ).fetchall()
                refusals_map = {str(cls): int(n) for cls, n in class_rows if cls is not None and str(cls) != ""}
                fam_rows = conn.execute(
                    f"SELECT fel, COUNT(*), "
                    f"SUM(CASE WHEN refusal_class IN {_fel_hard} THEN 1 ELSE 0 END), "
                    f"SUM(CASE WHEN refusal_class = '1' THEN 1 ELSE 0 END) "
                    f"FROM usage_events WHERE {clause} AND fel IS NOT NULL "
                    f"GROUP BY fel ORDER BY 2 DESC",
                    params,
                ).fetchall()
                by_family = {
                    str(f): {"requests": int(r), "refusals": int(ref or 0),
                             "recovered": int(rec or 0)}
                    for f, r, ref, rec in fam_rows if f
                }
                by_model: dict = {}
                model_ref_rows = conn.execute(
                    f"SELECT COALESCE(model, 'unknown') AS m, COUNT(*) FROM usage_events "
                    f"WHERE {clause} AND refusal_class IN {_fel_hard} "
                    f"GROUP BY m ORDER BY 2 DESC, m LIMIT 8",
                    params,
                ).fetchall()
                ref_names = [r[0] for r in model_ref_rows]
                ref_by_name = {r[0]: int(r[1]) for r in model_ref_rows}
                if ref_names:
                    ph = ",".join("?" * len(ref_names))
                    stat_rows = conn.execute(
                        f"SELECT COALESCE(model, 'unknown'), COUNT(*), "
                        f"SUM(CASE WHEN refusal_class = '1' THEN 1 ELSE 0 END) "
                        f"FROM usage_events WHERE {clause} "
                        f"AND COALESCE(model, 'unknown') IN ({ph}) GROUP BY 1",
                        [*params, *ref_names],
                    ).fetchall()
                    for mname, reqs, rec in stat_rows:
                        by_model[str(mname)] = {
                            "requests": int(reqs),
                            "refusals": ref_by_name.get(str(mname), 0),
                            "recovered": int(rec or 0),
                        }
                result["fel"] = {
                    "applied": int(applied_cnt),
                    "refusals": refusals_map,
                    "recovered": int(refusals_map.get("1", 0)),
                    "by_family": by_family,
                    "by_model": by_model,
                }
            except Exception:
                pass  # FEL analytics are best-effort

            # Provider aggregates (top 12 + other)
            prov_rows = conn.execute(
                f"SELECT provider, COUNT(*) AS cnt, "
                f"COALESCE(SUM(in_cached),0), COALESCE(SUM(cache_write_tokens),0), "
                f"COALESCE(SUM(in_uncached),0), COALESCE(SUM(out),0), "
                f"COALESCE(SUM(cost),0.0), COALESCE(SUM(savings),0.0) "
                f"FROM usage_events WHERE {clause} GROUP BY provider ORDER BY cnt DESC", params
            ).fetchall()
            top_n = 12
            providers_agg = []
            other_count = 0
            other_cost = 0.0
            other_savings = 0.0
            for pr in prov_rows:
                pname = pr[0] or "unknown"
                if pname == "other":
                    other_count = pr[1]
                    other_cost += pr[6]
                    other_savings += pr[7]
                    continue
                providers_agg.append({
                    "provider": pname,
                    "requests": pr[1],
                    "cost": round(pr[6], 6),
                    "savings": round(pr[7], 6),
                })
                if len(providers_agg) > top_n:
                    removed = providers_agg.pop()
                    other_count += removed["requests"]
                    other_cost += removed["cost"]
                    other_savings += removed["savings"]
            if other_count > 0:
                providers_agg.append({
                    "provider": "other",
                    "requests": other_count,
                    "cost": round(other_cost, 6),
                    "savings": round(other_savings, 6),
                })
            result["providers"] = providers_agg

            # Model aggregates (top 8 + other)
            mod_rows = conn.execute(
                f"SELECT model, COUNT(*) AS cnt, "
                f"COALESCE(SUM(in_cached),0), COALESCE(SUM(cache_write_tokens),0), "
                f"COALESCE(SUM(in_uncached),0), COALESCE(SUM(out),0), "
                f"COALESCE(SUM(cost),0.0), COALESCE(SUM(savings),0.0) "
                f"FROM usage_events WHERE {clause} GROUP BY model ORDER BY cnt DESC", params
            ).fetchall()
            models_agg = []
            other_count = 0
            other_cost = 0.0
            for mr in mod_rows:
                mname = mr[0] or "unknown"
                if mname == "other":
                    other_count = mr[1]
                    other_cost += mr[6]
                    continue
                models_agg.append({
                    "model": mname,
                    "requests": mr[1],
                    "cost": round(mr[6], 6),
                })
                if len(models_agg) > 8:
                    removed = models_agg.pop()
                    other_count += removed["requests"]
                    other_cost += removed["cost"]
            if other_count > 0:
                models_agg.append({
                    "model": "other",
                    "requests": other_count,
                    "cost": round(other_cost, 6),
                })
            result["models"] = models_agg

            # Time buckets based on timeframe
            buckets = _build_buckets_for_sql(timeframe, clause, params, conn)
            result["buckets"] = buckets

            # DB visibility
            db_path = _get_usage_db_path()
            if db_path and os.path.exists(db_path):
                try:
                    result["db_bytes"] = os.path.getsize(db_path)
                except OSError:
                    pass
    except Exception as _e:
        print(f"[UsageStore] summary failed (non-blocking): {_e}", flush=True)

    return result


def _build_buckets_for_sql(timeframe, where_clause, where_params, conn):
    """Build server-side time buckets aligned to frontend bucket policy."""
    buckets = []

    # Default values — always set so 'else' or unknown timeframes don't blow up
    day_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    num = 7
    bucket_dur = 86400  # daily default

    if timeframe == "today":
        # Hourly buckets from midnight
        day_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        num = 24
        bucket_dur = 3600
    elif timeframe == "1D":
        hour_start = datetime.now().replace(minute=0, second=0, microsecond=0)
        day_start = hour_start.replace(hour=0)
        num = 24
        bucket_dur = 3600
    elif timeframe == "7D":
        day_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        num = 7
        bucket_dur = 86400
    elif timeframe == "1M":
        day_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        num = 30
        bucket_dur = 86400
    elif timeframe == "3M":
        num = 13
        bucket_dur = 604800  # weekly
    elif timeframe == "6M":
        num = 26
        bucket_dur = 604800  # weekly

    base_time = day_start.timestamp()
    for i in range(num):
        # Emit OLDEST -> NEWEST (ascending time) so the frontend x-axis flows
        # left-to-right chronologically. i=0 is the oldest bucket, i=num-1 the
        # newest. (Previously used (num-1-i), which emitted newest-first and
        # rendered the timeline reversed.)
        if timeframe in ("3M", "6M"):
            b_end = (base_time + i * 7 * 86400) + 604800
            b_start = b_end - 7 * 86400
        else:
            b_end = (base_time + i * bucket_dur)
            b_start = b_end - bucket_dur

        label_base = datetime.fromtimestamp(b_start)
        if bucket_dur >= 86400:
            label = f"{label_base.month}/{label_base.day}"
        elif bucket_dur >= 3600:
            label = f"{label_base.hour:02d}:00"
        else:
            label = str(i)

        count_row = conn.execute(
            f"SELECT COUNT(*) FROM usage_events WHERE {where_clause} AND ts_epoch >= ? AND ts_epoch < ?",
            [*where_params, b_start, b_end],
        ).fetchone()
        # Combined cost + tokens in one round-trip (reuses the same {clause}/params
        # binding pattern — no string interpolation). tokens = in_cached +
        # cache_write_tokens + in_uncached + out, matching the totals row math.
        cost_row = conn.execute(
            f"SELECT COALESCE(SUM(cost),0.0), "
            f"(COALESCE(SUM(in_cached),0)+COALESCE(SUM(cache_write_tokens),0)"
            f"+COALESCE(SUM(in_uncached),0)+COALESCE(SUM(out),0)) "
            f"FROM usage_events WHERE {where_clause} AND ts_epoch >= ? AND ts_epoch < ?",
            [*where_params, b_start, b_end],
        ).fetchone()

        # Per-bucket series breakdowns (fail-open: a broken path yields empty
        # series, never raises out of query_usage_summary). Each series entry:
        # {name, requests, cost, tokens}. Top-N kept, remainder folded into a
        # single "other" entry. Never returns raw rows — only aggregated dicts.
        by_model = _bucket_series(conn, where_clause, where_params,
                                  b_start, b_end, "model", top_n=8)
        by_provider = _bucket_series(conn, where_clause, where_params,
                                     b_start, b_end, "provider", top_n=10)

        buckets.append({
            "key": f"{timeframe}_b{i}",
            "label": label,
            "start": b_start,
            "end": b_end,
            "requests": count_row[0],
            "cost": round(cost_row[0], 6),
            "tokens": int(cost_row[1] or 0),
            "by_model": by_model,
            "by_provider": by_provider,
        })
    return buckets


def _bucket_series(conn, where_clause, where_params,
                   b_start, b_end, dimension, top_n):
    """Per-bucket aggregated series by `dimension` ('model'|'provider').

    Returns a list of {name, requests, cost, tokens} dicts: the top-N by
    tokens desc plus one "other" entry folding the remainder (only when there
    is a remainder). Reuses the existing {clause}/params binding — no user
    input is ever interpolated. Fail-open: any error returns [].
    """
    try:
        col = "model" if dimension == "model" else "provider"
        rows = conn.execute(
            f"SELECT COALESCE({col}, 'unknown') AS name, COUNT(*) AS requests, "
            f"COALESCE(SUM(cost),0.0) AS cost, "
            f"(COALESCE(SUM(in_cached),0)+COALESCE(SUM(cache_write_tokens),0)"
            f"+COALESCE(SUM(in_uncached),0)+COALESCE(SUM(out),0)) AS tokens "
            f"FROM usage_events WHERE {where_clause} AND ts_epoch >= ? AND ts_epoch < ? "
            f"GROUP BY 1 ORDER BY tokens DESC",
            [*where_params, b_start, b_end],
        ).fetchall()
        series = []
        other_req = 0
        other_cost = 0.0
        other_tok = 0
        for name, reqs, cost, tokens in rows:
            pname = str(name) if name is not None else "unknown"
            if pname == "other":
                # A literal 'other' dimension value merges into the fold bucket.
                other_req += int(reqs or 0)
                other_cost += float(cost or 0.0)
                other_tok += int(tokens or 0)
                continue
            series.append({
                "name": pname,
                "requests": int(reqs or 0),
                "cost": round(float(cost or 0.0), 6),
                "tokens": int(tokens or 0),
            })
            if len(series) > top_n:
                removed = series.pop()
                other_req += removed["requests"]
                other_cost += removed["cost"]
                other_tok += removed["tokens"]
        if other_req > 0 or other_tok > 0:
            series.append({
                "name": "other",
                "requests": other_req,
                "cost": round(other_cost, 6),
                "tokens": other_tok,
            })
        return series
    except Exception:
        return []


# SQLite (usage_events) is the sole durable source of truth for usage/cost
# history. The legacy in-memory bounded shim + recompute path were removed
# (Part D of usage observability) — costs are materialised at write time in
# log_request → append_usage_event. usage_stats below is a non-API JSONL
# archive mirror only; reads always go through query_usage_events().
usage_stats = _load_persisted(_USAGE_LOG_PATH, max_entries=_USAGE_RETENTION)
console_logs = _load_persisted(_CONSOLE_LOG_PATH)

# Cleanup stale 'start' events from previous runs that never got an 'end' event.
# Mutating them in memory prevents the UI from showing them as permanently pending.
_completed_reqs = {log["request_id"] for log in console_logs if log.get("event") == "end" and "request_id" in log}
for log in console_logs:
    if log.get("event") == "start" and log.get("request_id") not in _completed_reqs:
        log["event"] = "end"
        log["error"] = "Server restarted before completion (stale request)"
        log["status"] = 500
        log["ttft_ms"] = 0
        log["total_time_ms"] = 0
        log["in_tokens"] = 0
        log["out_tokens"] = 0
        log["cached_tokens"] = 0
        log["cache_write_tokens"] = 0

_combo_registry: dict = {}

# --- In-flight request registry (Part C of usage observability) ---
# request_id -> lightweight identity record for requests that started
# (log_request_start) but have not committed to the SQLite ledger yet
# (log_request). Bounded and self-healing; see inflight_snapshot().
_INFLIGHT_REQUESTS: OrderedDict[str, dict] = OrderedDict()
_INFLIGHT_MAX = 2000          # bound; oldest evicted past this many live streams
_INFLIGHT_STALE_S = 600.0     # prune orphaned entries older than 10 minutes


def _register_inflight(request_id: str, record: dict) -> None:
    """Add a request to the in-flight registry. Fail-open, never raises.

    Bounded: when the registry exceeds _INFLIGHT_MAX entries the oldest are
    evicted (LRU spirit, same as _combo_registry / _terminal_end_registry).
    """
    try:
        if not request_id:
            return
        _INFLIGHT_REQUESTS[request_id] = record
        while len(_INFLIGHT_REQUESTS) > _INFLIGHT_MAX:
            _INFLIGHT_REQUESTS.popitem(last=False)
    except Exception:
        pass


def _complete_inflight(request_id: str) -> None:
    """Remove a request from the in-flight registry once it commits to SQLite.

    Fail-open: a missing key (already evicted / never registered) is a no-op.
    Idempotent — safe to call from every SQLite commit site in log_request.
    """
    try:
        if request_id:
            _INFLIGHT_REQUESTS.pop(request_id, None)
    except Exception:
        pass


def inflight_snapshot() -> list:
    """Return a newest-first list of in-flight request records.

    Self-healing: any record older than _INFLIGHT_STALE_S is treated as
    orphaned (its stream died without ever reaching log_request — e.g. an
    upstream generator killed mid-stream, or the server force-restarted
    against a live request) and pruned before the snapshot is returned. This
    keeps the Usage tab's live strip honest instead of clogging with dead
    streams.

    Each record: request_id, started_at (ISO), age_ms, provider, model,
    client, stream, upstream_url, thinking.
    """
    try:
        now = time.time()
        stale_ids = []
        for rid, rec in _INFLIGHT_REQUESTS.items():
            started = float(rec.get("_started_epoch") or 0)
            if started and (now - started) > _INFLIGHT_STALE_S:
                stale_ids.append(rid)
        for rid in stale_ids:
            _INFLIGHT_REQUESTS.pop(rid, None)
        out = []
        for rid, rec in reversed(list(_INFLIGHT_REQUESTS.items())):
            started_epoch = float(rec.get("_started_epoch") or 0)
            out.append({
                "request_id": rid,
                "started_at": rec.get("started_at"),
                "age_ms": int((now - started_epoch) * 1000) if started_epoch else 0,
                "provider": rec.get("provider"),
                "model": rec.get("model"),
                "client": rec.get("client"),
                "stream": rec.get("stream"),
                "upstream_url": rec.get("upstream_url"),
                "thinking": rec.get("thinking"),
            })
        return out
    except Exception:
        return []

# Request-id -> index of the authoritative in-memory END event. Streaming
# generators can finalize through both an inner `finally` and an outer
# cancellation guard; this registry prevents contradictory 200/499 rows.
_terminal_end_registry: dict = {}

# Ensure artifacts directory exists
os.makedirs("artifacts/error_reports", exist_ok=True)

# Error reports produced by run_error_analysis; consumed by /api/observability/artifacts.
error_reports: list = []

def _load_model_costs(config: dict) -> dict:
    """Extract $/1M token rates: config.yaml first, canonical registry fallback.

    Two-layer resolution ensures cost/savings compute correctly even when
    config.yaml models lack explicit cost_in/cost_out/cost_cache fields.
    The registry (data/model_pricing_registry.json) uses canonical keys like
    'zhipu:glm-5.2'; we fuzzy-match provider model IDs (e.g. 'glm-5.2-anthropic')
    by checking if any registry pattern is a substring of the model ID.
    """
    rates = {}

    # Layer 1: Explicit operator overrides from config.yaml
    # Guard: providers / provider entry / models may hold malformed shapes
    # (None, bare string, non-dict entries) and cost fields may be non-numeric.
    # Skip unusable entries instead of crashing the pricing registry build.
    _providers = config.get("providers", {}) or {}
    for prov_id, prov_data in (_providers.items() if isinstance(_providers, dict) else []):
        if not isinstance(prov_data, dict):
            continue
        _models = prov_data.get("models", []) or []
        for m in (_models if isinstance(_models, list) else []):
            if not isinstance(m, dict):
                continue
            model_id = m.get("id", "")
            if not model_id or not isinstance(model_id, str):
                continue
            try:
                base_cost = float(m.get("cost_per_1m", 0.0) or 0.0)
                cost_in = float(m.get("cost_in", base_cost) or 0.0)
                cost_out = float(m.get("cost_out", base_cost) or 0.0)
                default_cache = cost_in * 0.1 if ("claude" in model_id or "deepseek" in model_id) else cost_in * 0.5
                cost_cache = float(m.get("cost_cache", default_cache) or 0.0)
            except (TypeError, ValueError):
                continue
            rates[model_id] = {"in": cost_in, "out": cost_out, "cache": cost_cache}

    # Layer 2: Canonical registry fallback (fail-open)
    try:
        registry = _load_pricing_registry()
        if registry:
            family_index = []
            for fam_key, fam_data in registry.items():
                cin = float(fam_data.get("input_per_1m") or 0)
                cout = float(fam_data.get("output_per_1m") or 0)
                if cin == 0 and cout == 0:
                    continue
                ccache = float(fam_data.get("cache_hit_per_1m") or 0)
                patterns = list(fam_data.get("patterns") or [])
                canonical = fam_data.get("canonical_model") or ""
                if canonical:
                    patterns.append(canonical)
                family_index.append((set(patterns), cin, cout, ccache))

            _rate_providers = config.get("providers") or {}
            for prov_id, prov_data in (_rate_providers.items() if isinstance(_rate_providers, dict) else []):
                if not isinstance(prov_data, dict):
                    continue
                _rate_models = prov_data.get("models") or []
                for m in (_rate_models if isinstance(_rate_models, list) else []):
                    if not isinstance(m, dict):
                        continue
                    mid = m.get("id", "")
                    if not mid:
                        continue
                    existing = rates.get(mid, {})
                    if existing.get("in", 0) > 0 or existing.get("out", 0) > 0:
                        continue
                    mid_l = mid.lower()
                    mid_dash = mid_l.replace(".", "-")
                    for patterns, cin, cout, ccache in family_index:
                        for pat in patterns:
                            if not pat:
                                continue
                            pat_l = pat.lower()
                            pat_dash = pat_l.replace(".", "-")
                            if pat_l in mid_l or pat_dash in mid_dash:
                                rates[mid] = {"in": cin, "out": cout, "cache": ccache}
                                break
                        if rates.get(mid, {}).get("in", 0) > 0:
                            break
    except Exception as _e:
        print(f"[PricingRegistry] Fallback load failed (non-blocking): {_e}", flush=True)

    return rates


def _load_pricing_registry() -> dict:
    """Load canonical pricing registry from disk (fail-open).

    Merges two sources:
    1. data/model_pricing_registry.json — seeded official registry (may not exist)
    2. data/model_pricing_detected.json — offline-detected config variants

    This mirrors the _merge_pricing_payload() logic in main.py so that the
    cost-calculation layer sees the same pricing data as the admin UI.
    """
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    merged = {}

    # Source 1: Seeded official registry
    registry_path = os.path.join(data_dir, "model_pricing_registry.json")
    if os.path.exists(registry_path):
        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                reg_data = json.load(f)
            for key, entry in (reg_data or {}).get("canonical_models", {}).items():
                merged[key] = dict(entry)
        except Exception:
            pass

    # Source 2: Detected config variants (this is the file that actually
    # exists on disk after the user clicks "Re-detect" in the pricing page)
    detected_path = os.path.join(data_dir, "model_pricing_detected.json")
    if os.path.exists(detected_path):
        try:
            with open(detected_path, "r", encoding="utf-8") as f:
                det_data = json.load(f)
            for key, entry in (det_data or {}).get("canonical_models", {}).items():
                cur = dict(entry)
                reg_entry = merged.get(key)
                if reg_entry:
                    # Fill in any null prices from the official registry
                    if cur.get("input_per_1m") is None and reg_entry.get("input_per_1m") is not None:
                        for fld in ("input_per_1m", "output_per_1m", "cache_hit_per_1m",
                                     "cache_write_per_1m", "source_url"):
                            if cur.get(fld) is None:
                                cur[fld] = reg_entry.get(fld)
                    if reg_entry.get("source_status") == "official" and cur.get("source_status") != "official":
                        cur["source_status"] = "official"
                merged[key] = cur
        except Exception:
            pass

    return merged

def _short_request_id() -> str:
    """Generate a compact trace id for correlating START/END console lines."""
    return f"req_{int(time.time() * 1000):x}_{os.urandom(2).hex()}"


def _safe_trace_value(value, max_len: int = 160):
    """Keep trace values compact and avoid accidental secret dumps."""
    if value is None:
        return None
    text = str(value)
    secret_markers = ("sk-", "api_key", "authorization", "bearer ")
    if any(marker in text.lower() for marker in secret_markers):
        return "[redacted]"
    return text if len(text) <= max_len else text[:max_len] + "…"


def _short_error_token(msg):
    """Collapse an error message into a short single-line token (max 80 chars)."""
    if msg is None:
        return None
    try:
        collapsed = " ".join(str(msg).split())
    except Exception:
        return None
    return collapsed[:80] if collapsed else None


def _summarize_html_error_page(text: str) -> str | None:
    """Condense raw Cloudflare / Nginx / gateway HTML error pages into a crisp,
    greppable single-line summary while preserving title + error code signals."""
    if not isinstance(text, str):
        return None
    head = text.lstrip()[:160].lower()
    if not (
        head.startswith("<!doctype html")
        or head.startswith("<html")
        or ("<!--[if" in head and "<html" in text[:400].lower())
    ):
        return None
    import re as _re
    title_m = _re.search(r"<title[^>]*>(.*?)</title>", text, _re.IGNORECASE | _re.DOTALL)
    title = " ".join((title_m.group(1) if title_m else "").split()).strip()
    code_m = (
        _re.search(r"cf-error-code[^>]*>\s*(\d{3,4})\s*<", text, _re.IGNORECASE)
        or _re.search(r"\bError\s+(10\d{2}|52\d|530|502|503|504)\b", text, _re.IGNORECASE)
    )
    code_str = code_m.group(1) if code_m else ""
    h_m = _re.search(r"<h[12][^>]*>(.*?)</h[12]>", text, _re.IGNORECASE | _re.DOTALL)
    heading = ""
    if h_m:
        heading = " ".join(_re.sub(r"<[^>]+>", " ", h_m.group(1)).split()).strip()
    parts = []
    if title:
        parts.append(title)
    if heading and heading.lower() not in title.lower():
        parts.append(heading)
    if code_str and f"error {code_str}".lower() not in " ".join(parts).lower() and code_str not in title:
        parts.append(f"Error {code_str}")
    if not parts:
        return None
    return "[HTML Gateway Error] " + " — ".join(parts)


def _single_line_error(value, max_len: int = 500):
    """Serialize an error body as ONE physical line for console END rows.

    Tracebacks and nested error dicts used to hit the END row with embedded
    newlines (via str(dict) / multi-line messages), making app.out.log END
    rows ungreppable — a single request spanned several physical lines. The
    console row is the grep surface, so everything here is flattened:

    - HTML gateway pages (Cloudflare 530/524/1033, Nginx 502): condensed to
      `[HTML Gateway Error] <title> — Error <code>` instead of raw IE6 markup.
    - str input: internal newlines/tabs collapse to literal `\\n` markers.
    - dict/other input: json.dumps with default=str (non-serializable objects
      become strings, never an exception) and compact separators. JSON string
      escaping already inlines newlines, but a post-collapse pass catches
      any exotic control characters.
    """
    if value is None:
        return None
    try:
        if isinstance(value, str):
            html_summary = _summarize_html_error_page(value)
            text = html_summary if html_summary else value
        else:
            text = json.dumps(
                value, ensure_ascii=True, default=str, separators=(",", ":")
            )
        text = text.replace("\r\n", "\\n").replace("\r", "\\n").replace("\n", "\\n")
        text = text.replace("\t", "\\t")
        return text[:max_len] if max_len and len(text) > max_len else text
    except Exception:
        try:
            return " ".join(str(value).split())[:max_len]
        except Exception:
            return None


def note_degenerate_output(
    provider: str,
    model: str,
    in_tokens: int,
    out_tokens: int,
    request_id: str = None,
    effort: str = None,
    action: str = "telemetry",
) -> None:
    """Record a degenerate-output sighting (Lane 1: gpt-family / vsllm-r).

    Fires when a finished 200 response matches the rubble signature — large
    input (>= DEGENERATE_INPUT_TOKEN_FLOOR) but only reasoning-rubble output
    (<= DEGENERATE_OUTPUT_TOKEN_CEILING tokens). Emits a dedicated console
    entry (event="degenerate_output") plus a stdout trace so the dashboard
    shows the failure class alongside normal request rows.

    Telemetry-only and fail-open: by the time this runs the rubble has
    already streamed to the client, so no retry/reclassification happens
    here — prevention is the pre-egress effort cap in the request path.
    """
    try:
        entry = {
            "timestamp": datetime.now().isoformat(),
            "event": "degenerate_output",
            "provider": provider,
            "model": model,
            "in_tokens": int(in_tokens or 0),
            "out_tokens": int(out_tokens or 0),
            "action": action,
        }
        if request_id:
            entry["request_id"] = request_id
        if effort:
            entry["effort"] = _safe_trace_value(effort)
        console_logs.append(entry)
        if len(console_logs) > 10000:
            console_logs.pop(0)
        _persist_entry(_CONSOLE_LOG_PATH, entry)
        try:
            print(
                f"[DegenerateGuard] {provider}/{model} degenerate output: "
                f"in={entry['in_tokens']} out={entry['out_tokens']} "
                f"effort={effort or '-'} action={action}",
                flush=True,
            )
        except UnicodeEncodeError:
            print(
                "[DegenerateGuard] degenerate output (ascii-folded)",
                flush=True,
            )
    except Exception as _dog_err:
        print(f"[DegenerateGuard] note failed (non-blocking): {_dog_err}", flush=True)


def log_request_start(
    provider: str,
    model: str,
    config: dict,
    stream: bool = False,
    client: str = None,
    upstream_url: str = None,
    request_id: str = None,
    thinking: dict = None,
    combo: str = None,
) -> str:
    """Log the beginning of a proxied request to dashboard memory and stdout."""
    request_id = request_id or _short_request_id()
    now = datetime.now()
    entry = {
        "timestamp": now.isoformat(),
        "event": "start",
        "request_id": request_id,
        "provider": provider,
        "model": model,
        "stream": bool(stream),
    }
    if combo and combo != model:
        entry["combo"] = combo
        # Store in registry so END log_request can pick it up without
        # needing a combo= param at every call site.
        _combo_registry[request_id] = combo
        if len(_combo_registry) > 5000:
            # Evict oldest 200 entries to keep memory bounded.
            for _old in list(_combo_registry.keys())[:200]:
                _combo_registry.pop(_old, None)
    if client:
        entry["client"] = client
    if upstream_url:
        entry["upstream_url"] = _safe_trace_value(upstream_url)
    if thinking:
        # Reasoning/thinking knobs actually applied to the upstream payload
        # (e.g. {"effort": "max", "reasoning_mode": "pro"}). Fail-open, never
        # required, and values are scrubbed like any other trace field.
        try:
            entry["thinking"] = {
                str(k): _safe_trace_value(v) for k, v in thinking.items() if v is not None
            }
        except Exception:
            pass

    console_logs.append(entry)
    if len(console_logs) > 10000:
        console_logs.pop(0)
    _persist_entry(_CONSOLE_LOG_PATH, entry)

    _thinking_str = ""
    if entry.get("thinking"):
        try:
            _thinking_str = " thinking=" + ",".join(
                f"{k}:{v}" for k, v in entry["thinking"].items()
            )
        except Exception:
            _thinking_str = ""

    msg = (
        f"[BSL][{request_id}] START client={client or 'openai'} "
        f"provider={provider} model={model} stream={bool(stream)} "
        f"upstream={_safe_trace_value(upstream_url) or '-'}{_thinking_str}"
    )
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode('ascii', 'replace').decode('ascii'), flush=True)

    # In-flight registry (Part C): record this request so the Usage tab's live
    # strip can show it before the SQLite ledger row exists (log_request).
    _register_inflight(request_id, {
        "_started_epoch": now.timestamp(),
        "started_at": entry["timestamp"],
        "provider": provider,
        "model": model,
        "client": client,
        "stream": bool(stream),
        "upstream_url": _safe_trace_value(upstream_url) if upstream_url else None,
        "thinking": entry.get("thinking"),
    })

    return request_id


def log_request(
    provider: str,
    model: str,
    status: int,
    ttft: float,
    in_tokens: int,
    out_tokens: int,
    cached_tokens: int,
    config: dict,
    error_msg: str = None,
    total_time: float = None,
    request_id: str = None,
    event: str = "end",
    client: str = None,
    stream: bool = None,
    upstream_url: str = None,
    conn_index: int = None,
    thinking: dict = None,
    cache_write_tokens: int = 0,
    combo: str = None,
    degenerate: bool = False,
):
    """Log a request to Usage tracker, dashboard console, and stdout trace."""
    now = datetime.now()
    timestamp = now.isoformat()
    ttft_ms = round(ttft * 1000, 2) if ttft else 0.0
    total_ms = round(total_time * 1000, 2) if total_time is not None else None

    # 1. Console Log entry
    log_entry = {
        "timestamp": timestamp,
        "event": event,
        "provider": provider,
        "model": model,
        "status": status,
        "ttft_ms": ttft_ms,
        "total_time_ms": total_ms,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "cached_tokens": cached_tokens,
        "cache_write_tokens": cache_write_tokens,
    }
    if combo and combo != model:
        log_entry["combo"] = combo
    # Auto-pick combo from registry when not explicitly supplied.
    # Use get() not pop() — the same request_id may appear in multiple
    # log_request calls (probe failures, stream finally blocks, etc.).
    # The registry is bounded and evicted in log_request_start.
    elif request_id and request_id in _combo_registry:
        _resolved_combo = _combo_registry.get(request_id)
        if _resolved_combo and _resolved_combo != model:
            log_entry["combo"] = _resolved_combo
    if request_id:
        log_entry["request_id"] = request_id
    if client:
        log_entry["client"] = client
    if stream is not None:
        log_entry["stream"] = bool(stream)
    if upstream_url:
        log_entry["upstream_url"] = _safe_trace_value(upstream_url)
    if degenerate:
        # Degenerate-output guard (Lane 1): 200 stream matching the rubble
        # signature (large input, <=DEGENERATE_OUTPUT_TOKEN_CEILING output).
        # Telemetry-only flag — does not reclassify status or trip breakers.
        log_entry["degenerate"] = True
    if error_msg:
        # ONE physical line — flatten the RAW body first (dicts → compact JSON
        # with default=str, strings → newlines collapsed), then let
        # _safe_trace_value redact secrets. Feeds both the dashboard row and
        # the printed END line; multi-line bodies broke both surfaces.
        log_entry["error"] = _safe_trace_value(
            _single_line_error(error_msg), max_len=500
        )
    if thinking:
        try:
            log_entry["thinking"] = {
                str(k): _safe_trace_value(v) for k, v in thinking.items() if v is not None
            }
        except Exception:
            pass

    # A terminal 200 with zero input AND zero output tokens is an empty
    # completion only when no first token ever arrived (ttft falsy).
    # A streamed response with content but missing usage is a telemetry
    # gap, not an empty completion — do not reclassify those as errors
    # (would softban healthy leaves / open good circuit breakers).
    if (
        event == "end"
        and status == 200
        and in_tokens == 0
        and out_tokens == 0
        and error_msg is None
        and not ttft
    ):
        status = 502
        error_msg = "empty"
        log_entry["status"] = status
        log_entry["error"] = error_msg

    # A streaming request can reach log_request from both an inner generator
    # finally block and an outer cancellation guard. Keep one visible END row.
    # A non-200 result is more authoritative than a provisional 200, so replace
    # the in-memory row when the later event reports a disconnect/error.
    _non_usage = _is_non_usage_provider(provider)
    _skip_side_effects = False
    if event == "end" and request_id and request_id in _terminal_end_registry:
        _existing_idx = _terminal_end_registry[request_id]
        _existing = console_logs[_existing_idx] if 0 <= _existing_idx < len(console_logs) else None
        if _existing is not None:
            _existing_status = _existing.get("status")
            _is_late_disconnect_after_completion = (
                _existing_status == 200
                and status == 499
                and ((_existing.get("out_tokens") or 0) > 0 or out_tokens > 0)
            )
            _replace_existing = (
                _existing_status == 200
                and status != 200
                and not _is_late_disconnect_after_completion
            )
            if _replace_existing:
                console_logs[_existing_idx] = log_entry
                _persist_entry(_CONSOLE_LOG_PATH, {**log_entry, "event": "end_correction"})
                # The provisional 200 was already recorded as a success by
                # ep.record_outcome / CircuitBreaker.record_outcome in the
                # first pass. Re-record with the corrected (non-200) status so
                # error prevention and circuit breaker see the real outcome.
                if not _non_usage:
                    try:
                        import app.error_prevention as ep
                        ep.record_outcome(config, provider, model, status, error_msg, out_tokens=out_tokens)
                    except Exception as _ep_err:
                        print(f"[ErrorPrevention] correction record_outcome failed (non-blocking): {_ep_err}", flush=True)
                    try:
                        from app.circuit_breaker import get_breaker
                        _breaker = get_breaker()
                        if _breaker and _breaker.enabled and conn_index is not None:
                            _breaker.record_outcome(
                                provider, model, conn_index, status, error_msg, out_tokens=out_tokens,
                            )
                    except Exception as _cb_err:
                        print(f"[CircuitBreaker] correction record_outcome failed (non-blocking): {_cb_err}", flush=True)
            elif _existing_status == 200 and status == 200:
                _new_tot = (in_tokens or 0) + (out_tokens or 0) + (cached_tokens or 0) + (cache_write_tokens or 0)
                _old_tot = (
                    (_existing.get("in_tokens") or 0)
                    + (_existing.get("out_tokens") or 0)
                    + (_existing.get("cached_tokens") or 0)
                    + (_existing.get("cache_write_tokens") or 0)
                )
                if _new_tot > _old_tot:
                    console_logs[_existing_idx] = log_entry
                    if not _non_usage:
                        try:
                            rates_map = _load_model_costs(config)
                            m_rates = rates_map.get(model, {"in": 0.0, "out": 0.0, "cache": 0.0})
                            in_write = cache_write_tokens
                            in_uncached = max(0, in_tokens - cached_tokens - in_write)
                            cost = (
                                (in_uncached / 1_000_000) * m_rates["in"]
                                + (in_write / 1_000_000) * (m_rates["in"] * 1.25)
                                + (cached_tokens / 1_000_000) * m_rates["cache"]
                                + (out_tokens / 1_000_000) * m_rates["out"]
                            )
                            cache_savings = (
                                (cached_tokens / 1_000_000) * (m_rates["in"] - m_rates["cache"])
                                if cached_tokens else 0.0
                            )
                            if (
                                usage_stats
                                and usage_stats[-1].get("provider") == provider
                                and usage_stats[-1].get("model") == model
                            ):
                                usage_stats[-1].update({
                                    "in_cached": cached_tokens,
                                    "cache_write_tokens": in_write,
                                    "in_uncached": in_uncached,
                                    "out": out_tokens,
                                    "cost": cost,
                                    "savings": cache_savings,
                                })
                            if not _is_pytest_default_path(_get_usage_db_path(), _DEFAULT_USAGE_DB_PATH):
                                with _usage_conn() as _uconn:
                                    _uconn.execute(
                                        """UPDATE usage_events
                                           SET in_cached = ?, cache_write_tokens = ?, in_uncached = ?,
                                               out = ?, cost = ?, savings = ?
                                           WHERE id = (
                                               SELECT id FROM usage_events
                                               WHERE provider = ? AND model = ?
                                               ORDER BY id DESC LIMIT 1
                                           )""",
                                        (
                                            cached_tokens, in_write, in_uncached,
                                            out_tokens, cost, cache_savings,
                                            provider, model,
                                        ),
                                    )
                        except Exception:
                            pass
            _skip_side_effects = True

    if not _skip_side_effects:
        console_logs.append(log_entry)
        if event == "end" and request_id:
            _terminal_end_registry[request_id] = len(console_logs) - 1
            if len(_terminal_end_registry) > 5000:
                for _old_k in list(_terminal_end_registry.keys())[:500]:
                    _terminal_end_registry.pop(_old_k, None)
        _persist_entry(_CONSOLE_LOG_PATH, log_entry)

        if len(console_logs) > 10000:
            console_logs.pop(0)
            # Decrement all indices by 1 instead of clearing, so in-flight
            # streaming requests retain their dedup tracking.
            _to_keep = {k: v - 1 for k, v in _terminal_end_registry.items() if v > 0}
            _terminal_end_registry.clear()
            _terminal_end_registry.update(_to_keep)

    trace_id = request_id or "noid"
    _thinking_str = ""
    if log_entry.get("thinking"):
        try:
            _thinking_str = " thinking=" + ",".join(
                f"{k}:{v}" for k, v in log_entry["thinking"].items()
            )
        except Exception:
            _thinking_str = ""
    _combo_str = f" combo={log_entry['combo']}" if log_entry.get("combo") else ""
    msg = (
        f"[BSL][{trace_id}] {event.upper()} status={status} "
        f"client={client or '-'} provider={provider} model={model}{_combo_str} "
        f"ttft={ttft_ms}ms total={total_ms if total_ms is not None else '-'}ms "
        f"in={in_tokens} out={out_tokens} cached={cached_tokens} "
        f"error={_safe_trace_value(_single_line_error(error_msg), max_len=180) if error_msg else '-'}{_thinking_str}"
    )
    if not _skip_side_effects:
        try:
            print(msg, flush=True)
        except UnicodeEncodeError:
            print(msg.encode('ascii', 'replace').decode('ascii'), flush=True)

    # Auto Error Prevention — record outcome (may softban/longban/disable model).
    # Fail-open: prevention logic must never break request logging.
    if not _skip_side_effects and not _non_usage:
        try:
            import app.error_prevention as ep
            ep.record_outcome(config, provider, model, status, error_msg, out_tokens=out_tokens)
        except Exception as _ep_err:
            print(f"[ErrorPrevention] record_outcome failed (non-blocking): {_ep_err}", flush=True)

        # Circuit Breaker — record per-connection outcome (may OPEN a bad connection).
        # Fail-open: breaker logic must never break request logging.
        try:
            from app.circuit_breaker import get_breaker
            _breaker = get_breaker()
            if _breaker and _breaker.enabled and conn_index is not None:
                _breaker.record_outcome(
                    provider, model, conn_index, status, error_msg, out_tokens=out_tokens,
                )
        except Exception as _cb_err:
            print(f"[CircuitBreaker] record_outcome failed (non-blocking): {_cb_err}", flush=True)

    # 2. Usage / Cost Tracking
    _err_token = None
    if status != 200:
        _err_token = _short_error_token(error_msg) if error_msg else "http_%s" % status
    if _err_token and not _skip_side_effects:
        if _non_usage:
            _complete_inflight(request_id)
        else:
            _preserve_err_in = bool(status == 499 or cached_tokens > 0 or cache_write_tokens > 0)
            _err_in_write = cache_write_tokens if _preserve_err_in else 0
            _err_in_cached = cached_tokens if _preserve_err_in else 0
            _err_in_uncached = max(0, in_tokens - _err_in_cached - _err_in_write) if _preserve_err_in else 0
            err_entry = {
                "timestamp": timestamp,
                "provider": provider,
                "model": model,
                "ttft_ms": ttft_ms,
                "total_time_ms": total_ms,
                "in_cached": _err_in_cached,
                "cache_write_tokens": _err_in_write,
                "in_uncached": _err_in_uncached,
                "out": out_tokens,
                "cost": 0.0,
                "savings": 0.0,
                "error": _err_token,
            }
            if request_id:
                err_entry["request_id"] = request_id
            _apply_fel_context(err_entry, _take_fel_context(request_id))
            append_usage_event(err_entry)
            usage_stats.append(err_entry)
            # SQLite now holds the terminal row for this request — drop it from
            # the in-flight registry so the live strip reclaims the slot.
            _complete_inflight(request_id)
            if len(usage_stats) > _USAGE_RETENTION:
                del usage_stats[:-_USAGE_RETENTION]
            try:
                _persist_entry(
                    _USAGE_LOG_PATH,
                    err_entry,
                    max_file_size=_USAGE_MAX_LOG_FILE_SIZE,
                    max_entries=_USAGE_RETENTION,
                )
            except Exception:
                pass
    if status == 200 and not _skip_side_effects:
        if _non_usage:
            _complete_inflight(request_id)
        else:
            rates_map = _load_model_costs(config)
            m_rates = rates_map.get(model, {"in": 0.0, "out": 0.0, "cache": 0.0})

            in_write = cache_write_tokens
            in_uncached = max(0, in_tokens - cached_tokens - in_write)

            # Precise cost formula
            cost_uncached_in = (in_uncached / 1_000_000) * m_rates["in"]
            cost_write_in = (in_write / 1_000_000) * (m_rates["in"] * 1.25)
            cost_cached_in = (cached_tokens / 1_000_000) * m_rates["cache"]
            cost_out_total = (out_tokens / 1_000_000) * m_rates["out"]

            cost = cost_uncached_in + cost_write_in + cost_cached_in + cost_out_total

            # Savings = What we WOULD have paid (in_tokens * in_rate) minus what we DID pay (in_uncached * in_rate + cached * cache_rate)
            # Simplified: cached_tokens * (in_rate - cache_rate)
            cache_savings = (cached_tokens / 1_000_000) * (m_rates["in"] - m_rates["cache"]) if cached_tokens else 0.0

            usage_entry = {
                "timestamp": timestamp,
                "provider": provider,
                "model": model,
                "ttft_ms": ttft_ms,
                "total_time_ms": total_ms,
                "in_cached": cached_tokens,
                "cache_write_tokens": cache_write_tokens,
                "in_uncached": in_uncached,
                "out": out_tokens,
                "cost": cost,
                "savings": cache_savings
            }
            if request_id:
                usage_entry["request_id"] = request_id
            _apply_fel_context(usage_entry, _take_fel_context(request_id))
            # Write to SQLite — the only durable usage source of truth.
            append_usage_event(usage_entry)
            # Legacy compat list: retain newest _USAGE_RETENTION entries.
            usage_stats.append(usage_entry)
            # SQLite now holds the terminal row for this request — drop it from
            # the in-flight registry so the live strip reclaims the slot.
            _complete_inflight(request_id)
            if len(usage_stats) > _USAGE_RETENTION:
                del usage_stats[:-_USAGE_RETENTION]
            # Optional JSONL archive append (kept for backward-compat; reads come from SQLite).
            # Usage-specific rotation policy — do not inherit console 5k/5 MB limits.
            try:
                _persist_entry(
                    _USAGE_LOG_PATH,
                    usage_entry,
                    max_file_size=_USAGE_MAX_LOG_FILE_SIZE,
                    max_entries=_USAGE_RETENTION,
                )
            except Exception:
                pass  # archive write must never fail


# (Part D) Legacy recompute cache removed — SQLite is the sole usage source of
# truth; costs are materialised at write time in log_request → append_usage_event.

async def run_error_analysis(http_client: httpx.AsyncClient, config: dict):
    """
    Extract errors from console_logs and use Routing Manager AP to analyze them.
    Saves an artifact file.
    """
    global console_logs
    # 1. Extract errors
    errors = [log for log in console_logs if log.get("error")]
    if not errors:
        return  # Nothing to analyze
        
    # 2. Get Routing Manager AP Profile
    ap_profile_path = "artifacts/bsl_router_ap_profile.json"
    ap_instructions = ""
    try:
        with open(ap_profile_path, "r", encoding="utf-8") as f:
            ap_data = json.load(f)
            # Flatten the AP DNA into instructions
            dna = ap_data.get("voiceDNA", {})
            ap_instructions = (
                f"Role: {dna.get('archetype', 'Routing Manager')}\n"
                f"Core Philosophy: {dna.get('corePhilosophy', '')}\n"
                f"Voice: {', '.join(dna.get('voiceQualities', []))}\n"
                f"Avoid: {', '.join(dna.get('bannedElements', []))}\n"
            )
    except Exception:
        ap_instructions = "You are the Routing Manager. Analyze these errors technically and decisively."

    error_summary = json.dumps(errors, indent=2)
    
    prompt = (
        f"{ap_instructions}\n\n"
        f"You must analyze the following proxy errors extracted from the BSL Router console log. "
        f"Generate a structured Markdown report with:\n"
        f"1. Error classification\n"
        f"2. Root cause hypothesis\n"
        f"3. Impact severity\n"
        f"4. Recommended action\n\n"
        f"Errors:\n{error_summary}"
    )

    # 3. Use the cheapest/fastest model available for analysis (usually gpt-4o-mini or gemini-flash)
    analysis_model = "gpt-4o-mini"
    t = config.get("tools", {})
    if t.get("docs_summary_model"):
        analysis_model = t["docs_summary_model"]
        
    # Resolve connection
    provider_name = None
    # Guard: a malformed alias entry (bare string / None) has no .get();
    # a non-dict aliases section cannot be keyed by model name. Skip instead
    # of crashing the background error-analysis worker.
    _aliases = config.get("aliases", {}) or {}
    _alias_entry = _aliases.get(analysis_model) if isinstance(_aliases, dict) else None
    if isinstance(_alias_entry, dict):
        provider_name = _alias_entry.get("provider")
        analysis_model = _alias_entry.get("model", analysis_model)
        
    if not provider_name:
        _ap_providers = config.get("providers") or {}
        for prov_id, prov_data in (_ap_providers.items() if isinstance(_ap_providers, dict) else []):
            if not isinstance(prov_data, dict):
                continue
            _ap_models = prov_data.get("models") or []
            for m in (_ap_models if isinstance(_ap_models, list) else []):
                if isinstance(m, dict) and m.get("id") == analysis_model:
                    provider_name = prov_id
                    break
            if provider_name:
                break
                
    if not provider_name:
        return
        
    # Guard: providers / provider entry / connections may be malformed.
    _providers = config.get("providers", {}) or {}
    provider_config = _providers.get(provider_name, {}) if isinstance(_providers, dict) else {}
    if not isinstance(provider_config, dict):
        provider_config = {}
    _conns = provider_config.get("connections", []) or []
    active_connections = [
        c for c in (_conns if isinstance(_conns, list) else [])
        if isinstance(c, dict) and c.get("enabled", True)
    ]
    if not active_connections:
        return
        
    import random
    active_conn = random.choice(active_connections)
    
    payload = {
        "model": analysis_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.40,
        "top_p": 0.85,
        "max_tokens": 4096,
    }
    
    _api_key = (active_conn.get('api_key') or '').strip()
    if not _api_key:
        # Blank key previously built 'Authorization: Bearer ' (trailing space),
        # which httpcore rejects at send time with ValueError: Illegal header
        # value — the probe would die inside this try-block either way. Skip
        # cleanly instead; blank-key connections can't serve the probe.
        return
    headers = {
        "Authorization": f"Bearer {_api_key}",
        "Content-Type": "application/json"
    }

    base_url = active_conn.get("base_url", "").rstrip("/")
    
    try:
        resp = await http_client.post(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=300.0)
        resp.raise_for_status()
        report_text = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
        
        # Save Artifact
        now = datetime.now()
        filename = f"error_report_{now.strftime('%Y%m%d_%H%M%S')}.md"
        filepath = os.path.join("artifacts/error_reports", filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report_text)
            
        error_reports.append({
            "timestamp": now.isoformat(),
            "filename": filename,
            "filepath": filepath,
            "error_count": len(errors)
        })
        # Bound growth: keep only the newest 100 reports in memory.
        if len(error_reports) > 100:
            del error_reports[:-100]

        # Clear errors from console_logs after analysis
        console_logs = [log for log in console_logs if not log.get("error")]
        
    except Exception as e:
        print(f"[Observability] Error analysis failed: {e}")
