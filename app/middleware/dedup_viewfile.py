"""Middleware.dedup_viewfile — In-Window view_file Duplicate Pair Stripper

Request-local middleware that strips redundant `view_file` tool pairs from a
Gemini request's `contents` array BEFORE it is converted to OpenAI format.

Motivation (transcript analysis of a 4850-step agent conversation):
    - 928 total view_file calls; 725 (76.2%) re-read a path already read earlier.
    - At a 128k-token window, 632 of those duplicates (87.2%) happened while the
      earlier copy was STILL resident in the model's context window.
    - ~2.33 MB of pure redundancy resident on heavy-tool models such as glm-5.3.

This is a MITIGATION of the model re-reading behavior, not a root-cause fix: the
model still issues the duplicate calls, dedup just makes them cheaper by dropping
the redundant tool pair from the request sent upstream.

CRITICAL INVARIANT — PAIRED REMOVAL IS ATOMIC
    Gemini wire format pairs functionCall <-> functionResponse BY POSITION; there
    is no per-call id on the wire. `app/compat/adapters/gemini.py` mints ids with
    a FIFO queue (`_pending_calls`, see L407-513): each functionResponse is paired
    to the oldest pending functionCall of the same name.

    Therefore removing a functionResponse while leaving its functionCall (or vice
    versa) desynchronizes the FIFO and corrupts every downstream tool_call_id.
    Removal MUST happen for BOTH halves of a pair. A unit test proves no orphan
    half is ever produced.

PART-LEVEL OPERATION
    A Gemini `content` entry carries `role` + `parts[]`. Several parts may share
    one content entry (e.g. text + functionCall, or multiple functionCalls).
    Removal operates at the PART level; a content entry is dropped only after
    part removal leaves it with zero parts.

FAIL-OPEN
    The whole transform is wrapped in try/except. ANY exception returns the
    ORIGINAL request unmodified with zeroed stats. A dedup bug must never break
    an inbound request.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

__all__ = ["dedup_viewfile_pairs"]

# The IDE tool name for reading a whole file. Matched defensively and
# case-insensitively against the functionCall `name`.
_VIEW_FILE_TOOL = "view_file"

# Mutating file tools that invalidate any prior cached view_file of the same path
# so subsequent post-edit verification reads are NEVER stripped (RC-2 fix).
_MUTATING_FILE_TOOLS = frozenset({
    "edit_file",
    "write_file",
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
    "notebookedit",
    "notebook_edit",
    "apply_patch",
    "patch_file",
    "create_file",
    "delete_file",
})

_SHELL_EXEC_TOOLS = frozenset({
    "run_command",
    "bash",
    "run_shell_command",
    "execute_command",
})

_READONLY_SHELL_CMD_RE = re.compile(
    r"^(?:[\w:\\/.-]*[\\/])?(?:rg|grep|egrep|fgrep|findstr|select-string|sls|get-childitem|gci|get-content|gc|ls|dir|cat|head|tail|wc|pwd|which|where|stat|file|find|fd)(?:\.exe)?\b"
    r"|^(?:[\w:\\/.-]*[\\/])?git(?:\.exe)?\s+(?:-C\s+\S+\s+)*(?:(?:status|diff|log|show|rev-parse|blame|ls-files|grep)\b|branch(?:\s+(?:-a|--all|-r|--remotes|-v|-vv|--list))*\s*$)",
    re.IGNORECASE,
)
_SHELL_MUTATE_META_RE = re.compile(r"[|><;`&()\r\n]|\$\(")
_DESTRUCTIVE_FIND_OR_OUTPUT_RE = re.compile(
    r"(?:^|\s)--output(?:=|\s)|^(?:[\w:\\/.-]*[\\/])?(?:find|fd)(?:\.exe)?\b[\s\S]*?(?:^|\s)(?:-(?:delete|exec|execdir|ok|okdir|fprint\w*|fls|x)|--exec(?:-batch)?)\b",
    re.IGNORECASE,
)
_VIEW_FILE_ERROR_TEXT_RE = re.compile(
    r"^(?:\s*(?:error\b|encountered error in tool execution:|failed to read\b|cannot read\b|enoent\b|eacces\b|eperm\b|permission denied\b|file (?:does not exist|not found)\b))|\btransient read error\b",
    re.IGNORECASE,
)

# Argument keys on the view_file functionCall. The Antigravity IDE tool carries
# the target path under `AbsolutePath`. Optional line-range bounds are carried
# under `StartLine` / `EndLine` (whole-file reads omit both).
_PATH_ARG = "AbsolutePath"
_START_LINE_ARG = "StartLine"
_END_LINE_ARG = "EndLine"

_MUTATING_PATH_ARGS = (
    "TargetFile",
    "AbsolutePath",
    "Path",
    "file_path",
    "path",
    "notebook_path",
    "target_file",
    "filename",
)
_PATCH_FILE_RE = re.compile(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*(.+?)\s*$", re.MULTILINE)


def _zero_stats() -> Dict[str, Any]:
    return {"duplicates_removed": 0, "bytes_saved_est": 0, "paths_seen": 0}


def _is_view_file_call(name: str) -> bool:
    """Case-insensitive exact match on the resolved tool name."""
    return isinstance(name, str) and name.strip().lower() == _VIEW_FILE_TOOL


def _is_mutating_file_call(name: str) -> bool:
    """Case-insensitive match for file-mutating tools that invalidate cached reads."""
    return isinstance(name, str) and name.strip().lower() in _MUTATING_FILE_TOOLS


def _is_shell_exec_call(name: str) -> bool:
    """Case-insensitive match for shell execution tools."""
    return isinstance(name, str) and name.strip().lower() in _SHELL_EXEC_TOOLS


def _is_provably_readonly_shell_call(fc: Dict[str, Any]) -> bool:
    """Return True iff the shell functionCall is a single provably read-only command."""
    args = fc.get("args")
    if args is None:
        args = fc.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            args = {"command": args}
    if not isinstance(args, dict):
        return False
    cmd = ""
    for key in ("CommandLine", "command", "cmd"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            cmd = val.strip()
            break
    if not cmd or _SHELL_MUTATE_META_RE.search(cmd) or _DESTRUCTIVE_FIND_OR_OUTPUT_RE.search(cmd):
        return False
    return bool(_READONLY_SHELL_CMD_RE.match(cmd))


def _canonical_cmp_path(norm_path: str) -> str:
    """Normalize slash direction for Windows/POSIX path equality during invalidation."""
    if not norm_path:
        return ""
    return re.sub(r"/+", "/", norm_path.replace("\\", "/")).strip().lower()


def _extract_mutated_paths(fc: Dict[str, Any]) -> List[str]:
    """Extract all file paths targeted by a mutating tool functionCall."""
    args = fc.get("args")
    if args is None:
        args = fc.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            args = {"patch": args}
    if not isinstance(args, dict):
        return []

    found: List[str] = []
    for key in _MUTATING_PATH_ARGS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            norm = _normalize_path(val)
            if norm:
                found.append(norm)
    for patch_key in ("patch", "input", "diff"):
        pval = args.get(patch_key)
        if isinstance(pval, str) and "*** " in pval:
            for m in _PATCH_FILE_RE.finditer(pval):
                norm = _normalize_path(m.group(1))
                if norm:
                    found.append(norm)
    return found


def _normalize_path(raw: Any) -> str:
    """Normalize an AbsolutePath argument value to a canonical comparison key.

    Handles JSON-string encodings (the IDE sometimes passes the path as a JSON
    string rather than a bare value), strips surrounding quotes / backslash
    escapes, and lowercases for Windows case-insensitivity.
    """
    if raw is None:
        return ""
    # If the caller passed a JSON string (e.g. '"D:\\\\a.py"'), decode it first.
    if isinstance(raw, str):
        s = raw.strip()
        # Try json.loads only when it looks quoted/escaped; bare paths (no
        # quotes, no backslashes) are taken verbatim to avoid mangling them.
        if (s.startswith('"') and s.endswith('"')) or "\\\\" in s:
            try:
                decoded = json.loads(s)
                if isinstance(decoded, str):
                    s = decoded
            except (ValueError, TypeError):
                pass
        # Strip any residual surrounding quotes.
        s = s.strip().strip('"').strip("'")
        return s.lower()
    # Non-string scalars: coerce defensively.
    try:
        return str(raw).strip().strip('"').strip("'").lower()
    except Exception:
        return ""


def _extract_path(fc: Dict[str, Any]) -> str:
    """Pull the AbsolutePath out of a functionCall's args, tolerating shape
    variants (dict args, JSON-string args, bare string)."""
    args = fc.get("args")
    if args is None:
        args = fc.get("arguments")
    if args is None:
        return ""

    # args may arrive as a JSON string ({"AbsolutePath": ...}) — parse once.
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            # A bare path string with no wrapping object: treat as the path.
            return _normalize_path(args)

    if isinstance(args, dict):
        return _normalize_path(args.get(_PATH_ARG))

    return _normalize_path(args)


def _range_key(fc: Dict[str, Any]) -> Tuple[Any, Any]:
    """Return the (StartLine, EndLine) bounds used to decide whether two reads
    of the SAME path are actually distinct reads.

    Reads are deduplicated ONLY when their line ranges are equivalent:
      - both unbounded (whole-file reads) -> same range key
      - identical StartLine/EndLine        -> same range key
      - anything else                      -> distinct (kept separately)

    Missing bounds are normalized to None so two whole-file reads collapse.
    """
    args = fc.get("args")
    if args is None:
        args = fc.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            args = {}
    if not isinstance(args, dict):
        args = {}

    def _bound(key: str) -> Any:
        if key not in args:
            return None
        val = args[key]
        if val is None or val == "":
            return None
        return val

    return (_bound(_START_LINE_ARG), _bound(_END_LINE_ARG))


def _response_name(fr: Dict[str, Any]) -> str:
    name = fr.get("name")
    return name.strip() if isinstance(name, str) else ""


def _est_bytes(part: Dict[str, Any]) -> int:
    """Estimate the wire byte cost of a part so stats can report savings.

    Uses the serialized JSON length as a conservative proxy. The exact byte
    count is not load-bearing — only used for the telemetry log line.
    """
    try:
        return len(json.dumps(part, ensure_ascii=True))
    except (TypeError, ValueError):
        return 0


def _classify_and_digest_response(fr: Dict[str, Any]) -> Tuple[bool, str]:
    """Return ``(is_error, sha256_hex)`` for a completed view_file response.

    Deduplication MUST compare completed ``(functionCall, functionResponse)``
    pairs and collapse ONLY semantically identical non-error responses so that:
      - a failed read followed by a successful retry keeps the successful read,
      - an external file edit (outside tracked tool calls) producing changed
        content keeps the updated read, and
      - identical redundant reads collapse deterministically without mutating
        prior prefix turns.
    """
    resp = fr.get("response")
    if not isinstance(resp, dict):
        raw_ser = json.dumps(resp, sort_keys=True, ensure_ascii=False, default=str)
        return True, hashlib.sha256(raw_ser.encode("utf-8")).hexdigest()

    if (
        bool(resp.get("isError"))
        or bool(resp.get("is_error"))
        or resp.get("error") not in (None, "", False)
        or str(resp.get("status") or "").strip().lower() in ("error", "failed", "failure")
    ):
        err_ser = json.dumps(resp, sort_keys=True, ensure_ascii=False, default=str)
        return True, hashlib.sha256(err_ser.encode("utf-8")).hexdigest()

    primary_text = ""
    for key in ("output", "result", "content"):
        val = resp.get(key)
        if isinstance(val, str):
            primary_text = val
            break
    if primary_text and len(primary_text) <= 600 and _VIEW_FILE_ERROR_TEXT_RE.search(primary_text):
        err_ser = json.dumps(resp, sort_keys=True, ensure_ascii=False, default=str)
        return True, hashlib.sha256(err_ser.encode("utf-8")).hexdigest()

    canonical = json.dumps(resp, sort_keys=True, ensure_ascii=False, default=str)
    return False, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dedup_viewfile_pairs(
    gemini_request: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Strip duplicate view_file tool pairs from a Gemini request's contents.

    Pairs each ``view_file`` ``functionCall`` with its FIFO-matched
    ``functionResponse`` first, then walks ``contents`` in chronological order.
    A later ``view_file`` pair for the same ``(canonical_path, range)`` is
    removed ONLY when:
      1. No mutating file tool or non-read-only shell command intervened, AND
      2. Both the baseline read and the candidate read succeeded (non-error), AND
      3. Their ``functionResponse.response`` payloads have identical digests.

    Changed observations (external edits, retries after transient read errors)
    are always preserved and update the baseline digest for subsequent reads.
    """
    try:
        if not isinstance(gemini_request, dict):
            return gemini_request, _zero_stats()

        contents = gemini_request.get("contents")
        if not isinstance(contents, list) or not contents:
            return gemini_request, _zero_stats()

        tools = gemini_request.get("tools")
        if tools is None and not any(
            isinstance(c, dict) and any(
                isinstance(p, dict) and ("functionCall" in p or "functionResponse" in p)
                for p in (c.get("parts") or [])
            )
            for c in contents
        ):
            return gemini_request, _zero_stats()

        # Pass 1: Build exact FIFO pairing between view_file functionCall and
        # view_file functionResponse coordinates (mirrors gemini.py L407-513).
        unmatched_calls: List[Tuple[int, int]] = []
        call_to_resp: Dict[Tuple[int, int], Tuple[int, int, Dict[str, Any]]] = {}
        for c_idx, content in enumerate(contents):
            if not isinstance(content, dict):
                continue
            parts = content.get("parts")
            if not isinstance(parts, list):
                continue
            for p_idx, part in enumerate(parts):
                if not isinstance(part, dict):
                    continue
                if "functionCall" in part:
                    fc = part.get("functionCall") or {}
                    name = fc.get("name") if isinstance(fc, dict) else None
                    if isinstance(fc, dict) and _is_view_file_call(name):
                        unmatched_calls.append((c_idx, p_idx))
                elif "functionResponse" in part:
                    fr = part.get("functionResponse") or {}
                    rname = _response_name(fr).lower()
                    if _is_view_file_call(rname) and unmatched_calls:
                        call_coord = unmatched_calls.pop(0)
                        call_to_resp[call_coord] = (c_idx, p_idx, fr)

        # Pass 2: Evaluate chronological state & mark ONLY semantically identical
        # non-error duplicate pairs for atomic removal.
        seen: Dict[Tuple[str, Any], str] = {}
        distinct_keys_seen: Set[Tuple[str, Any]] = set()
        drop_coords: Set[Tuple[int, int]] = set()
        duplicates_removed = 0
        bytes_saved_est = 0

        for c_idx, content in enumerate(contents):
            if not isinstance(content, dict):
                continue
            parts = content.get("parts")
            if not isinstance(parts, list):
                continue
            for p_idx, part in enumerate(parts):
                if not isinstance(part, dict) or "functionCall" not in part:
                    continue
                fc = part.get("functionCall") or {}
                name = fc.get("name") if isinstance(fc, dict) else None
                if not isinstance(fc, dict):
                    continue

                if _is_mutating_file_call(name):
                    mutated_cmp = {
                        _canonical_cmp_path(mp)
                        for mp in _extract_mutated_paths(fc)
                        if mp
                    }
                    if mutated_cmp:
                        seen = {
                            k: v
                            for k, v in seen.items()
                            if k[0] not in mutated_cmp
                        }
                    else:
                        seen.clear()
                    continue

                if _is_shell_exec_call(name):
                    if not _is_provably_readonly_shell_call(fc):
                        seen.clear()
                    continue

                if _is_view_file_call(name):
                    raw_path = _extract_path(fc)
                    cmp_path = _canonical_cmp_path(raw_path)
                    rkey = _range_key(fc)
                    dedup_key: Optional[Tuple[str, Any]] = (cmp_path, rkey) if cmp_path else None
                    if dedup_key is not None:
                        distinct_keys_seen.add(dedup_key)

                    matched = call_to_resp.get((c_idx, p_idx))
                    if matched is None or dedup_key is None:
                        continue

                    rc_idx, rp_idx, fr = matched
                    is_err, resp_digest = _classify_and_digest_response(fr)
                    if is_err:
                        # Never cache errors, and clear any prior digest so a
                        # subsequent recovery read is always preserved.
                        seen.pop(dedup_key, None)
                        continue

                    if seen.get(dedup_key) == resp_digest:
                        drop_coords.add((c_idx, p_idx))
                        drop_coords.add((rc_idx, rp_idx))
                        duplicates_removed += 1
                        bytes_saved_est += _est_bytes(part)
                        resp_part = contents[rc_idx]["parts"][rp_idx]
                        if isinstance(resp_part, dict):
                            bytes_saved_est += _est_bytes(resp_part)
                    else:
                        seen[dedup_key] = resp_digest

        paths_seen = len(distinct_keys_seen)
        if duplicates_removed == 0:
            return gemini_request, {
                "duplicates_removed": 0,
                "bytes_saved_est": 0,
                "paths_seen": paths_seen,
            }

        new_contents: list = []
        for c_idx, content in enumerate(contents):
            if not isinstance(content, dict):
                new_contents.append(content)
                continue
            parts = content.get("parts")
            if not isinstance(parts, list):
                new_contents.append(content)
                continue
            new_parts = [
                part
                for p_idx, part in enumerate(parts)
                if (c_idx, p_idx) not in drop_coords
            ]
            if new_parts:
                rebuilt_content = dict(content)
                rebuilt_content["parts"] = new_parts
                new_contents.append(rebuilt_content)

        rebuilt = dict(gemini_request)
        rebuilt["contents"] = new_contents
        return rebuilt, {
            "duplicates_removed": duplicates_removed,
            "bytes_saved_est": bytes_saved_est,
            "paths_seen": paths_seen,
        }
    except Exception:
        # FAIL-OPEN: any error returns the original request untouched. A dedup
        # bug must never break an inbound request.
        try:
            return gemini_request, _zero_stats()
        except Exception:
            return gemini_request, _zero_stats()
