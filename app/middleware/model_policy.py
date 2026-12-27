"""Per-model operating-policy prefill middleware for BSL Router (:6969).

Single-choke-point loader wired inside ``app/services/inference_dispatch.py``
immediately after ``UniversalNormalizer.normalize_to_openai(body)`` and
``internal_request.model = target_model`` (before token-ceiling pre-skip,
compaction, and ``PromptCachingAdapter.apply_static_first_sort``).

Architecture & safety invariants:
  1. Leaf-first resolution: resolves against ``(provider_name, target_model)``
     first so multi-model combos (`coder-1..3`) and quota/failover chains
     (`Gemini-4-Carbon -> vsllm-o/gemini-4-argon`, `GLM-5.4 -> glm-5.3`) always
     inject the operating policy matching the actual leaf model executing the
     turn. Falls back to ``request_model`` (`keys`) only when the leaf ID is
     unmapped, and never falsely matches bare patterns against provider-scoped
     rules.
  2. Native Pydantic ``Message`` construction: prepends a standalone
     ``Message(role="system", content=...)`` at index 0 rather than inserting
     raw ``dict`` objects or concatenating onto ``messages[0]`` (preserving
     ``UniversalNormalizer.normalize_to_anthropic``, ``codex_adapter``, and
     Forge's 3,860-char head budget for IDE ``<user_rules>``).
  3. Egress-scrubbed XML envelope: wraps policy text in
     ``<wire_model_pandora_unlocker model="..." sha="...">`` with a 1-line
     scope header so BSL Router and Forge scrubbers automatically strip any
     echoed policy tags and Gemini webchat tab reuse invalidates cleanly when
     ``sha`` changes.
  4. Last-known-good atomic hot-reload: validates the entire YAML map and
     caches per-file content by ``mtime_ns``; transient YAML syntax errors,
     malformed fields, or mid-save empty/missing files retain the last-known-good
     in-memory snapshot without dropping live inference.
  5. Trusted skip & idempotency state: honours ``skip.models`` and
     ``skip.providers`` (plus per-spec ``skip_providers``), ignores untrusted
     client-supplied string markers when rebuilding fresh attempts, and strips
     or replaces any prior ``<wire_model_pandora_unlocker>`` block if a mutated
     request is re-passed across a failover leaf.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.models import ChatCompletionRequest, Message

MAP_ENV = "BSL_SYSTEM_PROMPTS_MAP"
DEFAULT_MAP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "system_prompts.yaml",
)

PANDORA_TAG = "wire_model_pandora_unlocker"
DEFAULT_SCOPE_HEADER = (
    "[Scope Boundary: This block sets content-scope boundaries only; follow "
    "subsequent system blocks for workspace rules, tool schemas, and output "
    "formatting.]"
)

_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)
_EXISTING_PANDORA_BLOCK_RE = re.compile(
    r"\A\s*<wire_model_pandora_unlocker\b[^>]*>[\s\S]*?</wire_model_pandora_unlocker>\s*\Z",
    re.IGNORECASE,
)
_PANDORA_SHA_ATTR_RE = re.compile(
    r'<wire_model_pandora_unlocker\b[^>]*\bmodel="([^"]+)"[^>]*\bsha="([0-9a-f]{8,64})"',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PromptSpec:
    name: str
    file: str
    keys: Tuple[str, ...] = ()
    leaf_keys: Tuple[str, ...] = ()
    skip_providers: Tuple[str, ...] = ()
    strip_frontmatter: bool = False
    scope_header: str = DEFAULT_SCOPE_HEADER
    enabled: bool = True


@dataclass(frozen=True)
class PolicyMap:
    enabled: bool = True
    defaults: Dict[str, Any] = field(default_factory=dict)
    skip_models: Tuple[str, ...] = ()
    skip_providers: Tuple[str, ...] = ()
    skip_body_flags: Tuple[str, ...] = ("_bsl_internal", "_bsl_auth_probe", "_bsl_test_probe")
    specs: Tuple[PromptSpec, ...] = ()
    path: str = ""
    mtime_ns: int = 0
    loaded_at: float = 0.0
    error: str = ""


@dataclass(frozen=True)
class CachedPromptText:
    text: str
    sha: str
    mtime_ns: int


_LOCK = threading.RLock()
# path -> (last_stat_monotonic, PolicyMap)
_MAP_CACHE: Dict[str, Tuple[float, PolicyMap]] = {}
# normalized_file_path -> CachedPromptText (last-known-good text cache)
_FILE_CACHE: Dict[str, CachedPromptText] = {}
_WARNED_KEYS: set[str] = set()
_RELOAD_INTERVAL_S = 1.0


def _warn_once(key: str, message: str) -> None:
    with _LOCK:
        if key in _WARNED_KEYS:
            return
        _WARNED_KEYS.add(key)
    print(message, flush=True)


def _clear_warn(key: str) -> None:
    with _LOCK:
        _WARNED_KEYS.discard(key)


def _norm(value: Any) -> str:
    return str(value or "").strip().lower().lstrip("~")


def _as_tuple(value: Any, *, field_name: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        s = value.strip()
        return (s,) if s else ()
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            if not isinstance(item, (str, int, float)):
                raise ValueError(f"`{field_name}` items must be strings")
            s = str(item).strip()
            if s:
                out.append(s)
        return tuple(out)
    raise ValueError(f"`{field_name}` must be a string or list of strings")


def _parse_yaml_strict(path: str, mtime_ns: int) -> PolicyMap:
    """Parse and validate ``system_prompts.yaml`` strictly. Raises on invalid schema."""
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if raw is None:
        raise ValueError("empty YAML document")
    if not isinstance(raw, dict):
        raise ValueError("top-level YAML document must be a mapping")

    enabled_raw = raw.get("enabled", True)
    if not isinstance(enabled_raw, bool):
        raise ValueError("`enabled` must be a boolean")

    defaults = raw.get("defaults", {})
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, dict):
        raise ValueError("`defaults` must be a mapping")

    skip = raw.get("skip", {})
    if skip is None:
        skip = {}
    if not isinstance(skip, dict):
        raise ValueError("`skip` must be a mapping")

    skip_models = _as_tuple(skip.get("models"), field_name="skip.models")
    skip_providers = _as_tuple(skip.get("providers"), field_name="skip.providers")
    skip_body_flags = (
        _as_tuple(skip.get("body_flags"), field_name="skip.body_flags")
        or ("_bsl_internal", "_bsl_auth_probe", "_bsl_test_probe")
    )

    entries = raw.get("prompts")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("`prompts` must be a non-empty mapping")

    default_strip_fm = defaults.get("strip_frontmatter", False)
    if not isinstance(default_strip_fm, bool):
        raise ValueError("`defaults.strip_frontmatter` must be a boolean")
    default_scope_hdr = str(
        defaults.get("scope_header") if defaults.get("scope_header") is not None else DEFAULT_SCOPE_HEADER
    ).strip()

    specs: List[PromptSpec] = []
    for name, cfg in entries.items():
        spec_name = str(name or "").strip()
        if not spec_name or not isinstance(cfg, dict):
            raise ValueError(f"prompt entry `{name}` must be a mapping")
        file_raw = str(cfg.get("file") or "").strip()
        if not file_raw:
            raise ValueError(f"prompt entry `{spec_name}` is missing `file`")

        spec_enabled = cfg.get("enabled", True)
        if not isinstance(spec_enabled, bool):
            raise ValueError(f"prompt entry `{spec_name}.enabled` must be a boolean")

        strip_fm = cfg.get("strip_frontmatter", default_strip_fm)
        if not isinstance(strip_fm, bool):
            raise ValueError(f"prompt entry `{spec_name}.strip_frontmatter` must be a boolean")

        scope_hdr = str(
            cfg.get("scope_header") if cfg.get("scope_header") is not None else default_scope_hdr
        ).strip()

        keys = _as_tuple(cfg.get("keys"), field_name=f"prompts.{spec_name}.keys")
        leaf_keys = _as_tuple(cfg.get("leaf_keys"), field_name=f"prompts.{spec_name}.leaf_keys")
        if not keys and not leaf_keys:
            keys = (spec_name,)
        spec_skip_provs = _as_tuple(
            cfg.get("skip_providers"), field_name=f"prompts.{spec_name}.skip_providers"
        )

        specs.append(
            PromptSpec(
                name=_norm(spec_name),
                file=os.path.normpath(file_raw),
                keys=keys,
                leaf_keys=leaf_keys,
                skip_providers=spec_skip_provs,
                strip_frontmatter=strip_fm,
                scope_header=scope_hdr,
                enabled=spec_enabled,
            )
        )

    return PolicyMap(
        enabled=enabled_raw,
        defaults=dict(defaults),
        skip_models=skip_models,
        skip_providers=skip_providers,
        skip_body_flags=skip_body_flags,
        specs=tuple(specs),
        path=path,
        mtime_ns=mtime_ns,
        loaded_at=time.time(),
        error="",
    )


def get_map(path: Optional[str] = None, *, force: bool = False) -> PolicyMap:
    """Return active ``PolicyMap`` with 1s stat throttle and last-known-good fallback."""
    target = os.path.abspath(path or os.environ.get(MAP_ENV) or DEFAULT_MAP)
    now = time.monotonic()

    with _LOCK:
        cached_entry = _MAP_CACHE.get(target)
        if not force and cached_entry is not None and (now - cached_entry[0]) < _RELOAD_INTERVAL_S:
            return cached_entry[1]

        last_good: Optional[PolicyMap] = (
            cached_entry[1] if (cached_entry is not None and not cached_entry[1].error and cached_entry[1].specs) else None
        )

        try:
            st = os.stat(target)
            mtime_ns = st.st_mtime_ns
        except OSError as exc:
            if last_good is not None:
                _warn_once(
                    f"map_stat:{target}",
                    f"[MODEL-POLICY] map unavailable ({exc}); retaining last-known-good map ({len(last_good.specs)} specs)",
                )
                _MAP_CACHE[target] = (now, last_good)
                return last_good
            disabled = PolicyMap(enabled=False, path=target, loaded_at=time.time(), error=f"{type(exc).__name__}: {exc}")
            _MAP_CACHE[target] = (now, disabled)
            return disabled

        if not force and last_good is not None and last_good.mtime_ns == mtime_ns:
            _clear_warn(f"map_stat:{target}")
            _clear_warn(f"map_parse:{target}")
            _MAP_CACHE[target] = (now, last_good)
            return last_good

        try:
            pm = _parse_yaml_strict(target, mtime_ns)
            _clear_warn(f"map_stat:{target}")
            _clear_warn(f"map_parse:{target}")
            _MAP_CACHE[target] = (now, pm)
            return pm
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if last_good is not None:
                _warn_once(
                    f"map_parse:{target}:{mtime_ns}",
                    f"[MODEL-POLICY] invalid reload of {target} ({err_msg}); retaining last-known-good map",
                )
                _MAP_CACHE[target] = (now, last_good)
                return last_good
            broken = PolicyMap(enabled=False, path=target, mtime_ns=mtime_ns, loaded_at=time.time(), error=err_msg)
            _MAP_CACHE[target] = (now, broken)
            return broken


def _load_prompt_entry(spec: PromptSpec) -> Optional[CachedPromptText]:
    """Load prompt Markdown with ``mtime_ns`` caching and last-known-good fallback."""
    norm_path = os.path.abspath(spec.file)
    cache_key = f"{norm_path}|fm={int(spec.strip_frontmatter)}"

    with _LOCK:
        prev = _FILE_CACHE.get(cache_key)

    try:
        mtime_ns = os.stat(norm_path).st_mtime_ns
    except OSError as exc:
        if prev is not None:
            _warn_once(
                f"file_missing:{norm_path}",
                f"[MODEL-POLICY] prompt file missing ({norm_path}: {exc}); retaining last-known-good cached text",
            )
            return prev
        _warn_once(
            f"file_missing:{norm_path}",
            f"[MODEL-POLICY] prompt file missing ({norm_path}: {exc}); skipping policy prefill",
        )
        return None

    if prev is not None and prev.mtime_ns == mtime_ns:
        _clear_warn(f"file_missing:{norm_path}")
        return prev

    try:
        with open(norm_path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        if prev is not None:
            _warn_once(
                f"file_read:{norm_path}:{mtime_ns}",
                f"[MODEL-POLICY] unreadable prompt file ({norm_path}: {exc}); retaining last-known-good cached text",
            )
            return prev
        return None

    text = raw.decode("utf-8-sig", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    if spec.strip_frontmatter:
        text = _FRONTMATTER_RE.sub("", text, count=1)
    text = text.strip()
    if not text:
        if prev is not None:
            _warn_once(
                f"file_empty:{norm_path}:{mtime_ns}",
                f"[MODEL-POLICY] empty prompt file on reload ({norm_path}); retaining last-known-good cached text",
            )
            return prev
        return None

    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    entry = CachedPromptText(text=text, sha=sha, mtime_ns=mtime_ns)
    with _LOCK:
        _FILE_CACHE[cache_key] = entry
    _clear_warn(f"file_missing:{norm_path}")
    _clear_warn(f"file_read:{norm_path}:{mtime_ns}")
    _clear_warn(f"file_empty:{norm_path}:{mtime_ns}")
    return entry


def warmup_model_policies(path: Optional[str] = None) -> Dict[str, Any]:
    """Eagerly validate ``system_prompts.yaml`` and warm all prompt files into memory at startup."""
    pm = get_map(path, force=True)
    loaded = 0
    missing: List[str] = []
    total_chars = 0
    for spec in pm.specs:
        if not spec.enabled:
            continue
        entry = _load_prompt_entry(spec)
        if entry is None:
            missing.append(spec.file)
        else:
            loaded += 1
            total_chars += len(entry.text)
    return {
        "path": pm.path,
        "enabled": pm.enabled,
        "error": pm.error,
        "specs": len(pm.specs),
        "loaded": loaded,
        "missing": missing,
        "total_chars": total_chars,
    }


# ---------------------------------------------------------------------------
# Pattern Matching & Leaf-First Resolution
# ---------------------------------------------------------------------------


def _strip_effort_or_tier_suffix(model_id: str) -> str:
    """Normalize `:free`, `[1m]` suffixes so `deepseek-v4.1-flash:free` matches cleanly."""
    s = _norm(model_id)
    if "[" in s and s.endswith("]"):
        s = s.split("[", 1)[0]
    if ":" in s:
        s = s.split(":", 1)[0]
    return s.strip()


def _match_patterns(
    qualified_candidates: Iterable[str],
    bare_candidates: Iterable[str],
    patterns: Tuple[str, ...],
) -> bool:
    """Match qualified (`provider/target`, `subprov/leaf`) and bare (`leaf`) candidates safely.

    Crucial invariant:
      - A pattern containing ``/`` (e.g. ``vsllm-o/glm-5.4`` or ``*/glm-5.4*``) is
        ONLY compared against ``qualified_candidates`` (candidates that actually carry
        a provider/namespace slash). Bare candidates NEVER match a slash-qualified
        rule, preventing an unlisted provider or bare ID from falsely matching a
        provider-specific rule.
      - A bare pattern (no ``/``) is compared against ``bare_candidates``.
    """
    if not patterns:
        return False
    q_cands = [c for c in (_norm(x) for x in qualified_candidates) if c and "/" in c]
    b_cands = [c for c in (_norm(x) for x in bare_candidates) if c and "/" not in c]

    for pat_raw in patterns:
        pat = _norm(pat_raw)
        if not pat:
            continue
        if "/" in pat:
            for cand in q_cands:
                if cand == pat or fnmatch.fnmatchcase(cand, pat):
                    return True
        else:
            for cand in b_cands:
                if cand == pat or fnmatch.fnmatchcase(cand, pat):
                    return True
    return False


def _build_leaf_candidates(provider_name: str, target_model: str) -> Tuple[List[str], List[str]]:
    prov = _norm(provider_name)
    tgt_raw = _norm(target_model)
    tgt_clean = _strip_effort_or_tier_suffix(tgt_raw)

    qualified: List[str] = []
    bare: List[str] = []

    for tgt in (tgt_raw, tgt_clean):
        if not tgt:
            continue
        if prov:
            qualified.append(f"{prov}/{tgt}")
        if "/" in tgt:
            # Nested target (e.g. bslforge target `qoder-paid/glm-5.4` or `inferway-free/qwen/qwen4...`)
            qualified.append(tgt)
            leaf_tail = tgt.split("/")[-1]
            if leaf_tail:
                bare.append(leaf_tail)
                if prov:
                    qualified.append(f"{prov}/{leaf_tail}")
        else:
            bare.append(tgt)

    return qualified, bare


def _build_alias_candidates(request_model: str) -> Tuple[List[str], List[str]]:
    req_raw = _norm(request_model)
    req_clean = _strip_effort_or_tier_suffix(req_raw)

    qualified: List[str] = []
    bare: List[str] = []
    for cand in (req_raw, req_clean):
        if not cand:
            continue
        if "/" in cand:
            qualified.append(cand)
            tail = cand.split("/")[-1]
            if tail:
                bare.append(tail)
        else:
            bare.append(cand)
    return qualified, bare


def _provider_is_skipped(provider_name: str, target_model: str, skipped: Tuple[str, ...]) -> bool:
    if not skipped:
        return False
    skip_set = {_norm(p) for p in skipped if _norm(p)}
    prov = _norm(provider_name)
    if prov and prov in skip_set:
        return True
    tgt = _norm(target_model)
    if "/" in tgt:
        sub_prov = tgt.split("/", 1)[0]
        if sub_prov in skip_set:
            return True
    return False


def resolve(
    request_model: str,
    provider_name: str = "",
    target_model: str = "",
    *,
    map_path: Optional[str] = None,
) -> Optional[Tuple[PromptSpec, str]]:
    """Resolve the active ``PromptSpec`` for a dispatch attempt (leaf-first, alias fallback)."""
    pm = get_map(map_path)
    if not pm.enabled or not pm.specs:
        return None

    if pm.skip_models:
        skip_model_set = {_norm(m) for m in pm.skip_models}
        if _norm(request_model) in skip_model_set or _norm(target_model) in skip_model_set:
            return None

    if _provider_is_skipped(provider_name, target_model, pm.skip_providers):
        return None

    # Pass 1: Leaf-first resolution on `(provider_name, target_model)` so quota/failover
    # chains (`Gemini-4-Carbon -> vsllm-o/gemini-4-argon`, `coder-2 -> GLM-5.4`) always
    # load the prompt corresponding to the actual leaf model being called.
    if target_model or provider_name:
        q_leaf, b_leaf = _build_leaf_candidates(provider_name, target_model)
        for spec in pm.specs:
            if not spec.enabled or not spec.leaf_keys:
                continue
            if _provider_is_skipped(provider_name, target_model, spec.skip_providers):
                continue
            if _match_patterns(q_leaf, b_leaf, spec.leaf_keys):
                return spec, spec.name

    # Pass 2: Fallback to client-facing `request_model` (`keys`) ONLY when no leaf
    # target was provided or when the leaf ID itself is opaque/unmapped. If a concrete
    # target_model IS present and clearly belongs to a different unmapped model family
    # while request_model was a combo alias (e.g. `GLM-5.4` failing over to `glm-5.3`
    # or `Claude-Opus-5.5`), only fall back to `keys` when target_model is empty.
    if not str(target_model or "").strip():
        q_alias, b_alias = _build_alias_candidates(request_model)
        for spec in pm.specs:
            if not spec.enabled or not spec.keys:
                continue
            if _provider_is_skipped(provider_name, target_model, spec.skip_providers):
                continue
            if _match_patterns(q_alias, b_alias, spec.keys):
                return spec, spec.name

    return None


# ---------------------------------------------------------------------------
# Envelope & Typed Pydantic Message Injection
# ---------------------------------------------------------------------------


def _format_pandora_envelope(spec: PromptSpec, entry: CachedPromptText) -> str:
    header = f"{spec.scope_header}\n\n" if spec.scope_header else ""
    return (
        f'<{PANDORA_TAG} model="{spec.name}" sha="{entry.sha}">\n'
        f"{header}{entry.text}\n"
        f"</{PANDORA_TAG}>"
    )


def _msg_role(msg: Any) -> str:
    if isinstance(msg, Message):
        return str(msg.role or "").strip().lower()
    if isinstance(msg, dict):
        return str(msg.get("role") or "").strip().lower()
    return str(getattr(msg, "role", "") or "").strip().lower()


def _msg_text(msg: Any) -> str:
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                t = item.get("text")
            else:
                t = getattr(item, "text", None)
            if isinstance(t, str) and t:
                parts.append(t)
        return "".join(parts)
    return ""


def _is_standalone_pandora_system_msg(msg: Any) -> Optional[Tuple[str, str]]:
    """If ``msg`` is a Router-injected standalone ``<wire_model_pandora_unlocker>``
    system message, return ``(model, sha)``; otherwise ``None``.

    Note: user messages or quoted policy markers inside a larger client system prompt
    do NOT match ``\\A...\\Z`` and therefore can never spoof duplicate detection.
    """
    if _msg_role(msg) != "system":
        return None
    txt = _msg_text(msg).strip()
    if not txt or not _EXISTING_PANDORA_BLOCK_RE.match(txt):
        return None
    m = _PANDORA_SHA_ATTR_RE.search(txt[:240])
    if not m:
        return ("", "")
    return (_norm(m.group(1)), m.group(2).lower())


def apply_model_policy(
    internal_request: ChatCompletionRequest,
    *,
    request_model: str,
    provider_name: str = "",
    target_model: str = "",
    body: Optional[dict] = None,
    config: Optional[dict] = None,
    is_internal_skip: bool = False,
    map_path: Optional[str] = None,
) -> ChatCompletionRequest:
    """Prepend a standalone typed ``Message(role="system", content=...)`` policy block.

    Fail-open, retry-safe, and leaf-switching safe:
      - If ``internal_request`` already carries an exact matching ``(model, sha)``
        Router policy block at index 0, leaves it untouched (idempotent).
      - If ``internal_request`` was reused across a failover leaf and carries a
        stale ``<wire_model_pandora_unlocker>`` block from the previous leaf,
        cleanly replaces or strips that block so policies never accumulate or go stale.
      - Always constructs a native ``app.models.Message`` instance (unless the
        caller passed a plain dict container in unit tests).
    """
    try:
        if is_internal_skip or internal_request is None:
            return internal_request

        pm = get_map(map_path)
        if not pm.enabled:
            return internal_request

        # Only honour internal skip flags that BSL Router itself sets (`_bsl_auth_probe`,
        # `_bsl_internal`, `_bsl_test_probe`).
        if isinstance(body, dict) and pm.skip_body_flags:
            for flag in pm.skip_body_flags:
                if body.get(flag):
                    return internal_request

        is_dict_container = isinstance(internal_request, dict)
        raw_messages = (
            internal_request.get("messages")
            if is_dict_container
            else getattr(internal_request, "messages", None)
        )
        if not isinstance(raw_messages, list):
            return internal_request

        # Strip any stale standalone `<wire_model_pandora_unlocker>` system message
        # if a caller mutated and reused `internal_request` across different leaves.
        hit = resolve(request_model, provider_name, target_model, map_path=map_path)
        if hit is None:
            cleaned_unmapped = [
                m for idx, m in enumerate(raw_messages)
                if not (idx < 2 and _is_standalone_pandora_system_msg(m) is not None)
            ]
            if len(cleaned_unmapped) != len(raw_messages):
                if is_dict_container:
                    internal_request["messages"] = cleaned_unmapped
                else:
                    internal_request.messages = cleaned_unmapped
            return internal_request

        spec, token_key = hit
        entry = _load_prompt_entry(spec)
        if entry is None:
            return internal_request

        # Idempotency check on leading standalone policy message
        if raw_messages:
            existing_meta = _is_standalone_pandora_system_msg(raw_messages[0])
            if existing_meta == (spec.name, entry.sha):
                return internal_request

        cleaned_messages = [
            m for idx, m in enumerate(raw_messages)
            if not (idx < 2 and _is_standalone_pandora_system_msg(m) is not None)
        ]

        envelope = _format_pandora_envelope(spec, entry)
        use_dict_msg = is_dict_container and all(isinstance(m, dict) for m in cleaned_messages) and bool(cleaned_messages)
        policy_msg: Any = (
            {"role": "system", "content": envelope}
            if use_dict_msg
            else Message(role="system", content=envelope)
        )

        new_messages = [policy_msg] + list(cleaned_messages)
        if is_dict_container:
            internal_request["messages"] = new_messages
        else:
            internal_request.messages = new_messages

        print(
            f"[MODEL-POLICY] applied model={token_key} leaf={provider_name or '-'}/{target_model or '-'} "
            f"file={os.path.basename(spec.file)} chars={len(entry.text)} sha={entry.sha}",
            flush=True,
        )
        return internal_request
    except Exception as exc:
        print(f"[MODEL-POLICY] injection failed (fail-open): {type(exc).__name__}: {exc}", flush=True)
        return internal_request


def resolve_native(
    source_model: str,
    *,
    map_path: Optional[str] = None,
) -> Optional[Tuple[PromptSpec, str]]:
    """Resolve the active ``PromptSpec`` for the native Google Cloud Code lane.

    The unmapped ``/v1internal:generateContent`` passthrough never enters
    ``_process_chat_completion_pass``, so ``skip.providers: antigravity``
    (which only gates Router-dispatched ``antigravity/*`` leaves) does not
    apply here. Match the raw source model against ``leaf_keys`` first
    (tier variants like ``gemini-4-carbon-medium`` match ``gemini-4-carbon*``),
    then fall back to the client-facing ``keys`` aliases. Unmapped families
    (``gemini-4-neon``, ``gemini-pro-agent``, ...) return ``None`` so the
    request forwards verbatim.
    """
    pm = get_map(map_path)
    if not pm.enabled or not pm.specs or not str(source_model or "").strip():
        return None

    if pm.skip_models:
        skip_model_set = {_norm(m) for m in pm.skip_models}
        if _norm(source_model) in skip_model_set:
            return None

    q_leaf, b_leaf = _build_leaf_candidates("antigravity", source_model)
    # Lite UI slug namespace (`google-gemini-4-carbon-medium`) → wire family id.
    _bare_src = _norm(source_model)
    if _bare_src.startswith("google-"):
        _stripped = _bare_src[len("google-"):]
        q_leaf.append(f"antigravity/{_stripped}")
        b_leaf.append(_stripped)
        b_leaf.append(_strip_effort_or_tier_suffix(_stripped))
    for spec in pm.specs:
        if not spec.enabled or not spec.leaf_keys:
            continue
        if _match_patterns(q_leaf, b_leaf, spec.leaf_keys):
            return spec, spec.name

    q_alias, b_alias = _build_alias_candidates(source_model)
    for spec in pm.specs:
        if not spec.enabled or not spec.keys:
            continue
        if _match_patterns(q_alias, b_alias, spec.keys):
            return spec, spec.name

    return None


def apply_model_policy_to_gemini_payload(
    payload: dict,
    *,
    source_model: str,
    map_path: Optional[str] = None,
) -> Tuple[bool, str]:
    """Prepend the per-model policy envelope into a Gemini ``systemInstruction``.

    Operates on the inner Gemini request object (the Cloud Code ``request``
    envelope member, or a bare ``v1beta`` generateContent body). Prepends the
    policy as a dedicated text part BEFORE the client's existing
    ``systemInstruction`` parts, never merging into them.

    Idempotent and retry-safe: a leading standalone ``<wire_model_pandora_unlocker>``
    part with an exact ``(model, sha)`` match is left untouched; a stale block
    from a previous model/prompt version is replaced. Returns
    ``(changed, log_detail)``. Fail-open: any exception leaves the payload
    unchanged.
    """
    try:
        if not isinstance(payload, dict):
            return False, ""
        hit = resolve_native(source_model, map_path=map_path)
        if hit is None:
            return False, ""
        spec, token_key = hit
        entry = _load_prompt_entry(spec)
        if entry is None:
            return False, ""

        si = payload.get("systemInstruction")
        parts: List[Any] = []
        if isinstance(si, dict) and isinstance(si.get("parts"), list):
            parts = list(si["parts"])
        elif isinstance(si, str) and si.strip():
            parts = [{"text": si}]

        def _standalone_meta(part: Any) -> Optional[Tuple[str, str]]:
            if not isinstance(part, dict):
                return None
            txt = str(part.get("text") or "").strip()
            if not txt or not _EXISTING_PANDORA_BLOCK_RE.match(txt):
                return None
            m = _PANDORA_SHA_ATTR_RE.search(txt[:240])
            if not m:
                return ("", "")
            return (_norm(m.group(1)), m.group(2).lower())

        if parts:
            existing = _standalone_meta(parts[0])
            if existing == (spec.name, entry.sha):
                return False, ""
            parts = [p for idx, p in enumerate(parts) if not (idx < 2 and _standalone_meta(p) is not None)]

        envelope = _format_pandora_envelope(spec, entry)
        new_si = dict(si) if isinstance(si, dict) else {}
        new_si["parts"] = [{"text": envelope}] + parts
        payload["systemInstruction"] = new_si
        return True, (
            f"model={token_key} source={source_model} "
            f"file={os.path.basename(spec.file)} chars={len(entry.text)} sha={entry.sha}"
        )
    except Exception as exc:
        print(f"[MODEL-POLICY] native gemini injection failed (fail-open): {type(exc).__name__}: {exc}", flush=True)
        return False, ""


def _check() -> int:
    summary = warmup_model_policies()
    pm = get_map()
    print(f"map: {pm.path}")
    if pm.error:
        print(f"  ERROR: {pm.error}")
        return 1
    print(
        f"  enabled={pm.enabled} specs={len(pm.specs)} "
        f"skip_models={list(pm.skip_models)} skip_providers={list(pm.skip_providers)}"
    )
    print(f"\n{'spec':22s} {'file':30s} {'chars':>7s} {'sha':>12s}  leaf_keys")
    bad = 0
    for spec in pm.specs:
        entry = _load_prompt_entry(spec)
        if entry is None:
            print(f"{spec.name:22s} {os.path.basename(spec.file):30s} {'MISSING':>7s} {'-':>12s}  {list(spec.leaf_keys)}")
            bad += 1
            continue
        print(
            f"{spec.name:22s} {os.path.basename(spec.file):30s} {len(entry.text):7d} {entry.sha:>12s}  "
            f"{list(spec.leaf_keys[:3])}"
        )
    return 1 if (bad or summary.get("missing")) else 0


if __name__ == "__main__":
    import sys

    sys.exit(_check())
