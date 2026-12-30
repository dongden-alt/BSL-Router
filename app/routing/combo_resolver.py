"""Combo/chain resolver - extracted from main.py _process_chat_completion.

Handles:
- Legacy alias -> combo redirect (Step -1)
- Combo chain resolution with nested expansion (Step 0)
- Combo fallback retry override (RC5/C2/C3/C5 constraints)
- Alias lookup (Step 1)
- Provider scan for bare model IDs (Step 2)
- Not-found error construction (Step 3)
- Combo chain segment resolution for logging

Design constraints preserved from original code:
- RC5: skip now-banned leaves during retry advance
- C2: use chain SNAPSHOT from _retry_state, NOT rebuilt chain
- C3: write back advanced idx to _retry_state
- C5: exhausted chain -> 502
- Round-robin mutates the passed-in round_robin_state dict in place
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from fastapi.responses import JSONResponse


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ComboResolution:
    """Result of combo resolution (Step 0)."""
    matched: bool = False
    target_model: Optional[str] = None
    provider_name: Optional[str] = None
    thinking_override: Optional[str] = None
    active_chain: Optional[list[tuple[str, str, Optional[str]]]] = None
    strategy: str = "fallback"


@dataclass
class RetryAdvance:
    """Result of combo fallback retry override."""
    exhausted: bool = False
    target_model: Optional[str] = None
    provider_name: Optional[str] = None
    thinking_override: Optional[str] = None
    active_chain: Optional[list[tuple[str, str, Optional[str]]]] = None
    idx: int = 0


# ---------------------------------------------------------------------------
# Shared recursive alias resolver (depth-bounded + cycle-safe)
# ---------------------------------------------------------------------------

ALIAS_MAX_DEPTH = 8


def _resolve_alias_chain(
    model: str,
    provider_name: Optional[str],
    config: dict,
    initial_thinking: Optional[str] = None,
    max_depth: int = ALIAS_MAX_DEPTH,
) -> tuple[str, Optional[str], Optional[str], bool]:
    """Recursively resolve `model` through `config['aliases']`.

    Stops when:
      - `provider_name` becomes concrete (and not `"__combo__"`),
      - `current_model` matches a configured combo alias,
      - `current_model` is not in `aliases`,
      - a cycle is detected via `visited`, or
      - `max_depth` hops are reached.

    Returns `(resolved_model, resolved_provider, effective_thinking, matched_any)`.
    """
    if provider_name or not isinstance(model, str) or not model:
        return model, provider_name, initial_thinking, False

    aliases = config.get("aliases") if isinstance(config, dict) else None
    if not isinstance(aliases, dict) or model not in aliases:
        return model, provider_name, initial_thinking, False

    combo_ids = {
        c.get("alias")
        for c in (config.get("combos") or [])
        if isinstance(c, dict) and c.get("alias")
    }
    providers = config.get("providers") if isinstance(config, dict) else {}
    if not isinstance(providers, dict):
        providers = {}

    curr_model = model
    curr_provider: Optional[str] = None
    eff_thinking = initial_thinking
    visited: set[str] = set()
    matched_any = False

    for _ in range(max_depth):
        if curr_model in visited or curr_model not in aliases:
            break
        alias_cfg = aliases.get(curr_model)
        if not isinstance(alias_cfg, dict):
            break
        visited.add(curr_model)
        matched_any = True

        next_model = alias_cfg.get("model") or curr_model
        next_provider = alias_cfg.get("provider")
        alias_thinking = alias_cfg.get("thinking")
        if eff_thinking is None and alias_thinking is not None:
            eff_thinking = alias_thinking

        if not next_provider and isinstance(next_model, str) and "/" in next_model:
            maybe_prov, maybe_mod = next_model.split("/", 1)
            if maybe_prov in providers:
                next_provider = maybe_prov
                next_model = maybe_mod

        curr_model = next_model
        if next_provider == "__combo__":
            if curr_model in combo_ids:
                curr_provider = "__combo__"
                break
            curr_provider = None
        elif next_provider:
            curr_provider = next_provider
            break
        else:
            curr_provider = None
            if curr_model in combo_ids:
                break

    return curr_model, curr_provider, eff_thinking, matched_any


# ---------------------------------------------------------------------------
# Step -1: Legacy alias -> combo redirect
# ---------------------------------------------------------------------------

def resolve_combo_alias_redirect(
    model: str,
    provider_name: Optional[str],
    config: dict,
) -> tuple[str, bool]:
    """Check if a legacy alias (including multi-hop alias chains) targets a Combo alias.

    UI selectors store Combo selections as provider=\"__combo__\" so exact MITM
    model keys (for example gemini-default) can route to configured fallback
    chains like coder-2 / GPT-5.5 / Opus-VA-Thinking.

    Returns (possibly_redirected_model, redirected: bool).
    """
    if not provider_name and isinstance(model, str):
        resolved_model, resolved_prov, _thinking, matched = _resolve_alias_chain(
            model, provider_name, config
        )
        if matched:
            combo_ids = {
                c.get("alias")
                for c in config.get("combos", [])
                if isinstance(c, dict) and c.get("alias")
            }
            if resolved_model in combo_ids and (not resolved_prov or resolved_prov == "__combo__"):
                return resolved_model, True
    return model, False


# ---------------------------------------------------------------------------
# Chain retry expansion (429 continuous-fallback support)
# ---------------------------------------------------------------------------
# The 24 fallback sites in main.py all gate recursion on
# `_next_idx < len(active_chain)`, so a chain whose every entry fails (e.g. all
# 429 "rate_limited_by_admin") terminates after ONE pass. Rather than rewrite 24
# guards, the chain itself is repeated into N passes: index 0..L-1 is pass 1,
# L..2L-1 is pass 2, and so on. Every existing guard, the banned-leaf skip, the
# monotonic-idx invariant (C2/C3) and the exhaustion terminal keep working
# unchanged, and `tried_conns` naturally advances to the next API key each time
# the same leaf comes back around.

CHAIN_MIN_PASSES = 2       # combos always get at least one full retry pass
CHAIN_MAX_PASSES = 6       # ceiling regardless of key count
CHAIN_MAX_ATTEMPTS = 24    # hard ceiling on total upstream attempts per request
# Request-wide wall-clock ceiling for the whole retry loop. CHAIN_TOTAL_BUDGET in
# main.py resets per combo entry (BUG K), so it cannot bound a repeated chain: a
# pathological chain where every leaf dies on a 90s header wait would otherwise
# hold the client for passes x entries x 90s. This is the only true per-request
# clock in the fallback path.
CHAIN_WALL_BUDGET = 240.0
# Per-entry time share used to size the wall budget for chains of slow-failing
# leaves. Sized above Cloudflare's origin-timeout cap (~100s idle / 524 at
# ~125s): the reported Opus-Tabitoken case burned 125s per leaf and hit the
# flat 240s budget mid-chain, stranding later entries with no time to run.
CHAIN_WALL_PER_ENTRY_S = 130.0


def wall_budget_for_chain(entries: int, floor: float = CHAIN_WALL_BUDGET, per_entry: float = CHAIN_WALL_PER_ENTRY_S) -> float:
    """Chain-sized wall budget: every expanded entry gets one full slow-leaf burn.

    floor=240s covers fast-failure chains (all-429, ~1s per attempt). Longer
    chains get len(chain) x per_entry so a 4-entry chain of ~125s Cloudflare
    524s can run every entry (the 2026-08-24 'force stop instead of retry'
    report: 240s budget tripped after entry 2 of 4).
    """
    if entries <= 0:
        return floor
    return max(floor, entries * per_entry)


def count_eligible_keys(config: dict, provider: str, model: str) -> int:
    """Count connections a given provider/model may actually use.

    Mirrors the authorization rule in model_resolver._pick_connection: when the
    model entry carries `connection_indexes`, only those indices are eligible.
    Used to size retry passes so a provider with 3 keys gets 3 chances.
    """
    try:
        prov = (config.get("providers") or {}).get(provider) or {}
        conns = prov.get("connections") or []
        enabled = [i for i, c in enumerate(conns) if isinstance(c, dict) and c.get("enabled", True)]
        if not enabled:
            return 0
        for m in prov.get("models") or []:
            if m.get("id") == model or m.get("name") == model:
                idxs = m.get("connection_indexes")
                if isinstance(idxs, list) and idxs:
                    return len([i for i in idxs if i in enabled])
                break
        return len(enabled)
    except Exception:
        return 1


def expand_chain_for_retries(
    chain: list,
    config: dict,
    min_passes: int = CHAIN_MIN_PASSES,
    max_attempts: int = CHAIN_MAX_ATTEMPTS,
) -> tuple[list, int]:
    """Repeat `chain` so the existing fallback guards cycle through it.

    Passes are sized by the WIDEST key pool in the chain, so a leaf backed by 4
    API keys gets 4 opportunities (one per key, via `tried_conns`). The result is
    clamped to `max_attempts` total entries and CHAIN_MAX_PASSES.

    Returns (expanded_chain, passes). passes == 1 means "unchanged".
    """
    if not chain:
        return chain, 1
    base_len = len(chain)
    try:
        widest = max(
            (count_eligible_keys(config, p, m) for m, p, _t in chain),
            default=1,
        )
    except Exception:
        widest = 1
    passes = max(min_passes, widest)
    # The attempt ceiling sizes passes ABOVE the guaranteed minimum; it must never
    # drag them BELOW it. Naively clamping by `max_attempts // base_len` silently
    # disabled the whole feature for long chains: coder-2 has 37 entries, so
    # 24 // 37 == 0 and the combo got no retry pass at all — exactly the reported
    # bug. For chains longer than the ceiling, CHAIN_WALL_BUDGET is the effective
    # bound (each failing leaf here is a fast 429, not a slow timeout).
    _ceiling_passes = max(min_passes, max_attempts // base_len)
    passes = min(passes, CHAIN_MAX_PASSES, _ceiling_passes)
    if passes <= 1:
        return chain, 1
    return list(chain) * passes, passes


# ---------------------------------------------------------------------------
# Step 0: Combo chain resolution
# ---------------------------------------------------------------------------

def _parse_chain_entry(
    chain_entry: Any,
    config: dict,
) -> tuple[str, str, Optional[str], Optional[str]]:
    """Parse a single chain entry into (model, target, provider, thinking).

    Supports three formats:
    1. dict: {"provider": "...", "model": "...", "thinking": "..."}
    2. "provider/model" string
    3. Bare model ID string
    """
    chain_model = chain_entry
    cm_target = chain_entry
    cm_provider = None
    cm_thinking = None

    if isinstance(chain_entry, dict):
        cm_provider = chain_entry.get("provider")
        cm_target = chain_entry.get("model") or chain_entry.get("id")
        cm_thinking = chain_entry.get("thinking")
        chain_model = cm_target
    elif isinstance(chain_entry, str) and "/" in chain_entry:
        maybe_provider, maybe_model = chain_entry.split("/", 1)
        if maybe_provider in config.get("providers", {}):
            cm_provider = maybe_provider
            cm_target = maybe_model
            chain_model = maybe_model

    # Legacy alias support (recursive, cycle-safe): combo aliases stay bare by design.
    if not cm_provider and isinstance(chain_model, str) and chain_model in config.get("aliases", {}):
        resolved_target, resolved_provider, resolved_thinking, matched = _resolve_alias_chain(
            chain_model, None, config, initial_thinking=cm_thinking
        )
        if matched:
            cm_target = resolved_target
            cm_provider = None if resolved_provider == "__combo__" else resolved_provider
            cm_thinking = resolved_thinking
            if not cm_provider:
                chain_model = resolved_target

    return chain_model, cm_target, cm_provider, cm_thinking


def _validate_provider_model(
    config: dict,
    provider: str,
    model_id: str,
) -> bool:
    """Check that a provider has the given model enabled with active connections."""
    # Guard: providers / provider entry / models / connections may hold a
    # malformed shape (bare string, None, non-dict entries). Treat anything
    # unusable as "no match" instead of raising AttributeError mid-resolution.
    providers = config.get("providers", {}) or {}
    prov_data = providers.get(provider, {}) if isinstance(providers, dict) else {}
    if not isinstance(prov_data, dict):
        return False
    models = prov_data.get("models", []) or []
    matching_model = next(
        (
            m
            for m in (models if isinstance(models, list) else [])
            if isinstance(m, dict) and m.get("id") == model_id and m.get("enabled", True)
        ),
        None,
    )
    conns = prov_data.get("connections", []) or []
    active_c = [
        c
        for c in (conns if isinstance(conns, list) else [])
        if isinstance(c, dict) and c.get("enabled", True)
    ]
    return bool(matching_model and active_c)


def _expand_nested_combo(
    nested_entry: Any,
    config: dict,
    parent_thinking: Optional[str],
    _depth: int = 0,
    _visited: Optional[set[str]] = None,
) -> list[tuple[str, str, Optional[str]]]:
    """Expand a nested combo's chain entries recursively into concrete (model, provider, thinking) tuples."""
    if _depth > 5:
        return []
    visited = set(_visited or ())
    results: list[tuple[str, str, Optional[str]]] = []
    chain_model, cm_target, cm_provider, cm_thinking = _parse_chain_entry(nested_entry, config)
    effective_thinking = parent_thinking or cm_thinking

    if not cm_provider and isinstance(chain_model, str) and chain_model not in visited:
        sub_combo = next(
            (c for c in config.get("combos", []) if isinstance(c, dict) and c.get("alias") == chain_model),
            None,
        )
        if sub_combo:
            next_visited = visited | {chain_model}
            for sub_entry in sub_combo.get("chain", []):
                results.extend(
                    _expand_nested_combo(
                        sub_entry,
                        config,
                        effective_thinking,
                        _depth=_depth + 1,
                        _visited=next_visited,
                    )
                )
            return results

    if cm_provider:
        if _validate_provider_model(config, cm_provider, cm_target):
            results.append((cm_target, cm_provider, effective_thinking))
        return results

    # Guard: providers / provider entry / models / connections may hold
    # malformed shapes (None, bare string, non-dict rows). Skip unusable rows.
    _providers = config.get("providers", {}) or {}
    for prov_id, prov_data in (_providers.items() if isinstance(_providers, dict) else []):
        if not isinstance(prov_data, dict):
            continue
        _models = prov_data.get("models", []) or []
        for m in (_models if isinstance(_models, list) else []):
            if not isinstance(m, dict):
                continue
            if m.get("id") == chain_model and m.get("enabled", True):
                _conns = prov_data.get("connections", []) or []
                active_c = [
                    c for c in (_conns if isinstance(_conns, list) else [])
                    if isinstance(c, dict) and c.get("enabled", True)
                ]
                if active_c:
                    cm_provider = prov_id
                    break
        if cm_provider:
            break
    if cm_provider:
        results.append((cm_target, cm_provider, effective_thinking))

    return results


def _resolve_configured_combo_pairs(combo_alias: str, config: dict) -> Optional[set[tuple[str, str]]]:
    """Return the set of live configured (model, provider) pairs for a combo alias, or None if not a combo.

    Unlike resolve_combo(), this does NOT apply error_prevention ban pre-filtering
    so that a leaf temporarily banned on connection #0 (while connection #1 is still
    untried) is not mistaken for a leaf that the user removed from the combo config.
    """
    if not combo_alias or not isinstance(config, dict):
        return None
    combo = next(
        (c for c in config.get("combos", []) if isinstance(c, dict) and c.get("alias") == combo_alias),
        None,
    )
    if not combo:
        return None
    pairs: set[tuple[str, str]] = set()
    for entry in combo.get("chain", []):
        for cm_target, cm_provider, _ in _expand_nested_combo(
            entry, config, None, _depth=0, _visited={combo_alias}
        ):
            pairs.add((cm_target, cm_provider))
    return pairs if pairs else None


def resolve_combo(
    model: str,
    provider_name: Optional[str],
    config: dict,
    round_robin_state: dict,
) -> ComboResolution:
    """Resolve a combo alias to its active chain and select the primary entry.

    Returns ComboResolution with matched=True if model is a combo alias.
    """
    if provider_name:
        return ComboResolution(matched=False)

    combo_thinking_override = None
    active_chain = None

    for combo in config.get("combos", []):
        if combo.get("alias") != model:
            continue

        strategy = combo.get("strategy", "fallback")
        chain = combo.get("chain", [])

        active_chain = []
        _dropped_entries = []
        for chain_entry in chain:
            chain_model, cm_target, cm_provider, cm_thinking = _parse_chain_entry(chain_entry, config)

            # Nested combo resolution: a bare chain entry may reference another combo alias.
            if not cm_provider:
                nested_combo = next(
                    (c for c in config.get("combos", []) if c.get("alias") == chain_model),
                    None,
                )
                if nested_combo:
                    # Expand nested combo chain entries recursively into this chain.
                    for nested_entry in nested_combo.get("chain", []):
                        active_chain.extend(
                            _expand_nested_combo(
                                nested_entry,
                                config,
                                cm_thinking,
                                _depth=1,
                                _visited={model, chain_model},
                            )
                        )
                    continue

            if cm_provider:
                if _validate_provider_model(config, cm_provider, cm_target):
                    active_chain.append((cm_target, cm_provider, cm_thinking))
                else:
                    _dropped_entries.append(
                        f"{cm_provider}/{cm_target} (model missing/disabled or no active connection)"
                    )
                continue

            # Backward compatibility for old bare model IDs.
            # Guard: tolerate malformed providers/models/connections shapes.
            _providers = config.get("providers", {}) or {}
            for prov_id, prov_data in (_providers.items() if isinstance(_providers, dict) else []):
                if not isinstance(prov_data, dict):
                    continue
                _models = prov_data.get("models", []) or []
                for m in (_models if isinstance(_models, list) else []):
                    if not isinstance(m, dict):
                        continue
                    if m.get("id") == chain_model and m.get("enabled", True):
                        _conns = prov_data.get("connections", []) or []
                        active_c = [
                            c for c in (_conns if isinstance(_conns, list) else [])
                            if isinstance(c, dict) and c.get("enabled", True)
                        ]
                        if active_c:
                            cm_provider = prov_id
                            break
                if cm_provider:
                    break
            if cm_provider:
                active_chain.append((cm_target, cm_provider, cm_thinking))
            else:
                _dropped_entries.append(f"{chain_model} (no enabled provider/model match)")

        if _dropped_entries:
            print(
                f"[Combo] {model}: dropped {len(_dropped_entries)} invalid chain entr"
                f"{'y' if len(_dropped_entries) == 1 else 'ies'} at resolution -> "
                + "; ".join(_dropped_entries),
                flush=True,
            )

        if not active_chain:
            return ComboResolution(
                matched=True,
                target_model=None,
                provider_name=None,
            )

        # Pre-filter: remove chain entries currently under an Auto Error Prevention ban.
        try:
            import app.error_prevention as _ep_filter
            filtered_chain = []
            _banned_drops = []
            for cm_t, cm_p, cm_th in active_chain:
                banned, _, _ = _ep_filter.check_ban(config, cm_p, cm_t)
                if not banned:
                    filtered_chain.append((cm_t, cm_p, cm_th))
                else:
                    _banned_drops.append(f"{cm_p}/{cm_t}")
            if filtered_chain:
                active_chain = filtered_chain
            # If all banned, keep original list so downstream ban check surfaces 503.
            if _banned_drops:
                print(
                    f"[Combo] {model}: ban pre-filter dropped {len(_banned_drops)} entr"
                    f"{'y' if len(_banned_drops) == 1 else 'ies'} -> " + "; ".join(_banned_drops),
                    flush=True,
                )
        except Exception as _epf_err:
            print(f"[Combo] ban pre-filter failed (non-blocking): {_epf_err}")

        # Pre-filter 2: skip leaves whose EVERY eligible connection is currently
        # OPEN in CircuitBreaker (e.g. HTTP 530 Cloudflare Tunnel down or 1-key
        # rate-limited provider), as long as at least one healthy leaf remains.
        # If every leaf in the combo is OPEN, preserve active_chain so
        # deadlock-avoidance (least-recently-failed) still runs.
        try:
            from app.circuit_breaker import get_breaker as _get_cb
            _cb = _get_cb()
            if _cb is not None and _cb.enabled and len(active_chain) > 1:
                _cb_filtered = []
                _cb_drops = []
                for cm_t, cm_p, cm_th in active_chain:
                    _all_open, _rem_s = _cb.are_all_eligible_connections_open(config, cm_p, cm_t)
                    if not _all_open:
                        _cb_filtered.append((cm_t, cm_p, cm_th))
                    else:
                        _rem_lbl = f" ({_rem_s:.0f}s left)" if isinstance(_rem_s, (int, float)) else ""
                        _cb_drops.append(f"{cm_p}/{cm_t}{_rem_lbl}")
                if _cb_filtered:
                    active_chain = _cb_filtered
                    if _cb_drops:
                        print(
                            f"[Combo] {model}: circuit-breaker pre-filter skipped {len(_cb_drops)} "
                            f"open leaf{'ves' if len(_cb_drops) != 1 else ''} -> " + "; ".join(_cb_drops),
                            flush=True,
                        )
        except Exception as _cbf_err:
            print(f"[Combo] circuit-breaker pre-filter failed (non-blocking): {_cbf_err}")
        # FEL v7.0 invariant: never demote or filter out a primary leaf due to a
        # prior classifier refusal (refusals recover on the SAME model).

        if strategy == "round_robin":
            idx = round_robin_state.get(model, 0) % len(active_chain)
            cm_target, cm_provider, combo_thinking_override = active_chain[idx]
            round_robin_state[model] = idx + 1
            target_model = cm_target
            provider_name = cm_provider
            _rr_chain_len = len(active_chain)
            # Round-robin is a selection strategy, not a fallback chain.
            # Disable downstream retry traversal to preserve RR semantics.
            active_chain = None
            print(f"[Combo] {model} > {cm_provider}/{cm_target} [rr-idx {idx}/{_rr_chain_len}, round_robin]", flush=True)
        else:
            # Fallback strategy: try the first model; on upstream failure the
            # downstream fallback loop advances to the next chain entry.
            cm_target, cm_provider, combo_thinking_override = active_chain[0]
            target_model = cm_target
            provider_name = cm_provider
            print(f"[Combo] {model} > {cm_provider}/{cm_target} [1/{len(active_chain)}, fallback-primary]", flush=True)

        return ComboResolution(
            matched=True,
            target_model=target_model,
            provider_name=provider_name,
            thinking_override=combo_thinking_override,
            active_chain=active_chain,
            strategy=strategy,
        )

    return ComboResolution(matched=False)


# ---------------------------------------------------------------------------
# Combo Fallback Retry Override (RC5 + C2 + C3 + C5)
# ---------------------------------------------------------------------------

def advance_combo_retry(
    _retry_state: dict,
    config: dict,
    combo_alias: str = "",
    wall_start: Optional[float] = None,
    wall_budget: Optional[float] = None,
) -> RetryAdvance:
    """Advance past failed/banned combo chain entries on recursive retry.

    Preserves:
    - RC5: skip now-banned leaves
    - C2: use chain SNAPSHOT from _retry_state, NOT rebuilt chain
    - C3: write back advanced idx to _retry_state
    - C5: exhausted chain -> caller returns 502
    - C7 (2026-08-22): request-wide wall-clock stop. `wall_start` is a
      time.monotonic() stamp taken when the chain was first expanded for
      continuous fallback. Once `wall_budget` seconds have elapsed the chain is
      reported exhausted even if entries remain, because main.py's
      CHAIN_TOTAL_BUDGET resets per entry and therefore cannot bound a repeated
      chain. Omitting `wall_start` disables the check (backward compatible).
      Budget is chain-sized via wall_budget_for_chain (2026-08-24) so slow
      Cloudflare-524 leaves cannot strand later entries.

    combo_alias: optional alias name prefixed onto the "skipping banned
    leaf" log line for parity with the pre-refactor format (default ""
    keeps backward compat).

    NOTE: this function deliberately does NOT print the selected
    "[Combo] ... fallback-retry" line. The caller in main.py owns that
    print (it has the richer local context). Printing it here too emitted
    the SAME line twice per retry, which reads in the logs as two
    attempts against one leaf — the exact confusion the C2/C3 constraints
    exist to prevent.
    """
    stable_chain = _retry_state["chain"]
    idx = _retry_state["idx"]

    # C7: request-wide wall-clock stop.
    # An EXPLICIT wall_budget (tests / future callers) always wins. The default
    # (None) resolves to the chain-sized budget via wall_budget_for_chain so
    # slow Cloudflare-524 leaves (~125s each) cannot strand later entries the
    # way the old flat 240s did (2026-08-24 force-stop report).
    if wall_start is not None:
        import time as _t
        _resolved_budget = (
            wall_budget if wall_budget is not None
            else wall_budget_for_chain(len(stable_chain))
        )
        _elapsed = _t.monotonic() - wall_start
        if _elapsed >= _resolved_budget:
            print(
                f"[Combo] {combo_alias} > wall-clock budget exhausted after "
                f"{_elapsed:.1f}s (limit {_resolved_budget:.0f}s, chain-sized) at idx={idx}/"
                f"{len(stable_chain)}; stopping retries",
                flush=True,
            )
            return RetryAdvance(exhausted=True, active_chain=stable_chain)

    import app.error_prevention as _ep
    try:
        from app.circuit_breaker import get_breaker as _get_cb_retry
        _cb_retry = _get_cb_retry()
    except Exception:
        _cb_retry = None
    _live_allowed = _resolve_configured_combo_pairs(combo_alias, config)
    while idx < len(stable_chain):
        cand_model, cand_provider, _cand_think = stable_chain[idx]
        if _live_allowed is not None and (cand_model, cand_provider) not in _live_allowed:
            print(
                f"[Combo] {combo_alias} > skipping removed leaf {cand_provider}/{cand_model} [{idx+1}/{len(stable_chain)}]",
                flush=True,
            )
            idx += 1
            continue
        banned, _, _ = _ep.check_ban(config, cand_provider, cand_model)
        # FEL v7.0 invariant: never skip a leaf in advance_combo_retry due to a
        # refusal bench; classifier refusals recover on the SAME model.
        if not banned:
            if _cb_retry is not None and _cb_retry.enabled and idx + 1 < len(stable_chain):
                try:
                    _cand_open, _cand_rem = _cb_retry.are_all_eligible_connections_open(
                        config, cand_provider, cand_model
                    )
                    if _cand_open:
                        _later_healthy = any(
                            not _ep.check_ban(config, _lp, _lm)[0]
                            and not _cb_retry.are_all_eligible_connections_open(config, _lp, _lm)[0]
                            for _lm, _lp, _ in stable_chain[idx + 1:]
                        )
                        if _later_healthy:
                            _rem_tag = f" ({_cand_rem:.0f}s left)" if isinstance(_cand_rem, (int, float)) else ""
                            print(
                                f"[Combo] {combo_alias} > skipping circuit-open leaf "
                                f"{cand_provider}/{cand_model}{_rem_tag} [{idx+1}/{len(stable_chain)}]",
                                flush=True,
                            )
                            idx += 1
                            continue
                except Exception:
                    pass
            break
        # KEY FAILOVER FIX (2026-08-27): the leaf-level ban is keyed
        # provider+model, but the failure that triggered it usually describes
        # ONE key. When THIS request has already dialed keys on the leaf and
        # eligible sibling keys remain, do NOT skip it - the recursive frame
        # rotates to the next key via resolve_active_connection(
        # exclude_indexes=tried). Skipping here defeated multi-key failover
        # entirely (the "only the first key is ever used" regression). Leaves
        # banned by OTHER requests keep the historical skip.
        try:
            _tc_map = _retry_state.get("tried_conns") or {}
            _tried = _tc_map.get(f"{cand_provider}/{cand_model}") or _tc_map.get(cand_provider) or ()
            if _tried:
                from app.utils.model_resolver import untried_connection_count as _untried
                if _untried(config, cand_provider, cand_model, set(_tried)) > 0:
                    break
        except Exception:
            pass  # fail-open to the historical skip behaviour
        print(f"[Combo] {combo_alias} > skipping banned leaf {cand_provider}/{cand_model} [{idx+1}/{len(stable_chain)}]", flush=True)
        idx += 1

    if idx >= len(stable_chain):
        # C5: exhausted-chain -> caller returns 502
        return RetryAdvance(exhausted=True, active_chain=stable_chain)

    _retry_state["idx"] = idx  # C3: write back advanced idx
    target_model, provider_name, thinking_override = stable_chain[idx]

    return RetryAdvance(
        exhausted=False,
        target_model=target_model,
        provider_name=provider_name,
        thinking_override=thinking_override,
        active_chain=stable_chain,
        idx=idx,
    )


# ---------------------------------------------------------------------------
# Step 1: Alias lookup
# ---------------------------------------------------------------------------

def resolve_alias(
    model: str,
    provider_name: Optional[str],
    config: dict,
) -> tuple[Optional[str], Optional[str]]:
    """Look up model in config aliases (recursively, cycle-safe). Returns (target_model, provider_name)."""
    if not provider_name and isinstance(model, str) and model in config.get("aliases", {}):
        target_model, resolved_provider, _thinking, matched = _resolve_alias_chain(
            model, provider_name, config
        )
        if matched:
            if resolved_provider == "__combo__":
                resolved_provider = None
            return target_model, resolved_provider
    return None, provider_name


# ---------------------------------------------------------------------------
# Step 2: Provider scan for bare model IDs
# ---------------------------------------------------------------------------

def find_provider_for_model(model: str, config: dict) -> Optional[str]:
    """Scan all providers' model lists for a match. Returns provider_id or None.

    A bare `providers:` or `models:` key in YAML parses to None, not to an empty
    container, so `.get(key, default)` still yields None. Every hop is therefore
    type-checked: a hand-edited config must resolve to "not found" (404), never
    raise AttributeError/TypeError and surface as a 500.
    """
    providers = config.get("providers") if isinstance(config, dict) else None
    if not isinstance(providers, dict):
        return None
    for prov_id, prov_data in providers.items():
        models = prov_data.get("models") if isinstance(prov_data, dict) else None
        if not isinstance(models, list):
            continue
        for m in models:
            if isinstance(m, dict) and m.get("id") == model:
                return prov_id
    return None


def find_providers_for_model(model: str, config: dict) -> list:
    """Scan all providers' model lists; return EVERY provider_id that serves
    `model`. A bare (unqualified) id that resolves to >1 provider is a
    BROADCAST footgun: the router would fan it out across all of them, burning
    quota on every lane (the 2026-10-06 kiro/xpiki flood). The caller uses this
    to reject such ambiguous bare ids instead of silently broadcasting.

    Null-safe like find_provider_for_model: bare YAML keys parse to None, so
    every hop is type-checked instead of trusting .get(key, default)."""
    out = []
    providers = config.get("providers") if isinstance(config, dict) else None
    if not isinstance(providers, dict):
        return out
    for prov_id, prov_data in providers.items():
        models = prov_data.get("models") if isinstance(prov_data, dict) else None
        if not isinstance(models, list):
            continue
        for m in models:
            if isinstance(m, dict) and m.get("id") == model:
                out.append(prov_id)
    return out


# ---------------------------------------------------------------------------
# Step 3: Not-found error construction
# ---------------------------------------------------------------------------

def build_not_found_error(model: str, config: dict) -> JSONResponse:
    """Construct the 'Model not found' error response with known models list.

    Null-safe: a config with bare `providers:`/`aliases:`/`combos:` keys must
    still produce a helpful 404, never crash while assembling the error body."""
    cfg = config if isinstance(config, dict) else {}
    providers = cfg.get("providers")
    providers = providers if isinstance(providers, dict) else {}
    known_models = []
    for pv in providers.values():
        models = pv.get("models") if isinstance(pv, dict) else None
        if not isinstance(models, list):
            continue
        known_models.extend(m.get("id") for m in models if isinstance(m, dict))
    aliases = cfg.get("aliases")
    alias_ids = list(aliases.keys()) if isinstance(aliases, dict) else []
    combos = cfg.get("combos")
    combo_ids = (
        [c.get("alias") for c in combos if isinstance(c, dict)]
        if isinstance(combos, list) else []
    )
    return JSONResponse(
        {
            "error": f"Model '{model}' not found. "
                     f"Known models: {known_models}. "
                     f"Known aliases: {alias_ids}. "
                     f"Known combos: {combo_ids}. "
                     "Please register this model under a provider in the admin panel."
        },
        status_code=404,
    )


def build_ambiguous_model_error(model: str, providers: list) -> JSONResponse:
    """Reject a BARE model id that matches MULTIPLE providers. Broadcasting a
    bare id across providers burns quota on every lane; force the caller to
    qualify the lane (e.g. 'mintrouter/claude-fable-5') instead."""
    qualified = ", ".join(f"{p}/{model}" for p in providers)
    return JSONResponse(
        {
            "error": {
                "message": (
                    f"Ambiguous bare model '{model}': it is registered under "
                    f"{len(providers)} providers. Broadcast is disabled — qualify the "
                    f"lane explicitly. Candidates: {qualified}"
                ),
                "type": "invalid_request_error",
                "code": "ambiguous_model",
                "param": "model",
            }
        },
        status_code=404,
    )


# ---------------------------------------------------------------------------
# Combo chain segment resolution for logging
# ---------------------------------------------------------------------------

def resolve_combo_chain_segment(
    entry: str,
    config: dict,
    route_registry=None,
    _depth: int = 0,
) -> tuple[list[str], str]:
    """Recursively resolve a combo alias to its full chain segment for logging.

    Returns (chain_labels, final_model_id) where:
      - chain_labels is the list of intermediate alias names (for the > log)
      - final_model_id is the first concrete provider/model string

    Example: entry=\"coder-2\" with nested combos returns:
      ([\"Qwen3.7-Max\"], \"qwencoder/qwen3.7-max\")
    so the log shows: coder-2 > Qwen3.7-Max > qwencoder/qwen3.7-max
    """
    if _depth > 4:
        return [], entry

    _combos = config.get("combos", [])
    _combo_aliases = {c.get("alias"): c for c in _combos if c.get("alias")}

    labels: list[str] = []

    if entry not in _combo_aliases:
        # entry is a concrete model - resolve via route registry if available
        model_id = entry
        if route_registry:
            try:
                from app.middleware.route_registry import resolve_canonical_chain
                _resolved = resolve_canonical_chain(route_registry, [entry], enabled_only=True)
                if _resolved:
                    _, _rp, _rm = _resolved
                    if _rm:
                        model_id = f"{_rp}/{_rm}" if _rp else _rm
            except Exception:
                pass
        return labels, model_id

    # entry IS a combo alias - drill into its chain
    _combo_def = _combo_aliases[entry]
    _combo_chain = _combo_def.get("chain", [])
    if not _combo_chain:
        return labels, entry

    _first = _combo_chain[0]

    if isinstance(_first, dict):
        # Direct provider/model entry - terminal
        _p = _first.get("provider", "")
        _m = _first.get("model", "")
        if _p and _m:
            return labels, f"{_p}/{_m}"
        elif _m:
            return labels, _m
        return labels, entry

    elif isinstance(_first, str):
        # String entry - could be another combo alias, a concrete model,
        # or a "provider/model" direct reference
        if "/" in _first and _first not in _combo_aliases:
            # Already a concrete provider/model - terminal, don't add as label
            return labels, _first
        labels.append(_first)
        _sub_labels, _sub_model = resolve_combo_chain_segment(
            _first, config, route_registry, _depth + 1
        )
        labels.extend(_sub_labels)
        return labels, _sub_model

    return labels, entry
