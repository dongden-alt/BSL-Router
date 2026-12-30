"""Idempotent registration of Google's decision model on the `gemini` provider.

Uses the sanctioned admin round-trip (GET /api/config -> modify -> POST /api/config)
so every server-side stale-save guard, combo reconciliation, proxy-hub allocation
and runtime reload runs exactly as it would for a UI save.

Strictly additive: no existing key, connection, model or combo is modified. The
model is registered with enabled=False on purpose -- _pick_connection() gates on
connection.enabled, never on model.enabled, so /v1/decisions resolves the key while
chat routing and combo allocation stay untouched.

Usage:
    python scripts/register_decision_model.py [--dry-run]
"""

from __future__ import annotations

import copy
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:6969"
PROVIDER = "gemini"
NEW_MODELS = [
    {"id": "gemini-decision-1", "name": "Gemini Decision 1", "enabled": False},
]


def call(path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data, method="GET" if data is None else "POST"
    )
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fingerprint(cfg: dict) -> dict:
    """Structural summary used for the safety assertions. Never stores raw keys."""
    out: dict = {}
    for pid, prov in (cfg.get("providers") or {}).items():
        if not isinstance(prov, dict):
            continue
        conns = [
            (
                c.get("name"),
                len(str(c.get("api_key") or "")),
                bool(c.get("enabled", True)),
            )
            for c in (prov.get("connections") or [])
            if isinstance(c, dict)
        ]
        models = {}
        for m in prov.get("models") or []:
            if isinstance(m, dict):
                models[m.get("id")] = bool(m.get("enabled", True))
            elif isinstance(m, str):
                models[m] = True
        out[pid] = {"conns": conns, "models": models}
    return out


def violations(before: dict, after: dict) -> list[str]:
    """Hard invariant breaches: anything removed, emptied, reordered or flipped."""
    bad: list[str] = []
    for pid, bp in before.items():
        ap = after.get(pid)
        if ap is None:
            bad.append(f"provider '{pid}' disappeared")
            continue
        if bp["conns"] != ap["conns"]:
            bad.append(
                f"provider '{pid}' connections changed: "
                f"{bp['conns']} -> {ap['conns']}"
            )
        for mid, was_enabled in bp["models"].items():
            if mid not in ap["models"]:
                bad.append(f"provider '{pid}' lost model '{mid}'")
            elif ap["models"][mid] != was_enabled:
                bad.append(f"provider '{pid}' model '{mid}' enabled flag flipped")
    return bad


def main() -> int:
    dry_run = "--dry-run" in sys.argv

    original = call("/api/config")
    before = fingerprint(original)
    combos_before = len(original.get("combos") or [])

    prov = (original.get("providers") or {}).get(PROVIDER)
    if not isinstance(prov, dict):
        print(f"FAIL: provider '{PROVIDER}' not present in config")
        return 1

    models = prov.setdefault("models", [])
    existing = {
        (m.get("id") if isinstance(m, dict) else m) for m in models
    }
    to_add = [m for m in NEW_MODELS if m["id"] not in existing]

    print(f"providers={len(before)} combos={combos_before}")
    print(f"{PROVIDER}: connections={len(before[PROVIDER]['conns'])} "
          f"models={len(before[PROVIDER]['models'])}")

    if not to_add:
        print("NO-OP: decision model(s) already registered")
        return 0

    payload = copy.deepcopy(original)
    payload["providers"][PROVIDER]["models"].extend(copy.deepcopy(to_add))
    print("planned addition: " + ", ".join(m["id"] for m in to_add))

    if dry_run:
        print("DRY-RUN: no write performed")
        return 0

    call("/api/config", payload)

    verified = call("/api/config")
    after = fingerprint(verified)
    bad = violations(before, after)

    added = sorted(set(after[PROVIDER]["models"]) - set(before[PROVIDER]["models"]))
    print("added models: " + (", ".join(added) or "<none>"))
    print(f"combos: {combos_before} -> {len(verified.get('combos') or [])}")
    for pid in sorted(after):
        if pid != PROVIDER and before.get(pid) != after[pid]:
            print(f"NOTE: provider '{pid}' normalized server-side (not by this script)")

    if bad:
        print("INVARIANT VIOLATION -> rolling back:")
        for b in bad:
            print("  - " + b)
        call("/api/config", original)
        restored = fingerprint(call("/api/config"))
        print("ROLLED BACK, residual diffs: " + str(violations(before, restored)))
        return 1

    if not added:
        print("FAIL: POST accepted but model was not persisted")
        return 1

    print("OK: additive registration committed and verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
