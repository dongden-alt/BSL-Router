"""Idempotent repair for the Gemini (Google AI Studio) provider path.

Repairs applied:
  1. Mount app/routers/decisions.py in app/main.py when missing (POST /v1/decisions).
  2. Register `gemini-decision-1` under providers.gemini.models in config.yaml.
  3. Enable one Gemini chat model ONLY when every gemini model is disabled.

Safety:
  - Byte-preserving text surgery (no full YAML re-dump), CRLF preserved.
  - .bak-gemini-repair backups before any write (original kept on re-runs).
  - py_compile gate on main.py; automatic restore on syntax failure.
  - Secrets are never printed (masked as SET_LEN_<n>).
"""
from __future__ import annotations

import py_compile
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "app" / "main.py"
CONFIG = ROOT / "config.yaml"
BAK_SUFFIX = ".bak-gemini-repair"


def read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def backup(path: Path) -> None:
    bak = path.with_name(path.name + BAK_SUFFIX)
    if not bak.exists():
        shutil.copy2(path, bak)
        print(f"[BACKUP] {bak}")


def wire_decisions_router() -> None:
    text = read_text(MAIN)
    if re.search(r"include_router\([^\n]*decisions", text):
        print("[WIRE] decisions router already mounted in app/main.py - skipped")
        return
    lines = text.splitlines(keepends=True)
    anchor = None
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)([A-Za-z_]\w*)\.include_router\(", line)
        if m:
            anchor = (i, m.group(1), m.group(2))
    if anchor is None:
        print("[WIRE] FAIL: no *.include_router(...) anchor found in app/main.py")
        return
    i, ind, obj = anchor
    # Advance past multi-line include_router(...) calls so the splice never
    # lands inside an open argument list.
    depth = 0
    end_i = i
    for j in range(i, len(lines)):
        depth += lines[j].count("(") - lines[j].count(")")
        end_i = j
        if depth <= 0:
            break
    nl = "\r\n" if lines[end_i].endswith("\r\n") else "\n"
    block = [
        f"{ind}# Google Decisions API pass-through (createDecision models, e.g. gemini-decision-1).{nl}",
        f"{ind}from app.routers import decisions as _decisions_routes{nl}",
        f"{ind}{obj}.include_router(_decisions_routes.router){nl}",
    ]
    patched = "".join(lines[: end_i + 1] + block + lines[end_i + 1:])
    backup(MAIN)
    write_text(MAIN, patched)
    try:
        py_compile.compile(str(MAIN), doraise=True)
    except py_compile.PyCompileError as exc:
        shutil.copy2(MAIN.with_name(MAIN.name + BAK_SUFFIX), MAIN)
        print(f"[WIRE] FAIL: syntax check failed, backup restored: {exc}")
        return
    print(f"[WIRE] mounted decisions router after app/main.py line {end_i + 1} ({obj}.include_router)")


def gemini_block_bounds(lines):
    start = None
    for i, line in enumerate(lines):
        if line.rstrip("\r\n") == "  gemini:":
            start = i
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if re.match(r"^[A-Za-z]", lines[j]) or re.match(r"^  [A-Za-z0-9_-]+:", lines[j]):
            end = j
            break
    return start, end


def repair_config() -> None:
    text = read_text(CONFIG)
    lines = text.splitlines(keepends=True)
    bounds = gemini_block_bounds(lines)
    if bounds is None:
        print("[CONFIG] FAIL: providers.gemini block not found")
        return
    start, end = bounds
    block = lines[start:end]
    nl = "\r\n" if block[0].endswith("\r\n") else "\n"
    changed = False

    if not any("id: gemini-decision-1" in l for l in block):
        mi = next((k for k, l in enumerate(block) if l.rstrip("\r\n") == "    models:"), None)
        if mi is None:
            print("[CONFIG] FAIL: gemini 'models:' list not found")
        else:
            entry = [
                f"    - id: gemini-decision-1{nl}",
                f"      name: Gemini Decision 1{nl}",
                f"      enabled: true{nl}",
            ]
            block = block[: mi + 1] + entry + block[mi + 1:]
            changed = True
            print("[CONFIG] registered gemini-decision-1 (enabled: true)")

    cur = None
    all_ids = []
    enabled_ids = []
    for l in block:
        m = re.match(r"^\s*- id: (\S+)", l)
        if m:
            cur = m.group(1)
            all_ids.append(cur)
        # gemini-decision-1 is a Decisions-API model, not a chat model: exclude it
        # from the chat-enabled census so a fully disabled chat fleet still gets repaired.
        if re.match(r"^\s*enabled: true\s*$", l) and cur and cur != "gemini-decision-1":
            enabled_ids.append(cur)

    if not enabled_ids:
        for cand in ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"):
            if cand not in all_ids:
                continue
            for k, l in enumerate(block):
                if re.match(rf"^\s*- id: {re.escape(cand)}\s*$", l):
                    for q in range(k + 1, min(k + 5, len(block))):
                        if re.match(r"^\s*- id:", block[q]):
                            break
                        if re.match(r"^\s*enabled: false\s*$", block[q]):
                            block[q] = block[q].replace("false", "true")
                            changed = True
                            print(f"[CONFIG] enabled {cand} (all gemini models were disabled)")
                            break
                    break
            break

    if changed:
        backup(CONFIG)
        write_text(CONFIG, "".join(lines[:start] + block + lines[end:]))
        print("[CONFIG] config.yaml updated via text surgery (rest of file byte-identical)")
    else:
        print("[CONFIG] no changes needed")


def report() -> None:
    import yaml

    cfg = yaml.safe_load(read_text(CONFIG))
    print(f"[REPORT] config top-level sections={sorted(cfg.keys())}")
    g = (cfg.get("providers") or {}).get("gemini") or {}
    for c in g.get("connections") or []:
        key = c.get("api_key") or ""
        print(
            f"[REPORT] conn name={c.get('name')} enabled={c.get('enabled')} "
            f"base_url={c.get('base_url')} api_key=SET_LEN_{len(key)}"
        )
    models = g.get("models") or []
    en = [m.get("id") for m in models if m.get("enabled")]
    print(f"[REPORT] gemini models total={len(models)} enabled={en}")
    srv = cfg.get("server") or {}
    print(f"[REPORT] server section keys={sorted(srv.keys())} port={srv.get('port')}")
    for i, line in enumerate(read_text(MAIN).splitlines(), 1):
        if re.search(r"@\w+\.(get|post|put|patch|delete)\(", line) and re.search(
            r"config|reload|providers", line
        ):
            print(f"[REPORT] main.py:{i}: {line.strip()}")


def main() -> int:
    wire_decisions_router()
    repair_config()
    report()
    print("[NEXT] restart/reload the running router to apply, then live-test /v1/models + chat + /v1/decisions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
