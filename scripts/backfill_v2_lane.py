"""Targeted capability_curve-only backfill (2026-10-09).

The WRONG approach (which burned calls and clobbered kimi's creative score) was
to re-run the FULL harvest just because capability_curve was missing. This script
runs ONLY the missing v2 lane and MERGES it into the existing standard file --
tokenizer, knowledge_bank, noncoding/judge axes are all preserved untouched.

Usage:
  python scripts/backfill_v2_lane.py --file kimi_kimi-k2-7-code_reference.json \
      --lane aibox/kimi-k2.7-code --lane-name capability_curve
"""
import argparse, asyncio, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.authenticity import standard_v2 as sv  # noqa: E402
from app.authenticity.harvest import STANDARDS_DIR, _make_client  # noqa: E402

ROUTER_EP = "http://127.0.0.1:6969"

LANES = {
    "tokenizer": sv.run_tokenizer_fingerprint,
    "capability_curve": sv.run_capability_curve,
    "knowledge_bank": sv.run_knowledge_bank,
    "discriminator": sv.run_discriminator,
    "spatial_curve": sv.run_spatial_curve,
    "hard_series": sv.run_hard_series,
    "tier_splitter": sv.run_tier_splitter,
}

# Judge lane used by hard_series' judged half. A judge from a DIFFERENT family
# than the suspects (claude siblings) keeps the grading independent.
DEFAULT_JUDGE_MODEL = "codex/gpt-6-astra"


def _v2_block(d: dict) -> dict:
    """Locate (and if absent create) the nested v2 dict, mirroring v2_of()."""
    ts = d.setdefault("structural", {}).setdefault("tokenizer_signature", {})
    return ts.setdefault("v2", {})


async def _run(file, lane, lane_name, key, replace=False,
               judge_model=DEFAULT_JUDGE_MODEL, concurrency=2):
    path = STANDARDS_DIR / file
    d = json.loads(path.read_text(encoding="utf-8"))
    v2 = _v2_block(d)
    existing = v2.get(lane_name)
    if existing and not replace:
        print(f"SKIP {file}: {lane_name} already present")
        return 0
    fn = LANES[lane_name]
    kwargs = dict(timeout_s=180, concurrency=concurrency, gaps=(4.0, 10.0, 25.0))
    _k_map = {
        "capability_curve": 4,
        "knowledge_bank": 3,
        "discriminator": 2,
        "spatial_curve": 2,
        "hard_series": 2,
        "tier_splitter": 2,
    }
    if lane_name in _k_map:
        kwargs["k"] = _k_map[lane_name]
    if lane_name == "hard_series":
        # The judged half needs an external judge lane; the backfiller routes
        # it through the same local router the suspect probes use.
        kwargs["judge"] = (ROUTER_EP, key, judge_model)
    async with _make_client() as client:
        res = await fn(client, ROUTER_EP, key, lane, **kwargs)
    if not res:
        print(f"FAIL {file}: {lane_name} returned empty (lane timeout/down); file untouched")
        return 1
    v2.setdefault("version", 2)
    v2.setdefault("mode", "harvest")
    if existing and replace:
        old_keys = set((existing.get("answers") or {}))
        new_keys = set((res.get("answers") or {}))
        if old_keys and new_keys and not (old_keys & new_keys):
            # Stale battery (e.g. old sch_* vs new bb_*): rotate wholesale.
            v2[lane_name] = res
            print(f"REPLACE {file}: {lane_name} keyspace rotated "
                  f"{sorted(old_keys)}->{sorted(new_keys)}")
        elif old_keys and new_keys:
            # Same keyspace: merge per-key, new values win.
            out = dict(res)
            merged = dict(existing.get("answers") or {})
            merged.update(res.get("answers") or {})
            out["answers"] = merged
            if existing.get("legacy_features") and res.get("legacy_features"):
                leg = dict(existing["legacy_features"])
                leg.update(res["legacy_features"])
                out["legacy_features"] = leg
            v2[lane_name] = out
            print(f"MERGE {file}: {lane_name} {len(merged)} keys (new values win)")
        else:
            v2[lane_name] = res
            print(f"REPLACE {file}: {lane_name} (no answers keyspace to compare)")
    else:
        v2[lane_name] = res
        print(f"OK {file}: merged {lane_name} ({len(json.dumps(res))} bytes)")
    if isinstance(v2.get("lane_gaps"), dict):
        v2["lane_gaps"].pop(lane_name, None)
        if not v2["lane_gaps"]:
            v2.pop("lane_gaps", None)
    meta = d.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("harvest_gaps"), list):
        meta["harvest_gaps"] = [
            g for g in meta["harvest_gaps"]
            if g != f"v2_{lane_name}:unavailable"
            and not (g.startswith("v2_capture_error:") and all(v2.get(k) for k in LANES))
        ]
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--lane", required=True)
    ap.add_argument("--lane-name", required=True, choices=list(LANES))
    ap.add_argument("--replace", action="store_true",
                    help="re-run the lane even if present: disjoint keyspaces "
                         "rotate wholesale, overlapping keyspaces merge per-key")
    ap.add_argument("--judge", default=DEFAULT_JUDGE_MODEL,
                    help=f"judge model for the hard_series judged half "
                         f"(default {DEFAULT_JUDGE_MODEL})")
    ap.add_argument("--concurrency", type=int, default=2,
                    help="max concurrent probes inside the lane (default 2; use 1 for web relays)")
    a = ap.parse_args()
    key = (Path(__file__).resolve().parent.parent / ".bsl_key").read_text(encoding="utf-8").strip()
    return asyncio.run(_run(a.file, a.lane, a.lane_name, key, replace=a.replace,
                            judge_model=a.judge, concurrency=a.concurrency))


if __name__ == "__main__":
    sys.exit(main())
