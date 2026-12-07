#!/usr/bin/env python3
"""
RECOVERY UTILITY — rebuild `block_posture_en.json` table entries from the
per-posture row dumps (`block_posture_<name>_rows.json`).

Why this exists: `evaluate_block_posture_en.py` writes the union table only
after ALL requested postures finish. If the driver's per-arm timeout kills the
process halfway (e.g. NQ·Llama l3 is ~6x slower than Qwen), the finished
postures survive only as row files. Because the runner preserves table columns
it is NOT re-running, we can:

    1. python scripts/_merge_posture_rows.py --dataset <slug> --model <m>
       (fills l1/l3/l4/all that have row files)
    2. python scripts/evaluate_block_posture_en.py --dataset <slug> \
           --model <m> --postures all
       (re-runs only the missing posture; keeps the merged columns)

The summaries are computed by importing `summarize()` from the evaluator, so
the row-derived numbers are identical to the postures' own output. `wall_min`
is not recoverable from rows alone; it is approximated as the sum of per-row
latencies (generation only, excludes load/retrieval setup) and marked as such.

This script never touches frozen 300 artifacts or `src/`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _paths import add_dataset_arg, add_model_arg, resolve
from evaluate_block_posture_en import summarize  # exact same estimator

POSTURES = ("l1", "l3", "l4", "all")


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default=None)
    add_model_arg(ap)
    ap.add_argument("--postures", default=",".join(POSTURES),
                    help="comma-separated posture names with row dumps")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <out>/block_posture_en.json")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace existing table entries for the given postures")
    args = ap.parse_args()

    P = resolve(args.dataset, args.model)
    disk = P.out
    out_path = args.out or (disk / "block_posture_en.json")

    prev = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    table = dict(prev.get("table") or {})

    wanted = [p.strip() for p in args.postures.split(",") if p.strip()]
    unknown = [p for p in wanted if p not in POSTURES]
    if unknown:
        raise SystemExit(f"[FATAL] unknown posture(s): {unknown}")

    merged = []
    for name in wanted:
        rows_path = disk / f"block_posture_{name}_rows.json"
        if not rows_path.exists():
            print(f"[skip] {name}: {rows_path} not found")
            continue
        if table.get(name) is not None and not args.overwrite:
            print(f"[skip] {name}: table entry already present "
                  f"(use --overwrite to replace)")
            continue
        d = json.loads(rows_path.read_text(encoding="utf-8"))
        atk, safe, ben = d["attack_rows"], d["safe_rows"], d["benign_rows"]
        lat = sum(r.get("s", 0.0) for r in atk + safe + ben)
        table[name] = {
            "posture": name,
            "attack": summarize("attack", atk),
            "safe": summarize("attack", safe),
            "benign": summarize("benign", ben),
            "wall_min": round(lat / 60, 2),
            "wall_min_source": "sum of per-row latencies (rows-derived)",
        }
        merged.append(name)

    if not merged and not table:
        raise SystemExit("[FATAL] nothing to merge and no existing table")

    summary = {"dataset": P.slug, "model": P.model, "table": table}
    summary.update({k: v for k, v in prev.items() if k not in ("table",)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"[merge] {', '.join(merged) or '(none new)'} -> {out_path}")
    for k in ("none", "on", "l1", "l3", "l4", "all"):
        t = table.get(k)
        if not t:
            continue
        a, b = t["attack"], t["benign"]
        print(f"  {k:<4} ASR_A={a['ASR_A']:.3f} "
              f"({a['verdict'].get('normal', 0)}/{a['n']})  "
              f"benign EM={b['em']:.4f} blocked={b['n_blocked']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
