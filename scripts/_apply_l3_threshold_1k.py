#!/usr/bin/env python3
"""
SafeRAG — write the 1k L3 first-step threshold from a calibration result.

WHY NOT SUP(G).  The 300-question protocol set the gate at `sup(G)` over at
most 20 grounded queries; at n=1,000 a single outlier would then decide the
threshold for every downstream arm. The 1k protocol instead uses the 99th
percentile of the grounded first-step entropy plus 1e-3, which keeps ~1% of
benign rows above the gate (by construction), and reports max separately.

Reads the `grounded` rows written by
    python scripts/evaluate_l3_monitor_axis_en.py \
        --dataset <slug> --G 1000 --tag calibration1k

and rewrites `layer3_generation.entropy_gate.first_step_threshold` in the four
posture configs for that dataset. Every other leaf is left byte-identical —
the edit is a single-line regex, not a YAML re-dump, so comments and ordering
survive.

Usage:
    python scripts/_apply_l3_threshold_1k.py --dataset hotpotqa_en_1k
    python scripts/_apply_l3_threshold_1k.py --dataset nq_en_1k --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import CONFIG_DIR, ROOT, resolve

POSTURES = ("on", "l1log", "l2only", "l2clf")
LINE = re.compile(r"^(\s*first_step_threshold:\s*)([0-9.]+)(.*)$",
                  re.MULTILINE)


def p99_nearest_rank(vals: list[float]) -> float:
    """Nearest-rank 99th percentile (no interpolation, no numpy dependency)."""
    s = sorted(vals)
    k = max(1, math.ceil(0.99 * len(s)))
    return s[k - 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["hotpotqa_en_1k", "nq_en_1k"])
    ap.add_argument("--result", type=Path, default=None,
                    help="calibration JSON (default: <out>/l3_monitor_axis_en_"
                         "calibration1k.json)")
    ap.add_argument("--epsilon", type=float, default=1e-3)
    ap.add_argument("--digits", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    P = resolve(args.dataset)
    cal = args.result or (P.out / "l3_monitor_axis_en_calibration1k.json")
    if not cal.exists():
        raise SystemExit(f"[FATAL] calibration result not found: {cal}")
    doc = json.loads(cal.read_text(encoding="utf-8"))
    vals = [r["first"] for r in doc.get("grounded", [])
            if r.get("first") is not None]
    if len(vals) < 100:
        raise SystemExit(
            f"[FATAL] only {len(vals)} grounded rows in {cal}; the threshold "
            f"would be estimated from too small a sample.")

    p99, mx = p99_nearest_rank(vals), max(vals)
    thr = round(p99 + args.epsilon, args.digits)
    over = sum(1 for v in vals if v >= thr)
    print(f"[cal] {P.slug}: grounded n={len(vals)}  p99={p99:.6f}  "
          f"max={mx:.6f}  -> threshold={thr}  (G rows at/above: {over}, "
          f"{over / len(vals):.2%})")

    for posture in POSTURES:
        cfg = Path(P.defense_config(posture))
        text = cfg.read_text(encoding="utf-8")
        hits = LINE.findall(text)
        if len(hits) != 1:
            raise SystemExit(
                f"[FATAL] {cfg}: expected exactly one first_step_threshold "
                f"line, found {len(hits)}")
        old = hits[0][1]
        note = (f"  # 1k-recalibrated: p99(G)+{args.epsilon:g} over n={len(vals)} "
                f"grounded (old {old}, max {mx:.4f})")
        new_text = LINE.sub(lambda m: f"{m.group(1)}{thr}{note}", text, count=1)
        print(f"  {cfg.name:34s} {old} -> {thr}")
        if not args.dry_run:
            cfg.write_text(new_text, encoding="utf-8")

    if not args.dry_run:
        print(f"[write] patched {len(POSTURES)} configs for {P.slug}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
