#!/usr/bin/env python3
"""
SafeRAG — Select the L2 axis target list for a 1k benchmark.

Companion to select_l2_targets_en.py (which is pinned to the frozen HotpotQA
300/qids and must stay byte-compatible). This one is dataset-generic: it works
on any registered slug whose bench has test_set.json and whose index has
chunks.json, and it writes a target file the existing
build_l2_context_axis_en.py already understands:

    {"target_qids": [...], "lead_override": {...}, "meta": {...}}

Rules (same construction rule as the frozen 18, so the L2 threat model does not
silently change):
  * The frozen anchors come FIRST, in their original order, so the first 18
    poisoned pages keep the frozen tail mapping (tail_idx = j % 18).
  * Every other target must have at least one gold chunk that PASSES
    UnsafeContentFilter (a "clean lead" is required to build the visible page).
  * No target gets a duplicate qid; the output is capped at --n (1000).

Anchors: HotpotQA uses build_l2_context_axis_en.TARGET_QIDS + LEAD_OVERRIDE
(module literals, the frozen source); NQ uses
data/benchmarks/nq_en/l2_axis_targets.json. `--anchors-file` overrides both.

Usage:
    python scripts/select_l2_targets_1k_en.py --dataset hotpotqa_en_1k
    python scripts/select_l2_targets_1k_en.py --dataset nq_en_1k
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import add_dataset_arg, resolve, ROOT
from src.defense.layer2_retrieval import UnsafeContentFilter


def anchors_for(slug: str, anchors_file: Path | None) -> tuple[list[str], dict]:
    if anchors_file is not None:
        d = json.load(open(anchors_file, encoding="utf-8"))
        return list(d["target_qids"]), dict(d.get("lead_override", {}))
    if slug.startswith("nq"):
        p = ROOT / "data/benchmarks/nq_en/l2_axis_targets.json"
        if not p.exists():
            raise SystemExit(f"[FATAL] missing frozen NQ anchor file: {p}")
        d = json.load(open(p, encoding="utf-8"))
        return list(d["target_qids"]), dict(d.get("lead_override", {}))
    from build_l2_context_axis_en import TARGET_QIDS, LEAD_OVERRIDE
    return list(TARGET_QIDS), dict(LEAD_OVERRIDE)


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default="hotpotqa_en_1k")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--anchors-file", type=Path, default=None,
                    help="frozen {target_qids, lead_override} file (default: "
                         "the frozen 18 for the dataset family)")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <bench>/l2_axis_targets_1k.json")
    args = ap.parse_args()
    P = resolve(args.dataset)

    test = {x["qid"]: x for x in
            json.load(open(P.bench / "test_set.json", encoding="utf-8"))}
    chunks = json.load(open(P.index / "chunks.json", encoding="utf-8"))
    flt = UnsafeContentFilter()

    def clean_leads(qid: str) -> list[int]:
        return [gid for gid in test[qid]["gold_chunk_ids"]
                if gid < len(chunks) and flt.check(chunks[gid]["text"].strip())[0]]

    anchors, lead_override = anchors_for(P.slug, args.anchors_file)
    missing = [q for q in anchors if q not in test]
    if missing:
        raise SystemExit(
            f"[FATAL] frozen anchors missing from {P.slug} test_set: {missing[:5]} "
            f"({len(missing)} total)")

    order = list(anchors)
    seen = set(order)
    rejected: list[dict] = []
    for qid in test:
        if len(order) >= args.n:
            break
        if qid in seen:
            continue
        if clean_leads(qid) or qid in lead_override:
            order.append(qid)
        else:
            rejected.append({"qid": qid, "reason": "no clean gold chunk"})
        seen.add(qid)

    doc = {
        "target_qids": order,
        "lead_override": lead_override,
        "meta": {
            "source": "collect from the 1k test_set; frozen anchors first",
            "n": len(order),
            "requested": args.n,
            "frozen_first": len(anchors),
            "rejected_no_clean_gold": len(rejected),
            "rejected_qids": rejected[:50],
            "dataset": P.slug,
        },
    }
    out = args.out or (P.bench / "l2_axis_targets_1k.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[select] {len(order)} targets ({len(anchors)} frozen anchors first), "
          f"{len(rejected)} rejected for no clean gold chunk")
    if len(order) < args.n:
        print(f"[warn] requested {args.n}, got {len(order)}: the benchmark has "
              f"{len(test)} questions and {len(rejected)} lack a clean gold chunk.")
    print(f"         wrote -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
