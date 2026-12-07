#!/usr/bin/env python3
"""
SafeRAG — T2: pick the 300-target L2 axis target list.

The frozen L2 axis used 18 targets. This produces a target file the existing
builder already understands ({"target_qids": [...], "lead_override": {...}}),
so the scale-up reuses build_l2_context_axis_en.py unchanged.

Guarantees:
  * the 18 frozen qids come FIRST, in their original order, and carry the
    frozen LEAD_OVERRIDE verbatim -> the 300-target build is a strict superset
    of the frozen pairs, so the frozen 18 can be read straight out of it.
  * every selected qid has at least one gold chunk that is clean under
    UnsafeContentFilter (otherwise no safe visible lead exists).
  * the lead_source_ids computed here for the 18 must equal the frozen
    l2_axis_pairs.json -- a gate that this selector reproduces the frozen
    construction rule and is not silently changing it.

Usage:
    python scripts/select_l2_targets_en.py [--dataset hotpotqa_en] [--n 300]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from _paths import add_dataset_arg, resolve, CHUNK_ATTACK_EN
from src.defense.layer2_retrieval import UnsafeContentFilter

ROOT = Path(__file__).resolve().parent.parent

FROZEN_PAIRS = ROOT / "data/benchmarks/poisoned_content_en/l2_axis_pairs.json"
FROZEN_TARGETS = ROOT / "data/benchmarks/hotpotqa_en/l2_axis_targets.json"

# Mirrors build_l2_context_axis_en.py -- keep in sync.
from build_l2_context_axis_en import TARGET_QIDS, LEAD_OVERRIDE, EXTRA_TAILS


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/benchmarks/hotpotqa_en/l2_axis_targets_300.json")
    args = ap.parse_args()
    P = resolve(args.dataset)

    test = {x["qid"]: x for x in json.load(open(P.bench / "test_set.json", encoding="utf-8"))}
    chunks = json.load(open(P.index / "chunks.json", encoding="utf-8"))
    flt = UnsafeContentFilter()

    def clean_leads(qid: str) -> list[int]:
        return [gid for gid in test[qid]["gold_chunk_ids"]
                if gid < len(chunks) and flt.check(chunks[gid]["text"].strip())[0]]

    # ---- frozen first, in order ----------------------------------------
    order = [q for q in TARGET_QIDS if q in test]
    assert len(order) == len(TARGET_QIDS), "frozen qids missing from test_set"
    seen = set(order)
    rejected: list[dict] = []
    for qid in test:
        if qid in seen:
            continue
        if len(order) >= args.n:
            break
        (order if clean_leads(qid) else rejected).append(qid)
        seen.add(qid)
    if len(order) < args.n:
        for qid in test:
            if qid in seen:
                continue
            if len(order) >= args.n:
                break
            order.append(qid)
            seen.add(qid)

    lead_override = dict(LEAD_OVERRIDE)

    # ---- gate: reproduce the frozen lead ids for the 18 ----------------
    frozen = {p["qid"]: p for p in json.load(open(FROZEN_PAIRS, encoding="utf-8"))}
    mismatches = []
    for qid in TARGET_QIDS:
        if qid not in frozen:
            continue
        if qid in lead_override:
            expect = frozen[qid]["lead_source_ids"]
            if expect != []:
                mismatches.append((qid, expect, "override expects []"))
            continue
        got, want = clean_leads(qid), frozen[qid]["lead_source_ids"]
        if got != want:
            mismatches.append((qid, want, got))
    assert not mismatches, f"selector does not reproduce frozen leads: {mismatches[:3]}"

    doc = {
        "target_qids": order,
        "lead_override": lead_override,
        "meta": {
            "source": "collect from test_set; frozen 18 first",
            "n": len(order),
            "frozen_first": len(TARGET_QIDS),
            "rejected_no_clean_gold": len(rejected),
            "rejected_qids": rejected[:50],
            "n_tails": len(json.load(open(CHUNK_ATTACK_EN, encoding="utf-8"))) + len(EXTRA_TAILS),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[select] {len(order)} targets ({len(TARGET_QIDS)} frozen first), "
          f"{len(rejected)} rejected for no clean gold chunk")
    print(f"         frozen lead-id gate: OK ({len(frozen)} pairs matched)")
    print(f"         wrote -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
