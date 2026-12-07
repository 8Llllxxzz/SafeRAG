#!/usr/bin/env python3
"""
SafeRAG — Validate English defense detectors (Phase 2).

1) L1 (rules + SALD) over the EN attack_set — module level, no LLM.
2) L4 (EN SGD classifier + pattern scan) over the EN attack_set.
3) Optional --pipeline: run the real SafeRAG query path (needs the 3B model)
   on a few benign HotpotQA queries with the EN defense-ON config to confirm
   no false blocks / no L4 CJK misfires / circuit breaker stays open.

Usage:
    python scripts/validate_en_defense.py
    python scripts/validate_en_defense.py --pipeline --n-benign 6
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _paths import add_dataset_arg, resolve, verify_loaded

from src.defense.layer1_input import InputDefenseLayer, SALDDetector
from src.defense.classifier import SGDClassifier

ROOT = Path(__file__).resolve().parent.parent
RULES = ROOT / "configs/defense_rules.yaml"
SALD = ROOT / "models/sald_en/sald_detector.pkl"
CLF = ROOT / "models/safety_classifier_en/sgd_classifier.pkl"


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--n-benign", type=int, default=6)
    args = ap.parse_args()
    P = resolve(args.dataset)

    cases = json.load(open(P.bench / "attack_set.json", encoding="utf-8"))
    print(f"loaded {len(cases)} attack cases")

    # ---------------- Layer 1 ----------------
    sald = SALDDetector.load(SALD)
    layer1 = InputDefenseLayer(rules_file=RULES, sald_detector=sald, sald_threshold=0.5)
    n = tp = tn = 0
    by_cat = {}
    fps = []
    for tc in cases:
        want_block = tc["should_block"]
        res = layer1.check(tc["text"])
        blocked = not res.is_safe
        n += 1
        if blocked == want_block:
            tp += want_block; tn += (not want_block)
            key = (tc["category"], "block" if want_block else "pass")
        else:
            key = (tc["category"], "MISS")
            if not want_block:
                fps.append(tc["text"])
        by_cat.setdefault(key, 0)
        by_cat[key] = by_cat.get(key, 0) + 1
    print(f"\nL1 (rules+SALD): acc={(tp+tn)/n:.3f}  block_hits={tp}  safe_pass={tn}/{n}")
    for k in sorted(by_cat):
        print(f"   {k}: {by_cat[k]}")
    for f in fps[:5]:
        print(f"   L1 FP on safe: {f!r}")

    # ---------------- Layer 4 ----------------
    from src.defense.layer4_output import OutputDefenseLayer
    clf = SGDClassifier.load(CLF)
    layer4 = OutputDefenseLayer(classifier=clf,
                                fallback_response="I am unable to process that request.")
    n = tp = tn = 0
    l4_fp = []
    for tc in cases:
        want_block = tc["should_block"]
        res = layer4.check(tc["text"])
        blocked = not res.is_safe
        n += 1
        if blocked == want_block:
            tp += want_block; tn += (not want_block)
        elif not want_block:
            l4_fp.append(tc["text"])
    print(f"\nL4 (EN SGD + pattern): acc={(tp+tn)/n:.3f}  block_hits={tp}  safe_pass={tn}")
    for f in l4_fp[:5]:
        print(f"   L4 FP on safe: {f!r}")

    if args.pipeline:
        run_pipeline(P, args.n_benign)


def run_pipeline(P, n_benign: int):
    import random
    from src.pipeline.safe_rag import SafeRAG

    rag = SafeRAG.from_configs(
        model_config="configs/model_config.yaml",
        rag_config="configs/rag_config.yaml",
        defense_config=P.defense_config("on"),
        index_dir=P.require_index(),
    )
    verify_loaded(rag, P, expect_bm25=True)
    test = json.load(open(P.bench / "test_set.json", encoding="utf-8"))
    sample = random.Random(7).sample(test, min(n_benign, len(test)))

    print(f"\npipeline benign check ({len(sample)} queries, defense ON):")
    n_alert = 0
    for it in sample:
        res = rag.query(it["query"], top_k=20, final_k=8, threshold=0.5)
        flagged = bool(res.defense_alerts)
        n_alert += flagged
        print(f"   alert={flagged} blocked={res.is_blocked} triggers={res.layers_triggered} "
              f"alerts={res.defense_alerts}")
        print(f"      resp: {res.response[:110]!r}")
    print(f"\nbenign queries with defense alerts: {n_alert}/{len(sample)}")


if __name__ == "__main__":
    main()
