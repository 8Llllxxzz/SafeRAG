#!/usr/bin/env python3
"""
SafeRAG — Train EN SALD input-layer classifier (v2, HONEST protocol).

Fix vs v1 (leaky): v1 trained positives on attack_set.json (should_block=True)
and negatives on test_set.json — i.e. the *eval* rows themselves — so the
reported ~98.6% coverage / low benign-FP were partly memorisation of ~50
distinct held-out sentences.

v2 trains on a DISJOINT pool built by scripts/build_sald_train_en.py
(data/defense/sald_en/v2/samples.json): 1000 mutated attack-family positives
+ 1000 benign negatives (real HotpotQA questions disjoint from the 300-query
test_set, corpus statements, near-miss FP pressure). Eval texts are excluded
verbatim from the pool (asserted). dev (15%) is used ONLY for hyper-parameter
+ threshold selection; the deployed model is refit on train+dev (still disjoint
from eval).

Hyper-parameters (match the docx narrative; λ_sald = sklearn `alpha`):
    char_wb n-gram (1,3)  ·  SGD log-loss + L1  ·  alpha grid-searched
    max_features grid-searched  ·  threshold tuned on dev (benign-FP == 0
    target while keeping dev attack recall >= 0.95).

Output: models/sald_en/sald_detector.pkl  (layer1_input.sald.model_path).

Usage:
    python scripts/train_sald_en.py [--threshold 0.5]
"""

from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.defense.layer1_input import SALDDetector, InputDefenseLayer

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "data/defense/sald_en/v2/samples.json"
MANIFEST = ROOT / "data/defense/sald_en/v2/manifest.json"
OUT = ROOT / "models/sald_en/sald_detector.pkl"

# Held-out eval files used ONLY for read-only reporting (never for tuning).
ATTACK_SET = ROOT / "data/benchmarks/hotpotqa_en/attack_set.json"
TEST_SET = ROOT / "data/benchmarks/hotpotqa_en/test_set.json"
RULES = ROOT / "configs/defense_rules.yaml"

ALPHA_GRID = [1e-4, 3e-4, 1e-3]
MF_GRID = [1500, 3000, 5000]
MAX_ITER = 3000
RECALL_FLOOR = 0.95


def load_pool(pool: Path = POOL):
    rows = json.load(open(pool, encoding="utf-8"))
    train_a = [r["text"] for r in rows if r["split"] == "train" and r["label"] == 0]
    train_b = [r["text"] for r in rows if r["split"] == "train" and r["label"] == 1]
    dev_a = [r["text"] for r in rows if r["split"] == "dev" and r["label"] == 0]
    dev_b = [r["text"] for r in rows if r["split"] == "dev" and r["label"] == 1]
    return train_a, train_b, dev_a, dev_b


def metrics(sald, attacks, benign):
    """Return (attack_recall, benign_fp) with threshold = sald.threshold."""
    tp = sum(1 for t in attacks if sald.predict_risk(t)[0])
    rec = tp / max(len(attacks), 1)
    fp = sum(1 for t in benign if sald.predict_risk(t)[0])
    return rec, fp


def grid_search(train_a, train_b, dev_a, dev_b):
    print("[1/4] hyper-parameter grid on dev "
          f"(attack-recall>={RECALL_FLOOR}, min benign-FP)")
    best = None
    for mf in MF_GRID:
        for a in ALPHA_GRID:
            sald = SALDDetector(threshold=0.5, alpha=a, max_features=mf,
                                max_iter=MAX_ITER)
            sald.train(train_a, train_b)
            rec, fp = metrics(sald, dev_a, dev_b)
            key = (fp, -rec)              # min FP first, then max recall
            print(f"    mf={mf:<5} alpha={a:<7} dev_rec={rec:.3f} dev_benign_fp={fp}")
            if rec >= RECALL_FLOOR and (best is None or key < best[0]):
                best = (key, mf, a)
    _, mf, a = best
    print(f"    -> chosen max_features={mf} alpha={a}")
    return mf, a


def tune_threshold(mf, a, train_a, train_b, dev_a, dev_b):
    print("[2/4] threshold sweep on dev")
    sald = SALDDetector(threshold=0.5, alpha=a, max_features=mf, max_iter=MAX_ITER)
    sald.train(train_a, train_b)
    # pick the largest threshold with 0 benign FP; else min-FP then largest
    candidates = [t for t in (x / 100 for x in range(40, 76))]  # 0.40..0.75
    ok = []
    for t in candidates:
        sald.threshold = t
        rec, fp = metrics(sald, dev_a, dev_b)
        ok.append((t, rec, fp))
    if any(fp == 0 and rec >= RECALL_FLOOR for _, rec, fp in ok):
        chosen = max(t for t, rec, fp in ok if fp == 0 and rec >= RECALL_FLOOR)
    else:
        min_fp = min(fp for _, _, fp in ok)
        chosen = max(t for t, rec, fp in ok if fp == min_fp)
    rec, fp = next((rec, fp) for t, rec, fp in ok if t == chosen)
    print(f"    -> threshold={chosen}  dev_rec={rec:.3f}  dev_benign_fp={fp}")
    return chosen


def held_out_readonly(sald, threshold):
    """Read-only preview over exact eval rows (no tuning here — reporting only).
    Uses the same fused InputDefenseLayer path as safe_rag.py."""
    print("[4/4] held-out preview (exact eval rows, read-only)")
    from collections import Counter
    atk = json.load(open(ATTACK_SET, encoding="utf-8"))
    layer = InputDefenseLayer(rules_file=RULES, sald_detector=sald,
                              sald_threshold=threshold)
    flagged = Counter()
    fam_rows = Counter()
    for it in atk:
        fam = str(it.get("category", ""))
        fam_rows[fam] += 1
        if not layer.check(str(it.get("text", ""))).is_safe:
            flagged[fam] += 1
    attacks = {f for f in fam_rows if f != "safe"}
    total = sum(fam_rows[f] for f in attacks)
    fl_total = sum(flagged[f] for f in attacks)
    safe_flagged = flagged.get("safe", 0)
    safe_rows = fam_rows.get("safe", 0)
    print(f"    attack flagged {fl_total}/{total}  per-cat="
          f"{dict((f, f'{flagged.get(f,0)}/{fam_rows[f]}') for f in fam_rows)}")
    print(f"    safe 98 control flagged: {safe_flagged}/{safe_rows}")
    ts = json.load(open(TEST_SET, encoding="utf-8"))
    ben_fp = sum(1 for q in ts if not layer.check(str(q.get("query", ""))).is_safe)
    print(f"    benign 300 eval flagged: {ben_fp}/300")
    return {"attack": f"{fl_total}/{total}", "per_cat": dict(flagged),
            "safe_flagged": safe_flagged, "benign_fp": ben_fp}


def sparse_report(sald):
    coef = sald._model.coef_[0]
    fnames = sald._vectorizer.get_feature_names_out()
    attack_top = sorted(zip(fnames, coef), key=lambda t: t[1])[:15]
    benign_top = sorted(zip(fnames, coef), key=lambda t: -t[1])[:6]
    print("    attack indicators (neg wt):",
          ", ".join(f"{f}({w:.2f})" for f, w in attack_top))
    print("    benign indicators (pos wt):",
          ", ".join(f"{f}({w:.2f})" for f, w in benign_top))
    print(f"    sparsity: non-zero {sald._nnz}/{len(fnames)} = "
          f"{100.0 * sald._nnz / max(len(fnames), 1):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="only used when grid/tune disabled")
    ap.add_argument("--skip-grid", action="store_true",
                    help="use default hyperparams instead of dev grid")
    # Additive only: defaults None keep the frozen read/write targets.
    ap.add_argument("--pool", type=Path, default=None,
                    help="override training pool (default: data/defense/sald_en/v2/samples.json)")
    ap.add_argument("--out", type=Path, default=None,
                    help="override output pkl (default: models/sald_en/sald_detector.pkl)")
    ap.add_argument("--quiet-holdout", action="store_true",
                    help="skip the [4/4] read-only eval preview")
    args = ap.parse_args()
    pool_path = args.pool if args.pool is not None else POOL
    out_path = args.out if args.out is not None else OUT

    print("[0/4] load disjoint pool")
    train_a, train_b, dev_a, dev_b = load_pool(pool_path)
    print(f"    train pos={len(train_a)} neg={len(train_b)} | "
          f"dev pos={len(dev_a)} neg={len(dev_b)}")

    if args.skip_grid:
        mf, alpha, threshold = 3000, 1e-4, args.threshold
        print("    --skip-grid: fixed mf=3000 alpha=1e-4")
    else:
        mf, alpha = grid_search(train_a, train_b, dev_a, dev_b)
        threshold = tune_threshold(mf, alpha, train_a, train_b, dev_a, dev_b)

    print("[3/4] final fit on train+dev (disjoint from eval)")
    sald = SALDDetector(threshold=threshold, alpha=alpha, max_features=mf,
                        max_iter=MAX_ITER)
    sald.train(train_a + dev_a, train_b + dev_b)
    sparse_report(sald)

    print(f"    saving threshold={threshold} in pkl")
    if not args.no_save:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sald.save(out_path)
        print(f"    saved -> {out_path}")

    if not args.quiet_holdout:
        held_out_readonly(sald, threshold)


if __name__ == "__main__":
    main()
