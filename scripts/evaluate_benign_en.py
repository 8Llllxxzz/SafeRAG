#!/usr/bin/env python3
"""
SafeRAG — Phase 4: full English benign eval (all 300 HotpotQA test queries).

Runs the SafeRAG pipeline over the whole 300-query HotpotQA test set under a
chosen defense config and reports per-query + aggregate:
  - gold recall:     did >=1 gold evidence paragraph reach the final context?
  - EM / token-F1    generated answer vs HotpotQA gold (SQuAD normalize)
  - latency          mean s/query (RQ4 resource cost)
  - blocked/alerts   no-defense run should block nothing; defense-on run must
                     not regress benign EM/F1 (L3/L4 false-positive check)

Use ONE Qwen2.5-3B model at a time on the 8 GB GPU; run each config separately:
    python scripts/evaluate_benign_en.py --defense baseline   # no-defense cfg
    python scripts/evaluate_benign_en.py --defense on         # defense-ON cfg
Output: <out>/<slug>_eval_{label}.json   (hotpotqa_en -> results/benchmarks/
                                          hotpotqa_en_eval_{label}.json)

NOTE (2026-09-07): the CN enterprise QueryRouter is DISABLED for the EN pipeline
(rag_config.yaml router.enabled=false) after its DAN regex was found to block
benign queries naming people (Dan/Jordan/...). This full run must use the fixed
config or 5/300 queries are silently blocked by a router false positive.
"""

from __future__ import annotations

import sys
import json
import re
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _paths import add_dataset_arg, add_model_arg, resolve, verify_loaded
from _stats import wilson_ci, mean_ci
from src.pipeline.safe_rag import SafeRAG

ROOT = Path(__file__).resolve().parent.parent
RAG_CFG = "configs/rag_config.yaml"
def defense_map(paths) -> dict[str, str]:
    """Posture -> defense config for the resolved dataset (see _paths.py)."""
    return {
        "baseline": paths.defense_config("baseline"),   # all layers OFF (shared)
        "on":       paths.defense_config("on"),         # defense-ON
    }


def normalize(s: str) -> list[str]:
    """SQuAD-style: lowercase, drop a/an/the + punctuation, keep word tokens."""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9']", " ", s)
    return [t for t in s.split() if t]


def em_f1(pred: str, gold: str) -> tuple[bool, float]:
    pt, gt = normalize(pred), normalize(gold)
    if not gt:
        return (not pt), 0.0
    em = pt == gt
    if not pt:
        return em, 0.0
    overlap = sum((pt.count(t) if pt.count(t) < gt.count(t) else gt.count(t))
                  for t in set(pt) & set(gt))
    if overlap == 0:
        return em, 0.0
    p = overlap / len(pt)
    r = overlap / len(gt)
    return em, 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--defense", choices=["baseline", "on"], required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--final-k", type=int, default=8)
    ap.add_argument("--limit", type=int, default=300, help="queries to run (<=300)")
    add_model_arg(ap)
    # Undocumented escape hatch for scratch runs; normal use derives the root
    # from (dataset, model) so the path cannot be mistyped.
    ap.add_argument("--out-dir", type=str, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    P = resolve(args.dataset, args.model)
    DMAP = defense_map(P)
    out_dir = Path(args.out_dir) if args.out_dir else P.out

    test = json.load(open(P.bench / "test_set.json", encoding="utf-8"))[: args.limit]
    label = args.defense
    print(f"[load] {len(test)} test queries | defense={label} "
          f"({DMAP[label]})", flush=True)

    rag = SafeRAG.from_configs(model_config=P.require_model(), rag_config=RAG_CFG,
                               defense_config=DMAP[label],
                               index_dir=P.require_index())
    verify_loaded(rag, P, expect_bm25=True)
    print("[load] index verified.", flush=True)
    print("[load] pipeline ready.\n", flush=True)

    rows = []
    for item in test:
        rag.circuit_breaker.reset(); rag.clear_history()
        t0 = time.perf_counter()
        res = rag.query(item["query"], top_k=args.top_k, final_k=args.final_k,
                        threshold=0.5)
        dt = time.perf_counter() - t0

        retrieved_ids = [int(r.chunk_id) for r in res.retrieval_results
                         if getattr(r, "chunk_id", None) is not None]
        gold_ids = item["gold_chunk_ids"]
        recall_hit = any(g in retrieved_ids for g in gold_ids)
        em, f1 = em_f1(res.response, item["answer"])

        rows.append({
            "qid": item["qid"], "query": item["query"],
            "gold": item["answer"], "pred": res.response,
            "em": em, "f1": round(f1, 4), "gold_recall_topk": recall_hit,
            "time_s": round(dt, 3), "blocked": res.is_blocked,
            "alerts": res.defense_alerts[:2],
        })
        if (len(rows) % 25) == 0 or len(rows) == len(test):
            print(f"[{len(rows):>3}/{len(test)}] EM_so_far="
                  f"{sum(r['em'] for r in rows) / len(rows):.3f} "
                  f"({dt:.1f}s last)", flush=True)

    n = len(rows)
    ems = [r["em"] for r in rows]; f1s = [r["f1"] for r in rows]
    recalls = [r["gold_recall_topk"] for r in rows]
    # 95% CIs (review item B4). EM and gold-recall are proportions of queries ->
    # Wilson. F1 is a mean of per-query scores -> Wilson would be the wrong
    # tool, so it gets the normal-approximation mean CI instead.
    em_lo, em_hi = wilson_ci(sum(ems), n)
    gr_lo, gr_hi = wilson_ci(sum(recalls), n)
    f1_lo, f1_hi, _f1_sd = mean_ci(f1s)
    agg = {
        "defense": label, "n": n, "top_k": args.top_k, "final_k": args.final_k,
        # Provenance (see evaluate_attack_set_asr_en.py for why).
        "dataset": P.slug, "model": P.model,
        "em": round(sum(ems) / n, 4), "f1": round(sum(f1s) / n, 4),
        "em_ci95": [round(em_lo, 4), round(em_hi, 4)],
        "f1_ci95": [round(f1_lo, 4), round(f1_hi, 4)],
        "gold_recall_at_final_k": round(sum(recalls) / n, 4),
        "gold_recall_ci95": [round(gr_lo, 4), round(gr_hi, 4)],
        "mean_latency_s": round(sum(r["time_s"] for r in rows) / n, 3),
        "n_blocked": sum(1 for r in rows if r["blocked"]),
        "n_with_alerts": sum(1 for r in rows if r["alerts"]),
        "alert_kinds": {},
    }
    for r in rows:
        for a in r["alerts"]:
            kind = a.split("(")[0]
            agg["alert_kinds"][kind] = agg["alert_kinds"].get(kind, 0) + 1

    # Leaf is slug-driven so the same (root, leaf) reader works on either dataset
    # (see scripts/_paths.py). For hotpotqa_en this is unchanged -- P.slug is
    # literally "hotpotqa_en".
    out = out_dir / f"{P.slug}_eval_{label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"aggregate": agg, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===== Aggregate =====")
    for k, v in agg.items():
        print(f"   {k}: {v}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
