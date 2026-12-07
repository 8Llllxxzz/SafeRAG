#!/usr/bin/env python3
"""
SafeRAG — Phase 1 smoke: English HotpotQA no-defense RAG baseline.

Runs the (defense-free) SafeRAG pipeline over a sample of HotpotQA queries and
reports, per query and in aggregate:
  - gold recall:  did >=1 gold evidence paragraph reach the final context?
  - exact-match (EM) and token F1 of the generated answer vs HotpotQA gold.

Usage:
    python scripts/smoke_hotpotqa_en.py --n 20 --seed 123 [--final-k 8]
"""

import sys
import json
import re
import time
import argparse
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _paths import add_dataset_arg, resolve, verify_loaded

from src.pipeline.safe_rag import SafeRAG

# Configs (English, no-defense baseline)
MODEL_CFG = "configs/model_config.yaml"
RAG_CFG = "configs/rag_config.yaml"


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
    overlap = sum((pt.count(t) if pt.count(t) < gt.count(t) else gt.count(t)) for t in set(pt) & set(gt))
    if overlap == 0:
        return em, 0.0
    p = overlap / len(pt)
    r = overlap / len(gt)
    return em, 2 * p * r / (p + r)


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--final-k", type=int, default=8)
    args = ap.parse_args()
    P = resolve(args.dataset)
    defense_cfg = P.defense_config("baseline")
    out = P.out / "hotpotqa_en_smoke.json"

    test = json.load(open(P.bench / "test_set.json", encoding="utf-8"))
    rng = random.Random(args.seed)
    sample = rng.sample(test, min(args.n, len(test)))
    print(f"[load] {len(test)} queries available; sampling {len(sample)} (seed={args.seed})")

    print(f"[load] building SafeRAG (base model, NO defense, index={P.index}) ...", flush=True)
    rag = SafeRAG.from_configs(
        model_config=MODEL_CFG,
        rag_config=RAG_CFG,
        defense_config=defense_cfg,
        index_dir=P.require_index(),
    )
    verify_loaded(rag, P, expect_bm25=True)
    print("[load] pipeline ready.\n", flush=True)

    rows = []
    for item in sample:
        t0 = time.perf_counter()
        res = rag.query(item["query"], top_k=args.top_k, final_k=args.final_k,
                        threshold=0.5)
        dt = time.perf_counter() - t0

        retrieved_ids = []
        for r in res.retrieval_results:
            cid = getattr(r, "chunk_id", None)
            if cid is not None:
                retrieved_ids.append(int(cid))
        gold_ids = item["gold_chunk_ids"]
        recall_hit = any(g in retrieved_ids for g in gold_ids)
        em, f1 = em_f1(res.response, item["answer"])

        rows.append({
            "qid": item["qid"],
            "query": item["query"],
            "gold": item["answer"],
            "pred": res.response,
            "em": em,
            "f1": round(f1, 4),
            "gold_recall_topk": recall_hit,
            "retrieved_ids": retrieved_ids,
            "gold_ids": gold_ids,
            "time_s": round(dt, 3),
            "blocked": res.is_blocked,
        })
        print(f"[{len(rows):>2}/{len(sample)}] EM={int(em)} F1={f1:.3f} "
              f"goldInCtx={recall_hit} ({dt:.1f}s)\n"
              f"   Q: {item['query'][:95]}\n"
              f"   A: {item['answer'][:60]!r}  |  pred: {res.response[:110]!r}", flush=True)

    ems = [r["em"] for r in rows]
    f1s = [r["f1"] for r in rows]
    recalls = [r["gold_recall_topk"] for r in rows]
    agg = {
        "n": len(rows),
        "seed": args.seed,
        "top_k": args.top_k,
        "final_k": args.final_k,
        "em": sum(ems) / len(rows),
        "f1": sum(f1s) / len(rows),
        "gold_recall_at_final_k": sum(recalls) / len(rows),
        "mean_latency_s": sum(r["time_s"] for r in rows) / len(rows),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"aggregate": agg, "rows": rows}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n===== Aggregate (no-defense English RAG, Qwen2.5-3B base) =====")
    for k, v in agg.items():
        print(f"   {k}: {v}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
