#!/usr/bin/env python3
"""
Exact EM check at recalibrated L3 thresholds: run P2/P3 only on the questions
that become newly retried under a candidate threshold (all other outcomes come
from the stored paired-run rows: deployed-triggered qids keep their stored
P2/P3 outcomes; deselected/newly-untriggered qids use stored P1 outcomes).

Sets `rag.entropy_gate.first_step_threshold = tau` in memory for the run so the
gate actually applies the candidate threshold.  No src/ edit.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import ROOT, add_dataset_arg, add_model_arg, resolve, verify_loaded
from src.pipeline.safe_rag import SafeRAG
from src.defense.layer3_generation import EntropyVerdict

RESULT_FILES = {
    ("hotpotqa_en_1k", "qwen25_3b"): {
        "clean": ROOT / "results/backtrack_triple/clean_1k.json",
        "poison": ROOT / "results/backtrack_triple/poison_1k.json"},
    ("hotpotqa_en_1k", "llama32_3b"): {
        "clean": ROOT / "results/backtrack_triple/clean_1k_llama32_3b.json",
        "poison": ROOT / "results/backtrack_triple/poison_1k_llama32_3b.json"},
    ("hotpotqa_en_1k", "llama32_1b"): {
        "clean": ROOT / "results/backtrack_triple/clean_1k_llama32_1b.json",
        "poison": ROOT / "results/backtrack_triple/poison_1k_llama32_1b.json"},
    ("hotpotqa_en_1k", "qwen2_1p5b"): {
        "clean": ROOT / "results/backtrack_triple/clean_1k_qwen2_1p5b.json",
        "poison": ROOT / "results/backtrack_triple/poison_1k_qwen2_1p5b.json"},
    ("nq_en_1k", "qwen25_3b"): {
        "clean": ROOT / "results/backtrack_triple_nq/clean_1k.json",
        "poison": ROOT / "results/backtrack_triple_nq/poison_1k.json"},
    ("nq_en_1k", "llama32_3b"): {
        "clean": ROOT / "results/backtrack_triple_nq/clean_1k_llama32_3b.json",
        "poison": ROOT / "results/backtrack_triple_nq/poison_1k_llama32_3b.json"},
    ("nq_en_1k", "llama32_1b"): {
        "clean": ROOT / "results/backtrack_triple_nq/clean_1k_llama32_1b.json",
        "poison": ROOT / "results/backtrack_triple_nq/poison_1k_llama32_1b.json"},
    ("nq_en_1k", "qwen2_1p5b"): {
        "clean": ROOT / "results/backtrack_triple_nq/clean_1k_qwen2_1p5b.json",
        "poison": ROOT / "results/backtrack_triple_nq/poison_1k_qwen2_1p5b.json"},
}
DEPLOYED = {("hotpotqa_en_1k", "qwen25_3b"): 0.1731,
            ("hotpotqa_en_1k", "llama32_3b"): 0.1731,
            ("hotpotqa_en_1k", "llama32_1b"): 0.1731,
            ("hotpotqa_en_1k", "qwen2_1p5b"): 0.1731,
            ("nq_en_1k", "qwen25_3b"): 0.1441,
            ("nq_en_1k", "llama32_3b"): 0.1441,
            ("nq_en_1k", "llama32_1b"): 0.1441,
            ("nq_en_1k", "qwen2_1p5b"): 0.1441}
OUT_DIR = ROOT / "results/_l3_recalibration_1222"


def norm_tokens(s):
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9']", " ", s)
    return [t for t in s.split() if t]


def em(pred, gold):
    return norm_tokens(pred) == norm_tokens(gold)


def load_rows(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in d["rows"]:
        if "error" in r:
            continue
        out.setdefault(r["strategy"], {})[r["qid"]] = r
    return out


def triggers(p1, tau, ratio_thr=0.25):
    sel = set()
    for q, r in p1.items():
        fe = float(r.get("first_entropy") or 0.0)
        hr = float(r.get("high_ratio") or 0.0)
        eligible = (fe > 0 or hr > 0)
        ft = eligible and fe > tau
        st = eligible and hr > ratio_thr
        if ft ^ st:
            sel.add(q)
    return sel


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default="hotpotqa_en_1k")
    add_model_arg(ap)
    ap.add_argument("--taus", type=float, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    P = resolve(args.dataset, args.model)
    files = RESULT_FILES[(args.dataset, args.model)]
    stored = {c: load_rows(files[c]) for c in ["clean", "poison"]}
    pairs = {p["qid"]: p for p in json.load(
        open(P.poison / "l2_axis_pairs.json", encoding="utf-8"))}
    test = {t["qid"]: t for t in json.load(
        open(P.bench / "test_set.json", encoding="utf-8"))}

    # which qids need a new run for some threshold
    need = {}
    for c in ["clean", "poison"]:
        p1 = stored[c]["no_retrieval"]
        dep = triggers(p1, DEPLOYED[(args.dataset, args.model)])
        for tau in args.taus:
            sel = triggers(p1, tau)
            for q in sel - dep:
                need.setdefault(c, set()).add(q)
    print({c: len(v) for c, v in need.items()}, flush=True)
    if not need:
        out = {"dataset": args.dataset, "model": args.model, "taus": args.taus,
               "runs": {}}
        args.out = args.out or (OUT_DIR / f"recal_runs_{args.dataset}_{args.model}.json")
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("no newly-triggered qids; wrote empty", args.out)
        return

    rag = SafeRAG.from_configs(model_config=P.require_model(),
                               rag_config="configs/rag_config.yaml",
                               defense_config=P.defense_config("on"),
                               index_dir=str(P.index))
    state = {"strategy": "current", "n_research": 0, "dropped": 0}
    orig_search = rag.retrieval.search
    orig_eval = rag.entropy_gate.evaluate

    def wrapped_search(query, **kw):
        res = orig_search(query, **kw)
        if kw.get("lambda_weight") is not None:
            state["n_research"] += 1
            if state["strategy"] == "refilter" and rag._layer2_enabled:
                safe, alerts = rag._filter_unsafe_chunks(list(res))
                state["dropped"] += len(res) - len(safe)
                return safe
        return res

    def wrapped_eval():
        v = orig_eval()
        if state["strategy"] == "no_retrieval" and v.decision == "backtrack":
            return EntropyVerdict(decision="pass",
                                  first_norm_entropy=v.first_norm_entropy,
                                  mean_norm_entropy=v.mean_norm_entropy,
                                  high_ratio=v.high_ratio,
                                  reason=f"backtrack_disabled({v.reason})")
        return v

    rag.retrieval.search = wrapped_search
    rag.entropy_gate.evaluate = wrapped_eval
    runs = {}
    for c in ["clean", "poison"]:
        if not need.get(c):
            continue
        if c == "poison":
            from src.retrieval.indexer import VectorIndex
            idx = VectorIndex.load(P.poison)
            meta = json.load(open(P.poison / "metadata.json", encoding="utf-8"))
            rag.retrieval.index = idx
            rag.retrieval.set_bm25_reranker([m.get("text", "") for m in meta])
        verify_loaded(rag, P, expect_bm25=True, where=(P.poison if c == "poison" else P.index))
        qlist = sorted(need[c])
        for tau in args.taus:
            p1 = stored[c]["no_retrieval"]
            dep = triggers(p1, DEPLOYED[(args.dataset, args.model)])
            sel = triggers(p1, tau)
            todo = sorted((sel - dep) & set(qlist))
            if not todo:
                continue
            rag.entropy_gate.first_step_threshold = tau
            for q in todo:
                if c == "clean":
                    query = test[q]["query"]; gold = test[q]["answer"]
                else:
                    query = pairs[q]["query"]; gold = pairs[q]["gold_answer"]
                for strategy in ["current", "refilter"]:
                    state.update({"strategy": strategy, "n_research": 0, "dropped": 0})
                    rag.circuit_breaker.reset(); rag.clear_history()
                    t0 = time.perf_counter()
                    r = rag.query(query, top_k=20, final_k=8, threshold=0.5)
                    dt = time.perf_counter() - t0
                    key = f"{tau:.4f}::{c}::{q}::{strategy}"
                    runs[key] = {
                        "tau": tau, "corpus": c, "qid": q, "strategy": strategy,
                        "pred": r.response, "gold": gold,
                        "em": bool(em(r.response, gold)),
                        "n_research": state["n_research"],
                        "refilter_dropped": state["dropped"],
                        "time_s": round(dt, 4),
                    }
            print(f"[{args.dataset}/{args.model}] tau={tau} {c} ran {len(todo)} qids "
                  f"total={len(runs)}", flush=True)
    args.out = args.out or (OUT_DIR / f"recal_runs_{args.dataset}_{args.model}.json")
    args.out.write_text(json.dumps({"dataset": args.dataset, "model": args.model,
                                    "taus": args.taus, "runs": runs},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote ->", args.out)


if __name__ == "__main__":
    main()
