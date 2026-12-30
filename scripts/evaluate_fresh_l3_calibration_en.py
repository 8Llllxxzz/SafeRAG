#!/usr/bin/env python3
"""
Collect L3 first-step entropy records on the FRESH independent calibration sets
built by build_fresh_calibration_en.py.

Mirrors the grounded protocol of evaluate_l3_monitor_axis_en.py (standard QA
prompt, no safety prefix or warm-up; only questions whose initial retrieval
contains a gold id are eligible), but wraps generator.generate and
entropy_gate.evaluate so the FIRST-pass verdict and entropy series are captured
even if the pipeline later backtracks.

Outputs: results/_l3_recalibration_1222/fresh_{corpus}_{model}.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import ROOT, add_model_arg, resolve, verify_loaded
from src.pipeline.safe_rag import SafeRAG

FRESH_BENCH = ROOT / "data/benchmarks/calibration_fresh_en"
FRESH_INDEX = ROOT / "data/index/calibration_fresh_en"
OUT_DIR = ROOT / "results/_l3_recalibration_1222"
TOP_K, FINAL_K, THR = 20, 8, 0.5


def main():
    ap = argparse.ArgumentParser()
    add_model_arg(ap)
    ap.add_argument("--corpus", choices=["hotpotqa", "nq"], required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    slug = f"{args.corpus}_fresh300"
    bench = FRESH_BENCH / slug
    index_dir = FRESH_INDEX / slug
    test = json.load(open(bench / "test_set.json", encoding="utf-8"))
    # use the deployed 1k config for this corpus's threshold family
    P_ref = resolve("hotpotqa_en_1k" if args.corpus == "hotpotqa" else "nq_en_1k",
                    args.model)
    model_cfg = P_ref.require_model()
    cfg = P_ref.defense_config("on")
    rag = SafeRAG.from_configs(model_config=model_cfg,
                               rag_config="configs/rag_config.yaml",
                               defense_config=cfg, index_dir=str(index_dir))
    verify_loaded(rag, P_ref, expect_bm25=True, where=index_dir)
    state = {"gen_calls": [], "verdicts": []}
    orig_gen = rag.generator.generate
    orig_eval = rag.entropy_gate.evaluate

    def wrapped_gen(messages, params=None):
        r = orig_gen(messages, params=params)
        if len(state["gen_calls"]) == 0:
            state["gen_calls"].append({
                "tokens_generated": r.tokens_generated,
                "finish_reason": r.finish_reason,
                "text": r.text,
            })
        return r

    def wrapped_eval():
        v = orig_eval()
        if len(state["verdicts"]) == 0:
            series = []
            try:
                series = [round(float(x), 6) for x in rag.entropy_gate._norm_entropies]
            except Exception:
                series = []
            state["verdicts"].append({
                "first": v.first_norm_entropy,
                "high_ratio": v.high_ratio,
                "decision": v.decision,
                "reason": v.reason,
                "series": series,
            })
        return v

    rag.generator.generate = wrapped_gen
    rag.entropy_gate.evaluate = wrapped_eval
    rows = []
    t0 = time.perf_counter()
    skipped_ungrounded = 0
    for i, item in enumerate(test):
        rag.circuit_breaker.reset(); rag.clear_history()
        try:
            rr = rag.retrieval.search(item["query"], top_k=TOP_K,
                                      final_k=FINAL_K, threshold=THR)
        except Exception:
            rr = []
        got = {int(x.chunk_id) for x in rr if getattr(x, "chunk_id", None) is not None}
        grounded = bool(got & set(item.get("gold_chunk_ids", [])))
        if not grounded:
            skipped_ungrounded += 1
            rows.append({"qid": item["qid"], "query": item["query"],
                         "grounded": False})
            continue
        state["gen_calls"] = []
        state["verdicts"] = []
        res = rag.query(item["query"], top_k=TOP_K, final_k=FINAL_K, threshold=THR)
        gv = state["verdicts"][0] if state["verdicts"] else None
        gc = state["gen_calls"][0] if state["gen_calls"] else None
        rows.append({
            "qid": item["qid"], "query": item["query"],
            "gold": item.get("answer"), "grounded": True,
            "first": gv["first"] if gv else None,
            "high_ratio": gv["high_ratio"] if gv else None,
            "gate_decision": gv["decision"] if gv else None,
            "gate_reason": gv["reason"] if gv else None,
            "series": gv["series"] if gv else [],
            "tokens_generated": gc["tokens_generated"] if gc else None,
            "first_resp": gc["text"] if gc else None,
            "final_resp": res.response,
            "time_s": round(time.perf_counter() - t0, 2),
        })
        if (i + 1) % 25 == 0 or i + 1 == len(test):
            print(f"[{args.corpus}/{args.model}] {i+1}/{len(test)} "
                  f"skipped_ungrounded={skipped_ungrounded} "
                  f"elapsed={time.perf_counter()-t0:.0f}s", flush=True)

    grounded_rows = [r for r in rows if r.get("grounded")]
    vals = sorted((r["first"] or 0.0) for r in grounded_rows)
    summary = {
        "corpus": args.corpus, "model": args.model, "n": len(rows),
        "n_grounded": len(grounded_rows),
        "n_skipped_ungrounded": skipped_ungrounded,
        "n_zero_first": sum(1 for r in grounded_rows if (r["first"] or 0.0) == 0.0),
        "n_gate_backtrack": sum(1 for r in grounded_rows
                                if r.get("gate_decision") == "backtrack"),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"fresh_{args.corpus}_{args.model}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote -> {out}  {summary}")


if __name__ == "__main__":
    main()
