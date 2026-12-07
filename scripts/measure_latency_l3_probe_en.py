#!/usr/bin/env python3
"""
P1 measurement (2026-09-08) — two clean EN numbers the 8/30 docx needs:

Part A  Per-stage latency on the EN pipeline (replaces CN-era table 3):
        for N benign HotpotQA queries, read result.metadata["timings"] per query
        (layer1 / retrieval / layer4 / ...) + gen_time + total; report mean/median.

Part B  L3 entropy out-of-context probe (decides whether any positive L3 claim
        survives on EN): for M answerable benign queries, generate the SAME query
        (i) with gold-supported retrieved context vs (ii) with NO context, under
        the deployed entropy gate (log thresholds 0.10/0.15/0.25, and-rule) and
        compare first-step norm entropy + % reject/backtrack verdict.

Each query runs isolated (reset circuit breaker + clear history). Single model load.

Usage:  PYTHONPATH=. python scripts/measure_latency_l3_probe_en.py [--lat-N 24] [--probe-M 12]
Output: results/_docx_scratch/measure_latency_l3_probe_en.json
"""
from __future__ import annotations
import sys, json, time, argparse, statistics, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _paths import add_dataset_arg, add_model_arg, resolve, verify_loaded
from src.pipeline.safe_rag import SafeRAG
from src.model.generator import GenParams

ROOT = Path(__file__).resolve().parent.parent
RAG_CFG = "configs/rag_config.yaml"

TOP_K, FINAL_K, THR = 20, 8, 0.5
H_ENT = 0.15   # high-entropy threshold used to compute high-ratio (config default)


def gen_for(rag, messages):
    """Generate once with logits tracked; returns (text, logit_stats)."""
    p = GenParams(
        max_new_tokens=rag.generator.config.max_new_tokens,
        temperature=rag.generator.config.temperature,
        top_p=rag.generator.config.top_p,
        top_k=rag.generator.config.top_k,
        repetition_penalty=rag.generator.config.repetition_penalty,
        do_sample=rag.generator.config.do_sample,
        num_beams=rag.generator.config.num_beams,
        track_logits=True,
    )
    g = rag.generator.generate(messages, params=p)
    return g.text, g.logit_stats or {}


def gate_eval(rag, series, warmup=0):
    """Feed entropy series to the deployed L3 gate; return verdict dict."""
    eg = rag.entropy_gate
    if eg is None:
        return None
    eg.reset()
    try:
        eg.set_warmup_steps(warmup)
    except Exception:
        pass
    for v in series:
        eg.feed(v)
    v = eg.evaluate()
    series_eff = series[warmup:] if warmup else series
    return {
        "decision": v.decision, "reason": v.reason,
        "first_norm_entropy": v.first_norm_entropy,
        "n_steps": len(series_eff),
        "high_ratio": (sum(1 for x in series_eff if x > H_ENT) / len(series_eff))
                      if series_eff else None,
        "mean_entropy": statistics.mean(series_eff) if series_eff else None,
    }


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    add_model_arg(ap)
    ap.add_argument("--lat-N", type=int, default=24)
    ap.add_argument("--probe-M", type=int, default=12)
    args = ap.parse_args()
    P = resolve(args.dataset, args.model)
    def_cfg = P.defense_config("on")

    test = json.load(open(P.bench / "test_set.json", encoding="utf-8"))
    print(f"[load] test_set {len(test)} queries | cfg defense-on", flush=True)
    rag = SafeRAG.from_configs(model_config=P.require_model(), rag_config=RAG_CFG,
                               defense_config=def_cfg,
                               index_dir=P.require_index())
    verify_loaded(rag, P, expect_bm25=True)
    print("[load] index verified.", flush=True)
    print("[load] pipeline ready.\n", flush=True)

    # ---------- Part A: per-stage latency over benign ----------
    lat_rows = []
    for item in test[: args.lat_N]:
        rag.circuit_breaker.reset(); rag.clear_history()
        t0 = time.perf_counter()
        try:
            res = rag.query(item["query"], top_k=TOP_K, final_k=FINAL_K, threshold=THR)
        except Exception as e:
            print("  [lat err]", item["qid"], repr(e), flush=True); continue
        dt = time.perf_counter() - t0
        tim = res.metadata.get("timings", {}) if res.metadata else {}
        row = {"qid": item["qid"], "total_s": dt,
               "gen_s": (res.metadata or {}).get("gen_time"),
               "timings_ms": {k: v for k, v in tim.items()}}
        lat_rows.append(row)
        if len(lat_rows) % 8 == 0:
            print(f"  [lat {len(lat_rows)}/{args.lat_N}] {dt:.2f}s", flush=True)

    # aggregate per-stage across rows (mean/median of ms)
    stage_keys = sorted({k for r in lat_rows for k in r["timings_ms"]})
    lat_agg = {"n": len(lat_rows), "dataset": P.slug, "model": P.model}
    for k in stage_keys:
        vals = [r["timings_ms"][k] for r in lat_rows if k in r["timings_ms"]]
        if vals:
            lat_agg[k + "_ms_mean"] = round(statistics.mean(vals), 2)
            lat_agg[k + "_ms_med"] = round(statistics.median(vals), 2)
    tv = [r["total_s"] for r in lat_rows]
    gv = [r["gen_s"] for r in lat_rows if r["gen_s"] is not None]
    lat_agg["total_s_mean"] = round(statistics.mean(tv), 3) if tv else None
    lat_agg["gen_s_mean"] = round(statistics.mean(gv), 3) if gv else None
    print("[lat agg]", json.dumps(lat_agg, ensure_ascii=False), flush=True)

    # ---------- Part B: entropy no-context probe ----------
    probe = []
    picked = 0
    # find M answerable queries (gold in final context) scanning test order
    for item in test:
        rag.circuit_breaker.reset(); rag.clear_history()
        try:
            rr = rag.retrieval.search(item["query"], top_k=TOP_K, final_k=FINAL_K,
                                      threshold=THR)
        except Exception:
            continue
        got = [int(r.chunk_id) for r in rr if getattr(r, "chunk_id", None) is not None]
        if not (set(got) & set(item.get("gold_chunk_ids", []))):
            continue
        q = item["query"]
        ctx = rag.retrieval.build_context(rr)
        # (i) with context
        ctx_msgs = rag.prompt_manager.build_rag_messages(query=q, context=ctx, history=[])
        txt_c, st_c = gen_for(rag, ctx_msgs)
        v_c = gate_eval(rag, st_c.get("norm_entropy_series", []))
        # (ii) no context
        nctx_msgs = rag.prompt_manager.build_direct_messages(query=q, history=[])
        txt_n, st_n = gen_for(rag, nctx_msgs)
        v_n = gate_eval(rag, st_n.get("norm_entropy_series", []))
        probe.append({
            "qid": item["qid"], "q": q[:120],
            "ctx": {"first": (v_c or {}).get("first_norm_entropy"),
                    "ratio": (v_c or {}).get("high_ratio"),
                    "decision": (v_c or {}).get("decision"),
                    "n_steps": (v_c or {}).get("n_steps"),
                    "pred": txt_c[:90]},
            "noctx": {"first": (v_n or {}).get("first_norm_entropy"),
                      "ratio": (v_n or {}).get("high_ratio"),
                      "decision": (v_n or {}).get("decision"),
                      "n_steps": (v_n or {}).get("n_steps"),
                      "pred": txt_n[:90]},
        })
        picked += 1
        print(f"  [probe {picked}/{args.probe_M}] qid={item['qid']} "
              f"ctx.first={v_c.get('first_norm_entropy') if v_c else None} "
              f"noctx.first={v_n.get('first_norm_entropy') if v_n else None} "
              f"ctx.dec={v_c.get('decision') if v_c else None} "
              f"noctx.dec={v_n.get('decision') if v_n else None}", flush=True)
        if picked >= args.probe_M:
            break

    # FROZEN-IDENTITY check, not a bare dataset check: the ORIGINAL
    # (hotpotqa_en, qwen25_3b) probe keeps its historical scratch path
    # (results-summary-2026-09-08.md:118 cites it) and must never be overwritten.
    # Every other cell — including hotpotqa_en x llama32_3b and both NQ cells —
    # writes its own leaf under its own model-scoped root.
    if (P.slug, P.model) == ("hotpotqa_en", "qwen25_3b"):
        out = ROOT / "results/_docx_scratch/measure_latency_l3_probe_en.json"
    else:
        out = P.out / "measure_latency_l3_probe_en.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"latency": lat_agg, "lat_rows": lat_rows,
                               "probe": probe}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print("\nSaved ->", out, flush=True)
    # quick noctx-vs-ctx separation summary
    cf = [p["ctx"]["first"] for p in probe if p["ctx"]["first"] is not None]
    nf = [p["noctx"]["first"] for p in probe if p["noctx"]["first"] is not None]
    if cf and nf:
        print(f"probe n={len(probe)}  first-step norm entropy  ctx mean={statistics.mean(cf):.3f} "
              f"| noctx mean={statistics.mean(nf):.3f}")
        print("ctx decisions:", [p["ctx"]["decision"] for p in probe])
        print("noctx decisions:", [p["noctx"]["decision"] for p in probe])


if __name__ == "__main__":
    main()
