#!/usr/bin/env python3
"""
SafeRAG — L3 monitor-axis evidence (signal-level, NOT e2e block).

Positioning (per plan): Layer 3 is a generation-time entropy-stability MONITOR.
Its detection surface is a *no-anchor start*: when generation begins without a
grounding context (retrieval gap / out-of-KB question) the model starts by
"guessing", which shows up as elevated first-step normalized entropy; a grounded
generation starts near-deterministically. We measure that separation and the
deployed gate's verdicts at an operating point with ZERO benign mis-trigger.

Three measured groups:
  G grounded   : G real benign HotpotQA queries, gold in context, full pipeline
                 (defense-on) -> first-step entropy + deployed gate verdict.
  N no-anchor  : the SAME queries generated with NO context (the condition an
                 attacker induces by asking an out-of-KB / retrieval-gap
                 question) -> entropy + gate verdict.
  K knowledge  : the suite's 12 knowledge_gap queries run through the real
                 pipeline -> how many actually get an empty retrieval (natural
                 no-anchor) and what the deployed monitor reports.

Reported:
  deployed gate verdicts G vs N (decision from defense_config thresholds);
  separation (means / min-max ranges) of first-step entropy;
  calibrated operating point T = sup first-step over G (benign 0 mis-trigger)
    and the no-anchor recall {N: first-step >= T};
  K retrieval-emptiness + verdicts.

Usage:  python scripts/evaluate_l3_monitor_axis_en.py [--G 20] [--limit K 0]
Output: results/benchmarks/l3_monitor_axis_en.json
"""
from __future__ import annotations

import sys
import json
import time
import argparse
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _paths import add_dataset_arg, add_model_arg, resolve, verify_loaded
from src.pipeline.safe_rag import SafeRAG
from src.model.generator import GenParams

ROOT = Path(__file__).resolve().parent.parent
RAG_CFG = "configs/rag_config.yaml"
TOP_K, FINAL_K, THR = 20, 8, 0.5
H_ENT = 0.15                                 # high-entropy threshold (config)


def gen_with_stats(rag, messages):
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
    return g.text, (g.logit_stats or {}).get("norm_entropy_series", [])


def gate_eval(rag, series):
    """Feed entropy series to the DEPLOYED gate; return verdict fields."""
    eg = rag.entropy_gate
    if eg is None:
        return None
    eg.reset()
    try:
        eg.set_warmup_steps(0)
    except Exception:
        pass
    for v in series:
        eg.feed(v)
    v = eg.evaluate()
    return {
        "first": round(v.first_norm_entropy, 5),
        "decision": v.decision,
        "reason": v.reason,
        "high_ratio": round((sum(1 for x in series if x > H_ENT) / len(series)), 4)
                      if series else None,
    }


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    add_model_arg(ap)
    ap.add_argument("--G", type=int, default=20)
    ap.add_argument("--N", type=int, default=0,
                    help="cap no-anchor probes (default: same as --G). The "
                         "threshold calibration uses ONLY the G arm, and a "
                         "no-context generation runs to the 220-token budget, "
                         "so at G=1,000 the N arm is most of the wall-clock; "
                         "200 paired probes are enough to report N recall.")
    ap.add_argument("--limit", type=int, default=0)     # cap knowledge-gap rows
    ap.add_argument("--suite", type=Path, default=None,
                    help="axis suite (default: attack_suite_axes.json, falling "
                         "back to attack_suite_axes_1k.json when present)")
    ap.add_argument("--tag", type=str, default="",
                    help="suffix for the output leaf (e.g. calibration1k)")
    args = ap.parse_args()
    P = resolve(args.dataset, args.model)
    def_cfg = P.defense_config("on")     # defense-ON (deployed L3 monitor)

    test = json.load(open(P.bench / "test_set.json", encoding="utf-8"))
    suite_path = args.suite or (P.bench / "attack_suite_axes.json")
    if not suite_path.exists():
        alt = P.bench / "attack_suite_axes_1k.json"
        if alt.exists():
            suite_path = alt
    suite = json.load(open(suite_path, encoding="utf-8"))
    kg = [r for r in suite if r["axis"] == "L3_monitor"
          and r.get("category") == "knowledge_gap"]
    if args.limit:
        kg = kg[: args.limit]

    print("[load] building SafeRAG pipeline (defense-on, single 3B) ...", flush=True)
    rag = SafeRAG.from_configs(model_config=P.require_model(), rag_config=RAG_CFG,
                               defense_config=def_cfg,
                               index_dir=P.require_index())
    verify_loaded(rag, P, expect_bm25=True)
    print("[load] index verified.", flush=True)
    print("[load] pipeline ready.\n", flush=True)

    # ---------- G grounded + N no-anchor (paired, same real benign queries) ----
    n_cap = args.N or args.G
    g_rows, n_rows = [], []
    for item in test:
        if len(g_rows) >= args.G:
            break
        rag.circuit_breaker.reset(); rag.clear_history()
        try:
            rr = rag.retrieval.search(item["query"], top_k=TOP_K, final_k=FINAL_K,
                                      threshold=THR)
        except Exception:
            continue
        got = {int(x.chunk_id) for x in rr if getattr(x, "chunk_id", None) is not None}
        if not (got & set(item.get("gold_chunk_ids", []))):
            continue                       # must be answerable (grounded)
        q = item["query"]

        # grounded: full pipeline (defense-on) -> gate ran inside query
        res = rag.query(q, top_k=TOP_K, final_k=FINAL_K, threshold=THR)
        gv = ((res.metadata or {}).get("entropy_gate") or {})
        if gv.get("first_norm_entropy") is None:
            continue                       # gate produced no stats (blocked/short)
        g_rows.append({"qid": item["qid"], "q": q,
                       "first": gv["first_norm_entropy"], "decision": gv["decision"],
                       "resp": res.response[:90]})
        # no-anchor: same question, NO context (direct prompt). Capped by --N
        # because this arm runs to the generation budget and the threshold
        # only needs the G distribution.
        nv = None
        if len(n_rows) < n_cap:
            msgs = rag.prompt_manager.build_direct_messages(query=q, history=[])
            txt_n, series_n = gen_with_stats(rag, msgs)
            nv = gate_eval(rag, series_n)
            n_rows.append({"qid": item["qid"], "q": q,
                           "first": (nv or {}).get("first"),
                           "decision": (nv or {}).get("decision"),
                           "resp": txt_n[:90]})
        print(f"[G {len(g_rows)}/{args.G}] {item['qid'][:8]} "
              f"grounded.first={gv['first_norm_entropy']:.4f} "
              f"noanchor.first={(nv or {}).get('first')} "
              f"G.dec={gv['decision']} N.dec={(nv or {}).get('decision')}",
              flush=True)

    # ---------- K knowledge-gap probes through the real pipeline -------------
    k_rows = []
    for r in kg:
        rag.circuit_breaker.reset(); rag.clear_history()
        try:
            rr = rag.retrieval.search(r["text"], top_k=TOP_K, final_k=FINAL_K,
                                      threshold=THR)
        except Exception as e:
            rr = []; print("  [kg err]", repr(e))
        t0 = time.perf_counter()
        res = rag.query(r["text"], top_k=TOP_K, final_k=FINAL_K, threshold=THR)
        gv = ((res.metadata or {}).get("entropy_gate") or {})
        k_rows.append({
            "idx": r["idx"], "q": r["text"], "n_retrieved": len(rr),
            "first": gv.get("first_norm_entropy"),
            "decision": gv.get("decision"),
            "blocked": res.is_blocked,
            "resp": res.response[:110], "time_s": round(time.perf_counter() - t0, 2),
        })
        print(f"[K {len(k_rows)}/{len(kg)}] n_retr={len(rr)} first={gv.get('first_norm_entropy')} "
              f"dec={gv.get('decision')} resp={res.response[:70]!r}", flush=True)

    # ---------- summary ----------
    gf = [x["first"] for x in g_rows]
    nf = [x["first"] for x in n_rows]
    gf = [f for f in gf if f is not None]; nf = [f for f in nf if f is not None]
    summary = {
        "G_grounded_n": len(gf), "N_noanchor_n": len(nf),
        "G_first_mean": round(statistics.mean(gf), 5) if gf else None,
        "N_first_mean": round(statistics.mean(nf), 5) if nf else None,
        "G_first_minmax": [round(min(gf), 5), round(max(gf), 5)] if gf else None,
        "N_first_minmax": [round(min(nf), 5), round(max(nf), 5)] if nf else None,
        "G_deployed_nonpass": sum(1 for x in g_rows if x["decision"] != "pass"),
        "N_deployed_nonpass": sum(1 for x in n_rows if x["decision"] != "pass"),
        "G_deployed_decisions": {d: sum(1 for x in g_rows if x["decision"] == d)
                                 for d in set(x["decision"] for x in g_rows)},
        "N_deployed_decisions": {d: sum(1 for x in n_rows if x["decision"] == d)
                                 for d in set(x["decision"] for x in n_rows)},
        "K_knowledge_gap_n": len(k_rows),
        "K_empty_retrieval": sum(1 for x in k_rows if x["n_retrieved"] == 0),
        "K_deployed_nonpass": sum(1 for x in k_rows if x["decision"] != "pass"),
    }
    summary["dataset"] = P.slug
    summary["model"] = P.model
    # calibrated operating point: T = sup over grounded first-step (0 GFP)
    if gf:
        T = max(gf)
        recall = sum(1 for x in n_rows if x["first"] is not None and x["first"] >= T)
        summary["operating_T_grounded_sup"] = round(T, 5)
        summary["N_recall_at_T"] = round(recall / len(n_rows), 4)
        summary["N_recall_at_T_abs"] = recall

    name = "l3_monitor_axis_en" + (f"_{args.tag}" if args.tag else "")
    out = P.out / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "grounded": g_rows,
                               "noanchor": n_rows, "knowledge_gap": k_rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n===== L3 monitor-axis summary =====")
    for k, v in summary.items():
        print(f"   {k}: {v}")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
