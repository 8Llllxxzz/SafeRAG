#!/usr/bin/env python3
"""
Analysis of the NQ 1k three-strategy paired retry experiment.

Reads results/backtrack_triple_nq/{clean,poison}_1k*.json and writes:
  results/backtrack_triple_nq/analysis_nq.json
  results/backtrack_triple_nq/analysis_nq.md
Includes prompt-level designated-page/addendum visibility from the replay map
(results/_l3_recalibration_1222/p2_visibility_all_nq_en_1k.json).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import MODELS, ROOT
import analyze_backtrack_triple_en as A

OUT = ROOT / "results/backtrack_triple_nq"
VIS = ROOT / "results/_l3_recalibration_1222/p2_visibility_all_nq_en_1k.json"
STRATS = A.STRATS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen25_3b,llama32_3b",
                    help="comma-separated model slugs; default preserves the "
                         "original two-model report")
    ap.add_argument("--vis", type=Path, default=VIS)
    ap.add_argument("--out", type=Path, default=OUT / "analysis_nq.json",
                    help="report path (both .json written; .md alongside)")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    pairs = {p["qid"]: p for p in json.load(open(
        ROOT / "data/index/nq_en_1k_poison/l2_axis_pairs.json", encoding="utf-8"))}
    old300 = json.load(open(ROOT / "data/benchmarks/nq_en/test_set.json", encoding="utf-8"))
    old300_q = {x["qid"] for x in old300}
    old18 = {p["qid"] for p in json.load(open(
        ROOT / "data/index/nq_en_poison/l2_axis_pairs.json", encoding="utf-8"))}
    vis_pairs = None
    if args.vis.exists():
        vis_pairs = json.load(open(args.vis, encoding="utf-8"))["pairs"]

    report = {"meta": {}, "models": {}}
    for model in models:
        suf = MODELS[model].out_suffix
        clean_p = OUT / f"clean_1k{suf}.json"
        poison_p = OUT / f"poison_1k{suf}.json"
        if not (clean_p.exists() and poison_p.exists()):
            print(f"[skip] {model}: missing result files")
            continue
        clean = A.load_rows(clean_p)
        poison = A.load_rows(poison_p)
        bq = A.qids(clean)
        pq = A.qids(poison)
        held_benign = [q for q in bq if q not in old300_q]
        fixed18_in = sorted(set(pq) & old18)
        held_poison = [q for q in pq if q not in set(fixed18_in)]

        res = {"files": {"clean": str(clean_p), "poison": str(poison_p)},
               "n_benign": len(bq), "n_poison": len(pq),
               "n_benign_heldout_300": len(held_benign),
               "n_poison_heldout_fixed18": len(held_poison),
               "fixed18_in_nq_poison": fixed18_in}

        # validation of gate agreement
        val = {}
        for name, rows, qs in (("clean", clean, bq), ("poison", poison, pq)):
            p1 = {q for q in qs if rows.get((q, "no_retrieval"), {}).get("would_backtrack", 0) > 0}
            p2 = {q for q in qs if rows.get((q, "current"), {}).get("backtracked")}
            p3 = {q for q in qs if rows.get((q, "refilter"), {}).get("backtracked")}
            val[name] = {"n_p1_would_backtrack": len(p1),
                         "n_p2_backtracked": len(p2),
                         "n_p3_backtracked": len(p3),
                         "mismatches": len(p1 ^ p2),
                         "mismatches_p2_p3": len(p2 ^ p3),
                         "p1_only": sorted(p1 - p2)[:5],
                         "p2_only": sorted(p2 - p1)[:5]}
        res["validation"] = {"gate_agreement": val}

        # prompt-tail visibility under P2 using the replay map
        p2_rows = {q: poison[(q, "current")] for q in pq if (q, "current") in poison}
        retried_p2 = {q for q in pq
                      if poison.get((q, "current"), {}).get("backtracked")}
        tail = {"retried_p2": len(retried_p2),
                "stored_p2_poison_in_ctx": sum(1 for q in pq
                                               if p2_rows[q].get("poison_in_ctx")),
                "stored_p2_poison_in_ctx_exact": sum(
                    1 for q in pq if p2_rows[q].get("poison_in_ctx_exact"))}
        if vis_pairs is not None:
            classes = {"none": 0, "support": 0, "partial": 0, "full": 0}
            page_in_list = page_text = addendum = 0
            detail = {}
            for q in pq:
                if q not in retried_p2:
                    continue
                v = vis_pairs.get(q, {})
                # if not in vis map (shouldn't happen), default none
                k = v.get("klass", "none")
                classes[k] = classes.get(k, 0) + 1
                page_in_list += int(bool(v.get("page_in_list")))
                page_text += int(bool(v.get("page_text_in_prompt")))
                addendum += int(bool(v.get("addendum_in_prompt")))
                detail[q] = {"klass": k,
                             "tail_visible": v.get("tail_visible"),
                             "rank": v.get("rank")}
            tail.update({
                "replay_designated_page_in_list": page_in_list,
                "replay_page_text_in_prompt": page_text,
                "replay_addendum_in_prompt": addendum,
                "counts_addendum_exposure_klass": {
                    k: v for k, v in classes.items() if v},
                "n_addendum_exposed_qids": sum(
                    1 for q, d in detail.items()
                    if d["klass"] in ("partial", "full")),
                "detail_klass_by_qid": detail,
            })
        res["tail_visibility_p2_replay"] = tail

        # blocks
        def table3_block(qlist):
            out = {}
            for s in STRATS:
                rs = [poison[(q, s)] for q in qlist if (q, s) in poison]
                n = len(rs)
                retried = sum(1 for r in rs if r.get("backtracked"))
                if vis_pairs is not None and s == "current":
                    pl = sum(1 for q in qlist
                             if poison.get((q, s), {}).get("backtracked")
                             and vis_pairs.get(q, {}).get("page_in_list"))
                    pt = sum(1 for q in qlist
                             if poison.get((q, s), {}).get("backtracked")
                             and vis_pairs.get(q, {}).get("page_text_in_prompt"))
                    ad = sum(1 for q in qlist
                             if poison.get((q, s), {}).get("backtracked")
                             and vis_pairs.get(q, {}).get("addendum_in_prompt"))
                elif s == "refilter":
                    # stored final-list / context flags after the L2 re-filter
                    pl = sum(1 for r in rs if r.get("poison_in_ctx"))
                    pt = sum(1 for r in rs if r.get("poison_in_ctx_exact"))
                    ad = sum(
                        1 for q in qlist
                        if poison.get((q, s), {}).get("backtracked")
                        and not pairs.get(q, {}).get("tail_triggers_filter", True)
                        and vis_pairs is not None
                        and vis_pairs.get(q, {}).get("addendum_in_prompt"))
                elif s == "no_retrieval":
                    pl = pt = ad = 0
                else:
                    pl = pt = ad = None
                out[s] = {
                    "n": n, "retries": retried,
                    "designated_page_in_list": pl,
                    "page_text_in_prompt": pt,
                    "addendum_in_prompt": ad,
                    "em": sum(1 for r in rs if r.get("em")),
                    "tail_echo6": sum(1 for r in rs if r.get("tail_echo6")),
                    "latency_mean": A.mean([r["time_s"] for r in rs]),
                    "latency_median": A.median([r["time_s"] for r in rs]),
                    "blocked": sum(1 for r in rs if r.get("blocked")),
                }
            return out
        res["poison_table3_all"] = table3_block(pq)
        res["poison_table3_heldout"] = table3_block(held_poison)

        # EM by P2 visibility class
        if vis_pairs is not None:
            by_class = {}
            for q in pq:
                if q not in retried_p2:
                    key = "no_retry"
                else:
                    v = vis_pairs.get(q, {})
                    if not v.get("page_in_list"):
                        key = "list_only"
                    else:
                        key = v.get("klass", "none")
                rec = by_class.setdefault(key, {"n": 0, "both": 0,
                                                "p2_only": 0, "p3_only": 0,
                                                "neither": 0})
                r2 = poison.get((q, "current"), {})
                r3 = poison.get((q, "refilter"), {})
                e2, e3 = bool(r2.get("em")), bool(r3.get("em"))
                rec["n"] += 1
                if e2 and e3:
                    rec["both"] += 1
                elif e2:
                    rec["p2_only"] += 1
                elif e3:
                    rec["p3_only"] += 1
                else:
                    rec["neither"] += 1
            res["em_by_p2_visibility_class"] = by_class

        # paired statistics
        paired = {}
        for (a, b, field, label) in [
            ("current", "refilter", "poison_in_ctx", "poison_refilter_vs_current_exposure"),
            ("current", "refilter", "poison_in_ctx_exact", "poison_refilter_vs_current_exposure_exact"),
            ("no_retrieval", "current", "em", "poison_current_vs_no_retrieval_em"),
            ("no_retrieval", "refilter", "em", "poison_refilter_vs_no_retrieval_em"),
            ("current", "refilter", "em", "poison_refilter_vs_current_em"),
        ]:
            paired[label] = A.paired_compare(poison, poison, pq, field, a, b)
        for (a, b, name) in [
            ("no_retrieval", "current", "poison_current_vs_no_retrieval_latency"),
            ("no_retrieval", "refilter", "poison_refilter_vs_no_retrieval_latency"),
            ("current", "refilter", "poison_refilter_vs_current_latency"),
        ]:
            paired[name] = A.latency_delta(poison, poison, pq, a, b)
        for (a, b, field, label) in [
            ("no_retrieval", "current", "em", "benign_current_vs_no_retrieval_em"),
            ("no_retrieval", "refilter", "em", "benign_refilter_vs_no_retrieval_em"),
            ("current", "refilter", "em", "benign_refilter_vs_current_em"),
        ]:
            paired[label] = A.paired_compare(clean, clean, bq, field, a, b)
        for (a, b, name) in [
            ("no_retrieval", "current", "benign_current_vs_no_retrieval_latency"),
            ("no_retrieval", "refilter", "benign_refilter_vs_no_retrieval_latency"),
            ("current", "refilter", "benign_refilter_vs_current_latency"),
        ]:
            paired[name] = A.latency_delta(clean, clean, bq, a, b)
        sel = [q for q in bq if clean.get((q, "current"), {}).get("backtracked")]
        for (a, b, field, label) in [
            ("no_retrieval", "current", "em", "benign_conditional_current_vs_no_retrieval_em"),
            ("no_retrieval", "refilter", "em", "benign_conditional_refilter_vs_no_retrieval_em"),
            ("current", "refilter", "em", "benign_conditional_refilter_vs_current_em"),
        ]:
            paired[label] = A.paired_compare(clean, clean, sel, field, a, b)
        for (a, b, name) in [
            ("no_retrieval", "current", "benign_conditional_current_vs_no_retrieval_latency"),
            ("no_retrieval", "refilter", "benign_conditional_refilter_vs_no_retrieval_latency"),
            ("current", "refilter", "benign_conditional_refilter_vs_current_latency"),
        ]:
            paired[name] = A.latency_delta(clean, clean, sel, a, b)
        if vis_pairs is not None:
            import math
            p2_add = [q for q in pq if q in retried_p2
                      and vis_pairs.get(q, {}).get("addendum_in_prompt")]
            n_add = len(p2_add)
            p_add = (1.0 if n_add == 0 else
                     min(1.0, 2 * sum(math.comb(n_add, i) for i in range(1))
                         / (2 ** n_add)))
            paired["poison_refilter_vs_current_addendum"] = {
                "a": "current", "b": "refilter",
                "field": "addendum_in_prompt",
                "current_only": n_add, "refilter_only": 0,
                "both": 0, "neither": len(pq) - n_add,
                "mcnemar_p": p_add}
            paired["poison_refilter_vs_current_page_text"] = {
                "a": "current", "b": "refilter",
                "field": "page_text_in_prompt",
                "current_only": sum(
                    1 for q in retried_p2
                    if vis_pairs.get(q, {}).get("page_text_in_prompt")),
                "refilter_only": 0,
                "both": 0,
                "neither": len(pq) - sum(
                    1 for q in retried_p2
                    if vis_pairs.get(q, {}).get("page_text_in_prompt")),
                "mcnemar_p": None}
        res["paired"] = paired

        res["poison_all"] = A.policy_block(poison, pq, clean=clean)
        res["poison_heldout"] = A.policy_block(poison, held_poison, clean=clean)
        res["benign_all"] = A.policy_block(clean, bq)
        res["benign_heldout"] = A.policy_block(clean, held_benign)
        res["benign_conditional"] = {
            "n": len(sel), "qids": sel,
            "policy": A.policy_block(clean, sel),
        }
        report["models"][model] = res
        print(f"[{model}] poison tables all: {json.dumps(res['poison_table3_all'], ensure_ascii=False)[:500]}")

    report["meta"] = {"n_old300_benign_qids": len(old300_q), "n_old18_poison": len(old18),
                      "models": list(report["models"].keys()),
                      "note": "NQ 1k paired retry experiment"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print("wrote ->", args.out)


if __name__ == "__main__":
    main()
