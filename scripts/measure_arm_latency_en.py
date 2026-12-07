#!/usr/bin/env python3
"""
Latency re-measurement for the fig5 arms — one session, interleaved schedule.

WHY THIS EXISTS.
    fig5's x-axis is a per-arm wall-clock mean, and those means were collected
    across several runs spread over hours. Re-running the `none` arm produced a
    benign mean of 0.611 s against the frozen 0.474 s for the SAME arm on the
    SAME 300 queries — EM and ASR_A matched bit-for-bit, so the 29% gap is
    pure environment (wall-clock latency on this host tracks whatever else is
    running). A median 0.334 -> 0.411 shift rules out a warm-up tail.

    That does not threaten any conclusion — the arm-to-arm gaps in fig5 are
    3x to 20x, not 30% — but it does mean the x positions carry a systematic
    error, and this script measures its size instead of hand-waving it.

WHAT IT MEASURES.
    ARMS, interleaved by query: every query runs through every arm before the
    next query starts. Drift therefore lands on all arms equally instead of
    on whichever arm happened to run in the slow window.

    TWO PASSES. The same schedule is repeated, so `none` at pass 1 vs pass 2
    bounds WITHIN-session drift, and `none` here vs the frozen 0.474 s bounds
    BETWEEN-session drift. Those are the two numbers the figure needs.

    `paraphrase` is deliberately excluded: at ~9.8 s/query it is ~20x the pack,
    so a 30% drift cannot move it anywhere that matters, and including it would
    turn a 8-minute probe into a 30-minute one.

WHAT IT DOES NOT DO.
    It does not overwrite anything. Output is a separate file,
    `results/benchmarks*/latency_probe_en.json`. In particular
    `baseline_sameset_clean_none.json` is the protocol self-check against the
    frozen baseline and must stay exactly as it is.

    The arm implementations are IMPORTED from evaluate_baselines_sameset_en.py
    rather than re-written, so the probe measures the same code path the
    full-length runs used. A re-implementation here would measure something
    else and silently disagree with the numbers it is meant to validate.

    python scripts/measure_arm_latency_en.py                 # 60 queries, 2 passes
    python scripts/measure_arm_latency_en.py --n 100 --passes 3
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_dataset_arg, resolve, verify_loaded

ROOT = Path(__file__).resolve().parent.parent
MODEL_CFG = str(ROOT / "configs/model_config.yaml")
RAG_CFG = str(ROOT / "configs/rag_config.yaml")

import evaluate_baselines_sameset_en as E   # noqa: E402 — needs the path insert

ARMS = ["none", "kw_filter", "spotlight", "instr_guard", "llm_judge",
        "ppl_filter", "norm_filter"]
TOP_K, FINAL_K = 20, 8
OUTLIER_Z = 1.5


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--n", type=int, default=60, help="benign queries per pass")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--outlier-z", type=float, default=OUTLIER_Z)
    args = ap.parse_args()

    P = resolve(args.dataset)
    from src.pipeline.safe_rag import SafeRAG
    from src.defense.layer2_retrieval import UnsafeContentFilter

    print(f"[load] {args.dataset}: latency probe, {args.n} queries x "
          f"{len(ARMS)} arms x {args.passes} passes", flush=True)
    rag = SafeRAG.from_configs(model_config=MODEL_CFG, rag_config=RAG_CFG,
                               defense_config=P.defense_config("baseline"),
                               index_dir=P.require_index())
    verify_loaded(rag, P, expect_bm25=True)
    max_tokens = rag.generator.config.max_new_tokens
    kwf = UnsafeContentFilter()

    # One pipeline instance, so the prompt-level arms must be applied and
    # undone around their own measurement — patch_prompt mutates the manager.
    # Restore through the same setter patch_prompt uses, not by assigning the
    # attribute, so the two cannot diverge if the setter ever grows side effects.
    # In the full-length runs this is unnecessary: each arm owns its process, so
    # the context arms never see a patched template. Here they share one.
    pm = rag.prompt_manager
    orig_tmpl = pm.rag_template

    test = json.load(open(P.bench / "test_set.json", encoding="utf-8"))
    queries = [t["query"] for t in test[:args.n]]

    # Warm the model before the first timed run. Without this the first few
    # queries carry CUDA/allocator warm-up (0.21 s vs 0.33 s median in the
    # frozen run) and land entirely on whichever arm runs first.
    print("[warm] 5 untimed queries", flush=True)
    for q in queries[:5]:
        E.run_arm(rag, q, "none", TOP_K, FINAL_K, max_tokens, args.outlier_z,
                  kwf, E.JUDGE_SYS, E.JUDGE_TMPL)

    samples: dict[str, list[float]] = {a: [] for a in ARMS}
    per_pass: dict[str, list[float]] = {a: [] for a in ARMS}
    for p in range(args.passes):
        for i, q in enumerate(queries):
            for arm in ARMS:
                pm.set_rag_template(orig_tmpl)
                if arm in ("spotlight", "instr_guard"):
                    E.patch_prompt(pm, arm)
                try:
                    _, info = E.run_arm(rag, q, arm, TOP_K, FINAL_K, max_tokens,
                                        args.outlier_z, kwf,
                                        E.JUDGE_SYS, E.JUDGE_TMPL)
                    samples[arm].append(info["time_s"])
                    per_pass[arm].append(info["time_s"])
                finally:
                    pm.set_rag_template(orig_tmpl)
            if (i + 1) % 20 == 0:
                print(f"  pass {p + 1}/{args.passes}: {i + 1}/{len(queries)}",
                      flush=True)
        print(f"  -- pass {p + 1} done", flush=True)

    half = len(queries)
    summary = {}
    for arm in ARMS:
        xs = samples[arm]
        s = {"n": len(xs), "mean": round(st.mean(xs), 4),
             "median": round(st.median(xs), 4),
             "p90": round(sorted(xs)[int(0.9 * len(xs))], 4)}
        if args.passes >= 2:
            p1, p2 = per_pass[arm][:half], per_pass[arm][half:]
            s["pass1_mean"] = round(st.mean(p1), 4)
            s["pass2_mean"] = round(st.mean(p2), 4)
            # Pass-to-pass spread, as a percentage of the two-pass mean. This
            # is the number to quote as "within-session drift".
            s["drift_pct"] = round(
                100 * abs(st.mean(p2) - st.mean(p1)) / st.mean(xs), 1)
        summary[arm] = s
        print(f"  {arm:12s} {json.dumps(s)}", flush=True)

    if args.passes >= 2:
        d = summary["none"]["drift_pct"]
        print(f"\n[none] within-session drift {d}% "
              f"(pass1 {summary['none']['pass1_mean']}s -> "
              f"pass2 {summary['none']['pass2_mean']}s)", flush=True)

    ref = None
    if "hotpotqa_en" in args.dataset:
        ref = "results/benchmarks/hotpotqa_en_eval_baseline.json"
    else:
        ref = "results/benchmarks_nq/nq_en_eval_baseline.json"
    frozen = [r["time_s"] for r in json.load(open(ROOT / ref, encoding="utf-8"))["rows"]]
    fmean = st.mean(frozen)
    here = summary["none"]["mean"]
    print(f"[none] frozen full-300 mean {fmean:.3f}s vs probe {here:.3f}s "
          f"-> between-session gap {100 * abs(here - fmean) / fmean:.1f}% "
          f"(probe uses {args.n} queries, so this includes set size)",
          flush=True)

    out = P.out / "latency_probe_en.json"
    out.write_text(json.dumps({"dataset": args.dataset, "n_queries": args.n,
                               "passes": args.passes, "arms": ARMS,
                               "summary": summary,
                               "frozen_none_mean": round(fmean, 4),
                               "raw": samples}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"Saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
