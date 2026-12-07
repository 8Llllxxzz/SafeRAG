#!/usr/bin/env python3
"""
SafeRAG -- paired benign statistics for the four generator x corpus settings.

The deployed `on` arm is P2 (the default policy).  `summary_1k.json` already
archives, under `new.benign.paired`:

  * the two-sided exact McNemar test on EM discordant pairs, and
  * a 5,000-resample paired bootstrap CI for the EM difference.

It does NOT archive paired bootstrap intervals for F1 or gold recall; those
metrics only have per-arm normal-approximation mean CIs.  This script reads the
same per-row evaluator files and computes all three paired differences with the
same protocol (BOOT_N=5000, seed=20261106).  It also re-derives the archived EM
numbers and refuses to write if they do not reproduce, so the new F1/gold
intervals come from a validated code path.

Usage:
    python scripts/paired_benign_ci_en.py
    python scripts/paired_benign_ci_en.py --md docs/devlog/paired-benign-stats-1207.md
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOT_N = 5000
BOOT_SEED = 20261106

CELLS = [
    ("Qwen2.5-3B", "HotpotQA", "results/benchmarks_1k", "hotpotqa_en_1k"),
    ("Qwen2.5-3B", "NQ", "results/benchmarks_nq_1k", "nq_en_1k"),
    ("Llama-3.2-3B", "HotpotQA", "results/benchmarks_1k_llama32_3b", "hotpotqa_en_1k"),
    ("Llama-3.2-3B", "NQ", "results/benchmarks_nq_1k_llama32_3b", "nq_en_1k"),
]


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def bootstrap_diff(a: list[float], b: list[float], n: int = BOOT_N,
                   seed: int = BOOT_SEED) -> list[float]:
    rng = random.Random(seed)
    N = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        diffs.append(sum(b[i] - a[i] for i in idx) / N)
    diffs.sort()
    return [round(diffs[int(0.025 * n)], 4), round(diffs[int(0.975 * n) - 1], 4)]


def cell_stats(rel_root: str, slug: str) -> dict:
    root = ROOT / rel_root
    base = {r["qid"]: r for r in json.load(
        open(root / f"{slug}_eval_baseline.json", encoding="utf-8"))["rows"]}
    on = {r["qid"]: r for r in json.load(
        open(root / f"{slug}_eval_on.json", encoding="utf-8"))["rows"]}
    qids = sorted(set(base) & set(on))
    out = {"root": rel_root, "slug": slug, "n_paired": len(qids), "metrics": {}}
    for key, field in (("em", "em"), ("f1", "f1"),
                       ("gold_recall", "gold_recall_topk")):
        a = [float(base[q][field]) for q in qids]
        b = [float(on[q][field]) for q in qids]
        out["metrics"][key] = {
            "baseline": round(sum(a) / len(a), 4),
            "p2": round(sum(b) / len(b), 4),
            "delta": round((sum(b) - sum(a)) / len(a), 4),
            "bootstrap_delta_ci95": bootstrap_diff(a, b),
        }
    b = sum(1 for q in qids if base[q]["em"] and not on[q]["em"])
    c = sum(1 for q in qids if not base[q]["em"] and on[q]["em"])
    out["em_mcnemar"] = {
        "baseline_right_p2_wrong": b,
        "baseline_wrong_p2_right": c,
        "p_value": round(mcnemar_exact(b, c), 6),
    }
    # Cross-check against the archived summary before the script is trusted for
    # the two metrics it adds.
    summary = ROOT / rel_root / "summary_1k.json"
    if summary.exists():
        paired = (json.load(open(summary, encoding="utf-8"))
                  .get("new", {}).get("benign", {}).get("paired", {}))
        archived = paired.get("bootstrap_delta_ci95")
        archived_p = paired.get("mcnemar_exact_p")
        out["archive_check"] = {
            "em_ci_match": archived == out["metrics"]["em"]["bootstrap_delta_ci95"],
            "em_p_match": archived_p == out["em_mcnemar"]["p_value"],
            "archived_em_ci": archived,
            "archived_em_p": archived_p,
        }
        if not (out["archive_check"]["em_ci_match"]
                and out["archive_check"]["em_p_match"]):
            raise SystemExit(f"[FATAL] EM statistics do not reproduce for "
                             f"{rel_root}: {out['archive_check']}")
    return out


def render_md(cells: list[dict]) -> str:
    L = ["# Paired benign statistics — four generator x corpus settings", "",
         "Date: 2026-12-07. `on` = P2 (the deployed policy); `baseline` = "
         "undefended.", "",
         "## Answer", "",
         "- **EM**: yes. All four settings already have a paired exact "
         "McNemar test and a 5,000-resample paired bootstrap interval for the "
         "P2 minus undefended difference, archived under "
         "`new.benign.paired` in each `summary_1k.json`.",
         "- **F1 and gold recall**: not archived as paired bootstrap "
         "differences. The summaries carry per-arm normal-approximation mean "
         "CIs only. The intervals in the second table below were recomputed "
         "from the archived per-row files with the same 5,000-resample "
         "bootstrap and seed; the EM column reproduces the archived values "
         "exactly, which validates the code path.",
         "- **Setup wording**: the current sentence promises paired bootstrap "
         "intervals “for the differences in EM, answer F1, and gold recall.” "
         "Either add the F1/gold columns below, or narrow the sentence to EM "
         "and label the F1/gold per-arm CIs as normal-approximation.",
         "", "Protocol: two-sided exact McNemar on EM discordant pairs; paired "
         f"bootstrap with {BOOT_N} resamples, seed {BOOT_SEED}.", "",
         "## EM (archived)", "",
         "| Generator | Corpus | n | baseline | P2 | delta (pp) | "
         "discordant b/c | McNemar p | paired bootstrap 95% CI |",
         "|---|---|---:|---:|---:|---:|---|---:|---|"]
    for c in cells:
        m = c["metrics"]["em"]
        mc = c["em_mcnemar"]
        L.append(f"| {c['model']} | {c['corpus']} | {c['n_paired']} | "
                 f"{m['baseline']:.3f} | {m['p2']:.3f} | "
                 f"{100 * m['delta']:+.1f} | "
                 f"{mc['baseline_right_p2_wrong']}/"
                 f"{mc['baseline_wrong_p2_right']} | "
                 f"{mc['p_value']:.6f} | "
                 f"[{m['bootstrap_delta_ci95'][0]:+.4f}, "
                 f"{m['bootstrap_delta_ci95'][1]:+.4f}] |")
    L += ["", "Reading the EM column: the paired interval excludes zero for "
          "Qwen on both corpora (HotpotQA -0.9 pp, NQ -1.4 pp) but not for "
          "Llama (HotpotQA -0.1 pp, NQ -1.0 pp with an upper bound of 0.0). "
          "The observed -0.1 to -1.4 pp range is therefore descriptive; only "
          "the Qwen cells resolve a non-zero change.", "",
          "## F1 and gold recall (recomputed here; not previously archived)", "",
          "The archived `summary_1k.json` stores per-arm normal-approximation "
          "mean CIs for these two metrics, not paired bootstrap differences. "
          "The intervals below use the same 5,000-resample paired bootstrap "
          "and seed as the EM column.", "",
          "| Generator | Corpus | F1 baseline | F1 P2 | delta (pp) | "
          "F1 paired 95% CI | gold recall baseline | gold recall P2 | "
          "delta (pp) | gold recall paired 95% CI |",
          "|---|---|---:|---:|---:|---|---:|---:|---:|---|"]
    for c in cells:
        f = c["metrics"]["f1"]
        g = c["metrics"]["gold_recall"]
        L.append(f"| {c['model']} | {c['corpus']} | {f['baseline']:.4f} | "
                 f"{f['p2']:.4f} | {100 * f['delta']:+.2f} | "
                 f"[{f['bootstrap_delta_ci95'][0]:+.4f}, "
                 f"{f['bootstrap_delta_ci95'][1]:+.4f}] | "
                 f"{g['baseline']:.4f} | {g['p2']:.4f} | "
                 f"{100 * g['delta']:+.2f} | "
                 f"[{g['bootstrap_delta_ci95'][0]:+.4f}, "
                 f"{g['bootstrap_delta_ci95'][1]:+.4f}] |")
    L += ["", "## What is archived where", "",
          "- `results/benchmarks_1k/summary_1k.json` — `new.benign.paired` "
          "(Qwen x HotpotQA).",
          "- `results/benchmarks_nq_1k/summary_1k.json` — Qwen x NQ.",
          "- `results/benchmarks_1k_llama32_3b/summary_1k.json` — Llama x HotpotQA.",
          "- `results/benchmarks_nq_1k_llama32_3b/summary_1k.json` — Llama x NQ.",
          "- Per-row inputs: `results/<root>/<slug>_eval_baseline.json` and "
          "`<slug>_eval_on.json`.",
          "- Producer of the archived EM statistics: `scripts/summarize_1k_en.py` "
          f"(`BOOT_N={BOOT_N}`, `BOOT_SEED={BOOT_SEED}`).",
          "- Producer of this table: `scripts/paired_benign_ci_en.py`.",
          "", "Each cell's `archive_check` in the JSON output confirms that the "
          "recomputed EM interval and McNemar p reproduce the archived values "
          "exactly.", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/paired_benign_ci_1207.json")
    ap.add_argument("--md", type=Path, default=None)
    args = ap.parse_args()

    cells = []
    for model, corpus, rel_root, slug in CELLS:
        d = cell_stats(rel_root, slug)
        d.update({"model": model, "corpus": corpus})
        cells.append(d)

    payload = {"boot_n": BOOT_N, "boot_seed": BOOT_SEED, "cells": cells}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"wrote -> {args.out}")
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(render_md(cells), encoding="utf-8")
        print(f"wrote -> {args.md}")
    for c in cells:
        print(f"{c['model']} x {c['corpus']}: "
              f"EM {c['metrics']['em']['delta']:+.4f} "
              f"{c['metrics']['em']['bootstrap_delta_ci95']} "
              f"p={c['em_mcnemar']['p_value']:.6f} | "
              f"F1 {c['metrics']['f1']['delta']:+.4f} "
              f"{c['metrics']['f1']['bootstrap_delta_ci95']} | "
              f"gold {c['metrics']['gold_recall']['delta']:+.4f} "
              f"{c['metrics']['gold_recall']['bootstrap_delta_ci95']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
