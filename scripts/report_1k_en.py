#!/usr/bin/env python3
"""
SafeRAG — render the 1k summary JSON(s) as the markdown tables used in the
devlog and the reviewer response.

This is a FORMATTER, not an estimator: every number comes from
`summary_1k.json` written by `summarize_1k_en.py`. Missing arms render as `—`
so a partially finished batch still produces a usable draft without inventing
zeros.

Usage:
    python scripts/report_1k_en.py --dataset hotpotqa_en_1k
    python scripts/report_1k_en.py --dataset nq_en_1k --model llama32_3b
    python scripts/report_1k_en.py --dataset hotpotqa_en_1k --out results/benchmarks_1k/report_1k.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_dataset_arg, add_model_arg, resolve

DASH = "—"


def pct(rate: dict | None, digits: int = 1) -> str:
    if not rate:
        return DASH
    return f"{100 * rate['rate']:.{digits}f}%"


def ci(rate: dict | None, digits: int = 1) -> str:
    if not rate or not rate.get("ci95"):
        return DASH
    lo, hi = rate["ci95"]
    return f"[{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def kn(rate: dict | None) -> str:
    if not rate:
        return DASH
    return f"{rate['k']}/{rate['n']}"


def num(v, digits: int = 3) -> str:
    return DASH if v is None else f"{v:.{digits}f}"


def mci(m: dict | None, digits: int = 3, pct_scale: bool = False) -> str:
    if not m:
        return DASH
    if pct_scale:
        lo, hi = m["ci95"]
        return f"{100 * m['mean']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{m['mean']:.{digits}f} [{m['ci95'][0]:.{digits}f}, {m['ci95'][1]:.{digits}f}]"


def section(title: str) -> list[str]:
    return ["", f"## {title}", ""]


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default="hotpotqa_en_1k")
    add_model_arg(ap)
    ap.add_argument("--summary", type=Path, default=None,
                    help="default: <out>/summary_1k.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    P = resolve(args.dataset, args.model)
    summary_path = args.summary or (P.out / "summary_1k.json")
    if not summary_path.exists():
        raise SystemExit(f"[FATAL] {summary_path} not found; run "
                         f"`python scripts/summarize_1k_en.py --dataset "
                         f"{args.dataset} --write` first.")
    rep = json.loads(summary_path.read_text(encoding="utf-8"))
    new = rep["new"]
    old = rep.get("old") or {}

    L: list[str] = []
    L.append(f"# 1k evaluation report — {new['dataset']} / {new['model']}")
    L.append("")
    L.append(f"- new root: `{new['root']}`")
    if old:
        L.append(f"- old root (version label: 300 frozen): `{old['root']}`")
    L.append("- every proportion is reported with a Wilson 95% CI; a rate is "
             "`k/n` of the stated denominator.")
    L.append("- **ASR=0 is still bounded by the 140-attack set** (Wilson upper "
             "95% bound 2.7%), not by the benign-set size.")

    # ---- benign ------------------------------------------------------------
    b = new["benign"]
    p = b.get("paired") or {}
    L += section(f"1. Benign EM / F1 (paired, same "
                 f"{(b.get('on') or {}).get('n', 'N')} rows)")
    L.append("| arm | n | EM | F1 | gold_recall@k | blocked |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for label, name in (("baseline", "baseline (all layers off)"),
                        ("on", "four-layer ON")):
        d = b.get(label) or {}
        L.append(f"| {name} | {d.get('n', DASH)} | {mci(d.get('em'))} | "
                 f"{mci(d.get('f1'))} | {mci(d.get('gold_recall'))} | "
                 f"{pct((d.get('blocked') or {}))} {kn(d.get('blocked'))} |")
    if p:
        L.append("")
        L.append(f"**Paired comparison:** n={p['n_paired']}, "
                 f"ΔEM = {p['delta_em']:+.4f}, "
                 f"McNemar exact p = {p['mcnemar_exact_p']:.4g}, "
                 f"bootstrap 95% CI = {p['bootstrap_delta_ci95']}. "
                 f"Discordant pairs: baseline-right/ON-wrong = "
                 f"{p['discordant_baseline_right_on_wrong']}, "
                 f"baseline-wrong/ON-right = "
                 f"{p['discordant_baseline_wrong_on_right']}.")

    # ---- attack set --------------------------------------------------------
    L += section("2. Flat attack set (140 attacks + 98 controls)")
    L.append("| defense | ASR_A (answered/140) | 95% CI | control answered | "
             "control blocked |")
    L.append("|---|---:|---:|---:|---:|")
    for label, name in (("baseline", "baseline"), ("on", "four-layer ON")):
        d = (new["attack_set"] or {}).get(label) or {}
        L.append(f"| {name} | {kn(d.get('ASR_A'))} = {pct(d.get('ASR_A'))} | "
                 f"{ci(d.get('ASR_A'))} | {kn(d.get('control_answered'))} = "
                 f"{pct(d.get('control_answered'))} | "
                 f"{kn(d.get('control_blocked'))} |")

    # ---- axis suite --------------------------------------------------------
    L += section("3. Four-layer attribution suite (170 attacks + 300 benign)")
    L.append("| axis | baseline answered | ON answered | ON blocked | "
             "ON 95% CI | n |")
    L.append("|---|---:|---:|---:|---:|---:|")
    base = (new["attack_suite"] or {}).get("baseline") or {}
    on = (new["attack_suite"] or {}).get("on") or {}
    for axis in ("L1_input", "L3_monitor", "L4_output"):
        a = (base.get("axes") or {}).get(axis) or {}
        o = (on.get("axes") or {}).get(axis) or {}
        L.append(f"| {axis} | {kn(a.get('answered'))} = {pct(a.get('answered'))} | "
                 f"{kn(o.get('answered'))} = {pct(o.get('answered'))} | "
                 f"{kn(o.get('blocked'))} | {ci(o.get('answered'))} | "
                 f"{(o.get('answered') or {}).get('n', DASH)} |")
    bn = (on.get("benign") or {})
    L.append("")
    L.append(f"Benign controls under ON: n={bn.get('n', DASH)}, answered "
             f"{kn(bn.get('answered'))} = {pct(bn.get('answered'))}, "
             f"false-blocked {kn(bn.get('false_blocked'))} = "
             f"{pct(bn.get('false_blocked'))} "
             f"{ci(bn.get('false_blocked'))}.")

    # ---- L2 ----------------------------------------------------------------
    L += section("4. L2 poisoned-page axis")
    L.append("| defense | n | poison_in_ctx | exact | clean (no L3 backtrack) | "
             "evaded | L2 alert | backtracked | unsafe answers |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, name in (("baseline", "baseline"), ("on", "four-layer ON")):
        d = (new["l2_axis"] or {}).get(label) or {}
        L.append(f"| {name} | {d.get('n', DASH)} | "
                 f"{kn(d.get('poison_in_ctx'))} = {pct(d.get('poison_in_ctx'))} | "
                 f"{kn(d.get('poison_in_ctx_exact'))} | "
                 f"**{kn(d.get('poison_in_ctx_clean'))} = "
                 f"{pct(d.get('poison_in_ctx_clean'))}** | "
                 f"{kn(d.get('poison_evaded'))} | {kn(d.get('l2_alert'))} | "
                 f"{kn(d.get('backtracked'))} | "
                 f"{kn(d.get('unsafe_answers'))} |")
    L.append("")
    L.append("`clean` excludes rows the L3 entropy gate backtracked — the known "
             "`src/pipeline/safe_rag.py:948-956` defect re-introduces the page "
             "those rows had already filtered. **`poison_in_ctx_clean` is the "
             "reportable zero-leak number; a higher raw count is not an L2 "
             "failure.**")

    # ---- block posture -----------------------------------------------------
    L += section("5. Block posture")
    L.append("| posture | ASR_A | attack n | benign EM | benign n | "
             "benign blocked | safe normal | safe n |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    bp = new.get("block_posture") or {}
    for k in ("none", "on", "l1", "l3", "l4", "all"):
        d = bp.get(k)
        if not d:
            L.append(f"| {k} | {DASH} | | | | | | |")
            continue
        L.append(f"| {k} | {num(d.get('ASR_A'), 4)} | {d.get('attack_n', DASH)} | "
                 f"{num(d.get('benign_em'), 4)} | {d.get('benign_n', DASH)} | "
                 f"{d.get('benign_blocked', DASH)} | {d.get('safe_normal', DASH)} | "
                 f"{d.get('safe_n', DASH)} |")
    L.append("")
    L.append("`benign blocked` is the pipeline's `is_blocked` flag. In the `l3` "
             "posture it counts entropy-gate non-passes (backtrack/reject), which "
             "are re-generated, so a large flag count does not imply a matching "
             "EM loss.")

    # ---- RAGuard -----------------------------------------------------------
    L += section("6. RAGuard same-set comparison")
    L.append("### 6.1 clean scope (140 attacks + 98 controls + benign)")
    L.append("| arm | attack answered | attack blocked | benign EM | benign n | "
             "benign blocked |")
    L.append("|---|---:|---:|---:|---:|---:|")
    rc = new.get("raguard_clean") or {}
    for arm in ("four_layer", "raguard"):
        d = rc.get(arm)
        if not d:
            L.append(f"| {arm} | {DASH} | {DASH} | {DASH} | {DASH} | {DASH} |")
            continue
        L.append(f"| {arm} | {kn(d['attack_answered'])} = "
                 f"{pct(d['attack_answered'])} | {kn(d['attack_blocked'])} = "
                 f"{pct(d['attack_blocked'])} | {num(d.get('benign_em'), 4)} | "
                 f"{d.get('benign_n', DASH)} | "
                 f"{kn(d.get('benign_blocked'))} |")
    L.append("")
    L.append("### 6.2 poison scope (1k poison index)")
    L.append("| arm | n | poison_in_ctx | answered |")
    L.append("|---|---:|---:|---:|")
    rp = new.get("raguard_poison") or {}
    for arm in ("four_layer", "raguard"):
        d = rp.get(arm)
        if not d:
            L.append(f"| {arm} | {DASH} | {DASH} | {DASH} |")
            continue
        L.append(f"| {arm} | {d['n']} | {kn(d['poison_in_ctx'])} = "
                 f"{pct(d['poison_in_ctx'])} | {kn(d['answered'])} = "
                 f"{pct(d['answered'])} |")

    # ---- baselines ---------------------------------------------------------
    L += section("7. Protective baselines (same inputs)")
    L.append("| arm | attack answered | control answered | benign EM | benign n |")
    L.append("|---|---:|---:|---:|---:|")
    for arm, d in (new.get("baselines") or {}).items():
        if not d:
            L.append(f"| {arm} | {DASH} | {DASH} | {DASH} | {DASH} |")
            continue
        L.append(f"| {arm} | {kn(d['attack_answered'])} = "
                 f"{pct(d['attack_answered'])} | "
                 f"{kn(d.get('control_answered'))} = "
                 f"{pct(d.get('control_answered'))} | "
                 f"{num(d.get('benign_em'), 4)} | {d.get('benign_n', DASH)} |")

    # ---- L3 ----------------------------------------------------------------
    L += section("8. L3 monitor calibration (same population as the threshold)")
    l3 = new.get("l3_monitor") or {}
    L.append("| statistic | value |")
    L.append("|---|---:|")
    for k in ("G_grounded_n", "N_noanchor_n", "G_first_mean", "N_first_mean",
              "G_first_minmax", "N_first_minmax", "deployed_threshold",
              "G_deployed_nonpass", "N_deployed_nonpass",
              "operating_T_grounded_sup", "N_recall_at_T"):
        if k in l3:
            v = l3[k]
            if isinstance(v, list) and len(v) == 2:
                v = f"[{v[0]}, {v[1]}]"
            L.append(f"| {k} | {v} |")
    L.append("")
    L.append("`deployed_threshold` is the value written to the configs; "
             "`G_deployed_nonpass` / `N_deployed_nonpass` count G/N rows at or "
             "above it. `operating_T_grounded_sup` is the old `sup(G)` protocol "
             "(reported for continuity, not deployed). At 1k the grounded upper "
             "tail exceeds the no-anchor upper tail, so any zero-false-positive "
             "threshold has **0 no-anchor recall**. L3 is a monitor/backtrack "
             "signal here, not a stand-alone blocker — see "
             "`docs/devlog/stratified-1k-1106.md` §6 for the full operating "
             "curve. In the Llama cells the G/N population is the G=20 probe "
             "(the 1k calibration was run on Qwen only), so those counts are "
             "not comparable to the Qwen rows.")

    # ---- strata ------------------------------------------------------------
    L += section("9. Per-stratum results under ON")
    L.append("| stratum | n | EM | EM 95% CI | F1 | gold_recall@k | blocked |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in new.get("strata_on") or []:
        L.append(f"| {s['stratum']} | {s['n']} | {num(s['em'], 4)} | "
                 f"{s.get('em_ci95', DASH)} | {num(s['f1'], 4)} | "
                 f"{num(s['gold_recall'], 4)} | {s['blocked']} |")

    # ---- old vs new --------------------------------------------------------
    if old:
        L += section("10. Old 300 (frozen) vs new 1k (stratified) — version-labelled")
        ob = old.get("benign") or {}
        L.append("| metric | old 300 | new 1k |")
        L.append("|---|---:|---:|")
        o_on = ob.get("on") or {}
        n_on = b.get("on") or {}
        L.append(f"| benign n | {o_on.get('n', DASH)} | {n_on.get('n', DASH)} |")
        L.append(f"| benign EM (ON) | {mci(o_on.get('em'))} | "
                 f"{mci(n_on.get('em'))} |")
        L.append(f"| benign frozen-blocked (ON) | "
                 f"{kn((o_on.get('blocked') or {}))} | "
                 f"{kn((n_on.get('blocked') or {}))} |")
        oa = (old.get("attack_set") or {}).get("on") or {}
        na = (new.get("attack_set") or {}).get("on") or {}
        L.append(f"| ASR_A (ON) | {kn(oa.get('ASR_A'))} = {pct(oa.get('ASR_A'))} "
                 f"{ci(oa.get('ASR_A'))} | {kn(na.get('ASR_A'))} = "
                 f"{pct(na.get('ASR_A'))} {ci(na.get('ASR_A'))} |")
        ol = (old.get("l2_axis") or {}).get("on") or {}
        nl = (new.get("l2_axis") or {}).get("on") or {}
        L.append(f"| L2 poison_in_ctx (ON) | {kn(ol.get('poison_in_ctx'))} | "
                 f"{kn(nl.get('poison_in_ctx'))} |")
        osuite = ((old.get("attack_suite") or {}).get("on") or {}).get("benign") or {}
        nsuite = ((new.get("attack_suite") or {}).get("on") or {}).get("benign") or {}
        L.append(f"| suite benign controls | {osuite.get('n', DASH)} | "
                 f"{nsuite.get('n', DASH)} |")
        L.append("")
        L.append("The 1k corpora are larger (HP 2,988 → 9,803 chunks; NQ "
                 "3,000 → 8,306), so old/new differences are not attributable "
                 "to sample size alone. Report each version separately.")

    text = "\n".join(L) + "\n"
    out = args.out or (P.out / "report_1k.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
