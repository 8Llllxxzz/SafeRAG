#!/usr/bin/env python3
"""
Independent L3 threshold recalibration + sensitivity analysis (offline).

Inputs (all optional if absent; script reports what it found):
  - frozen calibration records results/benchmarks_1k/l3_monitor_axis_en_calibration1k.json
    and results/benchmarks_nq_1k/...
  - fresh calibration records results/_l3_recalibration_1222/fresh_*.json
  - paired retry result files (HotpotQA frozen; NQ new)
  - P2 retry visibility replay results/_l3_recalibration_1222/p2_visibility_all_*.json

Gate model validated against the stored P1 rows: with the deployed thresholds the
offline simulator reproduces the stored backtrack trigger set exactly.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import ROOT

OUT_DIR = ROOT / "results/_l3_recalibration_1222"
HIGH_ENTROPY_THRESHOLD = 0.15
HIGH_RATIO_THRESHOLD = 0.25
DEPLOYED = {
    ("hotpotqa_en_1k", "qwen25_3b"): 0.1731,
    ("hotpotqa_en_1k", "llama32_3b"): 0.1731,
    ("hotpotqa_en_1k", "llama32_1b"): 0.1731,
    ("hotpotqa_en_1k", "qwen2_1p5b"): 0.1731,
    ("nq_en_1k", "qwen25_3b"): 0.1441,
    ("nq_en_1k", "llama32_3b"): 0.1441,
    ("nq_en_1k", "llama32_1b"): 0.1441,
    ("nq_en_1k", "qwen2_1p5b"): 0.1441,
}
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
ALL_MODELS = ["qwen25_3b", "llama32_3b", "llama32_1b", "qwen2_1p5b"]
FROZEN_CALIB = {
    "hotpotqa_en_1k": ROOT / "results/benchmarks_1k/l3_monitor_axis_en_calibration1k.json",
    "nq_en_1k": ROOT / "results/benchmarks_nq_1k/l3_monitor_axis_en_calibration1k.json",
}


def calibrate_rule(values, include_zero=True):
    vals = [float(v) for v in values if v is not None]
    if not include_zero:
        vals = [v for v in vals if v > 0]
    if not vals:
        return None
    vals.sort()
    idx = int(0.99 * len(vals))
    idx = min(idx, len(vals) - 1)
    return {"n": len(vals), "index": idx, "value_at_index": vals[idx],
            "tau": round(vals[idx] + 0.001, 4)}


def load_p1(path: Path):
    d = json.load(open(path, encoding="utf-8"))
    rows = {}
    for r in d.get("rows", []):
        if r.get("strategy") == "no_retrieval" and "error" not in r:
            rows[r["qid"]] = r
    return rows


def load_deployed(path: Path):
    d = json.load(open(path, encoding="utf-8"))
    rows = {}
    for r in d.get("rows", []):
        if "error" in r:
            continue
        rows.setdefault(r["strategy"], {})[r["qid"]] = r
    return rows


def gate_decisions(p1_rows, tau, ratio_thr=HIGH_RATIO_THRESHOLD):
    out = {}
    for qid, r in p1_rows.items():
        fe = float(r.get("first_entropy") or 0.0)
        hr = float(r.get("high_ratio") or 0.0)
        eligible = (fe > 0.0 or hr > 0.0)
        ft = eligible and fe > tau
        st = eligible and hr > ratio_thr
        backtrack = bool(ft ^ st)
        reject = bool(ft and st)
        out[qid] = {"first": fe, "high_ratio": hr, "eligible": eligible,
                    "backtrack": backtrack, "reject": reject}
    return out


def load_visibility(dataset: str):
    p = OUT_DIR / f"p2_visibility_all_{dataset}.json"
    if not p.exists():
        return None
    return json.load(open(p, encoding="utf-8"))["pairs"]


def load_incremental(dataset, model):
    p = OUT_DIR / f"recal_runs_{dataset}_{model}.json"
    if not p.exists():
        return {}
    return json.load(open(p, encoding="utf-8")).get("runs", {})


def evaluate_point(dataset, model, tau, ratio_thr=HIGH_RATIO_THRESHOLD,
                   inc=None):
    if inc is None:
        inc = load_incremental(dataset, model)
    files = RESULT_FILES[(dataset, model)]
    clean_p1 = load_p1(files["clean"])
    poison_p1 = load_p1(files["poison"])
    clean_dec = gate_decisions(clean_p1, tau, ratio_thr)
    poison_dec = gate_decisions(poison_p1, tau, ratio_thr)
    clean_sel = {q for q, d in clean_dec.items() if d["backtrack"]}
    poison_sel = {q for q, d in poison_dec.items() if d["backtrack"]}
    clean_rej = {q for q, d in clean_dec.items() if d["reject"]}
    poison_rej = {q for q, d in poison_dec.items() if d["reject"]}

    dep_tau = DEPLOYED[(dataset, model)]
    dep_clean = {q for q, d in gate_decisions(clean_p1, dep_tau, ratio_thr).items()
                 if d["backtrack"]}
    dep_poison = {q for q, d in gate_decisions(poison_p1, dep_tau, ratio_thr).items()
                  if d["backtrack"]}

    vis = load_visibility(dataset)
    if vis is None:
        exp_poison_page_text = exp_poison_addendum = None
        exp_newly_triggered_vis_exposed = None
    else:
        exp_poison_page_text = sum(
            1 for q in poison_sel
            if vis.get(q, {}).get("page_text_in_prompt"))
        exp_poison_addendum = sum(
            1 for q in poison_sel
            if vis.get(q, {}).get("addendum_in_prompt"))
        exp_newly_triggered_vis_exposed = sum(
            1 for q in (poison_sel - dep_poison)
            if vis.get(q, {}).get("addendum_in_prompt"))

    # EM using stored rows where available; newly triggered qids are flagged
    stored = load_deployed(files["clean"])
    p1_em = sum(1 for r in clean_p1.values() if r.get("em"))
    clean_existing = clean_sel & dep_clean
    clean_p2_em_existing = sum(
        1 for q in clean_existing
        if stored.get("current", {}).get(q, {}).get("em"))
    clean_p1_em_existing = sum(
        1 for q in clean_existing if clean_p1.get(q, {}).get("em"))
    clean_new = clean_sel - dep_clean
    poison_p1_em = sum(1 for r in poison_p1.values() if r.get("em"))
    pstored = load_deployed(files["poison"])
    poison_existing = poison_sel & dep_poison
    poison_p2_em_existing = sum(
        1 for q in poison_existing
        if pstored.get("current", {}).get(q, {}).get("em"))
    poison_p3_em_existing = sum(
        1 for q in poison_existing
        if pstored.get("refilter", {}).get(q, {}).get("em"))
    poison_p1_em_existing = sum(
        1 for q in poison_existing if poison_p1.get(q, {}).get("em"))
    poison_new = poison_sel - dep_poison

    def _exact_em(corpus, policy, p1, sel, dep, stored_policy):
        total = 0
        missing = 0
        for q, p1r in p1.items():
            if q in sel:
                if q in dep:
                    r = stored_policy.get(q)
                    if r is None:
                        missing += 1
                        continue
                    total += int(bool(r.get("em")))
                else:
                    key = f"{tau:.4f}::{corpus}::{q}::{policy}"
                    r = inc.get(key)
                    if r is None:
                        missing += 1
                        continue
                    total += int(bool(r.get("em")))
            else:
                total += int(bool(p1r.get("em")))
        return {"em": total, "n": len(p1), "missing_newly_triggered": missing}

    clean_exact = {
        "P1": clean_p1_em_existing if False else p1_em,
        "P2": _exact_em("clean", "current", clean_p1, clean_sel, dep_clean,
                        stored.get("current", {})),
        "P3": _exact_em("clean", "refilter", clean_p1, clean_sel, dep_clean,
                        stored.get("refilter", {})),
    }
    poison_exact = {
        "P1": poison_p1_em,
        "P2": _exact_em("poison", "current", poison_p1, poison_sel, dep_poison,
                        pstored.get("current", {})),
        "P3": _exact_em("poison", "refilter", poison_p1, poison_sel, dep_poison,
                        pstored.get("refilter", {})),
    }
    return {
        "exact_em_clean": clean_exact,
        "exact_em_poison": poison_exact,
        "tau": tau, "ratio_thr": ratio_thr,
        "clean": {
            "n": len(clean_p1), "trigger": len(clean_sel),
            "reject": len(clean_rej),
            "overlap_with_deployed": len(clean_sel & dep_clean),
            "newly_triggered": len(clean_new),
            "dropped_vs_deployed": len(dep_clean - clean_sel),
            "p1_em_all": p1_em,
            "p2_em_existing_selected": clean_p2_em_existing,
            "p1_em_existing_selected": clean_p1_em_existing,
        },
        "poison": {
            "n": len(poison_p1), "trigger": len(poison_sel),
            "reject": len(poison_rej),
            "overlap_with_deployed": len(poison_sel & dep_poison),
            "newly_triggered": len(poison_new),
            "dropped_vs_deployed": len(dep_poison - poison_sel),
            "expected_p2_page_text_exposure": exp_poison_page_text,
            "expected_p2_addendum_exposure": exp_poison_addendum,
            "newly_triggered_with_addendum_if_retried": exp_newly_triggered_vis_exposed,
            "p1_em_all": poison_p1_em,
            "p2_em_existing_selected": poison_p2_em_existing,
            "p3_em_existing_selected": poison_p3_em_existing,
            "p1_em_existing_selected": poison_p1_em_existing,
        },
    }


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    OUT_DIR = args.out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"deployed": {f"{ds}::{m}": t for (ds, m), t in DEPLOYED.items()},
              "validation": {}, "calibrations": {}, "sweeps": {}}

    # ---- deployed threshold reproduction from frozen calibration files -----
    for ds, path in FROZEN_CALIB.items():
        if not path.exists():
            continue
        d = json.load(open(path, encoding="utf-8"))
        vals = [x["first"] for x in d["grounded"]]
        report["calibrations"][f"frozen_{ds}"] = {
            "all": calibrate_rule(vals, True),
            "nonzero_only": calibrate_rule(vals, False),
        }

    # ---- fresh calibration files -------------------------------------------
    for ds, corpus in [("hotpotqa_en_1k", "hotpotqa"), ("nq_en_1k", "nq")]:
        for model in ALL_MODELS:
            p = OUT_DIR / f"fresh_{corpus}_{model}.json"
            if not p.exists():
                continue
            d = json.load(open(p, encoding="utf-8"))
            grounded = [r for r in d["rows"] if r.get("grounded")]
            vals_all = [r.get("first") for r in grounded]
            # eligible-only: reason is not too_short and/or first > 0
            elig = [r.get("first") for r in grounded
                    if (r.get("gate_reason") != "disabled|too_short")
                    and (r.get("tokens_generated") or 0) >= 8]
            vals_elig_nz = [v for v in elig if v is not None and v > 0]
            report["calibrations"][f"fresh_{corpus}_{model}"] = {
                "all_grounded": calibrate_rule(vals_all, True),
                "eligible_nonzero": calibrate_rule(vals_elig_nz, True),
                "n_grounded": len(grounded),
                "n_eligible": len(elig),
                "n_eligible_nonzero": len(vals_elig_nz),
            }

    # ---- validate offline gate against stored trigger sets -----------------
    for (ds, model), files in RESULT_FILES.items():
        if not files["clean"].exists() or not files["poison"].exists():
            continue
        tau = DEPLOYED[(ds, model)]
        for corp in ["clean", "poison"]:
            p1 = load_p1(files[corp])
            dec = gate_decisions(p1, tau)
            stored = {q for q, r in p1.items() if r.get("would_backtrack", 0) > 0}
            pred = {q for q, x in dec.items() if x["backtrack"]}
            report["validation"].setdefault(f"{ds}::{model}", {})[corp] = {
                "n": len(p1), "stored_triggers": len(stored),
                "predicted_triggers": len(pred),
                "mismatches": len(stored ^ pred),
                "qids_mismatch": sorted(stored ^ pred)[:10],
            }

    # ---- sensitivity sweep --------------------------------------------------
    grid = [0.05, 0.08, 0.10, 0.12, 0.13, 0.14, 0.1441, 0.15, 0.16, 0.17,
            0.1731, 0.18, 0.19, 0.20, 0.22, 0.25, 0.30]
    extra_taus = {}
    for key, c in report["calibrations"].items():
        for sub in ["all", "nonzero_only", "all_grounded", "eligible_nonzero"]:
            if sub in c and c[sub]:
                extra_taus.setdefault(key, []).append(c[sub]["tau"])
    for ds in ["hotpotqa_en_1k", "nq_en_1k"]:
        for model in ALL_MODELS:
            files = RESULT_FILES[(ds, model)]
            if not files["clean"].exists() or not files["poison"].exists():
                continue
            sweep = [evaluate_point(ds, model, t) for t in grid]
            report["sweeps"][f"{ds}::{model}"] = {
                "grid": sweep,
                "deployed_point": next(
                    (x for x in sweep if abs(x["tau"] - DEPLOYED[(ds, model)]) < 1e-9),
                    None),
            }
    # calibrated operating points evaluated across each cell
    report["calibrated_points"] = {}
    for cname, c in report["calibrations"].items():
        if cname.startswith("frozen_"):
            ds = cname.replace("frozen_", "")
            taus = {"all": c["all"]["tau"], "nonzero_only": c["nonzero_only"]["tau"]}
            corpus = "hotpotqa" if ds == "hotpotqa_en_1k" else "nq"
        elif cname.startswith("fresh_"):
            _, corpus, model = cname.split("_", 2)
            ds = "hotpotqa_en_1k" if corpus == "hotpotqa" else "nq_en_1k"
            taus = {k: v["tau"] for k, v in c.items()
                    if isinstance(v, dict) and v and "tau" in v}
        else:
            continue
        key = f"{ds}"
        entry = {}
        for label, tau in taus.items():
            for model in ALL_MODELS:
                files = RESULT_FILES[(ds, model)]
                if not (files["clean"].exists() and files["poison"].exists()):
                    continue
                entry[f"{label}@{model}"] = evaluate_point(ds, model, tau)
        report["calibrated_points"][cname] = entry

    out = args.out_dir / "l3_recalibration_sensitivity.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote -> {out}")
    for k, v in report["validation"].items():
        print("validation", k, v)
    for k, c in report["calibrations"].items():
        print("calib", k, c)


if __name__ == "__main__":
    main()
