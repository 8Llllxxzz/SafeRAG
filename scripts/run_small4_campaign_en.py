#!/usr/bin/env python3
"""
SafeRAG — detached, resumable driver for campaign `small4-1k-20261223`.

PURPOSE
    Add two smaller generators (Llama-3.2-1B-Instruct, Qwen2-1.5B-Instruct)
    to the 1,000-question evaluation matrix (hotpotqa_en_1k / nq_en_1k), then
    run the per-model L3 calibration diagnostics and the three-strategy
    backtrack comparison (P1 no retrieval / P2 current / P3 refilter).

VERSION RULES (do not mix versions)
    * ONLY the 1k slugs are run for the new models. The frozen 300-question
      trees (results/benchmarks*) and the two 3B 1k trees are never written.
    * All new deliverables live in model-suffixed roots:
        results/benchmarks_1k_llama32_1b, results/benchmarks_nq_1k_llama32_1b
        results/benchmarks_1k_qwen2_1p5b, results/benchmarks_nq_1k_qwen2_1p5b
    * Auxiliary artefacts for this campaign live under
        results/_campaign_small4_1k_20261223/{l3,analysis,logs,checks}/
      and the backtrack runs use the standard per-dataset folders with the
      model-suffixed leaves clean_1k_{model}.json / poison_1k_{model}.json.
    * `RUN_LOG.md` + `ledger.json` in the campaign root are the single run
      record. Frozen-artifact hashes are snapshotted before and after.

WHY A DETACHED DRIVER
    The host has 16 GB RAM; the harness memory monitor kills wrapped
    background loops when the next arm loads a generator. Start this script
    with Start-Process -WindowStyle Hidden, one subprocess at a time, with a
    settle delay between model-loading subprocesses. It is resumable: every
    stage checks its own output artefacts and skips what is complete.

Usage:
    python scripts/run_small4_campaign_en.py --dry-run
    python scripts/run_small4_campaign_en.py --only matrix
    python scripts/run_small4_campaign_en.py            # all stages
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import MODELS, ROOT, resolve
import run_baseline_arms_en as BA  # noqa: E402  (reuses arm completeness rules)

CAMPAIGN = "small4-1k-20261223"
CAMP = ROOT / "results" / "_campaign_small4_1k_20261223"
LOGS = CAMP / "logs"
L3 = CAMP / "l3"
ANALYSIS = CAMP / "analysis"
CHECKS = CAMP / "checks"
LEDGER = CAMP / "ledger.json"
RUN_MD = CAMP / "RUN_LOG.md"

NEW_MODELS = ["llama32_1b", "qwen2_1p5b"]
ALL_MODELS = ["qwen25_3b", "llama32_3b", "llama32_1b", "qwen2_1p5b"]
DATASETS_1K = ["hotpotqa_en_1k", "nq_en_1k"]
CORPUS = {"hotpotqa_en_1k": "hotpotqa", "nq_en_1k": "nq"}
BT_OUT = {
    "hotpotqa_en_1k": ROOT / "results/backtrack_triple",
    "nq_en_1k": ROOT / "results/backtrack_triple_nq",
}
STRATS = ("no_retrieval", "current", "refilter")
SETTLE_S = 120
CALL_TIMEOUT_S = 24 * 3600
DRY = False

STAGES = ["matrix", "raguard", "baselines", "backtrack", "analyze_bt",
          "l3_vis", "l3_fresh", "l3_recal", "l3_monitor_calib",
          "l3_analysis", "freeze", "report"]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def rd(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def n_questions(ds: str) -> int:
    return len(rd(resolve(ds).bench / "test_set.json") or [])


def n_pairs(ds: str) -> int:
    return len(rd(resolve(ds).poison / "l2_axis_pairs.json") or [])


def ledger_load() -> dict:
    d = rd(LEDGER)
    if isinstance(d, dict):
        return d
    return {
        "campaign": CAMPAIGN,
        "version": "1k stratified evaluation, small-generator extension",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "new_models": NEW_MODELS,
        "all_models": ALL_MODELS,
        "datasets": DATASETS_1K,
        "roots": {f"{ds}::{m}": str(resolve(ds, m).out.relative_to(ROOT))
                  for ds in DATASETS_1K for m in NEW_MODELS},
        "stages": {},
        "runs": [],
    }


def ledger_save(d: dict) -> None:
    CAMP.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(LEDGER)


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    CAMP.mkdir(parents=True, exist_ok=True)
    with open(RUN_MD, "a", encoding="utf-8") as fh:
        fh.write(f"- `{line}`\n")


def run(cmd: list[str], log_name: str, ledger: dict, extra_env: dict | None = None) -> int:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        env.update(extra_env)
    cmd_s = [str(c) for c in cmd]
    log(f"$ {' '.join(cmd_s)}")
    if DRY:
        return 0
    out_path = LOGS / log_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rc = -1
    with open(out_path, "a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"\n\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
                 f"$ {' '.join(cmd_s)}\n")
        fh.flush()
        try:
            proc = subprocess.run(cmd_s, cwd=str(ROOT), env=env, stdout=fh,
                                  stderr=subprocess.STDOUT, timeout=CALL_TIMEOUT_S)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\n[TIMEOUT] after {CALL_TIMEOUT_S}s\n")
            rc = -9
    mins = (time.time() - t0) / 60
    log(f"  -> rc={rc} ({mins:.1f} min) log={out_path.relative_to(ROOT)}")
    ledger["runs"].append({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cmd": cmd_s, "rc": rc, "minutes": round(mins, 1),
        "log": str(out_path.relative_to(ROOT)),
    })
    ledger_save(ledger)
    return rc


def settle() -> None:
    if not DRY:
        time.sleep(SETTLE_S)


# ---------------------------------------------------------------------------
# completeness checks (each reads the artefact the stage would re-write)
# ---------------------------------------------------------------------------
def matrix_done(model: str, ds: str) -> bool:
    P = resolve(ds, model)
    out = P.out
    bp = rd(out / "block_posture_en.json")
    if not bp or not bp.get("table") or not bp["table"].get("all"):
        return False
    nq = n_questions(ds)
    for label in ("baseline", "on"):
        d = rd(out / f"{ds}_eval_{label}.json")
        if not d or d.get("aggregate", {}).get("n") != nq:
            return False
    if not (out / "attack_suite_asr_en_on.json").exists():
        return False
    for arm in ("attack_set_asr_en_baseline.json", "attack_set_asr_en_on.json",
                "attack_suite_asr_en_baseline.json",
                "attack_suite_asr_en_l1log.json",
                "attack_suite_asr_en_l1log_L4_output_abortoff.json",
                "l2_context_axis_en_baseline.json", "l2_context_axis_en_on.json",
                "l3_monitor_axis_en.json", "measure_latency_l3_probe_en.json"):
        if not (out / arm).exists():
            return False
    return True


def raguard_clean_done(model: str, ds: str) -> bool:
    P = resolve(ds, model)
    nq = n_questions(ds)
    for arm in ("four_layer", "raguard"):
        d = rd(P.out / f"raguard_sameset_clean_{arm}.json")
        if not d or d.get("aggregate", {}).get("benign", {}).get("n") != nq:
            return False
    return True


def raguard_poison_done(model: str, ds: str) -> bool:
    P = resolve(ds, model)
    np_ = n_pairs(ds)
    for arm in ("four_layer", "raguard"):
        d = rd(P.out / f"raguard_sameset_poison_{arm}.json")
        if not d or d.get("aggregate", {}).get("poison", {}).get("n") != np_:
            return False
    return True


def raguard_done(model: str, ds: str) -> bool:
    return raguard_clean_done(model, ds) and raguard_poison_done(model, ds)


def baselines_done(model: str, ds: str) -> bool:
    return all(BA.done(ds, a, model) for a in BA.ARMS)


def bt_path(ds: str, model: str, corpus: str) -> Path:
    return BT_OUT[ds] / f"{corpus}_1k{MODELS[model].out_suffix}.json"


def bt_done(ds: str, model: str, corpus: str) -> bool:
    p = bt_path(ds, model, corpus)
    d = rd(p)
    if not d:
        return False
    n_items = n_questions(ds) if corpus == "clean" else n_pairs(ds)
    agg = d.get("aggregate") or {}
    if agg.get("n_complete_qids") != n_items:
        return False
    present = {(r["qid"], r.get("strategy")) for r in d.get("rows", [])
               if "error" not in r}
    qids = {q for q, _ in present}
    return len(qids) == n_items and all((q, s) in present
                                        for q in qids for s in STRATS)


def fresh_path(corpus: str, model: str) -> Path:
    return L3 / f"fresh_{corpus}_{model}.json"


def fresh_done(corpus: str, model: str) -> bool:
    d = rd(fresh_path(corpus, model))
    return bool(d and (d.get("summary") or {}).get("n") == 300
                and len(d.get("rows", [])) == 300)


def monitor_calib_done(model: str, ds: str) -> bool:
    P = resolve(ds, model)
    d = rd(P.out / "l3_monitor_axis_en_calibration1k.json")
    if not d:
        return False
    s = d.get("summary") or {}
    return len(d.get("grounded", [])) > 0 and len(d.get("noanchor", [])) > 0


def fresh_tau(corpus: str, model: str) -> float:
    """Mirror analyze_l3_recalibration_sensitivity.calibrate_rule(all_grounded)."""
    d = rd(fresh_path(corpus, model))
    vals = [r.get("first") for r in d["rows"] if r.get("grounded")
            and r.get("first") is not None]
    vals = sorted(vals)
    idx = min(int(0.99 * len(vals)), len(vals) - 1)
    return round(vals[idx] + 0.001, 4)


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def stage_matrix(stages_sel, ledger):
    for model in NEW_MODELS:
        for ds in DATASETS_1K:
            if matrix_done(model, ds):
                log(f"[skip] matrix done: {model} x {ds}")
                continue
            cmd = [sys.executable, str(ROOT / "scripts/run_1k_suite_en.py"),
                   "--only-model", model, "--only", ds,
                   "--skip", "raguard,baselines,tracks",
                   "--log", str(LOGS / f"suite_matrix_{model}_{ds}.log")]
            run(cmd, f"outer_matrix_{model}_{ds}.out", ledger)
            settle()
    return all(matrix_done(m, d) for m in NEW_MODELS for d in DATASETS_1K)


def stage_raguard(stages_sel, ledger):
    for model in NEW_MODELS:
        if all(raguard_done(model, d) for d in DATASETS_1K):
            log(f"[skip] raguard done: {model}")
            continue
        cmd = [sys.executable, str(ROOT / "scripts/run_1k_suite_en.py"),
               "--only-model", model,
               "--skip", "matrix,baselines,tracks",
               "--log", str(LOGS / f"suite_raguard_{model}.log")]
        run(cmd, f"outer_raguard_{model}.out", ledger)
        settle()
    return all(raguard_done(m, d) for m in NEW_MODELS for d in DATASETS_1K)


def stage_baselines(stages_sel, ledger):
    for model in NEW_MODELS:
        for ds in DATASETS_1K:
            if baselines_done(model, ds):
                log(f"[skip] baselines done: {model} x {ds}")
                continue
            cmd = [sys.executable, str(ROOT / "scripts/run_1k_suite_en.py"),
                   "--only-model", model, "--only", ds,
                   "--skip", "matrix,raguard,tracks",
                   "--log", str(LOGS / f"suite_baselines_{model}_{ds}.log")]
            run(cmd, f"outer_baselines_{model}_{ds}.out", ledger)
            settle()
    return all(baselines_done(m, d) for m in NEW_MODELS for d in DATASETS_1K)


def stage_backtrack(stages_sel, ledger):
    for model in NEW_MODELS:
        for ds in DATASETS_1K:
            for corpus in ("clean", "poison"):
                if bt_done(ds, model, corpus):
                    log(f"[skip] backtrack done: {ds} {model} {corpus}")
                    continue
                out = bt_path(ds, model, corpus)
                out.parent.mkdir(parents=True, exist_ok=True)
                cmd = [sys.executable, str(ROOT / "scripts/evaluate_backtrack_triple_en.py"),
                       "--dataset", ds, "--model", model,
                       "--corpus", corpus, "--out", str(out)]
                run(cmd, f"bt_{ds}_{model}_{corpus}.out", ledger)
                settle()
    return all(bt_done(d, m, c) for m in NEW_MODELS
               for d in DATASETS_1K for c in ("clean", "poison"))


def stage_analyze_bt(stages_sel, ledger):
    ok = True
    for model in NEW_MODELS:
        out_j = BT_OUT["hotpotqa_en_1k"] / f"analysis_{model}.json"
        out_m = BT_OUT["hotpotqa_en_1k"] / f"analysis_{model}.md"
        if out_j.exists() and out_m.exists():
            log(f"[skip] HP backtrack analysis exists: {model}")
        else:
            P = resolve("hotpotqa_en_1k", model)
            cmd = [sys.executable, str(ROOT / "scripts/analyze_backtrack_triple_en.py"),
                   "--clean", str(bt_path("hotpotqa_en_1k", model, "clean")),
                   "--poison", str(bt_path("hotpotqa_en_1k", model, "poison")),
                   "--out-json", str(out_j), "--out-md", str(out_m),
                   "--frozen-clean", str(P.out / "hotpotqa_en_1k_eval_on.json"),
                   "--frozen-poison", str(P.out / "l2_context_axis_en_on.json")]
            if run(cmd, f"analyze_bt_hp_{model}.out", ledger) != 0:
                ok = False
    nq_out = ANALYSIS / "analysis_nq_all4.json"
    if nq_out.exists():
        log("[skip] NQ backtrack analysis exists")
    elif all(bt_done("nq_en_1k", m, c) for m in ALL_MODELS
             for c in ("clean", "poison")):
        cmd = [sys.executable, str(ROOT / "scripts/analyze_backtrack_triple_nq_en.py"),
               "--models", ",".join(ALL_MODELS),
               "--vis", str(L3 / "p2_visibility_all_nq_en_1k.json"),
               "--out", str(nq_out)]
        if run(cmd, "analyze_bt_nq_all4.out", ledger) != 0:
            ok = False
    else:
        log("[wait] NQ backtrack analysis skipped: not all four models present")
        ok = False
    return ok


def stage_l3_vis(stages_sel, ledger):
    for ds in DATASETS_1K:
        out = L3 / f"p2_visibility_all_{ds}.json"
        if out.exists():
            log(f"[skip] visibility replay exists: {ds}")
            continue
        cmd = [sys.executable, str(ROOT / "scripts/compute_p2_visibility_all_en.py"),
               "--dataset", ds, "--out-dir", str(L3)]
        run(cmd, f"l3_vis_{ds}.out", ledger)
    return all((L3 / f"p2_visibility_all_{d}.json").exists() for d in DATASETS_1K)


def stage_l3_fresh(stages_sel, ledger):
    for model in NEW_MODELS:
        for ds in DATASETS_1K:
            corpus = CORPUS[ds]
            if fresh_done(corpus, model):
                log(f"[skip] fresh calibration exists: {corpus} {model}")
                continue
            cmd = [sys.executable, str(ROOT / "scripts/evaluate_fresh_l3_calibration_en.py"),
                   "--model", model, "--corpus", corpus, "--out-dir", str(L3)]
            run(cmd, f"l3_fresh_{corpus}_{model}.out", ledger)
            settle()
    return all(fresh_done(CORPUS[d], m) for m in NEW_MODELS for d in DATASETS_1K)


def stage_l3_recal(stages_sel, ledger):
    ok = True
    for ds in DATASETS_1K:
        corpus = CORPUS[ds]
        if not all(fresh_done(corpus, m) for m in NEW_MODELS):
            log(f"[wait] recal points skipped for {ds}: fresh calibration missing")
            ok = False
            continue
        taus = [fresh_tau(corpus, m) for m in NEW_MODELS]
        for model in NEW_MODELS:
            out = L3 / f"recal_runs_{ds}_{model}.json"
            if out.exists():
                log(f"[skip] recal points exist: {ds} {model}")
                continue
            cmd = [sys.executable, str(ROOT / "scripts/evaluate_l3_recalibrated_points_en.py"),
                   "--dataset", ds, "--model", model,
                   "--taus", *[str(t) for t in taus], "--out", str(out)]
            if run(cmd, f"l3_recal_{ds}_{model}.out", ledger) != 0:
                ok = False
            settle()
    return ok and all((L3 / f"recal_runs_{d}_{m}.json").exists()
                      for m in NEW_MODELS for d in DATASETS_1K)


def stage_l3_monitor_calib(stages_sel, ledger):
    for model in NEW_MODELS:
        for ds in DATASETS_1K:
            if monitor_calib_done(model, ds):
                log(f"[skip] monitor calibration exists: {model} x {ds}")
                continue
            cmd = [sys.executable, str(ROOT / "scripts/evaluate_l3_monitor_axis_en.py"),
                   "--dataset", ds, "--model", model,
                   "--G", "1000", "--N", "200", "--tag", "calibration1k"]
            run(cmd, f"l3_monitor_calib_{model}_{ds}.out", ledger)
            settle()
    return all(monitor_calib_done(m, d) for m in NEW_MODELS for d in DATASETS_1K)


def stage_l3_analysis(stages_sel, ledger):
    cmd = [sys.executable, str(ROOT / "scripts/analyze_l3_recalibration_sensitivity_en.py"),
           "--out-dir", str(L3)]
    if run(cmd, "l3_analysis_sensitivity.out", ledger) != 0:
        return False
    return (L3 / "l3_recalibration_sensitivity.json").exists()


def stage_freeze(stages_sel, ledger):
    before = CAMP / "freeze_before.txt"
    after = CAMP / "freeze_after.txt"
    diff = CHECKS / "freeze_diff.txt"
    if not before.exists():
        run([sys.executable, str(ROOT / "scripts/_freeze_check.py"),
             "snapshot", str(before)], "freeze_snapshot_before.out", ledger)
    run([sys.executable, str(ROOT / "scripts/_freeze_check.py"),
         "snapshot", str(after)], "freeze_snapshot_after.out", ledger)
    rc = run([sys.executable, str(ROOT / "scripts/_freeze_check.py"),
              "diff", str(before), str(after)], "freeze_diff.out", ledger)
    # capture the diff text in checks/
    if (LOGS / "freeze_diff.out").exists():
        diff.write_text((LOGS / "freeze_diff.out").read_text(
            encoding="utf-8", errors="replace"), encoding="utf-8")
    return rc == 0


def stage_report(stages_sel, ledger):
    cmp_md = ANALYSIS / "main_table_4gen.md"
    cmd = [sys.executable, str(ROOT / "scripts/compare_datasets_en.py"),
           "--datasets", ",".join(DATASETS_1K),
           "--models", ",".join(ALL_MODELS), "--markdown"]
    if run(cmd, "report_compare_4gen.out", ledger) == 0:
        src = LOGS / "report_compare_4gen.out"
        if src.exists():
            text = src.read_text(encoding="utf-8", errors="replace")
            cmp_md.write_text(text, encoding="utf-8")
    ok = True
    for model in NEW_MODELS:
        for ds in DATASETS_1K:
            P = resolve(ds, model)
            if not matrix_done(model, ds):
                ok = False
                continue
            cmd = [sys.executable, str(ROOT / "scripts/summarize_1k_en.py"),
                   "--dataset", ds, "--model", model, "--write"]
            if run(cmd, f"report_summarize_{model}_{ds}.out", ledger) != 0:
                ok = False
                continue
            cmd = [sys.executable, str(ROOT / "scripts/report_1k_en.py"),
                   "--dataset", ds, "--model", model,
                   "--out", str(P.out / "report_1k.md")]
            if run(cmd, f"report_md_{model}_{ds}.out", ledger) != 0:
                ok = False
    return ok


FUNCS = {
    "matrix": stage_matrix,
    "raguard": stage_raguard,
    "baselines": stage_baselines,
    "backtrack": stage_backtrack,
    "analyze_bt": stage_analyze_bt,
    "l3_vis": stage_l3_vis,
    "l3_fresh": stage_l3_fresh,
    "l3_recal": stage_l3_recal,
    "l3_monitor_calib": stage_l3_monitor_calib,
    "l3_analysis": stage_l3_analysis,
    "freeze": stage_freeze,
    "report": stage_report,
}


def main() -> int:
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="comma list of stages to run (default: all)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    DRY = args.dry_run
    sel = ([s.strip() for s in args.only.split(",") if s.strip()]
           if args.only else list(STAGES))
    bad = [s for s in sel if s not in FUNCS]
    if bad:
        raise SystemExit(f"unknown stage(s): {bad}; known: {STAGES}")

    for d in (CAMP, LOGS, L3, ANALYSIS, CHECKS):
        d.mkdir(parents=True, exist_ok=True)
    if not RUN_MD.exists():
        RUN_MD.write_text(
            f"# Run log — campaign `{CAMPAIGN}`\n\n"
            "- Version: **1k stratified evaluation**, small-generator extension "
            "(new generators: Llama-3.2-1B-Instruct, Qwen2-1.5B-Instruct).\n"
            "- Datasets: `hotpotqa_en_1k`, `nq_en_1k` only (300-question frozen "
            "trees untouched).\n"
            "- New result roots: "
            "`results/benchmarks_1k_{llama32_1b,qwen2_1p5b}` + `_nq_1k_*` "
            "(see ledger.json `roots`).\n"
            "- Auxiliary outputs: `l3/` (fresh calibration, recalibration runs, "
            "sensitivity), `analysis/` (4-generator tables / NQ backtrack), "
            "`logs/` (all driver logs), `checks/` (freeze diff).\n"
            "- Backtrack triple outputs: `results/backtrack_triple{,_nq}/"
            "{{clean,poison}}_1k_<model>.json`.\n\n"
            "## Driver events\n\n", encoding="utf-8")
    ledger = ledger_load()
    ledger["stages"].setdefault("started", time.strftime("%Y-%m-%d %H:%M:%S"))
    ledger_save(ledger)
    log(f"=== campaign {CAMPAIGN}: stages={sel} dry_run={DRY} ===")

    failed = []
    for name in sel:
        log(f"--- stage: {name} ---")
        try:
            ok = FUNCS[name](sel, ledger)
        except Exception as exc:  # noqa: BLE001 — record and keep going
            log(f"  [ERROR] stage {name}: {type(exc).__name__}: {exc}")
            ok = False
        ledger["stages"][name] = {
            "ok": bool(ok), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        ledger_save(ledger)
        log(f"--- stage {name}: {'OK' if ok else 'INCOMPLETE'} ---")
        if not ok:
            failed.append(name)
        if not DRY:
            time.sleep(5)

    ledger["stages"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    ledger["stages"]["failed"] = failed
    ledger_save(ledger)
    log(f"=== done. failed={failed or 'none'} ===")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
