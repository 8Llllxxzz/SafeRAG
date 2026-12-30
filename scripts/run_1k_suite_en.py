#!/usr/bin/env python3
"""
SafeRAG — detached, resumable driver for the 1,000-question evaluation suite.

WHY A DRIVER. The 1k re-run is ~30-40 h on one 8 GB GPU. Two failure modes have
already cost whole nights on this box:
  * a wrapped background shell loop is killed by the harness's memory monitor
    when the next arm loads its ~6 GB generator (observed three times);
  * a resumable driver that does not CHECK completeness re-runs finished arms.

So this is a single detached process that runs one subprocess at a time, puts
120 s of settle time between model loads, and decides "done" by reading the
artefacts each stage writes. Re-run the same command after any interruption and
it resumes at the first incomplete stage.

Stages per (dataset, model) cell:
  1. matrix     — run_model_dataset_matrix.sh, WITH_POSTURE=1. Covers benign
                  baseline/on, flat attack set, the 470-row axis suite (4 arms),
                  L2 baseline/on, latency probe, L3 monitor, and the four GPU
                  block postures. The posture arm is LAST because it reads the
                  JSONs the earlier arms write.
  2. raguard    — clean scope (140 attacks + 98 controls + 1,000 benign) and
                  poison scope over the 1k poison index, on both model columns.
  3. baselines  — run_baseline_arms_en.py --only <slug> --model <model>
                  (already resumable; writes into the model-suffixed root).
  4. tracks     — run_tracks_en.py --dataset <slug> (T2 only on a 1k slug).

The Qwen cells need SAFERAG_ALLOW_FROZEN=1 because the matrix guard is keyed on
the MODEL (the frozen paper-cited column). The 1k roots are NEW directories, so
this cannot overwrite the 300-question artefacts — the matrix's own preflight
still checks every input path.

RUN DETACHED:
    Start-Process -WindowStyle Hidden -FilePath python `
      -ArgumentList 'scripts/run_1k_suite_en.py' `
      -RedirectStandardOutput 'results/_1k_driver.out' `
      -RedirectStandardError  'results/_1k_driver.err'

    python scripts/run_1k_suite_en.py --dry-run      # show the plan
    python scripts/run_1k_suite_en.py --only hotpotqa_en_1k --skip baselines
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
from _paths import resolve

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "scripts/run_model_dataset_matrix.sh"
BASELINES = ROOT / "scripts/run_baseline_arms_en.py"
TRACKS = ROOT / "scripts/run_tracks_en.py"
RAGUARD = ROOT / "scripts/evaluate_raguard_sameset_en.py"
LOG = ROOT / "results" / "_1k_driver.log"
SETTLE_S = 120
STAGE_TIMEOUT_S = 12 * 3600
DRY = False


def settle() -> None:
    if not DRY:
        time.sleep(SETTLE_S)

CELLS = [("qwen25_3b", "hotpotqa_en_1k"),
         ("llama32_3b", "hotpotqa_en_1k"),
         ("qwen25_3b", "nq_en_1k"),
         ("llama32_3b", "nq_en_1k"),
         # small-generator arms (campaign small4-1k-20261223, 1k only)
         ("llama32_1b", "hotpotqa_en_1k"),
         ("llama32_1b", "nq_en_1k"),
         ("qwen2_1p5b", "hotpotqa_en_1k"),
         ("qwen2_1p5b", "nq_en_1k")]


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def rd(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def matrix_done(model: str, slug: str) -> bool:
    P = resolve(slug, model)
    bp = rd(P.out / "block_posture_en.json")
    if not bp or not bp.get("table") or not bp["table"].get("all"):
        return False
    n_q = len(rd(P.bench / "test_set.json") or [])
    for label in ("baseline", "on"):
        d = rd(P.out / f"{slug}_eval_{label}.json")
        if not d or d.get("aggregate", {}).get("n") != n_q:
            return False
    return (P.out / "attack_suite_asr_en_on.json").exists()


def raguard_clean_done(model: str, slug: str) -> bool:
    P = resolve(slug, model)
    n_q = len(rd(P.bench / "test_set.json") or [])
    for arm in ("four_layer", "raguard"):
        d = rd(P.out / f"raguard_sameset_clean_{arm}.json")
        if not d or d.get("aggregate", {}).get("benign", {}).get("n") != n_q:
            return False
    return True


def raguard_poison_done(model: str, slug: str) -> bool:
    P = resolve(slug, model)
    n_pairs = len(rd(P.poison / "l2_axis_pairs.json") or [])
    for arm in ("four_layer", "raguard"):
        d = rd(P.out / f"raguard_sameset_poison_{arm}.json")
        if not d or d.get("aggregate", {}).get("poison", {}).get("n") != n_pairs:
            return False
    return True


def run(cmd: list[str], env: dict | None = None, timeout: int = STAGE_TIMEOUT_S) -> int:
    log("  $ " + " ".join(str(c) for c in cmd))
    if DRY:
        return 0
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = -9
        log(f"  TIMEOUT after {timeout}s")
    log(f"  -> rc={rc} ({(time.time() - t0) / 60:.1f} min)")
    return rc


def main() -> int:
    global DRY, LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None,
                    help="comma list of 1k slugs (default: both)")
    ap.add_argument("--only-model", default=None,
                    help="comma list of models (default: both)")
    ap.add_argument("--skip", default="",
                    help="comma list of stages to skip: matrix,raguard,baselines,tracks")
    ap.add_argument("--log", type=Path, default=LOG,
                    help="driver log path (default preserves the historical "
                         "results/_1k_driver.log; pass a campaign-specific "
                         "path to keep runs separate)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    DRY = args.dry_run
    if args.log:
        LOG = args.log
    if DRY:
        log("(dry-run: commands are logged but not executed)")

    only_ds = ({s.strip() for s in args.only.split(",") if s.strip()}
               if args.only else None)
    only_m = ({s.strip() for s in args.only_model.split(",") if s.strip()}
              if args.only_model else None)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    cells = [(m, d) for m, d in CELLS
             if (not only_ds or d in only_ds) and (not only_m or m in only_m)]

    log(f"=== 1k suite: {len(cells)} cell(s); skip={sorted(skip) or 'none'} ===")
    failed: list[str] = []

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"

    # STAGE-MAJOR ordering, deliberately. The core tables (benign, attack set,
    # axis suite, L2, posture) all come out of the matrix pass, so finishing
    # all four matrices first makes the paper's main table readable ~12 h in
    # rather than ~30 h in.
    #
    # 2026-12-03: RAGuard and the 8 comparison arms are now run on BOTH model
    # columns (the non-Qwen skip was removed when the Llama gap was closed).
    # The Qwen column is the frozen paper-cited one; the Llama column is the
    # cross-model replication. Both scripts take `--model` and write into the
    # model-suffixed output root, so the frozen Qwen artefacts are untouched.
    if "matrix" not in skip:
        for model, slug in cells:
            P = resolve(slug, model)
            log(f"--- matrix: {model} x {slug} -> {P.out} ---")
            if matrix_done(model, slug):
                log("  matrix: already complete")
                continue
            menv = dict(env)
            menv["WITH_POSTURE"] = "1"
            menv["SAFERAG_ALLOW_FROZEN"] = "1"   # new 1k root; guard is model-keyed
            rc = run(["bash", str(MATRIX), model, slug], env=menv)
            if rc != 0:
                failed.append(f"{model}:{slug}:matrix")
            settle()

    if "raguard" not in skip:
        for model, slug in cells:
            P = resolve(slug, model)
            log(f"--- raguard: {model} x {slug} ---")
            if raguard_clean_done(model, slug):
                log("  raguard clean: already complete")
            else:
                cmd = [sys.executable, str(RAGUARD), "--dataset", slug,
                       "--model", model, "--scope", "clean"]
                # The script writes both arms at the end, so a partial file can
                # only mean a crash inside that loop; `--force` lets the retry
                # overwrite it instead of refusing forever.
                if any((P.out / f"raguard_sameset_clean_{a}.json").exists()
                       for a in ("four_layer", "raguard")):
                    cmd.append("--force")
                rc = run(cmd, env=env)
                if rc != 0:
                    failed.append(f"{model}:{slug}:raguard_clean")
                settle()
            if not raguard_poison_done(model, slug):
                cmd = [sys.executable, str(RAGUARD), "--dataset", slug,
                       "--model", model, "--scope", "poison",
                       "--poison-dir", str(P.poison), "--limit", "0"]
                if any((P.out / f"raguard_sameset_poison_{a}.json").exists()
                       for a in ("four_layer", "raguard")):
                    cmd.append("--force")
                rc = run(cmd, env=env)
                if rc != 0:
                    failed.append(f"{model}:{slug}:raguard_poison")
                settle()

    if "baselines" not in skip:
        for model, slug in cells:
            log(f"--- baselines: {model} x {slug} ---")
            rc = run([sys.executable, str(BASELINES), "--only", slug,
                      "--model", model], env=env)
            if rc != 0:
                failed.append(f"{model}:{slug}:baselines")
            settle()

    if "tracks" not in skip:
        for model, slug in cells:
            if model != "qwen25_3b":
                continue
            log(f"--- tracks: {slug} ---")
            rc = run([sys.executable, str(TRACKS), "--dataset", slug], env=env)
            if rc != 0:
                failed.append(f"{model}:{slug}:tracks")
            settle()

    log(f"=== done. failed={failed or 'none'} ===")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
