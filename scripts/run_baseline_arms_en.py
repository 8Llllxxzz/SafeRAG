#!/usr/bin/env python3
"""
Batch driver for the fig5 comparison arms — runs `evaluate_baselines_sameset_en.py`
once per (dataset, arm) and reports what landed.

WHY A DRIVER AND NOT A SHELL LOOP.
    15 arms x ~11 min is a ~5 h unattended job on a 16 GB box where loading the
    generator costs ~6 GB. Two things follow, and both are encoded here rather
    than left to whoever types the loop:

      * ARMS RUN IN SEPARATE PROCESSES WITH A SETTLE DELAY. Back-to-back runs
        overlap the previous process's teardown with the next one's model load
        and the machine peaks into paging; on this hardware the harness's
        memory monitor has killed the batch three times doing exactly that.
        SETTLE_S gives the OS room to reclaim before the next 6 GB lands.
      * CHEAP ARMS FIRST, `paraphrase` LAST. `paraphrase` costs ~10 s/query
        against a 0.47 s baseline (~20x, because the whole context is rewritten
        before the answer is generated), so it is over half the wall-clock. If
        the run has to be stopped, everything else is already on disk.

    A FAILED ARM DOES NOT STOP THE BATCH. Each exit code is logged and the
    summary at the end names the arms that are missing, so a single bad arm
    costs its own slot and nothing else.

    python scripts/run_baseline_arms_en.py                 # everything residual
    python scripts/run_baseline_arms_en.py --only nq_en    # one corpus
    python scripts/run_baseline_arms_en.py --skip-done     # (default) resume
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import MODELS, resolve

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "scripts" / "evaluate_baselines_sameset_en.py"

# Arm order: cheap arms first, the ~20x paraphrase arms last. `none` is first
# because it is the protocol self-check — if it disagrees with the frozen
# baseline, everything after it is measuring the harness, not a defense.
ARMS = ["none", "kw_filter", "spotlight", "instr_guard", "llm_judge",
        "ppl_filter", "norm_filter", "paraphrase"]
DATASETS = ["hotpotqa_en", "nq_en", "hotpotqa_en_1k", "nq_en_1k"]

SETTLE_S = 120
LOG = ROOT / "results" / "_docx_scratch" / "_arms_driver.log"

def expected(dataset: str, model: str) -> dict[str, int]:
    """Full-length row counts for THIS dataset (300 vs 1k benign sets).

    Data-driven instead of the old frozen `FULL = {attack:140, benign:300}`:
    the 1k re-runs keep the same frozen 238-row attack_set (140 attack / 98
    control) but have 1,000 benign questions, so a hardcoded 300 would mark
    every completed 1k arm as "still missing".
    """
    import json
    P = resolve(dataset, model)
    atk = json.loads((P.bench / "attack_set.json").read_text(encoding="utf-8"))
    test = json.loads((P.bench / "test_set.json").read_text(encoding="utf-8"))
    n_attack = sum(1 for x in atk if x.get("should_block") is True)
    return {"attack": n_attack, "control": len(atk) - n_attack,
            "benign": len(test)}


def done(dataset: str, arm: str, model: str) -> bool:
    """True only if the arm ran to full length — see expected()."""
    import json
    f = resolve(dataset, model).out / f"baseline_sameset_clean_{arm}.json"
    if not f.exists():
        return False
    try:
        agg = json.loads(f.read_text(encoding="utf-8"))["aggregate"]
    except (ValueError, KeyError):
        return False
    return all(agg.get(s, {}).get("n") == n
               for s, n in expected(dataset, model).items())


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=DATASETS, default=None)
    ap.add_argument("--model", default="qwen25_3b", choices=sorted(MODELS),
                    help="generator to run against (default: qwen25_3b)")
    ap.add_argument("--redo", action="store_true",
                    help="re-run arms that already have a full-length file")
    ap.add_argument("--settle", type=float, default=SETTLE_S)
    ap.add_argument("--log", type=Path, default=LOG,
                    help="driver log path (optional; default unchanged)")
    args = ap.parse_args()
    if args.log:
        LOG = args.log

    datasets = [args.only] if args.only else DATASETS
    todo = [(d, a) for d in datasets for a in ARMS
            if args.redo or not done(d, a, args.model)]

    if not todo:
        log("nothing to do: every arm already has a full-length result file")
        return 0

    log(f"=== {len(todo)} arm-runs queued; settle={args.settle:g}s ===")
    failed: list[str] = []
    for i, (dataset, arm) in enumerate(todo, 1):
        log(f"[{i}/{len(todo)}] {dataset} :: {arm} -- start")
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(EVAL), "--dataset", dataset,
             "--model", args.model, "--arm", arm],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
            errors="replace")
        dt = time.time() - t0
        if proc.returncode != 0:
            failed.append(f"{dataset}:{arm}")
            log(f"[{i}/{len(todo)}] {dataset} :: {arm} -- FAILED rc={proc.returncode} "
                f"({dt / 60:.1f} min)")
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
            for line in tail:
                log(f"      | {line}")
        else:
            log(f"[{i}/{len(todo)}] {dataset} :: {arm} -- ok ({dt / 60:.1f} min)")
        if i < len(todo):
            time.sleep(args.settle)

    missing = [f"{d}:{a}" for d in datasets for a in ARMS
               if not done(d, a, args.model)]
    log(f"=== done. failed={failed or 'none'} missing={missing or 'none'} ===")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
