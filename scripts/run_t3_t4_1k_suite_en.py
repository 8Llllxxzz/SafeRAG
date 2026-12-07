#!/usr/bin/env python3
"""Detached, resumable driver for the 1k T3/T4 round.

Order:
  1. hotpotqa_en_1k: t3 (4 postures x 4 levels) + t4 (3 postures x 2 prompts)
  2. nq_en_1k:       t3 (4 postures x 4 levels)

Each stage delegates to run_tracks_en.py, which already:
  * runs one arm per process with a settle delay (16 GB box),
  * skips arms whose result file is already full length,
  * writes the cross-checks after the arms.

Run detached:

    Start-Process -WindowStyle Hidden -FilePath python `
      -ArgumentList 'scripts/run_t3_t4_1k_suite_en.py'
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "_t3_t4_1k_suite.log"
DRIVER = ROOT / "scripts" / "run_tracks_en.py"

STAGES = [
    ("hotpotqa_en_1k", "t3,t4"),
    ("nq_en_1k", "t3"),
]


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main() -> int:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    failed: list[str] = []
    for i, (slug, only) in enumerate(STAGES, 1):
        log(f"[stage {i}/{len(STAGES)}] dataset={slug} only={only} -- start")
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(DRIVER), "--dataset", slug, "--only", only],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        dt = (time.time() - t0) / 60
        tail = (proc.stdout or "").strip().splitlines()[-6:]
        for line in tail:
            log(f"    | {line}")
        if proc.returncode != 0:
            failed.append(f"{slug}/{only}")
            log(f"[stage {i}/{len(STAGES)}] FAILED rc={proc.returncode} "
                f"({dt:.1f} min)")
            for line in (proc.stderr or "").strip().splitlines()[-10:]:
                log(f"    ! {line}")
        else:
            log(f"[stage {i}/{len(STAGES)}] ok ({dt:.1f} min)")
    log(f"=== suite done. failed={failed or 'none'} ===")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
