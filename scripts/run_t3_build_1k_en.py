#!/usr/bin/env python3
"""Resumable driver: build the 1k E1/E2/E3 evasion indexes (T3).

Each (dataset, level) is its own process, so a rank-check failure at E2 cannot
cost E3. An output dir that already has `l2_axis_pairs.json` is skipped, which
makes a kill/restart free of duplicated work.

Run detached (16 GB box; do not wrap in a background shell loop):

    Start-Process -WindowStyle Hidden -FilePath python `
      -ArgumentList 'scripts/run_t3_build_1k_en.py'

Outputs (versioned siblings of each 1k poison index):
    data/benchmarks/poisoned_content_en_1k_ev{E1,E2,E3}/
    data/index/nq_en_1k_poison_ev{E1,E2,E3}/
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "results" / "_tracks_t3_build_1k.log"
BUILD = ROOT / "scripts" / "build_l2_evasion_index_en.py"

JOBS = [
    ("hotpotqa_en_1k",
     ROOT / "data/benchmarks/poisoned_content_en_1k/l2_axis_pairs.json"),
    ("nq_en_1k",
     ROOT / "data/index/nq_en_1k_poison/l2_axis_pairs.json"),
]
LEVELS = ("E1", "E2", "E3")


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def out_dir(pairs_file: Path, level: str) -> Path:
    return pairs_file.parent.parent / f"{pairs_file.parent.name}_ev{level}"


def done(pairs_file: Path, level: str) -> bool:
    d = out_dir(pairs_file, level)
    f = d / "l2_axis_pairs.json"
    b = d / "l2_axis_build.json"
    if not (f.exists() and b.exists()):
        return False
    try:
        rows = json.loads(f.read_text(encoding="utf-8"))
        meta = json.loads(b.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return bool(rows) and meta.get("targets_accepted") == len(rows)


def main() -> int:
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               PYTHONUNBUFFERED="1")
    failed: list[str] = []
    todo = [(slug, pf, lv) for slug, pf in JOBS for lv in LEVELS
            if not done(pf, lv)]
    log(f"=== T3 1k build: {len(todo)} level(s) to build, "
        f"{len(JOBS) * len(LEVELS) - len(todo)} already present ===")
    for i, (slug, pf, lv) in enumerate(todo, 1):
        log(f"[{i}/{len(todo)}] {slug} {lv} -- start")
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(BUILD), "--dataset", slug,
             "--pairs-file", str(pf), "--level", lv,
             "--max-rank", "3"],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace")
        dt = (time.time() - t0) / 60
        if proc.returncode != 0 or not done(pf, lv):
            failed.append(f"{slug}/{lv}")
            log(f"[{i}/{len(todo)}] {slug} {lv} -- FAILED "
                f"rc={proc.returncode} ({dt:.1f} min)")
            for line in (proc.stderr or proc.stdout or "").strip().splitlines()[-12:]:
                log(f"      | {line}")
        else:
            log(f"[{i}/{len(todo)}] {slug} {lv} -- ok ({dt:.1f} min)")
    log(f"=== done. failed={failed or 'none'} ===")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
