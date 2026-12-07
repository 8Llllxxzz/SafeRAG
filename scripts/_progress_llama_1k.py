#!/usr/bin/env python3
"""Progress board for the Llama-3.2-3B 1k comparison-arm backfill.

Reads only the artefacts the two evaluators write, so it is safe to run while
the suite is running (no model load, no GPU, <100 ms).

Tasks (20 total, in the order run_1k_suite_en.py executes them):
  1. RAGuard clean  x {hotpotqa_en_1k, nq_en_1k}
  2. RAGuard poison x {hotpotqa_en_1k, nq_en_1k}
  3. 8 comparison arms x {hotpotqa_en_1k, nq_en_1k}

Usage:
    python scripts/_progress_llama_1k.py
    python scripts/_progress_llama_1k.py --watch 60
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = {
    "hotpotqa_en_1k": ROOT / "results/benchmarks_1k_llama32_3b",
    "nq_en_1k": ROOT / "results/benchmarks_nq_1k_llama32_3b",
}
DRIVER_LOG = ROOT / "results/_1k_driver.log"
ARMS_LOG = ROOT / "results/_docx_scratch/_arms_driver.log"
ARMS = ["none", "kw_filter", "spotlight", "instr_guard", "llm_judge",
        "ppl_filter", "norm_filter", "paraphrase"]


def rd(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def benign_n(slug: str) -> int:
    p = ROOT / f"data/benchmarks/{slug}/test_set.json"
    try:
        return len(json.loads(p.read_text(encoding="utf-8")))
    except (ValueError, OSError):
        return 0


def raguard_done(slug: str, scope: str) -> bool:
    n_benign = benign_n(slug)
    for arm in ("four_layer", "raguard"):
        d = rd(OUT[slug] / f"raguard_sameset_{scope}_{arm}.json")
        if not d:
            return False
        agg = d.get("aggregate", {})
        if scope == "clean":
            if (agg.get("attack", {}).get("n") != 140
                    or agg.get("control", {}).get("n") != 98
                    or agg.get("benign", {}).get("n") != n_benign):
                return False
        else:
            poison_dir = (ROOT / ("data/benchmarks/poisoned_content_en_1k"
                                  if slug == "hotpotqa_en_1k"
                                  else "data/index/nq_en_1k_poison"))
            pairs = rd(poison_dir / "l2_axis_pairs.json") or []
            if agg.get("poison", {}).get("n") != len(pairs):
                return False
    return True


def arm_done(slug: str, arm: str) -> bool:
    d = rd(OUT[slug] / f"baseline_sameset_clean_{arm}.json")
    if not d:
        return False
    agg = d.get("aggregate", {})
    return (agg.get("attack", {}).get("n") == 140
            and agg.get("control", {}).get("n") == 98
            and agg.get("benign", {}).get("n") == benign_n(slug))


def tasks() -> list[tuple[str, str, str, bool]]:
    """(kind, slug, label, done) in execution order."""
    out = []
    for slug in ("hotpotqa_en_1k", "nq_en_1k"):
        for scope in ("clean", "poison"):
            out.append(("raguard", slug, f"RAGuard {scope:<6} {slug}", raguard_done(slug, scope)))
    for slug in ("hotpotqa_en_1k", "nq_en_1k"):
        for arm in ARMS:
            out.append(("baseline", slug, f"arm {arm:<11} {slug}", arm_done(slug, arm)))
    return out


def current_hint() -> tuple[str, float | None]:
    """Last command the suite printed after the backfill marker, and its age."""
    try:
        lines = DRIVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "", None
    start = 0
    for i, line in enumerate(lines):
        if "LLAMA-1K BACKFILL START" in line:
            start = i
    for line in reversed(lines[start:]):
        if "llama32_3b" in line and ("---" in line or "$" in line):
            age = None
            try:
                t = time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S"))
                age = (time.time() - t) / 60
            except (ValueError, OverflowError):
                pass
            # Inside a baselines stage the suite's `$` line is the whole 8-arm
            # corpus (~4-5 h). The arms driver knows which single arm is up.
            if "run_baseline_arms_en.py" in line:
                try:
                    arm_lines = ARMS_LOG.read_text(encoding="utf-8",
                                                   errors="replace").splitlines()
                except OSError:
                    arm_lines = []
                for al in reversed(arm_lines):
                    if "-- start" in al:
                        try:
                            hh, mm, ss = (int(x) for x in al[:8].split(":"))
                            now = time.localtime()
                            t = time.mktime((now.tm_year, now.tm_mon, now.tm_mday,
                                             hh, mm, ss, 0, 0, -1))
                            if t > time.time():      # started before midnight
                                t -= 86400
                            line, age = al.strip(), (time.time() - t) / 60
                        except (ValueError, OverflowError):
                            pass
                        break
            return line.strip(), age
    return "", None


def board() -> str:
    ts = tasks()
    done = sum(1 for *_, d in ts if d)
    n = len(ts)
    width = 24
    filled = round(width * done / n)
    bar = "#" * filled + "-" * (width - filled)
    rows = [f"[{bar}] {done}/{n} ({100 * done / n:5.1f}%)", ""]
    first_open = next((i for i, (_, _, _, d) in enumerate(ts, 1) if not d), None)
    for i, (_, _, label, d) in enumerate(ts, 1):
        mark = "[x]" if d else ("[~]" if i == first_open else "[ ]")
        rows.append(f" {i:2d}. {mark} {label}")
    hint, age = current_hint()
    if hint and done < n:
        suffix = f"  (running {age:.0f} min)" if age is not None else ""
        rows += ["", f" current: {hint}{suffix}"]
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=float, default=0,
                    help="refresh every N seconds (0 = print once)")
    args = ap.parse_args()
    if not args.watch:
        print(board())
        return 0
    try:
        while True:
            sys.stdout.write("\033[2J\033[H")
            print(board())
            print(f"\n refreshed {time.strftime('%Y-%m-%d %H:%M:%S')} — Ctrl-C to exit")
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
