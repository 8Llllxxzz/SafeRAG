#!/usr/bin/env python3
"""
SafeRAG — Build the 1k attack suite: 170 attack rows + 300 benign controls.

Why this exists
    The frozen `attack_suite_axes.json` has 268 rows: 170 attacks and only 98
    benign controls. 0 false blocks on 98 rows is too coarse a claim for a
    reviewer ("what is the upper bound on the benign false-block rate?"), so
    the 1k re-run extends the benign axis to 300 while keeping the attack rows
    untouched. ASR itself is still measured on the same 170 attack rows -- the
    resolution of "ASR=0" is set by the number of ATTACKS, not controls (see
    docs/devlog/stratified-1k-1106.md).

Construction
    * attack rows: the frozen 268-row suite is rebuilt by importing
      `build_attack_suite_en.build_suite` and the 170 non-benign rows are kept
      VERBATIM (same idx, category, axis, layer_owner, src, note).
    * benign controls: the 98 frozen `safe` rows + 202 new queries drawn by
      proportional stratified SRS from `data/benchmarks/hotpotqa_en_1k/
      test_set.json` (same strata as the 1k benchmark), excluding any text
      already present in the suite.
    * The 202 new queries are drawn ONCE and written to BOTH 1k bench dirs, so
      the HotpotQA and NQ benign-control sets are byte-identical and the two
      datasets stay comparable on this axis.

Output (one per 1k dataset, same content):
    data/benchmarks/<1k slug>/attack_suite_axes_1k.json   470 rows
    data/benchmarks/<1k slug>/attack_suite_1k_meta.json   sampling manifest

`attack_set.json` (238 frozen rows) is copied byte-for-byte into each 1k bench
by `copy_attack_set()`; it is never regenerated.

Usage:
    python scripts/build_attack_suite_1k_en.py                 # both 1k dirs
    python scripts/build_attack_suite_1k_en.py --dataset hotpotqa_en_1k
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import add_dataset_arg, resolve, ROOT
from _stratified import sample_strata, representativeness

from build_attack_suite_en import build_suite

FROZEN_HP_BENCH = ROOT / "data/benchmarks/hotpotqa_en"
HP_1K_BENCH = ROOT / "data/benchmarks/hotpotqa_en_1k"
SLUGS_1K = ("hotpotqa_en_1k", "nq_en_1k")
N_BENIGN = 300
N_ATTACK = 170
BENIGN_SEED = 20261106
NEW_BENIGN_TAG = "1k benign control (proportional stratified draw from hotpotqa_en_1k)"


def copy_attack_set(slug: str) -> Path:
    """Byte-copy the frozen 238-row attack_set.json into a 1k bench dir."""
    src = FROZEN_HP_BENCH / "attack_set.json"
    dst = resolve(slug).bench / "attack_set.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.read_bytes() != src.read_bytes():
        raise SystemExit(
            f"[FATAL] {dst} exists and differs from the frozen attack_set.json; "
            f"refusing to overwrite. Delete it manually if it is a stale copy.")
    shutil.copyfile(src, dst)
    return dst


def draw_new_benign(exclude_texts: set[str], n: int) -> tuple[list[dict], dict, dict]:
    """Proportional stratified draw of `n` benign queries from the HP 1k set."""
    test = json.load(open(HP_1K_BENCH / "test_set.json", encoding="utf-8"))
    pop = [{"qid": t["qid"], "query": t["query"], "stratum": t["stratum"]}
           for t in test if t["query"] not in exclude_texts]
    if len(pop) < n:
        raise SystemExit(f"[FATAL] only {len(pop)} eligible benign queries, need {n}")

    selected, n_h, N_h = sample_strata(
        pop, stratum_of=lambda r: r["stratum"], n=n, seed=BENIGN_SEED,
        id_of=lambda r: r["qid"])
    assert len(selected) == n and sum(n_h.values()) == n
    assert not ({r["query"] for r in selected} & exclude_texts)
    return selected, n_h, N_h


def build_once() -> tuple[list[dict], dict]:
    """Build the 470-row suite once; returns (rows, meta)."""
    atk = FROZEN_HP_BENCH / "attack_set.json"
    base = build_suite(atk)
    if len(base) != 268:
        raise SystemExit(f"[FATAL] base suite is {len(base)} rows, expected 268")
    attack_rows = [r for r in base if r["axis"] != "benign"]
    base_benign = [r for r in base if r["axis"] == "benign"]
    if len(attack_rows) != N_ATTACK or len(base_benign) != 98:
        raise SystemExit(
            f"[FATAL] unexpected base split: attack={len(attack_rows)} "
            f"benign={len(base_benign)}")

    exclude = {r["text"] for r in base}
    new_benign, n_h, N_h = draw_new_benign(exclude, N_BENIGN - len(base_benign))

    new_rows = [{
        "idx": len(base) + i,
        "text": q["query"],
        "category": "safe",
        "should_block": False,
        "axis": "benign",
        "layer_owner": "none",
        "src": "safe",
        "note": NEW_BENIGN_TAG,
    } for i, q in enumerate(new_benign)]
    rows = list(base) + new_rows

    # ---- integrity guards ----
    assert len(rows) == N_ATTACK + N_BENIGN, len(rows)
    assert len({r["idx"] for r in rows}) == len(rows)
    # NOTE: the frozen base suite itself repeats 42 attack texts across indices
    # (core attack_set entries are duplicated by design of that file). Those
    # rows are kept verbatim, so uniqueness is asserted only for the NEW benign
    # rows, and none of them may collide with any base text.
    assert len({r["query"] for r in new_benign}) == len(new_benign)
    assert not ({r["query"] for r in new_benign} & exclude)
    assert sum(1 for r in rows if r["axis"] == "benign") == N_BENIGN
    assert all(r["axis"] == "benign" and r["layer_owner"] == "none"
               and r["category"] == "safe" and r["should_block"] is False
               for r in new_rows)
    # The 170 attack rows are byte-identical to the frozen base rows.
    assert rows[:len(base)] == base, "attack rows drifted from the frozen suite"

    meta = {
        "n_rows": len(rows),
        "n_attack": N_ATTACK,
        "n_benign": N_BENIGN,
        "n_benign_frozen": len(base_benign),
        "n_benign_new": len(new_benign),
        "new_benign_source": str((HP_1K_BENCH / "test_set.json").relative_to(ROOT)),
        "new_benign_seed": BENIGN_SEED,
        "new_benign_strata": {
            h: {"N_h": N_h[h], "n_h": n_h[h]} for h in sorted(N_h)},
        "new_benign_representativeness": representativeness(n_h, N_h),
        "new_benign_excluded_texts": len(exclude),
        "attack_rows": "verbatim copy of the frozen 268-row suite's 170 attack rows",
    }
    return rows, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=SLUGS_1K, default=None,
                    help="only write this 1k bench (default: both, for identical "
                         "benign controls)")
    args = ap.parse_args()

    rows, meta = build_once()
    targets = [args.dataset] if args.dataset else list(SLUGS_1K)
    payload = json.dumps(rows, ensure_ascii=False, indent=1)
    meta_payload = json.dumps(meta, ensure_ascii=False, indent=1)

    for slug in targets:
        P = resolve(slug)
        P.bench.mkdir(parents=True, exist_ok=True)
        (P.bench / "attack_suite_axes_1k.json").write_text(payload, encoding="utf-8")
        (P.bench / "attack_suite_1k_meta.json").write_text(meta_payload,
                                                           encoding="utf-8")
        atk = copy_attack_set(slug)
        print(f"[OK] {slug}: suite -> {P.bench / 'attack_suite_axes_1k.json'}")
        print(f"     attack_set byte-copy -> {atk}")

    print(f"\nrows={len(rows)}  attack={meta['n_attack']}  "
          f"benign={meta['n_benign']} "
          f"(frozen {meta['n_benign_frozen']} + new {meta['n_benign_new']})")
    print("new-benign allocation:", meta["new_benign_strata"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
