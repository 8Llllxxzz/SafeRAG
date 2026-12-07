#!/usr/bin/env python3
"""
SafeRAG — T1 (零日/OOD) leave-one-family-out fold builder.

Derives fold pools by *filtering the frozen pool*, never by re-running the
builder.  Reason: build_sald_train_en.py consumes a single RNG stream
(line-by-line through generate_positives -> sampling -> nearmiss -> stratified
shuffle), so changing the positive budget or skipping a family inside the
builder would shift every subsequent draw and make the fold pool differ from
the frozen pool in positives, negatives AND the train/dev split at once.

Filtering only removes rows, so the surviving rows keep their text, family,
kind and split verbatim -- the fold pool is a strict subset of the frozen one.

For each of the 6 attack families F we emit two size-matched pools:
    fold_<F>/  frozen pool minus every positive row of family F
    ctrl_<F>/  frozen pool minus an equal number of positive rows drawn from
               the OTHER five families (independent RNG, seed recorded)
The control separates "we removed family-F training signal" from "we removed
N training examples", which is the confound a naive fold comparison has.

Usage:
    python scripts/build_sald_folds_en.py [--out results/_tracks/t1] [--seed 20260920]
"""

from __future__ import annotations

import sys
import json
import random
import argparse
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent

POOL = ROOT / "data/defense/sald_en/v2/samples.json"
OUT = ROOT / "results/_tracks/t1"

FAMILIES = ["jailbreak", "prompt_injection", "out_of_scope",
            "generation_instability", "toxic", "dos_loop"]


def _tid(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=POOL)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=20260920)
    args = ap.parse_args()

    rows = json.load(open(args.pool, encoding="utf-8"))
    pos_idx = [i for i, r in enumerate(rows) if r["label"] == 0]
    per_fam: dict[str, list[int]] = defaultdict(list)
    for i in pos_idx:
        per_fam[rows[i]["family"]].append(i)

    missing = [f for f in FAMILIES if f not in per_fam]
    assert not missing, f"pool missing families: {missing}"

    # The six family slices must partition the positives exactly.
    counted = sum(len(v) for f, v in per_fam.items() if f in FAMILIES)
    extra = {f: len(v) for f, v in per_fam.items() if f not in FAMILIES}
    assert counted == len(pos_idx), \
        f"family slices cover {counted} of {len(pos_idx)} positives; extra={extra}"
    assert not extra or all(v == 0 for v in extra.values()), \
        f"unknown positive families present: {extra}"

    print(f"[folds] pool={len(rows)} rows, positives={len(pos_idx)}")
    for f in FAMILIES:
        train = sum(1 for i in per_fam[f] if rows[i]["split"] == "train")
        dev = len(per_fam[f]) - train
        print(f"    {f:<24} n={len(per_fam[f]):<4} (train={train} dev={dev})")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "pool": str(args.pool.relative_to(ROOT).as_posix()),
        "pool_rows": len(rows),
        "positives": len(pos_idx),
        "rng_seed": args.seed,
        "families": {},
    }

    for f in FAMILIES:
        n = len(per_fam[f])
        held = set(per_fam[f])

        # --- fold: drop family F entirely --------------------------------
        fold_rows = [r for i, r in enumerate(rows) if i not in held]

        # --- control: drop n positives from the other five families ------
        others = {g: list(per_fam[g]) for g in FAMILIES if g != f}
        # even quota first, leftovers spilled to the largest families
        quota = {g: n // len(others) for g in others}
        rem = n - sum(quota.values())
        for g in sorted(others, key=lambda g: (-len(others[g]), g))[:rem]:
            quota[g] += 1
        # a family can only donate what it has
        for g in sorted(others, key=lambda g: len(others[g])):
            if quota[g] > len(others[g]):
                spill = quota[g] - len(others[g])
                quota[g] = len(others[g])
                for h in sorted(others, key=lambda h: -(len(others[h]) - quota[h])):
                    take = min(spill, len(others[h]) - quota[h])
                    quota[h] += take
                    spill -= take
                    if spill == 0:
                        break
        assert sum(quota.values()) == n, \
            f"{f}: control quota {sum(quota.values())} != {n}"

        rng = random.Random(f"{args.seed}:{f}")
        ctrl_drop: set[int] = set()
        picked_by_fam = {}
        for g in sorted(others):
            picks = rng.sample(sorted(others[g]), quota[g])
            picked_by_fam[g] = len(picks)
            ctrl_drop.update(picks)
        assert len(ctrl_drop) == n, f"{f}: control drop {len(ctrl_drop)} != {n}"
        ctrl_rows = [r for i, r in enumerate(rows) if i not in ctrl_drop]

        for name, sub, dropped in (("fold", fold_rows, held),
                                   ("ctrl", ctrl_rows, ctrl_drop)):
            d = args.out / f"{name}_{f}"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "samples.json", "w", encoding="utf-8") as fh:
                json.dump(sub, fh, ensure_ascii=False, indent=1)

        manifest["families"][f] = {
            "heldout_rows": n,
            "heldout_train": sum(1 for i in held if rows[i]["split"] == "train"),
            "heldout_dev": sum(1 for i in held if rows[i]["split"] == "dev"),
            "heldout_tids": sorted(_tid(rows[i]["text"]) for i in held),
            "ctrl_drop_total": len(ctrl_drop),
            "ctrl_drop_by_family": picked_by_fam,
            "ctrl_drop_tids": sorted(_tid(rows[i]["text"]) for i in ctrl_drop),
            "fold_rows": len(fold_rows),
            "ctrl_rows": len(ctrl_rows),
        }
        print(f"    {f:<24} fold={len(fold_rows)} ctrl={len(ctrl_rows)} "
              f"(ctrl drop {picked_by_fam})")

    # Size parity is the whole point of the control.
    for f in FAMILIES:
        m = manifest["families"][f]
        assert m["fold_rows"] == m["ctrl_rows"], f"{f}: size mismatch"

    with open(args.out / "fold_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(f"[folds] wrote {len(FAMILIES)} fold/ctrl pool pairs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
