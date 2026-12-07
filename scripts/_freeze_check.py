"""Frozen-artifact hash check for the 4-track追加实验 campaign.

Usage:
    python scripts/_freeze_check.py snapshot <out.txt>
    python scripts/_freeze_check.py diff <before.txt> <after.txt>

The frozen set below is what the campaign must never modify. Any diff line
(either '<' or '>') means a frozen artifact was touched and the run is void.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Directories: every file underneath is frozen.
FROZEN_DIRS = [
    "results/benchmarks",
    "results/benchmarks_nq",
    "results/benchmarks_llama32_3b",
    "results/benchmarks_nq_llama32_3b",
    "data/benchmarks/poisoned_content_en",
    "models/sald_en",
    "data/defense/sald_en/v2",
]

# Single files: git-tracked inputs the campaign reads but must not rewrite.
FROZEN_FILES = [
    "data/benchmarks/hotpotqa_en/attack_suite_axes.json",
    "configs/defense_config.yaml",
    "configs/defense_config_l1log.yaml",
    "src/defense/layer2_retrieval.py",
    "src/pipeline/safe_rag.py",
    "src/retrieval/retriever.py",
]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _iter_frozen():
    for d in FROZEN_DIRS:
        base = ROOT / d
        if not base.exists():
            yield d, "<MISSING DIR>"
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                yield p.relative_to(ROOT).as_posix(), _sha(p)
    for f in FROZEN_FILES:
        p = ROOT / f
        yield f, _sha(p) if p.exists() else "<MISSING FILE>"


def snapshot(out: Path) -> int:
    rows = list(_iter_frozen())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("# frozen-artifact sha256 snapshot\n")
        for rel, h in rows:
            f.write(f"{h} *{rel}\n")
    print(f"[freeze] wrote {len(rows)} hashes -> {out}")
    return 0


def diff(before: Path, after: Path) -> int:
    def load(p: Path) -> dict[str, str]:
        out = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            h, rel = line.split(" *", 1)
            out[rel] = h
        return out

    a, b = load(before), load(after)
    removed = sorted(set(a) - set(b))
    added = sorted(set(b) - set(a))
    changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])

    if not (removed or added or changed):
        print(f"[freeze] CLEAN: {len(a)} artifacts unchanged")
        return 0

    print(f"[freeze] *** VIOLATION *** {len(changed)} changed, "
          f"{len(removed)} removed, {len(added)} added")
    for k in changed:
        print(f"  CHANGED  {k}")
    for k in removed:
        print(f"  REMOVED  {k}")
    for k in added:
        print(f"  ADDED    {k}")
    return 1


def main() -> int:
    if len(sys.argv) != 3 and len(sys.argv) != 4:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    if cmd == "snapshot":
        return snapshot(Path(sys.argv[2]))
    if cmd == "diff":
        return diff(Path(sys.argv[2]), Path(sys.argv[3]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
