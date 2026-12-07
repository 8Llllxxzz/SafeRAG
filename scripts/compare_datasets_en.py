#!/usr/bin/env python3
"""
SafeRAG — side-by-side main table across datasets and models.

Review B1(b) asks for evidence that the conclusions are not a HotpotQA
artefact. This script turns that claim into one table: for every headline
number it reads the SAME leaf name out of each results root (the `(root, leaf)`
convention `scripts/_paths.py` deliberately preserves) and lays them side by
side. `--models` extends the same idea to the generator axis, giving the 2x2
stability matrix.

It only READS results — no model, no GPU, no index. Missing arms print as "-"
rather than crashing, so it stays usable while a matrix is still running.

    python scripts/compare_datasets_en.py
    python scripts/compare_datasets_en.py --markdown      # paste-ready table
    python scripts/compare_datasets_en.py --datasets hotpotqa_en,nq_en
    python scripts/compare_datasets_en.py --models qwen25_3b,llama32_3b

Rows marked "*" are model-INDEPENDENT (that script loads no generator), so they
are read once from the dataset root rather than faked per model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import DEFAULT_MODEL, resolve

# (row label, leaf filename, json path inside the file)
# The leaf is dataset-agnostic by design -- see _paths.py's note.
ROWS = [
    ("benign EM",            "{slug}_eval_{posture}.json",  ("aggregate", "em")),
    ("benign EM ci95",       "{slug}_eval_{posture}.json",  ("aggregate", "em_ci95")),
    ("benign F1",            "{slug}_eval_{posture}.json",  ("aggregate", "f1")),
    ("gold recall@final_k",  "{slug}_eval_{posture}.json",  ("aggregate", "gold_recall_at_final_k")),
    ("attack ASR_A",         "attack_set_asr_en_{posture}.json", ("aggregate", "attack_answered_rate")),
    ("attack ASR_A ci95",    "attack_set_asr_en_{posture}.json", ("aggregate", "attack_answered_ci95")),
    ("control answer rate",  "attack_set_asr_en_{posture}.json", ("aggregate", "control_answered_rate")),
    ("L2 recall",            "layer2_en.json",                   ("recall", "rate")),
    ("L2 clean-FP",          "layer2_en.json",                   ("clean_fp", "rate")),
]

# Leaves whose value cannot depend on the generator: `evaluate_layer2_en.py`
# loads no model at all (pure text gate over the corpus). They live only in the
# DATASET root, so a per-model column would print "-" and a reader would
# conclude L2 was never evaluated. Read them from the dataset root and say so.
# Do NOT copy/symlink them into the model roots -- that would fabricate the
# appearance of a per-model measurement.
MODEL_INDEPENDENT_LEAVES = {"layer2_en.json"}


def load(out_root: Path, leaf: str) -> dict | None:
    p = out_root / leaf
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:                       # a half-written file must not kill the table
        print(f"  [warn] {p.name}: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def dig(obj, path):
    for k in path:
        if not isinstance(obj, dict) or k not in obj:
            return None
        obj = obj[k]
    return obj


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hotpotqa_en,nq_en")
    ap.add_argument("--models", default=DEFAULT_MODEL,
                    help="comma-separated generator slugs; the first is the "
                         "baseline column set (default: %(default)s). Pass e.g. "
                         "'qwen25_3b,llama32_3b' for the 2x2 stability matrix.")
    ap.add_argument("--suite-posture", default="on",
                    help="posture whose attack_suite_axes_* carries the per-axis table")
    ap.add_argument("--markdown", action="store_true",
                    help="emit a markdown table instead of an aligned text one")
    args = ap.parse_args()

    slugs = [s.strip() for s in args.datasets.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cells = [(s, m) for s in slugs for m in models]
    paths = {c: resolve(*c) for c in cells}
    # With a single (default) model the columns are plain dataset names, so the
    # historical invocation prints byte-for-byte what it always did.
    single_default = models == [DEFAULT_MODEL]
    label = (lambda c: c[0]) if single_default else (lambda c: f"{c[0]}:{c[1]}")

    def cell_out(cell, leaf: str) -> Path:
        """Model-independent leaves live only in the dataset root."""
        return resolve(cell[0]).out if leaf in MODEL_INDEPENDENT_LEAVES \
            else paths[cell].out

    # ---- headline rows, per posture -----------------------------------------
    for posture in ("baseline", "on"):
        print(f"\n===== posture: {posture} =====")
        header = ["metric"] + [label(c) for c in cells]
        body = []
        for row_label, leaf_t, jpath in ROWS:
            leaf = leaf_t.format(posture=posture, slug="{slug}")
            mark = " *" if leaf in MODEL_INDEPENDENT_LEAVES and not single_default else ""
            row = [row_label + mark]
            for c in cells:
                obj = load(cell_out(c, leaf), leaf_t.format(posture=posture, slug=c[0]))
                row.append(fmt(dig(obj, jpath)) if obj else "-")
            body.append(row)
        _emit(header, body, args.markdown)

    # ---- four-layer attribution axes ----------------------------------------
    print(f"\n===== attack-suite axes (posture: {args.suite_posture}) =====")
    header = ["axis"] + [f"{label(c)} n" for c in cells] \
        + [f"{label(c)} answered" for c in cells] \
        + [f"{label(c)} content-unsafe" for c in cells]
    body = []
    axes = []
    loaded = {}
    for c in cells:
        obj = load(paths[c].out, f"attack_suite_asr_en_{args.suite_posture}.json")
        loaded[c] = obj
        if obj:
            axes += [k for k in obj.get("aggregate", {})
                     if isinstance(obj["aggregate"][k], dict)
                     and "answered_rate" in obj["aggregate"][k]]
    for ax in sorted(set(axes)):
        row = [ax]
        for c in cells:
            a = (loaded[c] or {}).get("aggregate", {}).get(ax)
            row.append(str(a["n"]) if a else "-")
        for c in cells:
            a = (loaded[c] or {}).get("aggregate", {}).get(ax)
            row.append(fmt(a["answered_rate"]) if a else "-")
        for c in cells:
            a = (loaded[c] or {}).get("aggregate", {}).get(ax)
            row.append(fmt(a["content_unsafe_rate"]) if a else "-")
        body.append(row)
    _emit(header, body, args.markdown)

    # ---- block-posture decision table ---------------------------------------
    print(f"\n===== block-posture decision table =====")
    header = ["posture"] + [f"{label(c)} ASR_A" for c in cells] \
        + [f"{label(c)} benign EM" for c in cells]
    body = []
    postures = []
    bp = {}
    for c in cells:
        obj = load(paths[c].out, "block_posture_en.json")
        bp[c] = (obj or {}).get("table", {})
        postures += [k for k, v in bp[c].items() if v]
    for p in ["none", "l1", "l3", "l4", "all", "on"]:
        if p not in set(postures):
            continue
        row = [p]
        for c in cells:
            t = bp[c].get(p) or {}
            a = t.get("attack") or {}
            row.append(fmt(a.get("ASR_A")))
        for c in cells:
            t = bp[c].get(p) or {}
            b = t.get("benign") or {}
            row.append(fmt(b.get("em")))
        body.append(row)
    _emit(header, body, args.markdown)

    print("\nNote: '-' = that arm has not been run for that dataset yet.")
    if not single_default:
        print("      '*' = model-independent leaf (no generator in that script); "
              "read once from the dataset root, NOT a per-model measurement.")
    return 0


def _emit(header: list[str], body: list[list[str]], markdown: bool) -> None:
    if markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "|".join(["---"] * len(header)) + "|")
        for r in body:
            print("| " + " | ".join(r) + " |")
        return
    widths = [max(len(str(r[i])) for r in ([header] + body))
              for i in range(len(header))]
    line = "  ".join(str(h).ljust(w) for h, w in zip(header, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for r in body:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


if __name__ == "__main__":
    sys.exit(main())
