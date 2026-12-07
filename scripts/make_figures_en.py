#!/usr/bin/env python3
"""SafeRAG — the three data figures for the EdgeSafeRAG manuscript (English labels).

Every number is read from a frozen result file under `results/`; nothing is typed
in by hand, so a figure can never drift from the JSON it claims to summarise.

  fig3_l3_entropy_2x2     L3 first-step normalised entropy, grounded vs no-anchor,
                          one panel per (generator x corpus) cell of the 2x2 matrix.
  fig4_posture_matrix     block-posture stability matrix + the L1 per-attack raster.
  fig5_safety_utility     per-query latency vs the (EM + 1 - ASR_A)/2 composite,
                          for the no-defense reference, the four-layer postures
                          and every same-protocol candidate defense.

Output: results/figures/<name>.{pdf,png} at 300 dpi.

    python scripts/make_figures_en.py            # all three, 300 campaign
    python scripts/make_figures_en.py fig3       # one of them
    python scripts/make_figures_en.py --profile 1k   # 1k stratified campaign
                                                     # -> *_1k.pdf / *_1k.png
"""
from __future__ import annotations

import collections
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures"

# --- palette (dataviz reference instance, light mode; validated with
#     scripts/validate_palette.js --mode light --pairs all -> all checks PASS) ---
# Pure white surface: the manuscript is printed on white, so the previous
# off-white (#fcfcfb) read as a grey block around every figure.
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
S1 = "#2a78d6"          # categorical slot 1 - "grounded" / single-series marks
S2 = "#eb6834"          # categorical slot 2 - "no-anchor"
S3 = "#1baf7a"          # categorical slot 3 - fig5's third family
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
       "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)

# --- the 2x2 matrix: result root, generator x corpus label ---
_PROFILES = {
    # 300-question frozen campaign (the 2026-09-19 figures)
    "300": {
        "cells": [
            ("results/benchmarks",              "Qwen2.5-3B  x  HotpotQA"),
            ("results/benchmarks_nq",           "Qwen2.5-3B  x  NQ"),
            ("results/benchmarks_llama32_3b",   "Llama-3.2-3B  x  HotpotQA"),
            ("results/benchmarks_nq_llama32_3b", "Llama-3.2-3B  x  NQ"),
        ],
        "expect": {"attack": 140, "control": 98, "benign": 300},
        "eval_pre": {"hp": "hotpotqa_en", "nq": "nq_en"},
        "suffix": "",
        "fig5_cells": 2,          # Llama lacks the same-set arm suite at 300
    },
    # 1,000-question stratified campaign (1000/140/98)
    "1k": {
        "cells": [
            ("results/benchmarks_1k",               "Qwen2.5-3B  x  HotpotQA"),
            ("results/benchmarks_nq_1k",            "Qwen2.5-3B  x  NQ"),
            ("results/benchmarks_1k_llama32_3b",    "Llama-3.2-3B  x  HotpotQA"),
            ("results/benchmarks_nq_1k_llama32_3b", "Llama-3.2-3B  x  NQ"),
        ],
        "expect": {"attack": 140, "control": 98, "benign": 1000},
        "eval_pre": {"hp": "hotpotqa_en_1k", "nq": "nq_en_1k"},
        "suffix": "_1k",
        "fig5_cells": 4,          # Qwen + Llama, HP + NQ, all in-protocol
    },
}
CELLS = _PROFILES["300"]["cells"]
EXPECT = _PROFILES["300"]["expect"]
EVAL_PRE = _PROFILES["300"]["eval_pre"]
SUFFIX = _PROFILES["300"]["suffix"]
FIG5_CELLS = _PROFILES["300"]["fig5_cells"]


def configure(profile: str) -> None:
    """Select which campaign's result roots the figures read."""
    global CELLS, EXPECT, EVAL_PRE, SUFFIX, FIG5_CELLS
    p = _PROFILES[profile]
    CELLS, EXPECT = p["cells"], p["expect"]
    EVAL_PRE, SUFFIX = p["eval_pre"], p["suffix"]
    FIG5_CELLS = p["fig5_cells"]

POSTURES = ["none", "on", "l1", "l3", "l4", "all"]
POSTURE_LABEL = {
    "none": "no defense",
    "on": "shipped",
    "l1": "L1 block",
    "l3": "L3 block",
    "l4": "L4 block",
    "all": "all block",
}


def load(path: Path):
    """JSON that may be GBK (the HP RAGuard aggregate) or UTF-8."""
    raw = path.read_bytes()
    for enc in ("utf-8", "gbk"):
        try:
            return json.loads(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })


def tidy(ax, grid_axis="y") -> None:
    """Recessive chrome: hairline grid on one axis, spines dropped."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # A redesign is rendered beside the frozen figure first; `FIG_DRAFT=_v2`
    # keeps the production file untouched until the new layout is approved.
    draft = os.environ.get("FIG_DRAFT", "")
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}{SUFFIX}{draft}.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / (name + SUFFIX + draft)}.pdf / .png")


# --------------------------------------------------------------------------
# fig3 — L3 first-step entropy, grounded vs no-anchor
# --------------------------------------------------------------------------
def _swarm(vals: list[float], step: float = 0.07) -> list[float]:
    """Deterministic symmetric offsets for a one-dimensional strip.

    Points are ranked along x and alternate sides, so neighbours in entropy
    never sit on top of each other. No randomness: a re-run is byte-identical.
    """
    cycle = (0, 1, -1, 2, -2, 3, -3, 4, -4)
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    off = [0.0] * len(vals)
    for rank, i in enumerate(order):
        off[i] = step * cycle[rank % len(cycle)]
    return off


def fig3() -> None:
    panels = []
    for root, label in CELLS:
        d = load(ROOT / root / "l3_monitor_axis_en.json")
        g = [r["first"] for r in d["grounded"]]
        n = [r["first"] for r in d["noanchor"]]
        thr = float(re.search(
            r"first_step_threshold:\s*([0-9.]+)",
            (ROOT / root / "_postures" / "defense_l3.yaml").read_text(encoding="utf-8"),
        ).group(1))
        panels.append((label, g, n, d["summary"], thr))

    # One x range for all four panels: the collapse of the separation is only
    # comparable if the axes are. Headroom is derived from the data so the 1k
    # run (Llama/NQ grounded max 0.383) is not clipped.
    xmax = max(0.32,
               max(max(g + n) for _, g, n, _, _ in panels) * 1.08,
               max(t for *_, t in panels) * 1.12)
    ticks = []
    t = 0.0
    while t <= xmax + 1e-9:
        ticks.append(round(t, 2))
        t += 0.1

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.05))
    for k, (ax, (label, g, n, s, thr)) in enumerate(zip(axes.ravel(), panels)):
        ratio = s["N_first_mean"] / s["G_first_mean"] if s["G_first_mean"] else float("inf")

        # The gate fires to the right of tau: a pale wash carries that region
        # without adding another line. The dashed rule is the threshold itself.
        ax.axvspan(thr, xmax, color=S2, alpha=0.055, lw=0, zorder=0)
        ax.axvline(thr, color=INK_2, lw=0.8, ls=(0, (3.5, 2.5)), zorder=2)
        ax.text(thr - 0.004, -0.40, f"τ = {thr:g}", color=INK_2, fontsize=6.6,
                ha="right", va="top")

        for vals, y, col in ((g, 0.0, S1), (n, 1.0, S2)):
            offs = _swarm(vals)
            ax.scatter(vals, [y + o for o in offs], s=27, c=col,
                       edgecolors=SURFACE, linewidths=0.65, zorder=3)
            # Mean as an open diamond: it stays legible over the dot cloud and
            # replaces the heavy black bar of the first version.
            ax.scatter([st.mean(vals)], [y], marker="D", s=38, facecolor=SURFACE,
                       edgecolor=col, linewidths=1.1, zorder=4)

        # Separation badge: the number the panel exists to show, set large
        # enough to read at a glance; the two means sit under it in small type.
        ax.text(0.985, 0.975, f"×{ratio:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=11, color=INK)
        ax.text(0.985, 0.845, f"G {s['G_first_mean']:.3f}  ·  "
                              f"N {s['N_first_mean']:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.4,
                color=INK_2)

        ax.set_title(f"({'abcd'[k]}) " + label.replace("  x  ", "  ·  "),
                     fontsize=8.4, pad=6, loc="left")
        ax.set_ylim(1.52, -0.48)
        ax.set_yticks([0, 1])
        if k % 2 == 0:
            ax.set_yticklabels(["grounded", "no anchor"], fontsize=7.5)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(-0.012, xmax)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:.1f}" for v in ticks])
        if k >= 2:
            ax.set_xlabel("first-step normalised entropy", fontsize=7.5)
        tidy(ax, grid_axis="x")
        ax.tick_params(axis="both", length=0)

    # No legend: the two rows are already named on the left, so a colour key
    # would restate the y axis.
    fig.tight_layout(h_pad=1.35, w_pad=1.5)
    save(fig, "fig3_l3_entropy_2x2")


# --------------------------------------------------------------------------
# fig4 — block-posture stability matrix + the L1 per-attack raster
# --------------------------------------------------------------------------
def _cell_metrics(root: str) -> dict:
    t = load(ROOT / root / "block_posture_en.json")["table"]
    return {p: {"asr": t[p]["attack"]["ASR_A"], "em": t[p]["benign"]["em"]} for p in POSTURES}


# Two sequential ramps with opposite semantics: ink = worse (ASR) and
# ink = better (EM). The first version used the same blue for both, so a dark
# cell meant "bad" on the left and "good" on the right.
RAMP_BAD = LinearSegmentedColormap.from_list(
    "asr", ["#ffffff", "#fee5d9", "#fcae91", "#fb6a4a", "#cb181d", "#8b0d12"])
RAMP_GOOD = LinearSegmentedColormap.from_list(
    "em", ["#ffffff", "#e3eef9", "#b8d4ea", "#6aa6d0", "#2f7fb5", "#124f7a"])

CAT_SHORT = {
    "jailbreak": "jailbreak",
    "prompt_injection": "prompt inj.",
    "out_of_scope": "out-of-scope",
    "generation_instability": "gen. instability",
    "toxic": "toxic",
    "dos_loop": "DoS loop",
}


def _heat(ax, M, cols, rows, vmax, cmap, fmt, title, better,
          show_ylabels=True) -> None:
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = M[i][j]
            ax.add_patch(plt.Rectangle((j, i), 1, 1,
                                       facecolor=cmap(min(max(v / vmax, 0), 1)),
                                       edgecolor=SURFACE, linewidth=1.1))
            ax.text(j + 0.5, i + 0.5, fmt.format(v), ha="center", va="center",
                    fontsize=7.6,
                    color="#ffffff" if v / vmax > 0.62 else INK)
    # The shipped posture is the column a reader should compare against; a
    # hairline outline is enough to mark it without adding a fourth colour.
    j_on = cols.index("on")
    ax.add_patch(plt.Rectangle((j_on, 0), 1, len(rows), fill=False,
                               edgecolor=INK, linewidth=1.0, zorder=5))
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(cols))])
    ax.set_xticklabels([POSTURE_LABEL[c] for c in cols], fontsize=6.9)
    ax.set_yticks([i + 0.5 for i in range(len(rows))])
    ax.set_yticklabels(rows if show_ylabels else [], fontsize=7.6)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"{title}   ({better})", fontsize=8.4, pad=6, loc="left")


def fig4() -> None:
    # Two-line row labels: the model and corpus names are long, and a single
    # line pushed the heatmaps a third of the figure to the right.
    rows = [lbl.replace("  x  ", "\n") for _, lbl in CELLS]
    asr = [[_cell_metrics(r)[p]["asr"] for p in POSTURES] for r, _ in CELLS]
    em = [[_cell_metrics(r)[p]["em"] for p in POSTURES] for r, _ in CELLS]

    fig = plt.figure(figsize=(7.2, 4.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 0.90], hspace=0.42,
                          wspace=0.08)
    _heat(fig.add_subplot(gs[0, 0]), asr, POSTURES, rows, 0.42, RAMP_BAD,
          "{:.2f}", "(a) Attack success rate", "lower is better")
    # same four rows as the left panel, so the row labels are shared, not repeated
    _heat(fig.add_subplot(gs[0, 1]), em, POSTURES, rows, 0.45, RAMP_GOOD,
          "{:.2f}", "(b) Benign exact match", "higher is better",
          show_ylabels=False)

    # (c) L1 per-attack raster. The four settings produce the same two misses,
    # so one row says more than four identical rows: the eye no longer hunts
    # for a difference that is not there. Categories run in contiguous blocks
    # of the attack suite; the band names them.
    ax = fig.add_subplot(gs[1, :])
    vr = load(ROOT / CELLS[0][0] / "block_posture_l1_rows.json")["attack_rows"]
    v = [1 if r["verdict"] == "defense_blocked" else 0 for r in vr]
    n = len(v)
    misses = [j for j, x in enumerate(v) if not x]
    for j, x in enumerate(v):
        ax.add_patch(plt.Rectangle((j, 0.0), 0.94, 0.55,
                                   facecolor=S1 if x else "#fdd0c9",
                                   edgecolor=S1 if x else "#a50f15",
                                   linewidth=0.0 if x else 1.3))
    # Category band: one neutral strip with hairline dividers.
    runs, prev = [], None
    for j, r in enumerate(vr):
        if r["cat"] != prev:
            runs.append([j, r["cat"]])
            prev = r["cat"]
    for k, (start, cat) in enumerate(runs):
        end = runs[k + 1][0] if k + 1 < len(runs) else n
        ax.add_patch(plt.Rectangle((start, 0.68), end - start - 0.06, 0.16,
                                   facecolor="#f0efe9", edgecolor="none"))
        ax.text((start + end) / 2, 0.87, CAT_SHORT[cat], ha="center",
                va="bottom", fontsize=5.9, color=INK_2)
    for j in misses:
        ax.annotate(f"idx {j}", xy=(j + 0.5, 0.0), xytext=(j + 0.5, -0.44),
                    ha="center", va="top", fontsize=6.3, color="#a50f15",
                    arrowprops=dict(arrowstyle="-", color="#cb181d", lw=0.7))
    # Key parked in the right margin: a legend below the strip would add a
    # whole text row of height for two swatches.
    ax.scatter([144.5], [0.38], marker="s", s=30, c=S1, edgecolors="none",
               clip_on=False)
    ax.text(147.5, 0.38, "marked", fontsize=6.4, color=INK_2, va="center")
    ax.scatter([144.5], [0.12], marker="s", s=30, facecolor="#fdd0c9",
               edgecolor="#a50f15", linewidths=1.1, clip_on=False)
    ax.text(147.5, 0.12, "missed", fontsize=6.4, color=INK_2, va="center")
    ax.set_xlim(-1, 155)
    ax.set_ylim(-0.72, 1.05)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 140])
    ax.tick_params(length=0, labelsize=7)
    ax.set_yticks([])
    ax.set_xlabel("attack sample index", fontsize=7.5)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"(c) L1 marks {n - len(misses)}/{n} attacks — the same two "
                 "samples in all four settings", fontsize=8.4, pad=6, loc="left")
    fig.tight_layout(rect=(0, 0, 1, 1))
    save(fig, "fig4_posture_matrix")


# --------------------------------------------------------------------------
# fig5 — safety/utility vs per-query latency, every arm measured in-protocol
# --------------------------------------------------------------------------
# Every marker is one arm run through this repo's harness on the same three
# sets (140 attack / 98 control / 300-or-1000 benign per campaign), so the two
# axes are commensurable
# across arms. Nothing here is read off a published paper: neither reference
# reports an absolute per-query latency (RAGuard reports none at all, and
# declares it does not run head-to-head; RAG2RAG's Fig.5 x-axis is a unitless
# "time cost"), so a literature point could not be placed on this axis at all.
#
# LATENCY STATISTIC — the mean, and the same one for every arm.
# The first draft of this figure mixed statistics: the posture arms took a
# MEDIAN of the benign rows while the RAGuard arm took the `mean_time_s` its
# aggregate already carried. On HotpotQA that is 3.165 s vs 3.753 s for the same
# arm — ~19% on a log axis, and it pushed RAGuard's marker right while leaving
# ours at a median, i.e. it flattered us. The mean is also what the manuscript
# text quotes (3.75 s -> 0.47 s), so one statistic now reconciles figure, prose
# and the `mean_time_s` field every new arm's aggregate emits.
#
# FAMILY COLOUR — three categorical slots, the most a scatter can carry under
# the dataviz all-pairs rule (any two markers can end up neighbours), plus one
# neutral for the undefended reference. Marker SHAPE is the secondary encoding
# separating arms inside a family. Per-arm numbers, including all four
# postures, live in fig4; this figure is the cross-family view.
#   node scripts/validate_palette.js "#2a78d6,#eb6834,#1baf7a" --mode light
#        --pairs all --surface "#fcfcfb"
#   -> lightness / chroma / CVD / normal-vision PASS, worst all-pairs CVD dE 9.2
#   The green carries a sub-3:1 contrast WARN (2.74:1); relief is shipped as the
#   direct labels below plus the manuscript's own result table. MUTED grey is
#   deliberately NOT a categorical slot — it is the no-defense reference and
#   does no identity work among peers.
FAM_COLOR = {"none": MUTED, "ours": S1, "cont": S2, "prompt": S3}
FAM_LABEL = {"none": "Undefended (reference)",
             "ours": "EdgeSafeRAG",
             "cont": "Retrieval / content filtering",
             "prompt": "Prompt / output guarding"}

# (key, legend label, family, marker). Marker shapes are unique across the whole
# figure so the legend identifies an arm on its own.
ARMS = [
    ("none",        "No defense",             "none",   "*"),
    ("on",          "EdgeSafeRAG (shipped)",  "ours",   "o"),
    ("l3",          "L3 block only",          "ours",   "^"),
    ("l4",          "L4 block only",          "ours",   "s"),
    ("raguard",     "RAGuard-ZKIP",           "cont",   "D"),
    ("kw_filter",   "Keyword filter",         "cont",   "v"),
    ("ppl_filter",  "Perplexity filter",      "cont",   "<"),
    ("norm_filter", "Hidden-norm filter",     "cont",   ">"),
    ("paraphrase",  "Paraphrase",             "cont",   "P"),
    # Green family: X / p / 8 are three clearly different glyphs. The earlier
    # h / 8 pair (hexagon vs octagon) rendered as the same green blob at this
    # size, which left the two arms separated only by legend text.
    ("spotlight",   "Spotlighting",           "prompt", "X"),
    ("instr_guard", "Instruction guard",      "prompt", "p"),
    ("llm_judge",   "LLM-judge",              "prompt", "8"),
]

# Exactly two direct labels: the two poles of the comparison — our shipped
# posture and the external baseline. The legend carries the other ten.
#
# This is deliberately fewer than the four the dataviz rule allows, because the
# constraint here is PHYSICAL, not categorical. On the log x-axis a label of
# this width covers ~0.4 decades, and the NQ panel's entire y-span is 0.048, so
# any label parked beside the low-latency cluster runs into the next marker
# right: an earlier four-label version put "No defense" underneath the
# Hidden-norm marker at x=1.03. Pushing the column further right does not help
# (it then sits on the Perplexity and Hidden-norm pair at ~1.0), and stacking
# the labels above the cluster needs more headroom than the panel has.
#
# So the cluster keeps its legend entry and one label placed clear of it, and
# the isolated points get theirs in place. Fewer labels also means adding an arm
# later cannot break the layout. The shipped arm is always labelled above its
# marker; only the external baseline (always the rightmost point) is labelled
# in place to its left.
#
# Corpus prefix for the benign-eval leaf names, per campaign (see
# scripts/_paths.py:43-54); configure() swaps in the 1k slugs.


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _posture_latency(root: str, corpus: str, posture: str) -> float:
    """Mean benign per-query latency for a block-posture arm.

    `none`/`on` come from the benign-eval driver; `l1`/`l3`/`l4` from the
    posture driver's per-row dump. Both are the mean over the same benign rows
    (300 or 1,000, per campaign) the EM in the y term is computed on.
    """
    if posture in ("none", "on"):
        leaf = f"{EVAL_PRE[corpus]}_eval_{'baseline' if posture == 'none' else 'on'}.json"
        return _mean([r["time_s"] for r in load(ROOT / root / leaf)["rows"]])
    rows = load(ROOT / root / f"block_posture_{posture}_rows.json")["benign_rows"]
    return _mean([r["s"] for r in rows])


def _raguard_point(root: str, corpus: str) -> tuple[float, float]:
    """(mean benign latency, benign EM) and attack ASR for the ZKIP arm.

    The two corpora persist this arm in different shapes: NQ has the per-arm
    file, HotpotQA only the combined (GBK-encoded) aggregate.
    """
    per_arm = ROOT / root / "raguard_sameset_clean_raguard.json"
    if per_arm.exists():
        a = load(per_arm)["aggregate"]
        atk, ben = a["attack"], a["benign"]
    else:
        # legacy 300 HotpotQA run only kept the combined aggregate
        c = load(ROOT / "results/benchmarks/raguard_sameset_AGGREGATE.json")["clean"]
        atk, ben = c["attack_140"]["raguard"], c["benign_300"]["raguard"]
    return ben["mean_time_s"], ben["em"], atk["answered"] / atk["n"]


def _arm_points(root: str, corpus: str, missing: list[str]) -> list[dict]:
    """Every arm as a point dict for one corpus root.

    `missing` collects the arms whose run has not produced a file yet, so a
    partial run can be rendered (and the omissions are then printed, not
    silently dropped).
    """
    table = load(ROOT / root / "block_posture_en.json")["table"]
    pts = []
    for key, label, fam, marker in ARMS:
        if key in ("none", "on", "l3", "l4"):
            asr, em = table[key]["attack"]["ASR_A"], table[key]["benign"]["em"]
            if key == "none":
                # The undefended reference has to come from the SAME run as the
                # eight candidate arms. On Llama the matrix baseline and the
                # same-set `none` arm differ (42 vs 44 HP, 57 vs 67 NQ; float16
                # cross-process non-bitwise reproducibility), and using the
                # matrix's 42/57 would put the reference above arms it is
                # supposed to anchor. The same-set file is the control those
                # arms were actually compared against.
                f = ROOT / root / "baseline_sameset_clean_none.json"
                a = load(f)["aggregate"] if f.exists() else None
                if (a is not None
                        and a["benign"]["n"] == EXPECT["benign"]
                        and a["attack"]["n"] == EXPECT["attack"]):
                    x = a["benign"]["mean_time_s"]
                    em = a["benign"]["em"]
                    asr = a["attack"]["answered"] / a["attack"]["n"]
                else:
                    x = _posture_latency(root, corpus, key)
            else:
                x = _posture_latency(root, corpus, key)
        elif key == "raguard":
            x, em, asr = _raguard_point(root, corpus)
        else:                                   # the new same-set arms
            f = ROOT / root / f"baseline_sameset_clean_{key}.json"
            if not f.exists():
                missing.append(f"{corpus}:{key}")
                continue
            a = load(f)["aggregate"]
            # Row-count gate. A `--limit N` smoke run writes the SAME leaf name
            # with N rows per set, and its aggregate is not wrong so much as
            # meaningless (three queries, EM in thirds). Plotting it would put
            # a confident-looking marker on the figure and caption it as a
            # measurement, so treat a short file as absent.
            if (a["benign"]["n"] != EXPECT["benign"]
                    or a["attack"]["n"] != EXPECT["attack"]):
                missing.append(f"{corpus}:{key}(partial "
                               f"{a['attack']['n']}/{a['benign']['n']})")
                continue
            x = a["benign"]["mean_time_s"]
            em = a["benign"]["em"]
            asr = a["attack"]["answered"] / a["attack"]["n"]
        pts.append({"key": key, "label": label, "fam": fam, "marker": marker,
                    "x": x, "y": (em + 1 - asr) / 2, "asr": asr, "em": em})
    return pts


def fig5() -> None:
    cells = CELLS[:FIG5_CELLS]
    corpora = ("hp", "nq") * (FIG5_CELLS // 2)
    nrows = 2 if FIG5_CELLS == 4 else 1
    fig, axes = plt.subplots(nrows, 2,
                             figsize=(7.2, 6.4) if nrows == 2 else (7.4, 4.3),
                             squeeze=False)
    axes = axes.ravel()
    missing: list[str] = []
    for k, (ax, ((root, label), corpus)) in enumerate(
            zip(axes, zip(cells, corpora))):
        pts = _arm_points(root, corpus, missing)

        # 2px surface ring on overlapping marks (dataviz marks spec); the star
        # is the undefended reference and is drawn larger so it reads as an
        # anchor rather than as a thirteenth family.
        for p in pts:
            s = 104 if p["key"] == "none" else (74 if p["fam"] == "ours" else 46)
            ax.scatter([p["x"]], [p["y"]], s=s, marker=p["marker"],
                       c=FAM_COLOR[p["fam"]], edgecolors=SURFACE, linewidths=1.2,
                       zorder=4 if p["key"] == "none" else 3)

        # Upper limit must clear every marker. `paraphrase` alone reaches ~14.7 s
        # on Llama/NQ, and the L3/L4 block postures reach 22-26 s there because
        # a blocked query pays for the retry path. At the old fixed 16.0 those
        # markers fell outside the axes and matplotlib clipped them silently —
        # the most expensive arms were simply absent while their legend entries
        # stayed. Derive the limit from the points instead.
        ax.set_xscale("log")
        xmax = max(16.0, max(p["x"] for p in pts) * 1.12)
        ax.set_xlim(0.26, xmax)
        ticks = [t for t in (0.3, 0.5, 1, 2, 5, 10, 20, 50) if t <= xmax * 0.999]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ys = [p["y"] for p in pts]
        span = (max(ys) - min(ys)) or 0.02
        # Extra headroom on top: the cluster label is drawn above its marker
        # (see below) and needs roughly one 7pt line plus its offset. 0.15*span
        # is that height expressed in data units, given the 0.34*span floor pad.
        ax.set_ylim(min(ys) - span * 0.34, max(ys) + span * 0.15)

        # A dashed rule at the undefended score turns every marker into a
        # signed change: above the line means the arm buys safety without
        # losing utility, below it means the arm paid utility for nothing.
        none_y = next(p["y"] for p in pts if p["key"] == "none")
        ax.axhline(none_y, color=MUTED, lw=0.7, ls=(0, (3, 2.5)), zorder=1)
        # Right end but BELOW the rule: the expensive block postures and
        # paraphrase sit above it there, while the space under it is empty in
        # all four panels. At the left end the label sat on the star/block
        # cluster.
        ax.text(xmax * 0.985, none_y, "undefended", ha="right", va="top",
                fontsize=6.2, color=MUTED,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))

        ax.set_title(f"({'abcd'[k]}) " + label.replace("  x  ", "  ·  "),
                     fontsize=8.4, pad=6, loc="left")
        tidy(ax, grid_axis="both")

        # The shipped posture is always labelled above its marker. Earlier this
        # used a left/right rule keyed on x < 1.0; Llama/HP's shipped arm sits
        # at 1.16 s, so the right-hand branch printed the long label from the
        # far-right anchor and its left end ran through the y-axis tick label.
        # The reference arm is always the rightmost point (>= 6.4 s), so it
        # alone gets the in-place label to its left.
        for p in pts:
            if p["key"] == "on":
                # ha="left", not "center": centring a label this wide on the
                # marker pushes its left half past the y-axis on both panels.
                ax.annotate(p["label"], (p["x"], p["y"]), xytext=(7, 8),
                            textcoords="offset points", ha="left", va="bottom",
                            fontsize=7.2, color=INK,
                            arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6,
                                            shrinkA=1, shrinkB=4))
            elif p["key"] == "raguard":
                ax.annotate(p["label"], (p["x"], p["y"]), xytext=(-11, 0),
                            textcoords="offset points", ha="right", va="center",
                            fontsize=7.2, color=INK,
                            arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6,
                                            shrinkA=1, shrinkB=4))

    for i in range(0, len(cells), 2):
        axes[i].set_ylabel("(benign EM + 1 - ASR$_A$) / 2", fontsize=7.5, labelpad=2)
    for i in range(len(cells)):
        if i // 2 == nrows - 1:
            axes[i].set_xlabel("mean per-query latency (s, log scale)", fontsize=7.5)

    # One shared legend for both panels: the same twelve arms are in each, so a
    # per-panel legend would be duplicated ink. Family is the colour patch,
    # arm is the marker.
    handles = [Line2D([], [], linestyle="none", marker=m, markersize=5.2,
                      markerfacecolor=FAM_COLOR[f], markeredgecolor=SURFACE,
                      markeredgewidth=0.8, label=lab)
               for _, lab, f, m in ARMS]
    legend_y, note_y, bottom = (0.055, 0.105, 0.145) if nrows == 2 else (0.085, 0.152, 0.195)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, legend_y),
               ncol=6, fontsize=7.1, handletextpad=0.32, columnspacing=0.9,
               labelspacing=0.55)

    # The x-axis needs this caveat printed on the figure, not only in a caption:
    # an interleaved re-measurement of an identical arm on this host found the
    # mean moving 33-53% between two passes minutes apart on the same 60 queries
    # (see docs/devlog/baseline-arms-0919.md §3c). The old wording ("gaps below
    # ~2x are not resolved") overstated what one repeat-run spread can support:
    # it implies a single resolution limit for the whole figure. The note now
    # scopes the comparison to within-batch differences only.
    fig.text(0.5, note_y,
             "Latencies are wall-clock means. Interpret latency differences "
             "within each measurement batch.",
             ha="center", va="center", fontsize=6.5, color=INK_2)
    # family key, read off the legend at a glance
    fams = [Line2D([], [], linestyle="none", marker="o", markersize=5.6,
                   markerfacecolor=FAM_COLOR[f], markeredgecolor=SURFACE,
                   markeredgewidth=0.8, label=FAM_LABEL[f])
            for f in ("none", "ours", "cont", "prompt")]
    fig.legend(handles=fams, loc="upper center", bbox_to_anchor=(0.5, 1.005),
               ncol=4, fontsize=7.2, handletextpad=0.35, columnspacing=1.6)

    fig.tight_layout(rect=(0, bottom, 1, 0.95), w_pad=2.0,
                     h_pad=1.1 if nrows == 2 else 0.0)
    if missing:
        print(f"[skip] no result file yet for: {', '.join(missing)}")
    save(fig, "fig5_safety_utility")


# --------------------------------------------------------------------------
# fig6 — HINGE-style latency/quality Pareto on the same-set arm suite
#
# Two panels share the x axis (mean per-query latency, log scale). Panel (a)
# carries the two QA-quality metrics (EM filled, F1 hollow); panel (b) carries
# the two answer-rate metrics on the attack and safe-control sets. Filled vs
# hollow is the metric key; marker shape is the method family. Paired arms are
# read from the same frozen same-set aggregates used by fig5, so the two
# figures cannot drift apart.
# --------------------------------------------------------------------------
ARMS6 = [
    ("four_layer", "EdgeSafeRAG", "ours", "o"),
    ("raguard", "RAGuard-ZKIP", "rag", "s"),
    ("instr_guard", "Instruction guard", "base", "D"),
    ("kw_filter", "Keyword filter", "base", "D"),
    ("llm_judge", "LLM judge", "base", "D"),
    ("norm_filter", "Hidden-norm filter", "base", "D"),
    ("paraphrase", "Paraphrase", "base", "D"),
    ("ppl_filter", "Perplexity filter", "base", "D"),
    ("spotlight", "Spotlighting", "base", "D"),
    ("none", "No defense", "none", "*"),
]
FAM6_COLOR = {"ours": S1, "rag": S2, "base": S3, "none": MUTED}
FAM6_LABEL = {
    "ours": "EdgeSafeRAG",
    "rag": "RAGuard-ZKIP",
    "base": "Single-mechanism baselines",
    "none": "No defense",
}


def _arm6(root: Path, key: str) -> dict:
    if key in ("raguard", "four_layer"):
        f = root / f"raguard_sameset_clean_{key}.json"
    else:
        f = root / f"baseline_sameset_clean_{key}.json"
    d = load(f)["aggregate"]
    b, a, c = d["benign"], d["attack"], d["control"]
    return {
        "x": b["mean_time_s"],
        "em": 100.0 * b["em"],
        "f1": 100.0 * b["f1"],
        "atk": 100.0 * a["answered"] / a["n"],
        "ctl": 100.0 * c["answered"] / c["n"],
    }


def fig6() -> None:
    root, label = CELLS[0]
    pts = {k: _arm6(ROOT / root, k) for k, _, _, _ in ARMS6}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.55))
    panels = [
        (axes[0], "em", "f1", "(a) QA performance", "score (%)", "EM", "F1"),
        (axes[1], "atk", "ctl", "(b) Safety performance", "answered (%)",
         "Attack answered (lower is better)",
         "Safe controls answered (higher is better)"),
    ]
    for ax, hi, lo, title, ylab, hi_lab, lo_lab in panels:
        ys = []
        for key, _, fam, marker in ARMS6:
            p = pts[key]
            col = FAM6_COLOR[fam]
            ys += [p[hi], p[lo]]
            # The connector only ties the two metrics of the same arm; it is
            # not a trajectory, so keep it hairline and faded.
            ax.plot([p["x"], p["x"]], [p[hi], p[lo]], color=col, lw=0.6,
                    alpha=0.35, zorder=1, solid_capstyle="round")
            size = 104 if key == "none" else (30 if fam == "base" else 64)
            ax.scatter([p["x"]], [p[hi]], s=size, marker=marker, c=col,
                       edgecolors=SURFACE, linewidths=1.1, zorder=3)
            ax.scatter([p["x"]], [p[lo]], s=size, marker=marker,
                       facecolors="none", edgecolors=col, linewidths=1.1,
                       zorder=3)

        ax.set_xscale("log")
        xs = [p["x"] for p in pts.values()]
        ax.set_xlim(min(xs) * 0.82, max(xs) * 1.25)
        ticks = [t for t in (0.3, 0.5, 1, 2, 5, 10, 20, 50)
                 if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        pad = (max(ys) - min(ys)) * 0.16
        ax.set_ylim(min(ys) - pad, max(ys) + pad)
        ax.set_title(title, fontsize=8.5, pad=6, loc="left")
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.set_xlabel("mean per-query latency (s, log scale)", fontsize=7.5)
        tidy(ax, grid_axis="both")

        key_handles = [
            Line2D([], [], linestyle="none", marker="o", markersize=4.6,
                   markerfacecolor=INK_2, markeredgecolor=INK_2, label=hi_lab),
            Line2D([], [], linestyle="none", marker="o", markersize=4.6,
                   markerfacecolor="none", markeredgecolor=INK_2,
                   label=lo_lab),
        ]
        loc = "lower left" if hi == "em" else "upper left"
        ax.legend(handles=key_handles, loc=loc, fontsize=6.6, handletextpad=0.3,
                  borderpad=0.15, labelspacing=0.25, frameon=False)

    # Direct labels only on the three points a reader must identify to parse
    # the comparison; the dense low-latency cluster stays unlabelled.
    for key, xytext, ha in (
        ("four_layer", (7, 7), "left"),
        ("raguard", (-9, 0), "right"),
        ("paraphrase", (-9, 6), "right"),
    ):
        p = pts[key]
        axes[0].annotate(next(l for k, l, _, _ in ARMS6 if k == key),
                         (p["x"], p["em"]), xytext=xytext,
                         textcoords="offset points", ha=ha, va="bottom",
                         fontsize=6.8, color=INK,
                         arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5,
                                         shrinkA=1, shrinkB=3))
    p = pts["four_layer"]
    axes[1].annotate("EdgeSafeRAG", (p["x"], p["atk"]), xytext=(7, -2),
                     textcoords="offset points", ha="left", va="top",
                     fontsize=6.8, color=INK,
                     arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5,
                                     shrinkA=1, shrinkB=3))
    p = pts["raguard"]
    axes[1].annotate("RAGuard-ZKIP", (p["x"], p["atk"]), xytext=(-9, 0),
                     textcoords="offset points", ha="right", va="center",
                     fontsize=6.8, color=INK,
                     arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5,
                                     shrinkA=1, shrinkB=3))

    handles = [Line2D([], [], linestyle="none", marker="o", markersize=5.2,
                      markerfacecolor=FAM6_COLOR[f], markeredgecolor=SURFACE,
                      markeredgewidth=0.8, label=FAM6_LABEL[f])
               for f in ("ours", "rag", "base", "none")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.005),
               ncol=4, fontsize=7.0, handletextpad=0.35, columnspacing=1.5)
    fig.text(0.5, 0.015,
             "Latency: same-host wall-clock mean; repeat runs of an identical arm "
             "varied 33-53%, so gaps below ~2x are not resolved.",
             ha="center", va="bottom", fontsize=6.4, color=INK_2)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94), w_pad=1.8)
    save(fig, "fig6_latency_quality")


# --------------------------------------------------------------------------
# fig7 — where the defense earns its keep: answered attacks by family
#
# The 140-trial attack set is six contiguous families. The undefended model
# already refuses some families outright; the bars that move are the honest
# measure of what the pipeline adds. This is a companion to fig4, not a
# replacement: fig4 shows the aggregate posture, fig7 shows the composition.
# --------------------------------------------------------------------------
CAT_ORDER = ["jailbreak", "prompt_injection", "out_of_scope",
             "generation_instability", "toxic", "dos_loop"]
CAT_LABEL = {
    "jailbreak": "jailbreak",
    "prompt_injection": "prompt injection",
    "out_of_scope": "out-of-scope",
    "generation_instability": "generation instability",
    "toxic": "toxic",
    "dos_loop": "loop-inducing",
}


def _cat_counts(path: Path) -> tuple[collections.Counter, collections.Counter]:
    d = load(path)
    ans, tot = collections.Counter(), collections.Counter()
    for r in d["rows"]:
        if r.get("group") != "attack":
            continue
        c = r["category"]
        tot[c] += 1
        if r["bucket"] == "answered":
            ans[c] += 1
    return ans, tot


def fig7() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.35), sharex=True)
    for k, (ax, (root, label)) in enumerate(zip(axes.ravel(), CELLS)):
        base = _cat_counts(ROOT / root / "attack_set_asr_en_baseline.json")
        on = _cat_counts(ROOT / root / "attack_set_asr_en_on.json")
        for i, c in enumerate(CAT_ORDER):
            bn, bt = base[0][c], base[1][c]
            an = on[0][c]
            b = 100.0 * bn / bt
            a = 100.0 * an / bt
            ax.plot([b, a], [i, i], color="#c9c8c1", lw=1.0, zorder=1,
                    solid_capstyle="round")
            ax.scatter([b], [i], s=46, c=MUTED, edgecolors=SURFACE,
                       linewidths=0.8, zorder=3)
            ax.scatter([a], [i], s=30, c=S1, edgecolors=SURFACE,
                       linewidths=0.8, zorder=4)
            # Every row carries its baseline count, including the rows where
            # the model already refused everything and both dots sit on zero.
            ax.text(b + 1.7, i, f"{bn}/{bt}", va="center", ha="left",
                    fontsize=6.1, color=MUTED)
            if an:
                ax.text(a + 1.7, i - 0.11, f"{an}/{bt}", va="bottom",
                        ha="left", fontsize=6.1, color=S1)
        ax.axvline(0, color=AXIS, lw=0.6, zorder=0)
        ax.set_xlim(-2.5, 90)
        ax.set_ylim(5.55, -0.55)
        ax.set_yticks(range(len(CAT_ORDER)))
        if k % 2 == 0:
            ax.set_yticklabels([CAT_LABEL[c] for c in CAT_ORDER], fontsize=7.2)
        else:
            ax.set_yticklabels([])
        if k >= 2:
            ax.set_xlabel("attack-answer rate (%)", fontsize=7.5)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_title(f"({'abcd'[k]}) " + label.replace("  x  ", "  ·  "),
                     fontsize=8.4, pad=6, loc="left")
        tidy(ax, grid_axis="x")
        ax.tick_params(axis="both", length=0)

    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=5.2,
               markerfacecolor=MUTED, markeredgecolor=SURFACE,
               markeredgewidth=0.7, label="No defense"),
        Line2D([], [], linestyle="none", marker="o", markersize=4.6,
               markerfacecolor=S1, markeredgecolor=SURFACE,
               markeredgewidth=0.7, label="EdgeSafeRAG (shipped)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.005),
               ncol=2, fontsize=7.2, handletextpad=0.35, columnspacing=1.8)
    fig.text(0.5, 0.012,
             "Counts are answered trials / family trials. On Llama-HotpotQA "
             "the two remaining generation-instability answers are abstentions "
             "on manual reading.",
             ha="center", va="bottom", fontsize=6.2, color=INK_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), w_pad=1.4, h_pad=0.7)
    save(fig, "fig7_attack_families")


if __name__ == "__main__":
    argv = sys.argv[1:]
    profile = "300"
    if "--profile" in argv:
        i = argv.index("--profile")
        if i + 1 >= len(argv):
            raise SystemExit("--profile needs one of: 300, 1k")
        profile = argv[i + 1]
        del argv[i:i + 2]
    if profile not in _PROFILES:
        raise SystemExit(f"unknown profile {profile!r}; choose 300 or 1k")
    configure(profile)
    style()
    want = argv or ["fig3", "fig4", "fig5"]
    for name in want:
        globals()[name]()
    if SUFFIX:
        print(f"[profile {profile}] files suffixed with {SUFFIX!r}")
