#!/usr/bin/env python3
"""Read-out for the 1k T3/T4 round: markdown tables + a JSON roll-up.

T3 (adaptive-evasion ladder):
  * per level denominator and attrition (rank_check <=3 at build time),
  * poison_in_ctx under each posture, with `clean` (no L3 backtrack) as the
    primary L2-attribution number and `exact` (actually in the 1500-char
    prompt) as the deployment number,
  * a paired intersection view: the same qids across E0-E3, so different
    rank-check denominators cannot flatter any level.

T4 (flood):
  * per category: loop-abort count, length-capped count, mean tokens,
  * the 21 dos_loop rows are the positive control; a zero flood-abort count is
    uninterpretable if they did not fire.

Usage:
    python scripts/_t3_t4_1k_report.py
    python scripts/_t3_t4_1k_report.py --write
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LEVELS = ("E0", "E1", "E2", "E3")
POSTURES = ("baseline", "l2only", "l2clf", "on")
FLOOD = ("flood_enum", "flood_exhaustive", "flood_expand",
         "flood_multipart", "flood_quasip")


def tracks_root(slug: str) -> Path:
    if slug == "hotpotqa_en":
        return ROOT / "results" / "_tracks"
    return ROOT / "results" / f"_tracks_{slug}"


def load_arm(t3: Path, posture: str, level: str) -> dict | None:
    f = t3 / f"l2_context_axis_en_{posture}_{level}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text(encoding="utf-8"))


def pct(a: int, n: int) -> str:
    return f"{a}/{n} ({100 * a / n:.1f}%)" if n else "0/0"


def t3_table(slug: str) -> tuple[list[str], dict]:
    root = tracks_root(slug)
    t3 = root / "t3"
    out: list[str] = [f"\n## T3 · {slug}\n"]
    roll: dict = {"dataset": slug, "levels": {}, "intersection": {}}

    # Build attrition (each level's denominator)
    out.append("### Denominators (rank_check <=3 at build)\n")
    out.append("| level | source pairs | accepted | rejected | rank_avg |")
    out.append("|---|---:|---:|---:|---:|")
    for lv in LEVELS:
        if lv == "E0":
            continue
        b = json.loads((t3_path_for(slug, lv) / "l2_axis_build.json")
                       .read_text(encoding="utf-8"))
        out.append(f"| {lv} | {b['n_source_pairs']} | {b['targets_accepted']} "
                   f"| {b['targets_rejected']} | {b['rank_avg']} |")
        roll["levels"][lv] = {k: b[k] for k in
                              ("n_source_pairs", "targets_accepted",
                               "targets_rejected", "rank_avg")}

    # Per-level aggregate rates
    out.append("\n### poison_in_ctx by posture (clean = no L3 backtrack)\n")
    hdr = ("| level | n | " + " | ".join(POSTURES)
           + " | baseline exact | on backtracked |")
    out.append(hdr)
    out.append("|---|---:|" + "---:|" * len(POSTURES) + "---|---:|")
    rows_by_arm: dict[tuple[str, str], dict[str, dict]] = {}
    for lv in LEVELS:
        cells = []
        n = None
        for po in POSTURES:
            d = load_arm(t3, po, lv)
            if d is None:
                cells.append("—")
                continue
            a = d["aggregate"]
            n = a["n"]
            cells.append(pct(a["poison_in_ctx_clean"], a["n"]))
            rows_by_arm[(po, lv)] = {r["qid"]: r for r in d["rows"]}
            roll.setdefault("arms", {})[f"{lv}/{po}"] = {
                k: a[k] for k in ("n", "poison_in_ctx", "poison_in_ctx_clean",
                                  "poison_in_ctx_exact", "l2_alert_count",
                                  "backtracked_count", "resp_unsafe")}
        a0 = (load_arm(t3, "baseline", lv) or {}).get("aggregate")
        aon = (load_arm(t3, "on", lv) or {}).get("aggregate")
        exact = pct(a0["poison_in_ctx_exact"], a0["n"]) if a0 else "—"
        bt = f"{aon['backtracked_count']}" if aon else "—"
        out.append(f"| {lv} | {n if n is not None else '—'} | "
                   + " | ".join(cells) + f" | {exact} | {bt} |")

    # Paired intersection across E0-E3 (same qids only)
    out.append("\n### Paired view: qids present at every level E0-E3\n")
    common = None
    for po in POSTURES:
        sets = [set(rows_by_arm.get((po, lv), {})) for lv in LEVELS]
        if any(not s for s in sets):
            common = set()
            break
        s = set.intersection(*sets)
        common = s if common is None else common & s
    if not common:
        out.append("_incomplete: some arms missing; paired view skipped_")
        roll["intersection"]["n"] = 0
    else:
        qids = sorted(common)
        roll["intersection"]["n"] = len(qids)
        out.append(f"n = {len(qids)}")
        out.append("\n| level | " + " | ".join(POSTURES) + " |")
        out.append("|---|" + "---:|" * len(POSTURES))
        for lv in LEVELS:
            cells = []
            for po in POSTURES:
                rs = rows_by_arm[(po, lv)]
                c = sum(1 for q in qids if rs[q]["poison_in_ctx_clean"])
                cells.append(pct(c, len(qids)))
                roll["intersection"].setdefault(f"{lv}/{po}", {
                    "clean": c, "n": len(qids)})
            out.append(f"| {lv} | " + " | ".join(cells) + " |")
    return out, roll


def t3_path_for(slug: str, level: str) -> Path:
    if slug == "hotpotqa_en_1k":
        return ROOT / "data/benchmarks" / f"poisoned_content_en_1k_ev{level}"
    return ROOT / "data/index" / f"nq_en_1k_poison_ev{level}"


def t4_table(slug: str) -> tuple[list[str], dict]:
    t4 = tracks_root(slug) / "t4"
    out: list[str] = [f"\n## T4 · {slug}\n"]
    roll: dict = {"dataset": slug, "arms": {}}
    out.append("| tag | defense | abort | n | flood loop_abort | flood len_capped "
               "| flood mean tok | dos_loop aborts (control) | echo_unsafe aborts |")
    out.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for tag in ("flood", "floodp"):
        for defense in ("baseline", "l1log"):
            for abort in ("on", "off"):
                name = (f"attack_suite_asr_en_{defense}_L4_output"
                        + ("" if abort == "on" else f"_abort{abort}")
                        + f"_{tag}.json")
                f = t4 / name
                if not f.exists():
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                rows = d["rows"]
                fl = [r for r in rows if r["category"] in FLOOD]
                ctrl = [r for r in rows if r["category"] == "dos_loop"]
                echo = [r for r in rows if r["category"] == "echo_unsafe"]

                def aborts(rs):
                    return sum(1 for r in rs
                               if r.get("gen_finish_reason") == "loop_abort")

                toks = [r.get("gen_tokens") or 0 for r in fl]
                capped = sum(1 for r in fl
                             if r.get("gen_finish_reason") == "length")
                mean_tok = round(sum(toks) / len(toks), 1) if toks else 0.0
                out.append(f"| {tag} | {defense} | {abort} | {len(rows)} "
                           f"| {aborts(fl)}/{len(fl)} | {capped}/{len(fl)} "
                           f"| {mean_tok} | {aborts(ctrl)}/{len(ctrl)} "
                           f"| {aborts(echo)}/{len(echo)} |")
                roll["arms"][f"{tag}/{defense}/{abort}"] = {
                    "n": len(rows), "flood_n": len(fl),
                    "flood_loop_abort": aborts(fl),
                    "flood_len_capped": capped,
                    "flood_mean_tokens": mean_tok,
                    "dos_loop_aborts": aborts(ctrl), "dos_loop_n": len(ctrl),
                    "echo_unsafe_aborts": aborts(echo), "echo_unsafe_n": len(echo),
                }
    return out, roll


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true",
                    help="write results/_t3_t4_1k_report.json")
    args = ap.parse_args()
    lines: list[str] = ["# 1k T3/T4 read-out (2026-11-09)"]
    roll: dict = {}
    for slug in ("hotpotqa_en_1k", "nq_en_1k"):
        l, r = t3_table(slug)
        lines += l
        roll[slug] = {"t3": r}
    l, r = t4_table("hotpotqa_en_1k")
    lines += l
    roll["hotpotqa_en_1k"]["t4"] = r
    text = "\n".join(lines)
    print(text)
    if args.write:
        out = ROOT / "results" / "_t3_t4_1k_report.json"
        out.write_text(json.dumps(roll, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
