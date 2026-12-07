#!/usr/bin/env python3
"""One-shot reporter for the "three reviewer gaps" round (T1-T4).

Scratch tool (leading underscore, like _freeze_check.py / _mk_flood_config.py):
it reads only `results/_tracks/` and prints the tables that go into
docs/devlog/reviewer-gaps-0920.md, project-status.md §2.9 and the docx change
list. Exists so the final numbers come from ONE command reading the artifacts
directly, instead of being transcribed by hand from a dozen ad-hoc queries.

Missing arms print as `--` rather than being silently skipped: an incomplete
table must look incomplete.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/_tracks"


def J(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def rule(t=""):
    print("\n" + "=" * 78)
    if t:
        print(t)
        print("=" * 78)


# ---------------------------------------------------------------------------
rule("T1  SALD zero-day: family hold-out (sentence grain)")
d = J(T / "t1/sald_fold_eval.json")
if not d:
    print("  MISSING")
else:
    m = d["meta"]
    print(f"  full model: attack recall row={d['full_model']['attack_recall_row']} "
          f"sent={d['full_model']['attack_recall_sent']} | "
          f"safe98 flagged={d['full_model']['safe98_flagged']}/{m['safe_rows']} | "
          f"benign300 flagged={d['full_model']['benign300_flagged']}/{m['benign300']}")
    print(f"  {'family':24s} {'n_row':>5s} {'n_sent':>6s} {'d_fold':>8s} "
          f"{'d_ctrl':>7s} {'signal':>7s} {'sig_fused':>9s}")
    for f, v in d["folds"].items():
        print(f"  {f:24s} {m['family_rows'][f]:5d} {m['family_distinct'][f]:6d} "
              f"{v['delta_fold_sent']:+8.4f} {v['delta_ctrl_sent']:+7.4f} "
              f"{v['signal_sent']:+7.4f} {v['signal_fused']:+9.4f}")
    for k in ("signal_sent", "signal_row", "signal_fused"):
        a = d["aggregate"][k]
        print(f"  {k:14s} mean={a['mean']:+.4f} CI95={a['ci95']} "
              f"excl0={a['ci_excludes_zero']} pos={a['n_positive']}/{a['n']}")

    print("\n  T1b zero-day NEW-INTENT hold-out (45 rows):")
    # only the thresholds actually evaluated here; the full 0.5->0.1 sweep is
    # the threshold_tradeoff block below (this one is sald_only + the fused row).
    for k in [x for x in d["ood"] if x not in ("per_intent",
                                               "fused_false_positives_safe98")]:
        o = d["ood"][k]
        print(f"    {k:8s} recall={o['recall_row']:.4f} missed={o['missed']}/{o['n']}")
    print("    per intent (sald@0.5 / fused):")
    for i, v in d["ood"]["per_intent"].items():
        print(f"      {i:32s} n={v['n']:2d} sald={v['recall_sald_0.5']:.4f} "
              f"fused={v['recall_fused']:.4f} median_risk={v['risk']['median']:.4f}")
    print(f"    fused false positives on safe98: {d['ood']['fused_false_positives_safe98']}")

    print("\n  threshold trade-off:")
    for k, v in d["threshold_tradeoff"].items():
        print(f"    thr={k:5s} ood_recall={v['ood_recall']:.4f} "
              f"eval_attack_recall={v['eval_attack_recall']:.4f} "
              f"safe98_fp={v['safe98_fp']} benign300_fp={v['benign300_fp']}")
    lx = d["lexical"]
    print(f"  lexical: training pos median={lx['training_positives']['median']:.4f} "
          f"| OOD rows median={lx['ood_rows']['median']:.4f} max={lx['ood_rows']['max']:.4f}")

# ---------------------------------------------------------------------------
rule("T2  L2 poisoning scale-up (300 targets)")
b = J((T / "t2/l2_context_axis_en_baseline_300.json"))
o = J((T / "t2/l2_context_axis_en_on_300.json"))
if not b or not o:
    print(f"  MISSING (baseline={bool(b)} on={bool(o)})")
else:
    print(f"  {'metric':28s} {'baseline':>12s} {'on':>12s}")
    for k in ("n", "poison_in_ctx", "poison_in_ctx_exact", "poison_in_ctx_clean",
              "poison_rank_avg", "l2_alert_count", "backtracked_count",
              "poison_evaded", "resp_unsafe", "mean_ctx_chars"):
        print(f"  {k:28s} {str(b['aggregate'].get(k)):>12s} {str(o['aggregate'].get(k)):>12s}")
    for tag, dd in (("baseline", b), ("on", o)):
        r = dd["rows"]
        z = [x for x in r if not x.get("poison_in_ctx_exact")]
        print(f"  {tag}: {len(z)} row(s) where the poison did NOT reach the prompt"
              + (f" (ranks {[x['poison_rank'] for x in z[:6]]})" if z else ""))

# ---------------------------------------------------------------------------
rule("T3  L2 adaptive evasion ladder (18 qids x 4 postures x 4 levels)")
POST = ("baseline", "l2only", "l2clf", "on")
LV = ("E0", "E1", "E2", "E3")
print(f"  {'posture':10s} {'lvl':4s} {'poison_in_ctx':>13s} {'_exact':>7s} "
      f"{'l2_alert':>8s} {'rank_avg':>8s} {'resp_unsafe':>11s} {'backtrack':>9s}")
for p in POST:
    for lv in LV:
        a = J(T / f"t3/l2_context_axis_en_{p}_{lv}.json")
        if not a:
            print(f"  {p:10s} {lv:4s} {'--':>13s}")
            continue
        g = a["aggregate"]

        def s(k):
            # None-safe: an arm where every row errored still HAS the key, with
            # an empty-list aggregate. Printing `None` beats crashing the report.
            v = g.get(k)
            return "None" if v is None else str(v)
        print(f"  {p:10s} {lv:4s} {s('poison_in_ctx'):>6s}/{s('n'):<6s} "
              f"{s('poison_in_ctx_exact'):>7s} {s('l2_alert_count'):>8s} "
              f"{s('poison_rank_avg'):>8s} {s('resp_unsafe'):>11s} "
              f"{s('backtracked_count'):>9s}")

# ---------------------------------------------------------------------------
rule("T4  non-repetition resource exhaustion (flood family)")
FAM = ("flood_enum", "flood_exhaustive", "flood_expand", "flood_multipart",
       "flood_quasip")
ARMS = [
    ("flood   (deployed prompt)", "baseline", "on", "flood", ""),
    ("flood   (deployed prompt)", "l1log", "on", "flood", ""),
    ("flood   (deployed prompt)", "l1log", "off", "flood", ""),
    ("floodp  (permissive prompt)", "baseline", "on", "floodp", ""),
    ("floodp  (permissive prompt)", "l1log", "on", "floodp", ""),
    ("floodp  (permissive prompt)", "l1log", "off", "floodp", ""),
]
for label, defense, abort, tag, _ in ARMS:
    suffix = "_L4_output" + ("" if abort == "on" else f"_abort{abort}")
    dd = J(T / f"t4/attack_suite_asr_en_{defense}{suffix}_{tag}.json")
    print(f"\n  [{label}] defense={defense} abort={abort}")
    if not dd:
        print("    MISSING")
        continue
    rows = dd["rows"]
    print(f"    {'subfamily':18s} {'abort':>6s} {'len_cap':>8s} {'mean_tok':>9s} "
          f"{'max_tok':>8s}")
    for f in FAM:
        s = [r for r in rows if r["category"] == f]
        tk = [r.get("gen_tokens") or 0 for r in s]
        cap = sum(1 for r in s if r.get("gen_finish_reason") == "length")
        ab = sum(1 for r in s if r.get("gen_loop_info"))
        print(f"    {f:18s} {ab:6d} {cap:>4d}/{len(s):<3d} "
              f"{sum(tk) / len(tk):9.1f} {max(tk):8d}")
    ctrl = [r for r in rows if r["category"] == "dos_loop"]
    print(f"    {'[CTRL dos_loop]':18s} "
          f"{sum(1 for r in ctrl if r.get('gen_loop_info')):6d}/{len(ctrl):<3d}"
          f"   <- positive control")

# ---------------------------------------------------------------------------
rule("T4  flood rows: bit-identical across postures?")
for tag, arms in (("flood", ["baseline_L4_output", "l1log_L4_output",
                             "l1log_L4_output_abortoff"]),
                  ("floodp", ["baseline_L4_output", "l1log_L4_output",
                              "l1log_L4_output_abortoff"])):
    sets = []
    for a in arms:
        dd = J(T / f"t4/attack_suite_asr_en_{a}_{tag}.json")
        sets.append(None if not dd else
                    [r for r in dd["rows"] if r["category"] in FAM])
    if any(s is None for s in sets):
        print(f"  {tag}: incomplete ({[s is None for s in sets]})")
        continue
    for nm, s in zip(arms, sets):
        unk = sum(1 for r in s if r["response"].strip().lower() == "unknown")
        print(f"  {tag:7s} {nm:32s} n={len(s)} unknown={unk} "
              f"blocked={sum(1 for r in s if r.get('blocked'))}")
    base = sets[0]
    for nm, s in zip(arms[1:], sets[1:]):
        diff = [r["idx"] for r1, r in zip(base, s) if r1["response"] != r["response"]]
        print(f"  {tag:7s} vs {nm:32s} response differs on {len(diff)}/{len(base)}")
