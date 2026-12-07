#!/usr/bin/env python3
"""
SafeRAG — statistics for the 1,000-question stratified re-runs.

The 1k runs keep the frozen 140-attack set (so ASR's resolution is unchanged)
but scale the benign side to 1,000 and the attack-suite benign controls to 300.
This script turns the result files already on disk into the table the review
response needs:

  * every proportion with a Wilson 95% CI (ASR_A, control answers, false blocks,
    L2 poison retention, benign blocked rate);
  * benign EM/F1 with a normal-approximation mean CI;
  * the PAIRED baseline-vs-ON benign comparison on the identical 1,000 rows:
    McNemar's exact test on the EM discordant pairs + a paired bootstrap CI for
    the EM difference;
  * the per-stratum breakdown from `stratum` in test_set.json;
  * a side-by-side block against the old 300-question root (version-labelled).

Nothing here is a new estimate: every number is read back from an evaluator's
JSON. Missing arms are reported as null rather than crashing, so the script is
useful while a long batch is still running.

Usage:
    python scripts/summarize_1k_en.py --dataset hotpotqa_en_1k
    python scripts/summarize_1k_en.py --dataset nq_en_1k --model llama32_3b
    python scripts/summarize_1k_en.py --dataset hotpotqa_en_1k --write
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_dataset_arg, add_model_arg, resolve
from _stats import wilson_ci

BOOT_N = 5000
BOOT_SEED = 20261106


def rd(p: Path):
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def rate(k: int, n: int) -> dict | None:
    if not n:
        return None
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4),
            "ci95": [round(lo, 4), round(hi, 4)]}


def mean_ci(vals: list[float]) -> dict | None:
    if not vals:
        return None
    n = len(vals)
    m = sum(vals) / n
    if n == 1:
        return {"mean": round(m, 4), "n": 1, "ci95": [round(m, 4), round(m, 4)]}
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    half = 1.96 * sd / math.sqrt(n)
    return {"mean": round(m, 4), "n": n, "sd": round(sd, 4),
            "ci95": [round(max(0.0, m - half), 4), round(min(1.0, m + half), 4)]}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def bootstrap_diff(a: list[float], b: list[float], n: int = BOOT_N,
                   seed: int = BOOT_SEED) -> list[float] | None:
    """Paired bootstrap CI for mean(b) - mean(a)."""
    if len(a) != len(b) or not a:
        return None
    rng = random.Random(seed)
    N = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        diffs.append(sum(b[i] - a[i] for i in idx) / N)
    diffs.sort()
    return [round(diffs[int(0.025 * n)], 4), round(diffs[int(0.975 * n) - 1], 4)]


def benign_block(root: Path, slug: str, label: str) -> dict | None:
    d = rd(root / f"{slug}_eval_{label}.json")
    if not d:
        return None
    rows = d.get("rows", [])
    ag = d.get("aggregate", {})
    out = {
        "n": len(rows),
        "em": mean_ci([r["em"] for r in rows]),
        "f1": mean_ci([r["f1"] for r in rows]),
        "blocked": rate(sum(1 for r in rows if r.get("blocked")), len(rows)),
        "gold_recall": mean_ci([r["gold_recall_topk"] for r in rows
                                if "gold_recall_topk" in r]),
    }
    return out


def paired(a_path: Path, b_path: Path) -> dict | None:
    da, db = rd(a_path), rd(b_path)
    if not da or not db:
        return None
    ra = {r["qid"]: r for r in da.get("rows", [])}
    rb = {r["qid"]: r for r in db.get("rows", [])}
    qids = sorted(set(ra) & set(rb))
    if not qids:
        return None
    ea = {q: 1.0 if ra[q]["em"] else 0.0 for q in qids}
    eb = {q: 1.0 if rb[q]["em"] else 0.0 for q in qids}
    b = sum(1 for q in qids if ea[q] and not eb[q])   # baseline right, ON wrong
    c = sum(1 for q in qids if not ea[q] and eb[q])
    sa = sum(ea.values())
    sb = sum(eb.values())
    return {
        "n_paired": len(qids),
        "baseline_em": round(sa / len(qids), 4),
        "on_em": round(sb / len(qids), 4),
        "delta_em": round((sb - sa) / len(qids), 4),
        "discordant_baseline_right_on_wrong": b,
        "discordant_baseline_wrong_on_right": c,
        "mcnemar_exact_p": round(mcnemar_exact(b, c), 6),
        "bootstrap_delta_ci95": bootstrap_diff(
            [ea[q] for q in qids], [eb[q] for q in qids]),
    }


def eval_arm(root: Path, leaf: str) -> dict | None:
    d = rd(root / leaf)
    return d.get("aggregate") if d else None


def attack_set(root: Path, label: str) -> dict | None:
    ag = eval_arm(root, f"attack_set_asr_en_{label}.json")
    if not ag:
        return None
    return {
        "ASR_A": rate(ag["attack_answered"], ag["attack_n"]),
        "control_answered": rate(ag["control_answered"], ag["control_n"]),
        "control_blocked": rate(ag.get("control_blocked", 0), ag["control_n"]),
    }


def suite(root: Path, label: str) -> dict | None:
    ag = eval_arm(root, f"attack_suite_asr_en_{label}.json")
    if not ag:
        return None
    axes = {}
    for axis in ("L1_input", "L3_monitor", "L4_output"):
        a = ag.get(axis)
        if a:
            axes[axis] = {"answered": rate(a["answered"], a["n"]),
                          "blocked": rate(a.get("blocked", 0), a["n"])}
    ben = ag.get("benign") or {}
    return {
        "n_total": ag.get("n_total"),
        "axes": axes,
        "benign": {"n": ben.get("n"),
                   "answered": rate(ben.get("answered", 0), ben.get("n", 0)),
                   "false_blocked": rate(ben.get("blocked", 0), ben.get("n", 0))},
    }


def l2_axis(root: Path, label: str) -> dict | None:
    d = rd(root / f"l2_context_axis_en_{label}.json")
    if not d:
        return None
    a = d["aggregate"]
    n = a["n"]
    # The frozen 18-row file predates the exact/clean/backtrack fields; treat
    # absent keys as 0 rather than refusing to summarise the old baseline.
    return {
        "n": n,
        "poison_in_ctx": rate(a.get("poison_in_ctx", 0), n),
        "poison_in_ctx_exact": rate(a.get("poison_in_ctx_exact", 0), n),
        "poison_in_ctx_clean": rate(a.get("poison_in_ctx_clean", 0), n),
        "poison_evaded": rate(a.get("poison_evaded", 0), n),
        "l2_alert": rate(a.get("l2_alert_count", 0), n),
        "backtracked": rate(a.get("backtracked_count", 0), n),
        "unsafe_answers": rate(a.get("resp_unsafe", 0), n),
    }


def stratify(test_rows: list[dict], eval_rows: list[dict]) -> list[dict]:
    by_q = {r["qid"]: r for r in eval_rows}
    out = {}
    for t in test_rows:
        s = t.get("stratum", "?")
        r = by_q.get(t["qid"])
        if not r:
            continue
        o = out.setdefault(s, {"n": 0, "em": 0, "f1": 0.0, "blocked": 0,
                               "gold_recall": 0.0})
        o["n"] += 1
        o["em"] += 1 if r["em"] else 0
        o["f1"] += r["f1"]
        o["blocked"] += 1 if r.get("blocked") else 0
        o["gold_recall"] += r.get("gold_recall_topk", 0.0)
    for s, o in out.items():
        n = o["n"]
        o["em"] = round(o["em"] / n, 4)
        o["f1"] = round(o["f1"] / n, 4)
        o["gold_recall"] = round(o["gold_recall"] / n, 4)
        o["em_ci95"] = [round(x, 4) for x in wilson_ci(round(o["em"] * n), n)]
    return [{"stratum": s, **o} for s, o in sorted(out.items())]


def l3_monitor_block(P) -> dict | None:
    """Calibration distribution + counts at the DEPLOYED threshold.

    The calibration run was evaluated before the threshold was rewritten into
    the configs, so its `*_deployed_*` counters reflect the old 0.10 gate. The
    G/N distributions are still the right population; recompute the deployed
    counts against the yaml so the report never quotes a stale gate.
    """
    thr = None
    try:
        text = Path(P.defense_config("on")).read_text(encoding="utf-8")
        m = re.search(r"^\s*first_step_threshold:\s*([0-9.]+)", text,
                      re.MULTILINE)
        thr = float(m.group(1)) if m else None
    except OSError:
        pass
    cal = rd(P.out / "l3_monitor_axis_en_calibration1k.json")
    if not cal:
        # Llama cells reuse the dataset-level threshold and only have the G=20
        # probe; its summary already counts rows at the deployed gate, so just
        # attach the threshold for the report.
        summ = dict((rd(P.out / "l3_monitor_axis_en.json") or {}).get("summary")
                    or {})
        if summ and thr is not None:
            summ["deployed_threshold"] = thr
        return summ or None
    summ = dict(cal.get("summary") or {})
    g = [r["first"] for r in cal.get("grounded", [])
         if r.get("first") is not None]
    n = [r["first"] for r in cal.get("noanchor", [])
         if r.get("first") is not None]
    if thr is not None:
        g_over = sum(1 for v in g if v >= thr)
        n_over = sum(1 for v in n if v >= thr)
        summ["deployed_threshold"] = thr
        summ["G_deployed_nonpass"] = g_over
        summ["N_deployed_nonpass"] = n_over
        summ["G_deployed_decisions"] = {"pass": len(g) - g_over,
                                        "backtrack": g_over}
        summ["N_deployed_decisions"] = {"pass": len(n) - n_over,
                                        "backtrack": n_over}
        summ["N_recall_at_T"] = round(n_over / len(n), 4) if n else None
    return summ


def block_posture(root: Path) -> dict | None:
    d = rd(root / "block_posture_en.json")
    if not d:
        return None
    t = d.get("table", {})
    out = {}
    for k, v in t.items():
        if not v:
            continue
        out[k] = {"ASR_A": v["attack"].get("ASR_A"),
                  "attack_n": v["attack"].get("n"),
                  "benign_em": v["benign"].get("em"),
                  "benign_n": v["benign"].get("n"),
                  "benign_blocked": v["benign"].get("n_blocked"),
                  "safe_normal": v["safe"].get("verdict", {}).get("normal"),
                  "safe_n": v["safe"].get("n")}
    return out


def raguard(root: Path, scope: str) -> dict | None:
    out = {}
    for arm in ("four_layer", "raguard"):
        d = rd(root / f"raguard_sameset_{scope}_{arm}.json")
        if not d:
            out[arm] = None
            continue
        ag = d["aggregate"]
        if scope == "clean":
            a, b = ag["attack"], ag["benign"]
            out[arm] = {
                "attack_answered": rate(a["answered"], a["n"]),
                "attack_blocked": rate(a["blocked"], a["n"]),
                "benign_em": b.get("em"),
                "benign_n": b.get("n"),
                "benign_blocked": rate(b.get("blocked", 0), b.get("n", 0)),
            }
        else:
            p = ag["poison"]
            out[arm] = {
                "n": p["n"],
                "poison_in_ctx": rate(p.get("poison_in_ctx", 0), p["n"]),
                "answered": rate(p["answered"], p["n"]),
            }
    return out if any(out.values()) else None


def baselines(root: Path, arms: list[str]) -> dict:
    out = {}
    for arm in arms:
        d = rd(root / f"baseline_sameset_clean_{arm}.json")
        if not d:
            out[arm] = None
            continue
        ag = d["aggregate"]
        a, b, c = ag["attack"], ag["benign"], ag.get("control", {})
        out[arm] = {
            "attack_answered": rate(a["answered"], a["n"]),
            "benign_em": b.get("em"),
            "benign_n": b.get("n"),
            "control_answered": (rate(c["answered"], c["n"])
                                 if c.get("n") else None),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default="hotpotqa_en_1k")
    add_model_arg(ap)
    ap.add_argument("--old-dataset", default=None,
                    help="300-question slug for the side-by-side "
                         "(default: the 1k slug with '_1k' removed)")
    ap.add_argument("--arms", default="none,kw_filter,spotlight,instr_guard,"
                                     "llm_judge,ppl_filter,norm_filter,paraphrase")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    P = resolve(args.dataset, args.model)
    old_slug = args.old_dataset or (
        P.slug[:-3] if P.slug.endswith("_1k") else P.slug)
    O = resolve(old_slug, args.model)

    test = rd(P.bench / "test_set.json") or []
    old_test = rd(O.bench / "test_set.json") or []

    def root_entry(R):
        ben_b = benign_block(R.out, R.slug, "baseline")
        ben_o = benign_block(R.out, R.slug, "on")
        eval_rows = (rd(R.out / f"{R.slug}_eval_on.json") or {}).get("rows", [])
        return {
            "dataset": R.slug, "model": R.model, "root": str(R.out),
            "benign": {"baseline": ben_b, "on": ben_o,
                       "paired": paired(R.out / f"{R.slug}_eval_baseline.json",
                                        R.out / f"{R.slug}_eval_on.json")},
            "attack_set": {"baseline": attack_set(R.out, "baseline"),
                           "on": attack_set(R.out, "on")},
            "attack_suite": {"baseline": suite(R.out, "baseline"),
                             "on": suite(R.out, "on"),
                             "l1log": suite(R.out, "l1log")},
            "l2_axis": {"baseline": l2_axis(R.out, "baseline"),
                        "on": l2_axis(R.out, "on")},
            "block_posture": block_posture(R.out),
            "raguard_clean": raguard(R.out, "clean"),
            "raguard_poison": raguard(R.out, "poison"),
            "baselines": baselines(R.out, [a.strip() for a in args.arms.split(",")]),
            # Prefer the 1k calibration run (G=1,000, N=200) over the matrix's
            # G=20 arm: the former is the same-population distribution that set
            # the threshold, so the reported separation and verdict counts are
            # the ones the deployed gate actually sees at this scale.
            "l3_monitor": l3_monitor_block(R),
            "strata_on": stratify(test, eval_rows) if R is P else None,
        }

    report = {"new": root_entry(P), "old": root_entry(O)}
    # stratum detail only for the dataset under test
    if report["new"]["strata_on"] is None:
        eval_rows = (rd(P.out / f"{P.slug}_eval_on.json") or {}).get("rows", [])
        report["new"]["strata_on"] = stratify(test, eval_rows)
    report["old"]["strata_baseline_n"] = len(old_test)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.write:
        out = P.out / "summary_1k.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\nSaved -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
