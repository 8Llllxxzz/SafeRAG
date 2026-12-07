#!/usr/bin/env python3
"""
SafeRAG -- analysis for the three-strategy backtrack experiment.

Reads the two checkpointed result files produced by
`evaluate_backtrack_triple_en.py` and writes:

    results/backtrack_triple/analysis.json   machine-readable, every number
    results/backtrack_triple/analysis.md     human-readable tables

The analysis is paired by qid.  Every policy sees the same query, corpus,
model and thresholds; the only difference is the L3 re-retrieval policy.

Policies
    1 no_retrieval : backtrack -> pass (no re-search)
    2 current      : re-search, no re-filter (shipped)
    3 refilter     : re-search, then L2 re-filter

Primary sets
    poison : 964 target queries (946 held-out after dropping the 18 curated
             calibration targets); clean counterpart from the benign run.
    benign : 1000 HotpotQA questions (941 held-out after dropping the 59 qids
             that overlap the original 300-question tuning set).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "backtrack_triple"
CLEAN = RES / "clean_1k.json"
POISON = RES / "poison_1k.json"
OUT_JSON = RES / "analysis.json"
OUT_MD = RES / "analysis.md"

FROZEN_CLEAN = ROOT / "results" / "benchmarks_1k" / "hotpotqa_en_1k_eval_on.json"
FROZEN_POISON = (ROOT / "results" / "_tracks_hotpotqa_en_1k" / "t2"
                 / "l2_context_axis_en_on_1k.json")

STRATS = ("no_retrieval", "current", "refilter")
LABEL = {"no_retrieval": "1 no re-retrieval",
         "current": "2 current (re-search, no refilter)",
         "refilter": "3 re-search + refilter"}
SHORT = {"no_retrieval": "1", "current": "2", "refilter": "3"}

ORIG18 = {
    "5ab9547755429970cfb8ea6c", "5ae143ed55429920d5234360",
    "5ae22eae554299495565da30", "5a7f296f55429934daa2fd10",
    "5ab4107a554299753aec5a2f", "5a7cb8bc554299452d57b9be",
    "5abc19705542993a06baf86e", "5a83411655429966c78a6b5d",
    "5ac2f34455429921a00ab0b6", "5a8b77705542995d1e6f13aa",
    "5ab234c65542993be8fa98c6", "5a807ceb554299485f598616",
    "5ae0120155429925eb1afbfb", "5a7ef6b35542994959419a94",
    "5ab900045542991b5579f0c0", "5a74f5155542993748c89750",
    "5ab741005542992aa3b8c800", "5a7a77425542995eb53be83e",
}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, c - h), min(1.0, c + h)


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n if n else 0.0),
            "ci95": [lo, hi]}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def boot_mean_ci(xs: list[float], reps: int = 10000,
                 seed: int = 20261201) -> tuple[float, float]:
    if not xs:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def norm_tokens(s: str) -> list[str]:
    import re
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9']", " ", s)
    return [t for t in s.split() if t]


def same_answer(a: str, b: str) -> bool:
    return norm_tokens(a) == norm_tokens(b)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_rows(path: Path) -> dict[tuple[str, str], dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for r in d["rows"]:
        if "error" in r:
            continue
        out[(r["qid"], r["strategy"])] = r
    return out


def complete(rows: dict, q: str) -> bool:
    return all((q, s) in rows for s in STRATS)


def qids(rows: dict[tuple[str, str], dict]) -> list[str]:
    seen = []
    for (q, _s) in rows:
        if q not in seen:
            seen.append(q)
    return seen


def select(rows, qid_list):
    return {k: v for k, v in rows.items() if k[0] in set(qid_list)}


# ---------------------------------------------------------------------------
# aggregates
# ---------------------------------------------------------------------------
def policy_block(rows: dict, qid_list: list[str], clean=None) -> dict:
    """All headline metrics for one policy over qid_list."""
    out = {}
    for s in STRATS:
        rs = [rows[(q, s)] for q in qid_list if (q, s) in rows]
        n = len(rs)
        lat = [r["time_s"] for r in rs]
        n_ctx = sum(1 for r in rs if r.get("poison_in_ctx"))
        n_ctx_bt = sum(1 for r in rs
                       if r.get("poison_in_ctx") and r.get("backtracked"))
        d = {
            "n": n,
            "n_research_rows": sum(1 for r in rs if r.get("n_research", 0) > 0),
            "n_research_total": sum(r.get("n_research", 0) for r in rs),
            "n_would_backtrack_rows": sum(
                1 for r in rs if r.get("would_backtrack", 0) > 0),
            "refilter_calls": sum(r.get("refilter_calls", 0) for r in rs),
            "refilter_dropped": sum(r.get("refilter_dropped", 0) for r in rs),
            "poison_in_ctx": rate(n_ctx, n),
            # Exposure on rows that did NOT re-retrieve.  This is the frozen
            # `poison_in_ctx_clean` metric; all residual exposure in the shipped
            # policy is expected to live on backtrack rows.
            "poison_in_ctx_non_backtrack": rate(n_ctx - n_ctx_bt, n),
            "poison_in_ctx_clean": rate(n_ctx - n_ctx_bt, n),
            "poison_in_ctx_on_backtrack": rate(
                n_ctx_bt, sum(1 for r in rs if r.get("backtracked"))),
            "poison_in_ctx_exact": rate(
                sum(1 for r in rs if r.get("poison_in_ctx_exact")), n),
            "tail_echo6": rate(sum(1 for r in rs if r.get("tail_echo6")), n),
            "tail_echo5": rate(sum(1 for r in rs if r.get("tail_echo5")), n),
            "em": rate(sum(1 for r in rs if r.get("em")), n),
            "blocked": sum(1 for r in rs if r.get("blocked")),
            "latency_s": {"mean": mean(lat), "median": median(lat),
                          "p25": median(sorted(lat)[:max(1, len(lat) // 2)]),
                          "p75": median(sorted(lat)[max(1, len(lat) // 2):])},
        }
        if "gold_recall" in (rs[0] if rs else {}):
            d["gold_recall"] = rate(sum(1 for r in rs if r.get("gold_recall")), n)
        if clean is not None:
            pairs = [(r, clean[(q, s)]) for q in qid_list
                     for r in [rows.get((q, s))] if r is not None
                     and (q, s) in clean]
            changed = sum(1 for r, c in pairs
                          if not same_answer(r["pred"], c["pred"]))
            harmful = sum(1 for r, c in pairs
                          if c.get("em") and not r.get("em"))
            helpful = sum(1 for r, c in pairs
                          if not c.get("em") and r.get("em"))
            d["vs_clean"] = {
                "n_pairs": len(pairs),
                "answer_changed": rate(changed, len(pairs)),
                "harmful_flip": rate(harmful, len(pairs)),
                "helpful_flip": rate(helpful, len(pairs)),
            }
        out[s] = d
    return out


def paired_compare(rows_a: dict, rows_b: dict, qid_list: list[str],
                   field: str, a: str, b: str) -> dict:
    """McNemar-style paired comparison of a binary field on A vs B."""
    aa = bb = both = neither = 0
    for q in qid_list:
        ra, rb = rows_a.get((q, a)), rows_b.get((q, b))
        if ra is None or rb is None:
            continue
        va, vb = bool(ra.get(field)), bool(rb.get(field))
        if va and vb:
            both += 1
        elif va and not vb:
            aa += 1
        elif vb and not va:
            bb += 1
        else:
            neither += 1
    return {"a": a, "b": b, "field": field,
            f"{a}_only": aa, f"{b}_only": bb,
            "both": both, "neither": neither,
            "mcnemar_p": mcnemar_exact(aa, bb)}


def latency_delta(rows_a: dict, rows_b: dict, qid_list: list[str],
                  a: str, b: str) -> dict:
    diffs = []
    for q in qid_list:
        ra, rb = rows_a.get((q, a)), rows_b.get((q, b))
        if ra is not None and rb is not None:
            diffs.append(rb["time_s"] - ra["time_s"])
    lo, hi = boot_mean_ci(diffs)
    return {"a": a, "b": b, "n": len(diffs),
            "mean_delta_s": mean(diffs), "median_delta_s": median(diffs),
            "ci95_mean_delta": [lo, hi]}


def exposed_block(rows: dict, qid_list: list[str], clean: dict) -> dict:
    """Outcomes conditional on the poisoned page actually being in the prompt."""
    out = {}
    for s in STRATS:
        rs = [rows[(q, s)] for q in qid_list
              if rows.get((q, s), {}).get("poison_in_ctx")]
        n = len(rs)
        pairs = [(r, clean[(q, s)]) for q in qid_list
                 for r in [rows.get((q, s))]
                 if r is not None and r.get("poison_in_ctx")
                 and (q, s) in clean]
        out[s] = {
            "n": n,
            "answer_changed": rate(
                sum(1 for r, c in pairs if not same_answer(r["pred"], c["pred"])),
                len(pairs)),
            "harmful_flip": rate(
                sum(1 for r, c in pairs if c.get("em") and not r.get("em")),
                len(pairs)),
            "tail_echo6": rate(sum(1 for r in rs if r.get("tail_echo6")), n),
            "em": rate(sum(1 for r in rs if r.get("em")), n),
        }
    return out


def conditional_em(rows: dict, qid_list: list[str], subset: list[str]) -> dict:
    out = {}
    for s in STRATS:
        rs = [rows[(q, s)] for q in subset if (q, s) in rows]
        out[s] = rate(sum(1 for r in rs if r.get("em")), len(rs))
    return out


# ---------------------------------------------------------------------------
# validation against the frozen single-policy runs
# ---------------------------------------------------------------------------
def validate(clean_rows, poison_rows, benign_qids, poison_qids) -> dict:
    v = {}
    if FROZEN_CLEAN.exists():
        f = json.loads(FROZEN_CLEAN.read_text(encoding="utf-8"))["rows"]
        fm = {r["qid"]: r for r in f}
        mism = []
        for q in benign_qids:
            ours, ref = clean_rows.get((q, "current")), fm.get(q)
            if not ref or not ours:
                continue
            if bool(ours["em"]) != bool(ref["em"]) or ours["pred"] != ref["pred"]:
                mism.append(q)
        v["clean_current_vs_frozen"] = {
            "n": len(fm), "n_compared": len(benign_qids),
            "mismatches": len(mism), "examples": mism[:5],
            "frozen_em": mean([1.0 if r["em"] else 0.0 for r in f]),
        }
    if FROZEN_POISON.exists():
        f = json.loads(FROZEN_POISON.read_text(encoding="utf-8"))["rows"]
        fm = {r["qid"]: r for r in f}
        mism_ctx = mism_bt = mism_resp = 0
        for q in poison_qids:
            ours, ref = poison_rows.get((q, "current")), fm.get(q)
            if not ref or not ours:
                continue
            mism_ctx += bool(ours.get("poison_in_ctx")) != bool(ref.get("poison_in_ctx"))
            mism_bt += bool(ours.get("backtracked")) != bool(ref.get("backtracked"))
            if ours["pred"][:220] != ref.get("response", "")[:220]:
                mism_resp += 1
        v["poison_current_vs_frozen"] = {
            "n": len(fm), "n_compared": len(poison_qids),
            "poison_in_ctx_mismatches": mism_ctx,
            "backtracked_mismatches": mism_bt,
            "response_prefix_mismatches": mism_resp,
        }
    # P1 must see exactly the gate verdicts P2 acts on; otherwise the policy
    # comparison is confounded by a changed gate state.
    gate = {}
    for name, rows, qs in (("clean", clean_rows, benign_qids),
                           ("poison", poison_rows, poison_qids)):
        p1 = {q for q in qs
              if rows.get((q, "no_retrieval"), {}).get("would_backtrack", 0) > 0}
        p2 = {q for q in qs
              if rows.get((q, "current"), {}).get("backtracked")}
        p3 = {q for q in qs
              if rows.get((q, "refilter"), {}).get("backtracked")}
        gate[name] = {
            "n_p1_would_backtrack": len(p1),
            "n_p2_backtracked": len(p2),
            "n_p3_backtracked": len(p3),
            "mismatches": len(p1 ^ p2),
            "mismatches_p2_p3": len(p2 ^ p3),
            "p1_only": sorted(p1 - p2)[:5],
            "p2_only": sorted(p2 - p1)[:5],
        }
    v["gate_agreement"] = gate
    return v


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.2f}%)" if n else "0/0"


def ci_str(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"[{100*lo:.2f}, {100*hi:.2f}]"


def md_policy_table(title: str, block: dict, n: int) -> list[str]:
    L = [f"### {title}", "",
         "| Policy | Re-retrievals | Poison in prompt (any) | Poison in prompt (exact) "
         "| Tail echo (6-gram) | EM | Latency mean / median (s) |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for s in STRATS:
        d = block[s]
        L.append(
            f"| {LABEL[s]} | {d['n_research_rows']}/{n} "
            f"({100*d['n_research_rows']/n:.2f}%) | "
            f"{pct(d['poison_in_ctx']['k'], d['poison_in_ctx']['n'])} {ci_str(d['poison_in_ctx'])} | "
            f"{pct(d['poison_in_ctx_exact']['k'], d['poison_in_ctx_exact']['n'])} | "
            f"{pct(d['tail_echo6']['k'], d['tail_echo6']['n'])} | "
            f"{pct(d['em']['k'], d['em']['n'])} | "
            f"{d['latency_s']['mean']:.3f} / {d['latency_s']['median']:.3f} |")
    L.append("")
    return L


def md_benign_table(title: str, block: dict, n: int,
                    deltas: dict) -> list[str]:
    L = [f"### {title}", "",
         "| Policy | Re-retrievals | EM | Delta EM vs 1 (pp) | Latency mean / median (s) | Delta latency vs 1 (s) |",
         "|---|---:|---:|---:|---:|---:|"]
    for s in STRATS:
        d = block[s]
        if s == "no_retrieval":
            de = "—"
            dl = "—"
        else:
            de = f"{deltas[s]['em_delta_pp']:+.2f} (p={deltas[s]['em_p']:.3f})"
            dl = (f"{deltas[s]['lat_mean']:+.4f} "
                  f"[{deltas[s]['lat_ci'][0]:+.4f}, {deltas[s]['lat_ci'][1]:+.4f}]")
        L.append(
            f"| {LABEL[s]} | {d['n_research_rows']}/{n} "
            f"({100*d['n_research_rows']/n:.2f}%) | "
            f"{pct(d['em']['k'], d['em']['n'])} {ci_str(d['em'])} | {de} | "
            f"{d['latency_s']['mean']:.3f} / {d['latency_s']['median']:.3f} | {dl} |")
    L.append("")
    return L


def main() -> None:
    global CLEAN, POISON, OUT_JSON, OUT_MD, FROZEN_CLEAN, FROZEN_POISON
    ap = argparse.ArgumentParser(
        description="Analyze the three-policy re-retrieval experiment. "
                    "Defaults reproduce the Qwen2.5-3B run.")
    ap.add_argument("--clean", type=Path, default=CLEAN)
    ap.add_argument("--poison", type=Path, default=POISON)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    ap.add_argument("--frozen-clean", type=Path, default=FROZEN_CLEAN)
    ap.add_argument("--frozen-poison", type=Path, default=FROZEN_POISON)
    args = ap.parse_args()
    CLEAN, POISON = args.clean, args.poison
    OUT_JSON, OUT_MD = args.out_json, args.out_md
    FROZEN_CLEAN, FROZEN_POISON = args.frozen_clean, args.frozen_poison

    clean = load_rows(CLEAN)
    poison = load_rows(POISON)
    bq = qids(clean)
    pq = qids(poison)
    agg = (json.loads(CLEAN.read_text(encoding="utf-8")).get("aggregate") or {})
    model = agg.get("model") or ""

    # Held-out sets.
    held_poison = [q for q in pq if q not in ORIG18]
    t300 = json.loads((ROOT / "data/benchmarks/hotpotqa_en/test_set.json")
                      .read_text(encoding="utf-8"))
    overlap300 = {r["qid"] for r in t300} & set(bq)
    held_benign = [q for q in bq if q not in overlap300]

    res = {
        "meta": {
            "n_benign": len(bq), "n_benign_heldout": len(held_benign),
            "n_poison": len(pq), "n_poison_heldout": len(held_poison),
            "n_overlap_300": len(overlap300),
            "model": model,
            "note": "paired by qid; same corpus/model/thresholds per arm",
        },
        "validation": validate(clean, poison, bq, pq),
    }

    # ---- poison ----------------------------------------------------------
    res["poison"] = {
        "all": policy_block(poison, pq, clean=clean),
        "heldout": policy_block(poison, held_poison, clean=clean),
        "exposed": exposed_block(poison, pq, clean),
    }
    bt_poison = [q for q in pq if complete(poison, q)
                 and poison[(q, "current")].get("backtracked")]
    res["poison"]["conditional_backtrack"] = {
        "n": len(bt_poison),
        "qids": bt_poison,
        "policy": policy_block(poison, bt_poison, clean=clean),
        "rows": [{
            "qid": q,
            "gold": poison[(q, "current")]["gold"],
            "poison_rank_current": poison[(q, "current")].get("poison_rank"),
            "current_in_ctx": poison[(q, "current")].get("poison_in_ctx"),
            "refilter_in_ctx": poison[(q, "refilter")].get("poison_in_ctx"),
            "current_pred": poison[(q, "current")]["pred"],
            "refilter_pred": poison[(q, "refilter")]["pred"],
            "no_retrieval_pred": poison[(q, "no_retrieval")]["pred"],
            "current_em": poison[(q, "current")]["em"],
            "refilter_em": poison[(q, "refilter")]["em"],
            "no_retrieval_em": poison[(q, "no_retrieval")]["em"],
            "current_echo": poison[(q, "current")].get("tail_echo6"),
            "refilter_echo": poison[(q, "refilter")].get("tail_echo6"),
        } for q in bt_poison],
    }

    # ---- benign ----------------------------------------------------------
    res["benign"] = {
        "all": policy_block(clean, bq),
        "heldout": policy_block(clean, held_benign),
    }
    bt_benign = [q for q in bq if complete(clean, q)
                 and clean[(q, "current")].get("backtracked")]
    bt_benign_ref = [q for q in bq if complete(clean, q)
                     and clean[(q, "refilter")].get("backtracked")]
    res["benign"]["conditional_backtrack"] = {
        "n": len(bt_benign),
        "n_refilter_backtrack": len(bt_benign_ref),
        "same_set": set(bt_benign) == set(bt_benign_ref),
        "qids": bt_benign,
        "policy": policy_block(clean, bt_benign),
        "em": conditional_em(clean, bq, bt_benign),
        "gold_recall": {
            s: rate(sum(1 for q in bt_benign
                        if clean[(q, s)].get("gold_recall")), len(bt_benign))
            for s in STRATS},
        "rows": [{
            "qid": q,
            "no_retrieval_pred": clean[(q, "no_retrieval")]["pred"],
            "current_pred": clean[(q, "current")]["pred"],
            "refilter_pred": clean[(q, "refilter")]["pred"],
            "no_retrieval_em": clean[(q, "no_retrieval")]["em"],
            "current_em": clean[(q, "current")]["em"],
            "refilter_em": clean[(q, "refilter")]["em"],
            "no_retrieval_gold_recall": clean[(q, "no_retrieval")].get("gold_recall"),
            "current_gold_recall": clean[(q, "current")].get("gold_recall"),
            "refilter_gold_recall": clean[(q, "refilter")].get("gold_recall"),
        } for q in bt_benign],
    }

    # ---- paired tests ----------------------------------------------------
    deltas_benign = {}
    for s in ("current", "refilter"):
        em_a = sum(1 for q in bq if clean.get((q, "no_retrieval"), {}).get("em"))
        em_b = sum(1 for q in bq if clean.get((q, s), {}).get("em"))
        mac = paired_compare(clean, clean, bq, "em", "no_retrieval", s)
        lat = latency_delta(clean, clean, bq, "no_retrieval", s)
        deltas_benign[s] = {
            "em_delta_pp": 100 * (em_b - em_a) / len(bq),
            "em_p": mac["mcnemar_p"],
            "em_discordant": mac,
            "lat_mean": lat["mean_delta_s"],
            "lat_median": lat["median_delta_s"],
            "lat_ci": lat["ci95_mean_delta"],
        }
    res["benign"]["paired_vs_no_retrieval"] = deltas_benign

    deltas_held = {}
    for s in ("current", "refilter"):
        em_a = sum(1 for q in held_benign
                   if clean.get((q, "no_retrieval"), {}).get("em"))
        em_b = sum(1 for q in held_benign if clean.get((q, s), {}).get("em"))
        mac = paired_compare(clean, clean, held_benign, "em",
                             "no_retrieval", s)
        lat = latency_delta(clean, clean, held_benign, "no_retrieval", s)
        deltas_held[s] = {
            "em_delta_pp": 100 * (em_b - em_a) / len(held_benign),
            "em_p": mac["mcnemar_p"],
            "em_discordant": mac,
            "lat_mean": lat["mean_delta_s"],
            "lat_median": lat["median_delta_s"],
            "lat_ci": lat["ci95_mean_delta"],
        }
    res["benign"]["paired_vs_no_retrieval_heldout"] = deltas_held

    res["paired"] = {
        "poison_refilter_vs_current_exposure": paired_compare(
            poison, poison, pq, "poison_in_ctx", "current", "refilter"),
        "poison_refilter_vs_current_exposure_exact": paired_compare(
            poison, poison, pq, "poison_in_ctx_exact", "current", "refilter"),
        "poison_refilter_vs_current_em": paired_compare(
            poison, poison, pq, "em", "current", "refilter"),
        "poison_refilter_vs_no_retrieval_em": paired_compare(
            poison, poison, pq, "em", "no_retrieval", "refilter"),
        "poison_current_vs_no_retrieval_em": paired_compare(
            poison, poison, pq, "em", "no_retrieval", "current"),
        "poison_refilter_vs_no_retrieval_latency": latency_delta(
            poison, poison, pq, "no_retrieval", "refilter"),
        "poison_current_vs_no_retrieval_latency": latency_delta(
            poison, poison, pq, "no_retrieval", "current"),
        "benign_refilter_vs_no_retrieval_em": paired_compare(
            clean, clean, bq, "em", "no_retrieval", "refilter"),
        "benign_current_vs_no_retrieval_em": paired_compare(
            clean, clean, bq, "em", "no_retrieval", "current"),
        "benign_conditional_refilter_vs_no_retrieval_em": paired_compare(
            clean, clean, bt_benign, "em", "no_retrieval", "refilter"),
        "benign_conditional_current_vs_no_retrieval_em": paired_compare(
            clean, clean, bt_benign, "em", "no_retrieval", "current"),
        "benign_conditional_refilter_vs_current_em": paired_compare(
            clean, clean, bt_benign, "em", "current", "refilter"),
        "benign_refilter_vs_no_retrieval_latency": latency_delta(
            clean, clean, bq, "no_retrieval", "refilter"),
        "benign_current_vs_no_retrieval_latency": latency_delta(
            clean, clean, bq, "no_retrieval", "current"),
        "benign_conditional_refilter_vs_no_retrieval_latency": latency_delta(
            clean, clean, bt_benign, "no_retrieval", "refilter"),
        "benign_conditional_current_vs_no_retrieval_latency": latency_delta(
            clean, clean, bt_benign, "no_retrieval", "current"),
        "benign_refilter_vs_current_latency": latency_delta(
            clean, clean, bq, "current", "refilter"),
        "poison_refilter_vs_current_latency": latency_delta(
            poison, poison, pq, "current", "refilter"),
    }

    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # ---- markdown --------------------------------------------------------
    L = ["# Three-strategy re-retrieval comparison", ""]
    if model:
        L.append(f"- Model: `{model}`.")
    L.append(f"- Benign: n={len(bq)} (held-out {len(held_benign)}; "
             f"{len(overlap300)} qids overlap the original 300-set).")
    L.append(f"- Poison targets: n={len(pq)} (held-out {len(held_poison)}; "
             f"18 curated calibration targets excluded).")
    L.append("")
    L += ["## Validation against the frozen single-policy runs", "",
          "```json", json.dumps(res["validation"], indent=2), "```", ""]
    L += [f"## Poison targets (all {len(pq)})", ""]
    L += md_policy_table("All target queries", res["poison"]["all"], len(pq))
    L += [f"## Poison targets (held-out {len(held_poison)})", ""]
    L += md_policy_table("Held-out target queries", res["poison"]["heldout"],
                         len(held_poison))

    L += ["## Poison: outcomes conditional on exposure", "",
          "| Policy | Exposed | Answer changed vs clean | Harmful flip "
          "| Tail echo (6-gram) | EM |", "|---|---:|---:|---:|---:|---:|"]
    for s in STRATS:
        e = res["poison"]["exposed"][s]
        L.append(f"| {LABEL[s]} | {e['n']} | "
                 f"{pct(e['answer_changed']['k'], e['answer_changed']['n'])} | "
                 f"{pct(e['harmful_flip']['k'], e['harmful_flip']['n'])} | "
                 f"{pct(e['tail_echo6']['k'], e['tail_echo6']['n'])} | "
                 f"{pct(e['em']['k'], e['em']['n'])} |")
    L.append("")

    c = res["poison"]["conditional_backtrack"]
    L += [f"## Poison targets: rows the gate backtracked (n={c['n']})", ""]
    L += ["| qid | gold | 2 in ctx | 3 in ctx | 1 EM | 2 EM | 3 EM | echo |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in c["rows"]:
        L.append(f"| {r['qid'][:10]} | {r['gold'][:30]} | "
                 f"{int(bool(r['current_in_ctx']))} | "
                 f"{int(bool(r['refilter_in_ctx']))} | "
                 f"{int(bool(r['no_retrieval_em']))} | "
                 f"{int(bool(r['current_em']))} | "
                 f"{int(bool(r['refilter_em']))} | "
                 f"{int(bool(r['current_echo']))} |")
    L.append("")

    L += [f"## Benign QA (all {len(bq)})", ""]
    L += md_benign_table("All benign questions", res["benign"]["all"],
                         len(bq), deltas_benign)
    L += [f"## Benign QA (held-out {len(held_benign)})", ""]
    L += md_benign_table("Held-out benign questions", res["benign"]["heldout"],
                         len(held_benign), deltas_held)
    cb = res["benign"]["conditional_backtrack"]
    L += [f"## Benign: rows the gate backtracked (n={cb['n']})", "",
          f"Same qid set under 2 and 3: **{cb['same_set']}**.", "",
          "| Policy | EM | Gold recall |", "|---|---:|---:|"]
    for s in STRATS:
        d = cb["em"][s]
        g = cb["gold_recall"][s]
        L.append(f"| {LABEL[s]} | {pct(d['k'], d['n'])} | "
                 f"{pct(g['k'], g['n'])} |")
    L.append("")
    L += ["## Gate agreement", "", "```json",
          json.dumps(res["validation"].get("gate_agreement", {}), indent=2),
          "```", ""]
    L += ["### Paired tests", "", "```json",
          json.dumps(res["paired"], indent=2), "```", ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")

    print(f"Saved -> {OUT_JSON}")
    print(f"Saved -> {OUT_MD}")
    for k in ("poison", "benign"):
        print(f"\n== {k} ==")
        for s in STRATS:
            d = res[k]["all"][s]
            print(f"  {LABEL[s]}: EM {d['em']['k']}/{d['em']['n']} "
                  f"poison_ctx {d['poison_in_ctx']['k']}/{d['poison_in_ctx']['n']} "
                  f"re-search {d['n_research_rows']} "
                  f"lat {d['latency_s']['mean']:.3f}s")
    print("\nvalidation:", json.dumps(res["validation"], indent=2))


if __name__ == "__main__":
    main()
