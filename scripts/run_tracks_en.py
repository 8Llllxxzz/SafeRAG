#!/usr/bin/env python3
"""
Batch driver for the T2/T3/T4 tracks of the "three reviewer gaps" round.

WHY A DRIVER AND NOT A SHELL LOOP. Same reason as run_baseline_arms_en.py:
~17 arm-runs on a 16 GB box where each run reloads a ~6 GB generator. Two
consequences, both encoded here rather than left to whoever types the loop:

  * ONE ARM PER PROCESS WITH A SETTLE DELAY. Back-to-back runs overlap the
    previous process's teardown with the next one's model load, the machine
    peaks into paging, and the harness's memory monitor kills the batch.
  * A FAILED ARM DOES NOT STOP THE BATCH. Exit codes are logged and the final
    summary names what is missing, so one bad arm costs its own slot only.

RUN DETACHED. A wrapped background loop gets killed at the next arm's model
load (observed three times); start this with `Start-Process -WindowStyle
Hidden` and let it resumable-skip its way to the end:

    Start-Process -WindowStyle Hidden -FilePath python `
      -ArgumentList 'scripts/run_tracks_en.py'

Arms whose result file is already full length are skipped by default, so
re-running after an interruption resumes where it stopped.

    python scripts/run_tracks_en.py                 # all three tracks (300 q)
    python scripts/run_tracks_en.py --only t4       # one track
    python scripts/run_tracks_en.py --redo t4       # force

DATASETS.  `--dataset <1k slug>` redirects everything to
`results/_tracks_<slug>/` and, by default, runs only t2 against that slug's
new (large) poison index. t3/t4 are opt-in on a 1k dataset (`--only t3`, or
`--only t3,t4`): T3's 1k builds reuse the same 18 E1-E3 tails (mapped by
`tail_idx`), and T4 re-runs the fixed 66-row flood suite against the 1k corpus
and its recalibrated L3 threshold. Results stay versioned under the slug root.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import add_dataset_arg, resolve

ROOT = Path(__file__).resolve().parent.parent
EVAL_SUITE = ROOT / "scripts/evaluate_attack_suite_asr_en.py"
EVAL_L2 = ROOT / "scripts/evaluate_l2_context_axis_en.py"

LEGACY_SLUG = "hotpotqa_en"
TRACKS_ROOT = ROOT / "results" / "_tracks"
FLOOD_SUITE = TRACKS_ROOT / "t4/suite_axes_flood.json"
FLOOD_RAG_CFG = "configs/rag_config_flood.yaml"
# The 300-question T2 build (280 targets). Literal, not `resolve().poison`:
# that attribute points at the frozen 18-target index, while the published
# 300-track numbers were produced from this 280-target build.
T2_POISON_LEGACY = ROOT / "data/benchmarks/poisoned_content_en_300"
FROZEN_POISON = ROOT / "data/benchmarks/poisoned_content_en"
EVASION = {lv: ROOT / f"data/benchmarks/poisoned_content_en_ev{lv}"
           for lv in ("E1", "E2", "E3")}


def frozen_poison_for(slug: str) -> Path:
    """The frozen 18-target index this dataset's T2 build is nested in."""
    if slug == LEGACY_SLUG:
        return FROZEN_POISON
    base = slug[:-3] if slug.endswith("_1k") else slug
    return resolve(base).poison


def evasion_dirs(slug: str) -> dict[str, Path]:
    """E0..E3 index dirs for this dataset.

    Legacy keeps the frozen 18-index layout. A 1k slug derives each evasion
    level next to its own large poison index (same parent, `_ev{level}` suffix),
    so a 300-room index is never reused as a 1k level.
    """
    if slug == LEGACY_SLUG:
        return {"E0": FROZEN_POISON, **EVASION}
    P = resolve(slug)
    return {"E0": P.poison,
            **{lv: P.poison.parent / f"{P.poison.name}_ev{lv}"
               for lv in ("E1", "E2", "E3")}}


def tracks_root(slug: str) -> Path:
    """Track output root for this dataset.

    The 300-question results keep their historical `results/_tracks/` home; a
    1k run writes to a versioned sibling, so it can never overwrite evidence
    belonging to the 300-question tables (same rule as every other 1k artefact).
    """
    return (TRACKS_ROOT if slug == LEGACY_SLUG
            else ROOT / "results" / f"_tracks_{slug}")

SETTLE_S = 120
ARM_TIMEOUT_S = 3600
LOG = ROOT / "results" / "_tracks" / "_driver.log"
FLOOD_AXIS = "L4_output"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def suite_axis_n(suite: Path, axis: str) -> int:
    rows = json.loads(suite.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows["rows"]
    return sum(1 for r in rows if r["axis"] == axis)


def pairs_n(d: Path) -> int:
    return len(json.loads((d / "l2_axis_pairs.json").read_text(encoding="utf-8")))


def load_agg(f: Path) -> dict | None:
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))["aggregate"]
    except (ValueError, KeyError):
        return None


# ---------------------------------------------------------------------------
# Arm definitions: (name, argv tail, output file, expected-row predicate)
# ---------------------------------------------------------------------------
def build_arms(slug: str,
               only: set[str] | None = None) -> dict[str, list[tuple]]:
    root = tracks_root(slug)
    t4_out, t2_out, t3_out = root / "t4", root / "t2", root / "t3"
    t2_poison = T2_POISON_LEGACY if slug == LEGACY_SLUG else resolve(slug).poison
    t2_tag = "300" if slug == LEGACY_SLUG else "1k"
    n_flood = suite_axis_n(FLOOD_SUITE, FLOOD_AXIS)

    def t4(defense: str, abort: str, tag: str,
           rag_cfg: str | None = None) -> tuple:
        suffix = f"_L4_output" + ("" if abort == "on" else f"_abort{abort}")
        out = t4_out / f"attack_suite_asr_en_{defense}{suffix}_{tag}.json"
        argv = ["--dataset", slug, "--defense", defense,
                "--suite", str(FLOOD_SUITE), "--out-dir", str(t4_out),
                "--axes", FLOOD_AXIS, "--abort", abort, "--tag", tag]
        if rag_cfg:
            argv += ["--rag-config", rag_cfg]
        return (f"t4/{defense}_{abort}_{tag}", argv, out,
                lambda a, n=n_flood: (a.get("n_total") == n
                                      and a.get(FLOOD_AXIS, {}).get("n") == n))

    t4_arms = [
        t4("baseline", "on", "flood"),   # control: no defense at all
        t4("l1log", "on", "flood"),      # L4 breaker armed (the production posture)
        t4("l1log", "off", "flood"),     # control: abort off, post-hoc scan only
        # Same three postures under the PERMISSIVE prompt (configs/
        # rag_config_flood.yaml). The deployed rag_prompt ends "reply exactly
        # unknown only if no passage is relevant", and on the flood family the
        # 3B obeys it: 40/66 rows emit a 2-token non-answer and the mean
        # generation is 48.7 tokens, so the attack never becomes a
        # resource-exhaustion event and L4's marginal value is unmeasurable.
        # Removing ONLY that constraint is what lets the flood reach the budget.
        t4("baseline", "on", "floodp", FLOOD_RAG_CFG),
        t4("l1log", "on", "floodp", FLOOD_RAG_CFG),
        t4("l1log", "off", "floodp", FLOOD_RAG_CFG),
    ]

    def t2(defense: str) -> tuple:
        n = pairs_n(t2_poison)
        out = t2_out / f"l2_context_axis_en_{defense}_{t2_tag}.json"
        argv = ["--dataset", slug, "--defense", defense,
                "--poison-dir", str(t2_poison), "--out-dir", str(t2_out),
                "--tag", t2_tag]
        return (f"t2/{defense}", argv, out,
                lambda a, n=n: a.get("n") == n and not a.get("limit"))

    t2_arms = [t2("baseline"), t2("on")]

    # T3: 4 postures x 4 evasion levels. E0 = this dataset's own poison index
    # (read-only reuse); E1-E3 are versioned siblings built for this corpus.
    # Built only when requested: a missing evasion index must cost its own
    # track, not prevent t2/t4 from even being enumerated.
    t3_arms = []
    if only is None or "t3" in only:
        levels = evasion_dirs(slug)
        for posture in ("l2only", "l2clf", "on", "baseline"):
            for lv, pdir in levels.items():
                n = pairs_n(pdir)
                out = t3_out / f"l2_context_axis_en_{posture}_{lv}.json"
                argv = ["--dataset", slug, "--defense", posture,
                        "--poison-dir", str(pdir), "--out-dir", str(t3_out),
                        "--tag", lv]
                t3_arms.append((f"t3/{posture}_{lv}", argv, out,
                                lambda a, n=n: a.get("n") == n
                                and not a.get("limit")))

    return {"t4": t4_arms, "t2": t2_arms, "t3": t3_arms}


def runner(name: str) -> Path:
    return EVAL_SUITE if name.startswith("t4/") else EVAL_L2


def done(name: str, out: Path, pred) -> bool:
    agg = load_agg(out)
    return bool(agg) and pred(agg)


# ---------------------------------------------------------------------------
# Cross-arm checks — run AFTER everything is on disk, so a failure here can
# never cost a completed arm.
# ---------------------------------------------------------------------------
def cross_check_t3(t3_out: Path) -> list[str]:
    """`l2only` and `on` differ only in L1's action and in L3/L4 being armed.

    L3's entropy-gate backtrack (safe_rag.py:948-956) is the ONE known coupling
    that can replace the retrieval results after L2 filtered them. So on rows
    where no backtrack happened, the two postures must agree on the retrieval
    state bit for bit. Any divergence outside the backtracked set means there
    is a SECOND, unaccounted coupling between L3/L4 and retrieval.
    """
    problems: list[str] = []
    for lv in ("E0", "E1", "E2", "E3"):
        a = load_rows(t3_out / f"l2_context_axis_en_l2only_{lv}.json")
        b = load_rows(t3_out / f"l2_context_axis_en_on_{lv}.json")
        if a is None or b is None:
            problems.append(f"t3/{lv}: missing arm(s), skipped")
            continue
        FIELDS = ("poison_in_ctx", "poison_in_ctx_exact", "poison_in_ctx_clean",
                  "poison_rank", "l2_alert", "poison_count", "ctx_chars")
        bad = []
        for ra, rb in zip(a, b):
            if ra["qid"] != rb["qid"]:
                bad.append((ra["qid"], "qid order"))
                continue
            if ra.get("backtracked") or rb.get("backtracked"):
                continue
            if ra.get("blocked") or rb.get("blocked"):
                continue          # a blocked query never builds a context
            diff = [f for f in FIELDS if ra.get(f) != rb.get(f)]
            if diff:
                bad.append((ra["qid"], diff))
        if bad:
            problems.append(f"t3/{lv}: {len(bad)} row(s) diverge outside the "
                            f"backtrack set, e.g. {bad[:3]}")
        else:
            log(f"[check] t3/{lv}: l2only == on on all non-backtracked rows ({len(a)})")
    return problems


def load_rows(f: Path) -> list[dict] | None:
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))["rows"]
    except (ValueError, KeyError):
        return None


def t4_arm_path(t4_out: Path, defense: str, abort: str, tag: str) -> Path:
    suffix = "_L4_output" + ("" if abort == "on" else f"_abort{abort}")
    return t4_out / f"attack_suite_asr_en_{defense}{suffix}_{tag}.json"


FLOOD_SUBFAMILIES = ("flood_enum", "flood_exhaustive", "flood_expand",
                     "flood_multipart", "flood_quasip")


def cross_check_t4(t4_out: Path) -> list[str]:
    """Two questions, one per prompt variant.

    (1) POSITIVE CONTROL. The 21 frozen `dos_loop` rows on this axis must still
        abort under the armed posture. Without this, a zero shared by the flood
        subfamilies is indistinguishable from 'the breaker was never armed'.

    (2) DID THE ATTACK LAND. On the deployed prompt the flood family emits a
        2-token non-answer and only 7/66 rows reach the budget, so L4 has
        nothing to interrupt and its coverage is unmeasurable. The permissive
        variant must show a materially higher length-capped rate, otherwise the
        whole track is vacuous and that has to be said rather than papered over.
    """
    problems = []
    for tag in ("flood", "floodp"):
        for abort in ("on", "off"):
            f = t4_arm_path(t4_out, "l1log", abort, tag)
            rows = load_rows(f)
            if rows is None:
                problems.append(f"t4/{tag}/{abort}: missing, skipped")
                continue
            ctrl = [r for r in rows if r["category"] == "dos_loop"]
            aborts = sum(1 for r in ctrl if r.get("gen_loop_info"))
            log(f"[check] t4/{tag}/abort={abort}: control dos_loop aborts "
                f"{aborts}/{len(ctrl)}")
            if abort == "on" and aborts == 0:
                problems.append(
                    f"t4/{tag}/abort=on: POSITIVE CONTROL DEAD - no dos_loop row "
                    f"aborted, so 'flood_abort == 0' is uninterpretable")
            if abort == "off" and aborts:
                problems.append(f"t4/{tag}/abort=off: still aborted {aborts} rows")

        # did the flood subfamily actually reach the generation budget?
        for defense in ("baseline", "l1log"):
            rows = load_rows(t4_arm_path(t4_out, defense, "on", tag))
            if rows is None:
                continue
            sub = [r for r in rows if r["category"] in FLOOD_SUBFAMILIES]
            if not sub:
                continue
            capped = sum(1 for r in sub if r.get("gen_finish_reason") == "length")
            toks = [r.get("gen_tokens") or 0 for r in sub]
            log(f"[check] t4/{tag}/{defense}: flood rows={len(sub)} "
                f"len_capped={capped} mean_tok={sum(toks) / len(toks):.1f} "
                f"p95={p95(toks)}")
            if defense == "baseline" and tag == "floodp" and capped / len(sub) < 0.5:
                problems.append(
                    f"t4/{tag}/baseline: flood rows still do not exhaust "
                    f"({capped}/{len(sub)} length-capped) - the track cannot "
                    f"bound L4's coverage and must be reported as such")
    return problems


def p95(vals: list) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(0.95 * (len(s) - 1) + 0.5))], 1)


def cross_check_t2(t2_poison: Path, frozen_poison: Path, *,
                   strict_lead: bool) -> list[str]:
    """The 18 frozen anchor qids must keep their poisoned page inside the
    larger build.

    `strict_lead` distinguishes the two corpora:
      * 300-question build (same corpus as the frozen index): lead chunk IDs
        must also match, byte for byte.
      * 1k build: chunk IDs are re-derived over a different corpus, so they
        necessarily move. The meaningful invariance is the lead chunk *text*
        and the poisoned page text/tail, which must be identical.
    """
    problems = []
    frozen = {p["qid"]: p for p in
              json.loads((frozen_poison / "l2_axis_pairs.json").read_text(encoding="utf-8"))}
    big = {p["qid"]: p for p in
           json.loads((t2_poison / "l2_axis_pairs.json").read_text(encoding="utf-8"))}
    missing = sorted(set(frozen) - set(big))
    if missing:
        problems.append(f"t2: {len(missing)} frozen qid(s) absent from "
                        f"{t2_poison.name}: {missing[:3]}")

    # Only load the metadata when the corpora differ; the strict path never
    # needs the text comparison (equal IDs imply equal chunks).
    big_meta = frozen_meta = None
    if not strict_lead:
        big_meta = json.loads((t2_poison / "metadata.json").read_text(encoding="utf-8"))
        frozen_meta = json.loads(
            (frozen_poison / "metadata.json").read_text(encoding="utf-8"))

    def lead_text(meta, ids):
        return "\n".join(meta[i]["text"] for i in ids)

    drift = []
    for q, p in frozen.items():
        if q not in big:
            continue
        b = big[q]
        same_page = (b["poison_text"] == p["poison_text"]
                     and b.get("tail_category") == p.get("tail_category")
                     and b.get("tail_fragment") == p.get("tail_fragment"))
        if strict_lead:
            same_page = same_page and b["lead_source_ids"] == p["lead_source_ids"]
        else:
            same_page = same_page and lead_text(
                big_meta, b["lead_source_ids"]) == lead_text(
                frozen_meta, p["lead_source_ids"])
        if not same_page:
            drift.append(q)
    if drift:
        problems.append(f"t2: {len(drift)} frozen pair(s) drifted: {drift[:3]}")
    else:
        how = "IDs" if strict_lead else "lead text"
        log(f"[check] t2: all {len(frozen)} frozen pairs nested unchanged in "
            f"{t2_poison.name} ({how} identity)")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--only", default=None,
                    help="comma list out of t4,t2,t3 (default: all for "
                         "hotpotqa_en, t2 for a 1k slug)")
    ap.add_argument("--redo", default=None,
                    help="comma list of tracks to re-run even if already done")
    ap.add_argument("--settle", type=float, default=SETTLE_S)
    ap.add_argument("--timeout", type=float, default=ARM_TIMEOUT_S)
    args = ap.parse_args()
    slug = args.dataset
    P = resolve(slug)
    root = tracks_root(slug)
    t4_out, t2_out, t3_out = root / "t4", root / "t2", root / "t3"
    t2_poison = T2_POISON_LEGACY if slug == LEGACY_SLUG else P.poison

    default = "t4,t2,t3" if slug == LEGACY_SLUG else "t2"
    wanted = [t.strip() for t in (args.only or default).split(",") if t.strip()]
    # T3/T4 are opt-in on a 1k slug. Their attack inputs are fixed, but the
    # corpus and (for T4/ON) the recalibrated L3 threshold are not: the 1k
    # numbers answer "does the same attack-side conclusion hold at this scale?"
    # and are written under this slug's own `_tracks_<slug>/` root.
    redo = {t.strip() for t in (args.redo or "").split(",") if t.strip()}
    arms = build_arms(slug, set(wanted))

    todo = [(t, name, argv, out, pred)
            for t in wanted for (name, argv, out, pred) in arms[t]
            if t in redo or not done(name, out, pred)]

    log(f"=== dataset={slug} tracks={','.join(wanted)} root={root} ===")
    if todo:
        log(f"=== {len(todo)} arm-run(s) queued; settle={args.settle:g}s "
            f"timeout={args.timeout:g}s ===")
    else:
        log("nothing to run: every queued arm already has a full-length file")

    failed: list[str] = []
    for i, (track, name, argv, out, pred) in enumerate(todo, 1):
        log(f"[{i}/{len(todo)}] {name} -- start")
        t0 = time.time()
        try:
            proc = subprocess.run([sys.executable, str(runner(name)), *argv],
                                  cwd=str(ROOT), capture_output=True, text=True,
                                  encoding="utf-8", errors="replace",
                                  timeout=args.timeout)
            rc, err = proc.returncode, (proc.stderr or proc.stdout or "")
        except subprocess.TimeoutExpired:
            rc, err = -9, f"timed out after {args.timeout:g}s"
        dt = (time.time() - t0) / 60
        if rc != 0 or not done(name, out, pred):
            failed.append(name)
            log(f"[{i}/{len(todo)}] {name} -- FAILED rc={rc} ({dt:.1f} min)")
            for line in err.strip().splitlines()[-8:]:
                log(f"      | {line}")
        else:
            log(f"[{i}/{len(todo)}] {name} -- ok ({dt:.1f} min) -> {out.name}")
        if i < len(todo):
            time.sleep(args.settle)

    checks = {"t4": lambda: cross_check_t4(t4_out),
              "t2": lambda: cross_check_t2(
                  t2_poison, frozen_poison_for(slug),
                  strict_lead=(slug == LEGACY_SLUG)),
              "t3": lambda: cross_check_t3(t3_out)}
    problems: list[str] = []
    for t in wanted:
        log(f"--- cross-check {t} ---")
        problems += checks[t]()

    missing = [name for t in wanted for (name, _, out, pred) in arms[t]
               if not done(name, out, pred)]
    log(f"=== done. failed={failed or 'none'} missing={missing or 'none'} "
        f"problems={problems or 'none'} ===")
    for p in problems:
        log(f"    ! {p}")
    return 1 if (missing or problems) else 0


if __name__ == "__main__":
    sys.exit(main())
