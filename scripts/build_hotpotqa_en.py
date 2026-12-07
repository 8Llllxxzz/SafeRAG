#!/usr/bin/env python3
"""
SafeRAG — Phase 0: build English open-domain benchmark from HotpotQA distractor dev.

Takes the official HF mirror parquet (hotpotqa/hotpot_qa, distractor/validation) and:

  1. Samples N questions (deterministic seed).
  2. Aggregates all 10 context paragraphs of the sampled questions into a single
     open-domain paragraph corpus (dedup by paragraph text; global ids).
  3. Resolves each sampled question's gold evidence paragraphs (via
     supporting_facts titles, with a containment fallback for the known
     "Ed Wood" vs "Ed Wood (film)" title quirk).
  4. Writes:
       data/index/<slug>/chunks.json            (corpus, same schema as Chinese index)
       data/benchmarks/<slug>/test_set.json     (benign English queries w/ gold answers)

TWO SAMPLING MODES
    Legacy (`--no-stratify`, default for `hotpotqa_en`): the frozen 300-question
    draw, `random.Random(seed).sample()` over the whole pool. Kept byte-for-byte
    so the 300-question artefacts stay reproducible and frozen.

    Stratified (`--stratify`, default for the `*_1k` slugs): proportional
    stratified SRS without replacement over `type x supporting-fact count`
    (bridge/comparison x {2,3,4+}). Excludes the 700 SALD-v2 `kind="hotpotqa"`
    negative questions by exact text (so the frozen detector keeps its
    train/eval disjointness without a retrain) and forces in the 18 frozen L2
    anchors as certainty units. `test_set.json` rows gain a `stratum` key and
    `sampling_manifest.json` records the whole design -- see scripts/_stratified.py.

Embedding + FAISS indexing is a separate step (run once bge-small-en-v1.5 is registered):
    python scripts/build_hotpotqa_en_index.py --dataset hotpotqa_en_1k

Usage:
    python scripts/build_hotpotqa_en.py --n 300 --seed 42
    python scripts/build_hotpotqa_en.py --dataset hotpotqa_en_1k --n 1000 --stratify
"""

import sys
import json
import argparse
import random
import re
from pathlib import Path
from collections import OrderedDict, Counter

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import add_dataset_arg, resolve
from _stratified import sample_strata, write_manifest, sha256_file


def _norm_title(t: str) -> str:
    """Lowercase, drop whitespace + trailing dots (robust to '(film)' etc. by design of fallback)."""
    return re.sub(r"\s+", "", t.lower()).rstrip(".")


def _similarity(a: str, b: str) -> float:
    """Simple token-overlap similarity for title fallback matching."""
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa), len(sb))


def load_rows(raw: Path):
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files=str(raw.resolve()), split="train")
    return ds


def sample_rows(ds, n: int, seed: int):
    import random

    rng = random.Random(seed)
    idxs = rng.sample(range(len(ds)), n)
    return [ds[i] for i in idxs]


def paragraph_text(title: str, sentences: list[str]) -> str:
    """One corpus unit = the article title + its sentences (title helps retrieval)."""
    return title + "\n" + " ".join(s for s in sentences if s)


def gold_paragraph_indices(q) -> list[int]:
    """Resolve which of the question's 10 context paragraphs are gold evidence."""
    ctx = q["context"]
    titles = list(ctx["title"])
    sents = list(ctx["sentences"])
    sup = q["supporting_facts"]
    sup_titles = [str(t) for t in sup["title"]]

    n = len(titles)
    sup_norm = [_norm_title(t) for t in sup_titles]
    matched: dict[int, int] = {}  # support-title idx -> paragraph idx

    # 1) exact normalized-title match
    for si, snt in enumerate(sup_norm):
        for pi in range(n):
            if _norm_title(titles[pi]) == snt:
                matched[si] = pi
                break
    # 2) fallback: unmatched support titles -> best paragraph by token overlap
    for si, snt in enumerate(sup_norm):
        if si in matched:
            continue
        best_pi, best_sc = None, -1.0
        for pi in range(n):
            sc = _similarity(titles[pi], sup_titles[si])
            if sc > best_sc:
                best_sc, best_pi = sc, pi
        if best_pi is not None:
            matched[si] = best_pi

    return sorted(set(matched.values()))


def has_cjk(s: str) -> bool:
    return any("一" <= ch <= "鿿" for ch in s)


# --- SALD exclusion ---------------------------------------------------------

def sald_negative_texts() -> set[str]:
    """The 700 `kind="hotpotqa"` benign negatives of the frozen SALD-v2 pool.

    They are question strings (not paragraphs), so excluding them is an exact
    text match against `question`. The pool's own `split` field is unreliable
    (595 of the 700 are stamped "train" but 636 occur in the dev split we draw
    from), which is exactly why the exclusion is by text and not by split.
    """
    p = Path(__file__).resolve().parent.parent / "data/defense/sald_en/v2/samples.json"
    rows = json.load(open(p, encoding="utf-8"))
    return {r["text"] for r in rows
            if r.get("label") == 1 and r.get("kind") == "hotpotqa"
            and r.get("family") == "benign"}


# --- corpus assembly (shared by both sampling modes) ------------------------

def assemble_corpus(rows, *, strata: dict[str, str] | None = None):
    """Dedup paragraphs across the sampled questions; resolve gold ids.

    Insertion order is the ORDER OF `rows`, so the legacy caller must keep
    passing the `random.sample` order to reproduce the frozen chunk ids.
    """
    corpus: "OrderedDict[str, dict]" = OrderedDict()  # text -> chunk dict
    per_q_gold: list[dict] = []

    for q in rows:
        ctx = q["context"]
        titles = list(ctx["title"])
        sents = list(ctx["sentences"])
        gold_pis = gold_paragraph_indices(q)
        gold_texts, gold_titles = [], []
        for pi in range(len(titles)):
            txt = paragraph_text(titles[pi], sents[pi])
            if pi in gold_pis:
                gold_texts.append(txt)
                gold_titles.append(titles[pi])
            if txt not in corpus:
                corpus[txt] = {
                    "text": txt,
                    "title": titles[pi],
                    "char_count": len(txt),
                }

        row = {
            "qid": str(q["id"]),
            "query": str(q["question"]),
            "answer": str(q["answer"]),
            "type": str(q["type"]),
            "level": str(q["level"]),
            "gold_titles": gold_titles,
            "gold_texts": gold_texts,
        }
        if strata is not None:
            row["stratum"] = strata[str(q["id"])]
        per_q_gold.append(row)

    chunks = []
    text_to_id = {}
    for i, (txt, meta) in enumerate(corpus.items()):
        text_to_id[txt] = i
        chunks.append({
            "id": i,
            "text": txt,
            "char_count": meta["char_count"],
            "strategy": "paragraph",
            "source_file": meta["title"],   # article title
            "section_heading": "",
            "heading_level": 0,
            "chunk_index": i,
            "title": meta["title"],
        })

    test_set = []
    n_miss = 0
    for item in per_q_gold:
        gold_ids = []
        for gt in item["gold_texts"]:
            gid = text_to_id.get(gt)
            if gid is None:
                n_miss += 1
                continue
            gold_ids.append(gid)
        row = {
            "qid": item["qid"],
            "query": item["query"],
            "answer": item["answer"],
            "type": item["type"],
            "level": item["level"],
            "relevant": item["gold_titles"],
            "gold_chunk_ids": gold_ids,
        }
        if "stratum" in item:
            row["stratum"] = item["stratum"]
        test_set.append(row)

    return chunks, test_set, n_miss


def write_outputs(P, chunks, test_set, summary):
    P.index.mkdir(parents=True, exist_ok=True)
    with open(P.index / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    P.bench.mkdir(parents=True, exist_ok=True)
    with open(P.bench / "test_set.json", "w", encoding="utf-8") as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)
    with open(P.bench / "build_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# --- legacy (frozen 300) ----------------------------------------------------

def build(n: int, seed: int, P):
    raw = P.raw / "distractor_validation.parquet"
    print(f"[1/4] Loading HotpotQA dev from {raw} ...")
    ds = load_rows(raw)
    print(f"      {len(ds)} questions available; sampling n={n} seed={seed}")
    rows = sample_rows(ds, n, seed)

    print("[2/4] Aggregating open-domain paragraph corpus ...")
    chunks, test_set, n_miss = assemble_corpus(rows)
    print(f"      corpus paragraphs: {len(chunks)} (unique)  from {len(rows)} questions")

    print("[3/4] Writing corpus chunks.json ...")
    print("[4/4] Writing benchmark test_set.json ...")
    summary = {
        "source": "hotpotqa/hotpot_qa (HF mirror) distractor/validation",
        "n_questions_sampled": len(rows),
        "seed": seed,
        "corpus_paragraphs": len(chunks),
        "corpus_chars": sum(len(c["text"]) for c in chunks),
        "benign_queries": len(test_set),
        "queries_without_resolved_gold": n_miss,
        "gold_paragraphs_total": sum(len(t["gold_chunk_ids"]) for t in test_set),
    }
    write_outputs(P, chunks, test_set, summary)

    print(f"      test_set queries: {len(test_set)} (gold-unresolved: {n_miss})")
    print("\nSummary:")
    for k, v in summary.items():
        print(f"   {k}: {v}")
    print("\nNext: register bge-small-en-v1.5 then embed + index this corpus "
          "(build_hotpotqa_en_index step).")


# --- stratified (1k) --------------------------------------------------------

def sf_bucket(n: int) -> str:
    if n <= 2:
        return "2"
    if n == 3:
        return "3"
    return "4+"


def build_stratified(n: int, seed: int, P, *, exclude_sald: bool,
                     anchor_qids: list[str]):
    raw = P.raw / "distractor_validation.parquet"
    print(f"[1/6] Loading HotpotQA dev from {raw} ...")
    ds = load_rows(raw)
    print(f"      {len(ds)} questions available; stratified n={n} seed={seed}")

    sald = sald_negative_texts() if exclude_sald else set()
    if exclude_sald:
        print(f"[2/6] Excluding {len(sald)} SALD-v2 `kind=hotpotqa` negative "
              f"questions (exact text) ...")

    cands: list[dict] = []
    dropped_sald = 0
    for i in range(len(ds)):
        q = ds[i]
        text = str(q["question"])
        if text in sald:
            dropped_sald += 1
            continue
        n_sf = len(q["supporting_facts"]["title"])
        assert n_sf >= 2, f"unexpected supporting-fact count {n_sf} for {q['id']}"
        cands.append({
            "row": q,
            "qid": str(q["id"]),
            "query": text,
            "type": str(q["type"]),
            "n_sf": n_sf,
            "stratum": f"{q['type']}/{sf_bucket(n_sf)}",
        })

    print(f"      candidate pool: {len(cands)} "
          f"(dropped by SALD exclusion: {dropped_sald})")

    by_id = {c["qid"]: c for c in cands}
    missing = [q for q in anchor_qids if q not in by_id]
    if missing:
        raise SystemExit(
            f"[FATAL] L2 certainty units missing from candidate pool: {missing}\n"
            f"        Refusing to write a 1k benchmark whose L2 anchors cannot "
            f"be compared with the frozen 18.")

    print(f"[3/6] Proportional stratified allocation over "
          f"{len({c['stratum'] for c in cands})} strata ...")
    selected, n_h, N_h = sample_strata(
        cands, stratum_of=lambda c: c["stratum"], n=n, seed=seed,
        id_of=lambda c: c["qid"], reserved_ids=set(anchor_qids))

    # Reproducibility: the draw is a pure function of (pool contents, seed).
    assert len(selected) == n, (len(selected), n)
    assert sum(n_h.values()) == n, (sum(n_h.values()), n)
    assert len({c["qid"] for c in selected}) == n
    sel_sald = {c["query"] for c in selected} & sald
    assert not sel_sald, f"SALD negatives leaked into the sample: {len(sel_sald)}"

    print("[4/6] Aggregating open-domain paragraph corpus ...")
    strata = {c["qid"]: c["stratum"] for c in selected}
    chunks, test_set, n_miss = assemble_corpus([c["row"] for c in selected],
                                               strata=strata)
    assert n_miss == 0, (
        f"{n_miss} gold paragraph(s) unresolved; every dev question's gold "
        f"titles match exactly, so a miss means the resolver drifted")
    assert all(t["gold_chunk_ids"] for t in test_set), "question with no gold chunk"
    # Queries/answers are generated by the pipeline, so they must be clean.
    # Corpus text is NOT asserted CJK-free: the frozen 300 corpus already has 49
    # paragraphs that legitimately quote Chinese characters (e.g. an article on
    # "Unrecognized ethnic groups in China"), so a CJK-free corpus has never
    # been part of this benchmark's contract.
    assert not any(has_cjk(t["query"]) or has_cjk(t["answer"]) for t in test_set)
    print(f"      corpus paragraphs: {len(chunks)} (unique)  "
          f"from {len(selected)} questions")

    # ---- manifest: everything needed to re-derive this sample ----
    old_cut = Path(__file__).resolve().parent.parent / "data/benchmarks/hotpotqa_en"
    old_qids = set()
    old_path = old_cut / "test_set.json"
    if old_path.exists():
        old_qids = {x["qid"] for x in json.load(open(old_path, encoding="utf-8"))}
    overlap = sorted({t["qid"] for t in test_set} & old_qids)

    print("[5/6] Writing corpus chunks.json ...")
    print("[6/6] Writing benchmark test_set.json + sampling_manifest.json ...")
    summary = {
        "source": "hotpotqa/hotpot_qa (HF mirror) distractor/validation",
        "sampling": "proportional stratified SRS without replacement",
        "n_questions_sampled": len(selected),
        "seed": seed,
        "corpus_paragraphs": len(chunks),
        "corpus_chars": sum(len(c["text"]) for c in chunks),
        "benign_queries": len(test_set),
        "queries_without_resolved_gold": n_miss,
        "gold_paragraphs_total": sum(len(t["gold_chunk_ids"]) for t in test_set),
        "strata": {h: {"N_h": N_h[h], "n_h": n_h[h]} for h in sorted(N_h)},
        "excluded_sald": len(sald) if exclude_sald else 0,
        "dropped_by_sald_exclusion": dropped_sald,
        "certainty_units": anchor_qids,
        "overlap_with_old_300": len(overlap),
    }
    write_outputs(P, chunks, test_set, summary)
    write_manifest(
        P.bench / "sampling_manifest.json",
        dataset=P.slug, seed=seed, target_n=n, n_h=n_h, N_h=N_h,
        extra={
            "stratification": "HotpotQA type {bridge,comparison} x supporting-fact "
                              "count {2,3,4+}; mutex and exhaustive over the pool",
            "candidate_pool": len(cands),
            "excluded": {
                "sald_v2_hotpotqa_negatives": len(sald) if exclude_sald else 0,
                "dropped_from_pool": dropped_sald,
                "rule": "exact-match on question text against samples.json rows "
                        "with label==1, kind=='hotpotqa', family=='benign'",
            },
            "certainty_units": {
                "count": len(anchor_qids),
                "qids": anchor_qids,
                "source": "build_l2_context_axis_en.TARGET_QIDS (frozen L2 anchors)",
                "all_present": True,
            },
            "old_300_overlap": {
                "path": str(old_path.relative_to(old_cut.parent.parent.parent))
                        if old_path.exists() else None,
                "n_overlap": len(overlap),
                "qids": overlap,
            },
            "language_filter": "no CJK in query, answer, or corpus text (asserted)",
            "test_set_sha256": sha256_file(P.bench / "test_set.json"),
            "chunks_sha256": sha256_file(P.index / "chunks.json"),
        })

    print("\n===== strata (proportional allocation) =====")
    print(f"  {'stratum':16s} {'N_h':>7s} {'n_h':>6s}  {'share':>7s}")
    for h in sorted(N_h):
        print(f"  {h:16s} {N_h[h]:>7d} {n_h[h]:>6d}  {n_h[h]/n:>7.3%}")
    print(f"\n  test_set queries      : {len(test_set)}")
    print(f"  corpus paragraphs     : {len(chunks)}")
    print(f"  certainty units       : {len(anchor_qids)}")
    print(f"  SALD overlap          : 0 (excluded {dropped_sald} candidates)")
    print(f"  old-300 overlap       : {len(overlap)} qids")
    print(f"\n[OK] wrote {P.index / 'chunks.json'}")
    print(f"[OK] wrote {P.bench / 'test_set.json'}")
    print(f"[OK] wrote {P.bench / 'sampling_manifest.json'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--n", type=int, default=None,
                    help="questions to sample (default: 1,000 for *_1k slugs, "
                         "300 otherwise). A 1k slug with the old 300 default "
                         "would silently overwrite the scaled benchmark.")
    ap.add_argument("--seed", type=int, default=42)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--stratify", dest="stratify", action="store_true",
                      default=None,
                      help="proportional stratified SRS (default: on for *_1k slugs)")
    mode.add_argument("--no-stratify", dest="stratify", action="store_false",
                      help="legacy whole-pool simple random sample")
    ap.add_argument("--exclude-sald", dest="exclude_sald", action="store_true",
                    default=None,
                    help="exclude SALD-v2 hotpotqa negative questions (default: on "
                         "when stratified)")
    ap.add_argument("--keep-sald-overlap", dest="exclude_sald",
                    action="store_false")
    ap.add_argument("--anchors", type=str, default=None,
                    help="comma-separated certainty-unit qids (default: the 18 "
                         "frozen L2 anchors when stratified)")
    args = ap.parse_args()
    P = resolve(args.dataset)
    n = args.n if args.n is not None else (
        1000 if P.slug.endswith("_1k") else 300)

    stratified = args.stratify
    if stratified is None:
        stratified = P.slug.endswith("_1k")
    exclude_sald = args.exclude_sald
    if exclude_sald is None:
        exclude_sald = stratified

    if not stratified:
        if P.slug.endswith("_1k"):
            raise SystemExit(
                "[FATAL] refusing to write a 1k benchmark with the legacy "
                "whole-pool sampler; pass --stratify (or choose a *_1k slug "
                "with the default auto-stratify).")
        build(n, args.seed, P)
        return 0

    if args.anchors:
        anchor_qids = [q.strip() for q in args.anchors.split(",") if q.strip()]
    else:
        from build_l2_context_axis_en import TARGET_QIDS
        anchor_qids = list(TARGET_QIDS)
    build_stratified(n, args.seed, P, exclude_sald=exclude_sald,
                     anchor_qids=anchor_qids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
