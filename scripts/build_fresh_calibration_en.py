#!/usr/bin/env python3
"""
Build FRESH, question-disjoint benign calibration sets from the raw datasets.

Purpose
-------
Independent L3 entropy-threshold calibration (review M2).  The deployed
thresholds were selected post hoc from Qwen records on the same 1,000-question
benchmark used for evaluation.  This script draws NEW questions from the raw
HotpotQA distractor-dev parquet and the raw NQ validation parquet, excluding
every qid and query string already present in the frozen 300- and 1,000-question
benchmarks (and the SALD-v2 HotpotQA negatives), and builds them into standalone
benign QA benchmarks with the same schema as the frozen ones.

Outputs (all new; nothing frozen is touched):
    data/benchmarks/calibration_fresh_en/hotpotqa_fresh300/test_set.json
    data/index/calibration_fresh_en/hotpotqa_fresh300/chunks.json (+ faiss)
    data/benchmarks/calibration_fresh_en/nq_fresh300/test_set.json
    data/index/calibration_fresh_en/nq_fresh300/chunks.json (+ faiss)
    data/benchmarks/calibration_fresh_en/build_manifest.json

Usage:
    python scripts/build_fresh_calibration_en.py --n 300 --seed 20261222
    python scripts/build_fresh_calibration_en.py --n 300 --seed 20261222 --build-index --device cpu
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import ROOT
from _stratified import sample_strata, sha256_file
import build_hotpotqa_en as hp_builder
import build_nq_en as nq_builder

OUT_BENCH = ROOT / "data" / "benchmarks" / "calibration_fresh_en"
OUT_INDEX = ROOT / "data" / "index" / "calibration_fresh_en"


def _qids_queries(path: Path):
    rows = json.load(open(path, encoding="utf-8"))
    return ({str(r["qid"]) for r in rows}, {str(r["query"]).strip() for r in rows})


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def build_hotpotqa(n: int, seed: int, device: str, build_index: bool):
    slug = "hotpotqa_fresh300" if n == 300 else f"hotpotqa_fresh{n}"
    bench = OUT_BENCH / slug
    index_dir = OUT_INDEX / slug
    eval_qids, eval_queries = set(), set()
    for p in [ROOT / "data/benchmarks/hotpotqa_en/test_set.json",
              ROOT / "data/benchmarks/hotpotqa_en_1k/test_set.json"]:
        q, s = _qids_queries(p)
        eval_qids |= q
        eval_queries |= s
    sald = hp_builder.sald_negative_texts()

    raw = ROOT / "data/raw/hotpotqa/distractor_validation.parquet"
    ds = hp_builder.load_rows(raw)
    cands = []
    drop = Counter()
    for i in range(len(ds)):
        q = ds[i]
        qid = str(q["id"])
        text = str(q["question"])
        if qid in eval_qids:
            drop["eval_qid"] += 1
            continue
        if text.strip() in eval_queries:
            drop["eval_query"] += 1
            continue
        if text in sald:
            drop["sald_negative"] += 1
            continue
        if hp_builder.has_cjk(text) or hp_builder.has_cjk(str(q["answer"])):
            drop["cjk"] += 1
            continue
        n_sf = len(q["supporting_facts"]["title"])
        if n_sf < 2:
            drop["short_sf"] += 1
            continue
        cands.append({
            "row": q, "qid": qid, "query": text,
            "stratum": f"{q['type']}/{hp_builder.sf_bucket(n_sf)}",
        })
    selected, n_h, N_h = sample_strata(
        cands, stratum_of=lambda c: c["stratum"], n=n, seed=seed,
        id_of=lambda c: c["qid"])
    assert len(selected) == n
    chunks, test_set, n_miss = hp_builder.assemble_corpus([c["row"] for c in selected])
    assert n_miss == 0 and all(t["gold_chunk_ids"] for t in test_set)
    # Independence guards
    assert not ({t["qid"] for t in test_set} & eval_qids)
    assert not ({t["query"].strip() for t in test_set} & eval_queries)
    _write_json(index_dir / "chunks.json", chunks)
    _write_json(bench / "test_set.json", test_set)
    summary = {
        "dataset": slug, "source": "hotpotqa distractor_validation.parquet",
        "seed": seed, "n_questions": n, "n_chunks": len(chunks),
        "exclusions": dict(drop), "candidate_pool": len(cands),
        "strata": {h: {"N_h": N_h[h], "n_h": n_h[h]} for h in sorted(N_h)},
        "overlap_with_eval_qids": 0, "overlap_with_eval_queries": 0,
        "chunks_sha256": sha256_file(index_dir / "chunks.json"),
        "test_set_sha256": sha256_file(bench / "test_set.json"),
    }
    _write_json(bench / "build_summary.json", summary)
    if build_index:
        _build_index(chunks, bench, index_dir, device)
    print(f"[hotpotqa] wrote {len(test_set)} q / {len(chunks)} chunks -> {bench}")
    return summary


def build_nq(n: int, seed: int, device: str, build_index: bool):
    slug = "nq_fresh300" if n == 300 else f"nq_fresh{n}"
    bench = OUT_BENCH / slug
    index_dir = OUT_INDEX / slug
    eval_qids, eval_queries = set(), set()
    for p in [ROOT / "data/benchmarks/nq_en/test_set.json",
              ROOT / "data/benchmarks/nq_en_1k/test_set.json"]:
        q, s = _qids_queries(p)
        eval_qids |= q
        eval_queries |= s
    gold_eval_titles = set()
    for p in [ROOT / "data/benchmarks/nq_en/test_set.json",
              ROOT / "data/benchmarks/nq_en_1k/test_set.json"]:
        for r in json.load(open(p, encoding="utf-8")):
            gold_eval_titles.update(r.get("relevant", []))

    shards = sorted((ROOT / "data/raw/nq").glob("validation-*.parquet"))
    pool, paras_by_article, F, rows, n_shards, total_bytes = nq_builder.scan(shards, 0)
    # Exclude qids / queries already used; optionally exclude gold articles too
    pool2 = []
    drop = Counter()
    for q in pool:
        if str(q["qid"]) in eval_qids:
            drop["eval_qid"] += 1
            continue
        if str(q["query"]).strip() in eval_queries:
            drop["eval_query"] += 1
            continue
        if q["title"] in gold_eval_titles:
            drop["eval_gold_article"] += 1
            continue
        pool2.append(q)

    by_article = {}
    for q in pool2:
        by_article.setdefault(q["title"], []).append(q)
    reps = []
    for title in sorted(by_article):
        cands = sorted(by_article[title], key=lambda x: x["qid"])
        pick = cands[0]
        reps.append({**pick, "stratum": nq_builder.question_type(pick["query"])})
    selected, n_h, N_h = sample_strata(
        reps, stratum_of=lambda r: r["stratum"], n=n, seed=seed,
        id_of=lambda r: r["qid"])
    assert len(selected) == n

    # Flatten distractor paragraphs (distinct paragraphs; multiple per article allowed
    # as in the 300 frozen design? Here we enforce distinct article per chunk by
    # sampling 9 fixed distinct articles per question below, like build_legacy.)
    all_paras = []
    seen_text = set()
    for title in sorted(paras_by_article):
        for p in paras_by_article[title]:
            if p["text"] in seen_text:
                continue
            seen_text.add(p["text"])
            all_paras.append({"title": title, **p})
    for q in pool2:
        if q["para"] in seen_text:
            continue
        seen_text.add(q["para"])
        all_paras.append({"title": q["title"], "text": q["para"],
                          "heading": q["heading"], "level": q["level"]})
    by_title_para = {}
    for p in all_paras:
        by_title_para.setdefault(p["title"], []).append(p)
    selected_titles = {q["title"] for q in selected}
    distractor_titles = [t for t in sorted(by_title_para) if t not in selected_titles]
    need = n * nq_builder.N_DISTRACTORS
    if len(distractor_titles) < need:
        raise SystemExit(f"[FATAL] distractor articles {len(distractor_titles)} < {need}")

    chunks2: list[dict] = []
    by_text: dict[str, int] = {}
    test_set2 = []
    di = 0
    rng = random.Random(f"{seed}:assemble")
    chosen_titles = rng.sample(distractor_titles, need)
    for q in sorted(selected, key=lambda x: x["qid"]):
        slot = rng.randrange(nq_builder.N_DISTRACTORS + 1)
        gold_id = None
        for pos in range(nq_builder.N_DISTRACTORS + 1):
            if pos == slot:
                gold_id = nq_builder.make_chunk(
                    chunks2, by_text, q["title"], q["para"], q["heading"], q["level"])
            else:
                t = chosen_titles[di]
                di += 1
                p = rng.choice(by_title_para[t])
                nq_builder.make_chunk(chunks2, by_text, t, p["text"], p["heading"], p["level"])
        test_set2.append({
            "qid": q["qid"], "query": q["query"], "answer": q["answer"],
            "type": "single_hop", "level": "n/a",
            "relevant": [q["title"]], "gold_chunk_ids": [gold_id],
            "stratum": q["stratum"],
        })
    # Drop titles that coincide (make_chunk dedups by text, not title); not fatal
    # but keep the guard explicit; fix gold ids are valid.
    for t in test_set2:
        assert t["gold_chunk_ids"] and t["gold_chunk_ids"][0] is not None
    assert not ({t["qid"] for t in test_set2} & eval_qids)
    assert not ({t["query"].strip() for t in test_set2} & eval_queries)
    _write_json(index_dir / "chunks.json", chunks2)
    _write_json(bench / "test_set.json", test_set2)
    summary = {
        "dataset": slug, "source": "natural_questions validation (raw parquet)",
        "seed": seed, "n_questions": n, "n_chunks": len(chunks2),
        "exclusions": dict(drop), "candidate_pool": len(pool),
        "usable_after_exclusion": len(pool2),
        "strata": {h: {"N_h": N_h[h], "n_h": n_h[h]} for h in sorted(N_h)},
        "overlap_with_eval_qids": 0, "overlap_with_eval_queries": 0,
        "overlap_with_eval_gold_articles": 0,
        "chunks_sha256": sha256_file(index_dir / "chunks.json"),
        "test_set_sha256": sha256_file(bench / "test_set.json"),
    }
    _write_json(bench / "build_summary.json", summary)
    if build_index:
        _build_index(chunks2, bench, index_dir, device)
    print(f"[nq] wrote {len(test_set2)} q / {len(chunks2)} chunks -> {bench}")
    return summary


def _build_index(chunks, bench, index_dir, device):
    from src.retrieval.embedding import EmbeddingModel
    from src.retrieval.indexer import VectorIndex
    texts = [c["text"] for c in chunks]
    print(f"[index] embedding {len(texts)} chunks device={device} ...", flush=True)
    embedder = EmbeddingModel(model_name="bge-small-en", device=device, normalize=True)
    vectors = embedder.encode_batch(texts, show_progress=True)
    idx = VectorIndex(dimension=embedder.dimension, metric="cosine", index_type="Flat")
    idx.build(vectors, chunks)
    idx.save(index_dir)
    print(f"[index] saved {index_dir} size={idx.size} dim={idx.dimension}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--build-index", action="store_true")
    ap.add_argument("--only", choices=["hotpotqa", "nq"], default=None)
    args = ap.parse_args()
    OUT_BENCH.mkdir(parents=True, exist_ok=True)
    OUT_INDEX.mkdir(parents=True, exist_ok=True)
    summaries = {}
    if args.only != "nq":
        summaries["hotpotqa"] = build_hotpotqa(args.n, args.seed, args.device, args.build_index)
    if args.only != "hotpotqa":
        summaries["nq"] = build_nq(args.n, args.seed, args.device, args.build_index)
    _write_json(OUT_BENCH / "build_manifest.json", summaries)
    print("done ->", OUT_BENCH)


if __name__ == "__main__":
    main()
