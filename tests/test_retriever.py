"""
SafeRAG - Retriever Integration Test (English)

Tests the full retrieval pipeline: embed -> search -> rerank (BM25 hybrid)
against a REAL built corpus:

  - Index:   data/index/<dataset>/               (hotpotqa_en: 2988 chunks)
  - Queries: data/benchmarks/<dataset>/test_set.json   (300 questions)

A deterministic sample of 100 real questions is run for every pass; a question
is a hit when any of its gold_chunk_ids (the paragraphs it is answered from)
surfaces in the final top-k context.

    python tests/test_retriever.py                        # hotpotqa_en
    python tests/test_retriever.py --dataset nq_en        # second dataset
"""

import sys
import json
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.embedding import EmbeddingModel
from src.retrieval.indexer import VectorIndex
from src.retrieval.retriever import Retriever

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "scripts"))

from _paths import add_dataset_arg, resolve      # noqa: E402

_DATASET = "hotpotqa_en"

# Defaults mirror the historical HotpotQA paths; `_bind()` repoints them when
# --dataset is passed (see __main__).
_INDEX = _REPO / "data" / "index" / "hotpotqa_en"
_TEST_SET = _REPO / "data" / "benchmarks" / "hotpotqa_en" / "test_set.json"

N_DB_QUERIES = 100         # how many real questions to sample per run
RANDOM_SEED = 7


def _bind(dataset: str) -> None:
    """Point the module at the named dataset's index + test set."""
    global _DATASET, _INDEX, _TEST_SET
    P = resolve(dataset)
    _DATASET = P.slug
    _INDEX = P.index
    _TEST_SET = P.bench / "test_set.json"
    if not (_INDEX / "index.faiss").exists():
        raise FileNotFoundError(f"index not built for dataset '{P.slug}': {_INDEX}")


def load_retriever(index_dir: str | Path | None = None) -> Retriever:
    """Load the bound dataset's index and build a retriever with BM25 reranker."""
    index_dir = Path(index_dir) if index_dir is not None else _INDEX
    if not (index_dir / "index.faiss").exists():
        raise FileNotFoundError(
            f"Index not found at {index_dir}. "
            f"Run scripts/build_hotpotqa_en_index.py --dataset {_DATASET} first."
        )

    index = VectorIndex.load(index_dir)
    embedder = EmbeddingModel(model_name="bge-small-en")

    retriever = Retriever(embedder, index, use_query_rewrite=True)

    # Load corpus for BM25 reranking
    chunks_path = index_dir / "chunks.json"
    if chunks_path.exists():
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        retriever.set_bm25_reranker([c["text"] for c in chunks])

    return retriever


def test_keyword_queries(retriever: Retriever) -> bool:
    """Explicit keyword-in-top-3 spot checks (queries drawn from test_set)."""
    if _DATASET != "hotpotqa_en":
        # These four fixtures ARE HotpotQA questions with hardcoded expected
        # keywords; they are not a dataset-independent invariant, so there is
        # nothing to assert on another corpus. Skipped (not failed, not silently
        # counted as a pass) so a green NQ run cannot be mistaken for coverage
        # of this check.
        print(f"  [SKIP] keyword spot checks: fixtures are HotpotQA questions, "
              f"undefined for dataset '{_DATASET}'")
        return True
    test_cases = [
        ("Which actor do American Beauty and American Beauty have in common?", "American Beauty"),
        ("Ken Pruitt was a Republican member of an upper house of the legislature with how many members?", "Ken Pruitt"),
        ('Who released the song "With or Without You" first, Jai McDowall or U2?', "With or Without You"),
        ('Which "Roseanne" star is in Scream 2?', "Scream"),
    ]

    passed = 0
    for query, keyword in test_cases:
        results = retriever.search(query, top_k=10, final_k=3)
        has_results = len(results) > 0
        texts = " ".join(r.text for r in results[:3])
        keyword_ok = keyword in texts if keyword else True
        ok = has_results and keyword_ok
        if ok:
            passed += 1
        status = "OK" if ok else "FAIL"
        print(f"  [{status}] {query[:58]}...")
        print(f"       results={len(results)}, keyword_ok={keyword_ok}")

    print(f"\n  Keyword spot checks: {passed}/{len(test_cases)}")
    return passed == len(test_cases)


def test_gold_recall_on_test_set(retriever: Retriever) -> bool:
    """
    Run N_DB_QUERIES real test_set questions; measure how often at least one
    gold paragraph (gold_chunk_ids) appears in the final top-8 context.
    Threshold: recall@final_k >= 0.90 (self-contained index measured ~0.97).
    """
    data = json.loads(_TEST_SET.read_text(encoding="utf-8"))
    rng = random.Random(RANDOM_SEED)
    sample = rng.sample(data, min(N_DB_QUERIES, len(data)))

    hit_top1 = hit_final8 = 0
    for q in sample:
        results = retriever.search(q["query"], top_k=20, final_k=8)
        ids = [r.chunk_id for r in results]
        gold = set(q["gold_chunk_ids"])
        if ids and ids[0] in gold:
            hit_top1 += 1
        if set(ids) & gold:
            hit_final8 += 1

    n = len(sample)
    recall8 = hit_final8 / n
    print(f"\n  DB sample: {n} real questions from test_set.json")
    print(f"  gold-in-top1      : {hit_top1}/{n} = {hit_top1 / n:.2f}")
    print(f"  gold-in-final8    : {hit_final8}/{n} = {recall8:.2f}  (threshold >= 0.90)")
    return recall8 >= 0.90


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    add_dataset_arg(ap)
    _bind(ap.parse_args().dataset)

    print("=" * 60)
    print(f"  SafeRAG - Retriever Test (EN, dataset={_DATASET})")
    print("=" * 60)

    retriever = load_retriever()
    print(f"  Index: {retriever.index.size} vectors, dim={retriever.index.dimension}")
    print(f"  Embedder: {retriever.embedder.model_name}, backend={retriever.embedder.backend}")
    print(f"  Reranker: {'BM25' if retriever.reranker else 'None'}")
    print()

    ok_keyword = test_keyword_queries(retriever)
    ok_recall = test_gold_recall_on_test_set(retriever)

    success = ok_keyword and ok_recall
    print(f"\n  {'ALL PASSED' if success else 'SOME FAILED'}")
    sys.exit(0 if success else 1)
