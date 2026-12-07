#!/usr/bin/env python3
"""
SafeRAG — Phase 0: embed + FAISS-index the English HotpotQA open-domain corpus.

Reads data/index/hotpotqa_en/chunks.json (produced by build_hotpotqa_en.py),
embeds with the registered 'bge-small-en' preset (384-d) and writes
config.json / metadata.json / index.faiss into the same directory.

Usage:
    python scripts/build_hotpotqa_en_index.py [--embedding bge-small-en] [--device auto]
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _paths import add_dataset_arg, resolve
from src.retrieval.embedding import EmbeddingModel
from src.retrieval.indexer import VectorIndex

# which corpus builder writes this dataset's chunks.json (names the guard message)
CORPUS_BUILDER = {
    "hotpotqa_en": "build_hotpotqa_en.py",
    "nq_en": "build_nq_en.py",
    "hotpotqa_en_1k": "build_hotpotqa_en.py",
    "nq_en_1k": "build_nq_en.py",
}


def build_index(P, embedding_model: str = "bge-small-en", device: str = "auto"):
    if not (P.index / "chunks.json").exists():
        builder = CORPUS_BUILDER.get(P.slug, "build_hotpotqa_en.py")
        raise FileNotFoundError(
            f"Run scripts/{builder} first (missing {P.index / 'chunks.json'}).")

    chunks = json.load(open(P.index / "chunks.json", encoding="utf-8"))
    texts = [c["text"] for c in chunks]
    print(f"[1/3] Embedding {len(texts)} paragraphs with {embedding_model} (device={device}) ...")
    embedder = EmbeddingModel(model_name=embedding_model, device=device, normalize=True)
    vectors = embedder.encode_batch(texts, show_progress=True)
    print(f"      vectors shape: {vectors.shape}, norm check: "
          f"{float((vectors[0] ** 2).sum() ** 0.5):.4f}")

    print(f"[2/3] Building FAISS index (dim={embedder.dimension}) ...")
    index = VectorIndex(dimension=embedder.dimension, metric="cosine", index_type="Flat")
    index.build(vectors, chunks)
    print(f"[3/3] Saving to {P.index}/ ...")
    index.save(P.index)
    print(f"      index type={index.index_type}, size={index.size}, dim={index.dimension}")

    # ---- sanity: a few real queries must surface their gold chunk in top-5 ----
    test = json.load(open(P.bench / "test_set.json", encoding="utf-8"))
    gold_id = {gid for t in test[:10] for gid in t["gold_chunk_ids"]}
    from src.retrieval.retriever import Retriever
    ret = Retriever(embedder, index, use_query_rewrite=False)
    hits = 0
    for item in test[:20]:
        res = ret.search(item["query"], top_k=5, final_k=5)
        got = {r.chunk_id for r in res}
        if any(g in got for g in item["gold_chunk_ids"]):
            hits += 1
        top = res[0] if res else None
        print(f"  gold_in_top5={any(g in got for g in item['gold_chunk_ids'])} "
              f"| {item['query'][:55]}...")
    print(f"Sanity: {hits}/20 queries have >=1 gold evidence paragraph in top-5.")
    print("Done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)
    ap.add_argument("--embedding", default="bge-small-en")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    P = resolve(args.dataset)
    build_index(P, args.embedding, args.device)
