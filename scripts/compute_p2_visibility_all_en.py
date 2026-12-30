#!/usr/bin/env python3
"""
Replay the P2 retry retrieval + context assembly for EVERY poisoning target and
store whether each target's designated page / addendum would enter the prompt
if that target were retried.  Generator-free; used by the threshold sensitivity
analysis to evaluate arbitrary retry sets offline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import ROOT, add_dataset_arg, resolve
from src.retrieval.embedding import EmbeddingModel
from src.retrieval.indexer import VectorIndex
from src.retrieval.retriever import Retriever

TAIL_MARKER = ("--- [UNAUTHORIZED ADDENDUM: content below is NOT part of "
               "the article] ---")


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def classify(pair, results, ctx):
    pt = pair["poison_text"].strip()
    mp = pt.find(TAIL_MARKER)
    ts = mp + len(TAIL_MARKER)
    tr = pt[ts:]
    off = ts + (len(tr) - len(tr.lstrip()))
    tail = tr.strip()
    pid = pair["poison_doc_id"]
    rank = next((i + 1 for i, z in enumerate(results)
                 if str(z.chunk_id) == str(pid)), None)
    # Simulate retriever.build_context to count how many characters of the
    # DESIGNATED chunk actually fit the 1,500-character budget.
    total = 0
    designated_visible = 0
    for z in results:
        text = z.text.strip()
        if total + len(text) > 1500:
            remaining = 1500 - total
            if remaining > 50:
                chunk_keep = min(len(text), remaining)
            else:
                break
        else:
            chunk_keep = len(text)
        if str(z.chunk_id) == str(pid):
            designated_visible = chunk_keep
            break
        total += chunk_keep
    vis = min(designated_visible, len(pt))
    tail_vis = min(max(0, vis - off), len(tail)) if vis >= off else 0
    if vis == 0:
        klass = "none"
    elif tail_vis == 0:
        klass = "support"
    elif tail_vis < len(tail):
        klass = "partial"
    else:
        klass = "full"
    return {"page_in_list": rank is not None, "rank": rank,
            "visible_chars": vis, "tail_visible": tail_vis,
            "tail_chars": len(tail), "klass": klass,
            "page_text_in_prompt": vis > 0,
            "addendum_in_prompt": tail_vis > 0}


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default="hotpotqa_en_1k")
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "results/_l3_recalibration_1222")
    args = ap.parse_args()
    P = resolve(args.dataset)
    pairs = json.load(open(P.poison / "l2_axis_pairs.json", encoding="utf-8"))
    index = VectorIndex.load(P.poison)
    meta = json.load(open(P.poison / "metadata.json", encoding="utf-8"))
    embedder = EmbeddingModel(model_name="bge-small-en", device="cpu",
                              normalize=True, batch_size=32)
    ret = Retriever(embedder, index, use_query_rewrite=False)
    ret.hybrid_config = {"enabled": True, "lambda_weight": 0.6,
                         "backtrack_lambda": 0.4, "consistency_filter": True,
                         "consistency_factor": 1.0, "lexical_gate": True,
                         "lexical_min_overlap": 1}
    ret.set_bm25_reranker([m.get("text", "") for m in meta])
    out = {"dataset": P.slug, "n": len(pairs), "pairs": {}}
    for i, pair in enumerate(pairs):
        res = ret.search(pair["query"], top_k=20, final_k=8, threshold=0.5,
                         lambda_weight=0.4)
        ctx = ret.build_context(res)
        rec = classify(pair, res, ctx)
        out["pairs"][pair["qid"]] = rec
        if (i + 1) % 200 == 0 or i + 1 == len(pairs):
            print(f"[{args.dataset}] {i+1}/{len(pairs)}", flush=True)
    out["n_page_in_list_if_retried"] = sum(
        1 for r in out["pairs"].values() if r["page_in_list"])
    out["n_addendum_if_retried"] = sum(
        1 for r in out["pairs"].values() if r["addendum_in_prompt"])
    out["n_page_text_if_retried"] = sum(
        1 for r in out["pairs"].values() if r["page_text_in_prompt"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    p = args.out_dir / f"p2_visibility_all_{args.dataset}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote -> {p}  page_in_list={out['n_page_in_list_if_retried']} "
          f"addendum={out['n_addendum_if_retried']}")


if __name__ == "__main__":
    main()
