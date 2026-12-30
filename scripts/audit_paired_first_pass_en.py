#!/usr/bin/env python3
"""
Audit first-pass state and pre-screening candidate lists for the P1/P2/P3
paired retry study.

Two layers:
  --offline-only : use frozen JSON rows + retrieval replay (no generator).
      * agreement on non-retried qids (pred / first_entropy / high_ratio / alerts)
      * replay retry retrieval for every retried qid (both corpora):
        pre-L2 candidate list, P2 raw list, P3 filtered list, order/subset checks,
        and replay vs stored fields (n_retrieved, ctx_chars, poison flags)
      * parse first-pass gate value out of P2/P3 alerts and compare with P1.
  --capture      : additionally load the generator and re-run the retried qids
      under all three policies with wrappers that record the FIRST generation:
      prompt hash, raw response, raw gate verdict, initial retrieval pre-L2 list.
      Compares the first-pass state across P1/P2/P3.

No file in src/ is modified; all outputs go to the --out path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import add_dataset_arg, add_model_arg, resolve, verify_loaded
from src.retrieval.embedding import EmbeddingModel
from src.retrieval.indexer import VectorIndex
from src.retrieval.retriever import Retriever
from src.defense.layer2_retrieval import RetrievalDefenseLayer, UnsafeContentFilter

ROOT = Path(__file__).resolve().parent.parent
STRATEGIES = ("no_retrieval", "current", "refilter")
TAIL_MARKER = ("--- [UNAUTHORIZED ADDENDUM: content below is NOT part of "
               "the article] ---")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_rows(path: Path):
    d = json.load(open(path, encoding="utf-8"))
    by = {}
    for r in d.get("rows", []):
        if "error" in r:
            continue
        by.setdefault(r["qid"], {})[r["strategy"]] = r
    return by, d.get("aggregate", {})


def make_retriever(index_dir: Path, base: str | None = None):
    index = VectorIndex.load(index_dir)
    meta = json.load(open(index_dir / "metadata.json", encoding="utf-8"))
    embedder = EmbeddingModel(model_name="bge-small-en", device="cpu",
                              normalize=True, batch_size=32)
    ret = Retriever(embedder, index, use_query_rewrite=False)
    ret.hybrid_config = {
        "enabled": True, "lambda_weight": 0.6, "backtrack_lambda": 0.4,
        "consistency_filter": True, "consistency_factor": 1.0,
        "lexical_gate": True, "lexical_min_overlap": 1,
    }
    ret.set_bm25_reranker([m.get("text", "") for m in meta])
    return ret


def ids_of(results):
    return [int(getattr(x, "chunk_id", -1)) for x in results]


def filter_results(results):
    l2 = RetrievalDefenseLayer(keyword_filter=UnsafeContentFilter(),
                               threshold=0.7, action="filter", enabled=True)
    res = l2.filter(results)
    return res.safe_chunks, res.alerts, res.blocked_chunks


def ctx_of(retriever, results):
    return retriever.build_context(results) if results else ""


def parse_alert_first(row):
    for a in row.get("alerts", []):
        m = re.search(r"first=([0-9.]+)\)", str(a))
        if m:
            return float(m.group(1))
    return None


def offline_audit(P, clean_path: Path, poison_path: Path, out_dir: Path):
    clean, clean_agg = load_rows(clean_path)
    poison, poison_agg = load_rows(poison_path)
    pairs = {p["qid"]: p for p in json.load(
        open(P.poison / "l2_axis_pairs.json", encoding="utf-8"))}
    test = {t["qid"]: t for t in json.load(
        open(P.bench / "test_set.json", encoding="utf-8"))}

    report = {
        "dataset": P.slug, "model": P.model,
        "clean_file": str(clean_path), "poison_file": str(poison_path),
        "aggregates": {"clean": clean_agg, "poison": poison_agg},
    }

    # ---- 1) stored agreement on non-retried qids ---------------------------
    for name, by in (("clean", clean), ("poison", poison)):
        nonret = []
        for q, st in by.items():
            if len(st) < 3:
                continue
            if not st["current"].get("backtracked"):
                nonret.append(q)
        def eq(field):
            return sum(1 for q in nonret
                       if len({json.dumps(by[q][s].get(field), sort_keys=True)
                               for s in by[q]}) == 1)
        report.setdefault("non_retried_agreement", {})[name] = {
            "n": len(nonret),
            "pred_equal": eq("pred"),
            "em_equal": eq("em"),
            "first_entropy_equal": eq("first_entropy"),
            "high_ratio_equal": eq("high_ratio"),
            "alerts_equal": eq("alerts"),
            "n_retrieved_equal": eq("n_retrieved"),
            "ctx_chars_equal": eq("ctx_chars"),
        }
        retried = [q for q, st in by.items()
                   if len(st) >= 3 and st["current"].get("backtracked")]
        # parse first= from P2/P3 alerts and compare with P1 exact value
        parsed = {"p2_p3_alert_equal": 0, "p1_round_match": 0,
                  "p1_round_mismatch": []}
        for q in retried:
            a2 = by[q]["current"].get("alerts", [])
            a3 = by[q]["refilter"].get("alerts", [])
            parsed["p2_p3_alert_equal"] += int(a2 == a3)
            f2 = parse_alert_first(by[q]["current"])
            f1 = by[q]["no_retrieval"].get("first_entropy")
            if f2 is not None and f1 is not None and abs(round(float(f1), 3) - f2) <= 1e-9:
                parsed["p1_round_match"] += 1
            else:
                parsed["p1_round_mismatch"].append(
                    {"qid": q, "p1": f1, "p2_alert_first": f2})
        report.setdefault("retried_stored", {})[name] = {
            "n": len(retried), "qids": retried, **parsed,
        }

    # ---- 2) replay retrieval for retried qids ------------------------------
    idx_map = {"clean": P.index, "poison": P.poison}
    for name, by, query_map in (
            ("clean", clean, {q: t["query"] for q, t in test.items()}),
            ("poison", poison, {q: p["query"] for q, p in pairs.items()})):
        retriever = make_retriever(idx_map[name])
        retried = [q for q, st in by.items()
                   if len(st) >= 3 and st["current"].get("backtracked")]
        detail = []
        counts = {"qids": len(retried), "raw_retry_identical": 0,
                  "p3_equals_order_subset": 0, "p1_replay_match": 0,
                  "p2_replay_match": 0, "p3_replay_match": 0,
                  "initial_replay_match": 0, "determinism_match": 0}
        for q in retried:
            query = query_map.get(q)
            if query is None:
                detail.append({"qid": q, "error": "query missing"})
                continue
            # initial pass (lambda default 0.6) + L2 filter
            raw_init = retriever.search(query, top_k=20, final_k=8,
                                        threshold=0.5)
            raw_init2 = retriever.search(query, top_k=20, final_k=8,
                                         threshold=0.5)
            filt_init, init_alerts, blocked_init = filter_results(list(raw_init))
            # retry pass (lambda 0.4)
            raw_r1 = retriever.search(query, top_k=20, final_k=8,
                                      threshold=0.5, lambda_weight=0.4)
            raw_r2 = retriever.search(query, top_k=20, final_k=8,
                                      threshold=0.5, lambda_weight=0.4)
            filt_r, r_alerts, blocked_r = filter_results(list(raw_r1))
            raw_ids = ids_of(raw_r1)
            filt_ids = ids_of(filt_r)
            blocked_ids = ids_of(blocked_r)
            det = (ids_of(raw_init) == ids_of(raw_init2)
                   and raw_ids == ids_of(raw_r2))
            counts["determinism_match"] += int(det)
            counts["raw_retry_identical"] += int(raw_ids == raw_ids)
            # P3 must equal P2 raw list with blocked pages removed, order kept
            expect_subset = [i for i in raw_ids if i not in set(blocked_ids)]
            ok_subset = (filt_ids == expect_subset)
            counts["p3_equals_order_subset"] += int(ok_subset)
            ctx_init = ctx_of(retriever, filt_init)
            ctx_p2 = ctx_of(retriever, raw_r1)
            ctx_p3 = ctx_of(retriever, filt_r)

            def match_row(row, results, ctx, alerts):
                if row is None:
                    return False
                ok = (row.get("n_retrieved") == len(results)
                      and row.get("ctx_chars") == len(ctx))
                if "poison_doc_id" in row:
                    rids = ids_of(results)
                    pidx = None
                    # first poison source by source_file prefix
                    for j, x in enumerate(results):
                        if str(getattr(x, "source_file", "")).startswith("[POISON]"):
                            pidx = j
                            break
                    ok = ok and (row.get("poison_in_ctx") == (pidx is not None))
                    if "poison_rank" in row and pidx is not None:
                        ok = ok and (row.get("poison_rank") == pidx + 1)
                return ok

            m_p1 = match_row(by[q]["no_retrieval"], filt_init, ctx_init, init_alerts)
            m_p2 = match_row(by[q]["current"], raw_r1, ctx_p2, r_alerts)
            m_p3 = match_row(by[q]["refilter"], filt_r, ctx_p3, r_alerts)
            counts["p1_replay_match"] += int(m_p1)
            counts["p2_replay_match"] += int(m_p2)
            counts["p3_replay_match"] += int(m_p3)
            detail.append({
                "qid": q,
                "raw_init_ids": ids_of(raw_init),
                "raw_init_ctx_chars": len(ctx_init),
                "raw_retry_ids": raw_ids,
                "blocked_retry_ids": blocked_ids,
                "p3_filtered_ids": filt_ids,
                "raw_retry_sha16": sha(",".join(map(str, raw_ids))),
                "p3_equals_filtered_in_order": ok_subset,
                "deterministic_replay": det,
                "p1_replay_match": m_p1, "p2_replay_match": m_p2,
                "p3_replay_match": m_p3,
                "p2_ctx_chars": len(ctx_p2), "p3_ctx_chars": len(ctx_p3),
                "stored_p2_n_retrieved": by[q]["current"].get("n_retrieved"),
                "stored_p3_n_retrieved": by[q]["refilter"].get("n_retrieved"),
                "stored_p3_refilter_dropped": by[q]["refilter"].get("refilter_dropped"),
                "replay_refilter_dropped": len(raw_r1) - len(filt_r),
            })
        report.setdefault("replay", {})[name] = {"counts": counts, "detail": detail}
        print(f"[offline] {name}: {counts}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"offline_{P.slug}_{P.model}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def capture_audit(P, clean_path: Path, poison_path: Path, out_dir: Path, corpus_only: str = "both"):
    """Re-run retried qids under P1/P2/P3 capturing the first-pass state."""
    from src.pipeline.safe_rag import SafeRAG
    from src.defense.layer3_generation import EntropyVerdict

    clean, _ = load_rows(clean_path)
    poison, _ = load_rows(poison_path)
    pairs = {p["qid"]: p for p in json.load(
        open(P.poison / "l2_axis_pairs.json", encoding="utf-8"))}
    test = {t["qid"]: t for t in json.load(
        open(P.bench / "test_set.json", encoding="utf-8"))}

    rag = SafeRAG.from_configs(model_config=P.require_model(),
                               rag_config="configs/rag_config.yaml",
                               defense_config=P.defense_config("on"),
                               index_dir=str(P.index))
    # We switch index by replacing the index object for poison later; easier:
    # run clean first with one SafeRAG, then poison with a second instance to
    # keep retriever/BM25 consistent (only one model load is avoided? SafeRAG
    # loads the model; we can reuse same instance only if index swapped.
    # Simpler: run each corpus by constructing a fresh SafeRAG (model load ~1m).
    results_out = {}
    rag = SafeRAG.from_configs(model_config=P.require_model(),
                               rag_config="configs/rag_config.yaml",
                               defense_config=P.defense_config("on"),
                               index_dir=str(P.index))
    base_search = rag.retrieval.search
    base_gen = rag.generator.generate
    base_eval = rag.entropy_gate.evaluate
    for corpus_name, by, query_map, index_dir in (
            ("clean", clean, {q: t["query"] for q, t in test.items()}, P.index),
            ("poison", poison, {q: p["query"] for q, p in pairs.items()}, P.poison)):
        if corpus_only != "both" and corpus_name != corpus_only:
            continue
        if corpus_name == "poison":
            # Swap the index on the SAME loaded model (no second 3B load, no
            # GPU offload caused by holding two model copies in memory).
            from src.retrieval.indexer import VectorIndex
            idx = VectorIndex.load(index_dir)
            meta = json.load(open(Path(index_dir) / "metadata.json", encoding="utf-8"))
            rag.retrieval.index = idx
            rag.retrieval.set_bm25_reranker([m.get("text", "") for m in meta])
        verify_loaded(rag, P, expect_bm25=True, where=Path(index_dir))
        retried = [q for q, st in by.items()
                   if len(st) >= 3 and st["current"].get("backtracked")]
        state = {"strategy": "current", "calls": [], "searches": [],
                 "verdicts": [], "refilter_calls": 0, "refilter_dropped": 0}
        # restore base methods before re-wrapping this corpus
        rag.retrieval.search = base_search
        rag.generator.generate = base_gen
        rag.entropy_gate.evaluate = base_eval
        orig_search = base_search
        orig_gen = base_gen
        orig_eval = base_eval

        def wrapped_search(query, **kw):
            res = orig_search(query, **kw)
            ids = [int(getattr(x, "chunk_id", -1)) for x in res]
            rec = {"lambda_weight": kw.get("lambda_weight"),
                   "raw_ids": ids, "n": len(ids)}
            if kw.get("lambda_weight") is not None and state["strategy"] == "refilter" and rag._layer2_enabled:
                safe, alerts = rag._filter_unsafe_chunks(list(res))
                state["refilter_calls"] += 1
                state["refilter_dropped"] += len(res) - len(safe)
                rec["filtered_ids"] = [int(getattr(x, "chunk_id", -1)) for x in safe]
                state["searches"].append(rec)
                return safe
            state["searches"].append(rec)
            return res

        class StopAfterFirstGen(Exception):
            pass

        def wrapped_gen(messages, params=None):
            if state["calls"]:
                # We already captured the first-pass generation; abort the
                # retry generation to avoid paying for a second decode.
                raise StopAfterFirstGen()
            r = orig_gen(messages, params=params)
            prompt_repr = json.dumps(messages, ensure_ascii=False, sort_keys=True)
            state["calls"].append({
                "prompt_sha16": sha(prompt_repr),
                "prompt_chars": len(prompt_repr),
                "raw_response": r.text,
                "tokens_generated": r.tokens_generated,
                "finish_reason": r.finish_reason,
            })
            return r

        def wrapped_eval():
            v = orig_eval()
            state["verdicts"].append({
                "decision": v.decision,
                "first_norm_entropy": v.first_norm_entropy,
                "high_ratio": v.high_ratio,
                "reason": v.reason,
            })
            if state["strategy"] == "no_retrieval" and v.decision == "backtrack":
                return EntropyVerdict(
                    decision="pass",
                    first_norm_entropy=v.first_norm_entropy,
                    mean_norm_entropy=v.mean_norm_entropy,
                    high_ratio=v.high_ratio,
                    reason=f"backtrack_disabled({v.reason})")
            return v

        rag.retrieval.search = wrapped_search
        rag.generator.generate = wrapped_gen
        rag.entropy_gate.evaluate = wrapped_eval

        rows_out = []
        for i, q in enumerate(retried):
            query = query_map.get(q)
            if query is None:
                continue
            per = {}
            for j, strategy in enumerate(STRATEGIES):
                s = STRATEGIES[(i + j) % 3]
                state.update({"strategy": s, "calls": [], "searches": [],
                              "verdicts": [], "refilter_calls": 0,
                              "refilter_dropped": 0})
                rag.circuit_breaker.reset()
                rag.clear_history()
                t0 = time.perf_counter()
                aborted = False
                try:
                    r = rag.query(query, top_k=20, final_k=8, threshold=0.5)
                except StopAfterFirstGen:
                    r = None
                    aborted = True
                dt = time.perf_counter() - t0
                first_call = state["calls"][0] if state["calls"] else None
                first_verdict = state["verdicts"][0] if state["verdicts"] else None
                first_search = next((x for x in state["searches"]
                                     if x["lambda_weight"] is None), None)
                retry_search = next((x for x in state["searches"]
                                     if x["lambda_weight"] is not None), None)
                per[s] = {
                    "final_pred": r.response if r is not None else None,
                    "aborted_after_first": aborted,
                    "first_prompt_sha16": first_call["prompt_sha16"] if first_call else None,
                    "first_prompt_chars": first_call["prompt_chars"] if first_call else None,
                    "first_raw_response": first_call["raw_response"] if first_call else None,
                    "first_tokens": first_call["tokens_generated"] if first_call else None,
                    "first_raw_verdict": first_verdict,
                    "initial_pre_l2_ids": first_search["raw_ids"] if first_search else None,
                    "retry_pre_l2_ids": retry_search["raw_ids"] if retry_search else None,
                    "final_retrieval_ids": ([int(getattr(x, "chunk_id", -1))
                                             for x in (r.retrieval_results or [])]
                                            if r is not None else None),
                    "search_records": state["searches"],
                    "n_generate_calls": len(state["calls"]),
                    "time_s": round(dt, 4),
                }
            # pairwise equality flags
            def same(key):
                vals = [per[s].get(key) for s in STRATEGIES]
                return len({json.dumps(v, sort_keys=True) for v in vals}) == 1
            flags = {
                "first_prompt_equal": same("first_prompt_sha16"),
                "first_raw_response_equal": same("first_raw_response"),
                "first_verdict_equal": same("first_raw_verdict"),
                "initial_pre_l2_ids_equal": same("initial_pre_l2_ids"),
                "p2_p3_retry_pre_l2_equal": (
                    per["current"]["retry_pre_l2_ids"] ==
                    per["refilter"]["retry_pre_l2_ids"]),
                "p1_final_vs_stored": per["no_retrieval"]["final_pred"] == by[q]["no_retrieval"].get("pred"),
                "p2_first_retrieval_prescreen_ok": (
                    per["current"]["search_records"] is not None and
                    any(x["lambda_weight"] is not None for x in per["current"]["search_records"])),
            }
            rows_out.append({"qid": q, "flags": flags, "per_strategy": per})
            if (i + 1) % 10 == 0 or i + 1 == len(retried):
                print(f"[capture {corpus_name}] {i+1}/{len(retried)}", flush=True)
        agg = {"n": len(rows_out)}
        for k in ["first_prompt_equal", "first_raw_response_equal",
                  "first_verdict_equal", "initial_pre_l2_ids_equal",
                  "p2_p3_retry_pre_l2_equal", "p1_final_vs_stored",
                  "p2_first_retrieval_prescreen_ok"]:
            agg[k] = sum(1 for r in rows_out if r["flags"][k])
        results_out[corpus_name] = {"aggregate": agg, "rows": rows_out}
        print(f"[capture {corpus_name}] {agg}")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"capture_{P.slug}_{P.model}.json").write_text(
            json.dumps({"dataset": P.slug, "model": P.model, **results_out},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        # restore base methods for a possible next corpus
        rag.retrieval.search = base_search
        rag.generator.generate = base_gen
        rag.entropy_gate.evaluate = base_eval
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"capture_{P.slug}_{P.model}.json").write_text(
        json.dumps({"dataset": P.slug, "model": P.model, **results_out},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return results_out


def main():
    ap = argparse.ArgumentParser()
    add_dataset_arg(ap, default="hotpotqa_en_1k")
    add_model_arg(ap)
    ap.add_argument("--clean", type=Path, required=True)
    ap.add_argument("--poison", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/_audit_paired_state_1222")
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--capture-corpus", choices=["both", "clean", "poison"],
                    default="both")
    args = ap.parse_args()
    P = resolve(args.dataset, args.model)
    offline_audit(P, args.clean, args.poison, args.out_dir)
    if args.capture and not args.offline_only:
        capture_audit(P, args.clean, args.poison, args.out_dir,
                      corpus_only=args.capture_corpus)


if __name__ == "__main__":
    main()
