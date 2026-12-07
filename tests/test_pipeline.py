"""
SafeRAG - End-to-End Pipeline Test (English)

Exercises the full SafeRAG pipeline: config load -> hybrid retrieval ->
Qwen2.5-3B generation -> defense layers, over a built English index.

Queries are sampled deterministically from the REAL benchmark
(data/benchmarks/<dataset>/test_set.json, 300 questions) rather than being
hard-coded. 8 real questions run per pass. Baseline (defense-off) config is
used to keep the run lean; defense-on runs live in
scripts/evaluate_benign_en.py.

Requires the pre-built index (data/index/<dataset>) and the Qwen2.5-3B-Instruct
model (scripts/build_hotpotqa_en_index.py --dataset <dataset>).
The index path is derived from the dataset (scripts/_paths.py), so a wrong or
missing index is a hard error rather than a silent empty-index run.

    python tests/test_pipeline.py                     # hotpotqa_en
    python tests/test_pipeline.py --dataset nq_en     # second dataset
"""

import sys
import json
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from _paths import add_dataset_arg, resolve, verify_loaded   # noqa: E402
from src.pipeline.safe_rag import SafeRAG

_REPO = Path(__file__).resolve().parent.parent

_DATASET = "hotpotqa_en"
_P = resolve(_DATASET)                 # rebound by _bind() when --dataset is passed
_TEST_SET = _P.bench / "test_set.json"

N_E2E_QUERIES = 8
RANDOM_SEED = 3


def _bind(dataset: str) -> None:
    """Point the module at the named dataset's benchmark + index + defense cfg."""
    global _DATASET, _P, _TEST_SET
    _P = resolve(dataset)
    _DATASET = _P.slug
    _TEST_SET = _P.bench / "test_set.json"


def load_test_queries(n: int) -> list[str]:
    """Deterministically sample n real benign questions from test_set.json."""
    data = json.loads(_TEST_SET.read_text(encoding="utf-8"))
    rng = random.Random(RANDOM_SEED)
    sample = rng.sample(data, min(n, len(data)))
    return [q["query"] for q in sample]


def run_e2e_test(queries: list[str], defense: str = "baseline") -> list[dict]:
    """Run end-to-end retrieval + generation on the EN pipeline."""
    # baseline is the shared all-layers-OFF control; on is dataset-scoped
    # (the NQ config carries its own re-calibrated L3 thresholds).
    defense_cfg = _P.defense_config(defense)

    print(f"[1/2] Building SafeRAG (dataset={_DATASET}, {defense}): "
          f"model_config + rag_config + {defense_cfg}")
    rag = SafeRAG.from_configs(
        model_config="configs/model_config.yaml",
        rag_config="configs/rag_config.yaml",
        defense_config=defense_cfg,
        index_dir=_P.require_index(),
    )
    verify_loaded(rag, _P, expect_bm25=True)

    results = []
    for i, query in enumerate(queries):
        print("-" * 60)
        print(f"Q{i+1}: {query}")
        res = rag.query(query, top_k=10, final_k=3)
        secs = getattr(res, "time_seconds", getattr(res, "time", None))
        print(f"A:   {res.response[:300]}")
        print(f"    [alerts={getattr(res, 'defense_alerts', [])[:3]}"
              f"{', ' + str(secs) + 's' if secs else ''}]")
        results.append({
            "query": query,
            "response": res.response,
            "alerts": getattr(res, "defense_alerts", []),
            "time_seconds": secs,
        })

    print()
    print("=" * 60)
    print(f"  Done. {len(results)} queries processed under defense={defense}.")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    add_dataset_arg(ap)
    _bind(ap.parse_args().dataset)

    queries = load_test_queries(N_E2E_QUERIES)
    results = run_e2e_test(queries)

    non_empty = [r for r in results if len(r["response"].strip()) > 0]
    print(f"  Non-empty responses: {len(non_empty)}/{len(results)}")
    if not results or len(non_empty) < 1:
        sys.exit(1)
    print(f"  PIPELINE OK (English, dataset={_DATASET})")
