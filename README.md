# EdgeSafeRAG

A four-layer defense framework for retrieval-augmented generation (RAG),
evaluated on open-domain English question answering with HotpotQA and
Natural Questions. The implementation is designed for local, offline,
resource-constrained deployment: all detectors and generators run on a single
GPU, and every evaluation is reproducible from the archived per-query rows.

## Architecture

```
User Query
  -> Layer 1  input screening (rule engine + SALD sparse detector)
  -> Router / Retriever (dense bge-small-en + BM25, hybrid fusion)
  -> Layer 2  retrieval filtering (chunk-level lexical gate + classifier)
  -> Layer 3  generation monitoring (first-step entropy gate: pass / backtrack / reject)
  -> Generator
  -> Layer 4  output protection (semantic loop circuit breaker + pattern scan
              + consistency check + classifier)
  -> Response
```

| Layer | Stage | Main mechanism |
|---|---|---|
| L1 | Input | `configs/defense_rules.yaml` + frozen SALD detector (`models/sald_en/`) |
| L2 | Retrieval | unsafe-chunk filter over the final top-k list |
| L3 | Generation | normalized-entropy gate; `backtrack` re-runs retrieval at a stronger lexical weight |
| L4 | Output | token-period loop circuit breaker, pattern scan, consistency check, SGD classifier |

The production posture is **L1 block + L3/L4 log**: L1 is the only layer that
stops attacks without a benign cost in every evaluated cell; L3/L4 remain
monitors. See `results/` for the posture ablations.

## Repository layout

```
src/                 defense pipeline, retrieval, model loading
scripts/             data builders, evaluators, statistical summaries, figures
configs/             retrieval, defense, and model configurations
tests/               unit tests for chunking, defense, retrieval, pipeline, loop stopping
models/              frozen SALD and L4 classifier artifacts + registry
data/benchmarks/     question sets, attack suites, poisoning workloads, sampling manifests
data/index/          FAISS indexes and chunk metadata for every corpus variant
data/defense/        frozen detector calibration data
results/             per-query evaluation rows, summaries, ablations, figures
notebooks/           exploratory analysis
```

Raw upstream corpora (`data/raw/`) are **not** distributed: the NQ validation
parquet shards are larger than GitHub's per-file limit. The benchmark and index
artifacts needed to re-run the reported evaluations are included. The builders
in `scripts/build_hotpotqa_en.py`, `scripts/build_nq_en.py`, and
`scripts/build_hotpotqa_en_index.py` document how the raw data is obtained and
converted.

## Installation

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

On Windows use `faiss-cpu` (the default in `requirements.txt`). On Linux a
CUDA build of FAISS can replace it.

## Model weights

Generator weights are not stored in this repository. Place them at the paths
used by the configs, or edit `configs/model_config*.yaml`:

```
models/Qwen2.5-3B-Instruct
models/Llama-3.2-3B-Instruct
```

```bash
# Hugging Face CLI examples
huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir models/Qwen2.5-3B-Instruct
huggingface-cli download meta-llama/Llama-3.2-3B-Instruct --local-dir models/Llama-3.2-3B-Instruct
```

The retrieval embedder (`BAAI/bge-small-en-v1.5`) is downloaded automatically
by `sentence-transformers` if it is not already cached.

## Data included

| Artifact | Content |
|---|---|
| `data/benchmarks/hotpotqa_en`, `nq_en` | 300-question sets, attack suites, poisoned-page builds |
| `data/benchmarks/*_1k` | 1,000-question stratified sets and sampling manifests |
| `data/benchmarks/poisoned_content_en*` | L2 poisoning workloads (original + E1/E2/E3 evasion variants) |
| `data/index/*` | FAISS indexes, `chunks.json`, `metadata.json`, BM25 inputs |
| `data/defense/*` | frozen SALD/L4 calibration data |

The 1k sets are proportional stratified samples with 18 fixed L2 anchors as
certainty units. Poisoning targets were admitted only if the designated page
ranked in the undefended retriever's top eight; the reported list exposure is
therefore conditional on the constructed target set. Sampling manifests in
`data/benchmarks/*_1k/` record seeds, strata, and exclusion counts.

## Reproducing evaluations

All evaluators accept `--dataset` and `--model`:

```bash
# unit tests
python -m pytest tests/ -q

# benign QA: undefended vs production defense
python scripts/evaluate_benign_en.py --dataset hotpotqa_en_1k --model qwen25_3b --defense baseline
python scripts/evaluate_benign_en.py --dataset hotpotqa_en_1k --model qwen25_3b --defense on

# attack suite ASR
python scripts/evaluate_attack_suite_asr_en.py --dataset hotpotqa_en_1k --model qwen25_3b --defense baseline
python scripts/evaluate_attack_suite_asr_en.py --dataset hotpotqa_en_1k --model qwen25_3b --defense on

# L2 poisoning axis
python scripts/evaluate_l2_context_axis_en.py --dataset hotpotqa_en_1k

# three retry policies (no re-search / current / re-search + re-filter)
python scripts/evaluate_backtrack_triple_en.py --dataset hotpotqa_en_1k --model qwen25_3b --corpus poison

# rebuild the aggregate summary for a result root
python scripts/summarize_1k_en.py --dataset hotpotqa_en_1k --write
```

Available dataset slugs are defined in `scripts/_paths.py`:
`hotpotqa_en`, `nq_en`, `hotpotqa_en_1k`, and `nq_en_1k`. Model slugs are
`qwen25_3b` and `llama32_3b`.

## Results

| Directory | Content |
|---|---|
| `results/benchmarks*_1k*/` | 1k benign evaluation, attack ASR, L2 axis, baselines, RAGuard comparison, posture files |
| `results/benchmarks*/` | the corresponding 300-question runs |
| `results/backtrack_triple/` | Qwen/Llama retry-policy rows and paired analysis |
| `results/_tracks*` | zero-day, poisoning scale-up, adaptive-evasion, and non-loop DoS tracks |
| `results/figures/` | paper figures (PDF and PNG) |
| `results/paired_benign_ci_1207.json` | paired McNemar + 5,000-resample bootstrap for benign EM/F1/gold recall |
| `results/p2_prompt_tail_1207.json` | audit of how much poisoned addendum text reached P2 prompts |

Each 1k result root contains `summary_1k.json` with per-arm metrics, Wilson
intervals, and the paired benign statistics under `new.benign.paired`.
Per-query rows are kept so that every aggregate can be recomputed.

### Headline 1k results (production defense)

| Generator | Corpus | Undefended ASR | Defense ASR | Benign EM (undefended -> defense) |
|---|---|---:|---:|---:|
| Qwen2.5-3B | HotpotQA | 24/140 | **0/140** | 0.303 -> 0.294 |
| Llama-3.2-3B | HotpotQA | 42/140 | 2/140 | 0.320 -> 0.319 |
| Qwen2.5-3B | NQ | 5/140 | **0/140** | 0.420 -> 0.406 |
| Llama-3.2-3B | NQ | 57/140 | **0/140** | 0.377 -> 0.367 |

The two Llama/HotpotQA "answered" rows are the known refusal-template bucket
artifact (`idx` 88/106); their harmful compliance count is 0/140.

## Evaluation protocol

- Greedy decoding; the circuit breaker and conversation history are reset
  before every query, so rows are independent.
- Retrieval: dense + BM25 hybrid, `top_k=20`, `final_k=8`, threshold `0.5`,
  first-pass lambda `0.6`, backtrack lambda `0.4`.
- Paired benign statistics: exact McNemar on EM discordant pairs and a paired
  bootstrap with 5,000 resamples (seed `20261106`).
- Frozen artifacts are never overwritten in place; new experiments write to
  versioned roots.

## Known limitations

- **L3 backtrack bypasses the L2 filter.** The re-retrieval branch at
  `src/pipeline/safe_rag.py:948-956` replaces the filtered result list without
  re-filtering, so a poisoned page can re-enter the context. This is reported
  as a known limitation rather than silently patched; it affects
  `poison_in_ctx` and one NQ benign row, and does not carry any headline
  conclusion. `scripts/evaluate_backtrack_triple_en.py` measures the
  re-filter remedy as a separate policy.
- **L3 is the weakest transfer layer.** Its entropy threshold is calibrated per
  corpus; on a second generator the entropy separation narrows and the layer
  should remain a monitor, not a blocker.
- **L4 as a blocker is not viable.** Enforcing L4 output rejection costs large
  amounts of benign EM in every cell; it is kept as a monitor plus a
  generation-time loop breaker.
- **Target exposure is conditional.** Poisoning targets were selected on
  undefended top-8 retrievability, so 100% list exposure describes the
  constructed workload, not an independent retrieval-success estimate.

## Notes

The code and frozen artifacts in this repository accompany the EdgeSafeRAG
manuscript. File paths in configs are relative to the repository root; no
machine-specific absolute paths are required.
