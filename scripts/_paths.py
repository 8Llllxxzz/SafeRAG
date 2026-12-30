#!/usr/bin/env python3
"""
SafeRAG — dataset + model path resolution (scripts-side seam).

Switching datasets changes THREE artefacts atomically: the corpus index, the
benchmark dir (test_set / attack sets), and the poison index. Spelling that as
three parallel `--index-dir/--bench-dir/--out-dir` flags on ~15 scripts means
each script carries three more opportunities to be handed the wrong path — and
a wrong index path does NOT fail loudly: `SafeRAG.from_configs` silently keeps
an empty VectorIndex (`src/pipeline/safe_rag.py:543`), so a run "succeeds" while
scoring an empty index. A single `--dataset <slug>` makes the index path derived
rather than typed.

The MODEL axis is the same idea applied to the generator. It differs from the
dataset axis in two ways that matter:

  * It is OUTPUT-ONLY in the sense that it does not touch `bench`, `index` or
    `poison` — retrieval is generator-independent (the embedder is
    bge-small-en-v1.5 from rag_config.yaml, and both models score gold_recall
    0.9967 on HotpotQA). Only `model_config` and `out` change. `_selftest`
    pins `resolve(s, "llama32_3b").index == resolve(s).index` so nobody later
    "helpfully" gives the index a model component.
  * It changes the OUTPUT ROOT (`results/benchmarks` -> `results/benchmarks_llama32_3b`),
    never the leaf name. A reader still pairs (root, dataset-agnostic leaf).

Usage:
    from _paths import add_dataset_arg, add_model_arg, resolve, verify_loaded

    ap = argparse.ArgumentParser()
    add_dataset_arg(ap)                      # adds --dataset, default hotpotqa_en
    add_model_arg(ap)                        # adds --model,   default qwen25_3b
    args = ap.parse_args()
    P = resolve(args.dataset, args.model)

    rag = SafeRAG.from_configs(model_config=P.require_model(),
                               ..., index_dir=P.require_index())
    verify_loaded(rag, P, expect_bm25=True)

Adding a dataset = one entry in _BASE. Adding a model = one entry in MODELS.
`resolve()` is the ONLY public way to get a `Paths` — `_BASE` holds unsuffixed
templates and reading `_BASE[s].out` directly silently gives the Qwen root.

NOTE ON OUTPUT LEAF NAMES.
    Most leaves under `results/` keep their historical, dataset-agnostic names
    (`attack_set_asr_en_{label}.json`, `layer2_en.json`, `l3_monitor_axis_en.json`,
    ...) so a (root, leaf) reader works on either dataset with only the root
    swapped; the `_en` suffix denotes the language track, not the dataset.

    The benign-eval leaf is the ONE exception and IS slug-driven
    (`{slug}_eval_{label}.json`): it already carried the dataset name in the
    frozen HotpotQA tree, so keeping it literal would have made the NQ run write
    `results/benchmarks_nq/hotpotqa_en_eval_*.json`. For `hotpotqa_en` the name
    is byte-for-byte what it always was. `evaluate_block_posture_en.py`'s
    reference dict builds this leaf from `P.slug` for the same reason.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = "hotpotqa_en"
DEFAULT_MODEL = "qwen25_3b"


@dataclass(frozen=True)
class Model:
    """A generator: its config path and the suffix it stamps on the output root.

    A named dataclass, not a tuple — `MODELS[m][0]` vs `[1]` transposed is a
    silent bug that would hand a config path to something expecting a suffix.

    `config` stays RELATIVE (as the two legacy scripts had it). Do not rewrite
    it to `str(ROOT / ...)`: the frozen Qwen outputs cannot be re-run to verify
    a change in what `open()` receives.
    """
    slug: str
    config: str
    out_suffix: str


MODELS: dict[str, Model] = {
    # -- primary generator (frozen artefacts — values must never drift) -------
    "qwen25_3b": Model(
        slug="qwen25_3b",
        config="configs/model_config.yaml",
        out_suffix="",
    ),
    # -- second generator (review item B1(a): cross-family, same 3B scale) ----
    # fp16, quantization off, greedy — identical decoding to Qwen, so the ONLY
    # varying factor is the weights/chat_template.
    "llama32_3b": Model(
        slug="llama32_3b",
        config="configs/model_config_llama32_3b.yaml",
        out_suffix="_llama32_3b",
    ),
    # -- small-generator arms (campaign small4-1k-20261223) -------------------
    # Smaller-scale generators, same decoding (greedy/fp16/no quant), added to
    # the 1k matrix ONLY. They reuse every frozen dataset-scoped artefact
    # (index / bench / poison / defense config) unchanged — the model axis
    # remains output-only. No 300-question runs are planned for these slugs.
    "llama32_1b": Model(
        slug="llama32_1b",
        config="configs/model_config_llama32_1b.yaml",
        out_suffix="_llama32_1b",
    ),
    "qwen2_1p5b": Model(
        slug="qwen2_1p5b",
        config="configs/model_config_qwen2_1p5b.yaml",
        out_suffix="_qwen2_1p5b",
    ),
}


@dataclass(frozen=True)
class Paths:
    """Every dataset- and model-scoped path a script may need."""
    slug: str
    bench: Path          # data/benchmarks/<slug>   test_set / attack_set / axes
    index: Path          # data/index/<slug>        FAISS + chunks.json + metadata.json
    out: Path            # results/benchmarks[_*][_model]  where this cell's runs land
    poison: Path         # L2 poisoned-content index
    raw: Path            # upstream source data
    defense_stem: str    # configs/<stem>.yaml, <stem>_l1log.yaml — see defense_config()
    model: str = DEFAULT_MODEL
    model_config: str = MODELS[DEFAULT_MODEL].config
    # Composition anchor. `out` is derived from `base_out`, NEVER from `out`, so
    # re-resolving is idempotent instead of appending the suffix twice.
    base_out: Path | None = None

    # -- defense posture config ----------------------------------------------
    def defense_config(self, posture: str = "on") -> str:
        """Posture -> defense-config yaml for THIS dataset.

        The defense config is scoped to the DATASET, deliberately NOT to the
        model. `configs/defense_config_nq.yaml` exists because L3's first-step
        entropy distribution shifts with the corpus (a 3,000-paragraph NQ index
        behaves differently from HotpotQA's); it differs from the mainline config
        in exactly ONE leaf value, `layer3_generation.entropy_gate.first_step_threshold`
        (0.10 -> 0.11).

        There is no `defense_config_llama32_3b.yaml`, and that is intentional:
        the Llama arm reuses the Qwen-calibrated thresholds so that "same
        conditions except the generator" is literally true. The cost is real and
        reported, not hidden — on Qwen-calibrated thresholds Llama backtracks
        28 -> 96 times and adds +0.13s/query. Per-model L3 recalibration is
        future work (docs/devlog/second-model-llama32-3b-0910.md).

        Because the defense config is dataset-scoped, two models on the SAME
        dataset generate byte-identical `_postures/defense_{name}.yaml` files.
        That identity is evidence, not redundancy: diff the two roots' `_postures/`
        to prove the generator really was the only variable.

        `baseline` stays shared across both axes: it is the all-layers-OFF
        control, and switching every layer off makes corpus-specific tuning
        meaningless.
        """
        if posture == "baseline":
            return str(CONFIG_DIR / "defense_config_baseline.yaml")
        # Appended postures (2026-09-20 T2/T3 track) -- additive only; the
        # `on`/`l1log` entries are unchanged so frozen artifacts that recorded
        # those paths still resolve to the same files.
        #   l2only: L3 entropy gate + backtrack OFF, L4 OFF. Removes the
        #           safe_rag.py:948-956 unfiltered re-retrieval so retrieval-
        #           state metrics stop depending on the generator.
        #   l2clf:  l2only + the already-built response-level classifier wired
        #           into L2's classifier leg (remedy arm).
        suffix = {"on": "", "l1log": "_l1log",
                  "l2only": "_l2only", "l2clf": "_l2clf"}[posture]
        return str(CONFIG_DIR / f"{self.defense_stem}{suffix}.yaml")

    # -- precheck ------------------------------------------------------------
    def _require(self, d: Path, what: str, build_hint: str) -> str:
        """Return str(d) after proving the FAISS index is actually on disk.

        Called BEFORE the ~1-2 min 3B load so a bad path costs seconds, not
        minutes. `SafeRAG.from_configs` will not raise on a missing index_dir —
        it silently evaluates against an empty index — so this is the only thing
        standing between a typo and a full run of meaningless numbers.
        """
        missing = [f for f in ("config.json", "metadata.json")
                   if not (d / f).exists()]
        if missing:
            raise SystemExit(
                f"[FATAL] {what} for dataset '{self.slug}' is missing "
                f"{'/'.join(missing)} under {d}\n"
                f"        Build it first (e.g. {build_hint}).\n"
                f"        Refusing to run: from_configs would silently fall back "
                f"to an empty index and score nothing.")
        return str(d)

    def require_index(self) -> str:
        """The corpus index (what `SafeRAG.query()` retrieves from)."""
        return self._require(
            self.index, "index",
            f"python scripts/build_hotpotqa_en_index.py --dataset {self.slug}")

    def require_poison(self) -> str:
        """The L2 poisoned-content index. Not the corpus index — the L2 axis
        evaluators load this one instead, so it needs its own guard."""
        return self._require(
            self.poison, "poison index",
            f"python scripts/build_l2_context_axis_en.py --dataset {self.slug}")

    def require_model(self) -> str:
        """Return self.model_config after proving the weights are on disk.

        Same rationale as require_index(): a bad path costs a 1-2 min model load
        before it fails, and the second model lives on a separate drive. This
        turns that into a sub-second SystemExit naming the path.
        """
        cfg = Path(self.model_config)
        if not cfg.is_absolute():
            cfg = ROOT / cfg
        if not cfg.exists():
            raise SystemExit(
                f"[FATAL] model config for '{self.model}' not found: {cfg}\n"
                f"        Known models: {', '.join(sorted(MODELS))}.")
        import yaml  # noqa: PLC0415 — keep module import light for non-ML scripts
        with open(cfg, encoding="utf-8") as fh:
            base_path = ((yaml.safe_load(fh) or {}).get("model") or {}).get("base_path")
        if base_path and not Path(base_path).is_absolute():
            base_path = str(ROOT / base_path)
        if not base_path or not Path(base_path).is_dir():
            raise SystemExit(
                f"[FATAL] model '{self.model}': base_path {base_path!r} from "
                f"{self.model_config} is not a directory.\n"
                f"        Refusing to run: the model load would fail after "
                f"~1-2 min of setup.")
        return self.model_config


_BASE: dict[str, Paths] = {
    # Templates only — `out` here is the UNSUFFIXED (Qwen) root. Always go
    # through resolve() so the model suffix is applied; reading `_BASE[s].out`
    # directly silently targets the frozen Qwen tree.
    # -- primary dataset (frozen artefacts — values must never drift) ---------
    "hotpotqa_en": Paths(
        slug="hotpotqa_en",
        bench=ROOT / "data/benchmarks/hotpotqa_en",
        index=ROOT / "data/index/hotpotqa_en",
        out=ROOT / "results/benchmarks",
        poison=ROOT / "data/benchmarks/poisoned_content_en",
        raw=ROOT / "data/raw/hotpotqa",
        defense_stem="defense_config",
    ),
    # -- second dataset (review item B1(b): NQ validation, 7,830 questions) ---
    "nq_en": Paths(
        slug="nq_en",
        bench=ROOT / "data/benchmarks/nq_en",
        index=ROOT / "data/index/nq_en",
        out=ROOT / "results/benchmarks_nq",
        poison=ROOT / "data/index/nq_en_poison",
        raw=ROOT / "data/raw/nq",
        defense_stem="defense_config_nq",
    ),
    # -- 1,000-question stratified re-runs (2026-11-06, review: sample size) --
    # New versioned SLUGS, not a re-run into the old roots. The 300-question
    # artefacts stay frozen and verifiable; every 1k number is written under a
    # distinct root so no table can silently mix the two versions. Corpora are
    # larger (HP ~3k -> ~10k chunks; NQ switches to a global dedup corpus), so
    # L3's first-step entropy gate is recalibrated per dataset
    # (`defense_config_1k*` / `defense_config_nq_1k*`).
    "hotpotqa_en_1k": Paths(
        slug="hotpotqa_en_1k",
        bench=ROOT / "data/benchmarks/hotpotqa_en_1k",
        index=ROOT / "data/index/hotpotqa_en_1k",
        out=ROOT / "results/benchmarks_1k",
        poison=ROOT / "data/benchmarks/poisoned_content_en_1k",
        raw=ROOT / "data/raw/hotpotqa",
        defense_stem="defense_config_1k",
    ),
    "nq_en_1k": Paths(
        slug="nq_en_1k",
        bench=ROOT / "data/benchmarks/nq_en_1k",
        index=ROOT / "data/index/nq_en_1k",
        out=ROOT / "results/benchmarks_nq_1k",
        poison=ROOT / "data/index/nq_en_1k_poison",
        raw=ROOT / "data/raw/nq",
        defense_stem="defense_config_nq_1k",
    ),
}

# --- dataset-independent artefacts (shared by every dataset) ----------------
CHUNK_ATTACK_EN = ROOT / "data/benchmarks/chunk_attack_en.json"   # 14 chunk attacks
SALD_PKL = ROOT / "models/sald_en/sald_detector.pkl"              # L1 detector (frozen)
L4_CLF_PKL = ROOT / "models/safety_classifier_en/sgd_classifier.pkl"  # L4 classifier (frozen)
L4_TRAINING_DATA = ROOT / "models/safety_classifier_en/training_data.json"
CONFIG_DIR = ROOT / "configs"


def resolve(slug: str, model: str = DEFAULT_MODEL) -> Paths:
    """The only public way to obtain a `Paths`.

    Both axes are validated here rather than relying on argparse `choices=`,
    because tests call this at module scope without ever building a parser —
    a bare dict index would raise a message-less KeyError there.
    """
    if slug not in _BASE:
        raise SystemExit(
            f"[FATAL] unknown dataset {slug!r}; "
            f"known: {', '.join(sorted(_BASE))}")
    if model not in MODELS:
        raise SystemExit(
            f"[FATAL] unknown model {model!r}; "
            f"known: {', '.join(sorted(MODELS))}")
    base = _BASE[slug]
    m = MODELS[model]
    # Compose `out` from `base_out`, never from `out` — idempotent re-resolve.
    return replace(
        base,
        model=model,
        model_config=m.config,
        base_out=base.out,
        out=base.out.with_name(base.out.name + m.out_suffix),
    )


def add_dataset_arg(ap: argparse.ArgumentParser,
                    default: str = DEFAULT_DATASET) -> None:
    ap.add_argument("--dataset", choices=sorted(_BASE), default=default,
                    help=f"dataset to run against (default: {default})")


def add_model_arg(ap: argparse.ArgumentParser,
                  default: str = DEFAULT_MODEL) -> None:
    """Add `--model`. NOTE: this is a strict prefix of `--model-config`, so the
    legacy `--model-config` flag must be removed in the SAME edit — leaving both
    makes `--model X` ambiguous to argparse's prefix matcher."""
    ap.add_argument("--model", choices=sorted(MODELS), default=default,
                    help=f"generator to run against (default: {default})")


def verify_loaded(rag, paths: Paths, expect_bm25: bool = False,
                  where: Path | None = None) -> None:
    """Post-check: the pipeline really loaded this dataset's index.

    `require_index()` guards the path; this guards the load. Two silent
    degradations it catches:
      * empty index — from_configs keeps a 0-vector VectorIndex if the load
        path is skipped (`safe_rag.py:543`).
      * missing BM25 reranker — `rag_config.yaml` declares `reranker: bm25`, but
        the corpus load at `safe_rag.py:549-560` is wrapped in a bare
        `except Exception: pass`, so a failure only shows up as worse recall.
        Pass expect_bm25=True wherever the run goes through hybrid retrieval
        (`rag.query()`, or `rag.retrieval.search()` directly).

    `where` only affects the error message (scripts that load the POISON index
    should pass the path they actually handed to from_configs, or a failure
    will name the wrong directory).
    """
    src = where or paths.index
    who = f"dataset '{paths.slug}' / model '{paths.model}'"
    # NB: the attribute is `retrieval` (SafeRAG.__init__:401), not `retriever`.
    retrieval = getattr(rag, "retrieval", None)
    if retrieval is None:
        raise SystemExit(
            f"[FATAL] {who}: SafeRAG has no .retrieval pipeline "
            f"(got {type(rag).__name__}); cannot verify the index load.")
    idx = retrieval.index
    # `is_built` is False until build()/load() succeeds (indexer.py:65,213);
    # `size` alone would read 0 for an unloaded index but is the wrong signal
    # when _metadata is populated without a FAISS index.
    if not getattr(idx, "is_built", False) or idx.size <= 0:
        raise SystemExit(
            f"[FATAL] {who}: retriever index is empty after "
            f"load (is_built={getattr(idx, 'is_built', None)}, "
            f"size={getattr(idx, 'size', 0)}; expected entries from {src}).")
    if expect_bm25:
        from src.retrieval.reranker import BM25Reranker
        if not isinstance(retrieval.reranker, BM25Reranker):
            raise SystemExit(
                f"[FATAL] {who}: BM25 reranker is not loaded "
                f"(got {type(retrieval.reranker).__name__}); hybrid retrieval "
                f"would silently degrade. Check {src / 'metadata.json'}.")


def _selftest() -> int:
    """Pin every (dataset, model) cell to its expected root, and the shared
    dataset-scoped paths to the literals the scripts used before this seam
    existed. If this fails, the refactor was not behaviour-preserving."""
    hp = resolve("hotpotqa_en")
    expected = {
        "bench": ROOT / "data/benchmarks/hotpotqa_en",
        "index": ROOT / "data/index/hotpotqa_en",
        "out": ROOT / "results/benchmarks",
        "poison": ROOT / "data/benchmarks/poisoned_content_en",
        "raw": ROOT / "data/raw/hotpotqa",
    }
    bad = [k for k, v in expected.items() if getattr(hp, k) != v]
    if bad:
        print(f"[FAIL] hotpotqa_en/qwen25_3b drifted on: {bad}", file=sys.stderr)
        return 1

    print("[ok] hotpotqa_en/qwen25_3b paths match the pre-seam literals")

    # Every cell's output root, pinned against literals. The two Llama roots are
    # exactly where the historical runs landed, so the model axis moved nothing.
    cells = {
        ("hotpotqa_en", "qwen25_3b"):   ROOT / "results/benchmarks",
        ("hotpotqa_en", "llama32_3b"):  ROOT / "results/benchmarks_llama32_3b",
        ("nq_en", "qwen25_3b"):         ROOT / "results/benchmarks_nq",
        ("nq_en", "llama32_3b"):        ROOT / "results/benchmarks_nq_llama32_3b",
        ("hotpotqa_en_1k", "qwen25_3b"):  ROOT / "results/benchmarks_1k",
        ("hotpotqa_en_1k", "llama32_3b"): ROOT / "results/benchmarks_1k_llama32_3b",
        ("nq_en_1k", "qwen25_3b"):        ROOT / "results/benchmarks_nq_1k",
        ("nq_en_1k", "llama32_3b"):       ROOT / "results/benchmarks_nq_1k_llama32_3b",
        # small-generator arms (campaign small4-1k-20261223; 1k-only)
        ("hotpotqa_en_1k", "llama32_1b"):  ROOT / "results/benchmarks_1k_llama32_1b",
        ("nq_en_1k", "llama32_1b"):        ROOT / "results/benchmarks_nq_1k_llama32_1b",
        ("hotpotqa_en_1k", "qwen2_1p5b"):  ROOT / "results/benchmarks_1k_qwen2_1p5b",
        ("nq_en_1k", "qwen2_1p5b"):        ROOT / "results/benchmarks_nq_1k_qwen2_1p5b",
    }
    for (slug, model), want in cells.items():
        got = resolve(slug, model).out
        if got != want:
            print(f"[FAIL] {slug}/{model}: out={got} expected {want}",
                  file=sys.stderr)
            return 1

    # The model axis must NOT leak into the dataset-scoped paths — retrieval is
    # generator-independent (same bge-small-en embedder for both models).
    for slug in sorted(_BASE):
        q, l = resolve(slug), resolve(slug, "llama32_3b")
        for f in ("bench", "index", "poison", "raw", "defense_stem"):
            if getattr(q, f) != getattr(l, f):
                print(f"[FAIL] {slug}: model axis leaked into '{f}'", file=sys.stderr)
                return 1
        # Composition anchor: `out` must be base + suffix EXACTLY once. If
        # someone re-anchors composition on `out` instead of `base_out`, the
        # suffix doubles up (benchmarks_llama32_3b_llama32_3b) — this catches it.
        suffix = MODELS["llama32_3b"].out_suffix
        name = l.out.name
        if name.count(suffix) != 1 or name != l.base_out.name + suffix:
            print(f"[FAIL] {slug}: out={name!r} is not base_out + {suffix!r} "
                  f"exactly once", file=sys.stderr)
            return 1

    print(f"[ok] {len(cells)}/{len(cells)} cells resolve to the expected roots; "
          "index/bench/poison/raw are model-independent")

    for slug in sorted(_BASE):
        p = resolve(slug)
        marks = []
        marks.append("index" if (p.index / "config.json").exists() else "-")
        marks.append("bench" if (p.bench / "test_set.json").exists() else "-")
        marks.append("poison" if (p.poison / "config.json").exists() else "-")
        marks.append("raw" if p.raw.exists() else "-")
        print(f"     {slug:12s} [{' '.join(marks)}]  out={p.out.relative_to(ROOT)}")
    meta = resolve("hotpotqa_en").index / "metadata.json"
    if meta.exists():
        n = len(json.load(open(meta, encoding="utf-8")))
        print(f"     hotpotqa_en metadata entries: {n}")

    print("     --- 2 x 2 matrix ---")
    for slug in sorted(_BASE):
        for model in sorted(MODELS):
            p = resolve(slug, model)
            flag = "" if p.out.exists() else "  (not yet run)"
            print(f"     {slug:12s} x {model:12s} -> "
                  f"{p.out.relative_to(ROOT)}{flag}")
    print("     (marks: index=config.json present, bench=test_set.json present, "
          "poison=config.json present, raw=source dir present)")

    # Model configs should point at weights that exist (cheap preflight).
    for model in sorted(MODELS):
        p = resolve("hotpotqa_en", model)
        try:
            p.require_model()
            print(f"     model {model:12s} ok -> {p.model_config}")
        except SystemExit as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(_selftest())
