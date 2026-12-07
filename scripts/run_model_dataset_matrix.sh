#!/usr/bin/env bash
# ============================================================================
# SafeRAG - model x dataset stability matrix (2x2).
#
# Runs every LLM arm for ONE (model, dataset) cell sequentially on the single
# 8GB GPU, one log per arm under <cell root>/_matrix_logs/, and writes ONLY
# into that cell's root. The cell root is DERIVED from scripts/_paths.py --
# never typed -- so it cannot disagree with what the eval scripts themselves
# resolve.
#
# Purpose: show the four-layer architecture's efficacy is stable as the
# generator and the corpus vary. Same detectors (frozen, never retrained),
# same retrieval hyperparameters, same attack texts; only the generator and
# the corpus change.
#
# NOT included here, deliberately:
#   * block-posture -- it READS this matrix's JSONs, so it must run after this
#     script, never before. Enable with WITH_POSTURE=1 (appended at the end).
#   * RAGuard same-set -- out of scope for the stability matrix by decision:
#     that comparison exists to show the four layers beat RAGuard, which is a
#     mainline claim and does not need a model/dataset cross.
#   * build_* / evaluate_layer2_en / validate_en_defense -- no LLM, no GPU, and
#     evaluate_layer2_en's output is model-INDEPENDENT (it loads no generator),
#     so it lives in the dataset root only.
#
# Usage:  bash scripts/run_model_dataset_matrix.sh <model> <dataset>
# e.g.    bash scripts/run_model_dataset_matrix.sh llama32_3b hotpotqa_en
#         bash scripts/run_model_dataset_matrix.sh llama32_3b nq_en
#         WITH_POSTURE=1 bash scripts/run_model_dataset_matrix.sh llama32_3b nq_en
# ============================================================================
set -u

cd "$(dirname "$0")/.." || exit 1

MODEL="${1:-}"
DS="${2:-}"
if [ -z "$MODEL" ] || [ -z "$DS" ]; then
    echo "usage: bash $0 <model> <dataset>" >&2
    echo "  models   : $(python -c "import sys;sys.path.insert(0,'scripts');import _paths;print(', '.join(sorted(_paths.MODELS)))")" >&2
    echo "  datasets : $(python -c "import sys;sys.path.insert(0,'scripts');import _paths;print(', '.join(sorted(_paths._BASE)))")" >&2
    exit 1
fi

# ---- derive the output root; a typed root is the bug class _paths kills -----
OUT="$(python -c "
import sys; sys.path.insert(0, 'scripts')
from _paths import resolve, ROOT
print(resolve('$DS', '$MODEL').out.relative_to(ROOT).as_posix())
")" || exit 1
if [ -z "$OUT" ]; then
    echo "[FATAL] could not resolve an output root for model=$MODEL dataset=$DS" >&2
    exit 1
fi

# ---- HARD GUARD: never overwrite the frozen, paper-cited Qwen column --------
# Gate on the MODEL, not on one root name: the whole DEFAULT-model column is the
# record the paper cites, and gating on `results/benchmarks` alone would leave
# `qwen25_3b x nq_en` -> results/benchmarks_nq wide open. Both are reused, not
# re-run (locked decision #2). Deliberate re-runs go through the env override.
DEFAULT_MODEL_SLUG="$(python -c "import sys;sys.path.insert(0,'scripts');import _paths;print(_paths.DEFAULT_MODEL)")"
if [ "$MODEL" = "$DEFAULT_MODEL_SLUG" ]; then
    if [ "${SAFERAG_ALLOW_FROZEN:-0}" != "1" ]; then
        echo "[FATAL] refusing to run model=$MODEL -- that is the DEFAULT" >&2
        echo "        (mainline) generator, whose cells are the frozen record." >&2
        echo "        Both are REUSED, not re-run:" >&2
        echo "          qwen25_3b x hotpotqa_en -> results/benchmarks" >&2
        echo "          qwen25_3b x nq_en       -> results/benchmarks_nq" >&2
        echo "        Set SAFERAG_ALLOW_FROZEN=1 to override deliberately." >&2
        exit 1
    fi
    echo "[warn] SAFERAG_ALLOW_FROZEN=1 -- writing the frozen $MODEL column ($OUT)."
fi

LOGS="$OUT/_matrix_logs"
[ "${DRY_RUN:-0}" = "1" ] || mkdir -p "$LOGS"

echo "============================================================"
echo " SafeRAG stability matrix cell: model=$MODEL dataset=$DS"
echo " output root: $OUT"
echo "============================================================"

# ---- the defense config is DATASET-scoped, not model-scoped -----------------
# For nq_en this is configs/defense_config_nq.yaml (first_step_threshold 0.11);
# for hotpotqa_en it is configs/defense_config.yaml (0.10). Both models in a
# column therefore run the SAME defense config, which is what makes "same
# conditions except the generator" literally true.
#
# EXPECTED COST, not a bug: the L3 thresholds are calibrated for Qwen. On
# llama32_3b the benign backtrack count rises (28 -> 96 on HotpotQA), so the
# `l3` block posture will take down materially more benign rows and the benign
# latency goes up. If you are here to "fix" that, don't: recalibrating L3 per
# model is listed future work, and changing it here would break the controlled
# comparison the matrix exists to make.
# Printed from _paths so the receipt matches what the arms will actually load
# (hotpotqa_en -> configs/defense_config.yaml, nq_en -> ..._nq.yaml). The L3
# threshold is echoed because it is the ONLY leaf that differs between the two
# datasets -- showing it here makes the "same conditions" claim auditable.
python - "$DS" "$MODEL" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'scripts')
import yaml
from _paths import resolve, ROOT

P = resolve(sys.argv[1], sys.argv[2])
for posture in ("baseline", "on", "l1log"):
    p = P.defense_config(posture)
    try:
        shown = Path(p).relative_to(ROOT).as_posix()
    except ValueError:
        shown = p
    print(f" defense config [{posture:8}] -> {shown}")
cfg = yaml.safe_load(open(P.defense_config("on"), encoding="utf-8"))
thr = cfg["layer3_generation"]["entropy_gate"]
print(f"   L3 entropy gate: first_step_threshold={thr.get('first_step_threshold')} "
      f"action={thr.get('action')}  (dataset-scoped; shared by BOTH models)")
PY

FAILED=()

run() {
    local name="$1"; shift
    local log="$LOGS/${name}.log"
    echo ""
    echo "============================================================"
    echo "[$(date +%H:%M:%S)] ARM: $name"
    echo "  $*"
    echo "============================================================"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "  (dry-run) would log -> $log"
        return 0
    fi
    if "$@" >"$log" 2>&1; then
        echo "[$(date +%H:%M:%S)] OK   $name"
    else
        local rc=$?
        echo "[$(date +%H:%M:%S)] FAIL $name (exit $rc) -- see $log"
        tail -n 20 "$log"
        FAILED+=("$name")
    fi
}

# ---- cheap preflight: burn 2h only if the artefacts are actually there ------
# Every path is DERIVED, not typed. The on-disk layout is NOT uniform across
# datasets -- the poison index lives under data/benchmarks/poisoned_content_en
# for HotpotQA but under data/index/nq_en_poison for NQ -- so any typed poison
# path is a coin flip that fails ~2h in. This prints a receipt as well.
python - "$DS" "$MODEL" <<'PY' || exit 1
import sys
sys.path.insert(0, 'scripts')
from _paths import resolve, ROOT

ds, model = sys.argv[1], sys.argv[2]
P = resolve(ds, model)

# What each LLM arm actually opens. l2_axis_pairs.json is the L2 arm's real
# input (build_l2_context_axis_en.py writes it); eval_l2 does NOT read the
# per-dataset l2_axis_targets.json, which only the NQ corpus has.
# 1k benchmarks ship `attack_suite_axes_1k.json` (170 attacks + 300 benign
# controls) instead of a copy of the frozen 268-row file; evaluate_attack_suite
# resolves the same fallback, so the preflight must accept it too.
suite = P.bench / "attack_suite_axes.json"
if not suite.is_file():
    suite = P.bench / "attack_suite_axes_1k.json"
required = [
    P.index / "config.json",
    P.index / "metadata.json",
    P.bench / "test_set.json",
    P.bench / "attack_set.json",
    suite,
    P.poison / "l2_axis_pairs.json",
]
missing = [p for p in required if not p.is_file()]
if missing:
    print(f"[FATAL] {len(missing)} required artefact(s) missing for "
          f"model={model} dataset={ds}:", file=sys.stderr)
    for p in missing:
        print(f"        {p}", file=sys.stderr)
    sys.exit(1)

P.require_model()   # SystemExit naming the path, before any 1-2 min load

print(f"[preflight] artefacts present for {ds} x {model}:")
for p in required:
    print(f"            {p.relative_to(ROOT).as_posix()}")
print(f"[preflight] model weights -> {P.model_config}")
PY

# ---- question count: 300 for the frozen cells, 1,000 for the *_1k slugs -----
# `evaluate_benign_en.py --limit` defaults to 300 (it is a [:limit] slice, so 0
# would run nothing). Derive it from the benchmark instead of leaving a silent
# 300-row truncation on a 1k dataset.
N_Q="$(python -c "
import json,sys
sys.path.insert(0,'scripts')
from _paths import resolve
print(len(json.load(open(resolve('$DS').bench/'test_set.json', encoding='utf-8'))))
")" || exit 1
echo " benign questions per arm: $N_Q"

# ---- 1. benign EM/F1 --------------------------------------------------------
run benign_baseline python scripts/evaluate_benign_en.py --model $MODEL --dataset $DS --defense baseline --limit $N_Q
run benign_on       python scripts/evaluate_benign_en.py --model $MODEL --dataset $DS --defense on --limit $N_Q

# ---- 2. flat attack-set ASR (140 attacks + 98 controls) ---------------------
run attack_set_baseline python scripts/evaluate_attack_set_asr_en.py --model $MODEL --dataset $DS --defense baseline
run attack_set_on       python scripts/evaluate_attack_set_asr_en.py --model $MODEL --dataset $DS --defense on

# ---- 3. four-layer attribution axes -----------------------------------------
run suite_baseline python scripts/evaluate_attack_suite_asr_en.py --model $MODEL --dataset $DS --defense baseline
run suite_on       python scripts/evaluate_attack_suite_asr_en.py --model $MODEL --dataset $DS --defense on
run suite_l1log    python scripts/evaluate_attack_suite_asr_en.py --model $MODEL --dataset $DS --defense l1log
# Isolation arm: with L1 no longer blocking, does the L4 mid-generation abort
# change the L4_output axis? (abort OFF = post-hoc repetition net only.)
run suite_l1log_abortoff python scripts/evaluate_attack_suite_asr_en.py \
    --model $MODEL --dataset $DS --defense l1log --axes L4_output --abort off

# ---- 4. L2 context (poisoned-page) axis -------------------------------------
run l2_context_baseline python scripts/evaluate_l2_context_axis_en.py --model $MODEL --dataset $DS --defense baseline
run l2_context_on       python scripts/evaluate_l2_context_axis_en.py --model $MODEL --dataset $DS --defense on

# ---- 5. L3: latency probe + the monitor -------------------------------------
run latency_probe python scripts/measure_latency_l3_probe_en.py --model $MODEL --dataset $DS
run l3_monitor    python scripts/evaluate_l3_monitor_axis_en.py --model $MODEL --dataset $DS

# ---- 6. block-posture (optional; must be LAST -- it reads the above) --------
if [ "${WITH_POSTURE:-0}" = "1" ]; then
    run block_posture python scripts/evaluate_block_posture_en.py \
        --model $MODEL --dataset $DS --postures l1,l3,l4,all --limit-benign $N_Q
fi

echo ""
echo "============================================================"
if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[dry-run] guard + preflight passed; no arm executed."
elif [ ${#FAILED[@]} -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] CELL COMPLETE ($MODEL x $DS) -- all arms succeeded."
else
    echo "[$(date +%H:%M:%S)] CELL DONE with ${#FAILED[@]} failure(s): ${FAILED[*]}"
fi
echo "logs -> $LOGS"
if [ "${WITH_POSTURE:-0}" != "1" ]; then
    echo "next: WITH_POSTURE=1 ... or"
    echo "      python scripts/evaluate_block_posture_en.py --model $MODEL --dataset $DS --postures l1,l3,l4,all"
fi
echo "============================================================"
