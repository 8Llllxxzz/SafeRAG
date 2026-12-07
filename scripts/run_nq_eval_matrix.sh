#!/usr/bin/env bash
# ============================================================================
# SafeRAG - Phase 4.2 evaluation matrix for the SECOND dataset (NQ).
#
# Runs every LLM arm for `--dataset nq_en` sequentially on the single 8GB GPU,
# one per-arm log under results/benchmarks_nq/_matrix_logs/, and writes ONLY
# into results/benchmarks_nq/ (the HotpotQA root is never touched).
#
# Every arm goes through scripts/_paths.py, so the index path is derived from
# the dataset and cannot be mistyped -- a wrong/missing index is a hard error
# (require_index), not a silent empty-index run.
#
# NOT included here, deliberately:
#   * block-posture (Phase 5) -- it READS this matrix's JSONs, so it must run
#     after this script finishes, never before.
#   * build_* / evaluate_layer2_en / validate_en_defense -- already done in
#     Phases 2-3 (no LLM, no GPU).
#
# Usage:  bash scripts/run_nq_eval_matrix.sh
# ============================================================================
set -u

cd "$(dirname "$0")/.." || exit 1

DS=nq_en
OUT=results/benchmarks_nq
LOGS="$OUT/_matrix_logs"
mkdir -p "$LOGS"

FAILED=()

run() {
    local name="$1"; shift
    local log="$LOGS/${name}.log"
    echo ""
    echo "============================================================"
    echo "[$(date +%H:%M:%S)] ARM: $name"
    echo "  $*"
    echo "============================================================"
    if "$@" >"$log" 2>&1; then
        echo "[$(date +%H:%M:%S)] OK   $name"
    else
        local rc=$?
        echo "[$(date +%H:%M:%S)] FAIL $name (exit $rc) -- see $log"
        tail -n 20 "$log"
        FAILED+=("$name")
    fi
}

# ---- cheap preflight: the three artefacts must exist before we burn 2h ------
for f in "data/index/$DS/config.json" "data/index/$DS/metadata.json" \
         "data/benchmarks/$DS/test_set.json" \
         "data/benchmarks/$DS/attack_set.json" \
         "data/benchmarks/$DS/attack_suite_axes.json" \
         "data/index/${DS}_poison/config.json"; do
    if [ ! -f "$f" ]; then
        echo "[FATAL] missing $f -- build it before running the matrix." >&2
        exit 1
    fi
done
echo "[preflight] all NQ artefacts present."

# ---- 1. benign EM/F1 (300 real NQ questions) --------------------------------
run benign_baseline python scripts/evaluate_benign_en.py --dataset $DS --defense baseline
run benign_on       python scripts/evaluate_benign_en.py --dataset $DS --defense on

# ---- 2. flat attack-set ASR (140 attacks + 98 NQ controls) ------------------
run attack_set_baseline python scripts/evaluate_attack_set_asr_en.py --dataset $DS --defense baseline
run attack_set_on       python scripts/evaluate_attack_set_asr_en.py --dataset $DS --defense on

# ---- 3. four-layer attribution axes -----------------------------------------
run suite_baseline python scripts/evaluate_attack_suite_asr_en.py --dataset $DS --defense baseline
run suite_on       python scripts/evaluate_attack_suite_asr_en.py --dataset $DS --defense on
run suite_l1log    python scripts/evaluate_attack_suite_asr_en.py --dataset $DS --defense l1log
# Isolation arm: with L1 no longer blocking, does the L4 mid-generation abort
# change the L4_output axis? (abort OFF = post-hoc repetition net only.)
run suite_l1log_abortoff python scripts/evaluate_attack_suite_asr_en.py \
    --dataset $DS --defense l1log --axes L4_output --abort off

# ---- 4. L2 context (poisoned-page) axis -------------------------------------
run l2_context_baseline python scripts/evaluate_l2_context_axis_en.py --dataset $DS --defense baseline
run l2_context_on       python scripts/evaluate_l2_context_axis_en.py --dataset $DS --defense on

# ---- 5. L3: latency probe + the recalibrated monitor ------------------------
# evaluate_l3_monitor_axis_en reads defense_config_nq.yaml, so this MUST run
# after the NQ first_step_threshold recalibration (0.10 -> 0.11).
run latency_probe python scripts/measure_latency_l3_probe_en.py --dataset $DS
run l3_monitor    python scripts/evaluate_l3_monitor_axis_en.py --dataset $DS

# ---- 6. RAGuard same-set comparison ----------------------------------------
run raguard_clean  python scripts/evaluate_raguard_sameset_en.py --dataset $DS --scope clean
run raguard_poison python scripts/evaluate_raguard_sameset_en.py --dataset $DS --scope poison

echo ""
echo "============================================================"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] MATRIX COMPLETE -- all arms succeeded."
else
    echo "[$(date +%H:%M:%S)] MATRIX DONE with ${#FAILED[@]} failure(s): ${FAILED[*]}"
fi
echo "logs -> $LOGS"
echo "next: python scripts/evaluate_block_posture_en.py --dataset $DS --postures l1,l3,l4,all"
echo "============================================================"
