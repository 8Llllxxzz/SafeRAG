@echo off
REM Sequential detached driver for the 2026-12-22 reviewer-major supplement tasks.
cd /d "%~dp0.."
set PY=python
if not exist "results\_review_major_1222_logs" mkdir "results\_review_major_1222_logs"
set LOG=results\_review_major_1222_logs

%PY% scripts\counterfactual_addendum_88_en.py --model qwen25_3b --out-dir results\_counterfactual_addendum_1222 > %LOG%\counterfactual_qwen.log 2>&1
%PY% scripts\counterfactual_addendum_88_en.py --model llama32_3b --out-dir results\_counterfactual_addendum_1222 > %LOG%\counterfactual_llama.log 2>&1
%PY% scripts\evaluate_18_evasion_e2e_en.py --model qwen25_3b --out-dir results\_t3_18_e2e_1222 > %LOG%\e2e_18_qwen.log 2>&1
%PY% scripts\evaluate_18_evasion_e2e_en.py --model llama32_3b --out-dir results\_t3_18_e2e_1222 > %LOG%\e2e_18_llama.log 2>&1
%PY% scripts\evaluate_fresh_l3_calibration_en.py --model qwen25_3b --corpus hotpotqa > %LOG%\fresh_calib_qwen_hp.log 2>&1
%PY% scripts\evaluate_fresh_l3_calibration_en.py --model qwen25_3b --corpus nq > %LOG%\fresh_calib_qwen_nq.log 2>&1
%PY% scripts\evaluate_fresh_l3_calibration_en.py --model llama32_3b --corpus hotpotqa > %LOG%\fresh_calib_llama_hp.log 2>&1
%PY% scripts\evaluate_fresh_l3_calibration_en.py --model llama32_3b --corpus nq > %LOG%\fresh_calib_llama_nq.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset hotpotqa_en_1k --model qwen25_3b --clean results\backtrack_triple\clean_1k.json --poison results\backtrack_triple\poison_1k.json --capture --out-dir results\_audit_paired_state_1222 > %LOG%\audit_capture_qwen_hp.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset nq_en_1k --model qwen25_3b --clean results\backtrack_triple_nq\clean_1k.json --poison results\backtrack_triple_nq\poison_1k.json --capture --out-dir results\_audit_paired_state_1222 > %LOG%\audit_capture_qwen_nq.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset hotpotqa_en_1k --model llama32_3b --clean results\backtrack_triple\clean_1k_llama32_3b.json --poison results\backtrack_triple\poison_1k_llama32_3b.json --capture --out-dir results\_audit_paired_state_1222 > %LOG%\audit_capture_llama_hp.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset nq_en_1k --model llama32_3b --clean results\backtrack_triple_nq\clean_1k_llama32_3b.json --poison results\backtrack_triple_nq\poison_1k_llama32_3b.json --capture --out-dir results\_audit_paired_state_1222 > %LOG%\audit_capture_llama_nq.log 2>&1
echo DONE > results\_review_major_1222_logs\_all_done.txt
