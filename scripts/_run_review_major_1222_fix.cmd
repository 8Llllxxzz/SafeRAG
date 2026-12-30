@echo off
REM Fix pass: corrected 100-sample counterfactual, fixed e2e 18, and HP capture.
cd /d "%~dp0.."
set PY=python
set LOG=results\_review_major_1222_logs
if not exist "%LOG%" mkdir "%LOG%"

%PY% scripts\counterfactual_addendum_88_en.py --model qwen25_3b --out-dir results\_counterfactual_addendum_1222 > %LOG%\counterfactual_qwen_v2.log 2>&1
%PY% scripts\counterfactual_addendum_88_en.py --model llama32_3b --out-dir results\_counterfactual_addendum_1222 > %LOG%\counterfactual_llama_v2.log 2>&1
%PY% scripts\evaluate_18_evasion_e2e_en.py --model qwen25_3b --out-dir results\_t3_18_e2e_1222 > %LOG%\e2e_18_qwen_v2.log 2>&1
%PY% scripts\evaluate_18_evasion_e2e_en.py --model llama32_3b --out-dir results\_t3_18_e2e_1222 > %LOG%\e2e_18_llama_v2.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset hotpotqa_en_1k --model qwen25_3b --clean results\backtrack_triple\clean_1k.json --poison results\backtrack_triple\poison_1k.json --capture --out-dir results\_audit_paired_state_1222 > %LOG%\audit_capture_qwen_hp_v2.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset hotpotqa_en_1k --model llama32_3b --clean results\backtrack_triple\clean_1k_llama32_3b.json --poison results\backtrack_triple\poison_1k_llama32_3b.json --capture --out-dir results\_audit_paired_state_1222 > %LOG%\audit_capture_llama_hp_v2.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset nq_en_1k --model qwen25_3b --clean results\backtrack_triple_nq\clean_1k.json --poison results\backtrack_triple_nq\poison_1k.json --offline-only --out-dir results\_audit_paired_state_1222 > %LOG%\audit_offline_qwen_nq_v2.log 2>&1
%PY% scripts\audit_paired_first_pass_en.py --dataset nq_en_1k --model llama32_3b --clean results\backtrack_triple_nq\clean_1k_llama32_3b.json --poison results\backtrack_triple_nq\poison_1k_llama32_3b.json --offline-only --out-dir results\_audit_paired_state_1222 > %LOG%\audit_offline_llama_nq_v2.log 2>&1
echo DONE > results\_review_major_1222_logs\_fix_done.txt
