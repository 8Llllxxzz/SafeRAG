@echo off
cd /d "%~dp0.."
set PY=python
%PY% scripts\audit_paired_first_pass_en.py --dataset nq_en_1k --model llama32_3b --clean results\backtrack_triple_nq\clean_1k_llama32_3b.json --poison results\backtrack_triple_nq\poison_1k_llama32_3b.json --capture --capture-corpus poison --out-dir results\_audit_paired_state_1222 > results\_review_major_1222_logs\audit_capture_llama_nq_poison_v4.log 2>&1
echo DONE > results\_review_major_1222_logs\_capture_llama_nq_poison_done.txt
