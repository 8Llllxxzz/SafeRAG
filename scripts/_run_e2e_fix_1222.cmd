@echo off
cd /d "%~dp0.."
set PY=python
set LOG=results\_review_major_1222_logs
%PY% scripts\evaluate_18_evasion_e2e_en.py --model qwen25_3b --out-dir results\_t3_18_e2e_1222 > %LOG%\e2e_18_qwen_v3.log 2>&1
%PY% scripts\evaluate_18_evasion_e2e_en.py --model llama32_3b --out-dir results\_t3_18_e2e_1222 > %LOG%\e2e_18_llama_v3.log 2>&1
echo DONE > results\_review_major_1222_logs\_e2e_done.txt
