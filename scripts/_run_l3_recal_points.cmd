@echo off
cd /d "%~dp0.."
set PY=python
set LOG=results\_review_major_1222_logs
%PY% scripts\evaluate_l3_recalibrated_points_en.py --dataset hotpotqa_en_1k --model qwen25_3b --taus 0.1718 0.3422 > %LOG%\recal_points_qwen_hp.log 2>&1
%PY% scripts\evaluate_l3_recalibrated_points_en.py --dataset nq_en_1k --model qwen25_3b --taus 0.1275 0.3943 > %LOG%\recal_points_qwen_nq.log 2>&1
%PY% scripts\evaluate_l3_recalibrated_points_en.py --dataset hotpotqa_en_1k --model llama32_3b --taus 0.1718 0.3422 > %LOG%\recal_points_llama_hp.log 2>&1
%PY% scripts\evaluate_l3_recalibrated_points_en.py --dataset nq_en_1k --model llama32_3b --taus 0.1275 0.3943 > %LOG%\recal_points_llama_nq.log 2>&1
echo DONE > results\_review_major_1222_logs\_recal_points_done.txt
