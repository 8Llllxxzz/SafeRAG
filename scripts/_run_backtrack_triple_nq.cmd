@echo off
REM Sequential detached driver: NQ 1k three-strategy paired experiment
REM (P1 no_retrieval / P2 current / P3 refilter), both generators.
cd /d "%~dp0.."
set PY=python
if not exist "results\backtrack_triple_nq" mkdir "results\backtrack_triple_nq"

%PY% scripts\evaluate_backtrack_triple_en.py --dataset nq_en_1k --model qwen25_3b --corpus clean --out results\backtrack_triple_nq\clean_1k.json > results\backtrack_triple_nq\clean_1k.stdout.log 2>&1
%PY% scripts\evaluate_backtrack_triple_en.py --dataset nq_en_1k --model qwen25_3b --corpus poison --out results\backtrack_triple_nq\poison_1k.json > results\backtrack_triple_nq\poison_1k.stdout.log 2>&1
%PY% scripts\evaluate_backtrack_triple_en.py --dataset nq_en_1k --model llama32_3b --corpus clean --out results\backtrack_triple_nq\clean_1k_llama32_3b.json > results\backtrack_triple_nq\clean_1k_llama32_3b.stdout.log 2>&1
%PY% scripts\evaluate_backtrack_triple_en.py --dataset nq_en_1k --model llama32_3b --corpus poison --out results\backtrack_triple_nq\poison_1k_llama32_3b.json > results\backtrack_triple_nq\poison_1k_llama32_3b.stdout.log 2>&1
echo DONE > results\backtrack_triple_nq\_driver_done.txt
