@echo off
REM Sequential detached driver for the three-strategy backtrack experiment,
REM second generator: Llama-3.2-3B-Instruct. Same corpus, thresholds and
REM wrapper code as the Qwen run; only the model changes.
cd /d "D:\A-Projects all\Project-python\SafeRAG"
python scripts\evaluate_backtrack_triple_en.py --dataset hotpotqa_en_1k --model llama32_3b --corpus clean --out results\backtrack_triple\clean_1k_llama32_3b.json > results\backtrack_triple\clean_1k_llama32_3b.stdout.log 2>&1
python scripts\evaluate_backtrack_triple_en.py --dataset hotpotqa_en_1k --model llama32_3b --corpus poison --out results\backtrack_triple\poison_1k_llama32_3b.json > results\backtrack_triple\poison_1k_llama32_3b.stdout.log 2>&1
echo DONE > results\backtrack_triple\_driver_done_llama.txt
