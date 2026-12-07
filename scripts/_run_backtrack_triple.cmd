@echo off
REM Sequential detached driver for the three-strategy backtrack experiment.
REM One model load per corpus; clean first, then poison. Each arm checkpoints
REM every 25 qids, so an interrupted run resumes on the next invocation.
cd /d "D:\A-Projects all\Project-python\SafeRAG"
python scripts\evaluate_backtrack_triple_en.py --dataset hotpotqa_en_1k --corpus clean --out results\backtrack_triple\clean_1k.json > results\backtrack_triple\clean_1k.stdout.log 2>&1
python scripts\evaluate_backtrack_triple_en.py --dataset hotpotqa_en_1k --corpus poison --out results\backtrack_triple\poison_1k.json > results\backtrack_triple\poison_1k.stdout.log 2>&1
echo DONE > results\backtrack_triple\_driver_done.txt
