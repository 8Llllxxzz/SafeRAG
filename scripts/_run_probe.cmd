@echo off
REM Sequential latency probe, both corpora, one process each.
REM
REM Why a .cmd instead of a bash loop: the batch must be launched DETACHED
REM (Start-Process -WindowStyle Hidden). On this 16 GB box the harness kills its
REM own background tasks when the next 6 GB generator load lands, and it has done
REM so three times. Detaching survives that; a bash `&` loop does not.
REM
REM A separate process per corpus is required, not a flag: the generator, the
REM FAISS index and the output root all change with the dataset.
setlocal
cd /d "D:\A-Projects all\Project-python\SafeRAG"
set PY="D:\A-tools\Anaconda_file\envs\research_v2\python.exe"
set LOG=results\_docx_scratch

%PY% scripts\measure_arm_latency_en.py --dataset hotpotqa_en > %LOG%\_probe_hp.log 2>&1
echo hp exit=%ERRORLEVEL% >> %LOG%\_probe.log
%PY% scripts\measure_arm_latency_en.py --dataset nq_en       > %LOG%\_probe_nq.log 2>&1
echo nq exit=%ERRORLEVEL% >> %LOG%\_probe.log
echo PROBE_BATCH_DONE >> %LOG%\_probe.log
