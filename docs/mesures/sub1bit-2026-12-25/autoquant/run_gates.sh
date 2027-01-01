#!/bin/bash
# waits on the encoder's PID, then the CPU gates on non-evaluation data
cd /Users/pjmalandrino/llvq-sub1bit-runs/autoquant; PY=../venv/bin/python; export PYTHONDONTWRITEBYTECODE=1
while kill -0 $1 2>/dev/null; do sleep 5; done
tail -1 log/enc0.log; nice -n 10 $PY gate_build.py > log/gate_build.txt 2>&1; echo "gate_build rc=$?"; tail -8 log/gate_build.txt
OMP_NUM_THREADS=6 DEV=cpu nice -n 10 $PY bench.py dev > log/dev_cpu.txt 2>&1; echo "dev cpu rc=$?"; tail -40 log/dev_cpu.txt; date
