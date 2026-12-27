#!/bin/bash
# usage: run.sh logname script args...
cd /Users/pjmalandrino/llvq-sub1bit-runs/rot; L=log/$1.log; shift; date >> $L; for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS VECLIB_MAXIMUM_THREADS; do export $v=4; done
THREADS=4 DEV=cpu PYTHONDONTWRITEBYTECODE=1 nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python "$@" >> $L 2>&1; echo "rc=$? $(date)" >> $L
