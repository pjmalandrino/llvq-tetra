#!/bin/bash
# carto_night.sh <pid>: wait for the stacked run (its launcher's pid), then the container map of the 0.6B, then of the 1.7B.
# Untrained splices only; train-split windows; the test split is never opened. Resumable: rerun the same line.
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 "$1" 2>/dev/null; do sleep 30; done
cd $W || exit 2
echo "$(date '+%F %T') START carto 0.6B (gpu)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/carto.py --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --device mps --threads 10 > $R/carto/map06.log 2>&1
echo "$(date '+%F %T') END rc=$? carto 0.6B" >> $R/lanes.log
echo "$(date '+%F %T') START carto 1.7B (gpu)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/carto.py --model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --device mps --threads 10 > $R/carto/map17.log 2>&1
echo "$(date '+%F %T') END rc=$? carto 1.7B" >> $R/lanes.log
