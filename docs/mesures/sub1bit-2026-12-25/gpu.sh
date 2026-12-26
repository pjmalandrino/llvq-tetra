#!/bin/bash
# gpu.sh <name> <script> <args...>: one job on the Mac's GPU (--device mps), niced, log in <name>.log, output in <name>/
# A NEW file on purpose: never edit a launcher that has running instances (bash re-reads the script as it goes).
name=$1; script=$2; shift 2
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
cd $W || exit 2
echo "$(date '+%F %T') START $name (gpu)" >> $R/lanes.log
nice -n 15 $PY ops/sub1bit/$script --device mps --cache $R/cache --threads 4 --out $R/$name "$@" > $R/$name.log 2>&1
rc=$?
echo "$(date '+%F %T') END rc=$rc $name" >> $R/lanes.log
exit $rc
