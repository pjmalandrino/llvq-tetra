#!/bin/bash
# lane.sh <name> <sandbox.py|global_tune.py> <args...>: one niced 4-thread job, log in <name>.log, output in <name>/
name=$1; script=$2; shift 2
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
cd $W || exit 2
echo "$(date '+%F %T') START $name" >> $R/lanes.log
dev=""; [ "$script" = "global_tune.py" ] && dev="--device mps"   # global stages run on the Mac's GPU since 15:35
nice -n 15 $PY ops/sub1bit/$script $dev --cache $R/cache --threads 4 --out $R/$name "$@" > $R/$name.log 2>&1
rc=$?
echo "$(date '+%F %T') END rc=$rc $name" >> $R/lanes.log
exit $rc
