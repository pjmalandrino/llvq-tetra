#!/bin/bash
# map_smol.sh: container map of SmolLM2-360M on the Mac GPU, then blocks 0 to 4 with the first position restored.
# Step 5 of plan/METHOD-PLAN.md; the predictions were written first and must be the ones reported. Untrained splices on
# WikiText-2 train windows; the test split is never opened. Resumable: rerun the same line.
R=$HOME/llvq-sub1bit-runs; W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
SHA=a935fed9700fd1c94cc7dcc0c30fc1b44b61a0b82fa74ae39934583a30404cf5
echo "$SHA  $R/carto/PREDICTIONS-SmolLM2-360M.md" | shasum -a 256 -c - || { echo "the predictions changed: not launched"; exit 1; }
cd $W || exit 2
pass() {
  echo "$(date '+%F %T') START carto SmolLM2-360M $* (gpu)" >> $R/lanes.log
  nice -n 15 $PY ops/sub1bit/carto_any.py --model HuggingFaceTB/SmolLM2-360M --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 \
    --device mps --threads 10 "$@" >> $R/carto/mapsmol.log 2>&1
  local rc=$?
  echo "$(date '+%F %T') END rc=$rc carto SmolLM2-360M $*" >> $R/lanes.log
  return $rc
}
pass && pass --blocks 0-4 --no-float --restore-first
