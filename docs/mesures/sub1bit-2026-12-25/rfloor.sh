#!/bin/bash
# rfloor.sh <arm> <seed>: rcurve.sh 1.0 <seed> with another way of writing the MLP, at the same total budget.
# Arms: ALL1, S3, MID, S2 (recipe_floor.py says what they are). REF is `rcurve.sh 1.0 <seed>` itself.
# Validation only: the test split is NOT read here. Lines to judge it by: floor_trained/LINES.md, written before any run.
a=${1:?usage: rfloor.sh <arm> <seed>}; s=${2:?usage: rfloor.sh <arm> <seed>}; b=1.0
case $a in ALL1|S3|MID|S2) ;; *) echo "arm $a: ALL1, S3, MID or S2"; exit 6;; esac
MODEL=Qwen/Qwen3-0.6B-Base; REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
R=$HOME/llvq-sub1bit-runs; n=FL_${a}_s$s
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python

# The global stage has no --revision and reads the cache's `main`: both stages must see the same model.
main=$(cat "$HOME/.cache/huggingface/hub/models--${MODEL//\//--}/refs/main")
[ "$main" = "$REV" ] || { echo "cache main is $main, not $REV"; exit 3; }
[ -e "$R/$n" ] && { echo "$R/$n exists"; exit 4; }
cd $W || exit 5

job() {   # job <name> <script> <args...>: as gpu.sh, for a script given by its full path
  local name=$1 script=$2; shift 2
  echo "$(date '+%F %T') START $name (gpu)" >> $R/lanes.log
  nice -n 15 $PY $script --device mps --cache $R/cache --threads 4 --out $R/$name --model $MODEL --seed $s "$@" > $R/$name.log 2>&1
  local rc=$?
  echo "$(date '+%F %T') END rc=$rc $name" >> $R/lanes.log
  return $rc
}

job $n $W/ops/sub1bit/recipe_floor.py --mlp-arm $a --revision $REV --bpw $b --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 64 --holdout 4 --steps0 8 --steps 12 || exit 1
job ${n}_g512 $R/ideas/sink/sink_global.py --eval-windows 20 --eval-split validation --save-recon \
  --windows 512 --holdout 16 --steps 512 --log-every 64 --recon $R/$n/recon || exit 2
