#!/bin/bash
# rcompile_ch.sh <seed>: rcompile.sh with value channels in v and o, at 0.973 b/w, stacked budget, on the Mac's GPU.
# block stage:  recipe_ch.py --channels: S found by itself, stored first position, neurons in the MLP, products in q and k
# global stage: sink_global.py, 2,048 steps on 2,048 windows. Validation only: the test split is NOT read here.
s=${1:?usage: rcompile_ch.sh <seed>}
MODEL=Qwen/Qwen3-0.6B-Base; REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
R=$HOME/llvq-sub1bit-runs; n=CH48_s$s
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

job $n $W/ops/sub1bit/recipe_ch.py --channels --revision $REV --bpw 0.973 --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 128 --holdout 4 --steps0 128 --steps 192 || exit 1
job ${n}_g2048 $R/ideas/sink/sink_global.py --eval-windows 20 --eval-split validation --save-recon \
  --windows 2048 --holdout 16 --steps 2048 --log-every 256 --recon $R/$n/recon || exit 2
