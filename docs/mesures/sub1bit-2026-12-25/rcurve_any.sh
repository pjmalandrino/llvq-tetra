#!/bin/bash
# rcurve_any.sh <model> <revision> <bpw> <seed>: one point of the quality-against-size curve of any model recipe_any.py reads,
# on the Mac's GPU (DEVICE=mps, THREADS=4 by default), with the budget and the options of rcurve.sh. Validation only: the test split is NOT read here.
# block stage: 56 steps a block on 64 windows. global stage: 512 steps on 512 windows. The first line refuses a model that is
# not read correctly, before anything is coded.
u="usage: rcurve_any.sh <model> <revision> <bpw> <seed>"
MODEL=${1:?$u}; REV=${2:?$u}; b=${3:?$u}; s=${4:?$u}
case $MODEL in      # short names of the outputs; any other model keeps its own
  HuggingFaceTB/SmolLM2-360M) short=SM ;;
  meta-llama/Llama-3.2-1B | unsloth/Llama-3.2-1B) short=LL1 ;;
  meta-llama/Llama-3.2-3B | unsloth/Llama-3.2-3B) short=LL3 ;;
  *) short=${MODEL##*/} ;;
esac
DEVICE=${DEVICE:-mps}; THREADS=${THREADS:-4}
R=$HOME/llvq-sub1bit-runs; n=${short}_b${b}_s$s
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
[ -d "$HOME/.cache/huggingface/hub/models--${MODEL//\//--}/snapshots/$REV" ] || { echo "$MODEL at $REV is not in the local cache"; exit 3; }
for d in $n ${n}_g512; do [ -e "$R/$d" ] && { echo "$R/$d exists"; exit 4; }; done
cd $W || exit 5

job() {   # job <name> <stage> <args...>
  local name=$1 stage=$2; shift 2
  echo "$(date '+%F %T') START $name ($DEVICE)" >> $R/lanes.log
  nice -n 15 $PY ops/sub1bit/recipe_any.py $stage --model $MODEL --revision $REV --device $DEVICE --cache $R/cache --threads $THREADS \
    --out $R/$name --seed $s "$@" > $R/$name.log 2>&1
  local rc=$?
  echo "$(date '+%F %T') END rc=$rc $name" >> $R/lanes.log
  return $rc
}

job $n blocks --bpw $b --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 64 --holdout 4 --steps0 8 --steps 12 || exit 1
job ${n}_g512 global --eval-windows 20 --eval-split validation --save-recon \
  --windows 512 --holdout 16 --steps 512 --log-every 64 --recon $R/$n/recon || exit 2
