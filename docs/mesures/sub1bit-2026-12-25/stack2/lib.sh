# sourced by the launchers; command lines of rcurve.sh / rfloor.sh, out folder stack2
export PYTHONDONTWRITEBYTECODE=1
MODEL=Qwen/Qwen3-0.6B-Base; REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
R=$HOME/llvq-sub1bit-runs; S=$R/stack2
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
[ "$(cat "$HOME/.cache/huggingface/hub/models--${MODEL//\//--}/refs/main")" = "$REV" ] || { echo "cache main is not $REV"; exit 3; }
cd $W || exit 5
job() { local name=$1 script=$2; shift 2
  [ -e $S/$name/result.json ] && [ -e $S/$name.log ] && { echo "$name exists"; return 4; }
  echo "$(date '+%F %T') START $name" >> $S/lanes.log
  nice -n 15 $PY $script --device mps --cache $R/cache --threads 4 --out $S/$name --model $MODEL --seed 0 "$@" > $S/$name.log 2>&1
  local rc=$?; echo "$(date '+%F %T') END rc=$rc $name" >> $S/lanes.log; return $rc; }
block() { local n=$1 b=$2 script=$3; shift 3
  job $n $script "$@" --revision $REV --bpw $b --product-word 48 --metric --ls-down --dose --fp-ppl \
  --eval-windows 20 --eval-split validation --loss-windows 2 --firsts 2048 --firsts-batch 64 --firsts-weight 1.0 --save-recon \
  --calib 64 --holdout 4 --steps0 8 --steps 12; }
glob() { job $1 $R/ideas/sink/sink_global.py --eval-windows 20 --eval-split validation --save-recon \
  --windows 512 --holdout 16 --steps 512 --log-every 64 --recon $2; }
