#!/bin/bash
# run_train.sh NAME TABLE.json [SEED]: step 2 on the Mac. One arm built from its table WITH the Mac training of
# rcompile_ch.sh (point 194: --steps0 128 --steps 192, then sink_global.py, 2,048 steps on 2,048 windows), then
# read on the four lots after each stage. Output: train/arms/NAME_sSEED(.log), NAME_sSEED_g2048(.log), train/eval/.
# Validation only: the test split is NOT read; build/cache holds no test ids.
. "$HOME/llvq-sub1bit-runs/autoquant/sub1/build/lock.sh"
[ $# -ge 2 ] || { echo "usage: run_train.sh NAME TABLE.json [SEED]"; exit 2; }
T=$SUB1/train; s=${3:-0}; n=$1_s$s; O=$T/arms/$n; G=${O}_g2048; mkdir -p $T/arms $T/eval
MODEL=Qwen/Qwen3-0.6B-Base; REV=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit
main=$(cat "$HOME/.cache/huggingface/hub/models--${MODEL//\//--}/refs/main")
[ "$main" = "$REV" ] || { say "cache main is $main, not $REV"; exit 3; }
[ -e "$O" ] || [ -e "$G" ] && { say "$O or $G exists"; exit 4; }
[ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge 10 ] || { say "less than 10 GB free: stop"; exit 6; }
cd $W || exit 5
calm; take "sub1-train-$n"
# block stage: the options of the zero-step arms, the two step counts replaced by those of rcompile_ch.sh (the last value wins)
run $O.log $PY $B/recipe_alloc.py --alloc "$2" "${OPTS[@]}" --steps0 128 --steps 192 --seed $s --out $O || exit 1
grep -h "\] perplexity" $O.log
# global stage: the line of rcompile_ch.sh, the cache being build/cache (same ids, checked by cmp)
run $G.log $PY $R/ideas/sink/sink_global.py --device mps --cache $B/cache --threads 4 --out $G --model $MODEL --seed $s \
  --eval-windows 20 --eval-split validation --save-recon --windows 2048 --holdout 16 --steps 2048 --log-every 256 --recon $O/recon || exit 2
grep -h "perplexity" $G.log | tail -1
# the evaluator's gate wants a "] perplexity X on 20 windows" line: the global stage prints "A -> B", so B is copied to a side file
sed -n 's/.*perplexity [0-9.]* -> \([0-9.]*\) on 20 windows.*/[gate] perplexity \1 on 20 windows/p' $G.log | tail -1 > $G.gate.log
run $T/eval/$n.log $PY $B/eval_lots.py --out $T/eval ${n}=$O ${n}_g2048=$G@$G.gate.log || exit 1
