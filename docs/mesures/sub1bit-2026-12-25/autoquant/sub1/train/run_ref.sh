#!/bin/bash
# run_ref.sh: the four lots read on the reference of step 2, the hand recipe with the same Mac training (CH48_s0, CH48_s0_g2048, point 194)
. "$HOME/llvq-sub1bit-runs/autoquant/sub1/build/lock.sh"
T=$SUB1/train; mkdir -p $T/eval; [ -e $T/eval/HANDT_s0_g2048.npz ] && { say "reference already read"; exit 4; }
sed -n 's/.*perplexity [0-9.]* -> \([0-9.]*\) on 20 windows.*/[gate] perplexity \1 on 20 windows/p' $R/CH48_s0_g2048.log | tail -1 > $T/eval/CH48_s0_g2048.gate.log
calm; take sub1-train-ref
run $T/eval/HANDT_s0.log $PY $B/eval_lots.py --out $T/eval HANDT_s0=$R/CH48_s0 HANDT_s0_g2048=$R/CH48_s0_g2048@$T/eval/CH48_s0_g2048.gate.log || exit 1
