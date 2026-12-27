#!/bin/bash
# queue_damp.sh: waits for run A (its PID), then damping 1, then damping 10. Stops at the first failure.
cd $HOME/llvq-sub1bit-runs/ktests || exit 1
while kill -0 $(cat stackA.pid) 2>/dev/null; do sleep 10; done
grep -q "perplexity .* -> " ../CH48_s0_g2048.log || { echo "run A did not finish"; exit 2; }
nice -n 10 ./k_damp.sh 1 > damp1.out 2>&1 || exit 3
nice -n 10 ./k_damp.sh 10 > damp10.out 2>&1 || exit 4
