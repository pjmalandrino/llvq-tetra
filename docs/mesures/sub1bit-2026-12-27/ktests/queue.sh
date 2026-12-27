#!/bin/bash
# queue.sh: S0, S, then K1, one after the other; stops at the first failure
cd $HOME/llvq-sub1bit-runs/ktests || exit 1
nice -n 10 ./k0.sh S0 0 > k0_S0.out 2>&1 || exit 2
nice -n 10 ./k0.sh S 0.857 > k0_S.out 2>&1 || exit 3
date > k0_done.txt
nice -n 10 ./k1_ch.sh 1.0 0 > k1_CH.out 2>&1 || exit 4
