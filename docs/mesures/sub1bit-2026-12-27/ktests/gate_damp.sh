#!/bin/bash
# gate_damp.sh: when damping 1's held-out KL before the global stage is known, stop queue_damp.sh (by PID) if it is not under 1.25807.
cd $HOME/llvq-sub1bit-runs/ktests; q=$(cat queue_damp.pid); L=../DAMP1_Q06_b1.0_g512.log
while kill -0 $q 2>/dev/null; do
  k=$(grep -h "step 0: held-out KL" $L 2>/dev/null | sed -E 's/.*held-out KL ([0-9.]+).*/\1/')
  if [ -n "$k" ]; then
    if awk "BEGIN{exit !($k < 1.25807)}"; then echo "$(date) KL $k is lower: damping 10 runs"
    elif ps -o command= -p $q | grep -q queue_damp.sh && [ ! -e ../DAMP10_Q06_b1.0 ]; then kill $q; echo "$(date) KL $k is not lower: queue PID $q stopped, damping 10 cancelled"
    else echo "$(date) KL $k is not lower but the queue could not be stopped safely"; fi
    break
  fi; sleep 3
done
while [ -z "$(grep 'END.*DAMP1_Q06_b1.0_g512' ../lanes.log)" ] && ! grep -q "END rc=[1-9].* DAMP1_Q06" ../lanes.log; do sleep 5; done
sleep 5; kill -0 $q 2>/dev/null && echo "queue still alive"; date; grep -h perplexity $L; tail -3 ../lanes.log; ls -d ../DAMP*
