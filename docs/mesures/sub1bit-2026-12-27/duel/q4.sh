#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
while kill -0 $(cat q3.pid) 2>/dev/null; do sleep 2; done
for k in r5x1.42 g4i0 g4s0 r4x1.53 g3i0 g3s0 r6x1.29 r3x1.5; do ./run.sh arm_q_$k arm2.py q $k; done
date > q4.done
