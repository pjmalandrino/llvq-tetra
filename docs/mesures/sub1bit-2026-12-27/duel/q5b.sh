#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
while kill -0 $(cat q4.pid) 2>/dev/null; do sleep 2; done
NW=8 ./run.sh ppl_q ppl.py q r3x1.0,g3i0,g3s0,r4x1.0,g4i0,g4s0
rm -rf w/q_g3* w/q_g4*
NW=8 ./run.sh levels_s levels.py s r3x1.0,r4x1.0,r5x1.0
for k in g4i0 g3i0 g4s0 g3s0; do ./run.sh ${k}_s gq2.py s $k w/s_$k; done
date > q5.done
