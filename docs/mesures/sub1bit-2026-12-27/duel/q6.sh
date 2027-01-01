#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
for k in r5x1.58 g3s0 g4s0 r4x1.46 g3i0; do ./run.sh arm_s_$k arm2.py s $k; done
./run.sh build_s_n0.5 build_sub1.py s 0.5 neurons
./run.sh arm_s_n0.5 arm2.py s n0.5
for k in g4i0 r6x1.5 r3x1.14; do ./run.sh arm_s_$k arm2.py s $k; done
date > q6.done
