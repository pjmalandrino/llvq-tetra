#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
while kill -0 $(cat q6.pid) 2>/dev/null; do sleep 2; done
./run.sh ppl_s ppl2.py s r3x1.0,g3i0,g3s0,r4x1.0,g4i0,g4s0
rm -rf w/s_*
./run.sh build_q_n0.5 build_sub1.py q 0.5 neurons
./run.sh arm_q_n0.5 arm2.py q n0.5
rm -rf w/q_n0.5
for k in g3i1 g3s1; do ./run.sh ${k}_q gq2.py q $k w/q_$k; ./run.sh arm_q_$k arm2.py q $k; done
./run.sh ppl_q2 ppl2.py q r3x1.0,g3i1,g3s1,r4x1.0
rm -rf w/q_*
date > q7.done
./run.sh g3s0_l gq2.py l g3s0 w/l_g3s0
for k in r5x1.5 g3s0 r4x1.5; do [ $(date +%H%M) -lt 0728 ] && ./run.sh arm_l_$k arm2.py l $k; done
date > q7l.done
