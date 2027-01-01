#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
while kill -0 $(cat q2.pid) 2>/dev/null; do sleep 2; done
for k in g3i0 g4s0 g3s0; do ./run.sh ${k}_q gq2.py q $k w/q_$k; done
./run.sh g3s0_i_c4b gq2.py i g3s0 w/i_g3s0_c4 0 128 cache/c4_i.pt
sed 's/from gq import/from gq2 import/' gate.py > gate2.py
./run.sh gate_i_c4b gate2.py i w/i_g3s0_c4 i_seq_c4
rm -rf w/i_g3s0_c4
date > q3.done
