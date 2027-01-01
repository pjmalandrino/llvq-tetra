#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/duel
while kill -0 $(cat q7.pid) 2>/dev/null; do sleep 2; done
rm -rf w/l_g3s0
go(){ [ $(date +%H%M) -lt $1 ]; }
go 0725 && { ./run.sh g3i0_l gq2.py l g3i0 w/l_g3i0; ./run.sh arm_l_g3i0 arm2.py l g3i0; rm -rf w/l_g3i0; }
for k in g3s1 g3i1; do go 0730 && { ./run.sh ${k}_s gq2.py s $k w/s_$k; ./run.sh arm_s_$k arm2.py s $k; }; done
rm -rf w/s_*
date > q8.done
