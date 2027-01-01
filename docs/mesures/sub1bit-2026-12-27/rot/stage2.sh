#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/rot
while kill -0 $(cat stage1.pid) 2>/dev/null; do sleep 3; done
for c in r3 g3i0 one1; do ./run.sh rot_$c rot.py $c R1a,R1b,R2a,R2b,R3a,R3b,R4a,R4b; done
date > stage2.done
for c in r3 g3i0 one1; do for w in att mlp; do ./run.sh rot_${c}_$w rot.py $c R1a,R1b,R2a,R2b,R3a,R3b $w; done; done
date > stage3.done
