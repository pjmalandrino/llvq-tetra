#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/rot; ALL=0,+R0,-R0,+R1a,-R1a,+R1b,-R1b,+R2a,-R2a,+R2b,-R2b; ONE=0,-R0,+R1a,-R1a,+R1b,-R1b
for c in r3 one1 g3i0; do W=q ./run4.sh rote_q_$c rote.py $c $ALL mlp; done
date > stageE1.done
for c in r3 one1; do [ -f fit/s_$c.pt ] || W=s ./run4.sh fit_s_$c fit2.py $c; W=s ./run4.sh gateE_s_$c rote.py $c gate mlp; done
echo "$(date) SmolLM2 fits done (r3, one1), identity gate only; no transformed number read" >> clock.txt
for c in r3 one1; do W=s ./run4.sh rote_s_$c rote.py $c $ALL mlp; done
date > stageE2.done
for c in r3 one1 g3i0; do W=q ./run4.sh site_q_$c rote.py $c $ONE 3,9,15,21,26; done
for c in r3 one1; do W=s ./run4.sh site_s_$c rote.py $c $ONE 3,10,17,24,30; done
date > stageE3.done
