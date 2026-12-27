#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/shuffle
while kill -0 $(cat blind1.pid) 2>/dev/null; do sleep 3; done
for c in r3 g3i0; do ./run.sh probe2_d_$c probe2.py d $c; done
date > extra2.done
