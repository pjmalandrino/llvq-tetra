#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/rot
for c in r3 g3i0 one1; do [ -f fit/$c.pt ] || ./run.sh fit_$c fit.py $c; ./run.sh gate_$c rot.py $c R0; done
./run.sh check_r3 check.py r3 R0 21
date > stage1.done
