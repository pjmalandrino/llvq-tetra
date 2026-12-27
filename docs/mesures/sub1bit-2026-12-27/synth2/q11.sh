#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh fa_fixed fa4.py q neurons
./run.sh lawE_fixed lawE4.py q T neurons
./run.sh lawF_fixed lawF4.py q T neurons,product,mirror,gaus
./run.sh cN_fixed cN4.py q T neurons
./run.sh cN cN3.py q G rtn2,rtn3,rtn4
./run.sh build_g build_g.py
./run.sh predG_neurons pred3.py q G neurons
echo done > q11.done
