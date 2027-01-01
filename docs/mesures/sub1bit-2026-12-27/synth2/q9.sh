#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh pa_T_gptqh8 pa3.py q T gptqh8
./run.sh pa_G_rtn2 pa3.py q G rtn2
./run.sh lawE lawE.py q T rtn2,rtn3,rtn4,gptqh8,neurons
./run.sh fa fa.py q gptqh8,neurons
./run.sh cN cN3.py q G rtn2,rtn3,rtn4
rm -f w/common_G.pt w/fits/v3_T_rtn2.pt
./run.sh build_g build_g.py
./run.sh predG_neurons pred3.py q G neurons
echo done > q9.done
