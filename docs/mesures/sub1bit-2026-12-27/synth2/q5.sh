#!/bin/bash
# c_N on the scored trained arms (post hoc), then the twin: predictions only
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
./run.sh cN cN.py q T rtn2,rtn3,rtn4,neurons,product,gaus,gptqh8
rm -f w/common_T.pt
./run.sh predR_rtn3 pred.py q R rtn3 savecommon; ./run.sh predR_rtn24 pred.py q R rtn2,rtn4
./run.sh lawF lawF.py q R rtn3,rtn2,rtn4
./run.sh build_r build_r.py
echo done > q5.done
