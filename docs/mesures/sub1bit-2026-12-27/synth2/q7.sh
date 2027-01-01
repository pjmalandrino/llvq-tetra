#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
./run.sh predG_rtn2 pred3.py q G rtn2 savecommon; ./run.sh predG_rtn34 pred3.py q G rtn3,rtn4
./run.sh lawF lawF3.py q G rtn2,rtn3,rtn4
./run.sh build_g build_g.py
echo done > q7.done
