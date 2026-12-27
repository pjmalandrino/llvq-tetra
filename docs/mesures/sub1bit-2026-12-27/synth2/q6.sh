#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
./run.sh cN cN3.py q R rtn3; rm -f w/common_R.pt
./run.sh scan scan.py q G rtn4,rtn3,rtn5
./run.sh predG_rtn4 pred3.py q G rtn4 savecommon; ./run.sh predG_rtn35 pred3.py q G rtn3,rtn5
./run.sh lawF lawF3.py q G rtn3,rtn4,rtn5
echo done > q6.done
