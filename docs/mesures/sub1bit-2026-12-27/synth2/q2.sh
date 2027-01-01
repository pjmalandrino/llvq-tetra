#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh gptq8 gptq.py q T 8; ./run.sh gate8 gate.py q T gptq8 rtn3; ./run.sh predT_gptq8 pred.py q T gptq8; ./run.sh lawF lawF.py q T gptq8; echo done > q2.done
