#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
./run.sh gptqa8 gptq_all.py q T 8; ./run.sh gatea8 gate.py q T gptqa8 rtn3; echo done > q3.done
