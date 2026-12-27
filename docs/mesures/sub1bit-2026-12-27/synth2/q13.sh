#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; set -e
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh build_g2 build_g2.py
./run.sh predG_neurons2 pred3.py q G neurons
echo done > q13.done
