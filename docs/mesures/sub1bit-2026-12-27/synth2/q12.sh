#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh swap swap.py q; echo done > q12.done
