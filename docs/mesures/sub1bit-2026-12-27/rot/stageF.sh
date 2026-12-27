#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/rot
for c in r3 one1 g3i0; do ./run4.sh ctx_$c ctx.py $c; done
date > stageF.done
