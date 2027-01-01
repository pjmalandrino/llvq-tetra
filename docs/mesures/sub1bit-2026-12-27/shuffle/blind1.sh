#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/shuffle
while kill -0 $(cat dev1.pid) 2>/dev/null; do sleep 3; done
shasum -a 256 -c PREDICT.sha256 > blind1.check || exit 1
[ -f w/d_g3i0/15.safetensors ] || ./run.sh gptq_d gq2.py d g3i0 /Users/pjmalandrino/llvq-sub1bit-runs/shuffle/w/d_g3i0
for c in r3 g3i0 r4 one1; do ./run.sh probe_d_$c probe.py d $c; done
for c in r3 g3i0; do ./run.sh probe2_q_$c probe2.py q $c; done
date > blind1.done
