#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/threshold
shasum -a 256 -c PREDICT.sha256 > main1.check || exit 1
[ -f w/s_g3i0/31.safetensors ] || ./run.sh gptq_s gq2.py s g3i0 /Users/pjmalandrino/llvq-sub1bit-runs/threshold/w/s_g3i0
for c in r3 g3i0 one1 r4; do [ -f d/s_$c.npz ] || ./run.sh probe_s_$c probe3.py s $c; done
date > main1.done
