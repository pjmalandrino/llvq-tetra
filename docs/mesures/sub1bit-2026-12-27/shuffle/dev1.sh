#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/shuffle
for c in r3 t3; do ./run.sh probe_q_$c probe.py q $c; done
[ -f w/q_g3i0/27.safetensors ] || ./run.sh gptq_q gq2.py q g3i0 /Users/pjmalandrino/llvq-sub1bit-runs/shuffle/w/q_g3i0
for c in g3i0 r4 one1 t4 t5; do ./run.sh probe_q_$c probe.py q $c; done
date > dev1.done
