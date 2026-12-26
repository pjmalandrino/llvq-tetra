#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
nice -n 10 $PY w1.py > w1.log 2>&1 || exit 1
nice -n 10 $PY ../theory5/recon.py q CRK05=~/llvq-sub1bit-runs/CRK_b0.5_s0/recon CR05g=~/llvq-sub1bit-runs/CR_b0.5_s0_g512/recon > split05.log 2>&1
for i in $(seq 200); do [ -e ../theory7a/w/Q06/27.mlp.neurons.safetensors ] && [ -e ../theory7a/w/Q06/27.mlp.product.safetensors ] && break; sleep 20; done; sleep 10
nice -n 10 $PY w2.py ref prod neu2 rdel gaus > w2.log 2>&1
