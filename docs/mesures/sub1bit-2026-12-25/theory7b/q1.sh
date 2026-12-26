#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 $(cat w1.pid) 2>/dev/null; do sleep 5; done
nice -n 10 $PY ../theory5/recon.py q CRK05=~/llvq-sub1bit-runs/CRK_b0.5_s0/recon CR05g=~/llvq-sub1bit-runs/CR_b0.5_s0_g512/recon > split05.log 2>&1
while [ $(ls ../theory7a/w/Q06/27.mlp.*.safetensors ../theory7a/w/*/27.mlp.*.safetensors 2>/dev/null | wc -l) -lt 2 ]; do sleep 20; done; sleep 20
nice -n 10 $PY w2.py ref prod neu2 rdel gaus > w2.log 2>&1
