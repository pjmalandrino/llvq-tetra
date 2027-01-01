#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 59074 2>/dev/null; do sleep 5; done
nice -n 10 $PY ../theory5/recon.py q CRK05=~/llvq-sub1bit-runs/CRK_b0.5_s0/recon CR05g=~/llvq-sub1bit-runs/CR_b0.5_s0_g512/recon > split05.log 2>&1
nice -n 10 $PY w4.py > w4.log 2>&1
nice -n 10 $PY w2.py ref prod neu2 rdel gaus > w2.log 2>&1
nice -n 10 $PY w3.py ref max min > w3.log 2>&1
