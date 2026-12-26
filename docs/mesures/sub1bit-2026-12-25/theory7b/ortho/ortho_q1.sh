#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b/ortho; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; export DEV=mps
while kill -0 $(cat pid) 2>/dev/null; do sleep 5; done
nice -n 10 $PY o2.py q > o2_q.log 2>&1; nice -n 10 $PY c2.py q > c2_q.log 2>&1
