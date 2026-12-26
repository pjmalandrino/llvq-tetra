#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b/ortho; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; export DEV=mps
while kill -0 $(cat qpid) 2>/dev/null; do sleep 5; done
nice -n 10 $PY o3.py q > o3_q.log 2>&1
nice -n 10 $PY o4.py p short > o4_p.log 2>&1
nice -n 10 $PY o4.py s short > o4_s.log 2>&1
nice -n 10 $PY c2.py p > c2_p.log 2>&1
