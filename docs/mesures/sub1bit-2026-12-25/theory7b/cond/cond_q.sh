#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b/cond; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; export DEV=mps
nice -n 10 $PY ca.py match > match.log 2>&1
nice -n 10 $PY ca.py stream > stream.log 2>&1
nice -n 10 $PY cd.py q 1 0.75 0.5 0 > dose_q.log 2>&1
