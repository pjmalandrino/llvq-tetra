#!/bin/bash
cd ~/llvq-sub1bit-runs/theory7b/resp; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; export DEV=mps
for x in "rf.py q" "s1.py q" "pb.py q" "jt.py q" "rf.py p" "s1.py p" "pb.py p"; do set -- $x; nice -n 10 $PY $1 $2 > ${1%.py}_$2.log 2>&1 || exit 1; done
