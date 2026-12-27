#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory9/compose; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 2; done
head -1 PREDICT-BIAS.sha256 | shasum -a 256 -c - || exit 3; cd calc
nice -n 10 $PY bias.py p:4 p:3 s:4 b:4 > bias.log 2>&1
nice -n 10 $PY sbias.py > sbias.log 2>&1
date > q4.done
