#!/bin/bash
# the assembled passes; refuses to run unless both prediction files still have the frozen hashes
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory9/compose; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while [ ! -e calc/q2.done ] || [ ! -e PREDICT-KEY.sha256 ]; do sleep 2; done
for f in PREDICT-COMPOSE PREDICT-KEY; do head -1 $f.sha256 | shasum -a 256 -c - || exit 3; done
cd calc; nice -n 10 $PY prtn.py joint rtn4 rtn3 > prtn_joint.log 2>&1
nice -n 10 $PY key.py joint rtn3 rtn3k rtn4 rtn4k gptqa8 gptqa8k gptqw8 > key_joint.log 2>&1
date > q3.done
