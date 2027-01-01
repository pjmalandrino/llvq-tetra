#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory9/compose/calc; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 2; done
nice -n 10 $PY kn.py > kn.log 2>&1
nice -n 10 $PY a3.py 3,13,23 > a3.log 2>&1
echo done > q2.done
