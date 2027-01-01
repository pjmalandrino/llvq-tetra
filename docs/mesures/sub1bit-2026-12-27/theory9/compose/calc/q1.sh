#!/bin/bash
# waits for the job of PID $1, then one job at a time. No assembled pass here.
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory9/compose/calc; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 2; done
nice -n 10 $PY prtn.py single rtn4 rtn3 > prtn_single.log 2>&1
nice -n 10 $PY recode.py > recode.log 2>&1
nice -n 10 $PY key.py single rtn3 rtn3k rtn4 rtn4k gptqa8 gptqa8k gptqw8 > key_single.log 2>&1
echo done > q1.done
