#!/bin/bash
# waits on the running Q06 build, then measures and refits, one job at a time
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory7a
while kill -0 $1 2>/dev/null; do sleep 5; done
for c in neurons product; do nice -n 10 $PY meas.py Q06 $c > meas_Q06_$c.log 2>&1; done
for c in neurons product; do nice -n 10 $PY seq.py Q06 $c > seq_Q06_$c.log 2>&1; done
nice -n 10 $PY build.py PLE > build_PLE.log 2>&1
