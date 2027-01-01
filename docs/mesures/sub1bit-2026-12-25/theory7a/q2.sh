#!/bin/bash
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory7a
for c in neurons product; do nice -n 10 $PY meas.py Q06 $c > meas_Q06_$c.log 2>&1; nice -n 10 $PY gram.py Q06 $c > gram_Q06_$c.log 2>&1; done
for c in neurons product; do nice -n 10 $PY seq.py Q06 $c > seq_Q06_$c.log 2>&1; nice -n 10 $PY meas.py Q06 seq_$c > meas_Q06_seq_$c.log 2>&1; done
nice -n 10 $PY build.py PLE > build_PLE.log 2>&1
