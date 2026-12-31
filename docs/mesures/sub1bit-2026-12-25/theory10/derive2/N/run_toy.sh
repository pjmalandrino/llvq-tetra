#!/bin/bash
# the four error types, one after the other
cd "$(dirname "$0")"; PY=/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python
for k in sign lowrank mask noise; do nice -n 10 $PY -B dose_toy.py $k 10 >> dose_toy.log 2>&1; done; echo ALLDONE >> dose_toy.log
