#!/bin/bash
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory7a
while kill -0 $1 2>/dev/null; do sleep 3; done
r(){ s=$1; shift; nice -n 10 $PY $s.py $* > ${s}_$(echo $*|tr ' ' _).log 2>&1; }
r path Q06 neurons; r path Q06 product; r meas Q06 product
r seq Q06 neurons; r seq Q06 product
