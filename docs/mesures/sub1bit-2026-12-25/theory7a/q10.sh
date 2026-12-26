#!/bin/bash
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory7a
while kill -0 $1 2>/dev/null; do sleep 2; done
r(){ s=$1; shift; nice -n 10 $PY $s.py $* > ${s}_$(echo $*|tr ' ' _).log 2>&1; }
r seq3 PLE product half; r ln PLE half_product; r singles PLE half_product
