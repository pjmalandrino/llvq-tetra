#!/bin/bash
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory7a
while pgrep -f q3.sh >/dev/null; do sleep 3; done
r(){ s=$1; shift; nice -n 10 $PY $s.py $* > ${s}_$(echo $*|tr ' ' _).log 2>&1; }
r contr Q06 neurons; r contr Q06 product
r seq2 Q06 product own; r seq2 Q06 neurons own
r singles Q06 neurons own_neurons seq_neurons product own_product seq_product
r build PLE
