#!/bin/bash
PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory7a
while kill -0 $1 2>/dev/null; do sleep 2; done
r(){ s=$1; shift; nice -n 10 $PY $s.py $* > ${s}_$(echo $*|tr ' ' _).log 2>&1; }
[ -f gain_Q06_product.log ] || r gain Q06 product
r ln Q06 neurons seq_neurons product seq_product
r seq3 Q06 product half; r singles Q06 half_product; r ln Q06 half_product
r dial Q06 neurons; r dial Q06 product
r build PLE
r resp PLE neurons; r resp PLE product
r seq2 PLE neurons seq; r seq2 PLE product seq
r singles PLE neurons seq_neurons product seq_product
r ln PLE neurons seq_neurons product seq_product
r meas PLE neurons; r meas PLE product
