#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; set -e
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh lawF lawF3.py q G neurons
$PY mkpred2.py G neurons " Random twin G, 1-bit container. S' is 2.2 times the ceiling: the arm is saturated. G1, G2, G3 of DEVIATION-R.md apply. My own reading: v3 within 10 % 50 %." > log/mk_G_neurons.log
./run.sh rival rival3.py q G neurons; ./run.sh meas meas3.py q G neurons
echo done > q15.done
