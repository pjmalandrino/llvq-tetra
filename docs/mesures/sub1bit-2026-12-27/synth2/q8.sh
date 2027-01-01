#!/bin/bash
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; set -e
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh lawF lawF3.py q G rtn2,rtn3,rtn4
for k in rtn2 rtn3 rtn4; do $PY mkpred2.py G $k " Random twin G. G1, G2, G3 of DEVIATION-R.md apply. My own reading: v1, v3 and F within 10 % of each other; v3 within 10 % 60 %." > log/mk_G_$k.log; done
./run.sh rival rival3.py q G rtn2,rtn3,rtn4; ./run.sh meas meas3.py q G rtn2,rtn3,rtn4
date > pa.start
./run.sh pa_T_neurons pa3.py q T neurons
echo done > q8.done
