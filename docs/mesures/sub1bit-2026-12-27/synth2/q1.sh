#!/bin/bash
# after the 1-bit reads: 4 bits, frozen then scored; then post hoc readings on known arms
cd /Users/pjmalandrino/llvq-sub1bit-runs/synth2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; set -e
while kill -0 $1 2>/dev/null; do sleep 2; done
./run.sh predT_rtn4 pred.py q T rtn4; ./run.sh lawF lawF.py q T rtn4
$PY mkpred2.py T rtn4 " My own reading: 45 % that v3 is within 10 %; I expect the spread to be over 5 % but the arm to sit in the useful window (about 1 nat)." > log/mk_rtn4.log
./run.sh rival rival.py q T rtn4; ./run.sh meas meas.py q T rtn4
./run.sh lawF lawF.py q T rtn2,rtn3,neurons,product,mirror,gaus
./run.sh rival rival.py q T rtn2,rtn3 posthoc
./run.sh meas1bit meas.py q T neurons,product,mirror,gaus known
echo done > q1.done
