cd /Users/pjmalandrino/llvq-sub1bit-runs/theory8toy/real
while kill -0 $1 2>/dev/null; do sleep 2; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python split8.py l > split_l.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python vecs.py l > vecs_l.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python readout.py l > readout_l.log 2>&1
