cd /Users/pjmalandrino/llvq-sub1bit-runs/theory8toy/real
while kill -0 $1 2>/dev/null; do sleep 3; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python split8.py l > split_l.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python vecs.py p l > vecs.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python half.py > half.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python split8.py x > split_x.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python readout.py p > readout_p.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python readout.py l > readout_l.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python vecs.py x > vecs_x.log 2>&1
