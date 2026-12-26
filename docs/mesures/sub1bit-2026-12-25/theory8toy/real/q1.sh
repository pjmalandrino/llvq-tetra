cd /Users/pjmalandrino/llvq-sub1bit-runs/theory8toy/real
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python split8.py p > split_p.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python build_lla.py LLA > build_LLA.log 2>&1
