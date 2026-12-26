export OMP_NUM_THREADS=2
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python toyA.py 0 > toyA0.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python toyA.py 1 > toyA1.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python toyM3.py 1 "[dict(m=30,r=8,ra=12),dict(m=8,r=3,ra=6),dict(m=2,r=1,ra=3)]" > toyM3_1.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python toyV.py 1 > toyV1.log 2>&1
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python toyM.py 1 "$(cat lev.txt)" > toyM1.log 2>&1
