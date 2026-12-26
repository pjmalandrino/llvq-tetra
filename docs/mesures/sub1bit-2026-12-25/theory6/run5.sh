cd ~/llvq-sub1bit-runs/theory6; until [ -f run4.done ]; do sleep 5; done
nice -n 10 /private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python line2.py > line2_q.log 2>&1; echo done > run5.done
