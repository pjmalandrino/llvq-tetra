cd ~/llvq-sub1bit-runs/theory4a; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
nice -n 10 $PY -W ignore lr.py q > lr_q.log 2>&1; nice -n 10 $PY -W ignore lr.py s > lr_s.log 2>&1; touch run1.done
