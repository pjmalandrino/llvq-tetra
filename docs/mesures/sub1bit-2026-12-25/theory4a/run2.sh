cd ~/llvq-sub1bit-runs/theory4a; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
nice -n 10 $PY -W ignore lr.py q 2 2 > lr_q.log 2>&1; nice -n 10 $PY -W ignore lr.py s 2 2 > lr_s.log 2>&1; NF=28 nice -n 10 $PY -W ignore rep.py q > rep_q.log 2>&1; NF=28 nice -n 10 $PY -W ignore rep.py s > rep_s.log 2>&1; touch run2.done
