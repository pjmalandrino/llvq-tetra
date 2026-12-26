cd ~/llvq-sub1bit-runs/theory4a; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while [ ! -f run2.done ]; do sleep 3; done
nice -n 10 $PY -W ignore read.py q > read_q.log 2>&1;  nice -n 10 $PY -W ignore read.py s > read_s.log 2>&1; touch run3.done
