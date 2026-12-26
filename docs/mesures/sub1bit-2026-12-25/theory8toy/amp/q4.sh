cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 3; done
VOC=1024 nice -n 10 $PY net2.py rich src=rich steps=3500 d=96 >> train.log 2>&1; [ $? -eq 3 ] && VOC=1024 nice -n 10 $PY net2.py rich src=rich steps=3500 d=96 >> train.log 2>&1
VOC=1024 nice -n 10 $PY amp2.py rich > rich.amp2.log 2>&1
for n in base sharp copy copy300 base400 lag sup nonorm post tied; do nice -n 10 $PY amp2.py $n > $n.amp2.log 2>&1; done
