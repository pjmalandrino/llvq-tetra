cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 3; done
t(){ for k in 1 2 3; do nice -n 10 $PY net2.py "$@" >> train.log 2>&1; r=$?; [ $r -eq 3 ] || break; done; nice -n 10 $PY amp2.py $1 > $1.amp2.log 2>&1; }
t sharp24 src=sharp L=24 steps=2000; t sharp12_s1 src=sharp L=12 steps=2000 seed=1
