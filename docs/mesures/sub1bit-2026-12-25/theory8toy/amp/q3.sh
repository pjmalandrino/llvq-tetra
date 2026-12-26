cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
t(){ for k in 1 2 3; do nice -n 10 $PY net.py "$@" >> train.log 2>&1; r=$?; [ $r -eq 3 ] || break; done; nice -n 10 $PY amp.py $1 > $1.amp.log 2>&1; }
t sharp src=sharp; t copy src=copy steps=3000; t copy300 src=copy steps=300; t base400 steps=400; t lag src=lag; t sup rank=128 d=32; t nonorm norm=none; t post norm=post; t tied tied=1
