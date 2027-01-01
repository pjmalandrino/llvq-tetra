cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
t(){ [ -f nets/$1.pt ] && return; for k in 1 2 3; do nice -n 10 $PY net.py "$@" >> train.log 2>&1; r=$?; [ $r -eq 3 ] || break; done; }
t base; t sharp src=sharp; t copy src=copy steps=3000; t lag src=lag; t copy300 src=copy steps=300; t nonorm norm=none; t post norm=post; t tied tied=1; t sup rank=128 d=32; t d12 L=12 steps=1500; t sharp12 src=sharp L=12 steps=1500; t base400 steps=400; t d24 L=24 steps=1000
echo done >> train.log
