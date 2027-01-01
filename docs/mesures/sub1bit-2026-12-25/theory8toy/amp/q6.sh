cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 3; done
t(){ for k in 1 2 3; do nice -n 10 $PY net2.py "$@" >> train.log 2>&1; r=$?; [ $r -eq 3 ] || break; done; nice -n 10 $PY amp2.py $1 > $1.amp2.log 2>&1; }
t post_s1 norm=post seed=1; t nonorm_s1 norm=none seed=1; t base_s1 seed=1
