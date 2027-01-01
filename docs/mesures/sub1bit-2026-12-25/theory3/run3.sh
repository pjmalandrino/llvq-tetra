PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory3
for k in smol q06 q17; do nice -n 10 $PY s4.py $k > s4_$k.log 2> s4_$k.err; done; nice -n 10 $PY s5.py > s5.log 2> s5.err; bash run2.sh
