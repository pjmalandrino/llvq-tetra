cd ~/llvq-sub1bit-runs/theory5; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
bash run1.sh
for w in q s b; do nice -n 10 $PY comp.py $w; done > comp.log 2>&1
