cd ~/llvq-sub1bit-runs/theory5; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
while pgrep -f "bash run2.sh" >/dev/null; do sleep 5; done
nice -n 10 $PY pert.py q CN_s0 CN_s0_g2048 E0 SEQ > pert.log 2>&1; nice -n 10 $PY pert.py s E0 SEQ >> pert.log 2>&1
nice -n 10 $PY split2.py q E0 SEQ CN_s0 > split2.log 2>&1
