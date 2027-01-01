cd ~/llvq-sub1bit-runs/theory; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
until [ -f chain5.done ]; do sleep 3; done
nice -n 10 $PY build_q05.py > build_q05.log 2>&1
nice -n 10 $PY joint_only.py b0.5 > e0_q05.log 2>&1
echo finished > chain6.done
