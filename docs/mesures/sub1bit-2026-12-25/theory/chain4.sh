cd ~/llvq-sub1bit-runs/theory; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
nice -n 10 $PY build_smol.py > build_smol.log 2>&1
nice -n 10 $PY compose_smol.py > compose_smol.log 2>&1
nice -n 10 $PY gram_smol.py > gram_smol.log 2>&1
echo finished > chain4.done
