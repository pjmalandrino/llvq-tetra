cd ~/llvq-sub1bit-runs/theory; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
Q=Qwen/Qwen3-0.6B-Base; QR=da87bfb608c14b7cf20ba1ce41287e8de496c0cd; SR=f8027fd0eaeea54caa13c31d31b9fdc459c38b49
until grep -q "SEQ KL\|Error" seqfit_smol.log; do sleep 2; done; sleep 2
nice -n 10 $PY val20.py s > val20_s.log 2>&1
nice -n 10 $PY val20.py q > val20_q.log 2>&1
nice -n 10 $PY spectrum.py HuggingFaceTB/SmolLM2-360M $SR spec_smol.npz > spec_smol.log 2>&1
nice -n 10 $PY spectrum.py $Q $QR spec_q06.npz > spec_q06.log 2>&1
nice -n 10 $PY mi.py $Q $QR > mi_q06.log 2>&1
nice -n 10 $PY mi.py HuggingFaceTB/SmolLM2-360M $SR > mi_smol.log 2>&1
nice -n 10 $PY tscan.py > tscan.log 2>&1
echo finished > chain5.done
