cd ~/llvq-sub1bit-runs/theory; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
Q=Qwen/Qwen3-0.6B-Base; QR=da87bfb608c14b7cf20ba1ce41287e8de496c0cd
until grep -q "done$\|Error" compose.log 2>/dev/null; do sleep 3; done; sleep 3
nice -n 10 $PY gram.py > gram.log 2>&1
nice -n 10 $PY seqfit.py > seqfit.log 2>&1
nice -n 10 $PY recon.py > recon.log 2>&1
nice -n 10 $PY mi.py $Q $QR > mi_q06.log 2>&1
nice -n 10 $PY spectrum.py $Q $QR spec_q06.npz > spec_q06.log 2>&1
nice -n 10 $PY tscan.py > tscan.log 2>&1
SR=$(ls ~/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-360M/snapshots | head -1)
nice -n 10 $PY mi.py HuggingFaceTB/SmolLM2-360M $SR > mi_smol.log 2>&1
nice -n 10 $PY spectrum.py HuggingFaceTB/SmolLM2-360M $SR spec_smol.npz > spec_smol.log 2>&1
echo finished > chain.done
