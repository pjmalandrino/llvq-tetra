cd ~/llvq-sub1bit-runs/theory5; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python

nice -n 10 $PY recon.py q CN_s0=~/llvq-sub1bit-runs/CN_s0/recon CN_s0_g2048=~/llvq-sub1bit-runs/CN_s0_g2048/recon E0=splice SEQ=seqd > recon_q1.log 2>&1
nice -n 10 $PY recon.py s E0=splice SEQ=seqd > recon_s.log 2>&1
echo done >> recon_s.log
