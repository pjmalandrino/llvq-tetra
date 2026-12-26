cd ~/llvq-sub1bit-runs/theory6; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python
w8(){ while [ $(sysctl -n vm.loadavg | awk '{print int($2)}') -ge 12 ]; do sleep 20; done; }
w8; nice -n 10 $PY split.py s > split_s.log 2>&1
w8; nice -n 10 $PY split.py q > split_q.log 2>&1
w8; nice -n 10 $PY recon6.py q E0=splice SEQ=seqd CN=~/llvq-sub1bit-runs/CN_s0/recon CNg=~/llvq-sub1bit-runs/CN_s0_g2048/recon > recon6_q.log 2>&1
w8; nice -n 10 $PY recon6.py s E0=splice SEQ=seqd > recon6_s.log 2>&1
w8; nice -n 10 $PY split.py b 0 2 > split_b0.log 2>&1
w8; nice -n 10 $PY split.py b 1 2 > split_b1.log 2>&1
echo done > run1.done
