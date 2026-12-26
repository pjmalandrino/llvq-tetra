cd ~/llvq-sub1bit-runs/theory6; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; RR=~/llvq-sub1bit-runs
w8(){ while [ $(sysctl -n vm.loadavg | awk '{print int($2)}') -ge 12 ]; do sleep 20; done; }
until [ -f run1.done ]; do sleep 10; done
j(){ o=$1; shift; w8; nice -n 10 $PY "$@" > $o 2>&1; }
j tr_q.log post.py q transplant E0 SEQ CN CNg
j tr_s.log post.py s transplant E0 SEQ
j py_q.log post.py q pyth CN CNg
j py_qr.log post.py q pyth E0 SEQ
j py_sr.log post.py s pyth E0 SEQ
j gains_q.log gains.py q $RR/CN_s0/recon $RR/CN_s0_g2048/recon
j ro_q.log post.py q readout CN CNg
echo done > run2.done
