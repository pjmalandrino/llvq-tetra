cd ~/llvq-sub1bit-runs/theory6; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; RR=~/llvq-sub1bit-runs
w8(){ while [ $(sysctl -n vm.loadavg | awk '{print int($2)}') -ge 12 ]; do sleep 20; done; }
until [ -f split_b0.log ]; do sleep 1; done
C=$(pgrep -P 33240); kill 33240; kill $C; sleep 2
j(){ o=$1; shift; w8; nice -n 10 $PY "$@" > $o 2>&1; }
j tr_q.log post.py q transplant E0 SEQ CN CNg
j tr_s.log post.py s transplant E0 SEQ
j py_q.log post.py q pyth CN CNg
j py_qr.log post.py q pyth E0 SEQ
j py_sr.log post.py s pyth E0 SEQ
j gains_q.log gains.py q $RR/CN_s0/recon $RR/CN_s0_g2048/recon
j ro_q.log post.py q readout CN CNg
j tok_q.log tok.py q
j tok_s.log tok.py s
echo done > run3a.done
j split_b0.log split.py b 0 2
j split_b1.log split.py b 1 2
j recon6_b.log recon6.py b Z0=$RR/Z0G_Q17_b1.0/recon_keep
j gains_b.log gains.py b $RR/Z0G_Q17_b1.0/recon_keep
j ro_b.log post.py b readout Z0
j tok_b.log tok.py b
echo done > run3.done
