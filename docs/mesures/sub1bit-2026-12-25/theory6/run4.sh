cd ~/llvq-sub1bit-runs/theory6; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; RR=~/llvq-sub1bit-runs
w8(){ while [ $(sysctl -n vm.loadavg | awk '{print int($2)}') -ge 12 ]; do sleep 20; done; }
until [ -f run3a.done ]; do sleep 1; done
C=$(pgrep -P 34860); kill 34860; kill $C; sleep 2
j(){ o=$1; shift; w8; nice -n 10 $PY "$@" > $o 2>&1; }
j line_q.log line.py
j split_b0.log split.py b 0 2
j split_b1.log split.py b 1 2
j recon6_b.log recon6.py b Z0=$RR/Z0G_Q17_b1.0/recon_keep
j ro_b.log post.py b readout Z0
j tok_b.log tok.py b
echo done > run4.done
