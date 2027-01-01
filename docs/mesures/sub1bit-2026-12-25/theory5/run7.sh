cd ~/llvq-sub1bit-runs/theory5; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; Z=~/llvq-sub1bit-runs
while pgrep -f "python recon.py q" >/dev/null; do sleep 3; done
until grep -q "END rc=.* Z0G_Q17_b1.0_g512" $Z/lanes.log; do sleep 5; done; sleep 10
nice -n 10 $PY recon.py b Z0=$Z/Z0G_Q17_b1.0/recon_keep Z0g=$Z/Z0G_Q17_b1.0_g512/recon > recon_b.log 2>&1
nice -n 10 $PY boot.py b Z0 Z0g > boot_b.log 2>&1
nice -n 10 $PY pert.py b Z0 Z0g > pert_b.log 2>&1
