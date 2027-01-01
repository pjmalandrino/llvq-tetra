cd ~/llvq-sub1bit-runs/theory5; PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; Z=~/llvq-sub1bit-runs
while pgrep -f "boot.py" >/dev/null; do sleep 3; done
nice -n 10 $PY recon.py q CR05=$Z/CR_b0.5_s0_g512/recon CR075=$Z/CR_b0.75_s0_g512/recon CR10=$Z/CR_b1.0_s0_g512/recon CR15=$Z/CR_b1.5_s0_g512/recon CR20=$Z/CR_b2.0_s0_g512/recon Z06g=$Z/Z0G_Q06_b1.0_g512/recon > recon_cr.log 2>&1
