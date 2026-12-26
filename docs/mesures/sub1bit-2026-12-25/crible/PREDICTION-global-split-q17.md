# Which part of the loss does the global stage take back, on a second model? Frozen before the run (2026-12-26, 01:45 CET)

Claim to test (FINDINGS 130c, read on one model, CN_s0): the closed-form repair takes back the forgetting part L of the
loss, the global stage takes back the rest N. Second model: the Qwen3-1.7B at zero gradient steps, whose model before the
global stage is kept (`Z0G_Q17_b1.0/recon_keep`; KL 1.026 = L 0.165 + N 0.860 by theory5/recon.py).
Run: the same global stage again with --save-recon (`Z0G_Q17_b1.0_g512k`), then theory5's recon.py and boot.py.
1. Of the fall in KL through the global stage, at least 75 % comes from N. REFUTED under 50 %; between, undecided.
2. The rerun ends within 0.02 nat of the first (18.55, excess 0.730); if not, the stage is not reproducible at this
   precision and line 1 is read with that width.
