# Second file, frozen 2026-12-25 20:40, before s5.py was run
Calibration sensitivity S_l(p->q) = D_q(fit under p) / D_q(fit under q), held-out windows, 0.6B, p = WikiText train, q = Python (and French).
1. Low-rank cut of v, all 28 blocks: S at block 0 is at least 1.5 times the median over blocks 4 to 24, on Python.
2. MLP of blocks 3, 14, 20, 1,488 neurons kept: on Python, refitting `down` on Python with WikiText's neurons removes at least 60 % of the gap between
   (WikiText neurons, WikiText refit) and (Python neurons, Python refit); choosing the neurons on Python with WikiText's refit removes less than 30 %.
