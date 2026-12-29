# LINES-BIAS: does a bias correction lower the damage of the lab's real sub-1-bit containers? (origin/bias, 2026-12-29)
Written before any corrected model is run. Code: bias.py (hash in SEAL-BIAS.sha256), bench theory10/mask/core.py imported unchanged.

## Design
- Bench: 32 validation windows of 1,024 tokens of WikiText-2 (never the test split), positions 1::4, position 0 restored, block 0's attention left original (the bench's convention), so 55 coded groups on Qwen3-0.6B-Base (27 attention, 28 MLP; D 1,024) and 63 on SmolLM2-360M (31, 32; D 960).
- Objects. Containers (attention = coded low-rank product, MLP = kept neurons, coded, output matrix refitted, row scales; carto.py's builder, calibration 32, seed 0): q_n0.5 (theory10/e1/keep/q_n0.5.tar.gz, weights hash 8a48cc0c equal to the one logged by theory10/mask), q_n1.0 (theory7a/w/Q06), s_n0.5 (rebuilt here with a copy of build_sub1.py, 355 s), s_n1.0 (theory7b/resp/smlinks). References on the 0.6B: q_g3i0 (GPTQ 3 bits, independent Hessians, shuffle/w/q_g3i0, built by gq2.py), q_r3x1.0 and q_r4x1.0 (grouped min-max rounding, groups of 128, gq.rtng).
- Code check passed before the seal: uncorrected joint of q_n0.5 mean 2.4024, top-1 .3322 (theory10/mask log: 2.4024, .3323); q_n1.0 1.2434 (table: 1.2434); s_n0.5 3.2123 (3.2124); s_n1.0 1.9791 (1.9791); q_g3i0 .7500 (duel: .75005).
- The correction: one constant vector added to the output of EVERY coded group, minus an estimate of the token mean (position 0 out) of coded(h) - original(h), from the bench's 32 TRAIN windows only (32 x 1,023 tokens).
  (i) c1: on the original's clean stream, each coded group alone, one pass.
  (ii) c2: on the assembled model's own stream, one sequential pass: block k's offset is the mean of coded_k(h') - original_k(h') at the stream h' of the assembled model with the groups before it already corrected.
  (iii) La, MLPs only: (down_coded - down_original) abar, abar the original's mean hidden activation. In every object here gate and up are coded too, so this is the writer-only approximation; it is compared with c1 applied to the MLPs only (and c1 on attention only is read beside).
  (iv) beside, no line: c4 = the mean of the TOTAL stream displacement after each group of the assembled corrected model, one sequential pass (removes the mean drift, inherited part included).
- Cost: D numbers a coded group. 0.6B: 56,320 numbers over 434,110,464 coded weights = .00208 b/w at 16 bits each. SmolLM2: 60,480 over 312,115,200 = .00310 b/w.
- Reads, per window: KL to the original, top-1 agreement, cross-entropy on the true next token, perplexity exp(CE). PRIMARY: window median; mean beside. Gain = 1 - median(KL after)/median(KL before). Paired interval: mean over the 32 windows of (after - before), +- 2.04 standard errors.
- Controls (containers): (1) c1 with the sign flipped; (2) a random constant vector a group with the norm of c1 (2 seeds); (3) c1 from train windows 1 to 16 (A) or 17 to 32 (B): applied to validation, and to the train windows, read out of sample (A on windows 17-32, B on 1-16) against in sample. References get the base, (i), (ii) and the flip only.

## What I know before the seal (clean stream, train windows; no corrected model run)
| object | joint KL median (mean) | top-1 | offset share of the clean error, pooled (halves crossed) | Omega MLP / attention / all (halves crossed) | cosine of the two halves' offsets, median |
|---|---|---|---|---|---|
| q_n0.5 | 2.381 (2.402) | .332 | .0030 | 1.52 / 2.58 / 2.48 | .39 |
| q_n1.0 | 1.225 (1.243) | .500 | .0027 | 1.26 / 2.32 / 1.89 | .38 |
| s_n0.5 | 3.193 (3.212) | .282 | .0032 | 3.02 / 2.98 / 4.21 | .41 |
| s_n1.0 | 1.950 (1.979) | .409 | .0040 | 2.72 / 2.91 / 4.07 | .50 |
| q_g3i0 | .735 (.750) | .605 | .238 (MLP .0009, attention .333) | 1.62 / 4.46 / 4.41 | .71 (attention .99) |
| q_r3x1.0 | 1.660 (1.617) | .435 | .199 | 1.32 / 1.46 / 1.28 | .98 |
| q_r4x1.0 | .236 (.234) | .755 | .243 | 1.06 / 1.02 / 1.08 | .98 |
**What would make it useless, said plainly: it is already visible.** The containers' offsets are .3 to .4 % of their clean error (8 to 12 % in the classes of origin/pair, 11 % for its sign code with row scales). The refit of the output matrix and the row scales have removed the mean of the error on the clean stream; what is left is small and half noise (the two halves of the train windows agree at cosine .4). They are still aligned (Omega 1.9 to 4.2) but there is little to align. The rounding grids and GPTQ's attention carry large offsets (20 to 33 %). So variant (i) should do next to nothing on the containers and something on the references: the opposite of the order's line (b).
What could still help the containers: on their OWN stream (2 to 3 nat away from the original) the coded groups may write a mean error that the clean stream does not show. Variants (ii) and (iv) read that. I have no measurement of it.

## Lines, with my odds
(a) On the four containers, the correction (best of (i) and (ii), each judged also alone) lowers the median joint KL by at least 10 % on at least 3 of 4. Odds: (i) .07, (ii) .25. KILL: under 3 % on all four. Odds the kill falls: (i) .65, (ii) .35.
(b) The gain of (i) is larger for each 0.5 and 1.0 container of the 0.6B than for 4-bit rounding of the 0.6B. Odds .08 (I predict the reverse).
(c) Variant (ii) is at least as good as (i): its median KL is not higher by more than the paired interval, on at least 6 of the 7 objects. Odds .7.
(d) Perplexity moves the same way as the KL: for every object and variant whose mean paired KL change is outside its interval, the mean paired CE change has the same sign. Odds .85.
(e) Controls: the flip raises the KL on the three references (odds .9) and on at least 3 containers of 4 (odds .6, the offsets being half noise); the random vector does not lower the KL by more than 1 % anywhere (odds .9); half-sample offsets keep at least half of the full-sample gain on validation wherever that gain exceeds 3 % (odds .8).
