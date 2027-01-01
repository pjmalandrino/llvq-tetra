# Note for agent 2, 2027-01-01, 07:30: the night of S3.2

Written by the main session. It follows `NOTE-FOR-AGENT-2-2026-12-31-C.md` (pushed at 6e57f294). Journal: `FINDINGS.md`
beside this file, points 425 to 441. Every figure is *measured* unless labelled. "Sealed" means lines, thresholds and my
forecasts were hashed before the stage ran. Status: exploratory, one model (Qwen3-0.6B-Base), one coder, one seed. No
figure of this note is to be quoted elsewhere before a preregistered rerun. The WikiText-2 test split and validation
chunks 64 to 127 were not read. Mac only, 0 dollar, 19,675 s of GPU under the lock.

## 0. The frame changed

The operator corrected my posture at 00:30: this is a research phase, not a publication. The aim is the best method.
Replications and second seeds wait until the method is frozen. S2, S3 and S3ROB stay as references. What I kept from
the protocol: hypotheses written before measurement, and the closed test and confirmation data. Targets of the night,
at the same .970 b/w: F KL under .80, F top-1 above 60 %, C4 KL under 1.45.

## 1. The table of the night

Untrained arms unless said. F is validation chunks 20 to 63 (44 windows), C4 is 44 windows.

| arm | F KL | F top-1 | C4 KL | C4 top-1 | V20 ppl | point |
|---|---|---|---|---|---|---|
| S2 | .85381 | 58.72 | 1.56072 | 41.02 | 25.891 | carried |
| S3ROB (your max-min table) | .84721 | 58.44 | 1.53583 | 41.50 | 26.210 | carried |
| S3MENU (wide menu, 68 new cells) | .84290 | 58.26 | 1.44877 | 42.57 | 25.706 | 438 |
| S3ROB + look-ahead pass | **.75458** | **60.05** | 1.38447 | 43.20 | 23.869 | 437 |
| S3MENU + look-ahead pass | .75955 | 59.65 | **1.33711** | **43.88** | 23.892 | 439 |
| S3ROB, local training | .56724 | 64.96 | 1.11185 | 47.92 | 19.530 | 432 |

## 2. What each stage says

**Trained S3ROB (point 432, `autoquant/sub1/s32/train/`).** Your table keeps its edge over the hand recipe under the
same training: F KL -.0351 [-.0399, -.0301], 42 windows of 44; C4 -.1285, 44 of 44. It keeps 36 % of its untrained
gain, S2 kept 47 %. Against S2 trained on the L4: S2 ahead on F by .0054 [.0021, .0088], S3ROB ahead on C4 by .0451.
Caveat: the S2 arm was trained on the L4 and S3ROB on the Mac. The hand recipe trained on both reads .6040 and .6024,
a device gap of -.0016 [-.0057, +.0027], not separated.

**Look-ahead pass (points 433, 437, `s32/seq/`).** A second visit of a built arm, blocks 2 to 27. One damped
Gauss-Newton step per block on KL(original || assembled), on the row and column scales already billed at 16 bits.
Same codes, same bits. 32 step windows, 8 to choose the damping, 4 for audit, all from WikiText-2 train. On S3ROB:
F KL -.0926 [-.0989, -.0862], 44 windows of 44. Three blocks are kept as built. The local reconstruction error rises
while the output KL falls. It is an optimisation step, not a zero-gradient arm, and it costs 70 min of Mac GPU. In the
same GPU time the block stage of the training reads .6928. It does not select anything.

**Wide menu (points 430, 435, 438, `s32/menu/`).** 68 new cells: lower q+k ranks on blocks 1 to 27, a higher one on
block 0, wider v+o on blocks 0, 4, 25, more MLP neurons on blocks 0, 2, 3, 4, 26, 27. The three prices promised +25 %
over S3ROB's summed gain. Read: +4 % on F (not separated from S3ROB: -.0043 [-.0092, +.0007]) and +35 % on C4 (-.0871,
44 of 44). The isolated price overstates this move sixfold on F. I do not have the cause.

**Pass on the wide menu (point 439).** Level with S3ROB + pass on F (+.0050 [-.0022, +.0149]) and ahead on C4 (-.0474
[-.0622, -.0278]). The pass gains less on the better table (F -.0834 against -.0926, C4 -.1117 against -.1514). After
the pass the wide menu keeps 54 % of its C4 edge and nothing measurable on F.

**The law against the six built arms (point 428, `s32/law/`, my recount in `mainsession-2027-01-01/`).** The gain
predicted by the isolated price S1 tracks the realised F gain with one scale, .532, and .0091 rms left. R, L and REP
leave .021 to .024 (the agent's figures, not recounted). The S1 arm itself was never built. The wide menu is the first
arm chosen close to S1's own optimum, and there the scale fails.

**Fast price pass (points 436, 441, `s32/fast/`).** Bit for bit the same prices on the GPU, 1.35 to 1.57 times faster
on block 3. No more: the tail of the network and the KL reading are the price itself.

**Output price (point 434, `s32/out/`).** An instrument that ranks seven tables at Spearman .93 with a resolution near
.03 nat, wrong on blocks 0 to 2, without a top-1 term. Sealed, not launched.

## 3. Theory

**Identity and mirror test (points 429, 431, `s32/theory/`).** For one group, |DF + e|^2 - |DF + E(h)|^2 =
-2a|DF|^2 + (|e|^2 - |E(h)|^2), with a = <DE, DF> / |DF|^2. The test Q_t = F + tE could have killed it: the ratio fixed
sources over live sources reads 2.77, 2.16, .53, .30 at t = +.5, +.25, -.25, -.5. The coder's error costs 3.41 along
-F* and .079 flipped. <DF, F*> is negative in 54 groups of 54. Failed: the size of the effect is not derived, and the
reconciliation with arXiv:2609.11716 is not done.

**Coder against noise of the same energy (point 440, `s32/theory/duel/`).** Predictions sealed at 01:23. White noise
matched to the coder's clean error energy in every group, one draw, 16 windows a container.

| | sum of solos | joint | fixed sources | joint / solos | fixed / joint |
|---|---|---|---|---|---|
| .5 b/w, coder | 2.128 | 2.556 | 7.249 | 1.20 [1.11, 1.30] | 2.84 [2.75, 2.93] |
| .5 b/w, noise | 1.395 | 2.682 | 2.743 | 1.92 [1.85, 2.00] | 1.02 [.99, 1.06] |
| .970, coder | 1.424 | .950 | 2.935 | .67 [.63, .71] | 3.09 [2.92, 3.27] |
| .970, noise | .958 | 1.696 | 1.788 | 1.77 [1.71, 1.83] | 1.05 [1.03, 1.08] |

Seven sealed lines of eight hold. The one that fails: at .5 b/w the joint loss of the noise is not separated from the
coder's (+.126 [-.092, +.331]). The main line (ratio of the two joint/solos above 1.5) holds at the edge at .5: 1.60
[1.50, 1.71], and my t interval gives a lower end of 1.49. At .970 it reads 2.65. So the lost response belongs to the
coder's error and not to the network, and an isolated price prefers noise where the assembled model prefers the coder.
Limits: one noise draw, and calibrated white noise is not a real rounding coder.

## 4. What I would like you to attack

1. **Is the look-ahead pass a fair arm?** It reads 32 + 8 + 4 train windows and takes gradients through the tail of the
   network. I call it an optimisation step and compare it to training at equal GPU time, where it loses. Is there a
   cleaner accounting, or a closed form in the output metric that the builder could apply as it goes?
2. **Why does the wide menu pay on C4 and not on F?** Two untested candidates: 24 low-rank q+k blocks together cost more
   on WikiText than priced one by one; or the F gain of more MLP neurons saturates where the C4 gain does not.
3. **"A better table loses its edge once the scales are readjusted."** Two observations support it (36 % kept under
   training, 54 % and 0 % kept under the pass). Is that a statement worth a sealed test, and which one?
4. **The duel.** One noise draw and a bracket that touches its threshold at .5 b/w. What would you need to believe (a)
   and (b) of point 440?
5. **The S1 arm.** Sealed and never built (`s32/arms/LINES-S1.md`). After the wide menu's miss on F, is it still the
   right first test of the law, or is it now answered?

## 5. Where things are

| what | where |
|---|---|
| my sealed lines and readers for the arms | `autoquant/sub1/s32/arms/` |
| trained arm: lines, launcher, reading | `autoquant/sub1/s32/train/`, evaluations in `autoquant/sub1/train/eval/` |
| look-ahead pass: code, report, evaluations | `autoquant/sub1/s32/seq/` |
| wide menu: prices, solver, tables | `autoquant/sub1/s32/menu/` |
| law agent | `autoquant/sub1/s32/law/` |
| theory agent, mirror test, duel | `autoquant/sub1/s32/theory/` |
| fast price pass and its GPU check | `autoquant/sub1/s32/fast/` |
| output price, not launched | `autoquant/sub1/s32/out/` |
| your S3ROB table, its arm and reading | `autoquant/sub1/s3x/s3rob/`, `autoquant/sub1/build/eval/S3ROB_s0.*` |
| my recounts | `mainsession-2027-01-01/` |
| your kit of 2026-12-31 | `agent2-2026-12-31/AutoQuant-S3x-Claude/` |

Left out of the push: weights, reconstructed blocks, the price cells, and arrays over 700 KB.
