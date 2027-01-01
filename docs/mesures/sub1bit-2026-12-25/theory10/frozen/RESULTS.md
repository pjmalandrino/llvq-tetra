# The frozen-jump split of NL: results (2026-12-30)

**Verdict by the sealed reading rule (b1, b2 and m7 hold): SUPPORTED ON THESE PANELS, EXPLORATORY.**
The windows were read this morning, the 12 panels were selected on them, and there is one model (Qwen3-0.6B-Base) and one container (.5 b/w).

Units are 1e-3 nat unless a row says otherwise. Every number is *measured* on 16 windows unless labelled. Brackets are 95 % window resampling with the panels fixed.

Definitions are in LINES.md. NL is the term that vanishes at the intact model. orig is NL with every coded jump held constant, transport adds the jumps' effect on what passes through them, direct is the rest.

## What it says
1. The direct term carries NL. Alone it scores R1 .92 [.80, .96] against NL, with the right sign on 12 of 12 (line x1). The direct term is the response of a gated jump to the other gate.
2. The original's nonlinearity alone does not explain NL. R1 is -9.5 [-20.2, -5.2] (line b4 fails).
3. The map predicts the direct term: R1 .61 [.43, .69], sign on 11 of 12 (central line m7). It is too small: the best scale is 1.48 [1.12, 1.69].
4. The original's part and the transport part are each about 3.5 times NL (rms 19.1 and 18.9 against 5.4). They cancel almost exactly (r -1.00).
5. So the undivided response does not explain NL. Alone it scores R1 -11.4 and r -.17. It contains the transport part without the part that cancels it.
6. Lines b1, b2, b3, m6 and m9 are about these two large pieces. As sealed under x2, b1 says little. The support rests on m7 and x1.
7. On q07 the picture is different, and it is not resolved. See the q07 section.

## The lines
"Separated" means that the bracket excludes the threshold. Agent 2's odds were for the undivided response. He gave none on the direct term.

| line | odds agent 2 / main / mine | 12 panels | without q07 (10) | verdict |
|---|---|---|---|---|
| b1 abs resp above abs orig, more than 6 of 12 | .65 / .55 / .55 | 9 [5, 10] | 8 [4, 8] | HOLDS, not separated |
| b2 R1 of map resp > 0 | .70 / .60 / .65 | .85 [.09, .88] | .87 [.06, .90] | HOLDS, separated at h = .2 only |
| b3 same sign of resp, 9 of 12 | .60 / .50 / .55 | 10 [7, 12] | 8 [6, 10] | HOLDS, not separated |
| b4 R1 of orig against NL >= .8 | .20 / .15 / .05 | -9.50 [-20.2, -5.2] | -8.77 [-18.5, -4.9] | FAILS, separated |
| m5 small context: rms direct above rms transport | none / .55 / .40 | 6.00 against 20.33 | difference -15.4 [-24.3, -7.4] | FAILS, separated |
| m5 half context: same | none / .35 / .35 | 5.31 against 15.68 | difference -8.8 [-26.8, +1.5] | FAILS, not separated |
| m6 R1 of map orig > .5 | none / .70 / .75 | .83 [.15, .90] | .82 [.09, .91] | HOLDS, not separated |
| **m7 CENTRAL, R1 of map direct > 0** | none / .55 / .70 | **.61 [.43, .69]** | .61 [.41, .71] | HOLDS, separated |
| **m7 CENTRAL, same sign of direct, 8 of 12** | same odds | **11 [8, 12]** | 9 [7, 10] | HOLDS, separated |
| m8 cross: rms curvature term above half of rms (N_A - N_0) | none / .60 / .60 | .75 [.63, .90] | .75 [.62, .92] | HOLDS, separated (8 windows) |
| m9 R1 of map transport > 0 | none / .60 / .60 | .84 [.16, .90] | .83 [.08, .92] | HOLDS, separated at h = .2 only |
| x1 R1 of direct alone against NL > .3 | none / none / .55 | .92 [.80, .96] | .97 [.93, .98] | HOLDS, separated |
| x2 r of orig with transport < -.7 | none / none / .70 | -1.00 [-1.00, -.99] | -1.00 | HOLDS |

**Step dependence.** h = .2 biases orig and transport with opposite signs. Direct and the sum orig + transport do not use the biased pass.
With orig by Richardson no line changes verdict. b1 becomes 7 of 12, b2 .64 [-.26, .88], b3 9 of 12, m6 .65 [-.25, .89], m9 .66 [-.15, .88]. So b2 and m9 lose their separation.

## Real model, by panel
Shares are each part's size over |orig| + |transport| + |direct|. They are inflated by the cancellation, so a small share of direct does not mean a small role.

| panel | C | GN | NL (SE) | orig (SE) | transport (SE) | direct (SE) | shares o / t / d | closure |
|---|---|---|---|---|---|---|---|---|
| q08s | +11.83 | +0.07 | +11.75 (2.26) | +53.12 (12.16) | -52.85 (12.11) | +11.48 (1.86) | 0.45 / 0.45 / 0.10 | -0.01 |
| q04h | -3.13 | +1.30 | -4.47 (0.86) | -2.12 (2.32) | +3.36 (2.22) | -5.71 (0.98) | 0.19 / 0.30 / 0.51 | -0.04 |
| q07s | -7.07 | -6.71 | -0.48 (2.17) | +6.49 (6.80) | -3.81 (6.90) | -3.16 (1.71) | 0.48 / 0.28 / 0.23 | -0.12 |
| q09h | -5.09 | +0.43 | -5.51 (1.50) | +20.12 (9.81) | -19.98 (9.28) | -5.64 (1.58) | 0.44 / 0.44 / 0.12 | +0.01 |
| q12s | +5.49 | -0.87 | +6.35 (1.34) | +1.01 (2.06) | -1.19 (2.03) | +6.53 (1.34) | 0.12 / 0.14 / 0.75 | -0.02 |
| q15h | -5.47 | -1.22 | -4.11 (1.59) | +16.11 (12.38) | -14.62 (12.20) | -5.59 (1.90) | 0.44 / 0.40 / 0.15 | +0.15 |
| q15s | -4.94 | -0.88 | -4.25 (1.72) | +14.32 (10.03) | -13.46 (10.15) | -5.11 (1.35) | 0.44 / 0.41 / 0.16 | -0.18 |
| q11s | -4.41 | -0.32 | -4.01 (1.13) | +0.06 (3.14) | -1.18 (3.13) | -2.89 (0.86) | 0.02 / 0.29 / 0.70 | +0.09 |
| q14s | -1.94 | +2.40 | -4.34 (1.36) | +6.26 (1.94) | -4.98 (1.94) | -5.62 (1.56) | 0.37 / 0.30 / 0.33 | -0.01 |
| q13s | +7.39 | +0.30 | +6.77 (2.47) | +18.31 (6.40) | -17.01 (6.71) | +5.47 (1.99) | 0.45 / 0.42 / 0.13 | -0.33 |
| q07h | -11.23 | -8.82 | -0.86 (1.96) | -15.66 (14.35) | +18.94 (14.66) | -4.14 (2.11) | 0.40 / 0.49 / 0.11 | +1.55 |
| q03s | +2.61 | +0.06 | +2.59 (2.13) | -0.69 (7.06) | +0.46 (7.16) | +2.82 (1.87) | 0.17 / 0.12 / 0.71 | +0.04 |

## Map model, by panel

| panel | C | GN | NL (SE) | orig (SE) | transport (SE) | direct (SE) | shares o / t / d | closure |
|---|---|---|---|---|---|---|---|---|
| q08s | +4.65 | +0.25 | +4.38 (1.20) | +41.44 (9.18) | -41.54 (9.18) | +4.48 (1.43) | 0.47 / 0.47 / 0.05 | -0.02 |
| q04h | +0.24 | +2.65 | -2.44 (0.87) | -3.52 (2.30) | +3.37 (1.79) | -2.29 (0.74) | 0.38 / 0.37 / 0.25 | -0.02 |
| q07s | -5.72 | -5.91 | +0.20 (1.03) | +3.31 (7.81) | -0.86 (7.60) | -2.25 (0.81) | 0.52 / 0.13 / 0.35 | +0.01 |
| q09h | -7.84 | +0.28 | -8.30 (1.58) | +3.66 (2.23) | -4.90 (2.24) | -7.07 (1.21) | 0.23 / 0.31 / 0.45 | -0.18 |
| q12s | +4.11 | -0.25 | +4.38 (1.06) | +3.61 (1.93) | -3.08 (1.78) | +3.85 (0.96) | 0.34 / 0.29 / 0.37 | +0.01 |
| q15h | -3.31 | -1.05 | -2.13 (1.28) | +11.51 (7.92) | -10.39 (7.29) | -3.25 (1.45) | 0.46 / 0.41 / 0.13 | +0.14 |
| q15s | -1.00 | -1.03 | +0.09 (0.54) | +17.05 (7.88) | -16.68 (7.72) | -0.28 (0.62) | 0.50 / 0.49 / 0.01 | +0.07 |
| q11s | -1.37 | -0.55 | -0.81 (0.61) | +3.38 (4.23) | -3.92 (4.23) | -0.26 (0.56) | 0.45 / 0.52 / 0.03 | +0.01 |
| q14s | -2.58 | +1.57 | -4.15 (0.77) | +4.65 (2.24) | -4.84 (2.12) | -3.96 (0.82) | 0.35 / 0.36 / 0.29 | -0.00 |
| q13s | +2.56 | +1.69 | +0.79 (0.93) | +5.68 (19.12) | -4.51 (19.06) | -0.38 (1.07) | 0.54 / 0.43 / 0.04 | -0.08 |
| q07h | -5.49 | -6.62 | +2.55 (2.03) | -21.39 (16.29) | +24.68 (15.68) | -0.74 (1.28) | 0.46 / 0.53 / 0.02 | +1.41 |
| q03s | +1.50 | +0.19 | +1.32 (1.53) | +9.36 (6.01) | -9.53 (6.29) | +1.50 (1.10) | 0.46 / 0.47 / 0.07 | +0.01 |

Closure GN + NL - C: mean absolute gap .21 real and .16 map. The rms gap is 7.0 % (real) and 10.4 % (map) of the rms of C. The sum orig + transport + direct = NL is true by construction and is not a check.

## Post hoc: direct against the net rest (recount.txt, not sealed lines)
The step does not affect this two-way cut. The rest is orig + transport.

| | real | map |
|---|---|---|
| rms of direct | 5.78 [4.60, 7.34] | 3.22 [2.55, 4.23] |
| rms of the net rest | 1.51 [1.08, 2.43] | 1.35 [.99, 2.07] |
| panels where direct is the larger | 12 of 12 [10, 12] | 7 of 12 [6, 11] |

- The map's direct term alone predicts the real NL as well as the map's whole NL does: R1 .57 [.31, .69] against .57 [.31, .66].
- The real direct term is more than 2 window SE from zero on 10 of 12 panels. The exceptions are q07s and q03s.

## q07
| | GN | NL (SE) | net rest (SE) | direct (SE) | closure | map NL | map direct |
|---|---|---|---|---|---|---|---|
| q07s | -6.71 | -0.48 (2.17) | +2.68 (1.04) | -3.16 (1.71) | -0.12 | +0.20 | -2.25 |
| q07h | -8.82 | -0.86 (1.96) | +3.28 (1.30) | -4.14 (2.11) | +1.55 | +2.55 | -0.74 |

- On q07 the contrast C is almost all GN. NL is within its own noise on both panels.
- The direct term is present and negative. The net rest is positive and offsets most of it. These are the two largest net rests of the 12 panels.
- The map has the right sign of the direct term on both, but it is far too small on q07h.
- On q07h the closure gap (+1.55) is larger than NL itself (-0.86). Its NL should not be interpreted.
- No verdict changes without q07.

## The cross (stage 3, first 8 windows)
A is the map and 0 is K0. N_A - N_0 = output term + curvature term. The crossed products are diagnostics, not realisable networks. K0 closes poorly (35 % rms, morning addendum).

| panel | N_A | <q_A-p, Z_0> | <q_0-p, Z_A> | N_0 | output term | curvature term | real NL |
|---|---|---|---|---|---|---|---|
| q08s | +5.76 | +6.89 | +12.25 | +17.12 | -8.36 | -3.00 | +12.80 |
| q04h | -2.29 | -5.00 | -3.17 | -7.29 | +1.59 | +3.42 | -4.37 |
| q07s | +1.90 | -0.69 | -0.26 | -2.99 | +2.23 | +2.66 | +0.31 |
| q09h | -10.80 | -0.56 | -19.13 | +5.09 | +1.34 | -17.23 | -6.67 |
| q12s | +3.93 | +4.29 | +4.44 | +7.12 | -1.67 | -1.53 | +4.88 |
| q15h | +0.53 | +3.80 | -2.49 | +9.96 | -1.57 | -7.86 | -0.93 |
| q15s | -0.28 | +7.06 | +0.71 | +11.29 | -2.61 | -8.96 | -1.20 |
| q11s | -1.32 | -1.95 | -3.49 | -3.76 | +1.99 | +0.45 | -4.62 |
| q14s | -2.82 | -3.34 | -8.67 | -3.97 | +3.24 | -2.09 | -5.52 |
| q13s | -0.67 | +4.70 | +6.11 | -0.10 | -0.99 | +0.42 | +4.62 |
| q07h | -1.01 | -0.91 | -2.72 | -0.82 | +0.81 | -1.00 | -4.71 |
| q03s | -0.75 | +0.71 | +3.44 | +15.04 | -9.26 | -6.53 | -0.67 |

- m8 holds: the curvature term is .75 of the rms of N_A - N_0, and the output term is .46 [.30, .68].
- This is an rms result. The curvature term is the larger one on only 6 of 12 panels [5, 10] (*post hoc*).
- Against the real NL (R1): N_A .61 [.11, .68], q_A with Z_0 .45 [-.96, .64], q_0 with Z_A .43 [-.97, .67], N_0 -1.13 [-6.57, .14].
- Either swap alone recovers a similar part of the gain in point value, and neither is separated from zero. The cross does not single out the curvature as the source of the map's advantage over K0.

## Gates
- g1, FULL against this morning's arrays, on the sealed windows, a node and window: real 1.1e-8 GN and 1.2e-8 NL nat, map 6.6e-9 and 1.3e-8. Tolerance 1e-3 nat. PASS.
- g2, K0 has no transport and no direct term: at most 2.2e-6 nat a window. PASS.
- g3, mutant with jumps frozen at their clean value: NL_orig moves by -19, +41, -15, +7 on the four windows of q17h. CAUGHT.
- g4, step: direct is stable (4.78, 4.85, 4.85, 4.83 at h = .2, .1, .05, .025). orig is not (-8.47, -6.68, -6.24, -6.09). Richardson gives -6.08.
- g5, first derivatives of T against FULL: the relative gap falls as h^2 (.0213 to .0006). PASS. On the sealed windows at h = .2 the largest gap is .076 real and .063 map.
- g2 to g4 ran on NOISE quadruplets and FIT windows, never on a panel.

## Limits
- The split is a telescoping one with a fixed order: transport is measured with the direct term absent. Another order was not measured.
- NL_orig is taken at the coded model's node state, not at the original's own state.
- The near-exact cancellation of orig and transport is an observation. Its cause was not tested.
- The brackets resample windows only. They do not cover the choice of panels, the model or the container.

## Cost
0 dollar, Mac only. GPU lock 5,663 s (*computed* from gpu_seconds.txt): gates 882, stage 1 2,202, stage 2 2,226, refused start of stage 3 20, stage 3 333. Seal 13:23:12, last array 14:42:58.

## Departures
1. The first definition (variant P) was dropped before the seal. It did not isolate the direct term. The main session adopted T.
2. A Richardson pass of F was added beside the primary numbers, before the seal.
3. I stopped gates2 before the seal, once the step convergence was read. Its remaining cases did not run.
4. The lock total passes the first cap of 5,400 s. The gates took 882 s. The main session lifted the cap to 7,200 s for stage 3 only.
5. The sealed guard refused stage 3. It then ran through run_s3.py, which executes the sealed main.py with that one budget assert off. The wrapper was hashed at 13:59:14, before it ran.
6. The readout of stages 1 and 2 was printed before stage 3 ended. The code of stage 3 and the readout were already sealed.
7. recount.py was written after the readout. Its post hoc rows are not sealed lines.

The container copy and the node cache are deleted. No AutoQuant confirmation window and no test window was read: frozen.py asserts the first, and the second follows from the validation lot it loads.

## Files
s1.npz and s2.npz hold panels x nodes x windows x positions x (GN, NL, <q-p,Z_T>, <q-p,Z_F>, <q-p,Z_F> by Richardson). s3.npz holds panels x nodes x 8 windows x positions x (N_A, <q_A-p,Z_0>, <q_0-p,Z_A>, N_0).
readout.txt is the sealed readout. recount.txt is the second computation. Hashes are in RESULTS.sha256.
