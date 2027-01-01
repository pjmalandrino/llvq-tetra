# The term that vanishes at the intact model carries the interaction on the .5 b/w container (theory10/curv)

**Verdict.** On the .5 b/w container the curvature term NL = E (q - p)' d2z, exactly zero at the intact model, carries the interaction:
it has the sign of C on 11 of the 12 panels beyond noise and scores R1 .74 against C alone; the intact-model Gram A0 scores -.13. That
NL carries the sign holds on both paths (gate 11 of 12, gauge-fixed weights 8 of 8). That NL is the LARGEST of the three mechanisms holds only on the output
gate (median share .70); on the weight path the Jacobian effect is about five times larger and mostly cancels A0 and the metric. The
clean-map propagation captures the term in part: its own NL tracks the real NL at r .77, R1 .57 (sign 9 of 12), while its GN is nearly
exact (r .97, R1 .92); most of what P3 misses is in NL.

Two corrections to the question itself.
- The Gram is better described as uninformative at the container than as wrong in sign. A0 is beyond 2 SE on 2 panels of 12, and its r with C is -.13, window interval [-.46, .19].
- At GPTQ 3 bits the vanishing term does not dominate: NL alone scores .47, GN .79. Both are inside noise panel by panel.

All numbers are *measured* on EVAL (validation chunks 64-95) unless marked. Units 1e-3 nat where stated. SE = window bootstrap. The C of yesterday's
32 panels was known before: R-A explains it, it does not predict it.

## Seal
- SEAL.sha256 (5326a993) at 08:05:45, before any panel was decomposed: LINES.md ab98fa89, PREDICT.md fe6657ac, code, sets, gate logs.
- SEAL-ADDENDUM-1 at 08:19:20, before any sealed output was read: a budget cut (below).
- SEAL-ADDENDUM-2 at 09:29:55, AFTER R-A, R-B, R-C and R-F were read: a K0 ablation. It DID NOT RUN (lock budget guard).

## What path the statement is about
C is path independent; its split is not. Output gate (primary): group output = (1 - t) orig(h) + t coded(h). Weight path (secondary): weights
interpolated. The gate was chosen before the seal because the raw weight path failed closure on a non-panel quadruplet (.16 nat a window for a C of .0008). Cause,
measured: a gauge. The container stores the attention's v at 2,300 to 4,000 times the original's norm and o correspondingly small, so halfway along the raw path the
group's output is 1,400 to 2,000 times the original's. One scalar a k/v head repairs it (function unchanged; same quadruplet closes within .0014). On the gate,
"parameters" are the gates and NL is how one group's gate changes another's effect on the logits; it is not weight-space curvature.

## Gates
| check | reached |
|---|---|
| corners against yesterday's eval-A.npz, all 32 panels (after the seal) | 4.2e-6 nat largest window gap; CE 2.6e-6; top-1 one position of 256 |
| A0 against yesterday's Gram, same PRED windows (before) | 7.5e-6 |
| map model against yesterday's P3, one public panel (before) | 3e-6 |
| closure GN + NL against C, gate, 12 panels, 32 windows | mean abs gap .00013; rms gap / rms C .052; ONE panel over the sealed .0006: q07h, .0011 |
| closure, weight path, 8 panels, 8 windows | mean abs gap .0011; 4 of 8 over .0006 (largest .0030, q07h) |

2 x 2 Gauss-Legendre nodes, step .2, five states a node. The weight-path split is therefore good to about 17 % of C (rms).

## R-A. Split of C, .5 b/w container, output gate, 12 panels beyond noise, 32 windows (1e-3 nat, SE)
| panel | C | GN | NL | A0 | metric | Jacobian |
|---|---|---|---|---|---|---|
| q08s | +12.68 (1.85) | -.65 (.33) | +13.30 (1.76) | -.96 (.65) | +1.09 (.44) | -.79 (.61) |
| q04h | -4.53 (.75) | +1.17 (.39) | -5.73 (.71) | +4.11 (.94) | +3.25 (.80) | -6.19 (1.00) |
| q07s | -9.21 (1.52) | -6.28 (.60) | -3.03 (1.42) | -2.59 (1.58) | -.73 (.76) | -2.96 (1.48) |
| q09h | -5.72 (.98) | +.25 (.28) | -5.95 (.94) | +.47 (.59) | +.81 (.44) | -1.03 (.55) |
| q12s | +6.05 (1.20) | -1.37 (.39) | +7.40 (1.08) | -1.98 (.43) | -1.27 (.40) | +1.88 (.50) |
| q15h | -5.77 (1.65) | -1.04 (.60) | -4.75 (1.28) | +.20 (.63) | -.68 (.54) | -.56 (.70) |
| q15s | -4.89 (1.48) | -.78 (.52) | -4.14 (1.21) | +.20 (.63) | -.37 (.52) | -.60 (.70) |
| q11s | -2.46 (.79) | -.16 (.34) | -2.23 (.78) | -2.07 (1.10) | +.15 (.46) | +1.76 (.81) |
| q14s | -3.38 (1.08) | +2.38 (.30) | -5.78 (1.00) | +.84 (.72) | -.47 (.51) | +2.01 (.59) |
| q13s | +5.60 (2.28) | +.49 (.91) | +5.05 (1.73) | -.20 (.86) | -.67 (.62) | +1.36 (1.04) |
| q07h | -4.76 (2.33) | -7.53 (.89) | +3.90 (1.80) | -2.59 (1.58) | -.18 (.96) | -4.75 (1.51) |
| q03s | +3.12 (1.51) | +.24 (.28) | +2.93 (1.52) | -.35 (.71) | -.41 (.45) | +1.01 (.66) |

| predictor of C | 12 panels: sign, r, R1 | 20 panels inside noise (8 windows): sign, r, R1 |
|---|---|---|
| A0 | 3 of 12, -.13, -.13 | 10 of 20, .19, -.13 |
| A0 + metric | 6, -.10, -.25 | 11, .17, -.43 |
| A0 + Jacobian | 9, .32, +.12 | 10, .17, -.19 |
| **A0 + curvature** | **11, .93, +.86** | 14, .77, +.38 |
| GN (everything but curvature) | 7, .30, +.09 | 11, .30, +.09 |
| **NL alone** | **11, .88, +.74** | 17, .88, +.74 |

- Median |NL|/|C| is .92, median |GN|/|C| .17. Median shares of |metric| + |Jacobian| + |NL|: .10, .21, .70 (metric first: .12, .24, .64; Jacobian first: .09, .16, .75).
- Exceptions: q07 (four MLPs). GN carries q07h alone and two thirds of q07s.
- On the 20 panels inside noise the median shares are metric .22, Jacobian .41, curvature .37. Shares of noisy terms are not evidence; the signed scores above are.
- The CE contrast follows C on every panel in sign. The top-1 contrast is noise.
- POST HOC, selection: the 12 panels were chosen on the same windows. On split halves NL from one half has the sign of C from the other half on 11 of 12, both ways (r .58, .85). A0 gives 7 and 2 (r +.36, -.54).

Weight path, 8 panels, 8 windows: NL alone 8 of 8, r .95, R1 .89; GN 4 of 8, R1 .36; A0 2 of 8, R1 -6.8. Pooled sizes: Jacobian .211, metric .095, NL .045, |C| .051 nat. A0 + curvature fails
there (2 of 8): A0 is large and wrong, and the Jacobian effect must first cancel it. The two paths agree on the two-term split (r .96 on NL, .99 on GN, POST HOC).

## R-B. D''(s) along original -> anchor, all groups, 16 windows
GN >= 0, so D'' < 0 implies NL < 0 by identity. The finding is where, and by how much.
| anchor (D at s = 1) | path | D'' at 0, .5, 1 (SE) | NL/GN at .5, 1 | mean abs NL / mean GN | levels of 17 with D'' < 0 beyond 95 % |
|---|---|---|---|---|---|
| GPTQ 3 bits (.712) | gate | +1.07 (.04), +1.40 (.08), +4.85 (.27) | -.25, -.39 | .28 | 0 |
| | weights | +.88 (.04), +1.58 (.08), +5.14 (.34) | -.19, -.48 | .33 | 0 |
| 1.0 b/w (1.278) | gate | +2.87 (.19), +2.74 (.35), +2.52 (.47) | -.47, -.64 | .50 | 0 |
| | weights | +15.7 (1.0), -1.55 (.40), +5.28 (.42) | -1.34, -.14 | .68 | 6 (s .375 to .6875) |
| .5 b/w (2.334) | gate | +5.59 (.43), +4.68 (.82), -1.09 (.53) | -.63, -1.14 | .65 | 1 (s = 1) |
| | weights | +38.9 (2.3), -3.54 (.45), +4.55 (.87) | -1.46, -.49 | .80 | 9 (s .25 to .75) |

- NL is negative at every s > 0, on both paths and all anchors: the network's curvature always works against the output geometry along the coding path.
- On the gate the .5 b/w path is convex up to s = .5, then nearly linear (D'' +1.1 to +.1 from .56 to .875, each within 2 SE of zero), then weakly concave at the end. The one negative level is a pointwise test among 17; corrected for that, it is not significant.
- On weights the concavity is unambiguous, but in the MIDDLE of the path; at the container itself D'' is positive. "Concave near saturation" is thus a statement about a path, not about the container.
- Direct second differences of the KL agree within .02 to .07 rms, .36 on the .5 b/w weight path.

## R-C. Same split on three anchors, output gate, the same 8 panels, 16 windows
| anchor | median abs C (1e-3) | NL alone: sign, r, R1 | GN: sign, r, R1 | A0: sign, r, R1 | median share metric / Jacobian / NL |
|---|---|---|---|---|---|
| GPTQ 3 bits | .69 | 6 of 8, .62, .47 | 7 of 8, .92, .79 | 6 of 8, .01, .02 | .20 / .48 / .34 |
| 1.0 b/w | 1.62 | 8 of 8, .98, .90 | 3 of 8, -.66, -.32 | 2 of 8, -.69, -1.17 | .18 / .15 / .44 |
| .5 b/w | 5.28 | 8 of 8, .91, .83 | 4 of 8, .28, .09 | 2 of 8, -.31, -.37 | .09 / .22 / .67 |
On GPTQ no GN and no NL is beyond 2 SE on any panel. That row is a direction, not a result.

## R-D. The .5 b/w container's errors scaled by s, output gate, 6 panels, 16 windows
| s | mean D of the 6 panels | A0 (times s^2) against C: sign, R1 | GN: sign, R1 | NL alone: sign, R1 | pooled abs NL / abs C |
|---|---|---|---|---|---|
| .25 | .11 | 5 of 6, +.81 | 6, +.82 | 4, +.32 | .51 |
| .5 | .46 | 4 of 6, +.69 | 5, +.90 | 6, +.04 | .39 |
| 1 | 1.67 | 1 of 6, -.43 | 3, +.14 | 6, +.83 | .86 |
- At s = .125 (12 panels, D .015 to .038) C/s^2 is within 2 SE of A0 on 12 of 12, r .93; the sign agrees on 9 (the three misses are within noise of zero). C(.125) and C(1) correlate at -.33.
- The Gram is right near the original and fails between s = .5 and s = 1, D about .5 to 1.7 nat. Corners at .75: q12s has flipped, q04h (+2.6 (1.7)) has not yet.
- The rise of |NL|/|C| is not monotone (.51, .39, .86), on 6 panels.

## R-E. Equal served bytes, other contexts (32 windows, 1e-3 nat; * beyond 2 SE)
| quadruplet | half (known) | r1 | r2 | r3 |
|---|---|---|---|---|
| q08 | +2.51 | -.30 | +3.80* | -.05 |
| q04 | -4.53* | -5.07* | -.49 | +.18 |
| q07 | -4.76* | -.54 | -.57 | -2.42 |
| q09 | -5.72* | -6.23* | -15.19* | -4.46* |
| q12 | +1.23 | +5.24* | +3.23* | +5.07* |
| q15 | -5.77* | -1.74 | -.91 | -6.95* |
| q11 | +1.68 | -2.92* | -.31 | +1.22 |
| q14 | +.40 | -.36 | -6.68* | -3.16* |
No sign change with both values beyond noise (0 of 8). The SIZE does change: 6 of 8 quadruplets have two equal-byte contexts more than 2.64 SE apart (paired, Bonferroni over six pairs), up to 6.8 SE. A pairwise model
cannot represent that. Top-1: 0 of 24 new contrasts beyond 2 SE. CE follows the KL (r .97).

## R-F. Does the clean-map propagation capture it?
| predictor against | C | C - A0 | NL | metric + Jacobian |
|---|---|---|---|---|
| sealed P3 (PRED lot): r, scale, R1 | .88, 1.52, .68 | .82, 1.50, .59 | .72, 1.15, .47 | .53, .34, -.90 |
| A0: r, R1 | -.13, -.13 | -.39, -.27 | -.46, -.37 | .04, -.53 |
Shuffled pairing of P3 against C - A0: 95th percentile of R1 +.28, p under .001.

P3's own propagated model, split the same way, same 16 EVAL windows, against the real terms:
| term | r | scale | R1 | sign of 12 |
|---|---|---|---|---|
| C | .87 | 1.44 | .69 | 11 |
| GN | .97 | 1.16 | .92 | 12 |
| metric | .94 | 1.15 | .86 | 11 |
| Jacobian | .99 | 1.20 | .94 | 11 |
| **NL** | **.77** [.59, .83] | 1.19 | **.57** [.32, .66] | 9 |
- Caution: A0 is IDENTICAL in the two models by construction, and metric and Jacobian effects both contain -A0. Their high scores are partly built in. NL shares no such term; it is the clean test.
- Rms residual of C, map against real: 3.7e-3 nat, of which 3.6e-3 in NL and .9e-3 in GN (POST HOC). P3's amplitude is about a third too small on these panels.

### Derivation attempt
Notation: x the stream reaching group b, H its clean stream, F original group, E coded minus original, G = F(x) - F(H), R_b the Jacobian of the logits with respect to b's output at the current state.
- DERIVATION (gate path). With delta_b = E(x) the jump of gate b, z_b = R_b delta_b. For a upstream of b, x moves by x_a = J_(a to b) delta_a, and
  z_ab = R_b E'(x) x_a + [d2 z / d(out_b) d(gate_a)] delta_b.
  First piece: the coded group's error responds to the inherited change. Second piece: the network downstream of b responds nonlinearly. The first is where the lost response sits.
- DERIVATION. P3 replaces E(x) by e + (F(x) - F(H)) A, hence E'(x) by A F'(x): the clean map enters z_ab at FIRST order in the inherited change. With A = 0 (K0) that piece is exactly zero. So the lost-response operator is a direct factor of the
  vanishing term, multiplied by q - p, which P3 also propagates.
- DERIVATION. P3 carries the metric effect (through its q), the Jacobian effect (e becomes e + G A; J_F becomes J_F (I + A) in coded groups), and in NL the linear part of E' plus the original's own second derivatives. It cannot carry the part of E' not linear in the original's response
  (E' - A F'), nor the coded group's own second derivative beyond A F''.
- MEASURED. The misses are where this puts them: NL .57 against GN .92.
- CONJECTURE, NOT TESTED. That A, and not the original's downstream nonlinearity alone, is what gives P3 its NL. The ablation A = 0 was sealed and did not run. Known only: K0's total C fails (R1 -1.82, yesterday).

## Lines
| line | odds | verdict |
|---|---|---|
| (a) sign(NL) = sign(C) on 9 of 12; KILL if median abs NL / abs C < .50 | .70 (kill .20) | HOLDS: 11 of 12; .92, not killed |
| (b) largest mechanism, gate | curvature .50, Jacobian .47, metric .03 | CURVATURE (median share .70; largest on 10 of 12) |
| (c) D'' < 0 somewhere, .5 b/w | gate .75, weights .85 | HOLDS on both; on the gate at 1 level of 17 and only pointwise |
| (d) share rises over the anchors, under .50 on GPTQ | .45 | HOLDS: .28, .50, .65 |
| (e) small s gives A0: 10 signs of 12 and r .90 | .60 | FAILS as sealed: 9 signs; r .93 passes, and 12 of 12 are within 2 SE |
| (f) 2 of 8 change sign at equal bytes | .40 | FAILS: 0 of 8 |
| (g) P3 tracks C - A0 | .70, partly known | HOLDS: .59 against .28 (shuffled) and -.27 (A0) |
| (h) the map's own NL tracks the real NL | .50 | HOLDS: r .77, R1 .57 |
| (i) the paths disagree on the dominant mechanism | .50 | FAILS as sealed: Jacobian on both (gate .0368 against NL .0353). See below |
| A0 + NL beats the two other single corrections on signs | .45 | HOLDS: 11 against 9 and 6 |

(i) is fragile. It was judged on 8 windows after the budget cut. On the gate the two sizes are tied there, and with more windows of the same panels NL dominates (POST HOC: .036 against .026 on 16, .047 against .019 on 32), since noise inflates pooled absolute values. The honest reading: the
paths DO differ on which of the three mechanisms is largest, and agree that NL carries the sign.

## What does not hold, and limits
- "The Gram has the wrong sign" is weaker than reported yesterday: at this precision A0 is close to no information.
- The three-mechanism ranking is a property of the path. The two-term split was stable over the two paths tried; two paths are not all paths.
- "KL concave near a saturated container" is not confirmed as a property of the container (R-B).
- One model, one container builder at two rates, 10 quadruplets behind the 12 panels. The panels were selected on the same EVAL windows.
- Nothing here changes a choice: the interactions are still about ten times smaller than the individual effects, and P3 costs as much as a measurement.
- The identity is textbook (Gauss-Newton plus residual curvature). What is ours is the measurement and the place of the clean map in it.

## Departures from the brief
- Output gate instead of the weight path as primary (agreed by the main session before the seal).
- The 1.0 b/w anchor is `theory7a/w/Q06`, not `theory/untrained/b1.0` (another container: 1.396 nat, not 1.243).
- float32 readout on the GPU instead of float64: checked equal within 1e-6 on one non-panel window.
- Addendum 1: the 20 panels inside noise and the weight path went from 16 to 8 windows, and the last stages were reordered. No split at s = .75; no decomposition in R-E (both sealed cuts).
- Addendum 2 (K0 ablation) not run: 10,496 s used, its guard was 10,200.
- The main launcher was stopped by PID between two stages to apply addendum 1. No launcher or running module was edited; curv.py was replaced before the seal, between runs (old copy curv_v1.py).
- Pre-seal smoke test: one GPTQ NOISE panel and a 1.0 b/w R-B on 4 FIT windows were computed; the R-B file was not read.

## Cost
10,516 s of Mac GPU lock (1,518 before the seal), under the 10,800 cap. 0 dollar. No download, no test split.

Files: report.txt (analyze_b.py), posthoc.txt (posthoc.py), the stage .npz files, LINES.md, PREDICT.md, ADDENDUM-1.md, ADDENDUM-2.md, SEAL*.sha256, curv.py, path.py, main.py, main_b.py, main_c.py (not run to completion), gate*.py, smoke.py, log/, clock.txt,
gpu_seconds.txt. The untarred container is removed.
