# Interactions at equal served bytes: the clean-map propagation against five rivals (theory10/interact)

On the .5 b/w container: YES for the interactions, and weakly yes for how they change with context. The full clean-map
propagation P3 is the only one of the six predictors with a positive amplitude score: R1 .49, against -.02 to -1.82 for
the others. It beats the Gram and the map's pairs by more than their bootstrap interval, its predicted C correlates at .70
with the real C, and it gets the sign right on 11 of the 12 panels whose C is beyond noise. It also predicts the change of
C with context: R5 .35, against .08 for the next best. On GPTQ 3 bits: NO resolvable answer. The interactions sit at the
noise floor (27 of 32 panels inside 2 SE). P3 is first only nominally (R1 .13, interval [-1.60, .40]), and no
predictor follows the change with context (P3's R5 -.20). On neither anchor does the interaction change a choice once the
individual effects are known, and on GPTQ even the measured interaction is mostly noise.

Everything below is *measured* on EVAL (validation chunks 64 to 95, 32 windows), read once after the seal, unless
labelled *computed* or POST HOC. Mac GPU, 5,051 s of lock in all, 0 dollar.

## Seal and checks
- Code hashed at 21:30:30 (PRESEAL-CODE.sha256), before any map, noise or prediction ran. Lines and odds hashed at
  21:31:34 (PRESEAL-LINES.sha256), before any noise or prediction output was read. Final seal at 22:31:42
  (SEAL.sha256: LINES.md fb637ca3, PREDICT.md c5d96a76, interact.py a748ce7b, panels.json 30ab421a, PREDICTIONS-A.csv
  68c2de81, PREDICTIONS-B.csv 871247da, report.py 3d0d5174). EVAL was opened at 22:32:08 for A and 22:45:00 for B
  (clock.txt). eval-A.npz is 1193234f and eval-B.npz is 444c89fb.
- Code checks: joint KL on the bench's 32 validation windows was 2.4024 against 2.4024 stored (container) and .7500
  against .7500 (GPTQ). With all groups restored, every propagated model gives KL 0. With one coded group, all three
  propagations equal the exact single KL. The Gram's (KL(+t) + KL(-t))/2 matches t^2 J_ii within .13 %.
- Bytes: restoring a group adds A 12,220,956 (attention) or 18,331,168 (MLP) served bytes, and B 10,027,008 or
  15,040,512. Each anchor has one value per type, and the four allocations of every panel were checked equal.

## Noise (read before the scores)
| | median abs C | median SE(C) | panels inside 2 SE | R1 ceiling, EVAL noise only | same with P3's PRED-lot noise (POST HOC) | median abs dC | median SE(dC) |
|---|---|---|---|---|---|---|---|
| A, container (anchor KL 2.267) | .00235 | .00129 | 20 of 32 | .887 | .799 | .00358 | .00169 |
| B, GPTQ 3 bits (anchor KL .698) | .00051 | .00047 | 27 of 32 | .507 | .074 | .00068 | .00063 |

Panels inside noise: A q00s q00h q01s q01h q02s q02h q03h q04s q05s q05h q06s q06h q08h q09s q10s q10h q11h q12h q13h q14h.
B: every panel except q01h, q08s, q08h, q09h and q11s. The interactions are about ten times smaller than the individual
differences: the median abs bracket is .026 nat on A and .0023 on B. B is at the resolution floor: even a perfect
predictor carrying P3's prediction-lot noise would score about .07.

## Readings (all 32 panels of an anchor; menus beside)
R1 = 1 - sum (C_pred - C_real)^2 / sum C_real^2, with its bootstrap interval (quadruplets by menu x EVAL windows x PRED
windows). R2 = sign of C. R3 = inversions, in the mode that uses the real main effects and the predicted C. R4 = regret
of the choice among the four equal-byte allocations, mean over panels in mK: "main" uses the real main effects plus the
predicted C, "own" uses the predictor's own D. R5 = the R1 score applied to dC = C(half) - C(small), followed by the sign
accuracy on dC.

| anchor | predictor | R1 [interval] | R1 M1 / M2 | R2 sign | R3 (real 0 on A, 2 on B): found / announced | R4 main | R4 own | R5 | dC sign, all / beyond noise |
|---|---|---|---|---|---|---|---|---|---|
| A | P0 zero | 0 | 0 / 0 | n/a | 0 / 0 | .01 | n/a | 0 | n/a |
| A | P1 K0 | -1.820 [-6.92, -.49] | -2.74 / -1.42 | 50.0 % | 0 / 1 | .04 | 5.72 | -1.94 | 50 / 43 % |
| A | P2 scalar | -.017 [-.90, .36] | -.92 / .38 | 65.6 % | 0 / 0 | .01 | 6.76 | .08 | 50 / 71 % |
| A | **P3 full map** | **.491 [-.41, .67]** | .49 / .49 | **68.8 %** | 0 / 0 | .05 | **1.33** | **.35** | 75 / 71 % (5 of 7) |
| A | P4 Gram | -.930 [-4.81, -.01] | -1.74 / -.58 | 31.2 % | 0 / 0 | .02 | 10.67 | 0 | n/a |
| A | P5 map pairs | -1.186 [-2.94, -.28] | -2.50 / -.61 | 25.0 % | 0 / 0 | .01 | n/a | 0 | n/a |
| B | P0 zero | 0 | 0 / 0 | n/a | 0 / 0 | .00 | n/a | 0 | n/a |
| B | P1 K0 | .022 [-1.24, .31] | -.03 / .04 | 46.9 % | 1 / 2 | .01 | 3.30 | -.11 | 38 / 0 % |
| B | P2 scalar | .006 [-1.30, .29] | -.05 / .02 | 56.2 % | 1 / 2 | .01 | 1.92 | -.47 | 25 / 0 % |
| B | **P3 full map** | **.131 [-1.60, .40]** | -.21 / .24 | **59.4 %** | 1 / 2 | .01 | **1.91** | -.20 | 56 / 0 % (0 of 1) |
| B | P4 Gram | -.298 [-1.42, .16] | -.37 / -.28 | 43.8 % | 1 / 1 | .02 | 2.12 | 0 | n/a |
| B | P5 map pairs | -.790 [-3.05, .13] | -1.93 / -.43 | 37.5 % | 2 / 2 | .02 | n/a | 0 | n/a |

Paired bootstrap of differences: on A, R1(P3) - R1(P5) = +1.68 [+.47, +3.18] and R1(P3) - R1(P4) = +1.42 [+.28,
+4.99]; on B, +.92 [-.77, +2.56] and +.43 [-1.13, +1.19]. Own regret P3 - P4: A -9.34 mK [-20.43, +.02], B -.21 mK
[-2.46, +2.37]. In own mode no predictor finds either of B's two real inversions.

## Lines
| line | odds it holds | verdict |
|---|---|---|
| (a) P3 highest R1 on each anchor; KILL if below 0 | .20, kill .45 | HOLDS, not killed. But on B the order is inside the noise, and P3's own interval includes 0 on both anchors |
| (b) P3 beats P5 and P4 beyond the interval on one anchor | .40 | HOLDS on A; fails on B |
| (c) C changes with context beyond noise on 11 of 32 or more | .65 | FAILS: 8 of 32 (A 7 of 16, which would pass a per-anchor third; B 1 of 16) |
| (d) P3's sign of dC above 60 % beyond noise | .55 | HOLDS narrowly: 5 of 8 (62 %); A 5 of 7, B 0 of 1. Five of eight is weak evidence |
| (e) P3's own regret not above P4's | .75 | HOLDS on both: P3 is lower on A (interval reaches +.02) and tied on B |

## What does not hold, and what to watch
- The decision question is empty here. There are no real preference inversions on A (0 of 32) and two on B. With the
  real main effects, every predictor's R4 regret is at most 1.31 mK on one panel and at most .05 mK on average. Knowing
  the interaction does not change a choice among these four allocations. The own-mode regret, where P3 is best, mostly
  measures how well each method gets the INDIVIDUAL effects, not the interaction.
- P3 per combination is not cheaper than measuring. A propagated allocation costs about .20 s a window, and a measured
  one about .18 s (*measured*: 410 s for 2,048 allocation-windows a map, 748 s for 4,096). Its value is that it never
  runs the compressed model, not that it saves passes. The pairs P5, the only context-free shortcut taken from the map,
  fail on A.
- POST HOC: on A the two predictors read at the original state anticorrelate with the real C. P4 has r = -.23 and P5 has
  r = -.37, with signs right on 31 % and 25 % of panels; P3 has r = +.70. P3's least-squares scale is .99, so it is
  calibrated, not only correlated. A conjecture that was not tested: the KL is convex in the damage near the original
  and concave near a saturated container, so second-order terms read near the original have the wrong sign at the
  container. On B, P4 and P5 have r = -.08 and -.01.
- POST HOC, unexplained: on B, dC is positive on 14 of 16 quadruplets. Under random labels its sign should be symmetric
  (unadjusted sign test p about .004). Most of these dC values are inside their noise.
- The scalar map P2 recovers part of P3's skill on attention-plus-MLP panels of A (R1 .38 on M2) and none on four-MLP
  panels (-.92). The original transport K0 (P1) is the worst on A: its level is off by a factor of about 3.

## Departures
- Schedule change only: the 19:30 hard stop was replaced by 01:00 on 2026-12-30 by the main session (wrong clock
  reading); everything ended by 23:00.
- The seal was written in three steps (code, lines and odds, then predictions), as LINES.md states. Before the final
  seal, report.py was dry-run on FAKE eval files built from the predictions (rtest/mkfake.py). No real panel value was
  read, and the fake files have been deleted.
- The Gram was computed on PRED, not on FIT: the brief said "maps, Gram and fits on a FIT lot", while LINES.md
  evaluates every predictor on PRED. The maps were fitted on FIT.
- P1 is mask/'s law K0 run per combination. P2's scalar is tr(G'E)/tr(G'G). The Gram uses a central difference at t =
  +-.05. R3 and R4 have two modes, and P5 has no own mode. The same 16 quadruplets serve both anchors. EVAL was read
  before, by refpoint, on the 1.0 b/w anchor.
- The bootstrap for line (b) resamples the PRED windows too, as sealed. That adds noise to every predictor and pulls
  every R1 interval down; P3's .49 lies near the top of its own [-.41, .67].
- One model, one draw of each lot, 16 quadruplets. The "noise" pre-seal pilot used two non-panel quadruplets on FIT.

## Cost by predictor (*measured* seconds on PRED, 16 windows, A / B; window-passes *computed*, one = one forward of the original on one window)
| predictor | seconds | window-passes |
|---|---|---|
| P0 | 0 | 0 |
| clean maps (P2, P3, P5 use them), on FIT | about 6 | 16 clean passes + 55 coded groups on the clean stream |
| P1 + P2 + P3 together, 128 allocations | 1,231 / 1,252 (about 410 a map) | 5,672 (1,891 a map) |
| P4 Gram | 181 / 192 | 896, plus 225,280 directions through the 151,936-logit unembedding |
| P5 map pairs | 140 / 147 | 675 |
| real evaluation (reference), 128 allocations x 32 windows | 748 / 794 | 3,813 |

Files: report.txt (the sealed report.py's output), posthoc.txt (posthoc.py), table.csv, eval-A.npz and eval-B.npz,
pred-A.npz and pred-B.npz, noise-A.npz and noise-B.npz, the log/ directory, clock.txt and gpu_seconds.txt. The untarred
container weights are removed. The maps (maps-A.pt and maps-B.pt, 0.46 GB) are kept because they are hashed in the
seal. The directory holds 441 MB.
