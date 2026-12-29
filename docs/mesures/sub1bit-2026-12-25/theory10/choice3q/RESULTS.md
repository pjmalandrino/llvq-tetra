# RESULTS: the clean map against the gradient with every group at 3 bits (Qwen3-0.6B-Base, 55 groups)
**Anchor A (independent GPTQ, 3 bits): NO. The clean map chooses worse than the gradient at 1 and 3 groups (by .028 and .054 nat, 45 and 38 % of the gradient's gain), ties it at 6, picks the same set at 12 and beats it at 27. Line (a) fails there, without reaching the kill (two sizes, the kill is three). Anchor B (plain rounding, 3 bits): YES. Never worse, better at 12 and 27; but at 1 and 3 the two picked the same set, so only three sizes test it.** choice2's result does not carry over whole to 3 bits: it does for 6 groups or more, not for small moves on GPTQ.

*Measured* Tue Dec 29 2026, 11:51 to 12:37 CET, 2,680 s of Mac GPU, 0 dollar. Sealed 11:46:35 (LINES.md d995a6a3, PREDICT.md b91be15a, choice3q.py 94d73261, lots.json 45b7f58b). Decisions hashed: A 12:04:47 (df523f20), B 12:15:47 (6cfc7b88). EVALUATE opened after both, once an anchor: A 12:16:11, B 12:26:25. Test split never read.

Code check: joint KL on the bench's 32 validation windows .75005 (A) and 1.61739 (B), equal to the stored ones, largest window gap 4e-5. Slope by gradient over finite difference .9999 and 1.0003; gates at 1 equal the restoration by weights.

## Table (EVALUATE, 32 windows; mean KL of the set, nat; in brackets the regret against the best set of the list: PRIMARY window median; mean [CI95])
Anchor A, GPTQ. Anchor KL .7759, top-1 agreement 59.4 %, CE 3.540.
| k | CM clean map | G gradient | PS plain sum | O2 second order at the original | 8 random: mean, sd |
|---|---|---|---|---|---|
| 1 | .7415 (.0269; .0284 [.0210, .0359]) | .7139 (.0015; .0009 [-.0052, .0069]) | .7595 (.0504; .0465 [.0381, .0548]) | = PS | .7638, .0043 |
| 3 | .6885 (.0693; .0665 [.0546, .0785]) | .6341 (.0166; .0121 [.0037, .0206]) | .7071 (.0934; .0851 [.0702, .1000]) | .6766 (.0533; .0546 [.0424, .0668]) | .7174, .0234 |
| 6 | **.5293** (0) | **.5293** (.0011; .0001 [-.0088, .0089]) | .5738 (.0407; .0445 [.0335, .0555]) | .5544 (.0246; .0251 [.0153, .0349]) | .6631, .0388 |
| 12 | **.3525** (0) | same set as CM | .3781 (.0220; .0256 [.0143, .0369]) | .4035 (.0477; .0510 [.0405, .0615]) | .5328, .0463 |
| 27 | .1585 (.0052; .0062 [.0029, .0095]) | .1852 (.0276; .0329 [.0235, .0424]) | .1562 (.0042; .0039 [.0007, .0072]) | .1556 (-.0001; .0033 [-.0021, .0087]) | .3423, .0380 |

Best at 1: attention of block 8 (.0628 of gain), the true best of 55; best at 3: Gc, the gradient with its own cost (.6220); best at 27: TC, the type-constant sum (.1523).

Anchor B, rounding. Anchor KL 1.6280, top-1 agreement 42.9 %, CE 4.387.
| k | CM clean map | G gradient | PS plain sum | O2 second order at the original | 8 random: mean, sd |
|---|---|---|---|---|---|
| 1 | **1.4446** (0; the true best of 55) | same set | same set | same set | 1.5788, .0359 |
| 3 | **1.1942** (0) | same set as CM | 1.2301 (.0361; .0359 [.0272, .0446]) | 1.3641 (.1619; .1699 [.1479, .1919]) | 1.5052, .0368 |
| 6 | 1.0237 (.0032; .0044 [-.0011, .0098]) | **1.0194** (0) | 1.0885 (.0720; .0692 [.0549, .0834]) | 1.0871 (.0718; .0678 [.0519, .0837]) | 1.3527, .1061 |
| 12 | .8139 (-.0009; .0035 [-.0069, .0138]) | .8227 (.0136; .0123 [.0019, .0226]) | .8308 (.0165; .0203 [.0090, .0316]) | **.8105** (0) | 1.1876, .0531 |
| 27 | **.3960** (0) | .4448 (.0480; .0488 [.0413, .0563]) | .4039 (.0100; .0079 [-.0029, .0187]) | .4070 (.0116; .0110 [.0012, .0208]) | .6798, .1205 |

Paired difference CM - G (negative: the clean map is better), window median; mean [CI95], recounted apart from eval.npz by `posthoc.py`:
| k | A | B |
|---|---|---|
| 1 | +.0321; +.0276 [+.0179, +.0372] | 0, same set |
| 3 | +.0553; +.0544 [+.0396, +.0692] | 0, same set |
| 6 | -.0011; -.0001 [-.0089, +.0088] | +.0032; +.0044 [-.0011, +.0098] |
| 12 | 0, same set | -.0055; -.0088 [-.0171, -.0005] |
| 27 | -.0229; -.0267 [-.0342, -.0192] | -.0480; -.0488 [-.0563, -.0413] |

Gain as a share of the best set's, sizes 1 / 3 / 6 / 12 / 27. A: CM .55 / .57 / 1.00 / 1.00 / .99; G .99 / .92 / 1.00 / 1.00 / .95; PS .26 / .45 / .82 / .94 / .99; random .19 / .38 / .46 / .57 / .70. B: CM 1.00 / 1.00 / .99 / 1.00 / 1.00; G 1.00 / 1.00 / 1.00 / .98 / .96; PS 1.00 / .92 / .89 / .98 / .99; random .27 / .28 / .45 / .54 / .77.
Top-1 agreement, points gained, CM then G: A .84 / 1.78 / 6.75 / 12.49 / 20.95 against 1.60 / 4.82 / 7.52 / 12.49 / 20.20; B 3.86 / 7.47 / 9.92 / 14.58 / 26.57 against 3.86 / 7.47 / 10.55 / 15.04 / 25.61. Cross-entropy change: A -.042 / -.090 / -.247 / -.394 / -.580 against -.064 / -.142 / -.241 / -.394 / -.550; B -.171 / -.414 / -.589 / -.789 / -1.191 against -.171 / -.414 / -.591 / -.783 / -1.150. On B at 12 the clean map is better in KL and CE but .46 point lower in top-1 agreement.

## Verdict of each line
| line | A | B |
|---|---|---|
| (a) CM not worse than G at 4 sizes of 5 | **FAILS**, not killed: worse at 1 and 3 (my odds .72) | **HOLDS** (.70), on three informative sizes |
| (b) PS matches CM at 12 and 27 only (A), 27 only (B) | **FAILS**: at 27 only (+.0023 [-.0026, +.0072]); CM still better at 12 (.026) | **FAILS** as written: at 27 (-.0079 [-.0187, +.0029]) and at 1, where the two pick the same group |
| (c) no harmful CM set | **HOLDS** | **HOLDS** |
| (d) Spearman of CM with the 55 benefits at least .7 | **HOLDS**, barely: .724 | **HOLDS**: .831 |

Harmful sets: 0 at either anchor, for every method and size. Among the 55 single restorations, 0 are harmful at A and 3 at B.
Spearman of the others with the 55 benefits, A / B: G .903 / .904; PS .555 / .328; O2 .574 / .378.
Other forecasts: G's Spearman at least .8 holds on both; CM better than G at one size or more holds on both; G's sets overlap more than CM's at 27 holds on both (realised over summed singles .78 against .85, .64 against .69); O2 not below PS at 3 sizes or more fails on A (2), holds on B (3).

## What the measurements say
1. **Six groups or more: the clean map is as good as the gradient on both anchors, and better at 27**, as at .5 b/w. At half the menu it wins with an interval excluding 0 on all three anchors, choice2's included.
2. **One and three groups: it depends on the coder.** On GPTQ the clean map ranks the attention of blocks 20, 23 and 24 first, near the plain sum's picks (22, 23, 24); the true best are blocks 8, 6, 16 and 11, which it ranks 9, 6, 8 and 12.
3. **Where it goes wrong, post hoc (`posthoc.txt`).** Its slopes over the gradient's, attention at A: .78 in blocks 0 to 9, .67 in 10 to 18, 1.23 in 19 to 27. It under-prices early and middle attention and over-prices late attention. It is not window noise: its ranks agree at .95 between halves of PROPOSE. B shows the same tilt (.68, .63, .95), but there the two largest benefits (MLP 27 and attention 11, .18 each) stand out enough to be found anyway. I have no derivation of the tilt.
4. **The estimated level says nothing about the choice.** The clean map's estimate of the anchor's KL on PROPOSE is within 1 % on A (.7281 for .7344), where it chooses badly at small sizes, and within 4 % on B (1.604 for 1.666).
5. **The plain sum is a better chooser here than at .5 b/w** (gain share at 6: .82 and .89, for .34 there), and it beats the gradient at 27 on both anchors (.029 [.018, .040], .041 [.027, .055]). The crossover with the gradient lies between 12 and 27 of 55 (at 12 the two are not separated on B), not between 3 and 6 as in journal 307 (another menu, 21 classes).
6. **"Additive" is a loose name for these anchors.** The 55 singles sum to .77 (A) and .54 (B) of the anchor's KL, for .83 at .5 b/w in choice2.

## What does not hold
- "The clean map replaces the gradient for choosing what to restore", as a general sentence: false on GPTQ 3 bits for 1 and 3 groups. Counting choice2, it is not worse than the gradient at 13 size-anchor pairs of 15; three of the 13 are identical sets.
- My forecast that a coded group nearer the original makes the clean map nearer the gradient: its rank with the benefits is lower on GPTQ (.72) than at .5 b/w (.80).
- B's "yes" is weaker than its verdict: identical sets at 1 and 3, a tie at 6.

## Limits
One model; two anchors on the same lots and the same random sets, so not two independent tests. Regret is against the best set evaluated, not the optimum (known at size 1 only). The intervals cover the 32 windows, not the draw of the lots. The two anchors' joints were known in advance; not a blind family. No correction for the ten comparisons of line (a); the two failures on A are far from the threshold.

## Deviations
- None from the sealed lines or code: the seal was re-verified before the measured stages and at the end.
- Written in the lines before the seal: guided direct measures dropped; rule R, TC, Gc, O2x, FL kept beside, in no line (in report.txt; R's verification kept the gradient's set at every size but 3 on A).
- `posthoc.py` was written after the reports were read; items 2 and 3 use it.
- The first launch waited about 5 min for another job's lock. The clean maps (cm2.pt) are removed; no weights were written; 25 MB remain.

## Files
LINES.md, PREDICT.md, SEAL.sha256, clock.txt, lots.json, mk.py (changes to choice2.py), choice3q.py, gq.py, run3q.sh, gpu_seconds.txt, log/, posthoc.py, posthoc.txt; in A/ and B/: prices.npz, DECISIONS-A.json, DECISIONS.json, eval.npz, eval_index.json, typeconst.json, report.txt, table.csv.
