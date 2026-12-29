# RESULTS: does the clean map choose as well as the gradient on a second model (SmolLM2-360M, .5 b/w container, 63 groups)? NO
**(a) FAILS, and is not killed: the clean map CM is not worse than the gradient G at 3 sizes of 5, where 4 were needed. It is worse at 6 groups (+.102 nat [.073, .131]) and at 12 (+.088 [.065, .112]), better at 3 (-.045 [-.068, -.023]) and at 31 (-.074 [-.096, -.053]), and the same set at 1.** The Qwen result of journal 317 (never separated worse than G, better at 1, 6, 12 and 27) does not replicate as stated. (b) and (d) fail too; only (c) holds.

*Measured* Tue Dec 29 2026, 0 dollar, Mac GPU under the lock: 356 s to rebuild the container, 34 s of code check, 871 s for the four measured stages. Seal 11:47:10 (LINES.md a1f59885, PREDICT.md 47f896d0, lots.json 334386ec, choice3s.py 70806b2c), before any candidate was read. prices.npz f7e764d5 (12:43:09), DECISIONS-A.json 7c91c3eb (12:44:09), DECISIONS.json 4f332283 (12:45:25), EVALUATE opened once at 12:45:42, eval.npz 3cd42603. Test split never read. One container, one draw of each lot; the model is known to the lab, not a blind family.

## The object
Code check: the rebuilt weights have the stored SHA-256 (4c9b6e2a, identical), and the anchor reads 3.21235 nat on the bench's 32 validation windows for 3.21235 stored (largest gap of a window 7e-5). Gradient over finite difference on four gates 1.0000.
Anchor KL 3.306 on EVALUATE (top-1 agreement 27.3 %, CE 5.844), 3.224 on PROPOSE, 3.369 on VERIFY, 3.245 on FIT. The clean map's own estimate on PROPOSE is 3.442, 6.8 % high.
The 63 single restorations: benefits sum to .647 of the anchor's KL; 12 are harmful (worst m8, -.167 nat). One group dominates: the MLP of block 0 (m0) is worth .608 nat, the next one (a3) .146.

## Table by size (EVALUATE, 32 windows; KL in nat; regret against the best set evaluated at that size: median over windows; mean [CI95])
| size | G, gradient at the anchor | CM, clean map | PS, plain sum | O2, second order at the original | random, 8 sets: mean, sd |
|---|---|---|---|---|---|
| 1 | **2.698; 0; 0** | **2.698; 0; 0** | **2.698; 0; 0** | 3.292; .596; .595 [.553, .637] | 3.278, .045 |
| 3 | 2.571; .113; .100 [.072, .128] | 2.526; .056; .055 [.042, .068] | 2.589; .104; .118 [.088, .148] | 2.607; .108; .136 [.107, .166] | 3.243, .061 |
| 6 | 2.283; .041; .030 [.015, .045] | 2.385; .126; .132 [.105, .158] | 2.400; .115; .147 [.104, .190] | 2.470; .210; .216 [.170, .263] | 3.124, .280 |
| 12 | 2.015; .008; .021 [-.003, .046] | 2.103; .091; .110 [.078, .142] | 2.006; -.053; .012 [-.064, .088] | 2.103; .053; .110 [.033, .187] | 2.882, .284 |
| 31 | 1.259; .229; .219 [.154, .284] | 1.185; .151; .145 [.090, .199] | **1.040; 0; 0** | 1.325; .305; .285 [.259, .311] | 1.902, .400 |

Best set where none of these is: R (gradient with cross terms, then verified) at 3 (2.471) and 6 (2.253); TC (type-constant sum) at 12 (1.994).

Paired differences of KL, mean [CI95], window median (negative: the first is better):
| size | CM - G | CM - PS | G - PS |
|---|---|---|---|
| 1 | 0, same set | 0, same set | 0, same set |
| 3 | -.045 [-.068, -.023]; -.050 | -.063 [-.085, -.041]; -.066 | -.018 [-.031, -.005] |
| 6 | **+.102 [+.073, +.131]; +.091** | -.015 [-.046, +.016]; -.005 | -.117 [-.161, -.073] |
| 12 | **+.088 [+.065, +.112]; +.100** | +.098 [+.038, +.158]; +.104 | +.009 [-.049, +.067] |
| 31 | -.074 [-.096, -.053]; -.078 | +.145 [+.090, +.199]; +.151 | +.219 [+.154, +.284] |

Same positions, change of top-1 agreement (points) / cross-entropy at sizes 1, 3, 6, 12, 31: G +4.0/-.61, +5.7/-.74, +9.9/-1.03, +12.7/-1.30, +23.2/-2.06; CM +4.0/-.61, +5.8/-.79, +7.7/-.93, +11.1/-1.22, +24.6/-2.13; PS +4.0/-.61, +5.4/-.72, +6.6/-.91, +9.9/-1.30, +24.1/-2.28. CM against G has the same order as in KL at all five sizes, on both.
Spearman with the 63 measured benefits (all; attention; MLP): G .928 (.91; .92); CM .656 (.64; .77); PS .008 (.52; .55); TC .689; O2 -.056.

## Verdict of each line
| line | my odds | verdict | numbers |
|---|---|---|---|
| (a) CM not worse than G at 4 sizes of 5 | .60 (kill .20) | **FAILS, not killed** | separated worse at 2 sizes (6, 12); the kill needed 3 |
| (b) CM beats PS at 1, 3, 6, 12, all separated | .70 | **FAILS** | separated better at 3 only; same set at 1; not separated at 6; WORSE at 12 (+.098) |
| (c) no harmful CM set | .93 | **HOLDS** | 0 of 5; no set of any method is harmful |
| (d) CM's rank at least .7 | .60 | **FAILS** | .656 |

Beside: CM better than G at 3 sizes or more (.35): no, 2. G's rank at least .85 (.75): yes, .928. PS's rank under .5 (.75): yes. PS level with G at 31 (.50): it does better, .219 ahead, separated. Anchor KL in [2.8, 3.6] (.85): yes.

## What does not hold
- "The clean map has the lowest or tied-lowest regret at every size" (journal 317): here only at size 1, where it picks the same group as G, PS and six other methods.
- "Far better than the plain sum up to 12 groups": here .063 better at 3, not separated at 6, .098 worse at 12.
- "The gradient is the price that chooses": also not general. The plain sum beats it by .219 at 31, although PS ranks the single benefits at chance (.008). On Qwen the two only drew level at half the menu.
- Size 1 is a weak test on this model: m0 is worth four times the next group and nine of the twelve methods find it. Size 1 counts as a non-loss for CM in (a) and still leaves it one size short.
- What survives on both models: CM keeps most of G's gain at every size (here 1.00, 1.06, .90, .93, 1.04 of it), no harmful set, better than G at half the menu, better than O2 at 1, 3, 6 and 31 (level at 12), all of it without the assembled model.

## Post hoc (`posthoc.txt`, written after the report was read; one model, no test of cause)
- **Where CM's price is wrong.** It underprices early attention: blocks 1 to 7 are worth .511 nat in summed single benefits, CM says .282; blocks 8 to 15 are worth +.173, CM says -.207. It overprices late MLPs: blocks 24 to 31 are worth .232, CM says .640. So at 6 and 12 it takes m30, m31, m29, m28 and leaves a1, a3, a7, a8. G has the first right (.654) and the sign of the second (.297).
- m0 is not what fails (d): without it CM's rank is .639 and G's .925.
- CM's sets overlap least again: realised gain over the sum of single benefits is .99 to 1.00 at every size, G's .79 to .89 from 3 on. At 6 and 12 that does not make up for the weaker groups; at 31 it does. PS's sets help one another strongly (1.33 at 12, 1.96 at 31), as on Qwen (1.25, 1.22).

## Deviations from choice2, and limits
- The 32 train chunks that calibrated the container, and the 2 its builder set aside, are removed from the lots; choice2 did not remove them. Written before the seal.
- Type constants are read at blocks 3, 8, 13, 18, 23, 28 (32 blocks instead of 28); size 31 replaces 27; the budget rule is the same (PS 32 units, TC 38, DG 41 for 40).
- No deviation from the sealed lines. The four stages waited from 11:52 to about 12:37 for the lock, held by another job; nothing was read in between.
- (a) counts sizes, so two failures at 6 and 12 are not independent: the sets are nested and read on the same windows.
- Regret is against the best set evaluated, not the optimum (known at size 1 only). Intervals cover the 32 windows, not the draw of FIT and PROPOSE nor the container.
- Removed at the end: the rebuilt weights and the clean maps. `build.sh` rebuilds the weights to the same hash in 6 minutes.

## Files
LINES.md, PREDICT.md, SEAL.sha256, clock.txt, lots.json, adapt.py, choice3s.py, build.sh, build_sub1.py, gq.py, run3.sh, log/, typeconst.json, prices.npz, DECISIONS-A.json, DECISIONS.json, eval.npz, eval_index.json, report.txt, table.csv (every method, R, TC, FL, DG included), posthoc.py, posthoc.txt.
