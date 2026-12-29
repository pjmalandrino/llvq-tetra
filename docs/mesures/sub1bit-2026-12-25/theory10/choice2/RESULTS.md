# RESULTS: which price chooses the groups to restore at a real sub-1-bit anchor (Qwen3-0.6B-Base, .5 b/w container, 55 groups, sizes 1 to 27)
**(a) FAILS on one half: at 3 groups the gradient at the anchor has the lowest regret (it is the best set of the list), but at 1 group the clean map, which never assembles the anchor, picks the true best restoration and the gradient is .029 nat behind (CI95 [.002, .056]); the plain sum is at the random level or worse at 1 and 3, as said (below it at 1: gain .012 for a random .035). (b) FAILS, and by my frozen kill clause is KILLED: no price read at the original overtakes the gradient at 6 or 12 (the gradient leads the plain sum by .35 and .23 nat); at 27 of 55 the plain sum only draws level (.026 in its favour, [-.013, +.064], not separated) and the second-order price is .087 behind. The gradient is NOT the best at 27 either: the clean map is, by .068 [.043, .093].** The method with the lowest or tied-lowest regret at every size is the clean map (line (c) holds: 99 to 126 % of the gradient's gain, no harmful set).

*Measured* Tue Dec 29 2026, 09:03 to 09:27 CET, 1,436 s of Mac GPU in four locks (plus 47 s of code check), 0 dollar. Lines and odds hashed 06:26:25 (LINES-CHOICE2.md 5331fc49, PREDICT-CHOICE2.md c68e46af) before any candidate was read; prices.npz 0eba8e3e (09:12:57), DECISIONS-A.json 032edb73 (09:14:37), DECISIONS.json 971d15a9 (09:16:24), EVALUATE opened once at 09:16:48, eval.npz 1894de4d. Test split never read. One model, one container, one draw of each lot; the model and this container are known to the lab (not a blind family); the lots PROPOSE, VERIFY and EVALUATE had not been read by this lead.

## The object, as measured
Anchor KL: 2.395 nat on EVALUATE (validation chunks 32 to 63; top-1 agreement 33.8 %, CE 5.064), 2.567 on PROPOSE, 2.526 on VERIFY, 2.457 on FIT. Code check: the anchor reproduces mask/'s stored per-window joint to 1e-4 on the bench's windows 0 to 3; slope of four gates by gradient over finite difference 1.0000; gates at 1 equal the restoration by weights (2.13269 both).
The 55 single restorations on EVALUATE: benefits sum to .955 of the anchor's KL; 5 are harmful; the best is the attention of block 21 (.142 nat); an attention group is worth 50 thousandths on average, an MLP 33. Benefit in context over single KL: median 1.91 for attention, .56 for MLPs (journal 277: 3.07 and .53 on 8 windows of 512); fitted on FIT from six groups a type: 2.49 and .87.
Spearman of each price with the 55 measured benefits (all; attention; MLP): gradient .938 (.95; .89); gradient with its own cost .958; clean map .804 (.91; .77); plain sum .191 (.74; .24); type-constant sum .480; second order at the original .068 (.47; .15); stream target .157. The gradient's ten best carry .925 of the benefit of the true ten best.

## Table by size (EVALUATE, 32 windows; KL in nat; regret against the best set of the list at that size: mean [CI95], window median)
| size | G gradient at the anchor | R (shrunk, cross terms, verified) | CM clean map, no anchor | PS plain sum | TC type-constant sum | O2 second order at the original | FL stream target | random (8 sets): mean KL, sd |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.283; .029 [.002, .056]; .031 | = G | **2.253; 0** (the true best of 55) | 2.383; .130 [.107, .154]; .109 | = PS | = PS | = G | 2.360, .018 |
| 3 | **2.035; 0** | = G | 2.039; .004 [-.006, .015]; .004 | 2.312; .277 [.240, .314]; .253 | 2.270; .236; .201 | = PS | 2.172; .138; .106 | 2.262, .053 |
| 6 | 1.845; .025 [.012, .038]; .025 | **1.820; 0** | 1.825; .006 [-.005, .016]; .018 | 2.199; .379 [.326, .433]; .349 | 2.090; .270; .240 | 2.198; .378; .353 | 2.029; .209; .177 | 2.193, .081 |
| 12 | 1.599; .064 [.047, .082]; .062 | 1.578; .043 [.029, .057]; .046 | **1.535; 0** | 1.826; .291 [.234, .348]; .264 | 1.605; .070 [.048, .093]; .062 | 1.822; .288; .259 | 1.800; .265; .246 | 1.817, .129 |
| 27 | .948; .068 [.043, .093]; .060 | .941; .061 [.036, .086]; .047 | **.880; 0** | .923; .042 [.009, .076]; .031 | .999; .119; .118 | 1.035; .154; .130 | 1.083; .203; .161 | 1.235, .060 |

Gain as a share of the best set's gain, sizes 1 / 3 / 6 / 12 / 27: G .79 / 1.00 / .96 / .93 / .96; R .79 / 1.00 / 1.00 / .95 / .96; CM 1.00 / .99 / .99 / 1.00 / 1.00; PS .08 / .23 / .34 / .66 / .97; TC .08 / .35 / .53 / .92 / .92; O2 .08 / .23 / .34 / .67 / .90; FL .79 / .62 / .64 / .69 / .87; random .24 / .37 / .35 / .67 / .77.
Top-1 agreement and cross-entropy follow the KL: at 27 the clean map's set raises the agreement by 20.3 points (33.8 to 54.1 %; random sets 49.6 %) and lowers the CE by 1.489; G +19.8 and -1.427; PS +20.2 and -1.467. No set of any method is harmful at any size (0 of 60 method sets); sizes are imposed, so nobody abstains. DG (guided direct measures over the sets of G, O2 and FL) picked G's set at every size and is G.
Paired differences of KL, first minus second (negative: the first is better):
| size | G - PS | G - O2 | G - TC | R - G | CM - G |
|---|---|---|---|---|---|
| 1 | -.101 [-.114, -.088] | -.101 | -.101 | 0 | -.029 [-.056, -.002] |
| 3 | -.277 [-.314, -.240] | -.277 | -.236 [-.275, -.196] | 0 | +.004 [-.006, +.015] |
| 6 | -.355 [-.407, -.303] | -.353 | -.245 [-.291, -.199] | -.025 [-.038, -.012] | -.019 [-.033, -.005] |
| 12 | -.227 [-.283, -.171] | -.224 | -.006 [-.026, +.014] | -.021 [-.036, -.006] | -.064 [-.082, -.047] |
| 27 | +.026 [-.013, +.064] | -.087 [-.129, -.044] | -.051 [-.086, -.016] | -.007 [-.014, -.0003] | -.068 [-.093, -.043] |

Passes (wall clock on PROPOSE, 32 windows): the anchor model with its four sampled backward passes 118 s (the slope alone needs one backward pass of about 25 s of them); the clean map 28 s plus 7 s of fit; the original's sampled Fisher 93 s; the 55 exact singles 224 s; R's verification 103 s for 11 distinct sets. In the design's units every method is within 40 but DG (41, said in the lines). The clean map is also the cheapest of the prices that choose.

## Verdict of each line
| line | verdict | numbers |
|---|---|---|
| (a) G best at 1 and 3; PS at the random level | **fails** (first half, at 1) | lowest regret of the six at 1: CM (G second, .029 behind); at 3: G. PS at or under the random level at 1, 3, 6, 12; above it only at 27 |
| (b) an original price overtakes G at 6 or 12 | **fails; KILLED by my clause "no size separates them in the original's favour"** | G ahead of PS by .355 and .227 at 6 and 12; level at 27 (+.026, not separated); O2 behind at every size. Under the coordinator's wording of the kill (the gradient still the best at 27) it is not killed: the gradient is not the best there |
| (c) CM keeps half of G's gain, none harmful | **holds** | 1.26, .99, 1.03, 1.08, 1.05 of G's gain; 0 harmful |
| (d) TC's regret under half of PS's at 1 | **fails** | the same group at 1 (.130 both). TC closes the gap later: .270 for .379 at 6, .070 for .291 at 12; it is worse than PS at 27 |
| (e) R against G (no line) | R better at 6, 12, 27, intervals excluding 0 | -.025, -.021, -.007. At 27 the greedy on the sampled Gram is bad (1.078) and the verification took the diagonal order: there the verification is what saved R |

My other forecasts: G's Spearman at least .85: holds (.938). R below G at 27, separated: holds, barely. O2x below O2 at 12 and 27: fails (better at 3, 6, 12 by .03 to .05; worse at 27 by .068). DG lowest or tied at 4 sizes: fails (1 of 5; its menu had neither the clean map nor the plain sum). Constants above 2 and under .8: fails on the MLP's (.87). Anchor KL in [2.0, 2.8]: holds. My odds on the lines: (a) .60 fails, (b) .20 fails as I thought but not for my reason (I expected the gradient still ahead at 27; the plain sum caught it), (c) .45 holds, (d) .40 fails.

## What the measurements say
1. **One move: a price at the existing model, or its estimate, chooses; a price at the original is at chance.** Ranks .94 (gradient), .80 (clean map), .19 (plain sum), .07 (second order). The plain sum's first pick is worth a third of a random group. This repeats journal 277 on 32 new windows of 1,024.
2. **Why the two families meet at half the menu, post hoc (`posthoc2.txt`): overlap against complementarity.** Realised gain of a set over the sum of its groups' single benefits, sizes 1 / 3 / 6 / 12 / 27: G's sets 1.00 / .95 / .86 / .77 / .81; the clean map's 1.00 / .98 / .91 / .86 / .89; the plain sum's 1.00 / .98 / 1.01 / 1.25 / 1.22. The gradient takes the groups with the largest marginal benefit (their singles sum to 1.795 at 27, for 1.832 at the true top 27) and they overlap: restored together they give a fifth less than their sum. The plain sum takes groups of small marginal benefit (1.209) that help one another: a fifth more than their sum. The two effects cancel at 27 (1.447 against 1.472). A first-order price at the anchor is right for one move and double-counts for many; this is the cross term of the note's section 4, measured on whole groups.
3. **The clean map beats the gradient it was thought to approximate, from 6 groups on.** With no assembled anchor (coded groups read on the original stream only, one ridge map a group fitted on 16 other windows, its estimate of the anchor's KL 6 % high), it is the best set of the list at 1, 12 and 27 and within the noise of the best at 3 and 6. Its sets overlap less (.89 at 27 for G's .81) while keeping a high sum of singles (1.704). I have no derivation of why its slopes carry less overlap than the real ones; it shares 22 groups of 27 with G and 19 with PS. One model, one container.
4. **Cross terms and verification now pay, a little.** R is equal to G at 1 and 3 and better at 6, 12 and 27 (-.025, -.021, -.007). The quadratic model at the anchor is not a forecast for large sets: for G's set of 12 the honest forecast is -.325 for -.796 realised, at 27 -.186 for -1.447 (minus the sum of slopes: 1.595 and 2.708). The sampled Gram overstates the cross costs of whole-group restorations by far.
5. **The type-constant sum repairs the plain sum in the middle and nowhere else.** Same pick at 1; .236 against .277 at 3; .070 against .291 at 12, where it ties the gradient (-.006 [-.026, +.014]); worse than both at 27.
6. **Stream target: the gradient's first pick, then nothing.** It restores the first groups of the network (m0, m1, a2): .79 of the best at 1, .62 to .69 after.

## What does not hold
- "Prices at the existing model for a few changes, prices at the original for many" (journal 307's rule) with a crossover between 3 and 6: at this sub-1-bit anchor the crossover of the gradient and the plain sum is at about half the menu (27 of 55), and the second-order price never crosses. The size matters, but its scale is the regime's, not a constant.
- "The gradient at the anchor is the price that chooses" as the last word (my first pilot, journal 295): true for one move among the prices that use the anchor; a propagation-type estimate without the anchor does as well at 3 and better at 1, 6, 12 and 27 here.
- "The propagation family has no role in choices at an assembled anchor" (my note, line 11 and section 5.3): contradicted on this object. It stays true that I cannot say why.
- My forecast that the gradient would still lead the plain sum at 27.
- A guided direct measure as a safeguard: with a menu of three orders it reproduced the gradient at every size and inherited its regret; it would have needed the clean map's or the plain sum's sets on its menu.
- Regret here is against the best set EVALUATED (the methods' own sets, 8 random sets a size, and all 55 singles at size 1), not against the optimum: only at size 1 is the best known.

## Deviations
- Schedule only: the lock was held by another job from 06:30 to 08:59; the code check ran at 08:59; main's 09:00 stop was reached with nothing read and was lifted by main; the four measured stages ran unchanged from 09:03 (seal re-verified, choice2.py 6ba20d1a, run2.sh 7e4047ab, as recorded in clock.txt at 09:00:17).
- The "group to GPTQ 3 bits" moves of the order were not run (written in the lines before the seal).
- DG costs 41 units for a budget of 40 (written in the lines).
- The report stage was written after the seal and before any measured stage; `posthoc2.py` after the report was read: item 2 and the overlap counts come from it and are post hoc.
- The untarred container (1.6 GB) and the clean maps (230 MB) are removed; the directory holds 12 MB of results.

## Files
LINES-CHOICE2.md, PREDICT-CHOICE2.md, SEAL.sha256, clock.txt, lots.json, choice2.py, run2.sh, log/, typeconst.json, prices.npz, DECISIONS-A.json, DECISIONS.json, eval.npz, eval_index.json, report.txt, table.csv (size, method, set, KL, gain, regret mean with its interval, window median, top-1 and CE changes, harmful), posthoc2.py, posthoc2.txt.
