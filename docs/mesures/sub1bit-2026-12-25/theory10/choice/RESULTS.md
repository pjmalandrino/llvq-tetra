# RESULTS: the choice experiment on Qwen3-0.6B-Base (rule R against six rivals, six sites, four disjoint lots)
**At equal passes, is rule R's regret in KL lower than each rival's? Stream target: YES (-49.9 thousandths of a nat a site, CI95 [-54.5, -45.2]). Plain sum: YES (-57.6 [-63.7, -51.4]). Clean map without the assembled anchor: YES (-11.5 [-13.2, -9.8]). Twelve guided direct measures: YES (-4.3 [-5.4, -3.3]). Sixteen random direct measures: YES (-53.8 [-58.3, -49.3]). Forced top slope (the real gradient at the anchor, unshrunk, diagonal): NOT SEPARATED (+0.19 [-1.06, +1.44], the rival nominally lower).** So the gradient at the assembled anchor wins against everything else here, and what rule R adds to it (shrinkage, sizing by cross terms, a held-out verification) is worth nothing that can be seen on this object: no change it protects against occurred (0 harmful of 6 for the forced gradient).

*Measured* Tue Dec 29 2026, 01:46 to 02:17 CET, 1,807 s of Mac GPU under the shared lock, 0 dollar. Design and forecasts hashed 22:34:40 on Dec 28 (LINES-CHOICE.md f7ec0f3d, PREDICT-CHOICE.md c3335eca) before any candidate was read; step0.npz c6906df0 (01:51:30), DECISIONS-A.json 8a748086 (02:00:34), DECISIONS.json 40092fd6 (02:03:54), then EVALUATE opened once (02:04:07), eval.npz a12893c9. Test split never read. NOT a blind model in the sense of a new family: the 0.6B is the lab's bench model; it built nothing of rule R, which had never been run anywhere. One anchor, one model, one draw of every lot.

## The object, as measured
Anchor = the original with the 1.0 b/w container's MLP masks as pure deletions (.516 of the units removed, 1,488 kept in each of the six site MLPs). KL to the original: 1.166 nat on EVALUATE (top-1 agreement 52.6 %, CE 3.762), 1.304 on PROPOSE, 1.291 on VERIFY. Two identical passes differ by 0. E chi2(p||q)/2 on PROPOSE: mean 503, median 2.46 (for a KL of 1.30).
Code check before any real candidate (FIT windows, dry pool): slope by gradient over slope by finite difference .9995 to .9999 on three bundles; a suffix pass equals the full pass exactly.

## Primary table (six sites; one MLP changed at a time; EVALUATE, 32 windows, 8,192 scored positions)
| method | mean change, thousandths of a nat | mean regret | acted | harmful / acted | abstention | top-1 change, points | CE change | R minus method [CI95] |
|---|---|---|---|---|---|---|---|---|
| **R** (rule R) | -58.33 | .75 | 6/6 | 0/6 | 0 | +.995 | -57.5 | |
| R without verification | -58.10 | .97 | 6/6 | 0/6 | 0 | +.997 | -57.1 | -.22 [-.49, +.05] |
| G1 forced top slope | -58.52 | .56 | 6/6 | 0/6 | 0 | +.916 | -57.6 | +.19 [-1.06, +1.44] |
| CM clean map (no anchor) | -46.84 | 12.24 | 6/6 | 0/6 | 0 | +.696 | -45.8 | -11.49 [-13.20, -9.78] |
| DG 12 guided direct measures | -54.02 | 5.05 | 6/6 | 0/6 | 0 | +.930 | -53.0 | -4.31 [-5.36, -3.25] |
| FL stream target | -8.46 | 50.62 | 6/6 | 1/6 | 0 | +.102 | -7.4 | -49.87 [-54.54, -45.20] |
| LR local reconstruction | -8.89 | 50.19 | 6/6 | 2/6 | 0 | +.126 | -8.7 | -49.44 [-54.44, -44.44] |
| PS plain sum | -.76 | 58.32 | 6/6 | 3/6 | 0 | +.035 | -1.0 | -57.57 [-63.72, -51.41] |
| DR 16 random direct measures | -4.55 | 54.52 | 6/6 | 1/6 | 0 | +.100 | -3.3 | -53.78 [-58.28, -49.27] |

Changes are means over the six sites of KL(set) - KL(anchor); the anchor is at 1,165.5. Regret is against the best set of the common list at each site (-96.1, -102.7, -68.2, -50.9, -31.1, -5.4: 8.2, 8.8, 5.9, 4.4, 2.7 and .5 % of the anchor's KL, for one MLP of 28). Intervals: paired by window over the 32 EVALUATE windows, changes summed over sites, Student. Nobody abstained: every method found a non-empty set at every site.

By site (thousandths of a nat), and the size of each set:
| block | R | G1 | CM | DG | FL | LR | PS | DR | best of list | sizes R, G1, CM, DG, FL, LR, PS, DR |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | -95.36 | -96.10 | -89.60 | -92.24 | -14.75 | -27.41 | -2.84 | -11.76 | -96.10 | 128, 244, 259, 128, 116, 55, 39, 32 |
| 8 | -102.72 | -102.10 | -88.86 | -92.34 | +1.74 | -20.18 | -2.20 | -7.42 | -102.72 | 256, 265, 266, 128, 216, 76, 52, 512 |
| 12 | -67.85 | -68.08 | -48.54 | -58.56 | -13.68 | -4.64 | -3.02 | -5.32 | -68.21 | 256, 271, 275, 128, 175, 78, 39, 128 |
| 16 | -48.56 | -50.30 | -32.14 | -47.45 | -10.35 | -4.44 | +2.22 | 0 | -50.91 | 128, 226, 228, 128, 133, 61, 19, 8 |
| 20 | -30.30 | -31.14 | -21.42 | -28.94 | -13.06 | +1.36 | +.19 | -3.07 | -31.14 | 191, 188, 219, 128, 115, 65, 39, 128 |
| 24 | -5.17 | -3.39 | -.47 | -4.60 | -.68 | +1.97 | +1.09 | +.27 | -5.37 | 64, 208, 239, 128, 98, 65, 62, 8 |

Passes. Design count (LINES): R 11 + 4, G1 11, CM 13, DG 16, DR 16, PS 9, FL and LR 1; all within the 16 units a site. Wall clock: one forward pass of 32 windows 6.6 s; the whole local model (one forward, one KL backward, four sampled backward passes, ALL six sites and all 3,072 swaps) 54 s, that is 8.2 forward passes; the original's sampled Fisher 44 s; the clean map 60 s plus 6 s of fit; a suffix pass 3.0 s on average (174 of them for DG and DR: 520 s); verification 175 s for 18 shortlisted sets, 6 G1 sets and 24 single swaps.

## Verdict of each frozen line
| line | verdict | numbers |
|---|---|---|
| P, R against G1 | **not separated** | +.19 [-1.06, +1.44] |
| P, R against FL, PS, CM, DG, DR | **holds** for the five | table above |
| F0 noise law | **fails, narrowly, on the design effect** | per-position sd over 2 sqrt(L_A C): median .502, 100 % of 193 sets in [.35, 1.2] (range .36 to .78); design effect of a window median 2.04 for a limit of 2 (range .79 to 6.90). Not killed (kill: median above 3) |
| F1 R is safe and not empty | **holds** | acts on 6 sites of 6, 0 harmful, mean -58.3. Beside: G1 harmful on 0 of 6, so nothing was there to protect against |
| F2 cross terms size the bundle | **fails as written** | the realised minimum is within a factor 2 of n* at 5 sites of 6 (128/128, 256/256, 256/256, 256/128, 128/191; block 24: 16 against 167), but my second clause (the diagonal forecast still falling at the largest size) is false at every site: over the whole pool the diagonal sum turns up as well. Not killed (one site 4 times away) |
| F3' reliability | **holds** | (EVALUATE over PROPOSE change of the G1 set, lambda): (.82, .96), (.79, .96), (.86, .91), (.78, .93), (.72, .97), (.21, .72): within .25 at 4 sites of 6 |

Forecasts of PREDICT-CHOICE.md:
| id | forecast | read | verdict |
|---|---|---|---|
| C1 | anchor KL in [.4, 1.2] | 1.166 | holds |
| C2 | the gate says NO for single swaps at all six sites (odds .90) | GO at all six | **WRONG** |
| C3 | median lambda in [.3, .9] | .946 (.965, .961, .912, .932, .975, .721) | fails, high |
| C4 | at least 100 swaps with t* > 1/2 a site, their median t* in [.6, 3] | 188 to 271 swaps; medians 3.24, 4.47, 4.15, 2.71, 1.59, 1.18 | first half holds, second fails at 3 sites (higher) |
| C5 | n* in [16, 256] at 4 sites or more | 128, 256, 256, 128, 191, 167 | holds |
| C6 | F0 holds | fails on the design effect | fails |
| C7 | F1 holds | holds | holds |
| C8 | G1 harmful on 2 sites or more | 0 | fails |
| C9 | F2 holds at 4 sites | fails as written | fails |
| C10 | F3' holds | holds | holds |
| P-G1 | R lower, separated (.40) | not separated (my .40 for that outcome) | |
| P-FL (.30), P-PS (.60), P-CM (.50), P-DG (.25), P-DR (.65) | R lower, separated | yes for the five | holds; I had the stream target and the direct measure too strong |
| C11 | best set under 3 % of L_A | 8.2, 8.8, 5.9, 4.4, 2.7, .5 % | fails at 4 sites: the stake was three times what I thought |
| C12 | second-order singles correlate at .8 with exact ones | .974 on 16 units | holds |

## What the measurements say
1. **The regime is the easy one, and step 0 said so before any set was assembled.** Split-half correlation of the 512 slopes .93, .93, .84, .87, .95, .56; step ratios well above 1/2 (188 to 271 swaps of 512 with t* > 1/2, medians 1.2 to 4.5): the legal moves are SHORTER than the Newton step along their direction, the opposite of the second reader's V6 (.43). Alignment with the anchor's error (second-order reading) .006 to .026, granularity sqrt(C/L_A) .0045 to .0077: a unit is one of 3,072 in one MLP of 28, twenty to forty times finer than on his nets. In that regime the slope alone ranks (the "k best by slope" curve equals R's and G1's within about 3 thousandths at every size up to 128), nothing overshoots, and a rule built against overshoot and against noisy slopes has nothing to do.
2. **A single swap IS resolvable; my forecast and my note's estimate were wrong by orders of magnitude.** The gate asked .3, .6, 6.0, 2.0, 1.6, 6.5 windows for z = 2.5; on EVALUATE the top swap of R's order has z = 17.0, 8.7, 4.2, 9.5, 12.6, 6.3 on 32 windows, that is .7, 2.6, 11.2, 2.2, 1.3, 5.0 windows: the gate was right at all six sites and within a factor .8 to 4. One swap lowers the KL by 9.4, 8.3, 1.3, 2.1, 10.8, 1.6 thousandths (up to .9 % of the anchor's KL). The single-swap arm of rule R acted on 6 sites of 6, 0 harmful: -9.43, -8.30, -1.31, -1.46, -10.77, -1.65. At block 16 its verification step picked, among four, a noisier swap than the order's first (-1.46 for -2.14): the only place where a step of the rule cost something. No rival's single-swap choice was defined in LINES, so this arm has no comparison.
3. **What carries the choice is the slope at the anchor; who has it wins.** Spearman rank, over the 512 swaps, of each rival's score with the real slope: clean map .80, .70, .61, .67, .61, .51; stream target .17, -.01, .12, .13, .16, .21; local reconstruction .19 to -.02; plain sum .11 to -.11. The realised gains follow: clean map 80 % of the gradient's, stream target 14 %, plain sum 1 %. The selection formula of the note (gain proportional to the rank quality) is the reading; it was not sealed for this run.
4. **The clean map, which never assembles the anchor, gets 80 % of the gain and 0 harmful.** It is the one result here that speaks for a propagation-type predictor in a decision: its estimate of the anchor's KL is 10 % high (1.439 for 1.304) and its slopes still rank at .5 to .8. It loses 11.5 thousandths a site to the real gradient (separated), costs more passes (60 s against 54), and needed the original's activations on the same windows.
5. **The stream target and the plain sum fail on a real model where the second reader's synthetic nets had the stream target strong.** FL: 14 % of the gain, harmful at one site of six; PS: nothing, harmful at three of six, although its single damages are right (corr .974 with exact ones): the damage of a unit deleted ALONE from the original says nothing about which unit to restore in an anchor where half the units are gone. This is the level proposition's case: singles are the wrong quantity, not a wrong level.
6. **Direct measures at equal passes.** Sixteen random sets: 8 % of the gain (random swaps gain a little: about half of the swaps, 48 to 56 %, have a negative slope). Twelve sets ordered by cheap scores: 93 % of the gain, always the "128 best by slope"; its regret of 5.1 is its grid of sizes (no 256 on its menu), not noise. So a direct measure is competitive only once the gradient has ordered the candidates, and then it is the gradient method with a measured size.
7. **Cross terms: they fix the level of a bundle's forecast, not its size.** For R's sets the diagonal forecast is -154, -140, -81, -55, -41, -8.4; the forecast with cross terms from held-out draws -95.1, -90.1, -63.6, -41.1, -42.1, -8.2; realised -95.4, -102.7, -67.8, -48.6, -30.3, -5.2. The diagonal sum overstates by 14 to 62 % at the four early sites; the size it would choose is about the same.
8. **Noise law.** 2 sqrt(L_A C) overstates the per-position sd by a factor 2 here (.50; .71 on the 4B), at every size from 1 to 512 swaps (medians .49 to .56), although E chi2 is 400 times 2 KL: the scale works with the KL, not with chi2. The window design effect is 2.0 (1.6 once the part of a window's change explained by its own anchor KL is removed): windows of 256 scored positions are worth about 128 to 160 independent positions for a paired difference, not 256 as on the 4B.
9. **Reliability.** The share of the forced set's PROPOSE gain that survives on EVALUATE is .72 to .86 at five sites and .21 at block 24, always under lambda (.91 to .97; .72). Post hoc: the anchor's KL is .894 times lower on EVALUATE; per unit of anchor KL the share is .92, .89, .96, .87, .81, .24. Split-half lambda reads the reliability of single slopes; it overstates what survives for a bundle of 200 chosen swaps at the late site.

## What does not hold
- Rule R as an improvement on the plain gradient: not shown. On this object its three additions cost up to 4 extra passes a site and changed the result by -.19 thousandth (not separated). Its one visible effect is at block 24, the least reliable site (lambda .72): -5.17 against -3.39 for the forced set, best of the list -5.37.
- My forecast that single swaps are not resolvable on a language model (odds .90), and section 8's arithmetic behind it (a unit swap worth 1e-4 of the KL): a unit swap is worth up to 9e-3 here.
- My forecast that the guided direct measure or the stream target would do as well as R.
- F2's second clause; F0's design-effect bound.
- "The propagation law has no role at an assembled anchor" needs its other half said: the clean map did 80 % as well without the anchor. What it cannot do here is beat the gradient it approximates.
- Any claim beyond one MLP changed at a time: the six sites were not changed together, so nothing here says the gains add (the note's bundle section says they need not).
- Any claim on a coded model: the anchor is a pure deletion with original kept units and original attention; the container itself (coded kept units, low-rank attention) was not run.

## Deviations (none changed a hashed file)
- 00:00, Dec 29: the system's cleaning of /private/tmp emptied the shared Python environment; it was restored at the same path by the main session at 00:03. My launcher was still waiting for the GPU lock; no stage of this experiment had started and none was affected.
- The lock was obtained at 01:46:36, three hours after the seal; the code check (52 s) ran first under its own lock, then the five stages in one lock (1,755 s).
- The launcher's background shell reported exit code 1: its last command printed a STOP file that does not exist. Every stage ended with rc = 0 (log/).
- The gate said GO, so the single-swap arm ran (R1); LINES defines no rival for it.
- The report stage was written after the seal and before step 0 (choice.py 32dbdede, recorded in clock.txt at 01:47:45). `posthoc.py` was written after report.txt was read: items 2, 3, 8 (by size) and 9 (per unit of anchor KL) come from it and are post hoc.
- Units of compute are the design's counts; wall-clock times are given beside. A backward pass costs less than the 2 forward passes the design charged.
- Lots are chunks of the token stream, not documents (written in LINES before the run).

## Files
LINES-CHOICE.md, PREDICT-CHOICE.md, SEAL.sha256, clock.txt, lots.json, choice.py, run.sh, log/, step0.npz, DECISIONS-A.json, DECISIONS.json, eval.npz, eval_index.json, report.txt, table.csv (one row a set and a tag: block, tag, size, change, se, top-1 change, CE change, slope on the lot, cost, forecast), posthoc.py, posthoc.txt, singles_exact.npz, cm_maps.pt (352 MB, the clean maps; can be deleted).
