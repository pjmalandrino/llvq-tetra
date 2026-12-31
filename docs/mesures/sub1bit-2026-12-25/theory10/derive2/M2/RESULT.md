# M2: where Lost Response fails on the assembled sub-1-bit recipe, and why (2026-12-30)

CPU only, 4 threads, nice 10, no GPU lock. WikiText-2 train only.
**CPU passes were needed and run**: price windows 0 to 7 (the 16 of `windows.json`) and 16 of the 128 calibration windows. The saved arrays cannot tell "bad operator" from "bad codes", because `rl.py L` used other codes than HAND.
Labels: *measured* = read on windows (saved arrays or this folder's CPU passes); *computed* = arithmetic on those; IDENTITY = true by algebra.
Gates: my HAND run equals `R.npz` (relative rms 0.0000, KL to 4 decimals); two falls equal `prices/RESULT.md` (-.00195, -.00006); my maps, fitted on 16 windows and not 128, give KL 1.526 where the saved ones give 1.508.

## Verdict
1. **L was scored against another object.** L describes the isolated cells (last matrix solved on the clean stream). R describes HAND (last matrix solved on the damaged stream). The within-kind rank loss is mostly that swap.
2. **The level error is not cured by the right codes.** Lost Response stays 33 % too high on HAND's own codes. It does not see most of what the closed-form repair saves.
3. **R is not the fall.** The gap is the group's own curvature. It explains the wrong signs.

## 1. The failure, decomposed
Saved arrays, 16 windows (`a1.txt`, *computed* from *measured*):
- Level: KP/KH 1.370 [1.303, 1.434] over windows, above 1 on 16 of 16 (1.18 to 1.58).
- Excess of sum L over sum R: +.478. Block 0 carries +.280, blocks 1 to 3 +.136, blocks 4 to 26 +.158, block 27 -.096. Block 0 holds 69 % of the squared error. So it is not one scale, and not a steady growth with depth.
- L/R by blocks of 4: 2.31, 1.15, .98, 1.09, 1.23, 1.25, .77. By kind: q+k 1.63, v+o 1.28, MLP 1.20. Without blocks 0 to 2: 1.69, .96, 1.07.
- Against the group's own size (S1): log(L/R) goes with S1 at .35 (MLP), .36 (v+o), -.14 (q+k). Weak.
- Not window noise. Split-half ranks: R .84, .89, .83; L .97, .96, .95 (q+k, v+o, MLP). Corrected for attenuation, L against R is .76, .43, .48. It is a real disagreement.

The object swap, 8 windows (*measured*, `lr_16_4.npz`, `lr2.npz`; brackets resample windows for KL, blocks for ranks):

| comparison | KL ratio | rank in kind: q+k, v+o, MLP |
|---|---|---|
| saved L against HAND (what was reported) | 1.375 [1.26, 1.48] | .71, .46, .53 |
| = saved L against its own object, assembled | 1.154 [1.09, 1.21] | .77, .70, .75 |
| x the object swap, isolated codes against HAND, both real | 1.191 [1.14, 1.24] | .42, .20, .52 |
| Lost Response on HAND's codes against HAND | 1.326 [1.23, 1.42] | **.88, .83, .78** |

- The two real assemblies differ from each other more than L differs from either.
- On HAND's codes the error enters at once. Relative stream error, real / predicted: .139 / .160 after block 0, .125 / .183 after block 2. It then stays 1.4 to 1.8 times too large in energy (`a5.txt`).

## 2. The closed-form repair
Let e be the incoming error, F the original group's answer, z the coded hidden activity on the damaged stream, W the writer (`o` or `down`), Pi the projection of token rows on span(z), weighted by 1/|target|^2.
The code solves W z = F - e (read in `metric_ls._solve` and `metric._refit`). Hence:
- **IDENTITY** (floating point, no ridge, full dose, fit tokens): e_out = (I - Pi)(e - F), and E[w e_out z'] = 0.
- Write rho for the error left with any other writer on the same z. Then **e_out = (I - Pi) rho**, energy(e_out) = energy(rho) - energy(Pi rho). The repair removes exactly the part of rho that is linear in z.
- First order, no assembly: take z on the CLEAN stream and rho = e + dG + E + dG A, Lost Response's own error. Correct the writer: W' = W - E[w rho z'](E[w z z'] + lambda)^-1.
- Consequence. If the KL metric were the local one, the repairable part of a group's error would have zero slope. R would read only the unrepairable part. This is a derivation, not tested alone.

Tests (ridge .01, fixed before reading; writers solved on 16 calibration windows, read on price windows):

| | windows 0-3, KL ratio | windows 4-7, KL ratio | rank in kind, windows 4-7 |
|---|---|---|---|
| saved L | 1.341 | 1.409 | .70, .41, .53 |
| repair formula on the isolated codes (no assembly) | 1.161 | 1.276 | .72, .53, .53 |
| repair condition imposed on HAND's codes | 1.232 | 1.382 | .79, .42, .43 |
| HAND's codes, no formula | 1.293 | 1.358 | .87, .87, .80 |

- The first-order formula lowers the level and barely moves the ranks.
- **Its level gain may be an artefact.** The same repaired codes, really assembled, are worse: KL 1.838, where 1.305 was predicted (windows 0-3). Solved on clean activity from 16 windows, the writer does not survive the damaged stream. So clean z is not a valid stand-in here. I do not recommend this formula.
- What Lost Response misses: from isolated to HAND codes the real KL falls by 14 % (1.310 to 1.124), the predicted one by 5 % (1.526 to 1.454, same maps protocol).
- Limit: HAND and the cells also differ in q, k, v codes, in the kept neurons and in the dose. The 19 % is the whole swap, not the repair alone.

**Arrays a GPU pass should save**, per block and per sublayer, on the 124 fit windows:
1. Weighted Grams on the real student stream: E[z z'], E[e z'], E[F z'], E[e e'], and the same with clean z.
2. The writer before the solve, after the solve, after coding; the dose and ridge chosen.
3. The assembly with every HAND code kept but `o` and `down` solved on the clean stream. This isolates the repair.
4. The true fall of all 84 groups on the 16 windows, and the own curvature (GN and total) of each.

## 3. The curvature of R
IDENTITY: along the scaling of group k's own error, fall = R - (GN_kk + NL_kk)/2 + order 3. GN_kk is the variance, under the coded q, of the group's logit velocity. NL_kk carries q - p.
*Measured* here: all 84 true falls on windows 0-3 (`falls.npz`); GN and total curvature on windows 0-1 (`gn_0_2.npz`, step .2).
- Sums on windows 0-3: R 1.986, falls .917, so R is 2.17 times the falls. Journal 153 had 1.6 to 2.2 on the same count.
- 11 of 84 falls are negative: 7 q+k, 4 v+o, 0 MLP.

Against the true fall, blocks 3 to 27, windows 0-1, no fitted number:

| | sum (fall .891) | relative rms | rank | in kind |
|---|---|---|---|---|
| R | 1.862 | 1.00 | .92 | .91, .83, .71 |
| **R - GN/2** | .790 | **.14** | .97 | .99, .94, .96 |
| R - (GN + NL)/2 | .977 | .18 | .99 | 1.00, .99, .91 |
| R - S1 (isolated price instead of GN/2) | .870 | .31 | .93 | .94, .91, .89 |

- **The sign.** The full second order gives all 6 negative q+k falls of these two windows. Block 5: R +.00095, GN/2 .00300, fall -.00220.
- Yes, the theory's own cut gives it: the GN part of the group with itself is enough from block 3 on. NL_kk is negative on 75 of 84 groups and is 20 % of GN in sum.
- **Block 0 breaks it.** R - fall is .090, second order says .304. Its error is not small. No local correction works there.
- The three saved checks agree (16 windows): (R - fall)/S1 = .64, .95, .91.
- Journal 153, 7 assemblies (`a3.txt`): on the two refitted ones, adding S1 to a fitted scale of R, held out over groups, lifts the rank from .64 to .93 and .89 to .96. On the five raw ones it adds nothing.
- With block 0 in, R - S1 is worse than a plain half: held-out relative rms .51 against .28 for a R. S1 is not safe as a universal stand-in.

## 4. One change
**Run Lost Response on the codes of the object it is asked about: writers solved on the damaged stream, not the isolated cells.** No parameter is fitted. It was chosen on windows 0-3 and scored on windows 4-7 (*measured*).

| windows 4-7, against R of HAND | saved L | one scale fitted on 0-3 | HAND's codes |
|---|---|---|---|
| rank in kind | .70, .41, .53 | .70, .41, .53 | **.87, .87, .80** |
| relative rms | .69 | .47 | **.37** |
| KL ratio | 1.409 | 1.050 | 1.358 |

- Gain in kind over 8 windows, blocks resampled: +.16 [.02, .38], +.35 [.07, .74], +.24 [-.01, .56]. The MLP gain is not separated from zero.
- **What could be an artefact.** Part of the gain is mechanical: both sides now share the same coded matrices. It is one recipe and one seed, and windows were held out, not recipes.
- **What it costs.** HAND's codes come from the sequential build (2,631 s). The claim "without assembling" is lost for this use.
- It does not fix the level. A scale does on this recipe (5 % left on held-out windows), but no second recipe tests it. The rank in kind cannot move with a scale (IDENTITY).
- Fitted rivals on the saved arrays (`a4.txt`, fit on 14 blocks, scored on 14): scale a kind .64 relative rms for .63 as is; depth trend .46; S1 with one scale and no Lost Response at all, .36.

If the target is the FALL, the change is different: subtract GN_kk/2. L on HAND's codes ranks the falls at .89, .70, .29 in kind; the saved L at .75, .31, -.09.

## 5. What to stop claiming, what is allowed
Forbidden by these data:
- "Lost Response predicts the KL of an assembly from the original stream", for a recipe that repairs as it goes. It is 37 % high.
- "It is 4 % exact", carried outside the configurations where that was read.
- "Rank correlation .85 with the in-place gradient", without saying that it is mostly the gap between kinds and that the codes differed.
- "The level error comes only from the wrong codes." It stays at 33 % with the right ones.
- "The S3 prices rank groups by what restoring them gives." For MLPs the saved L has rank -.09 [-.50, .32] with the true fall.
- "R is the fall", or "sum R is the damage". R is a slope, twice the falls in sum.
- "One scale fixes it", or "the repair formula fixes it".

Allowed:
- On the codes it is given, assembled as they are, Lost Response predicts the KL 15 % too high [9, 21] and ranks the slopes at .77, .70, .75 in kind (one seed, 8 windows).
- Given HAND's codes it ranks HAND's slopes at .88, .83, .78 in kind.
- The slope R is correct. R minus half the group's own Gauss-Newton term gives the true fall within 14 % rms from block 3 on (2 windows, HAND, seed 0).
- Restoring q and k alone can hurt, because of the group's own curvature.

## What I could not check
- The share of the repair alone inside the object swap (needs array 3 above).
- Seed 1, another recipe, another model. Every held-out split here is over windows or blocks of one assembly.
- GN on more than 2 windows; its step (.2) leaves a stencil error (slope by differences against R: 8.6 % rms).
- Why Lost Response is too high on HAND's codes. The error enters in blocks 0 to 2. I did not separate A, the output side, from the state. Swap 1 of B is still the test.
- Whether 124 fit windows would save the repair formula: I used 16.
- Whether the S3 allocation itself is bad. Nothing here reads an arm.
- Multiplicity: about ten predictors were tried against R or the fall. Only the change of section 4 has a choice-free split.

## Files
`m2.py` (loader), `lr.py` / `lr_16_4.txt` / `.npz`, `lr2.py` / `lr2.txt` / `.npz`, `falls.py` / `.txt` / `.npz`, `gn.py` / `gn.txt` / `gn_0_2.npz`, `a1.py` to `a9.py` with their `.txt`, `a10.txt`, `t0.py` (speed and gate).
Departure: my CPU jobs overlapped other agents' CPU work (1-minute load 4 to 11).
