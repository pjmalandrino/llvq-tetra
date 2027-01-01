# The law against the built arms (2027-01-01 01:04:26)

CPU only, stored arrays only, no model. Lots read: F, V20, C4, as already stored. Realised gains *measured*; everything else
*computed* unless marked *estimated*. Hypotheses hashed at 00:51:33, before any computation. They were written knowing the arm means
and the ratios under S2's price. Files: `q1.txt` (arms), `q2.txt` (groups), `q3.txt`, `q3b.txt` (models, placebo), `q4.txt`
(top-1), `q5.txt`, `q5b.txt`, `extra.txt` (choice).

## Verdict
1. **What tracks reality is the isolated price S1, not the in-place slope.** One scale (.53, fitted on F) leaves .009 nat rms over
   six arms, control X included. R leaves .024, L .021, REP .022. No order error on the 13 separated pairs of F.
2. **The Lost Response slopes, used as group weights, add no visible information at arm level.** S1's weights multiplied by pure random
   noise as wide as log(R/S1) or log(L/S1) fit the arms as well as R, L and REP do. L alone is worst in order and ratio.
3. **About half of S2's overstatement is a formula error, not a mystery.** w (1 - s(m)/s(h)) has twice the right slope if levels scale the
   group's error. Corrected, with S1 as own curvature and no fitted number, S2's price predicts F at .0205 rms instead of .099.
4. **Top-1 has no price of its own.** What helps it on WikiText (late bits, R) hurts it on C4.
5. **The present menu is nearly exhausted.** By S1's scale its best table reads .834 on F; S3ROB holds 95 % of that gain. No price
   promises under .826. The .80 target needs new levels, not a new selector.

What limits all this: six arms, one seed, rebuild noise unmeasured, C4 on four arms. Three groups (0 v+o, MLP 26 and 27) alone give rho
.97 and .014 rms. All four full arms put q+k at the lowest level in 24 to 27 blocks, so the arms do not test the q+k price.

## 1. Arms
| | S2 | S3 | S3ROB | X | S2vo | PAIRvo | rms left, one scale: F / V20 / C4 | wrong separated pairs: F (13) / V20 (14) / C4 (5) |
|---|---|---|---|---|---|---|---|---|
| F KL gain | .0901 | .0664 | .0967 | -.0847 | .0259 | .0213 | | |
| predicted S1 | .162 | .133 | .197 | -.126 | .061 | .051 | .009 / .012 / .041 | 0 / 1 / 0 |
| predicted R | .274 | .139 | .219 | -.080 | .084 | .060 | .024 / .021 / .053 | 0 / 0 / 1 |
| predicted L | .305 | .406 | .386 | -.261 | .193 | .191 | .021 / .021 / .035 | 2 / 3 / 1 |
| predicted REP | .300 | .304 | .396 | -.134 | .090 | .057 | .022 / .023 / .018 | 1 / 2 / 0 |
| realised/S1 | .56 | .50 | .49 | .67 | .43 | .42 | | |
| realised/R | .33 | .48 | .44 | 1.05 | .31 | .35 | | |

- Spearman on F KL: S1 1.00 (exact p .003), R and REP .94 (.017), L .83 (.058). Without X: 1.00 (.017), .90 (.083), .90 (.083), .70
  (.23). On four C4 arms nothing can be significant. The p of S1 ignores that four prices were tried.
- The wrong pair of S1 on V20 and of R on C4 is the same pair, S2 against S3ROB, whose order really changes with the lot.
- Placebo (4,000 draws): S1's weights permuted among blocks inside each kind never reach .009. Block information is real.
- Bias against R and L: S2 and S2vo maximise R, S3 maximises L, and a price is flattered on its own optimum (R .33 and .31 there, .35 to .48
  on the other improving arms). No arm maximises S1. **S1 has not paid that bill yet.**
- Per window the gain is not a constant. On F it grows with HAND's KL (rho .54 to .75, improving arms; X -.11), but a constant share of
  HAND's KL explains .11 to .41 of its variance. Gains of improving arms correlate at .55 to .83: part of it belongs to the window.

## 2. Groups
| pair | groups | F | S1 | R | L | REP | TRUE (X) |
|---|---|---|---|---|---|---|---|
| S2vo - HAND | 19 v+o | +.0259 | +.061 | +.084 | +.193 | +.090 | +.018 |
| PAIRvo - S2vo | 14 v+o | -.0046, not separated | -.010 | -.024 | -.001 | -.033 | -.005 |
| S3ROB - S3 | 20 | +.0303 | +.064 | +.080 | **-.020** | +.092 | +.044 |
| S3ROB - S2 | 28 | +.0066, not separated | +.035 | -.055 | +.082 | +.096 | -.039 |
| S3 - S2 | 34 | -.0237 | -.029 | -.135 | **+.102** | **+.004** | -.083 |

TRUE in the column means TRUE(1 - r). It is close in size on moves inside v+o and far off on S3 (.019 for .066) and X (-.006 for -.085).
- In S3ROB against S3, MLP 27 carries more than the whole difference for S1 and R (.075 and .093) and for TRUE (.044).
- **Same direction everywhere: blocks 0 to 3.** Against TRUE: R 7 times on 0 v+o and about 20 on MLP 0 to 3; L 51 on those MLPs; S1 24. But TRUE is
  a full restoration with the downstream frozen, and the arms with many early bits do better than TRUE says. I read TRUE as too
  low there as much as the prices too high; the arms cannot settle it.

## 3. Curvature
| model (numbers fitted) | error on F |
|---|---|
| R (1 - r), as it is (0) | .099 |
| nested levels, (R - S1)(1 - r) (0) | .067, rank lost (-.03) |
| **one direction, R (1 - t) - S1 (1 - t)^2, t = sqrt r (0)** | **.0205** |
| same, curvature R - TRUE from X (0) | .022 (X: -.078 for -.085) |
| S1, one scale (1), left-out arm | .011 |
| R, one scale (1), left-out arm | .029 |
| corrected R, curvature from X, one scale (1), left-out arm | .016 |
| S1 + size of move, or ups and downs apart, or neighbours (2), left-out arm | .010 |
| S1 or R, a share by kind (3), left-out arm | .029, .068 |

- Under the last corrected form the realised share runs from .59 to 1.09 instead of .31 to 1.05. Most of the spread is finite size: an up move saturates, a down move
  costs more than its slope. It fixes the level, hardly the order, and the choice barely moves (4 groups of S2's table).
- S1 is the same formula with an in-place slope of exactly twice the isolated KL. Measured, sum R / sum S1 is 1.50, not 2.
- Saturation by group does not help (.045 as it is). Neighbour interaction is not separated from nothing. Three shares for six arms are worthless, as
  announced. The best two-number fit (S1 plus a constant, .007) was not among my models: do not use it.

## 4. Top-1
- F: top-1 follows the KL gain at .94; R orders it perfectly (15/15, V20 too), S1 14/15.
- My candidate, bits on v+o in blocks 18 to 27, has the 3 pairs right on F and V20. So do total v+o bits and R. **On C4 it is reversed** (-.80 over four
  arms; S2 against S3 and against S3ROB both wrong, both separated). There early bits, L and REP go with top-1.
- So S3ROB's loss of .28 point is not a defect to repair by a late-bits rule: that would buy WikiText top-1 with C4 top-1.
- Inside an arm, KL and top-1 gains correlate at .47 to .65 over the windows of F (X .10), and at .30 or less on C4.

## 5. What to optimise
**Among the built arms** S1 and REP both pick S3ROB (best KL on F and C4); R picks S2 (best V20 and F top-1); L picks S3, the worst of the three on F and V20.

**Now.** Keep the isolated price as the base, and hedge it. S1 assumes the rest of the network intact; R assumes the rest damaged and frozen. A rebuild lies between, since later
blocks are re-fitted. So: maximise the worst of the two normalised gains. No weight, nothing from F in the rule. Two caveats: I chose it after seeing the arms, and it needs the assembled hand model. Without that model the same rule is S3ROB.
```
table_S1R.json  426,992,576 bits, 205,632 unused, builder's --account-only passes (account.txt); .940 of S1's best gain, .940 of R's
q  480, then 240 in blocks 1-27 (k 336, then 168)
c  720 480 600 480 720 600 600 720 360 600 600 480 360 360 480 480 360 360 480 480 600 480 480 360 600 720 720 720
n  1848 1464 1848 1848 1848 1464 1464 1464 1128 1128 1128 1128 1128 1128 1128 1128 1464 1128 1464 1848 1848 1464 1464 1848 1848 1848 2280 2280
```
Scales fitted on F give it .838 to .840 by S1 and R. The same reading gave S3ROB .839 to .854 and it measured .847. Expect .84 to .85, so probably **not separated from S3ROB on KL** (half-width .007). Confidence: 60 % below .847, 20 % separated; top-1 on F above S3ROB's 65 %. All *estimated*.

**The larger lead is the menu.** Price of a Mbit at S1's optimum: 2.6e-3 nat. Value of the last step at the edges: 0 v+o 28.0, MLP 27 10.4, MLP 26 5.1. q+k is at the floor in 26 blocks, its last step worth 1.0 to 1.7 in most of them. R and TRUE also find q+k cheap.
| new levels, log-linear extension of S1 (*estimated*, scale fitted on F) | F KL |
|---|---|
| none | .834 |
| 0 v+o at 960 | .825 |
| MLP 26, 27 up to 3,048 | .825 |
| q+k at 192/144, 144/96 | .823 |
| all three | .804 |

Weak points: S1 may overprice 0 v+o (its .065 times .53 exceeds the whole gain of S2vo); q+k below 240 is extrapolated and no arm tests it; no winner's curse is taken off.

## Hypotheses
| | outcome |
|---|---|
| H1a S1, R, REP at .77 or more, L lowest | held |
| H1b no ratio under 1.4 | held for R, L, REP; missed for S1 (1.33) |
| H1c S1 misses X's loss | **failed**: S1 handles X best among one-scale prices |
| H1d C4 ratios 2.3 times F's, same order of prices | level held (S1 2.4), order failed (REP best on C4) |
| H1e per window | gains grow with HAND's KL: held except X; R2 under .3 missed on three arms |
| H2a, H2b | held |
| H3a corrected formula beats R with no fitted number | held (.0205 against .029) |
| H3b it gives X within 30 % | **failed** with S1 as curvature (-.049); the variant with X's curvature does (-.078) |
| H3c TRUE no better than R | held |
| H3d no two-number model 20 % better | held among the announced models |
| H3e shares by kind worthless | held out of sample; not under .005 in sample |
| H4a, H4b | held, and the candidate is not specific: R does as well |
| H4c .4 to .7 per window | held on F except X; failed on C4 |
| H5 optimise the corrected formula with L or REP | **failed**: no better than the plain formula |

## Three measurements, by value
1. **S1 prices of the new levels** (0 v+o 840, 960; MLP 26, 27 at 2,664, 3,048; q+k 192/144 and 144/96 on 27 blocks): about 60 cells, **20 min** (*estimated*, 6,054 s for 308 cells). Then solve, build and read one wide arm: **40 min** (S3ROB took 2,402 s). Kill line: if the measured curves promise less than .01 over the present optimum, no build.
2. **The S1 arm** (`table_S1.json`, same as `alloc_S1.json`): **40 min**. It is the sharpest test of the law: S1 says .834, the in-place prices .860 to .877, S3ROB is at .847.
3. **table_S1R.json**: **40 min**. Likely gain on F top-1, unlikely to be separated on KL.

Not done: rebuild noise, a second seed, resampling of the S1R table. `prices/solve.py` runs a stage at import; I executed its functions from its text and wrote nothing in `prices/`. `table_WIDEPROBE.json` only shows that the builder's accounting accepts the new levels; it is not a candidate (14.6 Mbit unused). My HiGHS runs (q5b) may have added to a load of 8 to 10 between 00:57 and 01:03.
