# DUEL: specification, not run
Question: from what level of damage does the term set aside by 2608.08188 matter for a PREDICTION, and does our closure of it help? Condition: GATE.md T1 to T5 passed first.

## Contestants
| name | what it is | reads the assembled pass? |
|---|---|---|
| Z-desc | (18) with their measured G and Q | YES: a description. Scored apart, never ranked with the others |
| **Z-pred** | (18) with gains "self"; KL by bridge eq19 | no |
| Z-iso, bridges lin, dir, iso | variants, all reported | no |
| K0 block, K0 group | (11) with I = 0, vector | no |
| **v3** | the local law, as frozen, two draws or more | no; it probes each coded group on displaced train windows |
| S' | sum of single-group KLs | no |
| assembly on 32 train windows | the practical baseline | it is an assembly |

v3 reads more than Z-pred: a displaced pass of each coded group and fitted matrices. Say so beside every score. A win of v3 over Z-pred is a win of "I modelled" over "I dropped", at a price.
Z-pred is our construction. If it loses, only the use of their recursion as a predictor loses, not their paper.

## Arms
Qwen3-0.6B-Base, 8 validation windows, bench convention, for all contestants.
| group | arms | status |
|---|---|---|
| uncalibrated | rounding at 6, 5, 4, 3 and 2 bits, one step a row | 4, 3, 2: joint KL known. 6, 5 new |
| calibrated | grouped GPTQ (the gate's coder) at 4, 3, 2 bits | new |
| at most 1 bit | neurons, products, weight noise, mirror | joints known |
| under 1 bit | one container at about .8 bit | new, container to name before the freeze |
| other model | Qwen3-1.7B-Base (on disk): rounding 4, 3 and GPTQ 3 | new; the bench needs its token cache and an entry for the model |

A 4B is the better test, since I/C is .44 at most there against .83 on the small ones. It needs a download (ask first) and states kept on disk. Without it, the conclusion is limited to small models.
Known joints are DEVELOPMENT arms, whatever is frozen: K0 and v3 have already been scored on them, and Z has not been tuned on them. Only new arms count for the verdict. At least six: rounding 6, 5; GPTQ 4, 3; both 1.7B GPTQ 3 and rounding 3.
An arm with joint KL over .8 J (rounding 2 bits) is saturated: plotted, not counted.

## Targets
- E: R_L, relative energy of the state after the last block; and the curve R_l. Their target.
- K: joint KL at the output. Ours.
Error = |ln(predicted/measured)|. Intervals by bootstrap over windows, paired between laws. Use 32 validation windows if 8 give an interval wider than .05.
Read also, on every arm: I/C, c, e by block, D and its overlaps; floor_dir; the bridges fed with the true gains.

## Lines to freeze before any assembled pass
Sequence on each arm: predict for all contestants, hash, then truth.
| line | statement |
|---|---|
| F1 | At joint KL under .1 nat, Z-pred, K0 and v3 are all within .10 on both targets, and within .05 of each other |
| F2 | Z-desc within .20 on E on every arm, whatever I/C (their own worst case at the last plotted point is .16, at 8B) |
| F3 | Z-pred on E worsens with damage: Spearman of its error with the joint KL at least .6 over unsaturated arms |
| F4 | On K, from .5 nat up, v3 beats Z-pred by at least .10 in mean, paired interval clear of zero |
| F5 | On E, over the same arms, v3 beats Z-pred by at least .05 |
| F6 | c by block under .8 on every arm above .5 nat |
F2 failing would be a result about their paper; F1 failing with v3 the outlier would be one about ours. F4 rests on KNOWN K0 errors at 3 and 4 bits; the hybrid GPTQ arm (K0 +.2 %, v3 -11 %) points the other way.

## Verdicts, on the new unsaturated arms
- **Theirs is enough**: Z-pred within .10 on E and K on at least 5 arms of 6, and v3 not better by .05 in mean on either. Then our closure is not needed for prediction and we say so.
- **Ours extends theirs**: F1 holds, F4 holds, v3 within .10 on K on at least 5 of 6, and v3 not worse than Z-pred on E. The sentence allowed is that of MAP.md section 5, plus the damage level where the curves part.
- **Split**: v3 wins on K, Z-pred on E, or the reverse. Report as such: the scalar carries the energy, the vector the output.
- **Neither**: no predictor within .15 on K on at least 4 of 6. Also neither if S' or the 32-window assembly beats both everywhere; the second is then the practical answer.
If bridge eq19 fed with the TRUE gains misses K by more than .10, the KL comparison judges the bridge, not their recursion. Then K is not used against them, only E.

## Plot
Two panels, E left, K right. x: measured joint KL over J (ceiling), log scale, one point an arm. y: signed ln(predicted/measured), band at plus and minus .10. Lines: Z-pred, K0 block, v3; Z-desc as open marks on E only. Marker: rounding, calibrated, 1 bit and under; second colour tone for the 1.7B. Development arms hollow, new arms filled. Vertical interval by window bootstrap; saturated zone (over .8 J) greyed.
Companion: I/C against the same x, with their values from figure 4a as horizontal ticks (their KL is not reported, so they have no x).
