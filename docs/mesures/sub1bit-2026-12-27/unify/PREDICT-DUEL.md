# PREDICT-DUEL: blind forecast of the duel of 2026-12-27
Written Sun Dec 27 01:56:26 CET 2026. `duel/` was not opened, and no file of the run directory dated after 01:52 was read. I know every number of points 150 to 169 and synth2/memory.csv.
Status words: DERIVED (steps given), SCALED (from a measured scaling, journal point named), GUESS.
Error = (predicted - measured) / measured, in percent. S' = sum of single-group KLs. Signs: "low" = the law is under the truth.

## Two scalings everything below rests on
**M1. Joint over sum does not tend to 1, it tends to 1 + a coherence (DERIVED).** At small damage KL is quadratic in the final displacement D = sum_k J_k f_k, so joint / S' = 1 + sum_(k != l) <J_k f_k, J_l f_l>_F / sum_k |J_k f_k|_F^2, F the Fisher metric at the output. The ratio is invariant when every f_k is multiplied by the same number: the grid step cannot drive it to 1. For weight errors that are independent between groups with mean zero, its expectation over the coder's draw is 1 and its spread is about sqrt(2) times the typical corpus-level correlation of two groups' damages, which is not small because one weight error serves every token (guess: correlation .05 to .15, spread .07 to .2). Plain rounding has one draw. So each model has its own intercept, on either side of 1, common to nearby grids only if the rounding errors are.
**M2. The excess above that intercept is steep (SCALED, point 166 and compose/calc).** On the 0.6B, sum .436 gives joint 1.049; scaling the errors to lose 15 % (MLP) and 39 % (attention) of their energy gives joint .434 for a sum I estimate at .32. The same cut halves the joint on all four models (.41, .50, .50, .53). So joint goes like energy to the power 2 to 2.7 near 1 nat, and has to return to power 1 below.
**M3. Forgetting is not of order t at small damage (SCALED, memory.csv, own stream of 4-bit rounding at scales .25, .5, 1).** 1 - c = .030, .079, .220 on MLPs and .016, .057, .231 on attention, for t multiplied by 4 each time: exponent about .7 on MLPs, .95 on attention. On the random twin it is .9. V4.md's "1 - c of the order of t" should fail on trained MLPs, exponent .5 to .8.

## Forecast 1. Joint over sum
| arm, plain grouped rounding | Qwen3-0.6B | SmolLM2-360M | range covering 80 % |
|---|---|---|---|
| S' = .02 | 1.03 | 1.00 | .85 to 1.25 |
| S' = .1 | 1.15 | 1.10 | .9 to 1.45 |
| S' = .5 | 2.0 | 1.7 | 1.3 to 2.9 |
| S' = 2 | 3.4 | 2.8 | 2.0 to 4.3 |
| grouped GPTQ 4 bits, independent | 1.10 | 1.05 | .9 to 1.4 |
| grouped GPTQ 3 bits, independent | 1.45 | 1.35 | 1.1 to 1.9 |
Tends to 1 at small damage? In practice yes to within 25 % (P .85). Within 5 % on both models at S' = .02: no (P .30). At least one model under 1 at S' = .02: P .45.
GPTQ 3 bits under rounding at equal S': P .75, by a factor 1.2 to 1.6 when S' is near .5. Mechanism: GPTQ leaves almost no constant part in the MLP error (.02 against .15, point 166), so less of its error adds coherently over depth. So the referee's question "level or format" gets the answer: level first (a factor 3 over the sweep), format second (under 1.6).

## Forecast 2. Memory
| arm | median c, MLP | median c, attention |
|---|---|---|
| rounding S' .02 ; .1 ; .5 ; 2 | .97 ; .93 ; .75 ; .20 | .985 ; .95 ; .75 ; .22 |
| GPTQ 4 bits ; 3 bits | .94 ; .70 | .96 ; .75 |
Uncertainty about .04 at the two small levels, .12 at the others. Memory in the assembly equals the one probed alone within .03 in median on unsaturated arms (P .85).

## Forecast 3. Where v4 is off
| damage | sign | v4 error, central (80 % range) | why |
|---|---|---|---|
| S' .02 | none | -1 % (-6 to +4) | I is under 10 % of the source: every vector law is linear transport of the same exact errors, on the same windows |
| S' .1 | low | -3 % (-10 to +4) | the blind draw z is too cheap (point 167, PA: 7 to 8 % at 1 to 2.4 nat); its weight here is the new energy, about .15 of the source |
| S' .5 | low | -7 % (-18 to +6) | same, new energy .5 or more. This is the 4-bit arm of the 0.6B again (-5.8) |
| S' 2 | high | +8 % (-10 to +22) | the 3-bit arm again (+15), reduced by the ceiling. If the predicted displacement leaves the probed range, the clamp acts and the arm is not a test |
| GPTQ 4 bits | low | -3 % (-11 to +5) | as S' .1 |
| GPTQ 3 bits | low | -7 % (-18 to +6) | energy excess in attention from the moving pattern; read by the probe, but slightly under the truth (1.15 for 1.21 on the hybrid) |
By model: mean absolute error 6 % on Qwen3-0.6B, 9 % on SmolLM2 (it is a new family for this bench with ordinary coders; point 168 has the error growing with distance from development). By coder: no difference between rounding and GPTQ at equal joint that exceeds 5 points (P .65).
The sign pattern (low from .1 to about 1.5 nat of joint, high above 4 nat) is my sharpest claim on v4: P .55 on Qwen, .40 on SmolLM2.

## Forecast 4. Truly sequential calibration (DERIVED from box 1 of DERIVE.md)
The sequential coder prices its error with S = inverse of the DAMAGED second moment H' = H + C. In box 1, c has no S in it, and r2 = (1 + k t)/(1 + t) with k = the coder's price for the displacement over its price for the signal. Fitting on h + d lowers k and nothing else. Hence:
1. c moves by less than .03 in median between independent and sequential (P .75).
2. r2 falls: ratio sequential / independent .80 to .95 at 3 bits, .96 to 1.0 at 4 bits; the direction holds in 70 % of the groups at 3 bits (P .75).
3. S' RISES, +2 to +12 % at 3 bits, 0 to +3 % at 4 bits (the group leaves its best fit on the clean stream) (P .75).
4. The joint FALLS, 3 to 15 % at 3 bits (P .65); at 4 bits the change is under 5 %, either sign (P .75).
5. The interaction over the source, 1 + r2 - 2c, falls, by 5 to 20 % at 3 bits.
6. So S' and K0, which read the clean stream only, rank the two calibrations the WRONG way at 3 bits, and v4 the right way (P .55 for v4 right and S' wrong on both models). This is the most useful arm of the duel: it separates "reads the displaced stream" from "reads the clean stream" by a sign.
Limit: true sequential GPTQ targets W x' and not the clean output W x. It does not repay inherited error. The larger gains of point 166 (3 to 24 %) come from refits on the clean target and do not transfer.

## Forecast 5. Who wins where (mean absolute error over the arms of a cell)
| cell | nearest | the others |
|---|---|---|
| S' .02 and GPTQ 4 bits | tie of K0, v1, F, v3, v4 within 3 points | S' off by 3 to 20 % (coherence), either sign |
| S' .1 | F, v3, v4 within 3 points | K0 5 to 12 % low, S' 10 to 25 % low |
| S' .5 | v4, then "added" and v3 | K0 20 to 35 % low, v1 the same, F 8 to 14 % low, "added" 0 to +20, S' 35 to 65 % low |
| S' 2 | v3, then v4 | F +10 to +25, "added" over v4 by 5 to 15 points, K0 5 to 25 % low, S' 60 to 75 % low |
| GPTQ 3 bits | v4 and K0 within 4 points | v3 8 to 13 % low; K0 is right by cancellation: it misses the new energy and the forgetting, of opposite sign |
Best mean over all unsaturated arms, among the laws: v4 .45, F .15, v3 .15, "added" .15, K0 .07, v1 .03.
**Direct assembly on 32 train windows**: mean error 5 % (3 to 8), NOT better at small damage, because its error is the difference between two text samples (about 5 % at any level) while a law is read on the same windows as the truth. So v4 beats it at S' .02 and .1 (P .60) and loses at S' 2 (P .70). Over all arms the assembly is ahead (P .65).

## Forecast 6. v4's own lines
| line | probability it holds | comment |
|---|---|---|
| V1 within 15 % on every arm with a joint of .1 to 4 nat | .45 | P(refuted, over 25 % on two arms) .08. The arm most likely to break it: SmolLM2 at S' .5 or 2 |
| V2 v4's mean at most v3's plus one point | .80 | the energy is over 1 on GPTQ and at S' .5, where v3 pins it at 1. Expected gain 1 to 2 points: positive and inside the noise |
| V3 v4 nearer than K0 under 2 bits | **not testable**: no arm of this duel is under 2 bits | given such an arm, .85 (point 167: K0 is +79 to +226 % there). On the 3-bit arms of tonight, .60 |
| V4 reported beside each arm ; v4 beats the direct assembly in mean | .95 ; .35 | |

## What would change my mind
- Joint over sum over 1.5 at S' .1 on either model: M2 is wrong and the excess is a property of the coder at any level.
- c for sequential GPTQ under c for independent by more than .05: box 1 does not carry to whole groups.
- v4 off by more than 10 % at S' .02: the bench or the linear transport is at fault, not the closure. Nothing else in the law acts there.
- "Added" better than v4 on most arms from .1 to 1.5 nat of joint: then the low sign of v4 is missing energy in general, and "replaced, not added" is not what the level supports for ordinary quantizers.
