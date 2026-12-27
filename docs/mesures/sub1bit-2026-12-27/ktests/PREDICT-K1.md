# PREDICT-K1: frozen lines and forecast, written before the first step of K1

Forecast: the frozen line most likely FAILS (P(holds) = 0.25); the central case is the middle band of the Director's
reading (-0.03 < CH - U <= -0.01). All numbers below are *estimated* by me unless said *measured*.
(Written at 09:4x while K0's U arm was running, before any K0 result was read.)

## Frozen line, verbatim from design2/R/KILLS.md section K1
Frozen line (already written in [97], before any run): keep CH only if E(CH) <= E(U) - 0.03.
Add one line of mine: the untrained gain carried through training is 0.3 to 0.85 of its before-global gain (F4);
report E before the global stage for both arms so the absorption is read, not assumed.

Units: E = ln(ppl / 11.817640), validation, 20 windows of 2,048. E(.) in the frozen line is after the 512 global steps.
The second line is read as: (E_final(CH) - E_final(U)) / (E_pre(CH) - E_pre(U)) in [0.3, 0.85], where "pre" is the
block stage's perplexity (before the global stage); it is decidable only if the before-stage gain is negative.

## Arms
- U = CR_b1.0_s0 / CR_b1.0_s0_g512, on disk, *measured*: 34.254675 then 26.469651, E 1.0642 then 0.8064. Not rerun.
- CH = rcurve_ch.sh 1.0 0 (ktests/k1_ch.sh, an unchanged copy), outputs CH_b1.0_s0 and CH_b1.0_s0_g512.
Gate: CH's printed rate equal to U's within 0.0005 b/w ([97]); CH is otherwise trained on the same seed, budget and
windows.

## Numerical forecast (*estimated*)
Before the global stage: E_pre(CH) - E_pre(U) = -0.04 (80 %: -0.01 to -0.07), ppl about 32.9 (31.9 to 33.9).
After: E(CH) - E(U) = -0.015 (80 %: +0.005 to -0.04), ppl about 26.07 (25.4 to 26.6).
Carried ratio: about 0.4 (0.1 to 0.8). P(ratio in [0.3, 0.85]) = 0.5.
Reasoning: [97] untrained -25 % of attention KL without block 0, attention about a third of the summed KL; [156] at
1.0 b/w differences of 0.023 nat before the stage shrank under 0.008 after it.
