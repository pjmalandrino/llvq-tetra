# PREDICT-K0: frozen lines and forecast, written before the first step of K0

Forecast: L1 holds with probability 0.8, L2 holds with probability 0.55. All numbers below are *estimated* by me.

## Frozen lines, verbatim from design2/R/KILLS.md section K0
Frozen lines: L1 final(S0) <= final(U) - 0.10; L2 final(S) <= final(U) - 0.03.

Units: E = ln(ppl / 11.817640), validation, 20 windows of 2,048; "final" is E after the 512 global steps.
Gates before trusting anything: U reads Z0 ppl 35.67 to four digits (Z0_Q06_b1.0.log, 35.667167) and 27.72 after
(Z0G_Q06_b1.0_g512.log, 27.717936); f = 1 is bit for bit equal to U (the U arm IS run at f = 1 through the new
option, so one run checks both gates: every coded E in the block log and both perplexities must match to the printed
digit).

## Arms
- U: f = 1 (recipe as is, through ktests/recipe_twin.py).
- S0: f = 0, every coder output replaced by the matrix the coder was handed.
- S: f = 0.857.
The option acts after S is chosen (the rule that finds S still uses the true coder), so S and the account do not move.

## Numerical forecast (*estimated*)
U: Z0 E 1.1048 (35.667), final E 0.8526 (27.718), as on disk.
S0: Z0 E 0.80 (80 %: 0.70 to 0.92); final E 0.70 (80 %: 0.63 to 0.78), so final(S0) - final(U) = -0.15 (-0.08 to -0.22).
S: Z0 E - Z0 E(U) = -0.08 (-0.04 to -0.12); final(S) - final(U) = -0.035 (-0.015 to -0.06).
Reasoning: coding is 31 % of S' (design2/A BUDGET); the float twin took 22 to 50 % of single KL; the global stage keeps
about 0.4 to 0.7 of a before-stage gain at this budget (points 156, 169).
