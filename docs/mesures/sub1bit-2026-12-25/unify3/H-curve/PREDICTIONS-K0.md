# H-curve: is the factor near 3 read on the original? K0 on float twins (sealed before `hc4.py run`)

Why: measured C = K0/sum is 3.44, 3.47, 3.36 on the 0.6B and 3.15, 3.49, 3.78 on SmolLM2 at .6, .75, .9 b/w; at first
order, on the original alone, I read 1.25 to 1.34 and 1.04 to 1.11. I wrote that the measured C is the original's
superlinear answer to a large gap and that one nonlinear pass of the ORIGINAL at the displaced stream, carrying the
float twins' clean errors, would give it. This runs that pass (deviation from "one pass", declared: the original
0.6B, then SmolLM2, 8 windows of 512, CPU slot 3, under 10 minutes each).
Known to me: the measured K0 (5.853, 4.965, 4.216; 7.741, 6.904, 6.137), sums and joints of the six arms; K0 at .5 b/w
from its error (+185 %, +168 %: 6.85 and 8.61); my first-order sums S(b) (0.6B 2.410, 2.043, 1.546, 1.176, .988;
SmolLM2 2.162, 1.703, 1.330, 1.101, .954); that my attention twin is 1.3 to 1.8 times too lossy on the 0.6B.
Lines:
- K1 (superadditivity is read on the original): K0_float(b)/S(b) is at least 2.0 at .6, .75, .9 b/w on BOTH models.
  KILL: under 1.5 on either model at two rates of three (then the factor near 3 needs the coded groups' own errors,
  not only a large gap). Odds .6.
- K2 (the exponent): log2 of K0_float at amplitude 1 over amplitude 1/2 is above 2.3 at the five rates on both
  models (2 would be second order). KILL: under 2.1 at three rates of five on either model. Odds .55.
- K3 (level against the measured K0, weak because of the twins): K0_float within a factor [.8, 1.8] of the measured
  K0 at .6, .75, .9 b/w on the 0.6B. Odds .5.
- K4 (the one-constant predictor this would give; NOT blind on the constant): .34 x K0_float within 25 % of the
  measured joint at the five rates of each model. I expect it to FAIL high on the 0.6B (the attention twin). Odds .25.
