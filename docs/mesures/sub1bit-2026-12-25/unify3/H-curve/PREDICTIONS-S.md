# H-curve: a second model for the predictors of P3 (written after P3 was judged on the 0.6B; before any pass of SmolLM2)

NOT blind on the truth: I have read `theory10/mask/RESULTS.md`, so I know SmolLM2-360M's measured joints
(3.212, 2.800, 2.357, 2.098, 1.979 nat at .5, .6, .75, .9, 1.0 b/w; ratios to 1.0: 1.623, 1.415, 1.191, 1.060).
What is tested: procedures fixed on ANOTHER model. Nothing of SmolLM2 was read by me except those joints, the kept
neurons (576, 720, 888, 1128 of 2,560 in the build logs; 1,200 at 1.0 b/w from the bit count, which gives 1,488 on the
0.6B) and the attention ranks (120/48/48/120, 144/72/72/144, 192/96/96/192, 216/96/96/216 in the build logs; 240/120
at 1.0 from the rank rule).
Pass: `hc2.py run s` with HC_EXTRA unset: the sealed `hc.py` (sha256 e0ac848e) with the model as an argument, same
windows rule (first 8 validation windows, 512 tokens), same sign seed, same tangents T, S, K. Checked on the toy:
the 17 numbers of `hc.py` are reproduced.

What happened on the 0.6B (judged; `an1.out`): B (1.135 x plain sum on the original): level 9.2 %, SHAPE KILLED (ratio
errors +26, +28, +15, +7 %). A (first-order thinned network, true head): level 17.5 %, drifts from +5 to +43 %.
Post hoc, seen only after the truth: the SECOND-ORDER reading of the same first-order thinned tangent ("T2",
(1/2) E Var_p(dz) of T[r]) reads -4.1, -4.9, -10.9, -8.4, -5.8 % and its ratios +1.8, +1.0, -5.4, -2.8 %.
I do not believe T2 for a reason: the attention twin is crude and its lost response is set to zero, a second-order
readout at a relative gap of .35 to .60 has no ground. So it gets a line on a model it was not picked on.

Lines on SmolLM2, five rates:
- T2: level mean absolute error at most 15 %; the four ratios to 1.0 b/w within 10 % each. KILL: level above 30 %, or
  one ratio off by more than 20 %. My odds that it holds: .30.
- B: level at most 30 % (KILL above 50 %); SHAPE: I expect it to fail again in the same direction, the ratio at
  .5 b/w too high by more than 10 %. If B's four ratios are within 15 % the 0.6B's kill is not reproduced. Odds B's
  level holds: .5.
- A: no line; expected to drift upward with the rate as on the 0.6B and as MA does.
- Beside (weak): the median over MLPs of the mask's lost response read on the original, own masks, lies between
  MA's median minus .08 and MA's median plus .01 at each rate (MA: .526, .453, .385, .334, .313), my masks being
  chosen on the tokens they are read on (bias low of .03 to .05 on the 0.6B, `an2.out`).
