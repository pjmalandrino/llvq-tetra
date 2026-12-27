# Amendment to PREDICT-DUEL.md, written Sun Dec 27 02:04:41 CET 2026. The hashed file is not edited. duel/ still unread.
**What changed.** Forecast 1 to 6 stand, except the memory numbers at the two smallest levels (forecast 2) and M3.
**Why.** M3 read the exponent .7 of 1 - c on ONE fixed direction d shrunk by hand (scales .25, .5, 1). The duel shrinks the coder's step, and then the direction changes too. My CPU test (TOY/real.py) shows the excess forgetting is an odd term in d, correlated with the token. For an unbiased coder that correlation is itself born at second order in the weight error (derived, GAPS.md), so along the coder's own step the loss goes like t again.
| arm, rounding | median c, MLP: was | now | attention: was | now |
|---|---|---|---|---|
| S' .02 | .97 | .993 | .985 | .993 |
| S' .1 | .93 | .97 | .95 | .97 |
S' .5 and 2 unchanged. V4.md's "1 - c of the order of t" should therefore HOLD along the step sweep, exponent .85 to 1.15 (P .65). It fails only when a stream is shrunk by hand, or for coders whose error has a mean part (1-bit containers).
Consequence: v4 and K0 are even closer at S' .02 (within 1 point) and at S' .1 (K0 3 to 9 % low rather than 5 to 12).
