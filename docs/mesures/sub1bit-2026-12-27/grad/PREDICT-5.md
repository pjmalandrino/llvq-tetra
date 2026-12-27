# PREDICT-5, frozen Sun Dec 27 09:09:44 CET 2026, before build1k.py and attn1k.py have run
Fact: the bench's exception (attention under GPTQ, raw odd part +.029, 8 of 27 negative on disk) did NOT come back in my 256-token run (raw slope -.141, 26 of 27 negative). My setting differs by window length (256 for 1,024), calibration size, displacement t (.079 for .122).
Computed from groups_q.csv just before (post hoc): on the bench another token's d has an odd part too, up to +.047, so d has a part common to all tokens, and odd(d) - odd(other) is negative on 26 or 27 groups of 27 in every residual cell, GPTQ attention included (27 of 27). On the raw error GPTQ attention stays weak (-.004, 18 of 27).
Run: same readings with windows and calibration of 1,024 tokens (64 windows), 8 read, 12 others for the common part.
| line | prediction | P |
|---|---|---|
| X1 | with 1,024 tokens the raw slope of GPTQ attention is negative on fewer than 20 groups of 27 (the exception comes back) | .5 |
| X2 | the common part has a positive slope there (17 of 27 or more) | .6 |
| X3 | the token part is negative on 20 or more | .65 |
| X4 | the slope of the clean internal activity, token part, is negative on 25 or more for MLP and attention, both coders | .75 |
