# PREDICT-BIAS, frozen before any run of calc/bias.py
Found post hoc on the 0.6B (calc/post.log): removing from every group the constant part of its error takes the assembly at 4 bits from 1.049 to .448, about the sum of the singles (.436); it does nothing to GPTQ with the corrected weights, whose MLP bias share is .02 against .15.
Claim to test on models where it was not looked at: Pleias-350m, SmolLM2-360M, Qwen3-1.7B, plain rounding.
 B1 at 4 bits, nobias / full at most .75 on at least 2 of the 3 models. B2 on each of them nobias is under the equal-energy control. B3 at 3 bits on Pleias, nobias / full at most .85.
 My doubt: Pleias at 4 bits has half its damage in one group (MLP of block 9) and a factor of .67, so it has little to lose there.
