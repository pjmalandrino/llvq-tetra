# RESULTS-F: what the MLP residual offsets (LINES-CONTEXT-ADDENDUM-2.md)
**F2 FAILS as a general line: the offsetting is the residual's response to the inherited error on rounding 3 bits only (7 % of L is left once the residual is frozen at its clean value); on the 1-bit container (156 %) and GPTQ (96 %) the frozen residual offsets as much or more. F3: neither context alone carries most of L; the part found alone comes from the MLPs' own explained part (.38, .43, .55), none of it from the attention error. F4 FAILS on L. F1 fails by the point on the 1-bit arm, not decided.** Measured 2026-12-27, 16:55 to 17:13, CPU, 4 threads, 0 dollar, Qwen3-0.6B-Base, 8 validation windows. Choices and forecast: PREDICT-F.md, hashed before any number of this part.

| line | verdict | rounding 3 | 1 bit | GPTQ 3 (third arm, beside) |
|---|---|---|---|---|
| F1 abs(L)/F(B0+e) under 2 %, e clean | **fails by the point (1 bit), not decided** | +1.5 % (2.0) | +8.0 % (4.5) | -1.6 % (3.1) |
| F2 frozen L at most half of the recomputed L, B3 | **fails** (needs both arms) | .07 (.17): holds | 1.56 (.31): fails, 3.4 se over .5 | .96 (.29): fails |
| F3 share of B3's L, e recomputed: B1 / B2 | **neither** | -.10 (.09) / .38 (.05) | -.36 (.25) / .43 (.13), B2 not decided against .5 | .06 (.23) / .55 (.16), B2 by the point, not decided |
| F4 scale .5: L in [.4, .6], Q in [.2, .3] | **fails on L, holds on Q** | L .36 (.02), Q .238 | L .34 (.04), Q .229 | L .54 (.13), Q .255: holds |

Brackets: standard error over 8 windows, jackknife for ratios.

## Tables (KL; L and Q in % of the plain joint F(B3 + e recomputed))
Contexts: B0 nothing else; B1 the attention groups' whole error; B2 the MLPs' explained part (lost response, constant); B3 everything. Feeding: rec, recomputed on the stream seen; clean, frozen at eps(h); true, frozen at the residual of the plain assembled run (extra, one fixed vector).

### Rounding 3 bits, plain 1.4809. True residual against eps(h), medians: r2 1.02, c .51
| B | e | F(B) | F(B+e) | F(B-e) | L | Q |
|---|---|---|---|---|---|---|
| B0 | rec | 0 | .2514 | .2451 | +.2 (.3) | 16.8 (.9) |
| B0 | clean | 0 | .2513 | .2437 | +.3 (.3) | 16.7 (.9) |
| B0 | true | 0 | .2237 | .2381 | -.5 (.3) | 15.6 (1.0) |
| B1 | rec | .4096 | .8197 | .7894 | +1.0 (.7) | 26.7 (1.6) |
| B1 | clean | .4096 | .8274 | .7466 | +2.7 (.6) | 25.5 (1.8) |
| B1 | true | .4096 | .7707 | .7729 | -.1 (.6) | 24.5 (1.7) |
| B2 | rec | .4737 | .7668 | .8860 | **-4.0 (.9)** | 23.8 (1.6) |
| B2 | clean | .4737 | .8211 | .8445 | -.8 (.9) | 24.3 (1.8) |
| B2 | true | .4737 | .7243 | .8860 | **-5.5 (.9)** | 22.4 (1.7) |
| B3 | rec | 1.1033 | 1.4809 | 1.7941 | **-10.6 (1.7)** | 36.1 (2.8) |
| B3 | clean | 1.1033 | 1.6169 | 1.6397 | -.8 (1.9) | 35.5 (2.9) |
| B3 | true | 1.1033 | 1.4809 | 1.7322 | **-8.5 (1.5)** | 34.0 (2.6) |
| B3 | rec x .5 | 1.1033 | 1.1734 | 1.2869 | -3.8 (.7) | 8.6 (.8) |
| B3 | clean x .5 | 1.1033 | 1.2207 | 1.2365 | -.5 (.6) | 8.5 (.8) |
| B3 | true x .5 | 1.1033 | 1.1616 | 1.2805 | -4.0 (.6) | 8.0 (.7) |

### 1-bit container, plain 1.1693. r2 .66, c .37
| B | e | F(B) | F(B+e) | F(B-e) | L | Q |
|---|---|---|---|---|---|---|
| B0 | rec | 0 | .4260 | .4654 | -1.7 (1.4) | 38.1 (1.7) |
| B0 | clean | 0 | .4969 | .4177 | +3.4 (1.9) | 39.1 (2.4) |
| B0 | true | 0 | .2616 | .2336 | +1.2 (.5) | 21.2 (1.4) |
| B1 | rec | .4872 | .9912 | .9237 | +2.9 (1.7) | 40.2 (2.7) |
| B1 | clean | .4872 | 1.0563 | 1.0783 | -.9 (2.7) | 49.6 (5.2) |
| B1 | true | .4872 | .8957 | .8165 | +3.4 (1.0) | 31.6 (2.7) |
| B2 | rec | .3702 | .7011 | .7819 | **-3.5 (1.2)** | 31.8 (2.2) |
| B2 | clean | .3702 | .8013 | .8218 | -.9 (2.4) | 37.7 (3.9) |
| B2 | true | .3702 | .6001 | .6640 | **-2.7 (1.1)** | 22.4 (2.1) |
| B3 | rec | .9081 | 1.1693 | 1.3553 | **-8.0 (1.8)** | 30.3 (2.6) |
| B3 | clean | .9081 | 1.2668 | 1.5568 | **-12.4 (3.4)** | 43.1 (4.6) |
| B3 | true | .9081 | 1.1693 | 1.3260 | **-6.7 (2.1)** | 29.0 (2.6) |
| B3 | rec x .5 | .9081 | .9579 | 1.0206 | -2.7 (.8) | 6.9 (.6) |
| B3 | clean x .5 | .9081 | .9864 | 1.0844 | -4.2 (1.6) | 10.9 (1.2) |
| B3 | true x .5 | .9081 | .9649 | 1.0131 | -2.1 (.8) | 6.9 (.7) |

### GPTQ 3 bits, plain .7022. r2 1.07, c .63
| B | e | F(B) | F(B+e) | F(B-e) | L | Q |
|---|---|---|---|---|---|---|
| B0 | rec | 0 | .1647 | .1598 | +.4 (.7) | 23.1 (1.3) |
| B0 | clean | 0 | .1600 | .1651 | -.4 (.7) | 23.2 (1.3) |
| B0 | true | 0 | .1574 | .1498 | +.5 (.5) | 21.9 (.9) |
| B1 | rec | .4466 | .6438 | .6481 | -.3 (1.1) | 28.4 (1.4) |
| B1 | clean | .4466 | .6353 | .6485 | -.9 (1.8) | 27.8 (1.5) |
| B1 | true | .4466 | .6454 | .6277 | +1.3 (.8) | 27.1 (1.4) |
| B2 | rec | .0392 | .1977 | .2351 | **-2.7 (1.0)** | 25.2 (1.8) |
| B2 | clean | .0392 | .1945 | .2331 | **-2.8 (1.3)** | 24.9 (1.6) |
| B2 | true | .0392 | .1842 | .2236 | **-2.8 (1.0)** | 23.5 (1.4) |
| B3 | rec | .5317 | .7022 | .7705 | **-4.9 (1.0)** | 29.2 (1.5) |
| B3 | clean | .5317 | .7032 | .7687 | **-4.7 (1.6)** | 29.1 (1.8) |
| B3 | true | .5317 | .7022 | .7548 | **-3.8 (1.1)** | 28.0 (1.6) |
| B3 | rec x .5 | .5317 | .5653 | .6023 | -2.6 (.7) | 7.4 (.5) |
| B3 | clean x .5 | .5317 | .5658 | .5982 | -2.3 (.7) | 7.2 (.5) |
| B3 | true x .5 | .5317 | .5665 | .5909 | -1.7 (.7) | 6.7 (.5) |

Bold: negative by 2 standard errors or more, scale 1.

## What the residual offsets, and whether it is its response
With nothing else in the model, L is within 2 standard errors of 0 in 8 readings of 9 (the ninth is positive): the sign needs damage around it. Facing the attention error alone it is null or positive, never significantly negative: **the attention error is not what is offset.** Facing the MLPs' own explained part it is negative on the three arms (-4.0, -3.5, -2.7). That part, mostly the response the coded MLPs have lost, is the one target identified. It accounts for .38 to .55 of B3's L. The rest appears only when both kinds of damage are present: B1 + B2 - B0 gives .30 (.07), -.14 (.26), .68 (.22) of it. So no sum of two-body terms closes the account on the first two arms.
Whether it is a response depends on the coder. On rounding, the clean-stream residual offsets nothing (-.8) and the residual of the damaged stream does (-10.6, and -8.5 as one fixed vector): there the compensation is made by what changes in the residual under the inherited error. On GPTQ the clean residual already offsets the same amount. On the 1-bit container it offsets at least as much, but it also has more energy (r2 .66 for the true one). "The local contraction and this compensation are one mechanism" is therefore open for rounding and contradicted for the two other coders.

## Scale
Q is quadratic (.229 to .255 for .25). L is not linear at full size on rounding and 1 bit: with L = a s + b s^3, a ratio of .36 and .34 means that about 63 % and 57 % of L at scale 1 is first order (computed, post hoc). As one fixed vector the ratio is .47 on rounding (inside the line) and .31 on 1 bit. L stays negative at half size on the three arms (3.4 to 5.4 standard errors), so the sign does not come from the higher orders.

## Forecast
F1 .50, F2 .40, F3 (B1 .20, B2 .50, neither or both .30), F4 .50 with Q as the weak clause: it was L that failed. I had not expected the split between coders on F2.

## Deviations and limits
1. The lines name no arm count: F1, F2, F4 are judged on rounding and 1 bit together, GPTQ beside. Fixed in PREDICT-F.md for F2 and F4.
2. In B0 to B2 the maps Q, b, Q' are those fitted on the full assembled stream; the inherited error is smaller there, so "explained" and "residual" are split less exactly.
3. A frozen e is imposed while the rest of the stream moves: the clean residual under B3 is a field the coded model never makes.
4. The ratios for the clean feeding on rounding (B1, B2 over B3) have a denominator near 0 and are not quoted.
5. 8 windows, one model, one calibration seed; three arms on the same windows. The B-contexts were not run on SmolLM2.
Checks: e "rec" and "true" in B3 give back the plain joint to 6e-8 and 2e-8; B3 rec equals part 1.
Not done: the lost response -Q g - Q' G apart from the constant b, sequential GPTQ, inherited errors permuted between tokens, attention residuals.
Files: f/*.npy (KL by window), log/judgeF.txt, ctx.py, judgeF.py, PREDICT-F.md.
