# RESULTS-E: odd and even parts of the final damage (LINES-CONTEXT-ADDENDUM-1.md)
**E1 FAILS: the real MLP residual does not sit in less sensitive directions; its even part is HIGHER than a rotated one's on 4 arms of 5. E2 HOLDS: L(e) < 0 on the three arms of the 0.6B. E3 is NOT met on both SmolLM2 arms: +8.8 % on the 1-bit container, unstable on rounding 3 bits. By the reading rule fixed beforehand, "less sensitive directions" falls and "compensation" stays.** Measured 2026-12-27, 15:58 to 16:55, CPU, 4 threads, 0 dollar. Choices and forecast: PREDICT-E.md, hashed 16:00:02.

| line | verdict | numbers, percent of F(e) (standard error over 8 windows) |
|---|---|---|
| E1 Q(e) < Q(R1 e) | **fails** | Q(R1 e) - Q(e), 0.6B: -2.9 (.8), -4.0 (.7), -2.3 (.6), so the condition on 2 arms of 3 is already lost, each at 3.8 se or more. SmolLM2: 1 bit -6.1 (1.2); rounding 3 +20.2 (11.3), not decided |
| E2 L(e) < 0 | **holds, 3 of 3** | -10.6 (1.7), -8.0 (1.8), -4.9 (1.0). SmolLM2, outside the line: 1 bit -15.9 (2.5), rounding 3 +9.5 (7.4) |
| E3 R1 over +5 % on both SmolLM2 arms | **fails by the point, not decided** | 1 bit +8.8 (1.6); rounding 3 -25.5 (14.4) with the 2 declared draws, +18.4 (14.1) with 8 draws (post hoc) |

## Qwen3-0.6B-Base, all MLP residuals changed (KL; L, Q and gaps in % of F(e))
| arm | F(0) | F(e) | F(-e) | F(R1 e) | F(-R1 e) | L(e) | Q(e) | L(R1 e) | Q(R1 e) | gap F(R1 e) - F(e) | odd part | even part |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r3 | 1.1033 | 1.4809 | 1.7941 | 1.6173 | 1.5710 | -10.6 (1.7) | 36.1 (2.8) | +1.6 (.5) | 33.2 (2.3) | +9.2 (1.8) | +12.1 (1.7) | -2.9 (.8) |
| one1 | .9081 | 1.1693 | 1.3553 | 1.2064 | 1.2249 | -8.0 (1.8) | 30.3 (2.6) | -.8 (.8) | 26.3 (2.4) | +3.2 (2.0) | +7.2 (1.9) | -4.0 (.7) |
| g3i0 | .5317 | .7022 | .7705 | .7270 | .7140 | -4.9 (1.0) | 29.2 (1.5) | +.9 (.8) | 26.9 (1.9) | +3.5 (1.8) | +5.8 (1.4) | -2.3 (.6) |

R2 (dense rotation), gap = odd + even: r3 +6.6 = +9.4 (1.6) - 2.8 (1.2); one1 +6.2 = +8.1 (1.9) - 1.9 (.5); g3i0 +3.2 = +4.4 (.8) - 1.2 (.8). Same signs.

## SmolLM2-360M
| arm | F(0) | F(e) | F(-e) | F(R1 e) | F(-R1 e) | L(e) | Q(e) | L(R1 e) | Q(R1 e) | gap | odd | even |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| one1 | 1.6905 | 1.9363 | 2.5536 | 2.1067 | 2.1487 | -15.9 (2.5) | 28.6 (2.2) | -1.1 (.5) | 22.6 (1.7) | +8.8 (1.6) | +14.9 (2.1) | -6.1 (1.2) |
| r3, 2 draws | 1.2371 | 2.3433 | 1.8967 | 1.7454 | 3.4391 | +9.5 (7.4) | 37.7 (5.8) | -36.1 (10.8) | 57.8 (10.9) | -25.5 (14.4) | -45.7 (13.8) | +20.2 (11.3) |
| r3, 8 draws, post hoc | | | | | | | | +2.7 (2.8) | 62.9 (9.5) | +18.4 (14.1) | -6.8 (8.3) | +25.3 (8.8) |

R2 on one1: +10.9 (2.1) = +16.2 (2.5) - 5.2 (1.2). On r3: -24.5 (12.2), 2 draws.
**Rounding 3 on SmolLM2 is not a two-term regime.** Its 16 signed draws of R1 split into 1.57 to 2.36 and 3.35 to 3.79, and F(e) goes from 1.25 to 4.06 between windows. R1 and -R1 have the same law, so the -36 % odd part of the first two draws is chance: 8 draws bring it to +2.7. Nothing about compensation can be read there. The cause of the two states was not looked for.

## "Less sensitive directions" against "compensation"
- On the four arms that behave (0.6B x 3, SmolLM2 1 bit) the picture is the same: minus the real residual costs more than either rotation, the real one costs less, and a rotated one has almost no odd part (-1.1 to +1.6 %). The advantage is wholly in the sign.
- The even part goes the other way, by 2 to 6 %: the real residual points in directions slightly MORE costly than its rotations. This works against the reader's bet.
- "Compensation" here means only that the damage is lower with +e than with -e, given everything else in the model. It does not name what is offset (part 3 asks this). L and Q are exact parts of the intervention; reading them as gradient and Hessian needs the scale check of part 3.
- The residual as a whole still costs: F(e) is above F(0) by 22 to 26 % of F(e) on the 0.6B.

## Extra, one MLP at a time (not lines; everything before it plain; L in % of the joint)
| block | r3 | one1 | g3i0 | | SmolLM2 block | r3 | one1 |
|---|---|---|---|---|---|---|---|
| 3 | -.29 (.38) | -.77 (.46) | -1.34 (.45) | | 3 | -5.40 (4.80) | -.25 (.23) |
| 9 | -1.24 (.27) | -.22 (.20) | -.78 (.35) | | 10 | +.45 (.62) | -.42 (.22) |
| 15 | -.28 (.16) | +.22 (.12) | -.34 (.23) | | 17 | -.71 (.63) | -.21 (.11) |
| 21 | -.52 (.20) | +.56 (.12) | +.26 (.33) | | 24 | +.07 (.10) | +.15 (.06) |
| 26 | -.49 (.42) | -.67 (.13) | +.14 (.30) | | 30 | -.26 (.19) | -.61 (.17) |

L(e) is negative on 18 sites of 25, but over 2 standard errors only on 6, and significantly POSITIVE on 2 (one1 block 21, SmolLM2 one1 block 24). So the compensation is a net effect of many groups, not a rule for each. The even part is lower for R1 on 20 sites of 25.

## Forecast
E1 (.45), E2 (.55), E3 (.40): no line had a clear forecast. My split of the r3 gap (60 % even) was wrong in sign: the even part is negative.

## Deviations and limits
1. As the addendum declares: all MLP groups at once. e is recomputed on the stream of each run, so under "-e" it is not minus the same vector downstream. Part 3 has a frozen version.
2. The 6 extra R1 draws on SmolLM2 r3 (rote_draws.py) were added after reading the first two. The line is judged on the 2 declared draws; both readings are given.
3. The SmolLM2 1-bit container was built on 12 calibration windows, the 0.6B's on 32.
4. 8 windows, one calibration seed. The three 0.6B arms share the model and the windows: they are not three independent trials.
Checks: identity over the plain assembly 6e-8 (0.6B r3), 9e-7 and 9e-8 (SmolLM2); R1 e on r3 equals point 192's MLP-only joints to 7e-7.
Not done: GPTQ on SmolLM2, attention residuals, more draws on the other arms, the cause of the two states.
