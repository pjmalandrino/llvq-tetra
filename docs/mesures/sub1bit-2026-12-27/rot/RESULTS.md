# RESULTS: rotating the residual on the output side (LINES-CONTEXT.md part b)
**The dead clause does not fire (R1 is over 10 % on one arm of three), but O1 fails: R1 moves the joint by +11.2 % on rounding 3 bits and +6.0 % on the 1-bit container, and only -2.2 % on GPTQ 3 bits. O2 holds, narrowly. O3 fails: untying the residual RAISES the joint on two arms and lowers it on GPTQ only.** Measured 2026-12-27, CPU, 0 dollar, Qwen3-0.6B-Base, 8 validation windows of 1,024, KL at positions 1::4, 2 draws. Choices and forecast: PREDICT-R.md, hashed 15:03:43, before any transformed joint.

| line | verdict | numbers |
|---|---|---|
| O1 R1 under 5 % on the three arms | **FAILS** | r3 +11.2 (se 2.7), one1 +6.0 (2.5), g3i0 -2.2 (2.5). r3 alone decides it, 2.3 se over the line |
| O2 R2 over 5 % on two arms | **holds by the point, not decided** | r3 +7.9 (2.0), one1 +7.6 (2.5): 1.5 and 1.0 se over 5. g3i0 +3.0 (1.9) |
| O3 R1 and R3 lower the joint on two arms each | **FAILS** | both lower it on g3i0 only (-2.2, -8.5); r3 +11.2, +6.6; one1 +6.0, +4.6 |
| Dead: R1 over 10 % on two arms | **does not fire, not decided** | one arm by the point (r3, .4 se over 10); one1 is 1.6 se under 10, g3i0 3.1 se under |

## Joints and paired change against R0 (standard error over 8 windows)
Gate: R0 equals the plain assembly within 1.3e-7. Plain joints: r3 1.4809, g3i0 .7022 (the duel's value on these windows), one1 1.1693 (theory7b's value).
| arm | transform | joint | all groups, % | draws | windows lowered | attention only, % | MLP only, % |
|---|---|---|---|---|---|---|---|
| r3 (1.4809) | R1 sign flips | 1.6461 | +11.2 (2.7) | +10.2, +12.1 | 0/8 | +1.9 (1.5) | +9.2 (1.8) |
| | R2 dense rotation | 1.5984 | +7.9 (2.0) | +8.0, +7.9 | 1/8 | +.7 (1.3) | +6.6 (1.0) |
| | R3 another token | 1.5784 | +6.6 (1.6) | +5.6, +7.5 | 0/8 | -1.4 (1.2) | +7.5 (1.4) |
| | R4 (extra) | 1.6129 | +8.9 (2.7) | +10.2, +7.6 | 0/8 | | |
| g3i0 (.7022) | R1 | .6867 | -2.2 (2.5) | -2.7, -1.8 | 6/8 | -3.5 (2.4) | +3.5 (1.8) |
| | R2 | .7233 | +3.0 (1.9) | +2.2, +3.8 | 2/8 | +.6 (2.2) | +3.2 (1.4) |
| | R3 | .6427 | -8.5 (1.8) | -8.2, -8.7 | 7/8 | -9.3 (1.4) | +1.3 (1.4) |
| | R4 | .6767 | -3.6 (3.2) | -3.1, -4.2 | 7/8 | | |
| one1 (1.1693) | R1 | 1.2396 | +6.0 (2.5) | +6.5, +5.5 | 1/8 | +1.8 (1.2) | +3.2 (2.0) |
| | R2 | 1.2582 | +7.6 (2.5) | +7.8, +7.4 | 1/8 | -.1 (1.0) | +6.2 (1.9) |
| | R3 | 1.2230 | +4.6 (1.4) | +5.3, +3.8 | 0/8 | -.4 (.6) | +4.9 (1.5) |
| | R4 | 1.2455 | +6.5 (2.7) | +6.5, +6.5 | 1/8 | | |

R4, declared before any transformed joint: as R1, in the eigenbasis of the residual on the windows READ, so that their own covariance is kept exactly. R1 minus R4: +2.2 (se 1.6), +1.4 (1.6), -.5 (1.1), so R1's effect is not explained by the covariance it fails to keep on unseen windows.

**Where.** All nine MLP changes are positive: the real MLP residual costs LESS than a transformed one of the same size. It is clear on r3 (4 to 7 se) and on one1 for R2 and R3 (over 3 se), weaker elsewhere (.9 to 2.3 se). In attention the changes are small, except R3 under GPTQ, -9.3 % on 8 windows of 8: there the token's own residual costs MORE than another token's. That one cell makes GPTQ's sign.

**Does the covariance shape matter?** R1 (kept) minus R2 (changed): +3.2 (se 1.0), -5.2 (1.8), -1.6 (.9) on r3, g3i0, one1. No common sign: keeping the shape does not bring the joint closer to R0 on r3.

## Invariance checks (one group, MLP of block 10, r3; log/check2_r3.log)
- R1, 64 covariance windows: covariance changed by 6e-6, norm token by token 4e-7, Gram kernel 7e-7, c, r2, rho identical to 5 decimals (.57074, 1.0478, .55757). R2: norm 2e-7 and Gram kernel 6e-7 unchanged; covariance changed by 1.06 (relative, Frobenius).
- On validation, R1 changes the sample covariance by .71, R2 by 1.13, R3 by .15, R4 by 2e-6. The covariance of 8 windows is itself noisy: two halves of 16 train windows differ by .82 to .90.

## What it says about v4, and what it does not
- Says: the residual's norm, c, r2, rho, Gram kernel and covariance shape do not fix the joint. With all of them kept (R4), it moves by +8.9, -3.6 (not separated from 0) and +6.5 %. The orientation of the residual relative to the network is worth 6 to 11 % on two arms, the size of v4's own error (5.3 % mean on the duel's 25 arms).
- Says: "a residual tied to its token costs more" is false for MLPs here. It is true for GPTQ's attention.
- Does not say that v4 mispredicts by that amount. v4 carries the vector eps itself, read on the clean stream, and not only its statistics; only its fresh part is drawn blind. Its prediction for a rotated coder was not computed.
- Does not separate local price from composition: a rotated residual may also cost more group by group. The sum of the 55 singles under R1 was not read.
- Does not name the orientation that matters.

## Forecast
Right on O1 (.20) and O2 (.80) and on the dead clause (.35). Wrong on O3 (.65). My central values had the wrong sign on r3 and one1 for R1 and R3, and three of the nine cells fall outside my 80 % ranges (r3 under R1 and R3, one1 under R3).

## Deviations and limits
1. Covariance windows raised from 16 to 64 after a first check, before any transformed joint; the fits were redone. R4 added at the same moment.
2. The kept part includes v4's response term -Q'G, with Q' read at the true assembled displacement of the plain model, not at the law's.
3. R3 keeps each token's own |eps| and takes the direction of another token, later tokens included.
4. check.py, one of the hashed files, was broken by my last edit before the freeze; check2.py is the repaired copy, run after the joints. The same check had passed at 15:00 on the first fit, R4 aside.
5. The check ran beside a fit for about one minute (12 threads for a limit of 6).
6. Two draws, 8 windows, one model, one calibration seed. The windows are the first 8 of validation. Hashes are local.
Not done: singles under R1, v4's own prediction for the rotated coders, attention or MLP split for R4, a second model.
Files: joints.csv (by window), log/judge.txt, log/pairs.txt, PREDICT-R.md, PREDICT.sha256, clock.txt, NOTES.md.
