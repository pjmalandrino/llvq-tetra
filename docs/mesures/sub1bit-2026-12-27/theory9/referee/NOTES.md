# referee: verdict first (2026-12-27)
1. The core survives: along a damaged stream a coded block's unexplained error is largely replaced, not added to. Shown on three trained models with 1-bit containers and on one with rounding and GPTQ MLPs.
2. The operator is right on the bound. On 24 cells frozen before reading, v3 errs by 6.0 % on average and 13.0 % at worst; v1 by 12.6 and 44, or 34 without the mirror.
3. He would be wrong to conclude that v3's FORM is the right one. On the four ordinary arms v3 leads the lam-free law by 2.0 points (se 3.1) and K0 by 5.0 (se 6.6). It is best on 7 of the 15 subsets of these arms.
4. Error grows with distance from development: 3.6, 6.0, 9.1 %.
5. Running the assembly on 32 train windows beats v3 on all four ordinary arms. The law explains; it does not save.
6. "Same memory whatever the coder" holds on MLPs of one model, at 3 or 4 to 1, not 18 to 1: the .25 is mostly the ramp of damage in the first eight blocks.
7. It is not shown for attention: .041 between coders against .050 between groups beyond block 8.
8. For near-isotropic coders this agreement is forced at first order. GPTQ on MLPs and the covariance swap are the real evidence.
9. "Memory is geometry, energy is price" is a difference of degree: in logs, .17 to .21 against .29 to .42.
10. The probe predicts the assembly's memory because the law lands near the true inherited error. That is the claim to state, and nobody measured it directly.
11. The strongest result of the night is the weighted Hessian: 3.3 times, window interval 2.9 to 3.8, by intervention, 5 lines of 5. Its risk is the baseline, not the statistics.
12. Reading the energy instead of fitting it is not an improvement yet: 8.4 to 7.3 %, one arm worse by 6 points.
13. An 8-window joint is known to 5 %. The paired error of a law by window was never saved, so no 10 % line can be called passed or failed near the line.
14. One seed everywhere, one trained model for every ordinary-quantizer claim. Freezing order is sound where I could check it, without external timestamps.
15. Next: the weighted Hessian in sequential GPTQ on two models, then memory with GPTQ on attention in a second family. Do not add a term.

## Probabilities (mine, estimated)
| | statement as I read it | probability |
|---|---|---|
| a | replacement, with c readable on the block alone (medians within .10), in a second trained family with ordinary quantizers and three seeds | .85 |
| b | coder-independence with a production-grade calibrated quantizer, MLP and attention, within 10 % relative | .40 (MLP alone .70, attention alone .40) |
| c | weighted Hessian: at least 20 % under sequential calibration at 3 bits on both of two other models | .45 (some gain on both .65) |
| d | with the energy read, within 15 % on a given unseen unsaturated arm .75; on every arm of a set of six over two models .35; mean of the set within 15 % .80. Headline | .35 |
Basis for d: errors of that variant on five known arms are -2.5, +15.2, -5.8, -5.8, -8.5 %, so one arm already sits at the line.
Basis for b: GPTQ equals rounding within .009 on MLPs, but sequential calibration also changes the mean part of the error, and attention already spreads by 10 to 23 % between codings.

## What I could not check
- No model was loaded. Every joint is taken from the logs; I did not rerun one.
- The per-window error of any law, any second seed, per-window joints of most arms: not on disk (NOISE.md section 5).
- The papers: 2608.08188, 2609.11716, 2607.12266 were not opened, by the rule of this task. P163 and P165 remain unverified at the source.
- The distance between d_law and d_true: streams deleted.
- The 1-bit container on twin G shows a relative weight error of 1.1e7 on v and .9997 on o (synth2/log/meas.log). A rescaling between v and o would explain it, since the group's outputs look finite. Not verified. The arm is saturated and should not be used.
- Tallies in FORKS.md sections 1 and 2 are my counts and depend on how sub-lines are grouped.

## Files
CLAIMS.md, FORKS.md, NOISE.md, TAUTOLOGY.md, REPLICATION.md; calc/noise.py, laws.py, memory.py, extra.py, last.py with their logs; clock.txt (time at writing). Started 00:39 on 2026-12-27. Numbers from arrays only, CPU.
