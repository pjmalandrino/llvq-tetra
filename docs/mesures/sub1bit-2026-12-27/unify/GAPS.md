# GAPS: what the law still reads, and what I could derive
Sun Dec 27 02:12:32 CET 2026. Labels: DERIVED, MEASURED (journal point, or TOY = my numpy runs on the real Qwen3-0.6B-Base, 2 train windows of 256 tokens, one draw), POST HOC (saved arrays of synth2), CONJECTURE.

## Ranking
| rank | gap | what it may explain | evidence |
|---|---|---|---|
| 1 | the fresh part z is drawn blind | 7 to 16 % of the joint, low side | MEASURED: a Gaussian fresh part is 7.1 and 7.7 % too cheap, a mismatched one 9 to 16 %, 8 windows of 8 (point 167). Below I derive that the dropped term is of the same order as the terms kept |
| 2 | why real errors make MLPs forget faster | nothing in v4's level (c is read), but all of its explanatory value: without it c is a table of 54 numbers | MEASURED exponents 2.2 to 5.9 against 1.1 (point 164). Mostly explained below |
| 3 | energy r2 in attention | up to 5 points: v3 to v4 moves the hybrid from -11.4 to -5.8 | read by v4, so no longer a level gap. Cause: the moving pattern (point 167); the sum of squared weights is refuted as the account |
| 4 | large damage, +15 % at 3 bits | the largest single miss | no explanation. Opposite sign to gap 1, so the good mean of v4 contains a cancellation |
| 5 | one c, one r2 a group | small | POST HOC: over the deciles of a, sd of c is .02 to .07, of ln r2 .03 to .1 on unsaturated arms |
Rank 1 explains level, rank 2 explains the law. I worked on both.

**A fact about V4.md to repair first.** The four errors it quotes (-2.5, +15.2, -5.8, -5.8) are not v4's. synth2/lawE4.py replaces the energy by the probe's ratio but still passes the memory through the fitted curve 1/(1 + lam a). v4 as written (c read, lam gone) had been scored on no arm when it was frozen. The duel is its first score, not its first blind score.

## Gap 2. Why trained MLPs forget faster under the error they inherit
### Derivation
1. *Polarisation (identity).* I2 = |eps' - eps|^2 / |eps|^2 = 1 + r2 - 2c, hence **1 - c = I2/2 + (1 - r2)/2**: forgetting is half the interaction energy plus half the energy lost.
2. *Order (DERIVED).* Move by s d. K is symmetric, so d/ds K(h, h+sd) at 0 is half of d/ds K(h+sd, h+sd). So I2 starts at s^2 and is even at that order; the loss (1 - r2)/2 starts at s and is ODD. The odd slope of c is exactly half that of r2.
3. *Which displacements have an odd slope (DERIVED).* The slope is the mean over tokens of <grad ln(energy of the block's internal activity at h), d>. It vanishes in mean for any d drawn independently of the token's h with mean zero, whatever its covariance. So the spectrum of d alone cannot give an odd term; only its correlation with the token can.
4. *Where the correlation comes from (DERIVED).* A coder whose error has zero mean given h gives d uncorrelated with every function of h at first order in dW. It appears at second order (attenuation of upstream answers). A coder with a mean part (deletion, shrinkage) has it at first order. So the excess should vanish for fine unbiased rounding, grow with damage, and be there at once for the 1-bit containers.
### Test (TOY/real.py, frozen lines in TOY/PREDICT-REAL*.md)
Coded MLPs of the real model, raw coding error, true assembled displacement d, and vectors of the same norm token by token. Exponent p in c = (1+t)^-p, medians over 27 MLPs:
| rounding | t | d, full size | d of another token | isotropic | d x .25 | -d x .25 | other token x .25 | isotropic x .25 |
|---|---|---|---|---|---|---|---|---|
| 5 bits | .025 | 1.13 | .92 | 1.24 | .78 | 1.93 | .19 | 1.24 |
| 4 bits | .110 | 1.50 | 1.04 | 1.16 | 1.74 | .37 | .71 | 1.22 |
| 3 bits | .498 | 2.01 | 1.20 | 1.07 | 3.16 | -.71 | 1.27 | 1.07 |
- At 3 bits, giving each token the error of ANOTHER token (same covariance, same norms) takes back 82 to 84 % of the gap in ln p. The spectrum of the inherited error is not the cause. **Its correlation with the token is.**
- With -d in place of d the block remembers better than perfectly (c 1.018, r2 1.11 at 3 bits, scale .25). The odd term is .67 of 1 - c there, positive in 25 MLPs of 27.
- Step 2 checked: odd slope of r2 over twice that of c, .94, 1.00, 1.00 at 3, 4, 5 bits.
- Step 4 checked: odd slope over sqrt(t): .279, .060, -.024 at 3, 4, 5 bits. At 5 bits it is inside the noise of the shuffled control: **the excess is gone at small damage.**
- I2 / t, medians for d, -d, another token, isotropic: 2.78, 2.61, 2.93, 2.59 (3 bits); 3.07, 2.99, 3.07, 2.94 (4); 3.11, 3.07, 3.05, 2.94 (5). Between 2.59 and 3.11 for four directions and three rates.
### The same split on the saved arrays (POST HOC, TOY/collapse.py, residual with its explained part removed, 1,024-token windows)
MLPs, own stream x .25: (1-c)/t runs from 4.6 to 13.0 over seven coders at 1, 3 and 4 bits. Split by step 1: interaction part 2.05 to 3.80 (2.05 to 3.11 without the mirror), loss part 2.2 to 9.6. The spread between coders is in the signal lost, and the largest losses are the containers', as step 4 says. Random twin: interaction part .98 to 1.03 for a derived value of 1 (product of two normalised factors), loss part .03 to .13.
**So for MLPs: 1 - c = kappa t + loss.** kappa: small spread over coder and direction, derived at 1 for random weights. Loss: the energy of the block's internal activity that the inherited error removes, zero for errors blind to the token.
- Against a universal kappa, same arrays: at t = .5 the interaction part is 1.33 under the common inherited stream and 2.53 under an isotropic one (4-bit rounding). So one kappa for all directions holds at small t on what I saw, not at t = .5.
### Attention is different
At 3 bits the odd share is -.05: no signal loss. The excess is in I2: 2.94 for d, 2.77 for another token, 1.67 isotropic. There the SPECTRUM of d is the cause. This fits point 167: the attention excess is already in a twin with random entries.
### What failed or stays weak
- Gate R0 as I froze it: its first clause holds (4-bit c .855 for .78, line .08), its second fails (isotropic over real exponent .77 at 4 bits, .53 at 3 bits, line .5). By my own rule these runs may not be read as a test. They are exploratory until repeated on the bench with the residual, 8 windows, two families.
- R3 mixed: removing d's component along h takes back 12 % of the gap at half size, 46 % at full size (line: a third). S3 fails at 5 bits (.92 against 1.24).
- *Uniform attenuation* (d_sig = - sum q_j g_j(h), one scalar per past increment): past increments are opposed (.96 of their weight, HELD) but d_sig carries .18 of the odd loss on MLPs (kill line .20). KILLED. The lost signal is finer than a common shrink.
- So what is still read: one number a group, the energy lost. CONJECTURE: upstream blocks fail to write the features this block's gate was waiting for.

## Gap 1. The blind draw is not a small approximation
DERIVED. Take weight errors independent between groups, symmetric, of amplitude s, and expand E[KL] in s.
- Order 2: sum_k of the single-group quadratic costs. Nothing else in expectation.
- Order 4 holds, for a pair j < k: (a) |I_k[f_j]|^2, bilinear in (dW_j, dW_k); (b) (c - 1) eps_k against eps_k; (c) the original network's curvature B_jk = second derivative of the later blocks applied to (f_j, f_k); (d) **the cross term 2 < I_k[f_j], B_jk >**, whose expectation is not zero, since both are bilinear in the same two draws.
v4 has (a), (b), (c). It draws z independently, so it sets (d) to zero. (d) is of the same order as (a). **v4 is therefore not asymptotically exact in its first correction; it is a closure.** The size of (d) is not derived. The redraw experiment reads something close to it: +8 to +19 % of the joint on two arms.
Consequence 1: (d) involves blocks after k, so no reading on group k alone gives it. It needs the downstream map, which the law has since it carries the original network.
Consequence 2, a concrete repair, not run: use for eta the coded group's own fresh part at the predicted state, eps_k(h + d_law) - c eps_k(h), read on the evaluated windows, instead of a draw. That is the coded group run at the law's stream, hence the assembly itself. So **the honest choice is between a blind z with an error near 10 % and running the assembly.** No intermediate object is visible to me.
