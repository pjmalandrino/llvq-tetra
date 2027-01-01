s=open('NOTES.md').read()
v='''## 0. Verdict
1. There is a model where the law is exact (toy R: normalised state, random readout, independent errors): 1 - Z/J = prod(1 - s_i/J), J the KL between two unrelated contexts of the original. The additive unit is -ln(1 - KL/J). KL, Bhattacharyya and the angle are not additive. kappa = (J/S)(1 - e^{-S/J}) for many small groups.
2. That law does NOT carry a trained network. In a trained toy the true joint (block 0 out) is .91 to 2.67 times S: errors of different groups are coherent, by an amount the singles do not hold. Flip the signs at random and the ratio is .98 +- .07 (16 rows, two nets, two containers); at S above 1 nat it falls to .85, where the law gives .84.
3. So kappa on a real model is not a saturation constant. It is saturation (a few %) x coherence (above 1) x what the closed forms take back (below 1). Saturation alone cannot make 0.94 and 0.80: with J about 11 it gives .95 and .92.
4. Why singles forget nothing: L = (V/2) lambda^2 is quadratic while the KL is first order in lambda. Exact in toy R; in the trained toy it gives the singles' forgetting within 8 % (16 of 16). Forgetting is not made by a new mechanism at the assembly.
5. FAILED: the order of the two containers (the toy has it backwards), the compounding of errors moved to other positions (real 1.84 to 2.50, toy .86 to 1.01), the evenness of single errors in the trained toy, the per-position version of the law.
'''
s=s.replace('@@VERDICT@@',v)
i=s.index('R1 J(1-cos)/measured'); j=s.index('## 3. Toy T')
s=s[:i]+'''R1, J(1 - cos) against measured: 0.6 % at worst: HELD. R2, product law on ONE draw of the rotations: within 3 % on five of six, 3.8 % on the sixth: MISSED by the letter; the theorem is on the mean over rotations, and 200 draws at d = 16 and 64 give mean cos = product within 2.1 standard errors on six of six (toyR2.log).
R3, sign flip: Z within 1.5 %: HELD. R4, lambda = 1 - cos within 0.01: HELD; L within 5 %: MISSED on four of six (6.5 to 17 %: a small second-order quantity under sampling noise). R5 HELD (2.4 %). R6 formula HELD (0.6 %); Bhattacharyya joint/sum .94 to .77: not additive.
The singles' L printed there (sum L singles/S, partly negative) is Monte Carlo noise of psi and is not used. Fact (ii) is only half reproduced by toy R: L/Z of the joint is .05 to .19, not one half.

'''+s[j:]
s+='''Numbers: tally.log (script over the logs). Rows: net0 and net1, N and P, three levels.
| fact | toy R | trained toy |
|---|---|---|
| (i) sub-additive at large damage | yes, exact | yes with all groups at S above 1 nat: raw .73 to .89, falling with S. No without block 0: 1.4 to 2.7 |
| (ii) forgetting small in singles, large in the joint | quadratic law exact; joint share too small | singles 1.5 to 15 % of S (12 groups, few effective), joint L/Z .11 to .54 without block 0, up to .61 with it |
| (iii) forgetting even in the error | exact | partly: lambda under random signs = sum of the singles' even lambda within 35 % on 15 of 16 (within 10 % on 8); but lambda(all +) is larger, median about twice |
| moved errors compound (1.84 to 2.50 on real models) | no, at most 1 | NO: .86 to 1.01 on 16 rows, two nets. The toy lacks this |
The brief asked for the three facts before trusting the toy: two and a half are there. Its use for real models is therefore a test, not a derivation.
### 3.2 Composition
| block 0 out unless said | N (delete, refit) | P (rank r) |
|---|---|---|
| all-plus raw joint / S, net0 | 1.53, 1.78, 1.37 | 2.67, 2.11, 1.82 |
| the same, net1 | 1.58, 1.72, 1.48 | 2.46, 2.13, 1.85 |
| random signs / S_even, net0 | .96, .84, 1.10 | 1.08, .91, 1.03 |
| the same, net1 | .97, .94, 1.06 | .98, 1.03, .91 |
| errors frozen on the clean stream, in place, joint/sum (toyV) | 1.58, 2.73; 1.65, 2.75 | 3.44, 3.57; 3.54, 3.90 |
| the same errors moved to another sequence | .99, .95; 1.00, .99 | .99, .91; 1.01, .97 |
- Units, random signs, joint over sum (mean, sd over 16 rows): KL .981 (.068), -ln(1-KL/J) 1.018 (.077), Bhattacharyya .991 (.072), -ln(1-lambda) .994 (.162), N .900 (.056). At these damages every unit is additive once coherence is averaged out and none is when it is not: Bhattacharyya reads the same excess as KL within 10.8 %. The unit was not the problem.
- Coherence makes forgetting: L/Z is .15 to .73 for errors in place, 0 to .12 for the same errors moved (32 rows). On real models moved errors still forget (share .27 to .42, theory6): a second difference.
- With frozen outputs and all groups the joint is 2.0 to 2.8 times the sum; with the real weights .73 to 1.02 (levels differ). At the first common level (m 40, r 10): 2.18 and 2.79 against .855 and .808. A damaged group fed a damaged stream adds much less than its single error: this response is order 3 and up and is as large as the loss itself (theory7b's T6 seen at work).
### 3.3 The second measurement
Sum of the shifts, Zsum = KL(p || softmax(log p + sum_i(log q_i - log p))): costs nothing beyond the singles, holds every pair term. Block 0 out: .71 to .83 of the raw joint on 12 rows (S: .38 to .73), closer than S on 12 of 12. A1 asked 20 % on five of six: 3 of 6 on net0: REFUTED. All groups: 1.14 to 2.24 times too high, worse than S.
So the full output law of every single, summed, still misses the joint by 20 to 120 %. What closes it in the toy is one run of the assembly itself (theory7b's T7), or the sign mean if only the incoherent part is wanted.
### 3.4 The two containers
At equal S the raw all-plus kappa of P is ABOVE that of N on 8 of 8 pairs without the dominant MLP: the opposite of the real order after repair (.80 against .94). With all groups P is under N after repair (.80 against .86 near S 1.6, net0), and the dominant block 0 does that. Refitting the P singles (Q1) does not bring them to N: REFUTED (1.21 against .96).
The participation of positions does not order them either (P .86 to .88, N .81 to .84). Under random signs the two agree on average. So in the toy the container difference is entirely coherence, and its sign is not a property of "low rank". I have no derivation of .94 against .80.
### 3.5 Lines, held and refuted
| line | verdict |
|---|---|
| P1 KL/lambda constant within 15 % in [J/2, J] | for true-sign errors 41 of 48 within 15 % (medians 2.56, 2.53), for flipped errors no (up to 6, or negative lambda): REFUTED as written |
| P2 sign law within 8 %, 8 draws | 13 of 24: REFUTED |
| P3 even singles, .8 to 1.2 | holds on few rows, .18 to 3.5 overall: REFUTED |
| P4 N above P after repair, equal S | held on both nets with all groups and with MLPs alone; contradicted without block 0 |
| P5 singles' L under 10 %, joint 3 times | REFUTED (one group dominates) |
| P6 P more concentrated | REFUTED |
| P7, Q5, W5 moved errors at most 1.05 | HELD, 32 of 32 (and this is where the toy leaves real models) |
| Q1 | REFUTED |
| Q2 singles' L under 5 % | REFUTED (5.6 to 6.7 %) |
| Q3 | REFUTED (ratios down to 1.0 without block 0) |
| Q4, S3 sign law within 8 %, 24 draws | 9 of 16 (rms 8 %): REFUTED |
| S1 lambda adds under signs within 10 % | 1 of 6: REFUTED |
| S2, W2 corollary 3a within 15 % | HELD, 16 of 16 (4 to 8 % low) |
| S4 per-position form closer | 6 of 12, asked more than half: REFUTED |
| S5 expected failure of the container order | as expected |
| W1, W3, W4 (replication on net1) | HELD (J/C 2.41) |
| A1; A2; A3 | REFUTED; HELD; REFUTED (P rows .20, .30, .65) |

## 4. A retrodiction on real models (retro.log; journal numbers of theory5, FINDINGS 137 and 138; no new measurement)
Twelve compressed states (three models, .28 to 1.99 nat, before and after repair and global stage): KL / lambda has median 3.68, range 3.37 to 4.60, ten of twelve within 15 %. The KL is first order in the forgetting coefficient over a factor 7. Toy R explains the FORM (Theorem 3: Z = lambda J + psi(|y|^2) - psi(v0), lambda even in the error).
It does not give the 3.7: J/2 would be at least about 4.9 to 6 for these models, so they shrink more than a calibrated erasure would. The value 3.7 is a fit.

## 5. Predictions for real models
PREDICT-real.md, sha256 bde00f7e764644b334e0e403db69e74f556b4d655632b614eb94702dc5f94271, frozen 08:02, ten lines; DEVIATION-real.md corrects one count. The decisive one is line 3: under random signs the two containers read the same ratio within .10, against theory7a's H2.

## 6. Limits
Toy R averages over a random readout; a trained readout is correlated with the state. The trained toy has 12 groups of which 1.5 to 3 carry the loss; two training seeds of ONE source and one architecture; repair is one sequential least squares. S without block 0 stays under .4 nat, below the real 1.2 to 2. No error bars on single rows beyond the 8 or 24 sign draws.
The first toyM run read a stale 200-step checkpoint; its log is kept as toyM_undertrained200.log.
'''
open('NOTES.md','w').write(s)
