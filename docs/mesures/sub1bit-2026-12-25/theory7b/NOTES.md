# theory7b: what the map cannot determine, and what the second formula is worth (2026-12-26)
Labels: theorem (complete proof here) / second-order argument / measured / computed / fitted. Local, CPU, validation only.
Frozen files, sha256 in PREDICT.sha256: PREDICT-1 (06:50, part 2), 2 (06:52, signed witness), 3 (06:53, natural witness), 4 (07:10, repair), 5 (07:40, no response; written after the w1 joints), DEVIATION-2 (07:07, before any joint).

## 0. Verdict
1. IMPOSSIBLE, proved: no function of the map gives the joint. True at second order in any smooth model (T1), exactly at any damage in a worst case (T2, factor G or more), and even if the map stored every output of every single-group model (T6).
2. Shown on Qwen3-0.6B at 1.0 b/w, raw splices: 16 assemblies with the same map to 0.1 % cost 1.77 to 6.71 nat; two assemblies whose single-group models are identical output for output cost 1.77 and 4.66.
3. Both messages, separated. Worst case and odd kinds of error: factor 1.5 to 3.8. Same container drawn again: 0.7 %. Neurons against products: 7 to 15 %. So a constant fitted per container is possible, and it cannot be deduced from the map or carried to another kind of error.
4. The missing piece is not mainly the cross terms c_ij of the brief. It is the response of compressed groups to inherited error: 3.3 S if errors are only carried, 1.24 S with the response. The level is a cancellation of two large factors the map does not see.
5. The cheapest single measurement that gives the joint is the assembly itself (T7, second order), one forward pass against about 28 for the map. The map is for choosing containers, not for the level.
6. final = Z0/(1.12 + 0.18 Z0) is a fit. Six forms are level within the scatter of repeated runs, the natural derivations give the wrong sign or a constant, and final is not a function of Z0 at all.


## 1. Statements and proofs
Setting. Groups 1..G in a residual stream, group i has weights W_i, its compressed error delta_i = W^_i - W_i. K(a) = KL(original || model with weights W_i + a_i delta_i), averaged on a fixed set of contexts.
THE MAP: s_i = K(1_i) for each i (one group at a time), also per context window, plus numbers that belong to the group alone (bits, rank, kept count, weight or output energy E_i). THE JOINT: K(1,...,1).
u_i = first-order displacement of the final logits per unit of a_i. <.,.> = Fisher product, E_x Cov_{p_x}. rho_ij = <u_i,u_j> / |u_i||u_j|.

**Identity (standard).** K(ta) = t^2 [ sum a_i^2 s_i + 2 sum_{i<j} a_i a_j c_ij ] + O(t^3), s_i = |u_i|^2/2, c_ij = <u_i,u_j>/2. The map is the diagonal.

**T1 (theorem, any smooth model).** Let K be C^3 near 0 and suppose two groups have s_i, s_j > 0 and c_ij != 0. For every small t there is t' = t + O(t^2) with K(-t' 1_j) = K(t 1_j) exactly; the error families (t delta_i, t delta_j) and (t delta_i, -t' delta_j)
have identical single-group KLs, and their joints differ by 4 c_ij t^2 + O(t^3), which is not 0. So no function of the s_i gives the joint.
Proof. a -> K(a 1_j) = s_j a^2 + O(a^3) is continuous, 0 at 0 and strictly monotone on each side of 0 near 0: intermediate value theorem gives t', and s_j t'^2 = s_j t^2 + O(t^3) gives t' = t + O(t^2). By the identity the joints are
t^2(s_i + s_j + 2c) + O(t^3) and t^2(s_i + s_j - 2c) + O(t^3). []
Remarks. (i) Energies agree to a relative O(t), and so do the per-window KLs (both even at second order), while the joints differ by a relative factor that does not go to 0. So adding E or the windows to the map does not help any rule that is continuous in relative terms.
(ii) c_ij = 0 for all pairs is the only escape, and it is a condition on what the map does not record. (iii) Living in different blocks gives no orthogonality: every group writes into the same stream and is transported to the same logits.

**T2 (theorem, exact at any damage, no expansion).** Let G groups write a_i w into the logits along one common direction w (affine readout). phi(t) = KL(p || p_t), p_t proportional to p exp(t w), equals log E_p e^{tw} - t E_p w, averaged over contexts: convex, phi(0) = 0, phi >= 0.
For any s reached on both sides take t+, t- > 0 with phi(t+) = phi(-t-) = s. Every group's single KL is s in both of these models:
  all groups at +t+: joint = phi(G t+) >= G s;       signs chosen greedily (add +t+ if the running sum is <= 0, else -t-): joint <= s.
Proof. Convexity and phi(0) = 0 give phi(G t) >= G phi(t). The greedy sum stays in [-t-, t+], where the convex phi is at most max(phi(-t-), phi(t+)) = s. []
So with one and the same map the joint can differ by a factor G or more, at every level of damage. Worst case, G = 56 here.

**T3 (theorem, sharp range in the quadratic regime).** For fixed s_1..s_G and vectors u_i in a space of dimension >= 2, the set of joints 1/2 |sum u_i|^2 is exactly the interval [ m^2, (sum sqrt s_i)^2 ], m = max(0, 2 max sqrt s_i - sum sqrt s_i).
Proof. Upper and lower ends: triangle inequality; equality for aligned vectors, and for a closed polygon (sides sqrt s_i close up iff the longest is at most the sum of the others). In between: configurations of dimension >= 2 are connected, the joint is continuous. []
The lower end is 0 only if no group dominates (the brief's [0, ...] needs that clause). If all cosines are in [r-, r+], the joint is in S + [r-, r+] ((sum sqrt s)^2 - S): each constraint on the cosines shrinks the interval in proportion; errors orthogonal in the Fisher metric give the joint = S;
independent isotropic errors give it up to 1/sqrt(dim). Nothing in "low rank" or "deleted neurons" bounds a cosine: these restrict delta_i in weight space, not its transported direction.

**T4 (theorem, typical signs).** Quadratic regime, eps_i independent fair signs. E K(eps) = S, exactly what the map says, and Var K(eps) = 4 sum_{i<j} c_ij^2. With equal s_i, sd/mean = sqrt(2 (G-1)/G) rms(rho) < sqrt(2) rms(rho).
Proof. K(eps) - S = 2 sum_{i<j} eps_i eps_j c_ij; the products eps_i eps_j are centred, of variance 1, pairwise uncorrelated. []
So: worst case of order G, typical case of order rms(rho), whatever G. The all-plus joint is not a typical draw: its shift is sum of ALL the c_ij, S (G-1) mean(rho), and it is this coherent mean that compression produces.

**T5 (theorem, floor of any map-only rule).** If two models share one map and have joints K1 < K2, r = K2/K1, every rule F(map) has max relative error >= (r-1)/(r+1), attained at 2 K1 K2/(K1+K2).
Proof. |y/K1 - 1| increases and |1 - y/K2| decreases for y in [K1,K2]; they cross at the harmonic mean. []

**T6 (theorem, recording more does not suffice).** Let the map store, for every group and every context of a finite set, the full output law of the single-group model. If later groups can take any values on a finite set of streams (an MLP wide enough can), the joint is still not determined, at any precision.
Proof. The single splice of group j evaluates g^_j only on the ORIGINAL streams y_j(x). In the joint it is evaluated at y_j(x) + d(x), d the inherited error. Whenever these points are outside the finite set {y_j(x)}, change g^_j there and nowhere on the set: every single-group law is unchanged, the joint moves to
any value the last such group can reach. [] At second order this full record WOULD determine the joint (it contains the u_i): what is missing there is the response of the compressed group to inherited error, order 3 and up, not small at 1.0 b/w (theory4a section 2: a factor 2 to 5).

**T7 (theorem, cheapest measurement).** Quadratic regime, C positive definite with known diagonal. Let measurements K(a^1),...,K(a^m) (adaptive or not) determine K(1,..,1) for every such C. Then the off-diagonal part of 11' is in the span of the off-diagonal parts of the a^k a^k'. For m = 1 and G >= 3: a^1 = c (1,...,1).
Proof. Otherwise some symmetric Delta with zero diagonal has a^k' Delta a^k = 0 for all k and 1' Delta 1 != 0; C and C + e Delta (small e) keep all answers, hence the adaptive choices, and have different joints. For m = 1, a_i a_j = const != 0 for all i != j; with three indices all a_i are equal. []
Consequence: ONE measurement is enough and it must be the assembly itself, up to a common amplitude. Its price is one forward pass with every splice in place; a map costs about (G+1)/2 = 28 passes per candidate container (tails only). No subset of groups does it alone, and proper subsets need more passes than the assembly:
with the groups cut in three parts, K(12)+K(13)+K(23)-K(1)-K(2)-K(3) is exact, six passes. Random signs measure S again (T4), not the missing term.

**T8 (theorem, "a fixed share is removed" says nothing).** Let F be real analytic, F(0) = 0, 0 < rho = F'(0) < 1, increasing, F(Z) < Z on (0, M]. There is one and only one h, analytic at 0, h'(0) = 1, with h(F(Z)) = rho h(Z): in the coordinate h the stage removes exactly the share 1 - rho.
Proof. Koenigs' linearisation, h = lim rho^-n F^n near 0, extended to (0,M] by h(Z) = rho^-n h(F^n(Z)), possible since F^n(Z) -> 0. []
For Z/(a + bZ): rho = 1/a, h = Z/(1 + beta Z), beta = b/(a-1). So the assumption produces the form Z/(a+bZ), and just as well every other form in the table below. It explains nothing until h is measured apart.

**T9 (theorem, sign of the L/N reading).** If the stage leaves shares a_L of L and a_N of N, final/Z = a_N + (a_L - a_N) L/Z. If a_L > a_N (measured at 1.0 b/w: .86, .74) and L/Z grows with Z (measured: after the stage .05, .11, .19, .26, .35 from 2.0 to 0.5 b/w), the ratio must RISE with Z. It falls (.868 to .682).
So constant shares of L and N cannot give the second formula: they give the wrong sign. []

## 2. Witness 1, signed errors at one map (w1.py, w1.log, w1_joint.npz, an1.py; measured; Qwen3-0.6B, 1.0 b/w, untrained splices, one coder seed, 1,020 positions a set)
The weight-space flip of the brief is not defined: v and o are stored in another basis (|v| = 96,620 at block 9), W_fp - (W_hat - W_fp) is a destroyed model (sum of singles 646 nat, w1_void_weightflip.log). Flip taken on the OUTPUT error of the group (DEVIATION-2.md).
Matching: every single KL within 0.1 % on A (S 1.4263 to 1.4265 in all 16 arms); on B, not used for matching, S within -2.9 to +2.5 % of the reference's, single groups 0.66 to 1.31.
| signs, same map | joint A | joint B | second-order prediction |
|---|---|---|---|
| all + (what compression makes) | 1.772 | 1.792 | 1.385 |
| 12 random draws: mean, range | 3.517, 2.459 to 6.077 | 3.390, 2.419 to 5.571 | 0.99, 0.90 to 1.09 |
| all - | 6.705 | 6.283 | 1.385 |
| quadratic maximum, minimum | 5.992, 3.532 | 5.679, 3.494 | 1.569, 0.759 |
Joint at one map: factor 3.8 on A, 3.5 on B. sd/mean of random draws 0.31 and 0.29. By T5 no map-only rule has relative error under 58 % on A over this family, 56 % on B.
The cross terms do not explain it: order 2 predicts sd/mean 0.046 (T4, rms cosine 0.034, mean cosine 0.011) and Spearman(order 2, joint) is -0.10. The compression corner is the LOWEST of the 16.
| line | asked | measured | |
|---|---|---|---|
| M | 2 % a group on A, 1 % on S, 5 % on S_B | 0.1 %, 0.01 %, 2.9 % | HELD |
| W1 | sd/mean 0.03 to 0.15 | 0.314 | REFUTED, above |
| W2 | mean random / ref 0.70 to 1.05 | 1.99 | REFUTED, above |
| W3 | max/min on B at least 1.4 | 1.63 | HELD, but for a reason that is not the quadratic form |
| W4 | Spearman at least 0.7, refuted under 0.4 | -0.10 | REFUTED |

### 2b. Same signs, no response (w4.py, w4.log, an4.py; measured, same sets)
Each group adds its error as it was on the ORIGINAL stream, whatever stream it receives. Every single-group model is then identical to w1's, output for output on every context, not only in KL: this is T6 on a real model.
| | joint A, B with response (w1) | joint A, B without (w4) |
|---|---|---|
| all + | 1.772, 1.792 | 4.658, 4.628 |
| all - | 6.705, 6.283 | 0.876, 0.906 |
| 12 random: mean, sd/mean on A | 3.517, 0.314 | 2.094, 0.116 |
F1 (ratio at least 1.5): 2.63 on A, 2.58 on B, HELD. F2 (scatter at most half): 0.37 on A HELD; 0.52 on B, a hair over. F3 (Spearman with order 2 rises): -0.10 to 0.27, HELD, weak.
So even a map that stored the whole output law of every single-group model could not give the joint better than 45 % (T5 with r = 2.63).
What it says of the level: the errors compression makes, if the network did nothing but carry them, would cost 3.3 S; the compressed groups answer inherited error less than the original ones do, and this brings it to 1.24 S. Two factors, about 3.3 and 0.38, cancel to a number near 1, on this model.
The single-group map sees neither. (theory4a found the same two numbers, 5.46 and 2.05 nat, on other windows.) A reversed group answers inherited error MORE than the original: that is why every random draw costs more than the true assembly.

### 2c. Natural errors at one map (w2.py, w2.log, w5.log; measured, same sets; attention identical in all arms, MLP error of another kind scaled group by group)
| MLP error | singles on A | S_A, S_B | joint A, B | over ref A, B |
|---|---|---|---|---|
| neurons, coded (ref) | | 1.4263, 1.4159 | 1.772, 1.792 | 1 |
| neurons, coded, another calibration draw | 0.998 to 1.001 | 1.4262, 1.3996 | 1.782, 1.780 | 1.006, 0.993 |
| products, coded | 0.993 to 1.000 | 1.4257, 1.4719 | 2.040, 1.910 | 1.151, 1.066 |
| random half of the neurons deleted | 0.991 to 1.005 (one group re-matched) | 1.4257, 1.3966 | 2.484, 2.469 | 1.402, 1.378 |
| Gaussian weight noise | 0.999 to 1.000 | 1.4263, 1.3830 | 2.686, 2.610 | 1.516, 1.456 |
| line | asked | measured | |
|---|---|---|---|
| M2 | 2 % a group | held for neu2, prod, gaus; rdel had one group at 1.34, re-matched in w5.py | HELD after repair |
| W5 | prod over ref 0.75 to 0.95 | 1.15, 1.07 | REFUTED, and the other way |
| W6 | neu2 over ref 0.93 to 1.07 | 1.006, 0.993 | HELD |
| W7 | max/min on B at least 1.10 | 1.46 | HELD |
| W8 | noise costs less than ref | 1.52, 1.46 | REFUTED, the other way |
So: another draw of the SAME container, 0.7 %; the other container, 7 to 15 %; other kinds of error, up to 50 % (floor of T5 for a rule that must serve them all: 19 to 21 %; for the two containers: 3 to 7 %).
This is why a fitted constant per container works and cannot be carried over: the map does not say which kind of error it was made of. On raw splices the products are MORE super-additive than the neurons, the reverse of the recipe's 0.80 against 0.94:
the smaller constant of the products is therefore made by the closed-form repair, not by the assembly (inference from W5 and FINDINGS 137, not measured on one bench).

### 2d. After repair (w3.py, w3.log; measured; `down` columns of the kept neurons re-solved in closed form on the compressed stream, no coder)
| signs, same map before repair | before A, B | after A, B |
|---|---|---|
| ref | 1.772, 1.792 | 1.215, 1.147 |
| quadratic max | 5.992, 5.679 | 2.214, 1.639 |
| quadratic min | 3.532, 3.494 | 1.444, 1.357 |
W9 (max over min at least 1.25 on B; refuted under 1.10): 1.21 on B, 1.53 on A: MISSED, not refuted. W10 HELD. Over the three arms the spread falls from 3.2 to 1.43 on B: repair removes most of it, not all. A map-only rule for the repaired level still has a floor of 18 % on this family (T5).

### 2e. What a rule must know, in numbers
- Quadratic range at the measured map (T3, reads.py, computed): 0 to 64 nat for S = 1.43. A joint of 1.3 S needs a weighted mean cosine of 0.0068 between transported errors, and 5 % on the level needs that cosine to about 0.0011. No structural argument fixes a cosine to one part in a thousand:
  this is why 0.94 is not derivable at second order, before the response is even counted.
- Cost, measured on the same machine: one sweep of 56 single splices 235 s, one assembly about 6 s (set A, w1.log).
- Extra measurements that do NOT help: random-sign assemblies (at order 2 their mean is S again, T4; in fact they cost 2.0 times the true joint because reversed groups amplify). Half assemblies: same price as the assembly, and noisy.
- For Z0 the assembly must include the closed forms. That is the zero-step run itself. This is the end of the level law as a prediction; it stays as a per-container calibration (one assembled model fixes the constant).
- Are our misses at the floor? The 13.5 % on products comes from using another container's constant: the theorem allows it and W5 shows 7 to 15 % on raw splices. The 7 % on Pleias is NOT explained by a redraw (0.7 %): it is a difference between models, and these measurements, made on one model, give no floor for it.

## 3. The second formula, final = Z0 / (1.12 + 0.18 Z0) (collect.py, pairs.csv, forms.py, forms.log, pure.py, pure.log; computed from logs on disk)
24 pairs: 15 from Qwen3-0.6B arms of the current recipes, 1 from the 1.7B, 2 Pleias, 4 SmolLM2 and 2 Llama (card runs, from FINDINGS 111 and 121), all 512 global steps.
Older containers (B4, G512, MB4, MG, LS...) and other step counts are in pairs.csv and are not used in the fits. Percent, log error:
| form | rms on the 5 CR points (fitted) | rms on the other 19, CR constants | rms fitted on all 24 | rms leaving one group of runs out | F at Z 0.3, 4 |
|---|---|---|---|---|---|
| Z/(a+bZ) | 0.9 | 3.4 (worst +7.2) | 2.7 | 3.6 | .249, 2.25 |
| a Z^g (g = .878) | 1.3 | 2.6 | 2.3 | 2.4 | .262, 2.55 |
| Z(a - b ln Z) (.755, .094) | 1.0 | 2.6 | 2.3 | 2.4 | .260, 2.50 |
| Z(a + b e^-Z) (.65, .29) | 0.7 | 2.5 | 2.2 | 2.3 | .260, 2.62 |
| a ln(1+bZ) | 0.8 | 3.2 | 2.7 | 3.4 | .250, 2.28 |
| A(1-e^-kZ) | 1.1 | 3.5 | 2.8 | 3.8 | .247, 2.22 |
| Z(a - bZ) | 1.6 | 4.0 | 3.0 | 4.2 | .244, 2.12 |
| a + bZ | 3.3 | 3.1 | 3.0 | 5.5 | .266, 2.78 |
| Z/(1+bZ), one constant | 5.0 | 4.7 | 4.7 | 5.2 | .278, 1.93 |
| aZ, one constant | 8.5 | 6.6 | 5.7 | 5.9 | .221, 2.94 |
Floor: runs with the same Z0 within 2 % (7 pairs) end up to 8.3 % apart; that is a pure error of 3.2 % (sd), as large as the residual of every two-parameter form. THE FORM IS NOT IDENTIFIED: six forms are level, and the quoted one is not the best on the 19 points it was not fitted on.
What survives: final/Z0 falls as Z0 grows (constant ratio: 5.7 % against 2.3 %), exponent 0.88. What the first formula misses: SmolLM2 at 0.5 b/w -7.4 %, Llama +6.7 and -4.2 %.
final is not a function of Z0: Llama starts at 1.391 and 1.584 and ends at 1.060 and 1.057 (measured, FINDINGS 121). Two starts, one end, as a projection says (theory4a R9).
Derivations tried:
1. L and N with constant shares: wrong sign (T9). Now with both sides measured at 0.5 b/w (split05.log, 0.6B, CRK_b0.5_s0 and CR_b0.5_s0_g512): before KL 2.147 = L 0.689 + N 1.458, after 1.481 = L 0.520 + N 0.962. L keeps .755, N keeps .660.
   At 1.0 b/w (1.7B): .86 and .74; L/KL is .17 at 1.0 and .32 at 0.5. The mix moves towards the part that is kept MORE, and the ratio still falls, because BOTH shares fall. The form has to come from that, and nothing here derives it.
2. A fixed share of a hidden energy (T8): produces every form, so nothing. With the only energy measured apart, the squared amplitude of the assembled error (theory/tscan.log), the predicted ratio is flat, .88, .89, .88, where .81, .76, .68 is measured. REFUTED for that coordinate. (beta needed 1.5 per nat, the scan gives about 0.13.)
3. Riccati descent dF/dt = -k F^2: gives Z/(1+bZ), a = 1. Fails: 4.7 %.
4. Fixed budget of movement, or a fixed span under a quadratic loss (R9): the ratio rises with Z or is constant. Wrong sign.
Hence: a fit. Wording for the paper: "512 steps leave about three quarters of the excess at 1 nat, and a smaller share when the damage is larger (exponent 0.88, 24 runs, scatter 2.3 %, replicate scatter 3.2 %)".
Where the forms can be told apart (over 10 % apart): Z0 under 0.15 or over 3.5 nat. No planned run is there.
P5 (frozen 0.72 or more for L before; refuted under 0.68): measured 0.689. MISSED, not refuted. The stage lowers N more than L at 0.5 b/w too, by 1.4 to one (34 % against 24 %), not two to one; and my guess that the order would reverse is wrong.

## 4. Pleias-350m, lines frozen at 06:50, before the runs existed (score.py)
| b/w | Z0 measured | final measured | ratio | P1 (5 %) | Z/(1.12+.18Z) | constant .72, .75 | spread of the six forms (P4) |
|---|---|---|---|---|---|---|---|
| 0.75 | 1.5719 | 1.0981 | 0.699 | 1.1200, -1.9 %, HELD | 1.1204, -2.0 % | -3.0, -6.9 % | 0.8 %, HELD |
| 1.5 | 0.6705 | 0.5134 | 0.766 | 0.5314, -3.4 %, HELD | 0.5404, -5.0 % (inside its 6 %) | +6.4, +2.1 % | 2.6 %, HELD |
P2 (ratio at 1.5 b/w in 0.76 to 0.82): 0.766, HELD, at the edge. P3 (0.699 < 0.728 < 0.766): HELD. The fall of the ratio with Z0 is therefore seen on a second model, with a smaller slope than on the 0.6B (0.70 to 0.77 for Z0 1.57 to 0.67).
Against the trivial rival: at 1.5 b/w the constant 0.75 is CLOSER (+2.1 %) than both formulas; over the three Pleias neuron points the constant 0.73 fitted afterwards would do about as well (4.6 % at worst). Both formulas read too high on Pleias at all three rates.

## 5. Limits
One model, one rate, one coder seed for the witnesses; 8 windows of 1,024 tokens, positions one in four, first position restored; raw splices except 2d. Attention errors are the same in all arms of 2c. The reversed errors are networks (two copies in parallel), not containers one would ship.
T1, T3, T4, T7 are statements at second order, and 2 shows that the raw assembly at 1.0 b/w is far from second order; T2, T5, T6, T8, T9 are not. The natural arms rescale the error (amplitudes 0.6 to 1.2), which also rescales the response.
