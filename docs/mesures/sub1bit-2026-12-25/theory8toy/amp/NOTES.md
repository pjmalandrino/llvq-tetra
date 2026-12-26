# Why does a moved error compound on real models and not in the toy? (theory8toy/amp, 2026-12-26)
Labels: theorem / computed (toy) / computed from theory6's saved files (real models, no model run). CPU, $0. Hashes in PREDICT.sha256 (DEVIATION-A2.md appears twice: a wrong clock time was corrected in it, text otherwise unchanged).

## 0. Verdict
1. Compounding. The PAIR confident positions x depth switches it on, weakly: 1.31 to 1.34 (12 and 24 blocks, two seeds at 12) against .87 to 1.14 for every well-trained soft net. Real: 1.84 to 2.50. So the toy has one half of the mechanism.
2. The mechanism is at the READOUT, not in the blocks. On the real models the errors' energies add (.98 to 1.29) and the price per unit of energy doubles (1.86 to 1.94). No per-block gain sets the factor.
3. The two halves on real models: softmax excess (x 1.44 to 1.65), which confident positions switch on in the toy (chi 1.58 to 1.63 against 1.50 to 1.73 real); and forgetting adding in amplitude (x 1.21 to 1.52), which no toy here has at the real size.
4. On the nine saved real readings, Z = exp(Q^) - 1 with Q^ from the singles and nothing fitted: within 15 %. Post hoc; frozen for unseen models. It fails on errors that keep their place once Q^ is above .7.
5. Container order. My first report was wrong to say the toy has it backwards: its low-rank singles lacked the closed-form refit the real map gives to both containers. With the refit in both, low rank ends UNDER deletion after repair in 14 of 15 pre-norm nets (ratio .76 to .98, one at 1.06; real .79 and .85), and ABOVE it in 4 of 4 nets without pre-norm. Ingredient: the pre-norm.


## 1. The protocol, like for like
theory6/split.py: e_k = compressed minus original output of group k on the ORIGINAL stream. Moved = rolled along the positions of the same sequence by one random shift (100 to T-100), one random sign a position. Single: e_k added, the original network after it. Joint: every e_k added in one pass, each rescaled at each position by |damaged stream| / |clean stream|.
First position restored after every group. Factor = joint KL / sum of single KLs: 1.84 (0.6B), 2.50 (SmolLM2), 1.87 (1.7B), at sums .62, .79, .51 nat over 56 to 64 groups. My first toyV rolled across sequences, without signs and without the rescaling: not the same measurement. Here the toy uses theory6's, and equalises the groups (every single costs sum / groups).

## 2. Where the real factor is made (realsplit.py, from theory6's split_*.npy and joint_*.npz)
| moved errors, all groups | factor | final-state error energy, joint / sum | KL per unit of energy, joint / singles |
|---|---|---|---|
| Qwen3-0.6B | 1.84 | .99 | 1.86 |
| SmolLM2-360M | 2.50 | 1.29 | 1.94 |
| Qwen3-1.7B | 1.87 | .98 | 1.91 |
The blocks transport independent errors ADDITIVELY on both Qwen (and within 29 % on SmolLM2). The doubling is the price of energy at the readout. By kind: MLP alone 1.34, 1.61, 1.39; attention alone 1.29, 1.33, 1.29: the price grows with the total energy, not with the kind.
True errors: energies add to .62 to .78 only (damping), the price rises 2.01, 1.53, 2.01.

## 3. What sets it: the readout is convex where the prediction is confident
**Theorem A (heat flow).** z the clean logits of one context, xi Gaussian, mean 0, covariance S, independent of z; q_t = softmax(z + sqrt(t) xi). Then K(t) = E KL(p || q_t) satisfies K(0) = 0 and K'(t) = 1/2 E tr[S (diag q_t - q_t q_t')].
Proof. E of the mean term sum_v p_v xi_v is 0, so K(t) = E log Z(z + sqrt(t) xi) - log Z(z). The Hessian of log Z is diag q - q q'; for a Gaussian of covariance tS, d/dt E f = 1/2 E tr[S Hess f]. []
**Corollary.** Let G independent errors add in energy (transport additive). Then factor = [K(Gt)/(Gt)] / [K(t)/t]: a ratio of mean prices along the noise path. For isotropic S the price is 1/2 E[1 - sum q^2] <= 1/2, so
        factor <= 1 / E_x[1 - sum p_x(v)^2]     as the singles become small,
the inverse of the mean impurity of the intact predictions. Soft predictions (impurity .9) allow 1.1 at most: a soft toy CANNOT compound, at any depth. A point mass has impurity 0: its price starts at 0 and can only rise. []
So the factor is an average over contexts of a quantity that is above 1 for confident contexts and at or under 1 for soft ones.
**Theorem B (confident limit).** One context, the winner holds 1 - eps, the rivals eps in all; Gaussian logit errors, variance s^2 for each rival relative to the winner. Then K = E KL <= eps (e^x - 1) with x = s^2/2, with equality to first order in eps, while the quadratic cost is Q = eps x + O(eps^2). So the softmax excess is chi = K/Q -> (e^x - 1)/x.
Proof. KL = log(1 - eps + sum_v p_v e^{D_v}) - sum_v p_v D_v, D_v the error of rival v relative to the winner, mean 0. log(1+y) <= y, and E e^{D_v} = e^{x}; the gap is second order in eps. Q = E Var_p(D)/2 = eps s^2/2 + O(eps^2). []
chi = 1 for small errors, 1.5 at s = 1.23 nat of noise on a rival's logit, 1.72 at x = 1: a cost that grows exponentially with the noise. A soft context has no such regime (Theorem A).

## 4. What the real joint is made of (realsplit2.py, explaw.py; theory6's files; found post hoc)
Per single group: Q_i the quadratic cost, lam_i its regression coefficient towards the unigram. Moved errors, all groups:
| | sum Q_i | joint Q | of which forgetting (V/2) lam^2 | rest, joint over sum | lam joint over sum | chi joint (singles) |
|---|---|---|---|---|---|---|
| 0.6B | .600 | .764 | .229 | .90 | 1.24 | 1.50 (1.04) |
| SmolLM2 | .751 | 1.143 | .408 | .99 | 1.18 | 1.73 (1.05) |
| 1.7B | .495 | .600 | .157 | .90 | 1.29 | 1.57 (1.02) |
Two causes, both at the readout: (1) the parts across the unigram direction add in energy, but every group pushes the SAME way towards the unigram, so those amplitudes add and their cost is squared: 1.21 to 1.52. (2) softmax excess: 1.44 to 1.65.
So Q^ = sum(Q_i - V lam_i^2/2) + (V/2)(sum lam_i)^2 rebuilds the joint's Q from the singles: within 14 % on 9 of 9 rows (three models; all, MLP, attention). And with NO fitted number **Z = exp(Q^) - 1** gives the joint KL within 15 % on 9 of 9, from .19 to 1.98 nat; S alone misses by 15 to 60 % (always low).
Status: numerical observation, post hoc, incoherent errors only. Theorem B gives the exponential shape with x = Q/eps; that Q itself can stand in the exponent for a whole text is NOT derived. For errors that keep their place (sign flipped in place) the same formula is right within 8 % when Q^ is under .45 and 17 to 87 % too high above .7.

## 5. The ingredient table (computed; table.py over *.amp2.log; 6 blocks and width 64 unless said)
| net | V | pmax>.9 | factor .6 | factor 1.2 | energy .6 | chi joint .6 | forgetting share | exp(Q^)-1 over Z | in place | kappa rep N / R at S/C .25 | R/N |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 2.16 | 0.01 | 0.92 | 0.83 | 0.91 | 1.07 | 0.08 | 1.61 | 2.10 | 1.07 / 0.96 | 0.90 |
| base_s1 | 2.17 | 0.01 | 0.96 | 0.91 | 0.89 | 1.10 | 0.11 | 1.63 | 2.12 | 1.03 / 0.96 | 0.93 |
| tied | 2.10 | 0.00 | 0.96 | 0.90 | 0.94 | 1.07 | 0.10 | 1.58 | 1.99 | 0.97 / 0.82 | 0.85 |
| sup | 1.78 | 0.00 | 0.97 | 0.85 | 0.91 | 1.03 | 0.18 | 1.78 | 2.10 | 1.12 / 0.97 | 0.87 |
| lag | 2.07 | 0.00 | 1.14 | 1.13 | 0.86 | 1.18 | 0.25 | 1.67 | 1.79 | 1.10 / 0.84 | 0.76 |
| rich | 2.54 | 0.06 | 1.07 | 1.07 | 0.94 | 1.17 | 0.09 | 1.40 | 2.32 | 1.07 / 0.99 | 0.93 |
| copy | 3.06 | 0.14 | 1.10 | 1.10 | 0.87 | 1.27 | 0.14 | 1.45 | 2.37 | 1.16 / 1.03 | 0.89 |
| base400 | 1.49 | 0.00 | 1.26 | 1.11 | 0.89 | 1.03 | 0.39 | 2.04 | 1.88 | 1.00 / 0.94 | 0.94 |
| copy300 | 1.12 | 0.00 | 1.32 | 1.02 | 0.83 | 0.88 | 0.39 | 2.32 | 1.69 | 0.89 / 0.81 | 0.91 |
| d12 | 2.06 | 0.00 | 0.90 | 0.82 | 0.86 | 1.08 | 0.14 | 1.83 | 2.64 | 1.09 / 1.07 | 0.98 |
| d24 | 1.80 | 0.00 | 1.02 | 0.96 | 0.86 | 1.09 | 0.27 | 2.01 | 3.47 | 1.01 / 1.07 | 1.06 |
| sharp | 1.53 | 0.37 | 1.17 | 1.14 | 0.91 | 1.48 | 0.07 | 1.18 | 3.57 | 1.22 / 1.03 | 0.84 |
| sharp12 | 1.53 | 0.38 | 1.34 | 1.34 | 0.93 | 1.63 | 0.09 | 1.11 | 4.95 | 1.42 / 1.20 | 0.85 |
| sharp12_s1 | 1.54 | 0.38 | 1.31 | 1.33 | 0.93 | 1.59 | 0.09 | 1.15 | 5.17 | 1.42 / 1.13 | 0.80 |
| sharp24 | 1.58 | 0.37 | 1.33 | 1.35 | 0.95 | 1.58 | 0.12 | 1.18 | 6.39 |  | |
| combo | 2.36 | 0.19 | 1.23 | 1.30 | 0.98 | 1.32 | 0.06 | 1.17 | 5.24 | 1.30 / 1.10 | 0.85 |
| post | 2.16 | 0.01 | 0.94 | 0.86 | 0.91 | 1.06 | 0.07 | 1.57 | 2.20 | 1.59 / 1.72 | 1.08 |
| post_s1 | 2.15 | 0.01 | 0.91 | 0.84 | 0.90 | 1.06 | 0.07 | 1.62 | 2.12 | 1.55 / 1.67 | 1.08 |
| nonorm | 1.82 | 0.00 | 0.99 | 0.91 | 0.84 | 1.09 | 0.15 | 1.66 | 2.07 | 2.11 / 3.02 | 1.43 |
| nonorm_s1 | 1.95 | 0.00 | 0.87 | 0.78 | 0.80 | 1.07 | 0.09 | 1.78 | 1.70 | 1.42 / 2.23 | 1.57 |

Names: soft source unless said. sup: source rank 128, width 32. lag: needs the token 8 back. copy: repeated segments. rich: vocabulary 1,024, stronger context, width 96. sharp: two fifths of the previous tokens decide sharply. combo: rich and sharp, 12 blocks. base400, copy300: under-trained. _s1: second seed. d12, sharp12: 12 blocks; d24, sharp24: 24.
"in place" is the same clean-stream errors not moved, .6 nat in all: 1.7 to 6.4 (theory7a reads 3.1 and 3.3 for true sources in the original network): it grows with depth and confidence.
- Real at .5 to .8 nat: V 4.5 to 4.8, factor 1.84 to 2.50, chi joint 1.50 to 1.73, forgetting share of Q .26 to .36, exp(Q^)-1 over Z .85 to .96.
- copy300 (1.32) is outside the domain: .6 nat is more than all it knows (C = .57). base400 (1.26): the same, C = .84. Under-training gives the forgetting half (share .39) without the softmax half.
- The smallest toy above 1.3 inside its domain: 12 blocks, width 64, vocabulary 256, sharp source (3 to 4 min of training). 24 blocks add nothing (1.33).
- Without theory6's rescaling by the damaged norm the factor of the sharp nets is 1.11, not 1.3: part of the protocol's factor is the injected error growing with the stream. Real value without it: not measured here.
- What the toys still lack: V of 4.5 (they reach 1.1 to 3.1) and lam that add above 1 (toy joint/sum .84 to .98, real 1.18 to 1.29). The exponential law overshoots by 11 to 18 % on sharp nets and by 40 to 130 % on soft ones: it needs confident positions, as Theorems A and B say.

## 6. The container order
kappa after repair at S/C = .25 (real 1.0 b/w: S/C about .25 on the 0.6B). Raw joints with pre-norm show no stable order (R/N from .82 to 1.12, mean .96; the real 0.6B reads 1.102 for neurons and 1.151 for products, theory7a). The sequential refit on the compressed stream lowers R/N in 14 of 15 pre-norm nets (mean .96 to .90): it gives back more to low rank. So the repair makes about half of the toy's gap; in some nets (lag, combo, sharp12) the raw joint already has most of it.
Reading, not proof: with a pre-norm the repair lowers the loss of low rank, and without it the inherited error is amplified and the refit chases it (kappa 1.4 to 3.0). The LEVEL is not reproduced: toys read 1.0 to 1.4 for deletion against .94 to 1.0 real.

## 7. Lines, held and refuted
| line | verdict |
|---|---|
| A1 soft nets under 1.3 (a, b, c1, d, f) | HELD |
| A1 copy above 1.3; sharp above 1.3 | REFUTED (1.10, 1.17) |
| A1 e, copy at 300 steps under 1.3 | REFUTED by the letter (1.32, outside the domain) |
| H1 energy ratio .8 to 1.3, excess in the price | HELD, all nets at .6 (base400, copy300 leave it at 1.2 nat) |
| H2 noise on the intact final state predicts the price within 15 % | REFUTED where it matters (sharp .99 for 1.28, copy 1.02 for 1.26) |
| B1 rebuilt Q within 15 % on toys | REFUTED (11 to 31 % high) |
| B2 rich above 1.3 | REFUTED (1.07; V only 2.54) |
| B3 sharp grows from .6 to 1.2 | REFUTED (1.17, 1.14) |
| B4 replaced before use (DEVIATION-A2.md) | void |
| D1, G2 d12, d24 under 1.1 | HELD (.90, 1.02) |
| D2 sharp12 above sharp, under 1.3 | first half held, second REFUTED (1.34) |
| D3 combo the largest, above 1.3 | REFUTED (1.23, 1.30) |
| E1, E2, E3 second seeds | HELD, 3 of 3 |
| E4 the other pre-norm nets R under N | REFUTED on d24 (1.06); held on sharp12, combo, d12 (.98) |
| E5 kappa 1.3 as the border | REFUTED (sharp12 reads 1.42 with pre-norm) |
| G1 sharp24 in 1.4 to 2.0 | REFUTED (1.33); its order step was stopped for time |

## 8. Predictions
PREDICT-real.md, sha256 6f16320f..., six lines. The main one: the unfitted law on an unseen model.

## 9. Limits and next rung
One seed for most nets; one draw of the container levels; thresholds in S/C chosen by me. The real decomposition uses three models and theory6's 1,024 positions. V in it is theory5's, on other positions of the same text.
The missing half (forgetting that adds, V near 4.5) needs a source with far more context information than a 256 to 1,024 word toy: the next rung is SmolLM2-135M, with theory6/split.py unchanged (not downloaded, not run).
