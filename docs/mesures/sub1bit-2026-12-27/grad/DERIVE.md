# DERIVE: the first-order response of a residual error to the inherited error
Verdict: the proposal's algebra is right, with three corrections. (1) The norm removes the part of d along h, so "a smaller stream makes a smaller error" is false at first order: what counts is WHICH directions shrink. (2) White weight error does not give an isotropic S: the norm's gains make it anisotropic, so plain rounding already has a gradient. (3) A gradient alone does not give the sign: for unbiased upstream errors the mean slope is SECOND order in the weight error, the same order as t, so it competes with the quadratic term and can be hidden at full size.
Written Sun Dec 27 08:34:17 CET 2026, before any number of meas.py or mirror.py was read (section 5 says what was added after). Labels: DERIVED unless said otherwise.

## 1. One token, one group
eps = r u, |u| = 1. J = u grad(r)' + r J_u, and u' J_u = 0. So J' eps = r grad r and g = J' eps / |eps|^2 = grad ln r. Correct.
- |eps(h + s d)|^2 / |eps(h)|^2 = 1 + 2 s g.d + O(s^2).
- |J d|^2 / r^2 = (g.d)^2 + |J_u d|^2. The rotation moves at first order; it is its COSINE that starts at second order.

**The norm.** The group reads y = gamma * h / sqrt(m + e), m = |h|^2 / D, e the norm's epsilon. Under h -> a h, d ln|y| / d ln a = e / (m + e). So g.h = [e / (m + e)] * (d ln r / d ln|y|). Here e = 1e-6; the factor is measured in section 5. In practice g.h = 0, token by token. Attention too: every token passes its own norm before tokens meet, so invariance holds for each token's stream apart.

**The naive story is dead.** For the total error seen through one matrix, |eps|^2 = |dW y|^2 = D h'S h / h'h with S = Gamma dW'dW Gamma, and
    g = S h / (h'S h) - h / (h'h)      (the minus sign was lost in the message).
Write a_h = -(h.d)/|h|^2 (share of the stream's length lost) and a_S = -(h'S d)/(h'S h) (share lost in the metric S). Then
    **g.d = a_h - a_S.**
Contraction does not need a smaller stream. It needs the damage to take relatively MORE from the directions the coded group's error reads than from the stream as a whole. If d = -a h, nothing happens whatever a. A uniform loss is invisible; only a selective loss acts.

## 2. Two streams: odd and even
Per group, K sums over tokens, each weighted 1/|h|^2. Let a = <eps, J d>/K = the energy-weighted mean of g.d over tokens, b = |J d|^2/K, q = <eps, H[d,d]>/K.
    c  = 1 + s a + s^2 q/2 + O(s^3)
    r2 = 1 + 2 s a + s^2 (b + q) + O(s^3)
    rho = 1 - (s^2/2)(b - a^2) + O(s^3)
    1 + r2 - 2c = s^2 b + O(s^3)
- Odd at leading order: a, in c once and in r2 twice. Hence odd(c) = odd(r2)/2.
- Even at leading order: 1 - rho and the interaction energy. They need no direction-dependent metric.
- b - a^2 = E_w[|J_u d|^2] + Var_w(g.d). So the aggregate rotation is NOT purely tangential: unequal contraction between tokens also lowers rho. A group whose tokens never rotate but shrink unevenly has rho < 1.
- The odd part of rho starts at s^3.

**Attention.** eps_i depends on every token j <= i. The gradient at token j is G_j = sum_(i >= j) J_ij' eps_i / |h_i|^2, so a = sum_j G_j.d_j / K. A token's part in a is its part in OTHER tokens' errors. G_j.h_j = 0 still, but the closed formula with S holds only for the q, k, v readings, not after the softmax and the mixing.

## 3. S for the two coders
**Rounding.** Error entries nearly white with a variance per row and per group of 128 inputs: E S = const * Gamma P Gamma, P the diagonal of the group variances. So |eps|^2 ~ |Gamma h|^2/|h|^2, the energy of the normalised input. S is isotropic only if the gains are flat. **The gradient is then a property of the clean network, the coder enters by a scale.** Prediction: a random error of the same size has the same slope.
**GPTQ.** It is sequential (Babai) rounding: e = v R^-1 with H = R' Diag R, v uniform. So S = Gamma R^-1 Diag(step^2) R^-T Gamma, small along the large eigenvectors of H, large off the data. In the eigenbasis, S_i ~ 1/lambda_i and h_i^2 ~ lambda_i: every direction carries about the same share of h'S h.

| d | first order, mean | second order (scale 1) |
|---|---|---|
| isotropic, or any d drawn independently with mean zero | 0 | + t/(1+t) * (Sbar/S_h - 1), Sbar = tr S / D, S_h = h'S h / h'h |
| another token's d | <G> . mean(d): only the part of d common to all tokens survives; its sign is not fixed | same form, with d's covariance in place of the identity |
| the true d | a_h - a_S, sign set by selectivity | as another token's |

- Rounding: Sbar/S_h near 1 to 2. GPTQ: Sbar/S_h large because h sits where S is small. With t about .23, +.83 at scale 1 needs Sbar/S_h about 4.
- So a large even term under an isotropic d is GPTQ's price for being tuned to the clean stream. It says nothing about contraction.
- GPTQ attention: a_S gives every eigen-direction the same weight, a_h is ruled by the few large ones. This does NOT by itself predict the reversed sign: weak directions are more easily lost, which pushes toward contraction. I have no derivation of the exception; the 2 x 2 cross of errors and displacements measures whether it belongs to S or to d.

## 4. Where a sign can come from: the parity argument
Fix group k's own error. a is LINEAR in d. Let upstream weight errors be independent of dW_k and symmetric. Then E a = <G, E d>/K and E d has even orders only. Write d_e = (d(+dW) + d(-dW))/2 and d_o = (d(+dW) - d(-dW))/2.
- d_o is first order in dW, carries almost all of |d|^2, and gives a slope of random sign, mean zero.
- d_e is second order, a small part of |d|^2, and carries the whole mean slope. If a is negative on 27 groups of 27, it comes from d_e.
- Therefore a = -A * t with A free of the amplitude, and r2 - 1 = t (-2 A s + B s^2): **both terms have the same order in the weight error.** Contraction at small s does not imply contraction at s = 1, at ANY bit rate. The minimum is at s = A/B. The robust claim is on the slope, not on r2 < 1.
- A coder with a mean part (deletion, centroid coding, the 1-bit container) has E d at first order: a larger slope for the same t.
- What d_e contains: (C) the curvature of the clean blocks under the noise d_o; (I) the interaction, upstream weight error read on a moved stream; (O) the second order of each block's own weight error.
- One piece in closed form. A stream h + n, n isotropic of relative energy t, passes the norm as E[(h+n)/|h+n|] = (h/|h|) (1 - (t/2)(1 - 1/D) + O(t^2)). The noise takes room in the normaliser, so each block answers the true signal less. A block of degree p in its input writes about (1 - p t/2) of its answer. The stream then misses part of what blocks WROTE but none of what was already there (embedding, massive coordinates): a selective loss. That is a mechanism for a_S > a_h, not a proof: the sign still depends on S weighting the written features more than the rest.

## 5. Added after the readings (Sun Dec 27 09:24:25 CET 2026). MEASURED on Qwen3-0.6B-Base unless said
Setting: 256-token train windows, 4 read (8 for the mirror runs); 1,024 tokens where said. r3 = rounding 3 bits, groups of 128, my own code; g3 = my own GPTQ. Not the bench's files.
- **g.h = 0**: largest cosine between G and h over every token and group 6e-6. Slope of r2 along h at most 4e-5. e/(m+e) at most 1.5e-5.
- **Linear regime**: finite difference over prediction, least-squares slope over 27 groups: .998 and .989 (MLP, s = .1 and .25, r3), .968 and .944 (attention). GPTQ .994 to .999.
- **S of rounding is nearly flat for a real stream.** Slopes under d: gate -.013, up -.057, q +.020, k +.037, v -.048, against -.19 (MLP) and -.25 (attention) for the group. Sbar/S_h 1.05 to 1.66.
  So the single-matrix formula is exact for its matrix and does NOT explain rounding: the group contracts mostly after the linear reading. My expectation of section 3 (the norm's gains suffice) is REFUTED for rounding.
- **S of GPTQ is steep**: slopes -.33 to -.41 on the five matrices, 25 to 27 groups of 27; Sbar/S_h 6.7 to 7.3. The formula explains why GPTQ contracts more on MLPs (-.51 against -.19 under the same d).
- **Isotropic d at scale 1**: formula against the measured single-matrix rise, 1.17 to 1.29 for GPTQ, agreement within 1 % under r3's d and 7 % under GPTQ's (the formula uses one mean t). The large rise of GPTQ under an isotropic d is Sbar/S_h, as derived. With t = .128 and Sbar/S_h = 7 the formula gives +.68; the bench reads +.72 raw, +.83 residual (computed, two different GPTQ builds).
- **GPTQ attention, the exception.** Absent in my 256-token run (26 of 27 negative). Back with 1,024 tokens: 13 of 27, median +.001. Reason: d has a part common to all tokens (mean of d/|h|). That part ALONE has slope +.065; the token's own part has -.063, 24 of 27 negative. The two cancel. On the bench's CSV, odd(d) - odd(other token's d) is negative on 26 or 27 groups of 27 in all eight residual cells, GPTQ attention included (computed, post hoc). On raw errors it is 26 or 27 too, except GPTQ attention (18 of 27).
  So "with another token's d the effect disappears" is too strong: it leaves the common part, which often has the opposite sign.
- **Parity**: section 4 holds in its main point, see WHY.md. Its closed form (the noise fills the norm) does NOT: the norm's denominator carries .06 to .10 of the slope on MLPs, .14 to .19 on attention.
- **Fluctuation**: rms over groups of slope(d_o)/sqrt(t) is .09 to .22 on MLPs, against slope(d_e)/t about -1.2. The two are equal at t between .005 and .035 (computed). Below that the sign of the slope is a coin toss. Seen: r3's error halved, t = .055, slope(d) negative on 14 MLPs of 27 only, while slope(d_e) is on 24.
- The 27 groups are not 27 independent trials: one draw of upstream noise shifts them together.
