# DERIVE: the residual's two quantities from the exact recursion
Labels: DERIVED (steps given), COMPUTED, TOY (TOY/*.log), DATA (synth2, CHECK.md), CONJECTURE, TAUTOLOGY.
Notation: h clean stream, d gap, s = |h+d|/|h|, tau2 = |d_perp|^2/|h|^2. eps, eps' the unexplained part of the coded group's error at h and h+d. c = <eps,eps'>/|eps|^2, r2 = |eps'|^2/|eps|^2, rho = c/r.

## 0. The object
A coded block is F(x; W + dW). To first order in dW its error field is E(x) = J(x) dW, J(x) = the derivative of the block's output with respect to its weights at state x. For a coder whose weight error has mean zero and covariance Sigma,
 K(x,x') := E<E(x),E(x')> = tr[ J(x) Sigma J(x')' ].
DERIVED (one line). This is the block's tangent kernel, weighted by the coder's covariance. Then c = K(h,h+d)/K(h,h) and r2 = K(h+d,h+d)/K(h,h): the memory is an off-diagonal value, the energy a diagonal value.
Domain: first order in dW. A non-zero mean of dW (deletion, shrinkage) goes to the explained part (section 5).

## 1. A linear projection behind an RMSNorm
E(x) = dW x~, x~ = gamma * x sqrt(D)/|x|, S = E[dW'dW]. Then exactly
 c = x~'S y / x~'S x~ (y the damaged input),  r2 = y'S y / x~'S x~.
With S read on the realised dW these are identities (TAUTOLOGY). They become statements when S comes from the recipe and d is described by its statistics.
Because dW is linear, E(h+d) = [E(h) + dW d]/s. Let H and C be the second moments of h and d. If d is uncorrelated with h direction by direction in the eigenbasis of S (sum_i S_i <h_i d_i> = 0), then <E(h), dW d> = 0 and
> **BOX 1 (DERIVED).** eps' = [eps + (the coder's error on the displacement)]/s, so
> c = 1/s = 1/sqrt(1+tau2): **no S in it**; r2 = (1 + k_S tau2)/(1 + tau2), k_S = [tr(SC)/tr C]/[tr(SH)/tr H].
> The coder is irrelevant to c and enters r2 through one number, its price for the displacement over its price for the signal. k = 1 (energy conserved, r2 = 1, c = rho = cos(h,h+d)) if and only if S prices both alike: S isotropic, or C proportional to H.
> Domain: first order in dW, no correlation of d with h along S. If d = al h + d_perp, c = (1+al)/s. If the correlation differs by direction, c = (1/s)(1 + sum S_i<h_i d_i>/sum S_i<h_i^2>) and the coder comes back.
TOY 1: c .753, .761, .777 for S = H^-1, isotropic, W'W at tau2 .7 (formula .767) while r2 is 1.92, 1.00, .63 (formula 1.98, 1.00, .61).
**What produces forgetting.** Without the norm s = 1 in the formula: c = 1, r2 = 1 + k tau2, the redraw is ADDED and nothing is forgotten. The division by |h+d| is what turns "added" into "replaced". Attention to words: rho = cos(eps,eps') is the same with and without the norm. A linear map already loses the direction by dilution; the norm converts this dilution into forgetting at bounded energy.
**The abscissa.** a = |G|^2/|g|^2 = w tau2/(1+tau2) + (1-1/s)^2, w = the same price ratio with W'W in place of S. So at small turn 1 - c = a/(2w), that is lam = 1/(2w): v3's lam is not a property of the memory, it is the rate of exchange between the turn (what an isotropic coder pays) and a (what the trained block reads). It changes with the displacement; c as a function of the turn does not.
**With the mean removed.** v3 takes out a constant b|h| fitted on the clean stream. If a share m of |h|^2 is common to all contexts, then for an isotropic coder (DERIVED, TOY 5 to three digits)
> **BOX 1b (DERIVED).** c = 1/s unchanged; r2 = [m(1-1/s)^2 + (1 - m + tau2)/s^2]/(1-m), which exceeds 1 and is not bounded by it (m = .9, tau2 = .5: 4.3).
So energy growth needs no attention: whatever is explained on the clean stream (b, Q) lowers |eps|^2 but not the price of the displacement.

## 2. The gated MLP: g = D[ s(Gx) * (Ux) ], s = SiLU
Per-matrix errors, first order, p = s(Gx)*(Ux):
 e_D = dD p;  e_U = D[s(Gx) * dU x];  e_G = D[s'(Gx)*(Ux) * dG x].
Isotropic coder, with |D_j|^2 nearly equal, n1 = overlap of the inputs x~, n2 = overlap of p (the input of down):
 K_D ~ <p,p'>;  K_U ~ <x,x'> <s(Gx), s(Gx')>;  K_G ~ <x,x'> <s'(Gx) Ux, s'(Gx') Ux'>.
For Gaussian pre-activations of overlap n and a gate near its hinge, <s,s'> gives k1(n), <s',s'> gives k0(n) = 1 - arccos(n)/pi (arc-cosine kernels), and <Ux,Ux'> gives n. So c_D = c_U = n k1(n) = n2 and c_G = n^2 k0(n). The block is of degree one in U and in D, and nearly in G, so equal relative noise gives the three terms equal weight:
> **BOX 2 (DERIVED for random Gaussian weights; used as an approximation on a trained block).** c_MLP = (2 n2 + n1^2 k0(n1))/3. No constant, no coder. It is n1 to a power between 2 and 3: the MLP forgets two to three times faster than its input turns. Energy: r2 = [w_G w_U k_D + (w_G + w_U) k_S]/3 with w_G, w_U the factors by which the pre-activation energies change and k_S r2 of box 1 at the input; it is 1 for random weights, whatever the damage.
> Domain: small dW, displacement not aligned with what the explained part removes. Not valid as a level for the 1-bit containers' own displacements.
TOY 2: rounding at 3 bits, random weights, tau2 .1, .5, 1.5: c .900, .645, .383; formula .878, .621, .368; r2 1.00 in all three.
DATA: on the TRAINED 0.6B under an isotropic displacement the formula is right as a level: rms .041 and .037, bias -.005 and -.007 (27 MLPs, rounding at 4 bits, weight noise). Under the real errors it is too high by .05 to .17.

## 3. Attention with grouped heads and q, k norms
o_t = O sum_s A_ts v_s, A = softmax(q^_t.k^_s/sqrt(dh)). First order errors at position t:
 e_O = dO m_t, m_t = sum_s A_ts v_s
 e_V = O sum_s A_ts dV x_s
 e_Q = O Cov_A(v, k^) P_perp dQ x_t / |Q x_t| (Cov_A: covariance over positions under the weights A_t.)
 e_K = O sum_s A_ts (v_s - m_t) [q^_t . P_perp dK x_s] / |K x_s|
DERIVED: d softmax = A(dz - sum A dz), and the derivative of a normalised vector is a projection divided by the raw norm. The residuals of q and k are proportional to a SUSCEPTIBILITY, the spread of the values under the pattern: zero when one position holds all the weight.
The pre-norm fixes |x|, the q and k norms fix |q^|, |k^|. Nothing fixes |m_t|^2, |sum A x_s|^2, |Cov_A|^2: these prefactors are all quadratic in the pattern.
Write A' = A(1+z). With contents that do not add coherently,
> **BOX 3 (DERIVED).** c = <A,A'>/<A,A> times the contents' overlap; r2 = <A',A'>/<A,A> times the contents' energy ratio.
> If the change of pattern is unbiased given the pattern, E[z|A] = 0, then the pattern factor of c is exactly 1 and that of r2 is 1 + <z^2> (mean under A^2). **Memory is linear in the pattern and does not see its fluctuation; energy is quadratic and does.** That is why the energy can grow while the memory stays predictable.
> Domain: first order in dW, many effective positions, incoherent contents, position 0 (the sink) taken out as below.
**Gaussian logits** of std sig (clean), sig' (damaged), correlation R, sig^2 < ln(n)/2: Z is self-averaging, and Gaussian integrals give
> **BOX 3b (DERIVED).** pattern factor of c = exp(R sig sig' - sig^2); of r2 = exp(sig'^2 - sig^2).
Noise ADDED to the logits (sig'^2 = sig^2 + v): c = 1, r2 = e^v. Logits REPLACED at fixed variance (random weights under q, k norms): r2 = 1, c = e^{-(1-R)sig^2}. TOY 4: added v .44: .996 and 1.53 (formula 1, 1.55); replaced: .821 and 1.00 (.819, 1). Beyond the threshold (sig 2.5) the formula is wrong, as expected.
**Sink.** The error of the sink's value, A_t0 dV x_0, is nearly the same vector at all t, so it sits in b and not in eps. What is left scales with the mass p outside the sink, to the power 1 in amplitude, 2 in energy. If the sink logit L0 is an alignment of q^ with a fixed direction and the damage turns q^ by a cosine cq, then at small p: p'/p = e^{L0(1-cq)}, and the energy factor is its square. The damage releases mass from the sink.
**Pattern frozen** at its clean value in both the original and the coded block: e_Q = e_K = 0 in the change, z = 0:
> **BOX 3c (DERIVED; numbers TOY 3).** With the pattern frozen, c rises to the contents' overlap (box 1) and r2 falls to the contents' factor (1, up to box 1b).
TOY 3, sink, all four matrices, constant removed: free c/r2 .835/1.58 (tau2 .4), .775/2.21 (tau2 1), frozen .898/1.01 and .805/1.10; non-sink sum A'^2/sum A^2: 1.54 and 2.15, i.e. the energy ratio IS the pattern's. Without a sink, free .610/1.00, frozen .845/.96: the pattern then costs memory and no energy.
NOT CHECKED ON THE REAL MODEL: no pattern statistic is on disk. A proxy (the block's own output energy ratio) failed as a ranking (P6a, Spearman -.09).

## 4. Parametrisation
From box 1, c = 1/s holds geometry only; r2 = (1+k tau2)/s^2 holds geometry and coder; rho = 1/sqrt(1+k tau2) holds the coder and not the norm. The new energy is |eta|^2/|eps|^2 = r2 - c^2 = k(1 - c^2) for a linear map.
> **BOX 4 (DERIVED for box 1's domain).** The coder-independent quantity is c, not rho. rho is invariant under the norm, c under the coder. The pair (r, rho) is exact algebra but puts the coder in both. The pair the theory separates is (c, energy of eta), c from the stream, eta from the coder's price.
DATA (27 MLPs, one displacement, three near-isotropic coders and GPTQ): sd across coders of ln c .015, ln r .073, ln rho .077; GPTQ against rounding: c equal within rms .009, r2 1.40 times. With the two 1-bit containers added: .064, .065, .097: the advantage of c over r is then gone in relative terms. On attention (rounding at two rates and one 1-bit coding, no GPTQ) r varies less than c (.051 against .134): NOT settled there.
kappa = (r2-c^2)/(1-c^2) is constant for a linear map only. As a one-constant law over scales .25 to 4 it is REFUTED on the model (P4).

## 5. One object, and the closure
Consider the field Y(x) = (|x|, g(x), E(x)) at two states x = h, x' = h+d, over contexts. All of v3's coefficients are functions of its second moments:
 Q, b: regression of E(h) on (g(h), |h|): one-state, cross block (g,E).
 Q': regression of E(h+d) - E(h) on g(h+d) - g(h): double difference of the same cross block.
 c: K_eps(h,h+d)/K_eps(h,h). Energy: K_eps(h+d,h+d)/K_eps(h,h). S_k (shape of z): the output covariance of eps.
That regressions are functions of second moments is a TAUTOLOGY. The kernel of E ALONE is not enough: Q and Q' need the cross moment of E with g. For a linear block both equal -dW Sig W'(W Sig W')^-1 with Sig the covariance of the contexts for Q, of the displacements for Q': Q' differs from Q by a change of regressor, not by a new effect.
> **BOX 5 (closure; the form is a Gaussian ASSUMPTION, the coefficients are readings).** Given eps, take eps' as the Gaussian conditional:
> eps' = K(h',h)K(h,h)^-1 eps + [K(h',h') - K(h',h)K(h,h)^-1 K(h,h')]^(1/2) z, in scalar form eps' = c eps + sqrt(r2 - c^2)|eps| z,
> d_(k+1) = d_k + (1-Q')G_k(d_k) + f_k + (c-1) eps_k + sqrt(r2-c^2)|eps_k| z_k.
> v3 is this closure with two parametric guesses put in: off-diagonal = 1/(1+lam a), diagonal = 1 + nu a.
> Mean: Q, b (at h), Q' (its increment). Off-diagonal: lam. Diagonal: nu. Dropped: higher cumulants, correlations of z between positions, between groups, and with d.
The content that is not tautological: (i) the coder enters through Sigma only; (ii) the off-diagonal hardly depends on it; (iii) z knows nothing of d.
**The wrong term is the second guess.** 1 + nu a is pinned at 1 where a = 0 and unbounded; at one displacement the measured diagonal hardly depends on a from position to position (rounding at 3 bits, attention: a from .74 to 3.4, r2 1.11 to 1.03; hybrid 1.35 to 1.16), so least squares through (0,1) sends nu to zero and the law to 1.02 when its own probe reads 1.33.

## 6. Two limits
**Random weights.** With isotropic displacements nothing is aligned and r2 = 1 whatever the damage (TOY 2, 3, 6). Under the network's OWN errors this is only partly true: twin R r2 1.03 (MLP), 1.05 (attention), but twin G at 2 bits 1.29 and 1.23 (DATA, Q2 refuted): its errors are not isotropic after a few blocks and box 1b applies. c = box 2 for the MLP; lam tends to 1/2 to .6 at small turn and grows with the turn (TOY .60, .82, 1.37), because a saturates at 2 while c goes to 0: 1/(1+lam a) is not the shape. So the memory is architectural in kind; that energy growth is learned is NOT established (twin G has some).
**A calibrated 4-bit coder, damage 100 times smaller than rounding's .93 nat** (amplitude 10 times smaller). With the measured growth of 1-c per doubling of d (2.45 MLP, 3.0 attention, that is an exponent 1.3 to 1.6), 1-c = .23/10^1.3 to .23/10^1.6 = .006 to .012 (COMPUTED). The new energy is 1.5 to 3 % of eps. Memory and renewal vanish and the law reduces to d' = d + (1-Q')G + f. CONJECTURE: the joint is then within 5 % of K0; the plain sum of the singles does NOT become right by itself, since the cross terms between transported errors are of the same order as the singles.

## 7. The turn t, the nulls, the composition, the size (added after the coordinator's second message)
t = |d|^2/|h|^2 at the block's input. The two nulls are correct under: isotropic S, d uncorrelated with h, no fitted constant removed. No norm: c = 1, energy 1 + t. Norm: c = (1+t)^(-1/2), energy 1. Product of two independent normalised factors: 1/(1+t), exactly.
**MLP = the product of two factors.** Down reads p, a product of two functions of the turned input: about 1/(1+t). Up: |x| overlap times gate overlap: the same. Gate: three overlaps, a little more. Write c = (1+t)^(-p).
> **BOX 7 (DERIVED at small turn, checked).** p = 1 for the random MLP up to the gate term: TOY 6 1.04 to 1.12 for t from .03 to 2. On the TRAINED 0.6B under an isotropic displacement: p = 1.06 to 1.12, medians of six arms (DATA, post hoc). So the missing non-linearity, after the pre-norm, is the gated product.
**Attention = a product with a softmax in it.** O and V: contents overlap times pattern overlap e^{-(1-R)sig^2}, R = n^2 since q and k both turn. Q and K: two more overlaps. Small turn: p at most about 1 + sig^2, sig^2 the logit variance: not universal. TOY 6 (sig^2 .5, 1, 2.25, 4): p 1.16, 1.63, 2.53, 3.22 at t = .03: the formula (1.5, 2, 3.25, 5) is an over-estimate. Trained, isotropic: 1.46 to 2.05.
**Real errors forget faster: median p over the MLPs, own streams: 2.2 to 3.3 for rounding and GPTQ, 4.0 for weight noise, 5.6 and 5.9 for the 1-bit containers, against 1.1 for an isotropic displacement of the same norm as the common one, same blocks and coders. Attention: 2.6 to 3.2, 4.0, 5.0 and 5.6, against 1.5 to 2.05.** So the last step is not a property of the block but of the DIRECTION of the inherited error: it moves the block's internal activations several times more than its norm says. OPEN: why. The measured overlap at the input of down recovers about half of the gap (bias .24 to .11), the rest is not derived (candidates: removal of the explained part, weighting by |eps|^2).
**Size.** Interaction over source is 1 + r2 - 2c (exact) = 2[1 - (1+t)^-p] + (r2 - 1), about 2 p t at small t. DATA, 0.6B, own streams, attention and MLP: 4 bits .62, .48; 3 bits 1.49, 1.23: of the order of the source, as in arXiv 2608.08188 at 0.6B. PREDICTION: size enters only through t (and mildly p). A term under a tenth of the source needs t under about .02 to .05. That it is barely visible from 4B up therefore says t is that small there, and c over .95. That t itself falls with width is a CONJECTURE (signal of effective rank growing slower than the width, incoherent errors), not derived. At those sizes and rates the memory law has nothing to add to linear transport; it matters again when bits fall. Energy accounting alone (their recursion) sees r2 and never c.
