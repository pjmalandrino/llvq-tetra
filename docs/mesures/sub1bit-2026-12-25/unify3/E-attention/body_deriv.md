## 1. Objects

Notation of the synthesis (A.1) for h, d, F, Fhat, G, E, e, I, Ghat, P, n, kappa, D_k (I write iota for |I|^2/|G|^2 to keep
D for the width), Y, chi. Inner products: tokens weighted by 1/|h_t|^2, position 0 out.

An attention group with its pre-norm. x = nu(h): the normalised stream, one vector x_s in R^D a position. Heads a = 1..H of
width dh. Logits of head a on row t: l_ts = <R_t q_t, R_s k_s> / sqrt(dh), s <= t, with q_t = N_q(Q_a x_t), k_s = N_k(K_a x_s),
R the rotary rotation, N_q, N_k the per-head norms (Qwen3 has them; SmolLM2 and Llama do not: N = identity).
Pattern A_t = softmax_s(l_ts): a probability on the positions s <= t. CONTEXT MEAN m_t^a(x) = sum_s A_ts x_s = E_{A_t}[x] in R^D.
HIDDEN FIELD z_t = (V_a m_t^a)_a in R^(H dh): the input of o. Output F(h)_t = O z_t = sum_a O_a V_a m_t^a(x).
Coded group: (Qhat, Khat, Vhat, Ohat), pattern Ahat, means mhat, hidden zhat. u_ts = lhat_ts - l_ts: the coder's logit error.
dx = nu(h + d) - nu(h). A prime marks the displaced stream: A' = A(nu(h + d)).

So an attention group is F = O V M_A: a row-stochastic averaging of the positions, M_A, set by q and k alone, followed
by a LINEAR reader-writer O V. The MLP is F = W_d a(x): the same shape with the hidden field a(x) in place of z(x). What
differs is where the coder can enter the nonlinearity: in an MLP through gate and up, here through q and k only.

## 2. Result 1: the exact split of the error field (IDENTITY, OURS as a statement; the algebra is a telescoping sum)

    E(x) = (Ohat - O) z(x)  +  Ohat (Vhat - V) m(x)  +  Ohat Vhat (mhat(x) - m(x))
         =      E_o(x)      +        E_v(x)          +          E_pat(x)

(V acts head by head.) The interaction splits the same way, I = I_o + I_v + I_pat, each term being the increment of its
field between h and h + d:
    I_o = (Ohat - O) Dz,     I_v = Ohat (Vhat - V) Dm,     I_pat = Ohat Vhat D(mhat - m),
Dz = z(x') - z(x) and Dm = m(x') - m(x) being increments of fields of the ORIGINAL group. No order, no size condition.
The first two terms are linear readouts of an original feature field: they are of the form E = L[psi] of the synthesis
(part B, last paragraph), with psi = z or m and L fixed by the coder. The third is not. The split depends on the order
of the telescoping (three matrices, six orders); the other natural order puts the pattern error through the original
reader-writer, O V (mhat - m), and I report both.

## 3. Result 2: THEOREM R (range). OURS as a statement; elementary; M1's theorem A contains its MLP case implicitly

Hypothesis: the coded group's last matrix Ohat has rank r < D. Let U be its column space, Pi the orthogonal projector
on U, Pi_c = 1 - Pi. Nothing else: any coder of q, k, v, any calibration, any refit, any row or column scales on the
factors (a row scale turns U into another subspace of the same dimension), any gap of any size, any weights.
Then:
(R1) Fhat(x)_t is in U for every x and t, so Pi_c E(x) = -Pi_c F(x): outside U the error field is minus the original
     group's field and holds no parameter of the coder but U.
(R2) Pi_c I = -Pi_c G, Pi_c Ghat = 0, Pi_c e = -Pi_c g.
(R3) The least-squares map of the lost response satisfies Pi_c P = Pi_c (S = <<G,G>> invertible): P has the eigenvalue 1
     with multiplicity at least D - r, and its other eigenvalues are those of the compression of P to U. With a scalar
     ridge lam: Pi_c P_lam = Pi_c S (S + lam)^-1, a symmetric matrix compressed on one side, with no coder in it.
     The clean map Q has the same structure with the Gram of g.
(R4) With a = |Pi_c G|^2/|G|^2 (the RANGE DEFICIT: the share of the ORIGINAL response outside U):
         iota = a + iota_U,     kappa = a + kappa_U,     Y = |Pi Ghat|^2/|G|^2,
     iota_U = |Pi I|^2/|G|^2 and kappa_U = -<Pi I, Pi G>/|G|^2 the same two numbers for the part inside U. Hence
     iota >= a, kappa >= 1 - sqrt(Y (1 - a)), and chi = (a + kappa_U)/(a + iota_U).
(R5) The unexplained interaction n = I + P G lies in U. Outside U a matrix map explains the interaction exactly. So a
     matrix map explains at least the share a/iota of |I|^2, and a scalar map cannot (it would need Pi_c G = G).
Proof. Fhat(x)_t = Ohat zhat_t is in the column space of Ohat: (R1). (R2) is (R1) at two streams. For (R3):
Pi_c <<I,G>> = -Pi_c <<G,G>>, so Pi_c P = Pi_c S S^-1 = Pi_c; in a basis adapted to (U, its complement) P is block
triangular with the identity on the complement. With the ridge, Pi_c <<I,G>> (S + lam)^-1 = -Pi_c S (S + lam)^-1. (R4): I =
-Pi_c G + Pi I is an orthogonal sum; <Ghat, G> = <Ghat, Pi G> <= |Ghat| |Pi G| gives the bound on kappa. (R5): Pi_c n =
Pi_c I + Pi_c P G = -Pi_c G + Pi_c G = 0. QED.

Special case, THEOREM (weighted rank cut of the writer alone): if only o is coded, by the best rank-r approximation
under ANY metric C on its input (the builder's choice: C the second moment of z), then Ohat = Pi O exactly, with Pi the
projector on the top r left singular vectors of O C^(1/2). Then Fhat = Pi F as fields, E = -Pi_c F, I = -Pi_c G, P = Pi_c is
an orthogonal PROJECTOR on the stream, n = 0, kappa = iota = a, chi = 1, Y = 1 - a. Proof: the weighted problem is the
plain one for O C^(1/2), whose solution is Pi O C^(1/2). QED. This is the one class where "P is a projector" (false on the
MLP data, M1 section 5) is exactly true.

Scope. Every group whose last matrix is stored as a product of rank r < D: the lab's attention products below
2.75 b/w and MLP products below 2.44 b/w on the 0.6B (*computed* from 44 bits a word of 24 entries: r < D iff
bpw < (44/24) D (n + m)/(n m)); a neuron container that keeps fewer than D neurons (the 0.6B at .5 b/w keeps about 770 of
3,072 for D = 1,024, *estimated* from the budget); any low-rank adapter format; SVD compression. It does not apply to
rounding, GPTQ, or a neuron container that keeps D neurons or more.

What it says in words: the format is a projector of the stream. A product container cannot answer an inherited gap
outside the r directions it writes in, whatever is done to q, k, v, to the calibration or to the scales. That part of
the lost response is fixed by two things only: the subspace U and the ORIGINAL group's response.

## 4. Result 3: THEOREM A-att (the analogue of theorem A when the pattern is not coded). OURS as a statement

(i) Removal of heads. If Fhat keeps the heads outside a set Rm unchanged and deletes those of Rm, then for every x
    E(x) = -sum_{a in Rm} O_a V_a m^a(x), and for every gap I = -G_Rm, the removed heads' part of the ORIGINAL response:
    theorem A (T1) word for word, with heads for neurons: P = (S_r + S_rk) S^-1, a Wiener filter with spectrum in [0, 1]
    under hypothesis H, remainder at most kappa (1 - kappa) |G|^2.
(ii) Rank cut of v under a metric: Vhat = Pi_v V with Pi_v a projector of the hidden field z. Then E_v = -O Pi_v_c z(x) (when
    o is not coded): a deletion of hidden DIRECTIONS; T1 holds in a rotated basis of the hidden field.
(iii) Any coder of o and v, of any size, with q and k untouched: E(x) = sum_a (Ohat_a Vhat_a - O_a V_a) m^a(x), I = sum_a
    DW_a Dm^a. T3 (additive error) then holds EXACTLY, not to first order in the weight error: the reader-writer is
    linear once the pattern is fixed, where the MLP's gate and up are not. Lost response, memory and energy are traces
    of DW against the Grams of the original context-mean increments, D x D a head.
Proof: with A unchanged, mhat = m and E_pat = 0 in Result 1; the rest is linear algebra. QED.
So the answer to "is there an analogue of theorem A": YES for every coder that leaves q and k alone, and it is stronger
than the MLP's (exact for any additive error, not only for deletions). NO as a linear readout of an original feature
field when q or k is coded; the exact statement is then Result 4.

## 5. Result 4: THEOREM T (the tilt). KNOWN UNDER ANOTHER NAME: exponential tilting (Esscher transform); the mean and
## covariance identities of an exponential family; the same lemma as the second reader's split of a KL change

A row of a softmax is a Gibbs measure on positions. A change of its logits by u, whatever its cause and size, is an
exponential reweighting:
    Ahat_ts = A_ts exp(u_ts) / E_{A_t}[exp(u_t)].                                                    (T1, IDENTITY)
For any vectors y_s:  E_Ahat[y] - E_A[y] = Cov_A(y, exp(u)) / E_A[exp(u)] = int_0^1 Cov_{A^tau}(y, u) d tau,   (T2)
A^tau the row tilted by tau u. Changes of logits ADD: the coded pattern at the displaced stream is the original pattern
at the clean stream tilted by
    lhat(x') - l(x) = u(x) + Dl + Du,     Dl = l(x') - l(x),     Du = u(x') - u(x).                    (T3)
This is the finite-displacement formula: there is ONE nonlinearity, one exponential, and in logit space the coder's
error, the original's response to the gap and their interaction Du are exactly additive. With (T2) and y = x:
    E_pat(x)_t = Ohat Vhat Cov_{A_t}(x_s, exp(u_ts)) / E_{A_t}[exp(u_t)]:
the coded attention is the original attention with importance weights exp(u) on the source positions. In the
language of theorem A it is a deletion with a SOFT mask, w_ts - 1 in [-1, inf), on the units (head, source position),
and the mask depends on the stream. That dependence is exactly what theorem A does not have.

Bounds (THEOREM; the first is sharp).
(T4) TV(Ahat_t, A_t) <= tanh(osc_t(u)/4), osc the oscillation max_s u - min_s u over s <= t. Proof: with B = {s: exp(u_s) >
     E_A exp(u)}, TV = Ahat(B) - A(B); the odds of B are multiplied by at most exp(osc), and for odds multiplied by c the
     gain p c/(p c + 1 - p) - p is largest at p = 1/(1 + sqrt(c)), where it is tanh(ln(c)/4). QED.
     So |E_pat,t| <= 2 rho ||Ohat Vhat|| tanh(osc_t(u)/4), rho the radius of the normalised stream: the pattern error is
     BOUNDED whatever the logit error; a polynomial in u is not.
(T5) |E_Ahat[y] - E_A[y]| <= sup_tau sd_{A^tau}(u) sqrt(tr Cov_{A^tau}(y)): the product of the row's dispersion of the logit
     error and of its dispersion of the context. A row that is one-hot has both equal to zero.
(T6) Odds: log(Ahat_ts/Ahat_tr) = log(A_ts/A_tr) + u_ts - u_tr. A saturated row with a margin M (log-odds of its top
     position against the next) keeps its top position iff the logit error between the two stays under M: every
     row is a small decision with a margin, the same object as the top-1 at the output (T7 of the synthesis).
(T7) RADIUS. KNOWN UNDER ANOTHER NAME: zeros of a partition function in a complex field (Lee and Yang); the poles of
     the logistic function. Z(tau) = E_A[exp(tau u)] has no zero in the strip |Im tau| < pi/osc(u), so every tilted moment
     is analytic in the disc |tau| < pi/osc(u); for a row with two positions of log-odds Lo the radius of the Taylor
     series at tau = 0 is exactly sqrt(Lo^2 + pi^2)/|u_1 - u_2|. Proof: for tau = alpha + i beta the terms A_s exp(tau u_s) have
     arguments beta u_s inside an interval shorter than pi, so they lie in an open half-plane and their sum is not zero;
     for two points Z = (1 - p) + p exp(tau Du) vanishes at tau Du = Lo + i pi (mod 2 i pi). QED.
     Consequence: an expansion at the clean point, of ANY order, represents the coded pattern at the displaced stream
     only where the oscillation of the total logit change (T3) is under pi on the row (sufficient), and for a
     balanced pair it diverges beyond pi. An MLP's gate has the same poles (SiLU), but its pre-activations move by
     much less than pi at these gaps; attention logits are bilinear in the stream and move by more. The regime
     number is osc(u + Dl + Du) against pi, row by row; it is *measured* in section 7.

## 6. Result 5: the pattern part of the interaction, and when it is a gain deficit (IDENTITY, then APPROXIMATION)

The original response has two paths (IDENTITY):
    G_t = O V E_{A_t}[dx]  +  O V (E_{A'_t} - E_{A_t})[x'] = G_val + G_pat:
the gap of the positions a row reads, averaged by the original pattern (linear in the gap, and a contraction: Jensen),
and the reweighting of the context by the gap's own tilt Dl.
The pattern part of the interaction, exactly:
    I_pat,t = Ohat Vhat { (E_Ahat' - E_A' - E_Ahat + E_A)[x]  +  (E_Ahat' - E_A')[dx] }.
At the bilinear order (first order in the coder's logit error times first order in the gap; APPROXIMATION, drops
third-order terms, legitimate only inside the radius of T7):
    I_pat,t ~ Ohat Vhat { Cov_A(x, Du)  +  kappa_3,A(x, u, Dl)  +  Cov_A(dx, u) }.
Three mechanisms: (alpha) the coded q and k misread the gap; (beta) the gap moves a pattern whose susceptibility the
coder has changed (a third cumulant: the derivative of the row's covariance along the coder's tilt); (gamma) the
pattern error carries the gap of OTHER positions to this one.

Take the coder of q and k as a least-squares shrink plus noise on the logits, lhat = (1 - lam) l + noise (this is what
a rank cut is in the metric it is fitted in, with noise variance lam (1 - lam) Var l: the Bernoulli law of theorem A,
on the logits; under a head norm, see below, 1 - lam = cq ck). Then:
(alpha) = -lam G_pat + noise: a gain deficit lam along the PATTERN PATH of the response, not along the whole response.
(beta): THEOREM (a row with two positions of log-odds Lo, a shrink 1 - lam of its logits, exact): the coded row's
    response to a small logit change is (1 - lam) v((1 - lam) Lo)/v(Lo) times the original's, v(L) = sigma(L) sigma(-L).
    To first order in lam its lost response is lam (1 - Lo tanh(Lo/2)): POSITIVE for |Lo| < 1.543 (top weight under
    .824), NEGATIVE above. A saturated row made flatter answers MORE than the original. Proof: the response of a
    two-point mean to a logit change is v(L); d/d lam of (1 - lam) v((1 - lam) Lo) at 0 is -v - Lo v' and v'/v = 1 - 2 sigma
    = -tanh(Lo/2). QED. Example: Lo = 6, lam = .3 gives 4.2 times the original response.
(gamma): for a gap that is the same on all the positions a row reads, (gamma) = 0 (the weights Ahat - A sum to zero).
    For a gap independent from position to position, -<gamma, G_val>/|G_val|^2 = 1 - <Ahat_t, A_t>/<A_t, A_t>: a lost
    response of the VALUE PATH when the coded row is flatter. In general (gamma)_t = sum_s (Ahat - A)_ts W dx_s is a
    linear functional of the gap FIELD that is not a function of G_t = sum_s A_ts W dx_s + ...: it is the referee's
    counterexample, a part of the interaction linear in the gap and outside the span of G, and attention produces
    it generically, with relative energy |Ahat - A|^2/|A|^2 against the value path.
So: the pattern part is a gain deficit along the original response only for unsaturated rows, a gap that is not shared
by the positions read, and then along each path with its own factor. It needs one state the MLP theory never used:
the correlation of the gap ACROSS POSITIONS.

The head norm (LEMMA; KNOWN UNDER ANOTHER NAME: the rotation of T4, at the level of a head). When q and k pass
through a norm, a coder acts on their directions: qhat = cos(th_q) q + sin(th_q) zeta, so lhat = cq ck l + noise with
cq = cos(th_q), ck = cos(th_k), provided the error directions are uncorrelated with the partner's vectors. An UNBIASED
error of relative energy delta before the norm gives cos = (1 + delta)^(-1/2): a deterministic shrink of the logits,
lam ~ (delta_q + delta_k)/2, at first order in the error's variance. Without a head norm an unbiased error leaves the
logits unbiased and only the softmax's curvature acts (second order: flattening of peaked rows, peaking of flat ones).

Position 0 (IDENTITY for the first line, reading for the rest). Write p_t = A_t0. With the stream's position 0
restored (the bench), dx_0 = 0 and G_val,t = O V sum_{s>=1} A_ts dx_s: a row that sits on position 0 carries nothing of the
gap. The massive norm matters twice: under the pre-norm x_0 has the common norm, and an additive gap d_0 rotates it by
|d_0|/|h_0|, hundreds of times less than another position, so position 0 is a FIXED key and value for every later
group unless a coder makes a RELATIVE error on the few early groups that write it; and the builder's metric gives
it 89 to 90 % of the key's weight (journal, added 13:20, point 25). In an object where position 0 is not restored
(the served one), its rotation dx_0 enters every row of every head of every later block with weight p_t, the same
vector at every position: a channel of rank one across positions, energy gain sum_t p_t^2, which no per-token D x D
table contains. Not measured here.
