# Lead E: attention gets its theory (unify3, 2026-12-28 22:00 to 2026-12-29 00:10). Lines 2 to 15 are the summary
1. IDENTITY (OURS as a statement): an attention group is F = O V M_A, a row-stochastic averaging of positions set by q and k, then a LINEAR reader-writer O V. Its error field splits exactly, at any gap: E = (Ohat Vhat - O V)[m(x)] + Ohat Vhat (mhat(x) - m(x)), a WRITER part that is a linear readout of the original group's context means m, and a PATTERN part. Tonight's theorems apply to the writer part with no first-order restriction.
2. THEOREM R (range, OURS, elementary): if the coded group's last matrix has rank r < D it writes in a subspace U, so outside U the interaction is minus the original response with no coder parameter, the map P has the eigenvalue 1 with multiplicity D - r at least, and kappa = a + kappa_U with a the share of the ORIGINAL response outside U. Checked on disk: the stored attention maps compressed to the complement of U are symmetric to 3e-5 .. 3e-4 on 27 groups of 27 (0.6B; the same index is .50 inside U): 65 % of each stored map is the identity shrunk by the ridge. This is "the spectrum piled near 1".
3. THEOREM R' (domain, OURS): the coded v reads the context only in its row space, so the original value-path response to the rest of the gap is lost exactly: a second coder-free term b. *Measured* (CPU pass, 1.0 b/w container, 8 train windows of 512): 0.6B kappa .440 = a .209 + b .138 + rest .099; the writer part of the lost response (.372) is a + b within .014. SmolLM2: .472 = .236 + .145 + .085.
4. THEOREM A-att (OURS): the analogue of theorem A exists for every coder that leaves q and k alone (heads removed: I = minus the removed heads' response; any error on o and v, of any size: exact, where the MLP's theorem B is first order). It does not exist as a linear readout when q or k is coded.
5. THEOREM T (KNOWN: exponential tilting; the lemma of the second reader's split of a KL change): the coded pattern at the displaced stream is the original pattern at the clean stream reweighted by exp(u + Dl + Du); TV <= tanh(osc/4) (sharp); a Taylor series at the clean point converges only where the row's logit oscillation is under pi. *Measured*: the CODER's logit error is inside that radius (above pi on 0 to 6 % of rows), the GAP's own logit change is not (16 to 63 % of rows, six arms, two models). That is why derivatives at the clean point fail in attention: the displacement, not the coder.
6. Where the lost response sits (*measured*, exact split): container: writer 81 % of kappa, pattern 19 %. Rounding 3 bits: writer +.007 (the MLP's size, as theorem B says), pattern +.035 = 86 %. GPTQ 3 bits: writer +.009, pattern -.058: the gain is in the pattern, on 24 groups of 27.
7. FORMULA (APPROXIMATION, written before the passes, not hashed then): on the value path the pattern error changes the response by 1 - <Ahat, A>/<A, A> (rows' weights on the positions other than 0), computed from the two patterns at the CLEAN stream. Sign right on 6 arms of 6; size: -.101 for -.104 (GPTQ), +.025 for +.010 (rounding), +.136 for +.091 (container), and -.003 for -.019, +.028 for +.013, +.193 for +.142 (SmolLM2); rank over groups .67 to .96 on five arms.
8. The three signs asked by the main session: rounding loses because the coded pattern answers the gap's tilt less (the softmax's second order: SmolLM2, with no head norm and a logit slope of .998, still loses .021; Qwen3's head norm adds a logit shrink, slope .951, worth about a third). GPTQ gains because it miscodes ONE key, that of position 0 (cosine .896 for .997 elsewhere, one token in its Hessian; the sink's logit 1.1 nat too low): the weight on position 0 falls from .53 to .35, the rows read content more and carry more of the gap. On SmolLM2 the same key costs .13 nat, the sink holds, and the attention's kappa has no sign (+.002). The part along the gap under GPTQ (+.0049 a group) is 99 % in the pattern part, is ODD in the gap, and is outside the span of G (the MLP's is -kappa <G, d>, inside): the referee's counterexample is real in GPTQ's attention only.
9. FELL, by my own sealed lines: "the range deficit is the larger part of kappa" (46 %, killed; 77 % with the domain deficit, found after); "the coder's pattern error is outside the radius" (killed); "the head norm makes the rounding loss" (killed on SmolLM2: ratio attention/MLP 7.9); "the pattern part is a readout of the head's temperature field" (rank .10 and -.48, killed); "the part along the gap is even" (killed, 4 of 27); "a container's pattern is flatter" (sharper in 22 blocks of 27).
10. FOR THE COMPASS: for factored formats about 80 % of an attention's lost response is fixed by two subspaces of the format and by the original model's response; the range deficit from the ORIGINAL ALONE (top-r subspace of its clean output) reads .147 for .209, rank .93, and with a synthetic gap it is within .05. For additive coders the sign is set by one thing a group, what the coder does to the weight of position 0, readable on a clean pass of q and k.
11. FOR THE CRITERION: nothing here lowers a regret; no choice was made with it. What it changes: 65 % of the numbers of the fitted attention map need no probe; any predictor built at the clean point is outside its domain in attention at these gaps, so the anchor must be the assembled stream; and the rank of each attention writer can be scored with zero coded pass. Cost: one pass of the original (a synthetic gap) for the range table; a clean pass of the coded q and k (half a group) for the value-path formula.
12. PREDICTIONS (five files, hashed before each reading, local hashes): 20 clauses hold, 16 fail, of which 7 hit their kill line (E3b, E4b, A4, A5, C3, C5, D3). Theorems and gates all hold (E1b, E3a, E4a); the quantitative guesses on the pattern part mostly fail. Counted in section 9.
13. NOT SHOWN: any KL; that a lost response of attention is a cost (by M2's criterion it lowers the gap's energy here); the .5 b/w arms (weights not on disk); a family never opened; that reweighting position 0 in GPTQ removes the gain; the mechanism of the part along the gap. The range theorem does NOT predict the main session's asymmetry (an attention's damage in context 3.07 times its single KL, an MLP's .53): at the group's output it gives the opposite direction (section 12).
14. FIRST EXPERIMENT (about 20 minutes of Mac GPU or CPU, no download): three writers at one rank on the 0.6B's 1.0 b/w container: the subspace U of each attention's o chosen on the clean output (the builder), on clean output plus the response to a synthetic gap, on the assembled response (oracle); read a, kappa and the joint KL. I predict a falls from .21 to about .07 with the oracle and the KL goes UP (odds .6): if so the range deficit is a benefit and the lever is "deaf writers"; if the KL goes down, the response-aware writer is a product gain.
15. SECOND (30 to 40 minutes): GPTQ of k and q with the token of position 0 weighted as a whole window. Predicted: the sink weight stays within .03, the attention's kappa goes from -.05 to between 0 and +.04, the part along the gap falls under .001.

Files: `PREDICTIONS.md` to `PREDICTIONS-5.md` with their `.sha256` and `.clock`; `code/` (e1.py, e1q.py, att.py, judge.py, d14.py,
f13.py, the lock runners); `out/` (the passes as JSON, the judges' texts); `body_deriv.md` is the first wording of
sections 1 to 6, written at 22:15 before any pass and kept as it was, with what fell in it.
Labels as in COMMON.md. Numbers: *measured* = my CPU passes tonight (scripts `code/att.py`, outputs `out/att_*.json`, read by
`code/judge.py`) or the lab's journal; *computed* = from arrays on disk. Medians over the attention groups of blocks 1 to
27 (0.6B) or 1 to 31 (SmolLM2) unless said. The bench: block 0's attention original, position 0 of the stream restored
after every group, 8 train windows (the first 8 of `rot/fit.py`'s) cut to 512 tokens, token weights 1/|h|^2, position 0 out.

## 1. Objects

Notation of the synthesis (A.1) for h, d, F, Fhat, G, E, e, I, Ghat, P, n, kappa, Y, chi; I write iota for |I|^2/|G|^2 to
keep D for the width.

An attention group with its pre-norm. x = nu(h): the normalised stream, one vector x_s in R^D a position. Heads a = 1..H of
width dh. Logits of head a on row t: l_ts = <R_t q_t, R_s k_s> / sqrt(dh), s <= t, with q_t = N_q(Q_a x_t), k_s = N_k(K_a x_s),
R the rotary rotation, N_q, N_k the per-head norms (Qwen3 has them; SmolLM2 and Llama do not: N = identity).
Pattern A_t = softmax_s(l_ts): a probability on the positions s <= t. CONTEXT MEAN m_t^a(x) = sum_s A_ts x_s = E_{A_t}[x] in R^D.
HIDDEN FIELD z_t = (V_a m_t^a)_a in R^(H dh): the input of o. Output F(h)_t = O z_t = sum_a O_a V_a m_t^a(x).
Coded group: (Qhat, Khat, Vhat, Ohat), pattern Ahat, means mhat. u_ts = lhat_ts - l_ts: the coder's logit error.
dx = nu(h + d) - nu(h). A prime marks the displaced stream: A' = A(nu(h + d)). osc_t(u) = max_s u_ts - min_s u_ts.

## 2. Result 1: the exact split of the error field (IDENTITY; the algebra is a telescoping sum)

    E(x) = (Ohat Vhat - O V)[m(x)]  +  Ohat Vhat (mhat(x) - m(x))  =  E_ov(x) + E_pat(x)          (V acts head by head)
    I    = (Ohat Vhat - O V)[Dm]    +  Ohat Vhat D(mhat - m)       =  I_ov + I_pat,       Dm = m(x') - m(x).
No order, no size condition. E_ov is a linear readout of a feature field of the ORIGINAL group: the form E = L[psi] of
the synthesis (part B, last paragraph) with psi = m and L fixed by the coder. E_pat is not. The other order of the
telescoping puts the pattern error through the original matrices, O V (mhat - m); both are reported.
A further split of E_ov into (Ohat - O) z and Ohat (Vhat - V) m is legitimate only for a coder that keeps the gauge of the
head's hidden space (rounding, GPTQ). The lab's builder codes v and o in another gauge (`carto.py`, lines 620 to 625), and
there only the product has a meaning: my first pass read "kappa_o = +.9999, kappa_v = -.63" on the container, an artefact
of the gauge whose sum, .372, is right.
The original response has two paths (IDENTITY):
    G_t = O V E_{A_t}[dx]  +  O V (E_{A'_t} - E_{A_t})[x']  =  G_val + G_pat,
the gap of the positions a row reads, averaged by the clean pattern (linear in the gap), and the reweighting of the
context by the gap's own tilt. *Measured*: |G_val|^2 = .64 to .69 of |G|^2, |G_pat|^2 = .37 to .56, cross term -.01 to -.04
(five arms): two nearly orthogonal halves.

## 3. Result 2: THEOREMS R and R' (range and domain). OURS as statements; M1's theorem A holds the MLP case of R implicitly

THEOREM R. Hypothesis: the coded group's last matrix Ohat has rank r < D. U its column space, Pi the orthogonal projector
on U, Pi_c = 1 - Pi. Nothing else: any coder of q, k, v, any calibration, any refit, any row or column scales on the
factors (a row scale turns U into another subspace of the same dimension), any gap of any size, any weights. Then:
(R1) Fhat(x)_t is in U for every x and t, so Pi_c E(x) = -Pi_c F(x).
(R2) Pi_c I = -Pi_c G, Pi_c Ghat = 0, Pi_c e = -Pi_c g.
(R3) The least-squares map satisfies Pi_c P = Pi_c (S = <<G,G>> invertible): P has the eigenvalue 1 with multiplicity at
     least D - r; its other eigenvalues are those of its compression to U. With a scalar ridge lam: Pi_c P_lam =
     Pi_c S (S + lam)^-1, a matrix with no coder in it. The clean map Q has the same structure with the Gram of g.
(R4) With a = |Pi_c G|^2/|G|^2 (the RANGE DEFICIT): iota = a + iota_U, kappa = a + kappa_U, iota_U and kappa_U the same numbers
     for the part of I inside U. Hence iota >= a and kappa >= 1 - sqrt(Y (1 - a)).
(R5) The unexplained interaction n = I + P G lies in U: outside U a matrix map explains the interaction exactly.
Proof. Fhat(x)_t = Ohat zhat_t is in the column space of Ohat: (R1). (R2) is (R1) at two streams. (R3): Pi_c <<I,G>> =
-Pi_c <<G,G>>, so Pi_c P = Pi_c S S^-1 = Pi_c; in a basis adapted to (U, its complement) P is block triangular with the
identity on the complement; with the ridge, Pi_c <<I,G>> (S + lam)^-1 = -Pi_c S (S + lam)^-1. (R4): I = -Pi_c G + Pi I is an
orthogonal sum; <Ghat, G> = <Ghat, Pi G> <= |Ghat| |Pi G|. (R5): Pi_c n = -Pi_c G + Pi_c G = 0. QED.

Special case, THEOREM (weighted rank cut of the writer alone): if only o is coded, by the best rank-r approximation
under ANY metric C on its input, then Ohat = Pi O exactly (Pi the projector on the top r left singular vectors of
O C^(1/2)), so Fhat = Pi F as fields, P = Pi_c is an orthogonal PROJECTOR, n = 0, kappa = iota = a, chi = 1. Proof: the
weighted problem is the plain one for O C^(1/2), whose solution is Pi O C^(1/2). QED. The one class where "P is a
projector" (false on the MLP data, M1 section 5) is exactly true.

THEOREM R' (domain). Hypothesis: the coded v has a row space Rv smaller than R^D (rank r_v < D). Pi_v its projector.
Then the coded group's value path does not see the part of the gap outside Rv: Ohat Vhat E_B[(1 - Pi_v) dx] = 0 for any
pattern B. So the interaction contains, exactly, minus the original value-path response to that part,
    G_blind = O V E_A[(1 - Pi_v) dx],
and with b = <Pi G_blind, G>/|G|^2 (its part inside U, so that nothing is counted twice with a):
    kappa = a + b + kappa_rest,     kappa_rest = -<Pi (Ghat - G + G_blind), G>/|G|^2.               (IDENTITY)
a and b depend on the coder through two subspaces only. Proof: Vhat (1 - Pi_v) = 0. QED. (The same holds for the row
spaces of qhat and khat on the pattern path; not measured.)

Scope of R: every group whose last matrix is stored as a product of rank r < D: the lab's attention products below
2.75 b/w and MLP products below 2.44 b/w on the 0.6B (*computed* from 44 bits a word of 24 entries: r < D iff
bpw < (44/24) D (n + m)/(n m)); a neuron container that keeps fewer than D neurons (the 0.6B at .5 b/w, *estimated* about
770 of 3,072 for D = 1,024); any low-rank adapter; SVD compression. Not rounding, not GPTQ, not a neuron container
that keeps D neurons or more (the 1.0 b/w MLPs: down has rank 1,024, read). The trained recipe at .970 b/w has product
attentions: each of its attentions writes in about 360 directions of 1,024, and its row scales cannot change that count.

In words: a factored format is a projector of the stream on the way out and a projector of the context on the way
in. What it cannot write or cannot read of an inherited gap is lost whatever is done to the calibration.

## 4. Result 3: THEOREM A-att (the analogue of theorem A when the pattern is not coded). OURS as a statement

(i) Removal of heads. If Fhat keeps the heads outside a set Rm unchanged and deletes those of Rm, then E(x) =
    -sum_{a in Rm} O_a V_a m^a(x) for every x, and I = -G_Rm for every gap: theorem A (T1) word for word, heads for neurons:
    P = (S_r + S_rk) S^-1, a Wiener filter with spectrum in [0, 1] under hypothesis H, remainder at most kappa (1 - kappa) |G|^2.
(ii) Rank cut of v: a deletion of read directions (theorem R'); of o: a deletion of written directions (theorem R).
(iii) Any coder of o and v, of any size, with q and k untouched: E(x) = sum_a (Ohat_a Vhat_a - O_a V_a) m^a(x). T3 (additive
    error) then holds EXACTLY, not to first order in the weight error: the reader-writer is linear once the pattern
    is fixed, where the MLP's gate and up are not.
Proof: with A unchanged, mhat = m and E_pat = 0 in Result 1. QED.
Answer to "is there an analogue of theorem A": YES for every coder that leaves q and k alone, and stronger than the
MLP's. NO as a linear readout of an original field when q or k is coded: the exact statement is then Result 4.
*Measured* consequence: under rounding and under GPTQ the writer part of the attention's lost response is +.007 and
+.009 (0.6B), +.010 (SmolLM2), the size of the MLP's (+.008, +.010, +.004), chi .09 to .10: theorem B's "no lost response
in the mean" holds for the attention's writer.

## 5. Result 4: THEOREM T (the tilt). KNOWN UNDER ANOTHER NAME: exponential tilting (Esscher transform), the mean and
## covariance identities of an exponential family; the same lemma as the second reader's split of a KL change (his 4.1)

A row of a softmax is a Gibbs measure on positions. A change of its logits by u, whatever its cause and size:
    Ahat_ts = A_ts exp(u_ts) / E_{A_t}[exp(u_t)].                                                    (T1, IDENTITY)
For any vectors y_s:  E_Ahat[y] - E_A[y] = Cov_A(y, exp(u)) / E_A[exp(u)] = int_0^1 Cov_{A^tau}(y, u) d tau,   (T2)
A^tau the row tilted by tau u. Changes of logits ADD: the coded pattern at the displaced stream is the original pattern
at the clean stream tilted by
    lhat(x') - l(x) = u(x) + Dl + Du,     Dl = l(x') - l(x),     Du = u(x') - u(x).                    (T3)
This is the finite-displacement formula: ONE nonlinearity, one exponential; in logit space the coder's error, the
original's response to the gap and their interaction Du are exactly additive. With (T2):
    E_pat(x)_t = Ohat Vhat Cov_{A_t}(x_s, exp(u_ts)) / E_{A_t}[exp(u_t)]:
the coded attention is the original attention with importance weights exp(u) on the source positions: a deletion
with a SOFT mask on the units (head, source position), a mask that depends on the stream. That dependence is what
theorem A does not have.
Bounds (THEOREM; the first is sharp).
(T4) TV(Ahat_t, A_t) <= tanh(osc_t(u)/4). Proof: with B = {s: exp(u_s) > E_A exp(u)}, TV = Ahat(B) - A(B); the odds of B are
     multiplied by at most c = exp(osc), and p c/(p c + 1 - p) - p is largest at p = 1/(1 + sqrt(c)), where it is
     tanh(ln(c)/4). QED. So |E_pat,t| <= 2 rho ||Ohat Vhat|| tanh(osc_t(u)/4), rho the radius of the normalised stream: the
     pattern error is BOUNDED whatever the logit error; a polynomial in u is not. *Measured*: no violation on any
     row of any pass (largest TV minus bound: -7e-6).
(T5) |E_Ahat[y] - E_A[y]| <= sup_tau sd_{A^tau}(u) sqrt(tr Cov_{A^tau}(y)). A one-hot row has both factors equal to zero.
(T6) Odds: log(Ahat_ts/Ahat_tr) = log(A_ts/A_tr) + u_ts - u_tr. Every row is a small decision with a margin, the same
     object as the top-1 at the output (T7 of the synthesis).
(T7) RADIUS. KNOWN UNDER ANOTHER NAME: zeros of a partition function in a complex field (Lee and Yang); the poles of
     the logistic function. Z(tau) = E_A[exp(tau u)] has no zero in the strip |Im tau| < pi/osc(u), so every tilted moment
     is analytic in the disc |tau| < pi/osc(u); for a row of two positions with log-odds Lo the radius of the Taylor
     series at tau = 0 is exactly sqrt(Lo^2 + pi^2)/|u_1 - u_2|. Proof: for tau = alpha + i beta the terms A_s exp(tau u_s) have
     arguments beta u_s inside an interval shorter than pi, so they lie in an open half-plane and their sum is not zero;
     for two points Z = (1 - p) + p exp(tau Du) vanishes at tau Du = Lo + i pi (mod 2 i pi). QED.
     Consequence: an expansion at the clean point, of ANY order, represents the coded pattern at the displaced stream
     only where the oscillation of the total logit change (T3) is under pi on the row (sufficient), and for a
     balanced pair it diverges beyond pi. An MLP's gate has the same poles (SiLU); what differs is the size of the
     displacement in the units of the nonlinearity, which I measured for attention only.

## 6. Result 5: the pattern part of the interaction (IDENTITY, then APPROXIMATIONS, with what held)

Exactly:  I_pat,t = Ohat Vhat { (E_Ahat' - E_A' - E_Ahat + E_A)[x]  +  (E_Ahat' - E_A')[dx] }.
At the bilinear order (first order in the coder's logit error times first order in the gap; APPROXIMATION, drops
third-order terms, legitimate inside the radius of T7 only):
    I_pat,t ~ Ohat Vhat { Cov_A(x, Du)  +  kappa_3,A(x, u, Dl)  +  Cov_A(dx, u) }.
(alpha) the coded q and k misread the gap; (beta) the gap moves a pattern whose susceptibility the coder has changed;
(gamma) the pattern error carries the gap of OTHER positions to this one.
(gamma), FORMULA. gamma_t = W sum_s (Ahat - A)_ts dx_s. If the gap is the same on all the positions a row reads, gamma = 0. If
    it is independent from position to position, -<gamma, G_val>/|G_val|^2 = 1 - <Ahat_t, A_t>/<A_t, A_t>: the value path
    loses response when the coded row spreads its weight, gains when it concentrates it on the positions that
    carry a gap. With position 0 restored (dx_0 = 0) the sums run over s >= 1: a coded row that takes weight OFF
    position 0 carries MORE of the gap. gamma_t is a linear functional of the gap FIELD that is not a function of
    G_t: it is the referee's counterexample (a part of I linear in the gap and outside the span of G), and it needs
    one state the MLP theory never used: the correlation of the gap ACROSS POSITIONS. *Measured*: the coherence
    |E_A dx|^2 / E_A |dx|^2 is .24 (container): the gap is mostly incoherent across the positions a row reads.
(beta), THEOREM for a row of two positions (log-odds Lo), exact: under a shrink 1 - lam of its logits the coded row
    answers a small logit change (1 - lam) v((1 - lam) Lo)/v(Lo) times the original, v(L) = sigma(L) sigma(-L); to first
    order its lost response is lam (1 - Lo tanh(Lo/2)): positive for a top weight under .824, NEGATIVE above. Under a
    zero-mean logit noise of variance s2 the same row's response changes by s2 v''/(2 v) = s2 (1 - 6 v)/2: LOST for a
    top weight under .789, gained above. Proof: derivative of (1 - lam) v((1 - lam) Lo) at 0 with v'/v = -tanh(Lo/2);
    v'' = v (1 - 6 v). QED. Not tested row by row. *Measured*: 26 % of the 0.6B's rows have a top weight above .824,
    62 % above .5.
The head norm (LEMMA; KNOWN: the rotation of T4, at the level of a head). When q and k pass through a norm, a coder
    acts on their directions: lhat = cq ck l + noise, cq, ck the cosines between coded and original normalised
    queries and keys, if the error directions are uncorrelated with the partner's vectors. An unbiased error of
    relative energy delta before the norm gives cos = (1 + delta)^(-1/2): a shrink of the logits at first order in the
    error's VARIANCE. *Measured* under rounding 3 bits: 0.6B slope .951 for cq ck .963 (per head, median gap .020);
    SmolLM2, no head norm, slope .998.
Position 0 (IDENTITY for the first sentence). With the stream's position 0 restored, G_val,t = O V sum_{s>=1} A_ts dx_s: a
    row that sits on position 0 carries nothing of the gap. *Measured*: over (head, row), the rank correlation of the
    row's value-path response energy with (1 - A_t0)^2 is .89 (median over blocks; at least .31 in 27 of 27), .87 on
    SmolLM2 (28 of 31 above .30); the mean weight on position 0 is .53 and .50. The massive norm matters twice: under
    the pre-norm an additive gap d_0 rotates x_0 by |d_0|/|h_0|, hundreds of times less than another position, so
    position 0 is a FIXED key and value for every later group unless a coder makes a RELATIVE error on the few early
    groups that write it; and a calibration that counts tokens gives its key one token's weight in a window. In an
    object where position 0 is not restored (the served one), dx_0 enters every row of every head of every later block
    with weight A_t0, the same vector at every position: a channel of rank one across positions with energy gain
    sum_t A_t0^2, which no per-token D x D table contains. Not measured here.

### 6b. The classes of coder for attention, on one page
| coder | exact statement | lost response kappa | what a map on G leaves | status |
|---|---|---|---|---|
| heads removed, the rest untouched | I = -(removed heads' response) | the removed heads' share of the response (Wiener filter under H) | at most kappa (1 - kappa) \|G\|^2 | THEOREM A-att; not measured (no heads container on disk) |
| rank cut of o alone, any metric | Fhat = Pi F | a, and chi = 1 | nothing | THEOREM R, special case |
| any coder whose o has rank r < D | Pi_c I = -Pi_c G | a + kappa_U; a = .21, .24 *measured* | nothing outside U | THEOREM R; E1, E3 |
| any coder whose v has rank r_v < D | the value path is blind outside Rv | adds b = .14, .15 *measured* | | THEOREM R' |
| additive error on o and v (rounding, GPTQ) | E = DW[m], linear at any size | none in the mean: +.007 to +.010 *measured* | a kernel on the context-mean increments | THEOREM A-att (iii) with "unbiased" as in T3 |
| rank cut of q and k | a tilt; the logits shrink (slope .97 with a head norm, .92 without) | pattern part +.084, +.117 *measured* | bounded by tanh(osc/4) | THEOREM T + OBSERVATION |
| rounding of q and k | a tilt by a zero-mean noise (plus a shrink under a head norm) | +.035, +.021 *measured*: the order of the error's variance | | two-position THEOREM + OBSERVATION |
| GPTQ of q and k | a tilt whose error is systematic on position 0 | -.058 *measured*: a gain | a part along the gap, +.005, outside the span of G | OBSERVATION |

## 7. Checks

### 7.1 Theorem R on the stored maps (disk; `code/e1.py`, `out/e1.txt`, `out/e1_s.txt`; sealed E1)
`rot/fit/one1.pt` (the ridge maps P = -Zp of the 0.6B's 1.0 b/w container, 20 train windows of 1,024) against the coded o
of `theory7a/w/Q06`. Rank of the coded o: 360 in every block (my 372 was the budget formula without the row scales:
E1a fails its number). Index |C - C'|/|C + C'| of the compression C of P:
| compression | 0.6B, 27 groups | SmolLM2 (`s_one1.pt`, rank 240 of 960, not sealed), 31 groups |
|---|---|---|
| to the complement of U (664 dimensions) | median 8e-5, largest 3.1e-4 | median .0027; under .01 in 27; .045 to .104 in 4 |
| to U | .51 | .72 |
| MLP map of the same block, same complement | .54 | .52 |
Eigenvalues of the symmetric compression on the complement: inside [.14, .994] (0.6B), mean .867; mean on U .395. With
D - r = 664, the whole spectrum's mean is .648 x .867 + .352 x .395 = .70, the .700 M1 read. E1b, E1c, E1d hold. The four
SmolLM2 groups that fail are the four with the weakest ridge (eigenvalues from -.37 to 1.59): float32 noise through an
ill-conditioned inverse is my reading, not verified. The CLEAN map Q of the same file has the same structure (R3,
`out/e1q.txt`, not sealed): symmetric on the complement to 8e-5 (largest 2.1e-4), .55 inside U; its mean eigenvalue is
.823 on the complement and .318 on U. So "P above Q" in attention (.700 against .645) is, on 65 % of the directions,
a difference between two ridge shrinks and not a property of the coder.

### 7.2 The container, exact split and the two deficits (`out/att_q_one1.json`, `att_s_one1_v1.json`; sealed E3, E5)
| | kappa | iota | chi | writer part | pattern part | a | b (in U) | rest | (a + b)/kappa | a from the original alone | a, synthetic gap | best a at this rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.6B 1.0 b/w | .440 | .525 | .847 | .372 | .084 | .209 | .138 | .099 | .77 [.67, .88] | .147 | .250 | .068 |
| SmolLM2 1.0 b/w | .472 | .584 | .835 | .363 | .117 | .236 | .145 | .085 | .82 [.64, 1.08] | .147 | .330 | .054 |
- Gate E3a: |Pi_c Ghat|^2/|G|^2 at most 1e-11. The reproduction of M1's .446, .530, .843 on other windows: .440, .525, .847.
- E3b KILLED: a/kappa = .46 (0 group of 27 above .6). The range deficit alone is under half.
- Found after: the writer part is a + b within .014 (0.6B, median of kappa_ov - a - b): the reader-writer's whole lost
  response is the two subspaces. Ranks read: o 360, q 360, v 264, k 264 (0.6B); o 240, q 240, v 120 (SmolLM2). The coded
  v cannot read .74 (0.6B) and .87 (SmolLM2) of the gap's energy.
- E3c holds: a >= a* in 27 of 27, rank .93, a - a* = .058 (the coded factors add noise directions to U). Rank of a with
  kappa over groups: .91; of a* with kappa: .90.
- E3d: with a random gap of the true norm, |a_synth - a| = .049, a_synth above in 26 of 27, rank .78: my line (it does
  not tabulate) fails; the range deficit tabulates to .05 on the 0.6B (.078 on SmolLM2). The WHOLE kappa does not:
  .60 with the synthetic gap for .44, rank .53.
- The response's Gram has an effective rank of 45 and the clean output's of 14 (0.6B): the best rank-360 subspace
  for the response would leave a = .07; the builder's, fitted on the clean output, leaves .21.
- E5b holds (writer part at least half of kappa in 27 of 27: .81). E5a fails: the pattern part's chi is .61 (under .5
  in 4 groups of 27), so on a container the pattern part too looks like a projection.
- A matrix map explains at least a/iota = .40 of |I|^2 exactly (R5); the journal reads .80 to .85 in all at .5 b/w.

### 7.3 The regime of the pattern part (sealed E4, A1, A3, A5)
Share of rows (t >= 16, all heads) whose logit change oscillates by more than pi on the row's support (positions with
at least .01 of either pattern), and what goes with it:
| arm | coder's error u | gap's own tilt Dl | both | slope of lhat on l | cq ck | sink weight, coded | entropy, coded - original | entropy, displaced - original |
|---|---|---|---|---|---|---|---|---|
| 0.6B container 1.0 | .064 | .372 | .46 | .973 | .941 | .528 to .533 | -.045 | +.21 |
| 0.6B rounding 3 | .012 | .473 | .57 | .951 | .963 | .528 to .526 | +.106 | +.18 |
| 0.6B GPTQ 3 | .065 | .239 | | .986 | .992 | .528 to .353 | +.438 | -.23 |
| SmolLM2 rounding 3 | .005 | .634 | .71 | .998 | .978 | .499 to .507 | -.008 | +.41 |
| SmolLM2 container 1.0 | .060 | .538 | | .918 | .957 | .499 to .553 | -.006 | +.45 |
- E4a holds (no violation of the bound). E4b KILLED: the coder's error is beyond pi on 6 % of rows, not 30 %. What is
  beyond pi is the gap's own tilt. So an expansion in the CODER's error is legitimate; an expansion in the GAP is not.
  This matches the record: "at a quarter of the displacement it is right to 1 to 3 %" (journal 210).
- E4c holds weakly (per head, |slope - cq ck| = .038 on the container, .020 under rounding, correlation .35): the
  cosines give the level of the shrink, not the head-by-head values. A1 fails its .01.
- A3 holds: no head norm, no shrink (SmolLM2 slope .998). A5 KILLED: the container's pattern is SHARPER than the
  original in 22 blocks of 27, not flatter; its sink clause holds (.018).
- The gap itself flattens the original pattern on four arms (slope of displaced on clean logits .76 to .82,
  entropy +.18 to +.45) and sharpens it on the GPTQ arm (-.23).
- Post hoc, disk (`theory10/v5/d_cvr.csv`, unclamped groups): the second order at the clean point gives the attention's
  memory c too LOW on 23 arms of the 24 that have attention groups, by .03 to .09 on the 0.6B's 3-bit and container
  arms (.02 to .03 on SmolLM2's) where the MLP's miss is .002 to .02; the energy r2 is no worse than the MLP's. Consistent with a bounded tilt (the polynomial
  overstates the decorrelation); not a sealed line.

### 7.4 The signs (sealed A2, A4, C1 to C6, D1 to D5; asked by the main session at 22:23, journal 257)
Exact split, medians:
| arm | kappa | writer | pattern | pattern part on the value path | formula 1 - <Ahat,A>/<A,A> | pattern part on the pattern path | MLP's kappa |
|---|---|---|---|---|---|---|---|
| 0.6B rounding 3 | +.042 | +.007 | +.035 | +.010 | +.025 | +.058 | +.008 |
| SmolLM2 rounding 3 | +.031 | +.010 | +.021 | +.013 | +.028 | +.025 | +.004 |
| 0.6B GPTQ 3 | -.048 | +.009 | -.058 | -.104 | -.101 | +.026 | +.010 |
| 0.6B container 1.0 | +.440 | +.372 | +.084 | +.091 | +.136 | +.204 | +.279 |
| SmolLM2 container 1.0 | +.472 | +.363 | +.117 | +.142 | +.193 | +.272 | +.349 |
(The two "on the path" columns are -<I_pat, G_x>/|G_x|^2 with the pattern error through the ORIGINAL o and v.)
ROUNDING. A2 holds: the pattern part carries 86 % of the attention's lost response; the writer carries the MLP's
size. A4 KILLED: without a head norm the attention still loses 7.9 times the MLP's median. Two exact
counterfactuals on the 0.6B (each head's logits contracted by its own regression slope; the coder's logit error with
that regression removed): the shrink alone gives +.010, the noise alone +.016, and they add up (rank .994 with the
pattern part). So the loss under rounding is mostly the softmax's second order under a zero-mean logit noise (row
variance .13 to .15 nat^2), on the pattern path (+.058 of a path that holds .41 of the response); Qwen3's head norm
adds a shrink worth about a third. Both are of the order of the error's variance: this is the ratio 4.8 between 3
and 4 bits. The two-position formula of section 6 gives the sign rule (lost under a top weight of .79) and the order
(s2/4 at most); it was not checked row by row.
GPTQ. C2 holds: the gain is in the pattern part (24 groups of 27), the writer part is +.009. It sits on the VALUE
path (-.104), not on the pattern path (+.026), and the formula written before gives -.101: the coded rows put more
weight on the positions that carry a gap. Cause read on the patterns: the coded pattern's weight on position 0 falls
from .53 to .35 (27 blocks of 27 flatter, entropy +.44), by .30 to .39 in blocks 19 to 24; over groups the fall ranks
.78 with the pattern part's kappa and .91 with the first-order transport term (gamma). The pattern-weighted slope of the
coded logits is .86 where the plain slope is .986: GPTQ keeps the logits on average and loses them where the weight
is.
  The same reading, on disk (`out/d14.txt`, sealed D1 to D5 before reading): the stream is h + s d; kappa of GPTQ's
  attention is -.028 at s = 1 and +.033 at s = -1 (above in 27 groups of 27 on the 0.6B, 25 on the 1.7B), +.002 and
  +.021 at s = +-.25, its odd part linear in s (ratio 3.35 and 3.88 for 4): the gain along the real gap is a loss
  against it. D1 holds on the 0.6B and half on the 1.7B (kappa(-1) positive in 15 groups for 20 asked), D2 holds, D4
  and D5 hold (rounding and the MLPs keep their sign). But the SAME asymmetry, kappa(-1) > kappa(+1), is in every arm and
  type (containers .54 against .45; MLPs under rounding .010 against .007): it is a property of the gap, which is
  not symmetric, and GPTQ's attention is the one place where it is large enough to change the sign.
THE PART ALONG THE GAP. C4's first clauses hold: under GPTQ <I, d>/|d|^2 = +.0049 (23 groups of 27), and the pattern
part carries 99 % of it (writer +.0003). D3 KILLED: it is ODD in s (same sign at s = 1 and -1 in 4 groups of 27), a
term b (s d) with b about +.005 at s = 1 and +.002 at s = -1. Inside or outside the span of G: for the MLPs the part
along the gap is the lost response times the original's opposition, -kappa <G, d>/|d|^2: +.0013 for +.0011 read under
GPTQ, +.022 for +.014 on the container: inside. For GPTQ's attention the same product is -.0005 and the reading is
+.0052: OUTSIDE, ten times larger, opposite sign. So CRIT's conjecture C3 (a coherent part of the interaction along
the gap, a few thousandths a group, on the 0.6B's GPTQ arm) is read in the attention groups and not in the MLPs.
Its mechanism is not established here (candidate: the weight a row gives to its own position rises when position 0
loses weight, and the reader-writer passes the token's own gap).
WHAT FELL. C1: the shrink is not "absent on the clean stream" under GPTQ: pattern-weighted, lam is .113 clean and
.148 displaced (larger at the displaced stream in 19 blocks of 27, asked 22), four times rounding's .029. C3 KILLED:
"the pattern part is minus lam times the head's temperature field" gives kappa_pat with a rank of .10 under rounding
(sign 20 of 27, size a fifth) and -.48 under GPTQ (sign 5 of 27). C5's second clause KILLED on GPTQ (the field is along
+G there). C6 fails (.021 for a line of .013). The temperature field explains the shrink counterfactual (cosine .98)
and the shrink is the smaller half.

### 7.5 The sink, and the value-path formula on six arms (sealed F1 to F3 at 23:10; `out/judge_run3.txt`)
| arm | key of position 0, cosine coded/original | keys of the other positions | coder's logit error on position 0 minus the row's other positions (nat) | weight on position 0, change | formula | value path, measured | rank over groups | attention's kappa |
|---|---|---|---|---|---|---|---|---|
| 0.6B GPTQ 3 | .896 | .997 | -1.10 | -.157 | -.101 | -.104 | .96 | -.048 |
| SmolLM2 GPTQ 3 | .951 | .998 | -.13 | -.024 | -.003 | -.019 | .79 | +.002 |
| 0.6B rounding 3 | .972 | .987 | -.08 | -.025 | +.025 | +.010 | .75 | +.042 |
| SmolLM2 rounding 3 | .988 | .990 | +.01 | -.008 | +.028 | +.013 | .67 | +.031 |
| 0.6B container 1.0 | .9995 | .977 | +.34 | +.018 | +.136 | +.091 | .77 | +.440 |
| SmolLM2 container 1.0 | .993 | .978 | +.36 | +.029 | +.193 | +.142 | .38 | +.472 |
- F1 holds: under GPTQ the key of position 0 is the worst coded key (below the others in 27 blocks of 27; 31 of 31 on
  SmolLM2) and the sink's logit is too low by 1.1 nat (negative in 25 blocks of 27). The calibration gives that key
  the weight of one token in a window; the builder's metric gives it 89 to 90 % and keeps it best (.9995).
- F2 holds: on SmolLM2 the same miscoded key costs .13 nat only, the sink keeps its weight (-.024), and the attention's
  kappa has no sign (+.002, negative in 15 groups of 31; pattern -.002, writer +.005, MLPs +.008). The formula has the
  measured sign (-.003 for -.019). So the flip is a matter of size: a sink weight down by .16 gives -.048, down by .02
  gives zero.
- F3 holds: the formula ranks the groups (.67 to .96 on the five sealed arms but SmolLM2's container, .38).
- The candidate for the part along the gap: the weight a row gives to its own position goes from .075 to .098
  under GPTQ on the 0.6B and ranks .53 with the pattern part of <I, d> over groups; no such relation on the other
  arms (-.50 on the container, -.05 on SmolLM2's GPTQ, where the part along the gap is +.0003). Not established.

## 8. What it changes for the compass, and what it costs

f(targets, existing, KL, top-1) = optimum needs, for the attention half of the groups, the response of a coded
attention to an inherited gap. What this note makes of it:
1. Factored formats (products, low rank, removed heads). The lost response is kappa = a + b + rest. a and b are fixed by
   two subspaces of the format and by the ORIGINAL model's response: .35 of .44 (0.6B), .38 of .47 (SmolLM2). a alone:
   from the original's clean output Gram and the rank, .147 for .209, rank .93 over groups; with a synthetic gap,
   within .05. So the rank of each attention writer can be scored for every rank at once from two D x D Grams of the
   original a group: no coded pass, no fit. b with a synthetic gap: not measured.
2. The fitted surrogate (v1, F, v4) in attention: D - r of the D left directions of its map are fixed by theorem R
   (65 % of the numbers on the 1.0 b/w container, 82 % at .5 b/w by the same count); only the r x D block inside U
   needs a probe. Fewer numbers to fit from the same windows; whether the KL score moves is not tested.
3. Additive coders (rounding, GPTQ). The writer part behaves as an MLP. The pattern part has a sign that the MLP
   theory cannot give, and its value-path half is read from the coded and original patterns at the CLEAN stream:
   one clean pass of the coded q and k (two matrices of four, no gap, no assembly). The pattern-path half is not
   tabulated: it needs the gap's tilt, which is outside any expansion.
4. The anchor. In attention the gap's own logit change is beyond the radius of convergence on a quarter to two
   thirds of the rows at t = .15 to .5. A predictor built from derivatives at the original model (a gradient at the
   clean point, a first- or second-order map) is outside its domain there whatever its order. Either the anchor is
   the assembled stream (the second reader's strongest rival) or the formula is finite (the tilt).
5. Two state variables the propagation law does not carry: the correlation of the gap across positions (the
   attention averages it away or not), and position 0 (a row on the sink carries no gap; a coder that moves the
   sink's weight changes the sign of the response).
6. A design question the theorem opens and does not close. By M2's criterion (a block that answers less contracts
   more iff (2 - kappa) b > -2a) a lost response LOWERS the gap's energy on these models. So the range deficit may be a
   benefit, and the best U for the response (a = .07) may be the wrong one for the KL. Experiment 1 decides.
Against the one criterion: at a cost below assembling, does a choice made with this have a lower regret than the
plain sum, the stream target, the real gradient at the anchor? NOT TESTED, and I claim nothing. What exists is a
zero-coded-pass score for one family of choices (the rank and the subspace of attention writers), with its accuracy
on the response (.05 to .06), not on the KL.

## 9. The sealed lines, counted

Five files, each hashed (`shasum -a 256`, local, no outside stamp) before the arrays it names were read; what had been
seen is written at the top of each.
| file, time | holds | fails | of which killed |
|---|---|---|---|
| PREDICTIONS.md, 22:07 (a53bb62d) | E1b, E1c, E1d, E3a, E3c, E4a, E4c, E4d, E5b | E1a (360 for 372), E2a, E2b (0.6B), E3b, E3d, E4b, E5a | E3b, E4b; E3d's own kill line fires (.049) |
| PREDICTIONS-2.md, 22:11 (0465a8f2) | A2, A3 | A1 (.020 for .01), A4, A5 | A4, A5 |
| PREDICTIONS-3.md, 22:25 (3a3621b3) | C2, C4 (first clauses) | C1, C3, C5 (second clause), C6 | C3, C5 on GPTQ |
| PREDICTIONS-4.md, 22:47 (9e63858f) | D1 (0.6B), D2, D4, D5 | D1 (1.7B, second clause), D3 | D3 |
| PREDICTIONS-5.md, 23:10 (ce7aa2eb) | F1, F2, F3 | | |
What holds: the theorems and their gates (range, the bound, the sink identity), the place of the lost response
(writer or pattern), the direction of GPTQ's asymmetry. What fails: nearly every size I guessed for the pattern
part, and two mechanisms (the head norm as the cause; the temperature field as the predictor). The last file was
written after the mechanism had been seen on one arm; its lines are confirmations on other arms and other fields.

## 10. What does not hold

- "An attention container's lost response is mostly its writer's range": 46 %. With the reader's domain it is 77 to
  82 %, and that second term was found after the first line was killed.
- "Attention containers are a projection class" as a statement about the pattern: chi of the pattern part is .61
  and of the writer part .83; the class is the writer's.
- A scalar or a matrix on the group's output cannot hold the value-path term (gamma): it is a functional of the gap at
  OTHER positions. The stored maps catch it only as far as the gap is correlated across positions.
- The temperature model lhat = (1 - lam) l + noise as a predictor of the interaction: killed (C3). The noise is the
  larger half and GPTQ's "noise" is not noise (it is the sink).
- The formula 1 - <Ahat,A>/<A,A> is exact on GPTQ and 1.4 to 2.5 times too large on the four positive arms: the gap is
  not fully incoherent (coherence .24) and I did not weight the rows by the energy they carry.
- "The part along the gap is a level created by the gap" (even in s): it is odd.
- Theorem T gives no small table: the pattern path's response needs, row by row, the joint law of (l, u, Dl, x).
- E1 on SmolLM2: 4 groups of 31 fail the symmetry at the .05 level.

## 11. What I could not check

- No KL, no top-1: every number here is on the response of a group, not on the outputs.
- The .5 b/w containers (their weights are not on disk): the count 1 - r/D = .82 for the atom and the domain deficit
  there are *computed* from the budget, not read.
- The 1.7B, Llama, Pleias: not loaded. No family never opened.
- Validation windows: my passes use 8 train windows of 512; M1's three numbers on 32 validation windows are
  reproduced within .006.
- The two-position theorems of section 6 row by row; b with a synthetic gap; the row spaces of qhat and khat.
- Whether the four failing SmolLM2 groups of 7.1 are numerical.
- Why GPTQ's attention has a part along the gap; I name a candidate only (7.5). That a GPTQ which weights position 0
  keeps the sink: not run.
- The served object (position 0 not restored, block 0 coded): the rank-one channel of section 6 is a derivation.
- The d_cvr reading of 7.3 is post hoc and excludes clamped groups (2 to 31 attention groups an arm).
- Prior art: no web search was made by me. "OURS" on theorems R, R' and A-att means "not in the five audits of
  `priorart/`", which did not look for them; a low-rank layer writing in its column space is elementary and surely
  noted somewhere for the SIGNAL; its use on the response to an inherited error I did not find in the lab's files.

## 12. Addendum, 00:20: the midnight incident, and two facts from the main session

THE INCIDENT (the shared Python environment emptied at 00:00, restored at 00:03). Every pass of mine returned 0. All
numbers of this note were computed BEFORE the rebuild but two things: the third-series pass of SmolLM2's container
started at 23:58:01 and ended at 00:01:58, across the incident; it returned 0, wrote its 62 groups and 147 fields, and
its kappa equals the first-series pass of 22:23 to 0.0 on every group, so it did not fail on a late import (its new
fields, the sink row of table 7.5 for that arm, come from that pass). And `code/marg.py` and the last table below ran
after the rebuild, with the system's Python, which the incident did not touch (as did every `judge` script). My lock
was released at 00:01:58; nothing of mine holds a CPU slot.

FACT 1 (the 3-bit lead's blind arm: with the true interaction in attention only the law is at +1.3 %, in MLPs only at
-13.1 %; the share along the carried gap moves v4 from -11.1 to -2.8 %). It agrees with 7.4 and 7.5 on other windows and
another calibration seed: under GPTQ the part along the gap is 99 % in the attention's PATTERN part and outside the
span of G, and the MLP's is inside (-kappa <G, d>). What would make that term probe-free, post hoc, one model
(`out/att_q_g3i0.json`): over the 27 groups the pattern part of <I, d>/|d|^2 ranks -.67 with the change of the weight on
position 0 and -.69 with the sink's logit error, and "b = .040 x (sink weight lost)" explains .41 of its variance; on
SmolLM2, where the sink loses .024 instead of .157, the term is +.0003 instead of +.0050. The sink weight lost is read
on ONE clean pass of the coded q and k (no gap, no assembly), and the sink's logit error from the coded key of one
position. So the candidate is: b_k = c x (weight the coded pattern takes off position 0 at the clean stream), c about
.03 to .04 on the 0.6B. Not sealed, not tested on another seed; the constant is one model's.

FACT 2 (at an existing sub-1-bit model an attention group's marginal damage in context is 3.07 times its single KL, an
MLP's .53). Does the range theorem predict it? NO. What it predicts is at the group's output, and there the
direction is the other one. *Computed* on disk (`code/marg.py`, `out/marg.txt`; the raw containers of
`theory10/direction/d`, 32 windows, token-normalised; medians over groups): coding group k in context moves the stream
after it from d + G to d + G + E(h + d), so its marginal energy over the energy it injects alone is
    mu = r2 + 2 <d, e1>/|e|^2 + 2 <G, e>/|e|^2 + 2 <G, I>/|e|^2,     the last term = -2 kappa |G|^2/|e|^2.
| arm | type | r2 | 2<d,e1> | 2<G,e> | 2<G,I> | mu |
|---|---|---|---|---|---|---|
| 0.6B 1.0 b/w | attention | .90 | +.12 | +.94 | -1.52 | +.34 |
| | MLP | .68 | +.18 | +1.05 | -1.40 | +.43 |
| 0.6B .5 b/w | attention | .87 | +.07 | +1.32 | -2.17 | -.04 |
| | MLP | .57 | +.23 | +1.45 | -1.83 | +.19 |
| 1.7B 1.0 b/w | attention | .96 | +.06 | +.87 | -1.65 | +.13 |
| | MLP | .64 | +.11 | +.97 | -1.20 | +.36 |
| 0.6B rounding 3 | attention | 1.05 | +.08 | +.09 | -.19 | +1.10 |
| | MLP | .96 | -.02 | +.01 | -.05 | +.90 |
| 0.6B GPTQ 3 | attention | 1.19 | +.04 | -.26 | +.08 | +1.04 |
| | MLP | 1.11 | +.04 | +.06 | -.14 | +1.08 |
On the containers mu is under 1 in 27 groups of 27 for BOTH types, and the attention's is the smaller on three arms
of three: the lost response (of which the range deficit is half) takes back more energy than the group's own error
brings. Two things the theorems do give, neither of which is the 3.07: (a) the attention's own error keeps its energy
in context (r2 .87 to .96) where the MLP's falls (.57 to .68): outside U the error is -Pi_c F at the displaced stream,
it gains |Pi_c G|^2 instead of shrinking as the removed neurons' activations do; (b) the lost-response term is of one
size for the two types. So an attention's marginal energy at its own output is .3 of its single energy or less, not
3. If the 3.07 is a KL at the end of the network, the asymmetry is made DOWNSTREAM of the group (how the later
blocks receive each type's error, or what the model's training did to the groups after it), or in the denominator
(an attention coded alone in the original model may be the one that is cheap). I cannot tell which from my arrays.
What would tell: the same four terms at that model, with the group's single KL and its error energy side by side.
The off-container rows are the opposite case: under rounding and GPTQ mu is about 1 for both types (1.10 and .90;
1.04 and 1.08).
