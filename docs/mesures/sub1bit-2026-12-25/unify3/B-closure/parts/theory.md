## 1. State variables and their exact evolution

Notation as SYNTHESIS A.1. One group k: clean stream h entering, h' = h + g leaving, coded stream hhat = h + d.
<x, y> sums over tokens (position 0 out) and channels. F, Fhat = F + E the group and its coded version;
G(d) = F(h + d) - F(h); e = E(h); I = E(h + d) - E(h). Two scalar least squares:
    e = -q g + eps,  <eps, g> = 0        (q: the group's own coherent loss on its clean write)
    I = -kappa G + n,  <n, G> = 0        (kappa: the lost response)
    xi = eps + n                         (the residual source at the displaced stream), r2 = |xi|^2 / |eps|^2.
Clash to keep in mind: this q is the scalar part of the journal's Q; M2 writes Q for the clean error energy, here
Qc = |e|^2/|h'|^2.

### 1.1 Polar form of the gap (IDENTITY, OURS as a choice of variables)

Token by token, hhat = (1 - a)(h + u) with u orthogonal to h: a = -<d, h>/|h|^2 is the AMPLITUDE DEFICIT of the stream,
u = (d + a h)/(1 - a) its ANGULAR gap. Moments: a (pooled), T = |u|^2/|h|^2 (pooled; tan^2 of the angle to the clean
stream), and R = |d|^2/|h|^2 = a^2 + (1 - a)^2 T (exact token by token).
LEMMA (KNOWN: pre-norm, M2 T1, arXiv 2609.11716): every group and the head read nu(hhat) = nu(h + u). The amplitude a
is read by nobody. So: G, I, n, xi and the KL are functions of u alone, and R is the wrong energy by the term a^2.

### 1.2 The exact step (IDENTITY)

Fhat(h + u) = g + v, v = G + e + I = (1 - kappa) G - q g + xi. Then
    hhat' = (1 - a) h' + r,     r = (a - q) g + (1 - a) u + (1 - kappa) G + xi,
    a' = a - <r, h'>/|h'|^2,    (1 - a') u' = r - <r, h'> h'/|h'|^2        (token by token).
The source of angular gap that a group injects coherently is (a - q) g: its own coherent loss MINUS the deficit it
inherits. Two zeroth orders are the two ways of making it vanish: a = q = 0 (an unbiased coder on a faithful stream),
or q = a (a group thinned exactly as the stream it writes into).

### 1.3 Moment equations (IDENTITY, pooled, a taken as one number a group; every term kept is named)

With omega = <g, h'>/|h'|^2 (the write's share of the next stream), eta = |h'|^2/|h|^2 - 1, phi_p = |g_perp|^2/|h|^2
(g_perp: the part of g orthogonal to h'), rho = |G|^2/|u|^2, chi = <u, G>/|u|^2, psi = |eps|^2/|h|^2:
 (A)  a' = (1 - omega) a + omega q  - [ (1 - a) <u, g> + (1 - kappa) <G, h'> + <xi, h'> ] / |h'|^2
 (T)  (1 - a')^2 (1 + eta) T' = (a - q)^2 phi_p + [ (1 - a)^2 + 2 (1 - a)(1 - kappa) chi + (1 - kappa)^2 rho ] T + r2 psi
                                + C1 + C2 - (radial part of the cross terms),
      C1 = 2 (a - q) [ (1 - a) <g, u> + (1 - kappa) <g, G> + <g, n> ] / |h|^2     (the mismatch against the gap already there)
      C2 = 2 <xi, (1 - a) u + (1 - kappa) G> / |h|^2                              (the journal's dropped term, point 210)
Reading of (A): a leaky integrator of the groups' own losses, q_k weighted by the write share, diluted by the clean
writes that follow; M2's conjectured second moment, now with its weights. Reading of (T): transport by the THINNED
response (1 - kappa) G, an incoherent source r2 psi, and a coherent source (a - q)^2 phi_p.

### 1.4 The zeroth order of a thinned network in closed form (THEOREM, elementary; OURS)

Writers W_0 = h_0 (the embedding, and any uncoded group), W_k = g_(k-1); q_0 = 0; Gam_ij = <W_i, W_j> the Gram of the
CLEAN writes (one pass of the original model). The static thinned stream h_N - sum_k q_k W_k has
    a = q' Gam 1 / 1' Gam 1 = E_Gam[q],        T_c = (q - a 1)' Gam (q - a 1) / (1' Gam 1 (1 - a)^2) = Var_Gam(q)/(1 - a)^2.
Proof: |h_N|^2 = 1' Gam 1, <d, h_N> = -q' Gam 1, |d|^2 = q' Gam q, and T = (R - a^2)/(1 - a)^2. Hypothesis: pooled a (token
by token the same holds with the token's own Gram).
Consequences. (i) A uniform thinning of EVERY writer is invisible; what is seen is the Gam-variance of the loss across
writers, the embedding and the uncoded groups counted with q = 0. (ii) It is a quadratic form in the allocation: the
damage of a set of thinned groups is not the sum of their single damages; the pair terms (q_i - a)(q_j - a) Gam_ij come
from one pass of the original and cost nothing a candidate. (iii) For any coder (not only thinning) the same holds
with the Gram of the clean ERRORS: the static gap sum_k e_k has angular energy given by <e_j, e_k> and <e_j, W_k>,
(G K)^2 inner products for G groups and K options, no forward pass beyond the K sweeps that produce the e's.
*Measured* check and limit (analyze4.py, 0.6B, the container's q_k): closed form a = .256, T_c = .052; read on the static
stream .263 and .058. But the STATIC form carries nothing: an early block's clean error is small against the final
stream and the network carries it in relative terms; the static sum of clean errors reads .005 nat for the first
half of the network where that allocation costs 1.23, and ranks the 55 single KLs at .26. The usable first-order
form is the superposition of the TRANSPORTED unit writes (the final gap of each writer thinned alone, a suffix
pass of the original a writer): 6.6.

### 1.5 The scalar energy step in two groupings, and which is the zeroth order of what (IDENTITY; block level, on disk)

    Rout = gam R + e Qc + X          gam: the ORIGINAL block's gain; e Qc: energy of the coded block's ACTUAL error; X its
                                     overlap with the carried gap                               (M2's grouping)
    Rout = ghat R + Qc + Xh          ghat: the CODED block's gain on the inherited gap; Qc its CLEAN error; Xh the clean
                                     error's overlap with the coded-carried gap                 (grouping B)
    Rout = geff R + Qc               geff = gam + A, everything proportional to the gap in one number (net)
The three are one identity (checked on 25 arms to 1e-6). Their measured terms are in 5.1: M2's grouping is the
natural frame of an additive coder (e near 1, X small), grouping B that of a container (Xh small), and each makes
the other's terms large. The net form is what a scalar closure carries; its one number a block is within 1.5 % of
the original's gain for every additive arm on disk.

### 1.6 What is closed, with what assumption, and the measured size of what is dropped

| term | closure | assumption | measured size (6.2; disk 5.1) |
|---|---|---|---|
| carried gap, response, restoring part | kept, with rho, chi of the ORIGINAL read on one reference stream and (kappa, Y) of the coded group | the response does not depend on the gap's direction; kappa, Y are the group's | rho equal at two gaps (.16, .27 against .16, .26); kappa, Y within .05 and .03; chi moves by a factor 2 on MLPs |
| residual source \|xi\|^2 = r2 \|eps\|^2 | psi (1 + Lam T) | the source's energy is affine in the gap | r2 .63 at T .45 and .97 at T .1 on the container's MLPs: not one slope |
| C2 = 2 <xi, carried gap and response> | DROPPED | the residual is a fresh draw | +1.0 to +1.6 times the source in the container; .1 of it under GPTQ |
| coherent mismatch (a - q)^2 \|g_perp\|^2 | kept | none | .003 of the step in the container (a and q matched), .015 under GPTQ's attention |
| C1 (mismatch against the gap) | DROPPED | writers orthogonal to the gap | under .03 of the step |
| amplitude: overlap <u, g>, starvation <G, h'>, <xi, h'> | DROPPED, or one number a group | small | each .007 to .018 a group against a of .25; sum about -.02 |
| readout | KL = f(T) | the KL is a function of the angle alone | 30 % over 17 allocations with one curve; 50 % from R |
