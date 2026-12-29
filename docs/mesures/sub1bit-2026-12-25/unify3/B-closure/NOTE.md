# B-closure: a closure in a few numbers a group does not choose; the gradient at the existing model does (unify3, mathematician B, 2026-12-29). The fifteen numbered lines are the summary
1. RESULT, negative (OBSERVATION, OURS, *computed* and *measured*): no closure of this note beats the plain sum times a constant. Scalar energy closure with class constants carried across two models, 21 arms: 24.0 % for 12.8 (sealed B2 holds). One transmission constant an option on the 4B's seven sets: 22.9 % and Spearman .39 for 1.85 % and .964 (sealed B1 FAILS, on the wrong side). Two-moment closure (amplitude, angle), every coefficient read on an instrumented anchor, twelve allocations of a .5 b/w container on the 0.6B: 60 % for 15 %. It is not a tool.
2. RESULT, ranking (OBSERVATION, OURS, *measured* on CPU, 2 models, 55 and 63 moves, 8 validation windows of 512): at an existing sub-1-bit model, the benefit of restoring ONE group to the original is ranked by the real gradient at that model, Spearman .92 and .95 (its 10 best hold .97 and 1.00 of the attainable benefit; one backward pass for every move), not by the single KL, -.10 and +.02 (.41 and .61; random .47 and .28), nor by any energy score of the closure (-.26 to +.10), nor by a first order taken at the ORIGINAL model (superposition of the singles, +.29). For the exchange container -> GPTQ 3 bits on the 0.6B: .86 against +.06. Sealed S2-e (i) and R1 hold.
3. WHY the plain sum fails there (OBSERVATION, 2 models): TYPE. In context an attention group weighs 3.07 and 1.58 times its single KL, an MLP .53 and .29 (medians; sealed R3 holds). Container on the attention groups only 2.11 x its singles, on the MLPs only .88, on all 1.17 (0.6B). Across ten depth-structured subsets one constant holds to 10 %. This answers "where does the factor stop being constant": with the type mix (.88 to 2.11), little with depth (.96 to 1.42); and, on my CPU copy of the class test (six classes at equal clean error on the 26 MLP writers), with the CLASS: 1.35 (noise) to 5.20 (sign code), the joint falling as the lost response rises among the five lossy classes (rank -1.0 with a kappa read on the original alone; post hoc).
4. THEOREM E2 (elementary, OURS): two candidates that differ in one group are ordered by the sign of dS_m + dg_m x_m, a local number and the state entering the group; every downstream gain and the readout constant cancel, where the LEVEL needs a common gain error under 1.2 to 3 % for 15 % of KL (path of 5 to 12 blocks, *computed* on 25 arms). It says why a level at 3.5 % can pick badly and why a quantity read at the existing model can pick well. Its own local number, taken in gap ENERGY, does not rank (line 2): the form is right, the currency is not.
5. IDENTITY and THEOREM (OURS; the pre-norm lemma is PUBLISHED, 2609.11716): with the stream written hhat = (1 - a)(h + u), the angular gap's gain is [1 + 2 chi (1 - kappa)/(1 - a) + rho Y/(1 - a)^2]/(1 + eta): what counts is the response kept RELATIVE to the amplitude the stream has kept. K0 pairs a thinned stream with a full response and is an unstable recursion.
6. MEASURED on the original alone, 2 models (sealed R4 holds): a thinning of the MLP writers by .36 in the K0 form costs 5.3 and 4.3 times its singles (first-order superposition 2.0 and 2.0; 1.4 and 1.1 at .3 of the amplitude); thinning EVERY group by .36 costs 8.19 and 11.05 nat in the K0 form and .044 and .014 nat when source and response are thinned together. Container: K0 = 3.09 and 2.84 times the joint; with each clean error's scalar projection on its own clean write removed, 1.06 and 1.01 times the joint. "K0 / sum near 3" and "joint / K0 near 1/3" are one mismatch, made and undone; the first factor has no first-order closed form.
7. THEOREM (static, first order, OURS): the thinned stream h - sum q_k W_k has amplitude deficit E_Gam[q] and angular gap Var_Gam(q)/(1 - a)^2, Gam the Gram of the clean writes; a uniform thinning is invisible. Checked: a .256, T .052 for .263, .058 read. It is the zeroth order of the coherent part only: the thinned network (conjecture C2 of the synthesis, never scored) is .19 and .18 of the container's joint.
8. ITEM 1, the size of what is dropped (*measured*, 6.2): in the container the cross term of the residual source with the gap it meets is as large as the source (1.0 to 1.4 times); the coherent mismatch (a - q)^2 is .003 of the step. kappa and Y are properties of the group (read at two gaps: within .05 and .03, rank .87 and .91); the residual's energy ratio r2 and the memory are not (.63 against .97). So the class (kappa, Y) does not close the step, and the second number it needs belongs to the trajectory.
9. WHAT A GROUP DOES CARRY (OBSERVATION, 1 model, 2 coders): a single KL is the original's sensitivity to that writer times the option's clean relative error D, coherent or not (Spearman .88 and .96, median error 15 and 13 %): the plain sum's table costs K + G/2 passes, not G K / 2.
10. FAILED, plainly (sealed lines): B1; B3 a (slope -.0007 for +.15); B4 and S2-d (.59 for .80 and for [.65, .81]); B5 (amplitude matching: 42 % of groups, net loss .27 nat); S2-a, b, c (the energy closure said a block restoration buys 11 % of its single KL: 133 % read); S2-f (its negative benefits on SmolLM2's last blocks: all four positive); R2 (marginals add to 1.09 KL(A) on the 0.6B, .63 on SmolLM2). My class numbers (PREDICTIONS-3, -5) fail on my own CPU copy of the class test, too low by 2 to 5 times. Held: B2 in substance, S2-e (i), R1, R3, R4. Open: the class test's own table (PREDICTIONS-3, -5, and the replication lines of -6).
11. FOR THE COMPASS: f(targets, existing model, KL, top-1) has, on these two models under 1 bit, a cheap and good first-order input for ONE-GROUP moves: the gradient of the KL at the existing model contracted with the change of that group's output on the existing stream. It is the rival COMMON names, not a closure. A closure "in a few numbers a group" is not it.
12. FOR THE CRITERION: at a cost below a direct measurement (3 passes for all G (K - 1) moves against G (K - 1)/2), the gradient's ten best keep .97 and 1.00 of the attainable benefit where the plain sum's keep .41 and .61, my energy scores' .43 to .60, and ten groups drawn at random .47 and .28. So the answer moves from "no, on three attempts" to "yes for the gradient at the anchor, on one-group moves, two known models, with the same windows for the gradient and for the truth; no for every closure". Not shown: new text, a new model, several groups at once (its level is 45 to 80 % high on ten whole subsets, rank .90).
13. PREDICTIONS: six sealed files; verdicts in section 8. The two ranking lines that named the gradient held on two models (S2-e i, R1); every ranking line that rested on the closure failed.
14. FIRST EXPERIMENT (about 20 minutes of Mac CPU, no download): the second reader's pilot at a mixed sub-1-bit anchor on the 0.6B, 110 moves (each group to the original or to GPTQ 3 bits), four disjoint lots of windows (fit, propose, verify, evaluate), the gradient's order against the plain sum's, the type-constant sum's and the stream target's, with the step ratio of D-choice for abstention; then pairs of groups, to price the term the gradient does not have. Kill line: Spearman of the gradient on the evaluation lot under .7, or its 10 best under .8 of the benefit.
15. WHAT DOES NOT HOLD is section 9; what I could not check, section 10. One sentence of my 23:45 checkpoint was wrong and was corrected at 23:50 (the measured final angular gap DOES track the KL change, rank .65 to .72).

Labels: IDENTITY, THEOREM (proof written, hypotheses stated), APPROXIMATION, OBSERVATION (file, number of arms and
models), CONJECTURE; OURS, PUBLISHED (identifier), KNOWN UNDER ANOTHER NAME. Numbers: *measured* (a run, here on CPU
unless said), *computed* (from arrays on disk), *estimated*.

## 0. What was read, what was run

Read in full: unify3/COMMON.md; unify2/SYNTHESIS.md, DOSSIER.md, M2/NOTE.md and its scripts c1, c3, c6; journal points
222, 223, 226, 232, 236, 239, 240, 252 and, as they came, 254 to 261; the second reader's report, sections 1 to 4, 7,
8; the code of duel/ and theory10/ladder; theory10/class/LINES-CLASS.md, build.py, cbench.py (design only). Not read:
the other seven leads' directories, the papers, M1, M3 and CRIT beyond the synthesis.
Disk, CPU scripts in disk/ (seconds each): b1_4b.py, b2_cross.py, b3_ladder.py, d1_terms.py, d2_stage2.py,
d3_factor.py, on duel/windows, unify2/M2/c1_block_terms.npz, theory10/ladder, tetra4b/full.
Models on CPU, under the slots unify3/CPU-MODEL and CPU-MODEL-2, 2 threads, nice 10, 8 VALIDATION windows of 512,
no download, no GPU, the test split never read: Qwen3-0.6B-Base with the coded weights theory10/chen/w (q_n0.5,
g3i0), 22:42 to 23:41 on 2026-12-28; SmolLM2-360M with theory10/e1/keep/s_n0.5.tar.gz (untarred into my
directory), 23:43 to 00:03. Code cpu_exp.py; logs log_*.txt; a smoke on 2 windows of 64 tokens before each new phase.
The shared Python environment was emptied by the system at 00:00 and rebuilt at 00:03 (coordinator's message). Every
0.6B number of sections 6.1 to 6.8 and SmolLM2's anchor, allocations, block and group moves, singles and gradient
were computed BEFORE (files dated 22:49 to 23:59). SmolLM2's zero-order passes and thinning (cpu_s/zero.npz 00:01,
thin.npz 00:03) come from a process started at 23:58:37 that was running through the incident and ended with return
code 0. The copy of the class test (6.10) and two more phases (movesG, singlesX) were computed AFTER the rebuild.
Check of the rebuilt environment: the container's 55 single KLs recomputed after it equal those computed before to
7.7e-8 nat (cpu/singlesX.npz against cpu/singlesN.npz).
The first 0.6B table (thin, classq) used an earlier launch at 22:42; one launch failed at once on a missing helper
(22:09) and one SmolLM2 phase on a shape assertion (23:54, an option that model does not have); both reran clean.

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
| C2 = 2 <xi, carried gap and response> | DROPPED | the residual is a fresh draw | 1.0 to 1.4 times the source in the container; .1 of it under GPTQ |
| coherent mismatch (a - q)^2 \|g_perp\|^2 | kept | none | .003 of the step in the container (a and q matched), .015 under GPTQ's attention |
| C1 (mismatch against the gap) | DROPPED | writers orthogonal to the gap | under .03 of the step |
| amplitude: overlap <u, g>, starvation <G, h'>, <xi, h'> | DROPPED, or one number a group | small | each .007 to .018 a group against a of .25; sum about -.02 |
| readout | KL = f(T) | the KL is a function of the angle alone | 30 % over 17 allocations with one curve; 50 % from R |

## 2. Two zeroth orders, one closure, and why K0 is three times too high

### 2.1 The gain of the angular gap (IDENTITY from 1.3, then THEOREM)

From (T), with the cross terms left aside, a group with class numbers (kappa, Y) in a stream of amplitude deficit a
(a' = a for the statement) multiplies the angular gap by
    ghat_T = [ (1 - a)^2 + 2 (1 - a)(1 - kappa) chi + Y rho ] / [ (1 - a)^2 (1 + eta) ]
           = [ 1 + 2 chi (1 - kappa)/(1 - a) + rho Y/(1 - a)^2 ] / (1 + eta),            Y = (1 - kappa)^2 + |n|^2/|G|^2.
The clean block has gam_T = (1 + 2 chi + rho)/(1 + eta). So:
THEOREM (matching; elementary, OURS). The coded group amplifies the angular gap MORE than the original block iff
    2 chi [ (1 - kappa)/(1 - a) - 1 ] + rho [ Y/(1 - a)^2 - 1 ] > 0.
What counts is not the lost response kappa but the response kept RELATIVE to the amplitude the stream has kept:
(1 - kappa)/(1 - a) on the restoring part, Y/(1 - a)^2 on the energy. Three cases.
 (i) kappa = a, Y = (1 - a)^2: a group thinned as its stream. ghat_T = gam_T exactly. The thinned network is the
     original network in the angular variable. This is the zeroth order under 1 bit.
 (ii) a = 0, kappa = 0, Y = 1 + D: an unbiased additive coder on a faithful stream. ghat_T = gam_T + D rho/(1 + eta):
     "clean error plus a correction", the zeroth order at 3 to 4 bits; the correction D rho is cancelled in part by
     the memory term (2.2).
 (iii) kappa = 0, Y = 1, a > 0: the ORIGINAL group reading a thinned stream. ghat_T - gam_T = [ 2 chi a/(1 - a) +
     rho (2 a - a^2)/(1 - a)^2 ]/(1 + eta) > 0 as soon as rho (2 - a)/(1 - a) > -2 chi, true on every block read (rho .14
     to .58, chi -.21 to +.08). This is the K0 recursion of any coder with a coherent loss: clean errors -q g thin the
     stream, the original groups answer in full, and the answer is over-weighted by 1/(1 - a)^2 block after block.
     K0 of a coherent-loss class is an UNSTABLE recursion. A single group restored to the original inside a thinned model is in this case too;
     measured (6.7), it is not harmed: the statement is about the gain of angular energy of a whole network.

### 2.2 What the pair (kappa, Y) cannot do (IDENTITY; answer to "is the class enough")

Y counts |n|^2, the energy of the unexplained response. The stream's energy needs |eps + n|^2 = r2 |eps|^2, and
|eps + n|^2 = |eps|^2 + |n|^2 + 2 <eps, n>. The memory c of the journal is 1 + <eps, n>/|eps|^2: the pair (kappa, Y) closes
the energy only with c, or equivalently with r2. In grouping B of 1.5 the dropped piece is Xh = PC + CI.
*Measured* on disk (5.1): at GPTQ 3 bits the coded transport has 4 to 8 % more energy a block and Xh is -.3 to -.6
of the clean error's energy; dropping Xh while keeping Y would raise the level by e^(.06 x 8), about 60 %. The
inputs of an energy closure are therefore (q, kappa, r2) or (q, kappa, Y, c), not (kappa, Y); and r2 and c are
not properties of the group (6.3).

### 2.3 One closure that contains both zeroth orders, and its verdict

The system (A), (T) of 1.3 with the cross terms dropped is that closure. Inputs a group and option: q, kappa, Y
(or r2), psi; of the original: omega, eta, phi_p (clean stream), rho, chi (one reference stream). Limits: (i) and (ii)
of 2.1. It is exact as an identity and it is NOT a predictor: run with every coefficient read on the instrumented
anchor it returns T = .20 for .36 on the anchor itself and errs by 60 % on twelve allocations where the anchored
plain sum errs by 15 (6.5). The reason is in the table of 1.6: under 1 bit the term it drops (C2) is as large as
the source it keeps, and the readout is not a function of its state alone.

## 3. Error budget

Setting for the four statements: a closure of the form x_(l+1) = g_l x_l + S_l, x_0 = 0, K = lam x_N (x is R or T; one
option a block, g_l and S_l depend on the option of block l only). Then x_N = sum_l c_l, c_l = S_l prod_(j>l) g_j.
v_l = c_l / x_N: the share of the final gap BORN at block l (sum 1). w_j = sum_(l<j) v_l: the share that CROSSED block j.
Lbar = sum_j w_j: the mean number of blocks crossed (M2's path length).

(E1) THEOREM (level; elementary, M2's T4 completed with the sources).
    d ln K = d ln lam + sum_j w_j d ln g_j + sum_l v_l d ln S_l.
  A common relative error delta on the gains moves the level by Lbar delta; independent errors of standard deviation
  s_g by s_g sqrt(sum w_j^2); a common error on the sources by itself; independent errors s_S by s_S sqrt(sum v_l^2).
  Proof: differentiate the product. Hypothesis: the closure's form (gains and sources not functions of the state).

(E2) THEOREM (ranking, one group changed). For two candidates c, c' equal outside block m,
    K(c') - K(c) = lam prod_(j>m) g_j x [ dS_m + dg_m x_m ],      x_m the state ENTERING block m.
  So the ORDER of c and c' is the sign of the local number D_m = dS_m + dg_m x_m. Every gain after m, the readout
  constant, every source after m drop out of the order, whatever their error. The gains before m enter through x_m
  only, with the weight beta_m = dg_m x_m / D_m (the transmission share of the difference); if x_m is read on the
  existing compressed model (one pass of the anchor), they drop out too.
  Proof: x_N is affine in (S_m, g_m) with the common positive factor prod_(j>m) g_j.
  Corollary (when the plain sum's order is right): the plain sum orders by dS_m alone; it agrees with the closure
  iff |dg_m| x_m < |dS_m|, or the two terms have the same sign.

(E3) THEOREM (tolerance). With relative errors e_S on dS_m, e_g on dg_m, e_x on x_m, the predicted order is right iff
    (1 - beta_m) e_S + beta_m (e_g + e_x + e_g e_x) > -1,   in particular whenever that sum is under 1 in size.
  A relative error of 100 % on the local difference is tolerated, where the LEVEL at 15 % needs the common gain error
  under 15 % / Lbar. The ratio of the two tolerances is Lbar / .15 for the gains: 35 to 80.
  What does NOT cancel: an error that differs between the two terms of D_m (e_S against e_g), and the one thing the
  scalar form assumes away, that the new source and the inherited gap are carried to the output by the SAME factor.

(E4) STATEMENT OF WHAT IS NOT A THEOREM. Past block m the fresh source dS_m and the transmitted gap dg_m x_m are two
  different vectors; their downstream factors differ by the direction. Measured size: M2's spread of single KL over
  q x Gamma (interquartile ratio 2.2 to 2.7), and section 5 here. The order of a one-group difference is safe against
  common errors of any size and exposed to this ratio.

Numbers (5.2): Lbar = 5 to 12 blocks; sqrt(sum w^2) = 1.6 to 2.7; sqrt(sum v^2) = .20 to .29. For 15 % of KL: common
gain error under 1.2 to 3.0 %, independent gain errors under 5.6 to 9.4 % a block, sources 15 % (common) or 52 to 75 %
(independent). For the ORDER of a one-group difference: any common error; a 100 % error on the local difference.
What the measurements add (6.4): the hypothesis of E2, a scalar state with a readout that is a function of it, is
where it breaks. The gradient at the anchor is the same statement without that hypothesis: K(c') - K(c) =
<grad K at the stream after m, change of the stream after m> + the cost of the step; the downstream network is in the
gradient exactly, not as a product of scalar gains. Its measured rank is .92 and .95; the scalar version's -.26 to
+.10.

## 4. Cost model

Unit: one forward pass of the model on the calibration windows (*measured* here: 5.0 s for Qwen3-0.6B on 8 windows
of 512, CPU, 2 threads; a readout of the head .6 s, an eighth of a pass). G groups, K options a group, N = G/2
blocks. A pass that starts at group k costs (1 - k/G): a "suffix pass". A group evaluated once on a given stream
costs 1/G.

| what | table, once | one more candidate | what it reads |
|---|---|---|---|
| direct measurement | 0 | 1 (suffix: 1 - k_first/G) | the assembled candidate |
| plain sum of singles | G K / 2 (a suffix pass of the ORIGINAL a group and option) | G additions | each coded group once, on the clean stream |
| K0 (clean errors carried by the original) | K (every coded group once on the clean stream) | 1 pass of the original | no coded group on a displaced stream |
| laws F, v4 (journal 236) | 2 to 4 a coded group | 1 to 3 displaced passes | coded groups on a displaced stream |
| scalar or two-moment closure, table on the clean stream and on ONE reference stream | 1 (original, clean) + 1 (original, reference stream) + 2 K (each option once on each stream) = 2 K + 2 | about 20 G floating operations | each coded group twice |
| first-order superposition (section 1.4) | G / 2 (the transported unit write of each group: a suffix pass of the original) + K | one readout, 1/8 of a pass, or a quadratic form | the original only |
| one-group moves at an existing anchor: stream or angle target | 1 (anchor) + 1 (original along it) + K | 0 | each option once on the anchor's stream |
| the same with the real gradient | + 2 (one backward pass of the anchor) | 0 | the anchor, backward |

Break-even against direct measurement, n candidates: a table of cost C_T with a negligible cost a candidate wins on
compute when n > C_T. For the 0.6B with three options (G = 55, K = 3): plain sum 82 passes, closure 8, anchor moves 5
to 7. A greedy search by single-group moves from an anchor evaluates G (K - 1) = 110 candidates a round, 55 passes a
round by suffix passes; the anchor table costs 5 to 7 passes a round and scores all 110. So a table read at the
anchor is 8 to 11 times cheaper a round than measuring, and the plain sum's table (82 passes, once) is cheaper than
measuring from the second round on. On the 4B (G = 72, K = 2) the law's search scored 233 candidates in 1,190 s,
5.1 s each (PICKS.json): the same order as a pass. A closure there would score a candidate in microseconds; what
decides is whether its order is right, not its price.
Which is why the note scores ORDER: the cheap predictors are cheap enough; the question is their regret.

## 5. Scores on disk (no run)

### 5.1 The size of what a scalar closure drops (disk/d1_terms.txt; block arrays of 25 arms, three models; *computed*)

Medians over blocks 5 to n - 3, pooled energies, position 0 out.

| arms | ghat/gam - 1 (coded transport) | Xh / Qc (clean error against the carried gap) | geff/gam - 1 (net) | e - 1 | X / (e Qc) |
|---|---|---|---|---|---|
| containers .5 b/w (0.6B, SmolLM2) | -.053, -.067 | -.02, -.26 | -.055, -.089 | -.31, -.46 | -.75, -.94 |
| GPTQ 3 bits (9 arms, 3 models) | +.036 to +.082 | -.32 to -.61 | -.013 to +.015 | -.13 to +.20 | -.10 to +.02 |
| rounding 3 bits (0.6B; SmolLM2) | +.102; +.008 | -.95; -1.18 | +.005; .000 | +.18; +.14 | -.07; +.04 |
| 4 bits and more (12 arms) | +.001 to +.048 | -.01 to -.29 | -.009 to +.002 | -.04 to +.04 | -.06 to .00 |

Reading. (i) For an additive coder the coded block's response has 4 to 10 % MORE energy a block than the original's
(the unexplained response n), and the clean error overlaps the carried gap by MINUS a third to the whole of its own
energy (the memory, 2 <eps, n>): two terms five to ten times their sum. The natural frame there is M2's: the source
is the error at the displaced stream (e within .2 of 1, X small). (ii) For a container the natural frame is the
other one: the transport loses 5 to 7 % a block and the clean error is nearly orthogonal to the carried gap; in M2's
frame the same arm shows an error of .54 to .69 of its clean energy and an overlap of -.75 to -.94 of it. The two
zeroth orders are two groupings of one identity; each makes the other's terms large. (iii) The net number geff is
within 1.5 % of the original block's gain on every additive arm and 5.5 and 8.9 % under it on the containers.

### 5.2 Path lengths (level sensitivity, theorem E1; same file)

sum_j w_j = 5.0 to 8.0 (Llama, four arms), 6.7 to 10.8 (0.6B), 8.9 to 12.3 (SmolLM2), 26 on the one saturated arm
(SmolLM2 rounding 3 bits, R = 1.2). sqrt(sum w_j^2) = 1.6 to 2.7. sum_l v_l^2 = .039 to .085, square root .20 to .29.
Hence, for 15 % on the KL: a COMMON relative error on the gains under 1.2 to 3.0 %; INDEPENDENT errors on the gains
under 5.6 to 9.4 % a block; a common error on the sources under 15 %, independent ones under 52 to 75 %; the readout
constant to 15 %. In the lost response of a container (net -.055 and -.089 a block for kappa near .45): a common
error of .05 on kappa is 5 to 9 % of level.

### 5.3 Class constants across the two models (sealed B2; disk/b2_cross.txt)

Closure SC (reference gains of the original, clean sources, the class's interaction rate read on the OTHER model) against
the plain sum times the class's constant read on the other model, 21 arms, mean absolute error of the joint KL:

| class (arms) | closure SC | rival | plain sum | K0 | v4 |
|---|---|---|---|---|---|
| containers (2) | 82.8 | 12.1 | 11.6 | 176.2 | 4.5 |
| GPTQ independent 3 bits (3) | 11.7 | 30.2 | 27.7 | 27.4 | 9.3 |
| GPTQ sequential 3 bits (4) | 5.2 | 13.5 | 11.7 | 24.7 | 9.3 |
| rounding 3 bits (2) | 72.0 | 12.0 | 56.5 | 21.7 | 5.6 |
| 4 bits and more (10) | 13.8 | 7.5 | 8.4 | 3.8 | 1.2 |
| all 21 | 24.0 | 12.8 | 16.7 | 29.3 | 4.6 |

B2 as sealed: "the rival wins, rival in [4, 12], closure in [10, 35]": the rival wins (12.8 for 24.0); its clause is
missed by .8. The closure is the better of the two on the seven GPTQ arms at 3 bits (8.0 for 20.7) and fails by a
factor 5 to 8 on containers and 3-bit rounding, where the KL per unit of gap energy is 6.3 to 8.1 nat instead of 3.

### 5.4 The 4B's seven allocations (sealed B1; disk/b1_4b.txt)

| predictor, one number read on the sealed set | error on the six others | Spearman over the seven | pairs ordered right |
|---|---|---|---|
| plain sum x .617 (the rival) | 1.85 % | .964 | 20 of 21 |
| ST1: Tetra candidates transmit (1 - .047) | 22.9 % | .393 | 13 of 21 |
| ST1b: int4 candidates transmit (1 - .025) | 14.4 % | .429 | |
| ST1c: every later group transmits the same, whatever its version | 1.88 % | .964 | 20 of 21 |

B1 as sealed ("not separated, within 1 point"): FAILS, and on the wrong side: the closure with a per-option
transmission is 21 points WORSE. Reason, read on the table: joint / sum is .605 to .635 on sets that hold 24 to 45
Tetra candidates; the discount does not follow the candidates' class. Every group of that model is Tetra-coded
whatever the choice, so all seven sets share the lossy class's depth profile.

### 5.5 Ladder containers, positional against constant (disk/b3_ladder.txt)

Four blind arms (.6 and .9 b/w, two models), one number read on the model's own .5 b/w arm: constant 8.5 %,
positional (1 + a)^(groups after) 8.9 %, plain sum 15.0, F 3.1, v4 3.7. A position-dependent factor adds nothing
when every group has the same class.

### 5.6 The factor joint / plain sum as a product (disk/d3_factor.txt)

joint/sum = (K0/sum) x (joint/K0). Containers, eight arms: 2.86 to 3.78 times .33 to .37. The 4B: .91 to .94 times
.65 to .69. GPTQ 3 bits: .83 to 1.60 times .76 to 1.53; the second factor is above 1 on 11 arms of 25.

## 6. The CPU experiment (original Qwen3-0.6B-Base and coded weights already on disk)

Bench as duel/: group 0 (block 0's attention) original, position 0 restored after every group, KL on positions 1::4.
8 validation windows of 512 tokens, CPU, 2 threads, under the slots unify3/CPU-MODEL(-2). One pass 5.0 s. Options a
group: O original, N the .5 b/w container (theory10/chen/w/q_n0.5), G GPTQ 3 bits independent (theory10/chen/w/g3i0).
Anchor A: N in every group but group 0. KL(A) = 2.2816 nat (*measured*; 2.402 on the duel's 32 windows of 1,024).
Tables and truth are read on the SAME 8 windows: a test of form, not of transfer to new text. Code cpu_exp.py,
outputs cpu/*.npz, analyses analyze*.py.

### 6.1 The anchor's moments (analyze.py; *measured*)

Along depth the amplitude deficit a rises to .29 at group 17 and falls to .12 at the last groups; R = .29, pooled angular gap
T = .36 at the end (.52 as the mean over read positions). Class numbers of the container, medians over the coded groups of each type:

| | q (own coherent loss) | D (clean relative error) | kappa | Y | r2 (residual source) | e (raw error energy at the gap) | memory c |
|---|---|---|---|---|---|---|---|
| attention (low-rank product) | .36 | .38 | .61 | .45 | 1.02 | .80 | .26 |
| MLP (neurons deleted, coded) | .29 | .31 | .43 | .62 | .63 | .55 | .18 |

Both groups of the container are projection-like in the clean metric: q/D = .95 and .93. The attention loses MORE
response than the MLPs. The original's response to the gap: rho .16 (attention), .27 (MLP); chi +.01, -.06.

### 6.2 The size of every term of the exact angular step (analyze9.py; identity closed to 1e-9)

Shares of the new angular energy (1 - a')^2 |u'|^2, medians, attention | MLP:

| term | container anchor | GPTQ anchor |
|---|---|---|
| carried gap (1 - a)^2 \|u\|^2 | .84, .86 | .78, .89 |
| response (1 - kappa)^2 \|G\|^2 | .03, .09 | .14, .24 |
| restoring 2 (1 - a)(1 - kappa) <u, G> | +.02, -.10 | -.03, -.17 |
| residual source \|xi\|^2 | .05, .05 | .13, .04 |
| C2 = 2 <xi, (1 - a) u + (1 - kappa) G> (dropped by every closure here and by the laws' blind draw) | +.08, +.05 | +.01, .00 |
| coherent mismatch (a - q)^2 \|g\|^2 | .003, .002 | .015, .001 |
| C1 (mismatch against the gap already there) | .00, .00 | -.02, -.01 |
| radial correction | .00, .00 | .00, -.01 |

In the container the dropped cross term C2 is as large as the source it goes with (the residuals of successive groups
are aligned with the gap they meet); the closure that drops it ends at T = .20 for .36. The coherent mismatch is a
third of a per cent: in the assembled container a and q are matched (2.1, case i). Under GPTQ the step is response
against restoring with a small source, and C2 is negligible.
Amplitude step, absolute, medians from group 10 on (a' about .25): dilution and own loss (1 - omega) a + omega q
+.256; overlap of the gap with the clean write -.010; starvation of the original group +.007; projection of the
residual on the stream -.018. The three small terms are of one size and of mixed signs.

### 6.3 Which numbers belong to the group and which to the trajectory (analyze9.py)

The container's numbers read at its own gap (T .3 to .5) and at the GPTQ anchor's gap (T .05 to .15), 52 groups:
kappa .61, .43 against .68, .48 (rank .87, median difference .05); Y .45, .62 against .39, .60 (rank .91,
difference .03); r2 1.02, .63 against .96, .97 (rank .17). The original's rho is the same at the two gaps (.16, .27
against .16, .26); chi moves (-.06 against -.12 on MLPs). So kappa and Y can be tabulated once on any reference
stream; the residual's energy ratio and the memory cannot.

### 6.4 One-group moves at the existing model: what ranks them (analyze2.py; sealed B3, S2-a, b, c, e)

B_m = KL(A) - KL(A with group m restored to the original), 55 groups, paired over windows (median standard error
.008 nat). B_m > 0 on 54 groups of 55. Sum of the 55: 2.514 = 1.10 KL(A); of the 27 block restorations 2.495 = 1.09.

| predictor of B_m | passes for all 55 | Spearman | its 10 best hold | share of the best 10's benefit |
|---|---|---|---|---|
| real gradient at the anchor, first order | 2 (one backward pass) + 1 | +.919 | 9 of the true 10 | .97 |
| single KL s_m (the plain sum's number) | 27.5 | -.103 | 1 | .41 |
| single KL x its type's median multiplier (two constants, in sample) | 27.5 + the moves | +.580 | | .81 |
| stream target: change of the gap energy after the group | 3 | -.078 | 2 | .48 |
| angle target: change of the angular gap after the group | 3 | +.052 | 2 | .43 |
| scalar closure: that change x downstream net gains | 3 | -.134 | 1 | .48 |
| angular closure: the same in the angle | 3 | +.098 | 2 | .57 |
| direct measurement | 27.5 | 1 | 10 | 1 |

Within a type: gradient .96 (attention), .86 (MLP); single KL .65, .34. The gradient's level is high: its sum 3.81
for 2.51 measured, median B / first order .70 (the cost of the step, as in the second reader's split).
The plain sum fails ACROSS types: B_m / s_m has median 3.07 on attention groups (quartiles 2.2, 3.8) and .53 on MLPs
(.38, .94). Its first choice, the last MLP (single KL .155, the largest), buys .007 nat. No per-group number I read
(e, r2, kappa, depth, a) ranks B_m / s_m inside a type (|rank| under .3, but -.52 with a on attention).
By block the type effect averages out in part: median B_l / s_l 1.33, Spearman(B_l, s_l) .68, gradient .93; the
energy closure read on the duel's arrays .37, and its level is wrong by a factor ten (it said .11 s_l and a sum of
.20 KL(A); measured 1.33 and 1.09).

### 6.5 Allocations: where the factor on the plain sum stops being a constant (analyze8.py, analyze3.py, analyze9.py)

Container on a subset, original elsewhere; rival = 1.173 x the singles of the coded groups (the anchor's factor).

| subset | KL | KL / its singles | subset | KL | KL / its singles |
|---|---|---|---|---|---|
| attention groups only | 1.100 | 2.11 | MLPs only | 1.254 | .88 |
| blocks 0..13 | 1.225 | 1.42 | blocks 14..27 | 1.349 | 1.25 |
| blocks 0..8 | .844 | 1.30 | blocks 9..18, 19..27 | .540, .955 | 1.22, 1.12 |
| blocks 0..20 | 1.646 | 1.35 | blocks 21..27 | .698 | .96 |
| even blocks | 1.055 | 1.11 | odd blocks | 1.063 | 1.07 |

Disjoint parts add up to the whole: attention + MLPs 1.03 KL(A), halves 1.13, thirds 1.03, even + odd .93.
On the ten depth-structured subsets: one constant 10.4 % (Spearman .93); sum of the measured block marginals 12.6;
of the group marginals 12.2; first-order gradient marginals 62.8 (rank .90: a big allocation is many steps at once).
On all twelve: one constant 15.1 %; scalar closure with clean gains 23.6; with net gains read on the anchor 86.7;
two-moment closure 60.0 (Spearman .78, .64, .66, .33). The KL read from the final angular gap with one curve fitted
on the anchor errs by 30 % over 17 allocations, from the gap energy by 50 %.
Eight random mixes (N with probability .25 to .75, the rest original or GPTQ), two class constants read on the two
pure anchors (1.173 and 1.339): errors -12 to +16 %, mean 9; the sign follows the attention-to-MLP count of the
container's groups.
Sealed B4 and S2-d: KL(blocks 14..27 only) / KL(A) = .591. Stage 1 said at least .80, the closure .727 with a line
[.65, .81]: both FAIL. The plain sum's share is .556.

### 6.6 The first factor is an instability; the thinned network (zero and thin phases; original model alone)

| run, 0.6B, 8 windows | KL, nat | final a | final tan^2 |
|---|---|---|---|
| thinning of the MLP writers of blocks 1..27 by .36, K0 form (sources -q g, original carries) | 2.479 | .19 | 4.1 |
| its 27 singles, summed | .469 | | |
| superposition of the 27 final gaps read at the head | .922 | .23 | .33 |
| the same gaps with random signs by channel (incoherent) | .510 for a sum of .471 | | |
| the THINNED network, MLPs x .64 (source and response together) | .483 | .19 | .14 |
| thinning of every group by .36, K0 form | 8.193 (12.4 x its singles) | .29 | 54 |
| the thinned network, every group x .64 | .044 | .35 | .015 |
| container: K0 (its clean errors, original carries) | 7.044 = 3.09 KL(A) | .31 | 415 |
| container: K0 of its scalar coherent parts -q_k g_k alone | 6.841 | .27 | 28 |
| container: K0 with those parts REMOVED from each clean error | 2.417 = 1.06 KL(A) | -.10 | 7.0 |
| container: the thinned network with its q_k | .435 = .19 KL(A) | .27 | .08 |
| container: thinned network (q_k) plus the clean residuals as fixed sources | 3.248 = 1.42 KL(A) | .20 | 165 |
| container: the 55 singles, summed; with the scalar parts removed, summed | 1.946; 1.197 | | |
| container: superposition of the 55 singles' final gaps; of those with the scalar parts removed | 7.293; 3.620 | | |

Reading. (i) K0 / sum is 5.3 for a pure thinning where the superposition of the singles gives 2.0 (1.4 at .3 of the
amplitude: the first-order value) and incoherent gaps 1.08: the excess is the original's response to a gap it never
meets in the assembled model. Its term is in 2.1 (iii): the original group's answer on a stream that has lost a is
weighted by 1/(1 - a)^2. (ii) The same loss with the response thinned too costs five to two hundred times less.
(iii) The container's K0 is reproduced by its 55 scalars q_k alone (6.84 for 7.04). (iv) Removing those scalars from
the clean errors brings K0 to 1.06 of the joint: a zeroth order that needs no coded group on a displaced stream; it
is close in kind to law v1 (a scalar in place of its matrix, and the original's response left whole on what remains),
and it costs one pass of the original a candidate, like K0. (v) The thinned
network alone (conjecture C2 of the synthesis, never scored) is .19 of the joint: it is the zeroth order of the
COHERENT part only; the joint is mostly the incoherent residuals. (A run with kappa_k in place of q_k is not quoted:
kappa is undefined at the first coded group, where no gap enters, and my code set it to 1 there.) (vi) "Incoherent" is by the scalar test only: the
residuals' singles add to 1.20 nat and their superposition reads 3.62, three times as much; what is left after the
scalar is removed is still aligned from group to group. So K0x = 1.06 (0.6B) and 1.01 (SmolLM2) of the joint is an
OBSERVATION on two containers, not a derived equality.

### 6.7 Amplitude matching (sealed B5): FAILS

Group m := sigma_m x original (sigma_m = the stream's kept amplitude, .69 to .88 over the last two thirds) against
group m := original, inside the anchor. The scaled group is better on 15 of the 36 groups of blocks 10..27 and worse
in total by .27 nat. By type: MLPs worse on 19 of 28, and by .10 nat at the last MLP (which writes a third of the
final stream); late attention groups better on 6 of 7, by .002 to .024 nat. A single group restored at full amplitude
in a thinned stream is not harmed by the mismatch. The matching of 2.1 is a statement about the whole network's
response (6.6), not a rule for choosing one group's option.

### 6.8 The singles' table from the original (analyze9.py)

s_(k,o) = sigma_k x [ q^2 + r (D - q^2) ], sigma_k the single KL of thinning writer k by q0 (a suffix pass of the
ORIGINAL), over q0^2. Container: r = 1.24, Spearman .89 with the true singles, median error 15 %. GPTQ 3 bits: r = .88,
.96, 13 %. With r = 1 (D alone): .88 and .96. The clean error energy over the stream's, without sigma_k: .39 and .69.
So a single KL is the original's sensitivity to that writer times the option's clean relative error, coherent or
not; the plain sum's table costs G/2 passes of the original once and K sweeps, not G K / 2.

### 6.9 The second model: SmolLM2-360M, container .5 b/w (sealed R1 to R4 and S2-f; cpu_s/)

KL(A) = 3.078 nat; sum of the 63 singles 3.142 (factor .98 on these windows; 1.07 on the duel's). Class numbers,
medians from group 10 on: attention q .45, kappa .57, Y .48, r2 .99; MLP q .42, kappa .49, Y .54, r2 .47.

| | 0.6B | SmolLM2 |
|---|---|---|
| Spearman of the restoration benefit with the gradient at the anchor | .919 | .945 |
| with the single KL | -.103 | +.021 |
| with the energy scores (stream target, angle target, two closures) | -.13 to +.10 | -.26 to -.12 |
| share of the best 10's benefit: gradient, single KL, random | .97, .41, .47 | 1.00, .61, .28 |
| median B_m/s_m: attention, MLP | 3.07, .53 | 1.58, .29 |
| groups whose restoration RAISES the KL | 1 of 55 | 6 of 63 |
| sum of block benefits / KL(A); of group benefits | 1.09; 1.10 | .63; .67 |
| KL(second half only), KL(first half only), over KL(A) | .59, .54 | .57, .69 |
| K0 / KL(A); with the coherent scalars removed | 3.09; 1.06 | 2.84; 1.01 |
| thinned network with the container's q_k, over KL(A) | .19 | .18 |
| thinning of the MLP writers by .36: K0 / singles; superposition / singles | 5.29; 1.97 | 4.33; 2.04 |
| every group x .64 (thinned network), nat | .044 | .014 |
| gradient's level: sum of first-order benefits over the measured sum | 1.51 | 1.67 |

What carries over: the ranking by the gradient, the failure of the single KL and of the energy scores, the type
effect, the K0 instability and its cure, the cheap thinned network. What does not: the additivity of the marginal
benefits (1.09 on one model, .63 on the other), so "the joint is the sum of what each group costs in context" is
one model's fact. S2-f: the energy closure's negative benefits on SmolLM2's last four blocks are positive (.059,
.083, .101, .034 nat for single KLs of .10 to .18).

### 6.10 A CPU copy of the class test: six classes of damage at equal clean error (cpu/cls1.npz, cls2.npz; after the rebuild)

My own small copy of theory10/class's design (its lines read, none of its results): Qwen3-0.6B, down_proj of the MLPs
of blocks 1..26 only, six classes tuned MLP by MLP to the sign code's clean error (median D = .428 in my clean
metric, weights 1/|h|^2, my 8 validation windows of 512, where the class test uses 32 train windows and scores on 32
validation windows of 1,024). NOT the class test: a preview with other windows and my own builder.

From the ORIGINAL alone (the clean stream and one reference stream, the network with each coded MLP scaled by 1 - D):

| class | q/D (clean) | kappa | response distortion | Y |
|---|---|---|---|---|
| N independent noise | .00 | .000 | .415 | 1.417 |
| S sign code, row scales | .82 | .354 | .422 | .730 |
| R plain SVD cut | 1.00 | .415 | .415 | .585 |
| P magnitude pruning | 1.00 | .417 | .422 | .574 |
| M neuron deletion | 1.00 | .471 | .461 | .520 |
| RA activation-aware rank cut | 1.00 | .662 | .662 | .338 |

Every class but the noise is a projection in the clean metric (q = D) and, R, P, M, RA, in the response metric too
(distortion = kappa, Y = 1 - kappa). They differ by HOW MUCH response they lose at the same clean error.

Measured, nat (PS the plain sum of the 26 singles; SUP their final gaps superposed and read at the head; K0 the
clean errors carried together by the original; J the joint; K0x: K0 with each clean error's scalar projection on its
own clean write removed; "thin": the original with each coded MLP scaled by 1 - q):

| class | PS | SUP | K0 | J | J/PS (window se) | K0/PS | SUP/PS | J/K0 | K0x | thin | thin + residuals |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N | .964 | 2.631 | 1.550 | 1.303 | 1.35 (.04) | 1.61 | 2.73 | .84 | 1.546 | .000 | 1.546 |
| RA | 1.541 | 5.787 | 6.024 | 2.097 | 1.36 (.10) | 3.91 | 3.75 | .35 | 2.067 | .886 | 3.175 |
| M | 1.617 | 7.097 | 7.431 | 2.386 | 1.48 (.08) | 4.59 | 4.39 | .32 | 1.626 | .917 | 3.312 |
| P | 1.247 | 4.783 | 8.635 | 2.973 | 2.38 (.14) | 6.92 | 3.83 | .34 | 1.134 | .885 | 3.908 |
| R | 1.350 | 7.821 | 19.869 | 5.898 | 4.37 (.38) | 14.71 | 5.79 | .30 | 1.942 | .821 | 8.113 |
| S | 1.138 | 6.640 | 10.708 | 5.924 | 5.20 (.27) | 9.41 | 5.83 | .55 | 1.376 | .442 | 4.054 |

Reading. (i) The factor on the plain sum is NOT a constant across classes: 1.35 to 5.20 at equal clean error on the
same writers, in three separated groups (noise, RA, M near 1.4; pruning 2.4; SVD cut and sign code 4.4 to 5.2). The
plain sum does not order the six (Spearman with J -.03); K0 does (+.94), three to four times too high; the
superposition of the singles +.60; K0x -.31.
(ii) Among the five classes with a coherent loss the joint FALLS as the lost response rises, in exact order: kappa
.35, .42, .42, .47, .66 for J = 5.92, 5.90, 2.97, 2.39, 2.10. kappa here comes from the original alone. This is the
matching of 2.1 seen across classes: these codes thin the MLP writers by .43 while the attention groups stay whole;
the less a coded MLP answers, the less the mismatch is amplified. Post hoc: I had sealed the opposite kind of
statement (a factor near 1 for all, D1) and it failed.
(iii) Independent weight noise is not "incoherent" at the output: its singles' final gaps superpose to 2.73 times
their sum, where the same kind of gaps with random channel signs gave 1.08 (6.6). The transport aligns them.
(iv) The rule "remove the coherent scalar, let the original carry the rest" (K0x = joint on the two containers)
does NOT carry to these classes: J/K0x = .84, 1.01, 1.47, 2.62, 3.04, 4.30.
(v) My sealed numbers for the first factor (PREDICTIONS-3) fail on this copy: SUP/PS reads 2.7 to 5.8 for 1.08 to
1.50 sealed; K0/PS 1.6 to 14.7 for 1.0 to 3.3; of twelve class clauses one holds (RA's K0/PS, 3.91 in [2.4, 4.5]);
C1 holds (noise lowest by a factor 2.4); C2, the claim that the first factor depends on the class only through its
coherent share, is REFUTED (R against RA: 14.7 against 3.9 at the same q and D); C3 and C4 fail (the six plain sums
span a factor 1.68 for 1.6 allowed). PREDICTIONS-5: D1 to D4 all fail (D4 by .02). The class test's own table is the
one that counts; replication lines for it, written after this copy and flagged as such, are in PREDICTIONS-6.md
(3c40ab9a, 00:45:38).

### 6.11 A second alternative a group: container -> GPTQ 3 bits (cpu/movesG.npz, computed after the rebuild)

The same 55 groups, each moved alone from the container to GPTQ 3 bits inside the anchor (a real exchange between
two coded options, not of equal bytes). Sum of the 55 benefits 1.81 nat (.80 of the restoration's, median).
Spearman with the first-order gradient at the anchor .857; with the plain sum's number, s_N - s_G, +.055. Over the
110 moves of the two alternatives together: gradient .871, plain sum .034. The gradient's table for the second
alternative costs one more sweep of the groups on the anchor's stream (1 pass), no backward pass.

### 6.12 The first-order superposition as a predictor with no pass a candidate (cpu/supalloc.npz, after the rebuild)

Score of an allocation = one readout of the head at h_N plus the sum of its groups' single final gaps (the table is
the plain sum's own 55 suffix passes, with the final gaps kept in memory). All 55: 7.29 nat for a joint of 2.28
(3.2 times; K0 reads 7.04). On the twelve allocations, times its anchor constant: 14.5 % (Spearman .84), the plain
sum 15.1 % (.78): not separated; it repairs the MLP-only subset (+4 % for +33 %) and not the attention-only one
(-42 % for -44 %). As a ranking of the 55 one-group restorations (leave one gap out of the superposition): Spearman
+.29 with the measured benefit, its 10 best hold .63 of it; inside a type .52 and .64. So a first order taken at the
ORIGINAL model does not rank moves at the compressed one; the first order taken AT the compressed model does (.92).
The information is in where the derivative is taken.

## 7. The coordinator's three questions (22:25) and the class test

(a) Does the closure PREDICT the two factors (1.135 above the sum under 1 bit, .623 below it on the 4B), with their
sign, from per-group numbers and no assembled model? No. What it gives instead:
 - the factor is a product, joint/sum = (K0/sum) x (joint/K0): 2.86 to 3.78 times .33 to .37 on eight containers,
   .91 to .94 times .65 to .69 on the 4B (disk/d3_factor.txt; another lead found the same split);
 - the first factor is not a first-order coherence. The first-order value has a closed form (the superposition of
   the transported unit writes; for the static stream, the Gram-variance of 1.4) and it reads 1.4 to 2.0 where K0/sum
   reads 5.3 for a pure thinning and 3.4 for the container. The rest is the K0 recursion's instability (2.1 iii,
   6.6): it answers a thinned stream with a full response;
 - so the two "factors of 3" are one mismatch, made by K0 and undone by the coded groups' thinner response. Neither
   is a stable quantity to tabulate. The stable one is joint/sum itself, and what moves it is in (b);
 - the SIGN: above 1 when the damage is coherent and the response is thinned with it (the incoherent residuals then
   meet a stream on which C2 > 0, 6.2); below 1 on the 4B, where K0/sum is .92: no coherent blow-up, and the coded
   response's deficit acts alone. I can state this; I cannot compute either number from a table. On the 4B the
   per-group class numbers are not on disk.
(b) Where does the factor stop being constant across a candidate set? Measured on the 0.6B (6.5): with the TYPE mix
of the lossy groups, .88 (MLPs only) to 2.11 (attention only), 1.17 for all; with depth much less, .96 to 1.42 over
eight subsets, and one constant then holds to 10 %. At the margin of one group the type effect is larger: an
attention group weighs 3.07 times its single KL in context, an MLP .53. Across CLASSES of damage at equal clean error on the same MLP writers it moves most: 1.35 to 5.20 on my CPU copy of
the class test (6.10), ordered among the lossy classes by the lost response read on the original alone. A candidate
set that trades attention
against MLP groups, or one class against another, is where the plain sum cannot rank (Spearman -.10 over the 55 one-group moves) and the gradient
at the existing model can (.92). The condition from theorem E2, |dg_m| x_m > |dS_m| with opposite signs, is the right
form and the wrong currency: in gap energy it does not rank (6.4).
(c) Which second number a group? Not one that I can tabulate. Read on the anchor: kappa and Y are properties of the
group (6.3) and do not close the step; the pieces that are as large as the source, the residual's energy on the
displaced stream (r2 .63 on MLPs) and its overlap with the gap it meets (C2, equal to the source), belong to the
trajectory. That is why a law with the right share from the mask (MA) can miss the KL by 27 %. What a group does
carry: (i) its own coherent scalar q; removing the coherent part of each clean error before the original carries
the rest brings K0 from 3.09 and 2.84 to 1.06 and 1.01 of the joint on the two containers, and does NOT work on the
six writer classes (J/K0x .84 to 4.30, 6.10); (ii) its lost response kappa, read on the original alone, which
ORDERS the joint of the five lossy classes at equal clean error (post hoc, one model, my copy) and does not give
its level.

The class test (theory10/class, read-only). Sealed before any of its numbers: PREDICTIONS-3.md (e451f855, 22:53)
for its readouts K0/PS and SUP/PS by class, with the claim that at equal clean error the first factor depends on
the class through its coherent share q^2/D alone (q/D = 1.00 for pruning, SVD cut, deletion and by construction for
the activation-aware cut, .81 for the sign code, 0 for noise, on my windows); PREDICTIONS-5.md (0744f889, 23:44) for
J/PS, J/K0x and the thinned network. To be scored by the main session on its table; my own CPU copy is in 6.10.

## 8. Sealed predictions and their verdicts

Six files, hashed with `shasum -a 256` and dated with `date` before the arrays or runs that decide them; hashes are
local, not stamped outside. PREDICTIONS.md cb84c6a5 (22:06:23), -2 d3f4a7f1 (22:14:00), -3 e451f855 (22:53:10),
-4 1d0f36f6 (23:41:44), -5 0744f889 (23:44:26; its text says 23:46, the date file is right), -6 3c40ab9a (00:45:38, replication lines,
not blind to my CPU copy).

| line | what it said | read | verdict |
|---|---|---|---|
| B1 (disk, 4B) | a per-option transmission constant is not separated from the anchored plain sum (within 1 point) | 22.9 % against 1.85 %; Spearman .39 against .964 | FAILS: the closure is far worse |
| B2 (disk, 21 arms) | the rival wins; rival in [4, 12] %, closure in [10, 35] % | 12.8 and 24.0 | holds; the rival's clause missed by .8 |
| B3 a (CPU) | slope of ln(B_m/s_m) on the block index +.15, line [+.07, +.25] | -.0007 (0.6B), +.0065 (SmolLM2) | FAILS |
| B3 b | Spearman(B, s e^(.15 block)) - Spearman(B, s) >= .10 | +.09 against -.10 | holds by the letter, means nothing (both at zero) |
| B4 | KL(blocks 14..27 only)/KL(A) >= .80, plain share + .15 | .591; plain share .556 | FAILS |
| B5 | sigma x original beats the original on 60 % of 36 groups, net gain; premise a >= .10 | 42 %, net loss .27 nat; a = .114 | FAILS (premise holds) |
| S2-a | sum of block benefits / KL(A) in [.10, .45] | 1.09 | FAILS |
| S2-b | median B_l/s_l <= .35 | 1.33 | FAILS |
| S2-c | the energy closure ranks blocks better than the singles | .37 against .68 | FAILS |
| S2-d | half allocation in [.65, .81]; halves sum >= 1.15 KL(A) | .591; 1.128 | FAILS (by .01 and .02) |
| S2-e i | the gradient ranks best, Spearman >= .85 | .919; next best +.10 | HOLDS |
| S2-e ii, iii | angular closure >= plain sum + .10; angular >= energy | +.10, -.10, -.13 | hold by the letter, mean nothing |
| S2-f (SmolLM2) | at least two of the last four blocks restore under 25 % of their single KL | .58, .76, .79, .19 | FAILS its line; not refuted by its kill line |
| R1 (SmolLM2) | gradient >= .85 and single KL <= .40 | .945 and .021 | HOLDS |
| R2 | sum of block benefits / KL(A) in [.85, 1.35] | .625 | FAILS |
| R3 | attention's B_m/s_m at least 1.5 times the MLPs' | 1.58 against .29 | HOLDS |
| R4 | thinning of the MLPs: K0/sum >= 2.5, superposition in [1.2, 2.6]; whole thinned network under .15 nat | 4.33, 2.04, .014 | HOLDS |
| PREDICTIONS-3 (class test, first factor) | SUP/PS 1.08, 1.38, 1.50 x 4; K0/PS 1.0, 2.9, 3.3 x 4; C1 to C4 | the class test's table | OPEN there |
| PREDICTIONS-5 (classes, the joint) | J/PS .80 to 1.05; J/K0x in [.80, 1.20]; thinned network under .25 J; order of J/K0 | my CPU copy (6.10); the class test's table still to come | FAILS on my copy: D1 (1.35 to 5.20), D2 (.84 to 4.30), D3, D4 (by .02) |
| PREDICTIONS-3 on my CPU copy | the same numbers | SUP/PS 2.7 to 5.8, K0/PS 1.6 to 14.7 | FAILS on my copy (1 class clause of 12; C1 holds; C2 refuted) |
| PREDICTIONS-6 (replication lines, not blind to my copy) | J/PS by class; J falls as kappa rises; K0 orders the classes, PS does not | the class test's table | OPEN |

Count: of 17 lines scored on the containers, 5 hold with content (B2, S2-e i, R1, R3, R4), 3 hold emptily, 9 fail;
on my copy of the class test the two files of class numbers fail. Every line that was derived from the energy
closure or from a first-order coherence fails. The lines that hold are about the gradient, the type effect and the
K0 instability.

## 9. What does not hold

- A closure in a few numbers a group as a predictor of the joint KL or of a choice: scalar (R), with class
  constants, with net gains read on the anchor, or in two moments (a, T). Sections 5.3, 5.4, 6.4, 6.5.
- The pair (kappa, Y) as "the class input": it closes the energy only with the memory or with r2, and those belong to
  the trajectory (6.3).
- The gap's energy as the currency of a choice. Change of R after the group, of the angular gap, each times its
  downstream gains: rank -.26 to +.10 on two models. Theorem E2's local number is the right form and, in energy, an
  empty one.
- "Restoring one block of a sub-1-bit model buys a tenth of its single KL" (the energy closure read on the duel's
  arrays): it buys 1.33 times it on the 0.6B and .82 on SmolLM2 (medians).
- Amplitude matching as a rule for one group (B5). The matching of 2.1 is a property of gains of angular energy in a
  network whose stream and responses are thinned or not TOGETHER; a single full-amplitude group in a thinned stream
  helps.
- The thinned network as the zeroth order of the joint: .19 and .18 of it. It is the zeroth order of the coherent
  part, which is the small part once it is matched.
- K0 / sum as a quantity to tabulate, and a first-order closed form for it.
- The additivity of marginal benefits as a general fact (1.09 on one model, .63 on the other).
- The plain sum as a ranking of one-group moves across types under 1 bit (-.10, +.02), and my stage-1 account of
  why (a depth effect of +.15 a block): the slope is zero; the effect is the type.
- One sentence of my 23:45 checkpoint (corrected at 23:50): the final angular gap does fall when a block is
  restored (23 blocks of 28) and its measured change tracks the KL's (rank .72, .65).
- My numbers for the first factor by class and the claim that it depends on the class through its coherent share
  alone (PREDICTIONS-3, C2): refuted on my CPU copy (6.10). The rule K0x = joint: two containers only.
- "The class sets the sign of the factor": not derived here; I can only say which mechanisms exist (section 7 a).

## 10. What I could not check

- Transfer to new text: the gradient, the tables and the truth are read on the same 8 windows. The second reader's
  result (the slope keeps .69 of itself on new examples) says this is where a choice can still be lost.
- Moves between two lossy options of EQUAL bytes, which is the real decision: only restorations to the original (two
  models) and exchanges container -> GPTQ 3 bits (one model, 6.11) were run.
- Several groups at once: the gradient's sum is 45 to 80 % high on whole subsets; the pair term was not measured.
- Why an attention group weighs three times its single KL in context and an MLP half. For MLPs the raw error's
  energy on the displaced stream is .55 of its clean one, the same number as the median multiplier (.53), but group
  by group the two do not correlate (rank -.14). For attention I have no number.
- A third model, a model never opened, a model above 0.6B, any Tetra-coded model on CPU (the 4B's class numbers are
  not on disk).
- The 4B's second factor (.65 to .69) from per-group numbers.
- Per-token statistics beyond the angular gap: every moment here is pooled over tokens, position 0 out.
- Whether the class test's recipe gives the q/D I read (my clean Gram is unweighted in classq and weighted by
  1/|h|^2 in the copy; 8 validation windows where it uses 32 train windows).
- Top-1 agreement: every number here is a KL.
- The proofs are elementary and written in full; nobody else has read them.

## 11. Files (all under unify3/B-closure/)

PREDICTIONS.md to PREDICTIONS-6.md with .sha256 and .date. cpu_exp.py (the experiment, phases resumable),
run_cpu*.sh (launchers under the slots), log_*.txt. cpu/ (0.6B), cpu_s/ (SmolLM2): the small result arrays only. analyze.py to analyze10.py and closure.py (each prints what the note quotes). disk/
(scripts and their .txt outputs). parts/ (the sections of this note) and build.py (assembles them). Deleted at 00:37 and 00:44 on the coordinator's
request for disk space, all regenerable: the smokes' outputs, the untarred SmolLM2 container (it is in
theory10/e1/keep), the two gradient fields (grad.pt; their contractions grad_first_order.npz are kept) and the six
classes' error matrices (cls_L.pt; rebuilt by cpu_exp.py cls1 in five minutes). The directory holds 1.7 MB.
