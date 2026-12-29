# H-curve: what a trained network adds to a random one, and a curve of damage against size read on the original (unify3, 2026-12-28). Lines 2 to 16 are the result
1. FINDING 1, OBSERVATION (*computed* from `theory10/ladder/table.csv` and `sat/table.csv`; 6 container arms, 2 models, 1 builder; ours): write joint/sum = C x (1/R), C = K0/sum, 1/R = joint/K0. The transport discount 1/R does NOT move with the rate: .344, .341, .329 on the 0.6B and .362, .341, .342 on SmolLM2 at .6, .75, .9 b/w, while the MLP's lost response goes from .38 to .30 and the attention's from .57 to .49. C is 3.44, 3.47, 3.36 and 3.15, 3.49, 3.78: it carries what rate dependence there is, on SmolLM2 only.
2. FINDING 1, continued, OBSERVATION (*computed*, one sweep of the ORIGINAL a model, first order, float twins): the factor near 3 is NOT a first-order coherence of the clean errors: carried by the original at first order, all clean errors together cost 1.25 to 1.34 times their plain sum on the 0.6B and 1.04 to 1.11 on SmolLM2, for 3.2 to 3.8 measured. It is the original's NONLINEAR answer to a gap of finite size, and one nonlinear pass of the ORIGINAL gives it (sealed K1 HOLDS, two models, no coded group): the original run once at the displaced stream with all float-twin clean errors injected reads 2.2 to 3.1 times the first-order sum on the 0.6B and 4.0 to 4.5 on SmolLM2. It is NOT a power law of the amplitude (sealed K2 KILLED): at half amplitude the excess is already 2.1 to 3.4 and 2.6 to 5.1, and from 1/2 to 1 the KL grows with exponent 1.4 to 2.6. So the order needed is beyond the second already at a relative gap of .13 to .46, and it saturates above.
3. FINDING 2, THEOREM (ours; elementary; any weights, any gap): for an MLP whose neurons are deleted the step is d+ = d + G_K - g_r, so with a = <d,G>/|d|^2, b = |G|^2/|d|^2 the block's energy gain is Gam = [1 + 2 a (1 - kappa_a) + b (1 - 2 kappa + D)]/(1 + eta), kappa = <G_r,G>/|G|^2 the lost share of the RESPONSE, kappa_a = <d,G_r>/<d,G> the lost share of the RESTORING projection, D = |G_r|^2/|G|^2. Two numbers a block, (kappa, kappa_a), once D = kappa (measured: kappa/D = 1.006 on the original, 1.02 to 1.05 on real masks). Beside M2's scalar form p = kappa [2a + (2 - kappa) b]/(1 + eta): kappa_a replaces kappa in front of a, and the b term loses kappa, not kappa (2 - kappa): the difference kappa (1 - kappa) b is the leftover outside G, which a closure in (kappa, q, r2) must put in r2. kappa_a is in none of (kappa, q, r2).
4. FINDING 2, OBSERVATION (*computed*, original 0.6B, first-order gap of the thinned network, 1.0 b/w): the two shares differ, and by depth: kappa_a .35 to .53 for kappa .25 to .36 in blocks 1 to 9 (the removed neurons carry MORE of the restoring force than of the response), .03 to .17 for .12 to .25 in blocks 11 to 19; from block 20 the original's projection is not restoring. A scalar law with the EXACT share reads 26 to 29 % lower than the exact thinned network. So the share does not fix the KL even for a pure deletion.
5. THE CURVE, IDENTITY (ours; elementary): kappa(mask) = sum over removed neurons of phi_i, phi_i = <G_i,G>/|G|^2, additive, any weights. The best mask is the Lorenz curve of phi; another ranking gives a concentration curve above it by (Gini/2)(1 - Gini correlation) in area (KNOWN: Lorenz; Lerman and Yitzhaki); a random mask loses the count (read: .775 for .773, `mask/RESULTS.md`).
6. THE CURVE, OBSERVATION: it is a property of the ORIGINAL. With the real masks, phi read in one sweep of the original gives the direction study's kappa of the mask to .014 (1.0 b/w) and .015 (.5 b/w) in median over 27 MLPs, rank .97 and .87; with an isotropic gap, closed form, .017 and .032. The CLEAN share is not it: .21 for .27 and .42 for .50. What training adds, same sizes: Gini of phi .48 (median; .31 to .73 with depth) against .065 for Gaussian weights; half the neurons removed cost .23 of the response against .47.
7. RANDOM BASELINE, THEOREM (mean-field; machinery KNOWN: dual kernel, Li and Saad for a perturbed copy; the three maps under deletion OURS, not searched): 2 numbers a block and one kernel reproduce the referee's toy with no free parameter: K0 over joint 1.35, 1.74, 2.12 (his 1.39, 1.74, 2.05), plain sum over joint 1.12, 1.26, 1.40 (his 1.30 at .5). Linear regime: Gam_true = (1 + (1-p) chi eta)/(1+eta), Gam_K0 = (1 + (1+p) chi eta)/(1+eta): the excess has two EQUAL parts, the lost response and the correlation of the removed units' clean write with their own response. With the trained model's growth and depth the random stack gives 1.26 to 1.54: the gap to 2.7 to 3.0 is not depth or growth. Missing in the baseline: a < 0, and line 2.
8. SEALED LINES, the curve: P1 HOLDS (disk): one lognormal parameter a block read at 1.0 b/w gives the mask's kappa at .5 b/w to .027 median, rank .91; sigma .35 to 1.33, rising with depth; 1.7B median .62. P2 KILLED at .5 b/w as sealed (.056 for a line of .05; .035 at 1.0): post hoc and checked, the fault is my copy of the selection rule on 8 windows (overlap 76 to 84 % with the real kept set, chosen in sample), not the gap (line 6).
9. SEALED LINES, the KL from the original alone: NEGATIVE. Predictor B (1.135 x plain sum read on the original with float twins), hashed before any joint was opened: 0.6B LEVEL holds at 9.2 %, SHAPE KILLED (+26, +28, +15, +7 % on the ratios to 1.0 b/w). On SmolLM2, sealed before its pass: level 35.3 % (line 30), shape +40 % at .5 b/w; the post hoc pick T2 (2.7 % on the 0.6B's ratios) is KILLED (+11 to +102 %). The 0.6B's 9.2 % was luck. Split, sealed first (G lines): the attention twin is the main fault (1.3 to 1.8 times the measured attention singles, G3 HOLDS); the MLP half read on the pure mask is .89, .85, .79 of the measured MLP singles (G2 missed by .018); the single-block damage of an MLP is read to a median ratio of .96, rank .68 (G1's .80 MISSED).
10. THE MASK LAW CORRECTED (coordinator's question; a frozen law on KNOWN joints, my own sealed expectation contradicted: NOT a blind test; *measured*, ten arms, 2 models, 51 min of GPU, `mc/judge2.out`): IDENTITY E = -F_r + C, C the field of the KEPT part (refit of down, coding of gate and up), so I = -G_r + [C(h+d) - C(h)]. MC = the removed response read on the original with the mask, plus C in V1's clean form on the kept part: 3.09 % of mean absolute KL error, 10 arms of 10 within 15 %, worst +6.4, top-1 within .66 point (F 3.30, V1 3.34, 1.135 x sum 4.60: not separated from F or V1), where MA reads 26.75. Its MLP share equals F's probe to .012 on every arm. MCv, which runs no coded group on a displaced stream: 4.22. Sealed lines: C1 (MC0 16 to 28 %: the double count does not rescue the route) HOLDS at 21.1; C2 holds (9 of 10); C3, my expectation of 12 to 25 % for MC, FAILS; C4 holds. MA's fault is the missing kept field; I named both faults and sized the wrong one as the cause.
11. FOR THE COMPASS: the answer to the criterion stays NO: MC costs 2.5 coded passes a group and MCv 2, against 1 for assembling, and neither is separated from V1. What changes: (a) for a container MLP the lost response splits EXACTLY into a part read on the original with the mask (lines 5 and 6) and the kept part's field, and a clean reading of the second closes the KL as well as a displaced probe on ten arms; the kept field is mostly the REFIT of down (a D x D map carries .64 to .87 of it), which is a closed form in the original and the mask: the MLP half of a FLOAT container is then original-only (not run); (b) the second number a block, kappa_a; (c) the factor 3 is the original's nonlinear answer, read by one nonlinear pass of the original. What does not follow from the curve alone: the model's KL (plain sum on float twins: shape killed on two models; first-order thinned network: drifts with opposite signs; .34 x K0 on float twins: one model of two).
12. IS THIS THE "CURVE OF QUALITY AGAINST SIZE READ ON THE ORIGINAL"? For the lost response of each block against the share kept: yes, to .015 to .03 given the mask, on one model family (0.6B; 1.7B and SmolLM2 only through medians). For the model's damage against bits: no, not at any precision I can defend (35 % level, 40 % shape on the second model).
13. WHAT WOULD REFUTE THE PART THAT HOLDS, on a model never downloaded (P4, sealed, not runnable tonight): with the builder's own masks, phi read on the original gives the mask's kappa of each MLP at two rates with a median error above .04; or the trained Gini is not well above the Gaussian one of the same sizes.
14. FIRST EXPERIMENT, NOW RUN (sealed 00:20:31, 2 nonlinear passes of the original a rate, CPU, 216 s and 142 s): K1 holds, K2 killed (line 2). The one-constant predictor it suggests, joint = .34 x K0_float (K4, the constant NOT blind): errors -23, -24, -23, -14, -16 % on the 0.6B with the SHAPE within 10 % (ratios -8, -10, -8, +2 %), and -5, -10, -13, -28, -35 % on SmolLM2 with the shape off by +10 to +45 %: K4 FAILS on the second model. Third time tonight that an original-only reading has the right shape on one model and not on the other. BLIND ARM FOR MC, RUN at the coordinator's instruction (0.6B at .7 b/w, never built; lines hashed 01:51:15 before the build, predictions hashed 02:36:34 before the assembly at 02:37:17; last section): joint 1.7617 nat; MC -0.37 % (BL1 HOLDS), MCv +2.13 % (BL2 HOLDS), V1 +1.58, F -5.55, 1.135 x sum -2.88; the interpolation of the neighbours' joints +1.89 %: MC is nearer than it (BL4; I had given that odds of .25), not separated over windows ([-6.15, +.64]). One arm, one model, a rate between two known ones.
15. SECOND EXPERIMENT (the criterion's own test, a DECISION): at equal total of kept neurons at .75 b/w, the uniform allocation against the one read on the original (blocks 0 to 4 and 26, 27 keep .45 to .75, blocks 5 to 15 .20 to .30; model-internal gain 9.5 % on the MLPs' sum, section 3.3), and at equal count a block the builder's energy rule against the net step of line 3; each candidate assembled as a FLOAT thinned model (one forward pass, no coder). The regret against the builder's choice is read directly. Not run: it is an assembled model, outside my brief.

Labels as in COMMON.md. Numbers: *measured* (a run of the lab, file given), *computed* (by me, script and output named), *estimated*.
Everything is in `/Users/pjmalandrino/llvq-sub1bit-runs/unify3/H-curve/`.

## 0. What was read, what was run, deviations

Read: COMMON.md; `unify2/SYNTHESIS.md` lines 1 to 360 and 431 to 783; `unify2/DOSSIER.md`; `unify2/CRIT/NOTE.md` 1.3 to 1.6,
3.0, 3.1 and the toy's listing; journal points 240 to 252; the code of `theory10/direction/kder.py`, `ank.py`,
`theory10/mask/mask.py`, `build_sub1.py`, `laws.py`, `lab.py`, `law.py`, `core.py`, the builder `carto.py` (MLP and
attention parts) and `neurons.py` (header). After the hash of the KL lines: `theory10/mask/RESULTS.md` in full,
`ladder/table.csv`, `sat/table.csv`, `mask/windows/run_*.npz` (fields `kappa_*`), and, after the hash of the G lines,
the single-group KLs of three arms. NOT read: M1, M2, M3 notes themselves (their content as the synthesis gives it),
the prior-art files, the second reader's report, journal 226 to 239 and 253 onward, the other leads' directories.

Run, all mine, outputs beside the scripts:
- `p1.py` (disk, seconds). `meanfield.py` (numpy, no model, 2 threads): maps against my own simulation.
- `hc.py run`: ONE sweep of the original Qwen3-0.6B-Base, 8 validation windows of 512, CPU, 333 s, under
  `unify3/CPU-MODEL`. It carries 17 tangent streams in forward mode (arithmetic of about 20 forward passes): no model
  other than the original is run and no stream is displaced; the tangents were checked against finite differences
  (relative error 1.5e-5) and the attention against the module (1.5e-7) on a toy.
- DEVIATIONS from "ONE pass", each declared at the time to the main session: (a) `hc2.py run s`, the same sealed
  procedure on SmolLM2 (lines hashed first), to have a model the predictors were not built on; (b) `hc2.py run q`
  with HC_EXTRA=1, the diagnostic tangents the coordinator's question on the mask law needed; (c) `hc3.py run q`, the
  plain sum split into its two halves (lines hashed first); (c') `hc4.py run q` and `run s`, the original at the
  displaced stream with the float twins' errors (K0 on float twins; lines hashed first; 216 s and 142 s). (d) The first sweep used 4 threads (the lab's own
  convention in `theory/common.py`); the slot rule written afterwards says 2; the later sweeps use 2. (e) At the
  coordinator's instruction, `mc/main.sh stage1` on the Mac GPU under `encoder-law/GPU-BUSY`.
- Read from coded files: the zero columns of the containers' `down` matrices (`an2.py`), after P2 was judged.

Hashes (local, no outside stamp): PREDICTIONS.md 7bc48167 at 22:07:57; PREDICTIONS-KL.md cb193622 at 22:19:55, before
`mask/RESULTS.md` or any joint was opened; PREDICTIONS-S.md 1562baa6 at 22:25:05; PREDICTIONS-G.md 532c7318 at
22:35:07; `mc/LINES-MC.md` dd39e81e at 22:51:26; PREDICTIONS-K0.md cfe418b7 at 00:20:31.
INCIDENT (not mine; the main session rebuilt it): the shared Python environment under /private/tmp was emptied by the
system at 00:00. `hc3.py` (first try) and six arms of the corrected mask law died on import and were rerun on the
rebuilt environment (same pinned versions, same path). Arms measured BEFORE: q 1.0, s 1.0, s .75, q .5. AFTER: the six
others, `hc3`, `hc4`. Gate: `mc.py` reruns MA on every arm and compares it with the stored one.

## 1. The random baseline (item 1 of the brief)

### 1.1 Statement
THEOREM (mean-field). Hypotheses: a pre-norm residual stack h+ = h + F_k(n(h)), F_k(x) = Dn_k [act(G_k x) * (U_k x)], the
three matrices of each block Gaussian and independent of the other blocks, widths large at fixed D/n, each block
scaled so that its clean write has energy eta_k times the stream's; a mask independent of the weights removing a
share p of the hidden units. Let q = |h|^2, qh = |hhat|^2, c = <h, hhat> (a token, in expectation), rho = c/sqrt(q qh),
s2 = eta q, and kap(rho) the block's normalised dual kernel (kap(1) = 1, chi = kap'(1)). Then
    true model:    qh' = qh + (1 - p) s2,                    c' = c + (1 - p) s2 kap(rho)
    K0:            qt' = qt + s2 (1 + p - 2 p kap(rho_t)),    c_t' = c_t + s2 (kap(rho_t) - p)
    one block k alone, carried by the original: start q - p s2 for both, then qs' = qs + s2, c' = c + s2 kap(rho_s),
and behind the final norm a random head sees only rho: (z, zhat) is a Gaussian pair of correlation rho_N.
Proof. Conditionally on the two streams, the hidden activations a(x), a(xhat) are exchangeable over units with
<a(x), a(xhat)>/|a(x)|^2 = kap(rho) (definition of the dual kernel; the norm makes |a|^2 the same on both). Dn has
independent columns, independent of the streams entering the block, so <Dn u, Dn v> = <u, v> s2/|a|^2 and
<h, Dn u> = 0 in the limit. The coded block writes Dn (1 - Pi) a(xhat): its energy is (1 - p) s2 and its overlap with
the clean write Dn a(x) is (1 - p) s2 kap(rho). K0's stream is ht' = ht + F(ht) - Dn Pi a(x): energy
qt + s2 + p s2 - 2 p s2 kap(rho_t); overlap with h' = h + F(h): c_t + s2 kap(rho_t) - p s2. The single-block line is the
same algebra with one source. QED. Status: the machinery is KNOWN UNDER ANOTHER NAME (signal propagation by the dual
kernel; a reference network and a perturbed copy closed in a few numbers a layer, Li and Saad, as the bibliographer
quotes them); the three maps for deletion, K0 and the plain sum are OURS as far as I know (not searched).

COROLLARY (linear regime, R = |d|^2/|h|^2 = 2 (1 - rho) to first order).
    R' = Gam R + p eta/(1 + eta),   Gam_true = (1 + (1 - p) chi eta)/(1 + eta),   Gam_K0 = (1 + (1 + p) chi eta)/(1 + eta).
In the notation of the synthesis a = 0 and b = chi eta. The excess of K0, 2 p chi eta/(1 + eta) a block, has two EQUAL
parts: (i) the lost response, -p b; (ii) a cross term: a removed unit's write keeps its energy when its input is
rotated, so <g_r, G_r> = -|G_r|^2/2, and K0, which adds G to -g_r, pays +p b for it. D/n does not enter the ratio (it
enters the share a matrix map carries, the referee's 3.9, and the fluctuations).
For the gated SiLU unit with input gain 1.3 (the referee's toy), chi = 2.07 (*computed*): the random stack is in the
chaotic phase, Gam_true > 1 as soon as (1 - p) chi > 1, and both recursions leave the linear regime within 8 blocks.

### 1.2 Numbers (*computed*, `meanfield.out`, `meanfield3.out`)
| | p = .25 | p = .5 | p = .75 |
|---|---|---|---|
| K0 over joint, maps | 1.35 | 1.74 | 2.12 |
| my simulation, D = 256, 768 units, 8 blocks, 3 seeds | 1.35 | 1.74 | 2.11 |
| the referee's toy, D = 48 (his table) | 1.39 | 1.74 | 2.05 |
| linear formula | 1.36 | 1.85 | 2.52 |
| plain sum over joint, maps | 1.12 | 1.26 | 1.40 |
| my simulation | 1.14 | 1.26 | 1.41 |
| K0 over plain sum, maps | 1.20 | 1.38 | 1.51 |
The referee's 1.30 for the plain sum at p = .5 is reproduced at 1.26. With depth at p = .5 the maps give 1.29, 1.74,
2.14, 1.73, 1.42 at 4, 8, 16, 32, 64 blocks (his 1.54, 1.74, 1.90, 1.88 at 4 to 32: same rise and fall, not the same
numbers; his depth series is another script that I did not rerun). A disclosed bug: my first simulation of the
plain sum bound the block's matrices late and gave 7 to 17; fixed, it gives the table.

### 1.3 The gap to the real containers
With the trained model's growth and depth (eta .265, 28 blocks) the random stack gives 1.26, 1.41, 1.54 at p = .25,
.5, .75 (`meanfield.out`, part 4): LESS than at 8 blocks, because the thinned random stack itself decorrelates
(1 - rho = .74 at 32 blocks). So the gap between the toy's 1.7 to 2.3 and the containers' 2.7 to 3.0 is not depth and
not growth. What the baseline lacks, each read on arrays:
- It has a = 0. On the original 0.6B, along the first-order gap of its own thinned network, the MLPs have a = -.09,
  b = .29 to .30, eta = .12 and the attentions a = 0, b = .15, eta = .07 (medians over blocks 5 to 27, `an1.out`).
- In it the errors of different blocks are independent, so joint < sum (.71 to .89). Measured: joint/sum 1.11 to
  1.29 (six arms).
- In it the ratio moves with the share removed (1.35 to 2.12). Measured it does not: K0/joint is 2.91, 2.93, 3.03 on
  the 0.6B and 2.76, 2.93, 2.92 on SmolLM2 while the share of neurons removed goes from .71 to .57.
- First order does not give the measured C either (line 2 above; section 6). What is missing is a finite-gap
  property of the trained original, and I have no derivation of 3.
Energy selection in a random stack: keeping the units of largest output energy instead of a random half lowers the
joint KL from .897 to .776 at D = 256 and from .937 to .678 at D = 48 (`meanfield.out`, part 5): at the toy's
width the selection alone is worth a quarter of the KL, at the 0.6B's width little (section 2.4).

## 2. The response-concentration curve (item 2)

### 2.1 Objects
MLP of one block: F(x) = sum_i d_i a_i(x), d_i the columns of down. Inherited gap d at the clean stream h.
g_i = d_i a_i(n(h)), G_i = d_i [a_i(n(h + d)) - a_i(n(h))], g = sum g_i, G = sum G_i. <u, v> = sum over tokens, positions 1
onward, of u.v/|h|^2. M_ij = <G_i, G_j>, an n x n Gram. Removed set r, kept set K.
phi_i = <G_i, G>/|G|^2 (response share), psi_i = <g_i, g>/|g|^2 (clean share), alpha_i = <d, G_i>/<d, G> (restoring share).
Each sums to 1 over neurons; each can be negative.

### 2.2 Theorems
H1. IDENTITY (ours; elementary). For a deletion (theorem T1 of the synthesis: I = -G_r):
    kappa = <G_r, G>/|G|^2 = sum_{i in r} phi_i;   D = |G_r|^2/|G|^2 = sum_{i,j in r} M_ij/|G|^2;   Y = sum_{i,j in K} M_ij/|G|^2;
    kappa - D = <G_r, G_K>/|G|^2;   kappa_a = <d, G_r>/<d, G> = sum_{i in r} alpha_i;   Q = -<e, g>/|g|^2 = sum_{i in r} psi_i.
kappa is LINEAR in the mask, D and Y quadratic. Checked: sum of phi over the removed set equals the direct inner
product to 1.7e-8 on the toy.
H2. THEOREM (best mask for the share). Among masks removing a share p, the smallest kappa is L_phi(p), the Lorenz
curve of phi (the sum of the pn smallest phi_i). It is convex, L(0) = 0, L(1) = 1, L(p) <= p, with equality for all p
iff all phi_i are equal; its slope at p is n times the p-quantile of phi. KNOWN UNDER ANOTHER NAME: Lorenz curve.
H3. THEOREM (a mask chosen by another criterion c). kappa_c(p) = sum of phi over the pn neurons of lowest c: the
concentration curve of phi with respect to c. L_phi(p) <= kappa_c(p) <= 1 - L_phi(1 - p), and
    integral over p of (p - kappa_c(p)) = cov(n phi, F_c) = (Gini_phi/2) x Gam(phi, c),
F_c the fractional rank by c and Gam the Gini correlation cov(phi, F_c)/cov(phi, F_phi). KNOWN (Lerman and Yitzhaki;
Kakwani's concentration index; quoted from memory; both identities and the variance checked numerically, `h3check.out`). So the area a criterion loses to the best one is
(Gini/2)(1 - Gam). A mask drawn at random: E kappa = p, Var kappa = p (1 - p) CV_phi^2/(n - 1) (sampling without
replacement). OBSERVATION (`mask/RESULTS.md`, *measured*): the random masks lose .775, .711, .635, .572, .516 for
.773, .711, .633, .570, .516 of the neurons removed, ten arms.
H4. Correlation between neurons. Under H (M_ij = 0 across r and K) kappa = D and phi_i >= 0 are energy shares; in
general kappa/D = 1 + <G_r, G_K>/|G_r|^2. Read: 1.006 to 1.008 on the original 0.6B along the first-order thinned gap,
1.02 to 1.04 on SmolLM2 (`an3.out`), 1.02 on the laws' own streams (MA's rows, `mask/windows`), 1.03 to 1.05 in M1.
Negative phi_i: .1 % of the neurons. The correlation between removed and kept responses is a 1 to 5 % effect.
H5. THEOREM (the energy step; ours; elementary). Exactly, for a deletion: Fhat(h + d) - F(h) = F_K(h + d) - F(h) = G_K - g_r, so
    d+ = d + G_K - g_r,
    |d+|^2 = |d|^2 + 2 (1 - kappa_a) <d, G> + (1 - 2 kappa + D) |G|^2 + |g_r|^2 - 2 <d, g_r> - 2 <G_K, g_r>.
With a = <d,G>/|d|^2, b = |G|^2/|d|^2: Gam = [1 + 2 a (1 - kappa_a) + b (1 - 2 kappa + D)]/(1 + eta), and with D = kappa:
    Gam = [1 + 2 a (1 - kappa_a) + b (1 - kappa)]/(1 + eta).                                  (the two-number form)
The source is |g_r|^2 (the clean curve, quadratic in the mask) and two cross terms: <d, g_r>, the overlap of the
inherited gap with what this block removes (where joint > sum can come from), and <G_K, g_r>.
Confronted with the closure R' = (Gam_0 - p + Lam q) R + q of the dynamics note with its scalar p = kappa [2a + (2 -
kappa) b]/(1 + eta): (i) in front of a stands kappa_a, not kappa; (ii) in front of b stands kappa, not kappa (2 - kappa):
the scalar form removes (1 - kappa)^2 of the response's energy where a deletion removes (1 - kappa); the missing
kappa (1 - kappa) b R is the energy of the leftover outside G (T1's bound, attained under H), which a closure in
(kappa, q, r2) must book as fresh energy growing with R, that is in its Lam; (iii) kappa_a is in none of the three.
The random stack is the special case a = 0, kappa = D = p, cross terms 0.
H6. Random weights. phi_i = |d_i|^2 E[da_i^2]/sum is exchangeable with a small spread: CV^2 = 2/D from the column norms
plus the spread of the units' own slopes. *Computed* for Gaussian weights at the 0.6B's sizes (1,024 x 3,072,
isotropic gap, `alloc.out`): Gini .065; the BEST mask removing .516 of the units loses .469, removing .773 loses .737.

### 2.3 Which "response": clean stream, isotropic gap, the gap itself
- Clean stream (psi): one pass, no gap. It is the wrong object for the lost response: with the real masks the clean
  share removed is .211 at 1.0 b/w and .422 at .5 b/w where the direction study reads .266 and .502 (median error
  .075 and .131, `an2.out`). The neurons of low output energy answer a gap more than they write.
- Isotropic gap (phi_iso): one pass, closed form in the unit's own slopes, no gap needed. Median error .017 and .032.
- The first-order gap of the thinned network, carried in the same sweep (phi): .014 and .015.
The builder ranks by the CLEAN energy |d_i|^2 E[a_i^2/|y|^2]. Against the best mask for the response the loss is
small: .234 for .209 at 1.0 b/w and .477 for .435 at .5 b/w (my masks, `an1.out`).

### 2.4 What the trained network adds
OBSERVATION (*computed*, `alloc.out`, `an1.out`; one model). Gini of the response shares, 27 MLPs of the 0.6B: median
.48, from .31 (block 2) to .73 (block 27), rising with depth; Gaussian weights of the same sizes: .065. Half the
neurons removed: .23 of the response lost (builder's rule) against .47 (best mask, Gaussian). One parameter a block
describes the curve between the two known rates (P1): kappa(p) = Phi(Phi^-1(p) - sigma_k), sigma_k from .35 to 1.33 on
the 0.6B (median .66), .62 in median on the 1.7B. The lognormal is a description fitted to two points a block, not a
law: its error at the second rate has a sign (+.027: the true curve has a heavier top).

## 3. From the curve to the model (item 3)

### 3.1 What the brief asked, and what holds
With the thinned network as zeroth order, a block's step is H5. A scalar closure in the share alone is REFUTED by
the original's own first-order arithmetic (`an4.out`, 0.6B, five rates): replacing the exact kept response G_K by
(1 - kappa) G with the block's own exact kappa lowers the final gap energy by 33 % and the KL by 26 to 29 %. Two
causes, both in H5: the leftover's energy kappa (1 - kappa) b, and kappa_a.
kappa_a against kappa (*computed*, `an4.out`, 1.0 b/w, by block): blocks 1 to 9: kappa_a .35, .46, .43, .49, .50, .53, .49,
.47, .43 for kappa .25, .36, .33, .30, .34, .31, .29, .30, .27; blocks 11 to 19: .30, .17, .17, .13, .11, .07, .11, .03,
-.04 for .23, .23, .25, .25, .24, .20, .21, .18, .17; blocks 20 to 26: <d, G> is zero or positive, the ratio has no meaning.
Pooled over blocks 5 to 27 (weighted by <d,G>): .33 to .54 from 1.0 to .5 b/w, for a median kappa of .23 to .45. Size:
with a = -.09 a difference of .2 between the two shares moves an MLP's gain by .036/(1 + eta), the size of the 0.6B's
whole leak (.043 in the dynamics note). ASSUMPTIONS in these numbers: first order; my masks; a crude attention twin
feeding the gap; one model.

### 3.2 Predicted damage against bits: what I froze and what happened
Frozen (PREDICTIONS.md, P3): float twins read on the clean stream of the original (the mask for the MLPs; for the
attention a rank cut of q, k, v, o in the metric of their inputs, no refit of o), then
B = 1.135 x (plain sum of the twins' errors carried by the original at first order, read at second order) and
A = the first-order gap of the thinned network read through the true head. Results in section 4.3: negative.
ASSUMPTIONS that failed: (i) the attention twin (its clean error exceeds the attention's output energy in blocks 21
to 25 at .5 b/w); (ii) a constant joint/sum (it moves from 1.14 to 1.29 on SmolLM2); (iii) second order at a
relative gap of .35 to .60.

### 3.3 Which blocks should keep more
At a fixed total of kept neurons, equalising the marginal response share across the 27 MLPs (greedy on the curves,
`alloc.out`) moves the mean kappa from .235 to .230 at 1.0 b/w and from .458 to .456 at .5 b/w; the largest kappa
falls from .36 to .30 at 1.0 b/w; the kept share would go from .22 (block 27) to .74 (block 5). The uniform
allocation is already near the optimum FOR THE SHARE: the curves' slopes at the cut are close. An allocation that
would matter needs the block's weight in the KL, which the share does not give.
With the weights read on the original (section 4.4; `alloc2.out`; APPROXIMATION: additive in blocks, second order,
clean energy additive over neurons, pure masks): at .75 b/w and the same total of kept neurons, equalising
weight x marginal clean energy lowers the model's own sum of single-block damages by 9.5 %. Blocks 0 to 4 and 26, 27
keep more (.45 to .75 for a uniform .367), blocks 5 to 15 less (.20 to .30). This is the allocation the lead proposes;
it is a CONJECTURE until two containers are assembled, and the measured singles say my weights of blocks 21 to 27
are too small, which pushes the same way.
CONJECTURE (from H5, not tested): the right marginal value of a neuron in block k is not its energy but
    m_i = (its clean write's energy and overlaps) - R_k [2 a alpha_i + b phi_i],
so that deleting a neuron that answers the gap without restoring it (phi_i large, alpha_i small) can LOWER the
damage when the inherited gap R_k is large. Second experiment of the head lines.

## 4. Checks on arrays (item 4)

### 4.1 P1, disk (`p1.out`)
27 MLPs of the 0.6B, `by_block_k.csv`, columns kp and share. sigma_k at 1.0 b/w: median .664, .354 to 1.334. Predicted
kp at .5 b/w: median signed error +.027, median absolute .027, largest .079, Spearman .91. Lines: [.00, +.06], .045,
.85: HOLDS. Rivals: the count .272; proportional to the share removed .097; a constant shift that uses the
target's own median .017 (not a predictor). P1b, 1.7B: sigma median .624, in [.50, .85]: HOLDS (weak).
The container's kappa minus the mask's: +.042 at 1.0 b/w, -.002 at .5 b/w (medians), as M1 reads.

### 4.2 P2, one sweep (`an1.out`, `an2.out`)
As sealed (my copy of the builder's rule on the sweep's own 8 windows): 1.0 b/w median absolute error .035, signed
-.035, Spearman .98; .5 b/w: .056, -.056, .89. KILL line .05: KILLED at .5 b/w; the expected .03 is missed at both.
Post hoc, after the verdict: the real masks (zero columns of the containers' down, nothing else read) overlap mine
at 84 % (1.0) and 76 % (.5). Summing MY phi over the REAL removed sets: median error .014 and .015, signed -.008 and
-.006, Spearman .97 and .87. With the isotropic gap: .017 and .032. So the miss is the mask (chosen on 8 windows of
512 instead of 32 of 2,048, and chosen on the tokens it is read on, which biases the share low by .03 to .05), not
the gap. Against MA's own medians (`mask/RESULTS.md`) my own-mask medians differ by -.002 to +.044 on the 0.6B and
+.006 to +.034 on SmolLM2; the weak "beside" line of PREDICTIONS-S.md (within [-.08, +.01]) fails at two rates of five.

### 4.3 P3 and the second model (`an3.out`)
Measured joints (*measured*, `mask/RESULTS.md`): 0.6B 2.402, 2.015, 1.694, 1.389, 1.243; SmolLM2 3.212, 2.800, 2.357,
2.098, 1.979 at .5, .6, .75, .9, 1.0 b/w. Mine are on 8 windows of 512, a subset of the bench's positions.
| | 0.6B level, % | 0.6B ratios to 1.0, % | SmolLM2 level, % | SmolLM2 ratios, % |
|---|---|---|---|---|
| B (sealed, primary) | +13.9, +15.1, +3.6, -3.9, -9.8; mean 9.2 | +26, +28, +15, +7 | -24, -31, -36, -40, -45; mean 35.3 | +40, +26, +17, +9 |
| A (sealed, secondary) | +5, +5, +11, +24, +43; mean 17.5 | -26, -26, -22, -13 | +18, 0, -6, -22, -26; mean 14.4 | +59, +35, +27, +5 |
| T2 (post hoc on the 0.6B, sealed for SmolLM2) | -4, -5, -11, -8, -6; mean 6.8 | +2, +1, -5, -3 | +28, +4, -11, -29, -36; mean 21.9 | +102, +63, +39, +11 |
| static sum of the twins' errors, no transport | mean 37 low | -10 to -13 | mean 71 low | +15 to +83 |
Verdicts. 0.6B: LEVEL of B holds (line 30 %); SHAPE KILLED (two ratios beyond 25 %, mean 18.8 for a line of 15); I
had written "too steep" in the hashed file after seeing the twin's clean errors and before opening the truth.
SmolLM2: B's level misses its line (35.3 for 30; not beyond the kill at 50); its shape fails again in the same
direction, as predicted; T2 KILLED (kill at 20 % on a ratio). A drifts UP with the rate on the 0.6B and DOWN on
SmolLM2: my sealed expectation "upward as MA" is wrong on the second model.
Reading. On the 0.6B the level agreed and the shape did not; on SmolLM2 the plain sum I read on the original has the
RIGHT shape against the measured plain sum (.69, .67, .68 at .6, .75, .9 b/w) and is a third low, while on the 0.6B it
reads 1.20, 1.08, .94. Nothing transfers. The 0.6B's 9.2 % is two errors cancelling.

### 4.4 The two halves of the plain sum, and the single-block damage (`an5.out`; lines sealed in PREDICTIONS-G.md before the sweep and before the single-group KLs were opened)
`hc3.py run q`: the plain sum read on the original, MLP twins alone and attention twins alone (their sum reproduces
the sealed S to 4 %), and the damage of each MLP's pure mask alone at .75 b/w. Measured single-group KLs: `ladder/` and
`sat/windows`, 32 windows. In the measured plain sum the 27 attentions carry .29 to .30 and the 28 MLPs .70.
| | .6 b/w | .75 b/w | .9 b/w |
|---|---|---|---|
| measured singles, MLPs / attention, nat | 1.206 / .496 | 1.000 / .429 | .872 / .382 |
| mine over measured, MLP half | .888 | .845 | .794 |
| mine over measured, attention half | 1.826 | 1.629 | 1.304 |
- G3 HOLDS: the attention twin is the main fault of predictor B's shape on the 0.6B (too large by 1.3 to 1.8, and
  falling too fast: largest over smallest 1.40 for a line of 1.25).
- G2: largest over smallest 1.118 for a line of 1.10: the line is MISSED by .018, not killed (kill at 1.25). G2' HOLDS:
  the MLP half read on the pure mask decreases against the measured one as the rate rises and is below 1 (-11 to
  -21 %): what a pure mask leaves out, the kept part's field, weighs more at the higher rates (section 5.4).
- G1 (the curve gives the single-block damage, 28 MLPs, .75 b/w): Spearman .68 for a line of .80: MISSED, not killed
  (kill under .60); median of mine over measured .96, inside [.5, 1.3]. Blocks 0 to 20 are read within .78 to 1.63 of
  the measured; blocks 21 to 27 are too low (.43 to .65): 0.082 for 0.127 in the last block.
- The mask's clean error energy ALONE has no relation to the measured single-block damage (rank .03): the weight of
  a block is everything. Read on the original, in nat per unit of removed relative energy: .3 to .9 in blocks 0 to
  20, then 1.0, 1.2, 1.6, 1.7, 2.2, 3.7 and 12 in the last block (a factor 40).

### 4.5 The readout weight of a direction (OBSERVATION, original alone, `an3.out`)
Nat of KL per unit of final relative gap energy, read through the true head: for the static sum of the twins' errors
(minus a share of the token's own writes, no transport) 6.2 to 10.9 on the 0.6B and 5.9 to 7.6 on SmolLM2; for the
same errors with random signs, carried by the original, 2.63 to 2.70 and 2.39 to 2.44, constant across rates. The
dynamics note's "8 nat for the containers' gap against 3 to 4 elsewhere" is therefore read on the ORIGINAL alone as a
property of the direction "minus the token's own writes". Second order for the second figure, true head for the first.

## 5. The mask law's failure (the coordinator's question; NOT blind)

### 5.1 The exact form
For a container MLP, Fhat = (kept neurons with coded gate and up, refitted and coded down). IDENTITY:
    E(x) = Fhat(x) - F(x) = -F_r(x) + C(x),  C = Fhat - F_K;     I = -G_r + [C(h + d) - C(h)].
The removed response is the whole interaction of the mask: its regression on G and its leftover, with their true
covariance and their true correlation with the gap. What is left to model is the interaction of the KEPT coder.

### 5.2 What MA does, from the code and the arrays
`mask.py`, `upd`: x' = x + G + f - L + rho eps + sqrt(|G|^2/|g|^2 - rho^2) |eps| z, with eps = f + Q g - b |h| the residual of
the WHOLE clean error and, for MA, L = G_r. In law F, L = Q'G is the regression part only, and the draw stands for the
leftover. In MA the leftover is in G_r AND in the draw. *Computed* from `mask/windows/run_*.npz` (field `kappa_*`, MLP
medians, 0.6B, .5 to 1.0 b/w): energy of L over |G|^2: MA .433, .369, .273, .231, .238 (share/1.02: the whole removed
response); F .366, .311, .250, .203, .177 (share/1.17 to share/1.49). F's map carries .87 of the removed response's
energy at .5 b/w and .68 at 1.0 b/w on equal shares: the referee's p + (1 - p) D/n gives .85 and .68.
Second fact: MA's share is LOWER than F's from .75 b/w up on the 0.6B (.282, .234, .236 for .327, .295, .265): the kept
neurons' own loss (coding of gate and up) is not in MA. On SmolLM2 it is higher at .5 and .6 b/w (.526, .453 for .480,
.434) and equal within .02 above.

### 5.3 Sizing, first order, the original alone (`an4.out`; 0.6B; own masks; crude attention twin)
| on top of the exact thinned network | KL factor at .5, .6, .75, .9, 1.0 b/w |
|---|---|
| F's draw built on the mask's own clean residual (the double count) | 1.028, 1.034, 1.032, 1.049, 1.052 |
| kept neurons answering 6 % less | .940, .920, .906, .895, .892 |
| the exact kept response replaced by (1 - kappa) G | .743, .737, .734, .708, .725 |
The draw's energy is .08 to .15 of |G_r|^2; the share of the mask's clean error that a D x D map of g leaves is .10 to
.19 (in sample, corrected), for the referee's (1 - p)(1 - D/n) = .15 to .32.
So the two faults are real and SMALL: applied to MA's measured errors (-.3, +11.4, +29.3, +38.6, +41.0 %) they leave
about -1, +6, +13, +14, +25 %. I RETRACT the sentence of my checkpoint that the route failed by construction. Caveat:
MA's draw also holds the kept coder's residual, which this sizing leaves out.

### 5.4 The corrected law, sealed, and its first numbers
`mc/LINES-MC.md` (dd39e81e, 22:51:26): MC0 = the removed response alone; MC = MC0 + the kept coder's interaction in
V1's clean form on the kept part; MCv = MC with the attention by its clean map (no displaced coded pass at all).
Sealed expectation: MC0 about 22 % and MC about 19 % of mean absolute error on the ten arms, both failing 15 %;
"12 % or less for MC0 means my sizing is wrong".

STATUS of what follows: a frozen law on arms whose joints I knew; my own sealed expectation contradicted on MC; NOT a
blind test. *Measured*, Mac GPU, 32 validation windows, 2 draws, `mc/windows/run_*.npz`, `mc/judge2.out`. `mc.py` ran
with no fix; it reruns MA on every arm and finds the stored one to 0.0 point on the ten; weights and joints equal
`theory10/mask`'s. Stage 1 (q 1.0, s 1.0, s .75) at the coordinator's instruction; stage 2 by the coordinator's rule
(MC within 15 % on the three), hashed first (`mc/STAGE2.sha256`, 23:25:51; `STAGE3.sha256` for the relaunch).
Environment: q 1.0, s 1.0, s .75, q .5 ran before the shared environment was emptied at 00:00; the six others on the
one rebuilt at 00:03; the gate (MA reproduced on the first arm after the rebuild, s .6) reads 0.0 point. GPU: 3,041 s.
| arm | joint, nat | MA | MC0 | MC | MCv | F | V1 | 1.135 x sum |
|---|---|---|---|---|---|---|---|---|
| q .5 | 2.402 | -0.3 | -5.3 | -2.8 | -1.7 | -6.9 | -2.0 | -5.7 |
| q .6 | 2.015 | +11.4 | +5.9 | -0.6 | +2.6 | -6.0 | +2.0 | -4.2 |
| q .75 | 1.694 | +29.3 | +23.7 | +1.3 | +3.3 | -4.6 | +1.6 | -4.3 |
| q .9 | 1.389 | +38.6 | +31.8 | +1.7 | +8.1 | -5.2 | +5.9 | +2.5 |
| q 1.0 | 1.243 | +41.0 | +36.1 | +1.2 | +7.5 | -6.8 | +5.2 | +1.6 |
| s .5 | 3.212 | +7.5 | +2.0 | +3.1 | +2.5 | -0.1 | +4.1 | +6.4 |
| s .6 | 2.800 | +18.7 | +11.0 | +3.1 | -0.1 | -0.2 | +1.3 | -0.4 |
| s .75 | 2.357 | +32.4 | +23.6 | +4.8 | +3.1 | +1.0 | +4.4 | -4.6 |
| s .9 | 2.098 | +41.1 | +32.5 | +5.8 | +5.3 | +0.8 | +1.8 | -12.2 |
| s 1.0 | 1.979 | +47.2 | +39.4 | +6.4 | +8.2 | +1.4 | +5.1 | -4.2 |
| mean absolute | | 26.75 | 21.14 | 3.09 | 4.22 | 3.30 | 3.34 | 4.60 |
| 0.6B / SmolLM2 | | 24.1 / 29.4 | 20.6 / 21.7 | 1.51 / 4.68 | 4.63 / 3.82 | 5.90 / .69 | 3.33 / 3.34 | 3.65 / 5.56 |
Within 15 %: MA 3, MC0 4, the five others 10 of 10. Top-1 agreement, mean absolute gap in points: MC .66, MCv 1.01,
F .95, V1 .91, MA 3.16. MC is the nearest on the 0.6B and the farthest of the three on SmolLM2, where it is high on
all five arms (+3.1 to +6.4, rising with the rate).
Paired differences of mean absolute errors, points (95 % over windows; over arms): MC - F -.20 [-1.10, +.50];
[-2.86, +2.47]. MC - V1 -.24 [-1.09, +.47]; [-1.78, +1.22]. MC - 1.135 x sum -1.51 [-3.84, -.53]; [-3.12, +.20]. MCv - V1
+.89 [+.22, +1.49]; [-.26, +2.02]. MCv - F +.93 [-.10, +1.88]; [-1.23, +3.03]. MC - MCv -1.13 [-1.51, -.83]; [-3.11, +.69].
None is separated on both. MC0 - MA -5.61 [-6.90, -4.53]; [-7.48, -2.94] and MC - MC0 -18.05 [-19.46, -16.65];
[-25.80, -10.10]: both separated.
The lines as frozen:
- C1 (MC0 between 16 and 28 %; 12 or less would mean my sizing is wrong): 21.14. HOLDS: removing the double count
  does not rescue the route; it is worth 5.6 points.
- C2 (MC0 nearer than MA on at least 8 of 10): 9 of 10 (not q .5, where MA sits at -.3). HOLDS.
- C3 (MC between 12 and 25 %, within 15 % on 3 to 6 arms): 3.09, 10 of 10. My expectation FAILS; the branch "8 % or
  less: the two named faults close the route" applies.
- C4 (MCv within 6 points of MC): 4.22 for 3.09. HOLDS.
- C5 (stage 1): MC0 +36.1, +39.4, +23.6 for +34, +40, +28 sealed: HOLDS. MC +1.2, +6.4, +4.8 for +25, +33, +26: FAILS.
My sealed numbers against the readings, ten arms: MC0 off by 2.2 points in mean, MC by 16.1.

What the kept part's fit says (medians over MLPs, from .5 to 1.0 b/w): its clean error is .35, .30, .25, .22, .20 of
the kept output's energy on the 0.6B and .40, .35, .30, .25, .26 on SmolLM2; its scalar loss .053 to .055 and .041 to
.058; a D x D map of the kept output carries .87, .85, .78, .70, .64 and .85, .83, .81, .70, .66 of it held out. So the
kept field is a matrix map, not a shrink of 5 %: it is mostly the REFIT of down, which rewrites the removed
neurons' clean output on the kept activations (the lower the rate, the more there is to rewrite, the larger and the
more linear the field). That is why my first-order "kept neurons answer 6 % less" sized it at -6 to -11 % of KL
where it is worth 18 points in mean and 35 at 1.0 b/w. MLP share, median, 0.6B from .5 to 1.0 b/w: MC0 .441, .371,
.281, .237, .213; MC .434, .381, .332, .307, .276; F's probe .429, .380, .327, .295, .265. SmolLM2: MC0 .522, .450,
.386, .334, .312; MC .475, .430, .393, .338, .337; F .480, .434, .392, .341, .331. The original with the mask plus the
kept part's CLEAN map reproduces the probed share to .012; the kept field lowers the share at the low rates of
SmolLM2 (the refit gives response back) and raises it at the high rates of both.
NOT explained: H5's energy step does not turn a field whose scalar share is .05 into 18 points of KL; what I can
say is that it changes the share by -.05 to +.07 and that the direction of what is lost has a readout weight
(section 4.5). I state the result, not a mechanism.

What MC costs (a "pass" = one coded group on 32 windows, the accounting of `mask/RESULTS.md`): the coded group on the
clean stream, validation (its clean error f) and train (the clean fits): 2. The KEPT part is never run on a displaced
stream: its field is c = f + g_r, the coded group's clean error plus the removed neurons' clean write in the original.
Attention: MC adds one displaced probe on train (3 for attention, 2 for MLPs, 2.5 a group, as MA); MCv none (2, as
V1). Assembling: 1. F: 3. Passes of the ORIGINAL at the law's displaced stream: as every law, plus the masked original
MLP there. So MC and MCv cost as much as V1 and more than assembling; they explain, they do not save passes.
What MC needs that is not read on the original: the mask (the container's description: the builder's rule applied
to the original on the builder's calibration windows); the coded MLP's clean error on train and validation windows;
the attention's clean map (MCv) or its probe (MC).
What could be read on the original, and was not tried: the refit of down is a closed form in the original's kept
activations (the direction study's K1b), so the kept field of a FLOAT container needs no coder; with it the MLP half
of MC is original-only up to the coding of the kept weights.

### 5.5 What else the curve must carry for the model's damage to follow
By H5 and sections 3.1, 4.5: beside kappa(share kept), per block and per size, (1) kappa_a, the restoring share; (2)
the clean curve |g_r|^2 and the overlap <d, g_r> of the inherited gap with what the block removes; (3) the kept
coder's own field (a mean loss of about 6 % of the kept answer at 1.0 b/w and a residual); (4) the readout weight of
the direction (a factor 2.5 to 4 between "minus own writes" and a sign-randomised error). (1), (2), (4) are read
on the original in one sweep; (3) needs the coder. None of this was shown to give the KL.

## 6. joint/sum = C x (1/R): which piece carries the rate (the coordinator's second question)
*Computed* from `ladder/table.csv` and `sat/table.csv` (rows measured, plain sum, K0), `an3.out`:
| arm | joint | sum | K0 | C = K0/sum | 1/R = joint/K0 | joint/sum |
|---|---|---|---|---|---|---|
| 0.6B .6 | 2.015 | 1.701 | 5.853 | 3.44 | .344 | 1.184 |
| 0.6B .75 | 1.694 | 1.429 | 4.965 | 3.47 | .341 | 1.186 |
| 0.6B .9 | 1.389 | 1.254 | 4.216 | 3.36 | .329 | 1.108 |
| SmolLM2 .6 | 2.800 | 2.459 | 7.741 | 3.15 | .362 | 1.139 |
| SmolLM2 .75 | 2.357 | 1.980 | 6.904 | 3.49 | .341 | 1.190 |
| SmolLM2 .9 | 2.098 | 1.623 | 6.137 | 3.78 | .342 | 1.293 |
Measured: 1/R is .33 to .36 on the six arms and does not follow the rate; C follows it on SmolLM2 only.
In my predictor B both are frozen in the constant 1.135, and ALL its rate dependence is in the sum, that is in the
sources read on the original. Its shape error on the 0.6B is therefore the sum's (1.21, 1.20, 1.08, .94, .89 of the
measured sum from .5 to 1.0 b/w); on SmolLM2 the sum has the right shape and the error is C's rise, which a constant
cannot follow.
First order, original alone (`an3.out`): coherent over random signs 1.34 and 1.25 on the 0.6B at .5 and 1.0 b/w, 1.11
and 1.04 on SmolLM2; thinned over coherent .71 and .95, 1.73 and 1.27. Neither resembles the measured 3.2 to 3.8 and
.34, and on SmolLM2 the first-order discount has the wrong SIGN (the thinned network is worse than the transport).
So both measured pieces are finite-gap quantities. At first order K0 = sum up to coherence; the measured 3.4 is
therefore the original's nonlinear answer. I first guessed a power law (KL as the gap's energy to the power 1.4)
and sealed it as K2 beside the weaker K1. Then I ran the pass (`hc4.py`, `an6.out`; PREDICTIONS-K0.md cfe418b7,
00:20:31): the ORIGINAL at the displaced stream, carrying the float twins' clean errors, at amplitude 1 and 1/2.
| | .5 | .6 | .75 | .9 | 1.0 b/w |
|---|---|---|---|---|---|
| 0.6B, K0 on float twins, nat | 5.446 | 4.498 | 3.856 | 3.500 | 3.066 |
| over the first-order sum | 2.26 | 2.20 | 2.49 | 2.98 | 3.10 |
| at half amplitude, over a quarter of the sum | 3.38 | 2.81 | 2.43 | 2.21 | 2.07 |
| exponent between amplitudes 1/2 and 1 | 1.42 | 1.65 | 2.04 | 2.43 | 2.58 |
| over the measured K0 | .80 | .77 | .78 | .83 | |
| SmolLM2, K0 on float twins, nat | 8.956 | 7.400 | 6.021 | 4.424 | 3.803 |
| over the first-order sum | 4.14 | 4.35 | 4.53 | 4.02 | 3.99 |
| at half amplitude, over a quarter of the sum | 5.10 | 4.26 | 3.34 | 2.84 | 2.58 |
| exponent between amplitudes 1/2 and 1 | 1.70 | 2.03 | 2.44 | 2.50 | 2.63 |
| over the measured K0 | 1.04 | .96 | .87 | .72 | |
- K1 HOLDS on both models (at least 2.0 at .6, .75, .9 b/w): the superadditivity is read on the original with float
  twins, for a measured C of 3.4 and 3.2 to 3.8. The size is right in order, not in value (2.2 to 3.1; 4.0 to 4.5).
- K2 KILLED (0.6B: exponent under 2.1 at three rates of five): no power law. The excess over the first-order sum
  is already complete at half amplitude, where the final relative gap energy is .13 to .46 (0.6B) and .18 to .64;
  above, the KL saturates. The order needed is beyond the second well before the gap is "large".
- K3 fails by a hair on the 0.6B (.77, .78 for a floor of .80); the ratio to the measured K0 is constant there (.77 to
  .83 over four rates) and drifts on SmolLM2 (1.04 to .72).
- K4 (.34 x K0_float against the joint): 0.6B -23, -24, -23, -14, -16 % (inside 25 %, shape within 10 %); SmolLM2
  -5, -10, -13, -28, -35 % (FAILS at .9 and 1.0; shape off by +10 to +45 %). Not a predictor.

## 7. For the compass (item 5)
- The function f(targets, existing, KL, top-1) = optimum needs a predictor cheaper than assembling. Today's candidates
  from this lead and their cost: the curve (one sweep of the original, all sizes at once) predicts the lost share
  given the mask; it does not predict the KL. The plain sum read on the original costs the same sweep and misses
  the shape. The corrected mask law costs as much as V1.
- What changes in the answer to the criterion: nothing yet. A choice made with the curve alone (allocation by
  equal marginal share) differs from the uniform one by .005 of mean kappa: no regret to gain on that axis.
- What the lead leaves for a predictor: three statements that restrict where it can live. (a) Under 1 bit the
  first-order description of the original fails in level, shape and sign on the second model: any predictor read on
  the original must be nonlinear in the gap. (b) The nonlinear pass that is still cheap is the FLOAT twin assembled
  (mask and rank cut, no coder): one forward pass a candidate, no build; whether its KL tracks the coded
  container's is not known. (c) 1/R = .34 on six arms and two models is the most stable number in the tables (not a
  constant: two models, one builder). I tested the predictor it suggests, joint = .34 x K0 read on the original with
  float twins: within 25 % and with the right shape on the 0.6B, failing on SmolLM2 (section 6, K4).
  (d) For a container MLP the interaction is the original's removed response plus the kept part's clean field: on
  ten known arms this closes the KL at 3.1 % with no displaced probe in the MLPs (section 5.4; not blind). It makes
  the curve an INPUT of a law that works, at V1's cost; the blind arm at the end of this note is its test.
- Precision reached: the lost share to .015 given the mask (one family in detail); the joint KL from the original
  alone to nothing I can defend; the joint KL from the original, the mask and two clean passes of each coded group
  to 3 to 4 % on known arms.
- Refutation on a model never downloaded: P4 as sealed; and, for (c), 1/R outside [.28, .40] on that model's
  containers.

## What does not hold
- P2 as sealed, at .5 b/w. P3's SHAPE on both models. B's level on SmolLM2 against its line. T2. The "beside" of
  PREDICTIONS-S.md at two rates. A's expected drift on SmolLM2.
- My checkpoint's diagnosis of MA ("the leftover counted twice, hence the failure"): the double count exists and is
  worth 5.6 points *measured* (3 to 5 % sized at first order).
- My sealed expectation that the corrected law would still miss (C3): MC reads 3.09 %.
- K2 (a power law for the original's answer to a gap), K3 by a hair, K4 on SmolLM2; G1 and G2 against their lines.
- "The share is enough with the thinned network as zeroth order": refuted by the scalar tangent (26 to 29 % low).
- "The gap between the toy and the containers is depth and leak": the baseline with the trained growth and depth
  gives less, not more.
- The attention twin: its clean errors rank the real attention containers' at .44 to .46 (Spearman, `an1.out`; the
  units of `e2_tokennorm` differ from mine, only the rank is read) where the MLP twin ranks at .89 to .93.
- The lognormal form as a law: two points a block, a signed error at the second.

## What I could not check
- Anything about the attention's lost response from the original: no theorem, and a twin that fails.
- kappa_a on real containers, on the assembled gap, or on a second model: one model, first order, my masks.
- Any assembled float twin (second experiment), and the kept field of a float container read on the original
  (the closed-form refit of down), which would make the MLP half of MC original-only.
- Six arms of ten of the corrected mask law ran on the environment rebuilt at 00:03, four on the one destroyed at
  00:00; the gate between the two is MA's reproduction check, which reads 0.0 point on every one of the ten arms.
- MC on a blind arm, on a third model, with another builder or another calibration draw: none exists.
- Whether the isotropic-gap curve holds on SmolLM2 or the 1.7B block by block (only medians exist for them).
- The 1.7B's 1.0 b/w container as a blind arm for the corrected law: its joint is on disk (`direction/d/b_one1.npz`,
  field `kl`, not opened by me) but the bench does not load that model; it needs a new harness, not built tonight.
- The mean-field maps against the referee's depth series (his script not rerun); Lerman and Yitzhaki's identity is
  quoted from memory; no literature search was made for the maps or for H5.
- The units of `by_block.csv`'s `e2_tokennorm`. The 4-thread and 2-thread sweeps agree to the last digit on the 17
  sealed numbers.
- My P3 figures are on 8 windows of 512 against the bench's 32 of 1,024: a few per cent, not estimated.

## Files
PREDICTIONS.md, PREDICTIONS-KL.md, PREDICTIONS-S.md, PREDICTIONS-G.md with their .sha256; p1.py/.out; meanfield.py,
meanfield.out, meanfield3.out; hc.py (sealed sweep), hc_q.npz, hc_run.log; hc2.py (the same with the model as an
argument and the diagnostic tangents), hc2_s.npz, hc2_qx.npz; hc3.py, hc3_q.npz; hc4.py, hc4_q.npz, hc4_s.npz;
PREDICTIONS-K0.md; an1 to an6 (.py, .out); alloc.py, alloc2.py (.out); h3check.out;
mc/ (LINES-MC.md, mc.py, main.sh, main2.sh, judge.py, build_sub1.py copy, windows/, log/).

## The blind arm for MC, run (0.6B at .7 b/w; `blind/`)
Run at the coordinator's instruction after the note was first delivered. The lines below this section were written
before; they were frozen with the rivals and the primary statistic named in `blind/LINES-BLIND.md` (sha256 56db3e06).
Order of the facts, from `blind/windows/clock.txt`: lines and scripts hashed 01:51:15 (no container of this arm
existed); GPU lock taken 02:17:02; container built 02:27:06 by the same builder as the known arms (the copy of
`build_sub1.py`, two path lines changed; `carto.py` at commit b386e636, unmodified): 1,056 kept neurons of 3,072 and
ranks 240/192/192/240, as the lines said; every law's KL, top-1 and cross-entropy by window written and hashed
02:36:34 (c1a2981f), no assembled pass run before; joint stage 02:37:17, which refuses to start without that file
and that hash; joint written 02:37:25. Scripts unchanged from their hash, no fix. 1,223 s of GPU. Weights removed.
*Measured*, 32 validation windows, 2 draws (`blind/judge_blind.out`): joint 1.7617 nat, top-1 40.87 %.
| law | KL, nat | error %, mean over windows (PRIMARY) | window median | without the largest window | top-1 gap, points |
|---|---|---|---|---|---|
| MC | 1.7552 | -0.37 | -0.72 | -0.40 | +.59 |
| MCv | 1.7992 | +2.13 | +2.03 | +2.10 | -.29 |
| V1 | 1.7896 | +1.58 | -0.60 | +1.55 | -.21 |
| F | 1.6639 | -5.55 | -5.18 | -5.55 | +1.77 |
| 1.135 x plain sum | 1.7110 | -2.88 | -4.52 | -2.95 | |
| MC0 | 2.0724 | +17.64 | +16.35 | +17.89 | -.44 |
| MA | 2.1835 | +23.94 | +23.55 | +24.43 | -1.51 |
| interpolation of the neighbours' joints | 1.795 | +1.89 | +1.08 | +2.98 | |
- BL1 HOLDS: MC at -0.37 %, top-1 within .59 point, cross-entropy within .0045 nat.
- BL2 HOLDS: MCv at +2.13 %.
- BL3 not judged (F's share is not computed by this script); MC's MLP share is .347, inside the expected .33 to .38.
- BL4: MC is nearer the joint than the interpolation (.37 against 1.89). I had written that it would not be (odds
  .25): my expectation FAILS. The difference is NOT separated over windows: -1.52 points, 95 % [-6.15, +.64].
- BL5 HOLDS: MC0 +17.64, MA +23.94.
- Paired over windows: MC - F -5.18 [-5.96, -3.42], separated on this arm; MC - V1 -1.21 [-3.72, +1.05], MC - 1.135 x
  sum -2.51 [-6.83, +.36], MC - MCv -1.76 [-2.77, +.34]: not separated.
- My numbers written in the lines against the readings: joint 1.80 (1.762), MC +1 (-0.4), MCv +3 (+2.1), MC0 +18
  (+17.6), MA +24 (+23.9), F -5 (-5.6), V1 +2 (+1.6), 1.135 x sum -4 (-2.9).
What this is: the first number of this lead read on an arm nobody had assembled; the law, its fit and its judge
were frozen before. What it is not: one arm of one model, at a rate between two known ones, by the same builder;
V1 reads +1.58 % on it, so MC is not separated from the law that costs the same; the interpolation, which costs
nothing, is within 1.9 %; and MCv, the form with no displaced coded pass at all, does not beat the interpolation.
The compass criterion is unchanged: MC needs the built container's clean passes.

## Two more blind arms, where the free rival should be weak (`blind2/`)
Coordinator's instruction after the first blind arm: a rate between two known ones is where the free interpolation is
strongest (1.94 % on the six interior known arms against 2.84 to 2.97 for the laws). Arm 1: the 0.6B at .4 b/w, OUTSIDE
the known range. Arm 2: SmolLM2 at .65 b/w, by a hashed addendum INSTEAD of .7 (at .7 the builder's rule gives SmolLM2
the .75 arm's own 888 kept neurons, which I said before any number; coordinator's decision at 04:05, before any build).
Same protocol as `blind/`, same builder, commit and arguments; lines hashed 04:01:57 and 04:05:41, before any build;
every law's predictions hashed before each joint (`blind2/windows/clock.txt`: 04:24 before 04:24:23 for arm 1, 05:11
before 05:11:55 for arm 2); the builds gave what the lines said (528 kept and 144/96/96/144; 816 kept and
168/72/72/168); scripts unchanged, no fix; GPU lock released between build and run and between arms; weights removed.
*Measured*, 32 validation windows, 2 draws; PRIMARY = mean over windows (window median in brackets).
| | 0.6B, .4 b/w | SmolLM2, .65 b/w |
|---|---|---|
| joint, nat | 2.8365 | 2.6855 |
| FREE rival, primary | 2.863 (extrapolation from .5 and .6): +0.93 % [+2.35] | 2.644 (log-linear interpolation): -1.54 % [-0.82] |
| free rival, second | 2.762 (from .5 and .75): -2.63 % | 2.652 (linear): -1.25 % |
| MC | -3.12 % [-2.77] | +3.12 % [+3.43] |
| MCv | -2.45 % [-2.88] | +2.44 % [+2.13] |
| V1 | -2.68 % [-1.67] | +3.09 % [+1.51] |
| F | -6.43 % | +0.20 % |
| 1.135 x plain sum | -8.12 % | -6.64 % |
| MC0 / MA | -9.81 / -6.34 % | +14.47 / +21.62 % |
| top-1 gap, points: MC, MCv, V1 | +.93, -.59, -1.62 | -.46, -1.21, -1.40 |
THE POINT, |law's error| - |primary free rival's error|, points, 95 % over windows:
- 0.6B at .4: MC +2.18 [-1.41, +3.22]; V1 +1.74 [-2.01, +3.06]; MCv +1.52 [-2.26, +2.74]: the FREE RIVAL is nearer
  than each, not separated. F +5.50 [+1.95, +6.58] and 1.135 x sum +7.18 [+.60, +11.39]: the free rival is nearer,
  separated.
- SmolLM2 at .65: MC +1.58 [-2.35, +3.47]; V1 +1.54 [-2.62, +3.62]; MCv +.89 [-3.18, +2.93]: the FREE RIVAL is nearer,
  not separated. F -1.34 [-4.87, +.68]: F is nearer than the free rival, not separated.
Lines: MC within 10 % HOLDS on both (-3.12, +3.12); MCv within 12 % HOLDS on both; THE POINT FAILS on both arms for
MC and for V1 (my odds were .35/.35 and .30/.40); A4 holds (under .5 b/w the removed response alone reads low, MC0
below MA); S4 holds (MC high on SmolLM2, +3.12 inside [+2, +8]). Between laws, over windows: at .4, MC - F -3.32
[-3.69, -2.95] and MC - V1 +.44 [-.30, +1.24]; at .65 on SmolLM2, MC - F +2.92 [+1.37, +3.44] and MC - V1 +.04 [-.85,
+.92]. My numbers written before against the readings: joints 2.90 (2.836) and 2.63 (2.686); MC -4 (-3.1) and +4
(+3.1); V1 -3 (-2.7) and +2.5 (+3.1); F -8 (-6.4) and 0 (+.2).
THIRD ARM, labelled as what it is: SmolLM2 at .7 b/w under its frozen lines (`LINES-s_n0.7.md`, 6fce6b54), started at
05:12 before the 05:50 guard; ATTENTION RANKS ONLY (888 kept neurons as the .75 arm, ranks 168/72/72/168, as the build
log confirms). Predictions hashed before the joint (05:36 before 05:36:30). Joint 2.5107 nat. The log-linear
interpolation, 2.496, reads -0.59 % (window median +.79); the ".75 arm's joint" I had added as the better-informed
free rival, 2.357, reads -6.12 %: I was wrong about which free rival is the informed one. MC +4.24 % [+2.29], V1
+4.25 [+2.07], MCv +3.34 [+2.10], F +.86, 1.135 x sum -6.92, MC0 +19.50, MA +27.97. MC and MCv within their lines;
THE POINT fails: the interpolation is nearer than MC (+3.66 points [-.50, +4.44]), V1 (+3.66 [-.63, +4.58]), MCv
(+2.76 [-1.57, +3.71]) and F (+.27 [-3.76, +1.32]), none separated. S4 holds (MC high, +4.24).
READING, four blind arms together (0.6B .7 and .4, SmolLM2 .65 and .7): MC is within 4.3 % on each (-0.37, -3.12,
+3.12, +4.24), as on the ten known arms, and it is never separated from V1. Log-linear extrapolation or
interpolation of the neighbours' joints is within 1.9 % on each (+1.89, +.93, -1.54, -.59) and is nearer than MC on
three arms of four, including the one outside the range where it was expected to be weak. No law is separated from
the free rival in its favour on any arm. GPU for the three arms of `blind2/`: 2,915 s. For the compass: a law that needs the built container's clean passes does not tell the damage against the
size better than two neighbours do; MC's bias has a sign by model and rate (low under .5 b/w on the 0.6B, high on
SmolLM2), which is what a next version would have to remove.

## The lines as they were written before the blind arm (kept as written)
Why: MC was frozen before its numbers, but on arms whose joints its author knew, and its author expected it to fail.
Arm: Qwen3-0.6B-Base at .7 b/w, never built (the bit count that gives 1,128 kept neurons at .75 and 1,488 at 1.0 gives
1,056 at .7; attention ranks by the builder's rule). Second choice .4 b/w (528 kept), outside the range of the ten.
Procedure, nothing to tune: `build_sub1.py q 0.7 neurons` (the copy in `mc/`), then `mc.py q n0.7` unchanged (it
assembles the joint itself and runs MA, MC0, MC, MCv), then V1 and F by the mask study's own scripts for the rivals.
About 20 min of GPU. The hash must cover `mc.py` and these lines; no joint exists before.
- BL1: MC within 10 % of the joint. KILL above 15 %. Its top-1 agreement within 2 points. (Ten known arms: mean 3.09,
  worst +6.4; on the 0.6B mean 1.51, worst -2.8.)
- BL2: MCv within 12 %. KILL above 20 %.
- BL3: the MLP share of MC (median over MLPs) within .02 of F's probe on the same arm.
- BL4, the rival any curve against the size must beat: the log-linear interpolation of the two neighbours' measured
  joints gives 1.795 nat at .7 b/w (from 2.015 at .6 and 1.694 at .75); at .4 b/w the extrapolation from .5 and .6
  gives 2.86 nat. I expect the interpolation to be within 3 % at .7 and MC NOT to beat it (odds .25 that it does):
  MC is a law that explains a container, not yet a way to know its damage before it is built.
- BL5: MC0's error between +5 and +28 % (the removed response alone reads +5.9 at .6 and +23.7 at .75 on the 0.6B).
What a pass means: on a rate nobody had assembled, the lost response of every MLP is the original's removed
neurons plus a clean reading of the kept part, and the KL follows without a probe in the MLPs.
What a failure means: the agreement on the known arms came from the choices frozen with the joints in view
(the form of the kept part's fit, V1's kernel), and MC returns among the fitted surrogates.
