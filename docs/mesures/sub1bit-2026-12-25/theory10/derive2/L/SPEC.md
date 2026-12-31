# The KL level and the gap to additivity along the coding path (prepared 2026-12-31). NOT sealed, real stages NOT launched

Labels: *measured* on the real model, *computed* from arrays or algebra, *estimated* never run. "Toy" = `toy.py` (float64) or `dry_cpu.py` (float32), random weights and random tokens.
Source of the derivation: agent 2, `agent2-2026-12-31/Plan-PR73-31-decembre.md`, sections 2 to 4.

## 1. Object
- Qwen3-0.6B-Base, .5 b/w container `N/w/q_n0.5` (read through `curv.load_anchor("A")`, nothing unpacked again).
- 56 groups: k even = attention of block k/2, k odd = MLP of block (k-1)/2. **55 are coded, groups 1 to 55, each with its own gate. Group 0 (attention of block 0) is never coded and has no gate. No group is restored**: this is not the context of the old panels (3 restored, 48 coded).
- Never coded either: embedding and head (tied), all RMSNorm weights, q_norm, k_norm.
- Output gate: h_{k+1} = P0[ h_k + F_k(h_k) + g_k E_k(h_k) ], E_k = coded_k - orig_k. An attention group holds 4 matrices and an MLP 3, but the gate mixes the OUTPUTS of the original and the coded branch. So a gate commands one site, whatever its number of matrices.
- First position: after every group, coded or not, position 0 is reset to the value of the original network. The reset is affine. Its linear part P0 (zero at position 0) is applied to the tangent, to the sources (gate source, D, every K type) and, transposed (the same projector), to the adjoint at the output of every group.
- Windows: the 16 of `N/lot.json`, WikiText-2 TRAIN, first 1,024 tokens, 256 scored positions, hash checked. Gate and dry: `interact/lots.json` FIT (train). Validation and test are never opened.
- L = mean over the 256 positions of KL(p || q), p the original network. L(0) = 0 and its gradient is 0.

## 2. Definitions
Path g = t a, x = dh/dt, z the logits, r = q - p. I_X(a) = integral over [0, 1] of (1 - t) X_a(t) dt. Exact: L(a) = I_G + I_D + I_K.

| term | definition at a node | how it is obtained |
|---|---|---|
| G | Var_q(dz/dt) | tangent |
| D | r' (transport of the sources 2 a_k J_E_k x_k) | exact Jacobian products, no stencil |
| K_head | r' [(beta^2 - m) z - 2 beta dz/dt], beta = h'x/s^2, m = \|x\|^2/s^2, s^2 = \|h\|^2 + d eps, h before the last norm | agent 2's formula. Unchanged by Qwen's learned weight: z = E diag(w) h sqrt(d)/s is linear after the division |
| K_norm | r' (transport of R''[x, x] of the RMSNorm by which each block reads the stream) | the same second derivative at 55 sites, carried through the rest of its group |
| K_qk | the same for q_norm and k_norm inside attention | same |
| K_att | scores (q k'), softmax, A v | same |
| K_act | SiLU, and its product with the up branch | same |

**K_other = K_qk + K_att + K_act.** The three-way split asked for is K_head, K_norm, K_other.

**Nothing is obtained by subtraction.** `jets.py` carries value, first derivative and one second-derivative channel per type through every operation. So G + D + K against L(1), which is a plain forward pass, is an independent check. (Exception: the optional stage `axlite`, section 6.)

**By site.** One backward pass gives the adjoint of r'z at every group's output. The share of site k is <adjoint, source of k>. For D, site k is the group whose error Jacobian RESPONDS (downstream). It is not the group whose error arrives.

**Gap.** On the path of e_i, the input of group i is the clean stream, so x_i = 0 and I_D(e_i) = 0 exactly. After it only the original network runs: h_{i+1}(t) = H_{i+1} + t P0 E_i(H_i). Hence
gap = L(1) - sum_i L(e_i) = gap_G + I_D(1) + gap_K, with gap_X = I_X(1) - sum_i I_X(e_i).

## 3. Mapping to the lab's FIXED and DIRECT (`DERIVATION.md`, `frozen.py`)
Write B_D(a, b) and B_K(a, b) for the symmetric forms: B_D(a, b) = r' transport of sum_k J_E_k [a_k x^b_k + b_k x^a_k], and B_K the same for the curvature sources.

| | lab | agent 2 and here |
|---|---|---|
| second derivative | mixed, d2L/du dv, two axes | along one line, d2L/dt2 |
| direct part | DIRECT = B_D(a, b) | D = B_D(1, 1). **The factor 2 is the two terms of B_D, which coincide when both axes are the same** |
| the rest | FIXED = B_K(a, b), the last norm's D2norm(x^u, x^v) included | K = B_K(1, 1), K_head included. **FIXED = K_head + K_norm + K_qk + K_att + K_act** |
| NL | FIXED + DIRECT | D + K |
| weight | 1 on the unit square: C = integral of GN + NL | (1 - t) on [0, 1] |
| gates | 4 gated (+1, -1), context coded at 1, 3 restored | 55 gated together, all +1 |
| P0 | needed on the source E_j too (agent A's correction 1) | same, asserted by a planted bug |

At one state the two objects are the same numbers. Variant T of `frozen.py`, unmodified, with all 55 groups declared gated, gives K, and FULL minus T gives D: toy 1e-3 of the gap (order of the stencil); real model: RESULT.md.

**A real difference, not a bug: the two integrals do not give the same direct amount.** For two branches the gap is also the lab's contrast C, an integral over the square. Agent 2's example, *computed* (`toy.py`, part D):

| b | gap | square: GN, DIRECT | diagonal: gap_G, I_D |
|---|---:|---|---|
| .03 | -.004694 | +.001346, **-.006040** | -.000605, **-.004089** |
| .07 | +.004048 | +.010319, **-.006271** | +.008292, **-.004244** |

Both close to 1e-17. At b = .03 the direct part is 129 % of the gap on the square and 87 % on the diagonal, and the Gauss-Newton part changes sign. So **"the share of the gap carried by the direct term" is a property of the path**. The lines are about the diagonal and must say so. No figure of points 368 to 372 can be compared in size with I_D.

No disagreement of algebra was found between the plan and the lab's machinery.

## 4. True by construction, never a finding
- The closure (quadrature and float32 only). I_D(e_i) = 0. G >= 0.
- gap - I_D = gap_G + gap_K. It is known from `solo` and `diag` alone.
- Taking a term off in an equation is not an intervention on the network.
- The mean over windows of |gap - I_D| below |gap| does not say that D causes the gap: two large terms of opposite sign can remain.

## 5. Quadrature: L is rough along the diagonal
*Measured* on one FIT train window (`rough_nodes.txt`, `replay.txt`, `f64.txt`): near t = .47 ONE scored position of 256 holds 67 % of G. At t = .7, L bends on a scale of about .002 in t. A Gauss rule at 12 nodes misses the closure by .96 of |gap|, so agent 2's 12 points (enough on its toys) are not enough here. The first gate failed for that reason (`log/gate-1-failed.log`).
- Rule: adaptive Simpson, one window at a time, 4 starting panels of 5 points. The panel with the largest change on ANY term is split, until the summed change is under TOL = .02 nat or 81 points are used (`quad.py`). Solo paths: 1 starting panel, .002 nat, 17 points at most: on one FIT window 10 of them used 5 to 17 points and closed within 6e-4 nat (`rays_cpu.txt`).
- On that window, with |gap| = .205 nat and L(1) = 1.928 nat: 33, 49, 65, 81 points close to .032, .081, .036, .025 of |gap|. From 65 to 81 points no term moves by more than .010 of |gap|. The cap of 81 is what stops the rule, not TOL.
- Consequence: the amounts of G, D and K at a node are heavy-tailed. The amounts integrated over t and averaged over 16 windows are what the lines use.

## 6. Stages
| stage | content | needed for |
|---|---|---|
| gate | 1 FIT window: the checks of section 7, then times and memory | everything (`gate.pass` holds the hash of the code; written by a Mac GPU run only) |
| solo | L(1), L(0), L at t = .25, .5, .75, 55 true L(e_i); forward passes | all lines |
| diag | the adaptive integral, terms and sites, integral of (1 - t)\|D\| | all lines |
| step | first 4 windows: every final panel halved | C0 |
| axes (optional) | 55 solo paths, every type and site | H1, H2, H3 |
| axlite (cheaper substitute) | the same, G and K_head only | H1, H2 |
| axstep (with axes or axlite) | groups 1, 2, 3, 5, 9, 21, 36, 53, 4 windows, two starting panels, tolerance / 4 | H lines |

- **Two requests of the brief are met in another form.** "Order doubled" is "every panel halved". "Finite-difference step halved" has no object in the pass, whose derivatives are exact. The outside finite-difference check was made once, in float64, with five steps (section 7). In float32 the step that L needs (.001) is under the noise of the losses, so it is not repeated on the lot. Its place is taken by the **partial closures**: the integral of (T - t) L''(t) up to T against L(T), T = .25, .5, .75, 1. They are the second differences of L at a wide step, without truncation error.
- With `axlite`, the internal curvatures of the solo paths are L(e_i) - I_G(e_i) - I_K_head(e_i): **by subtraction**. The solo closure is then empty and checks nothing. `axstep`, which carries every type, is the only check left.
- The reader accepts `axes` or `axlite`. A stage resumes from its last window.

## 7. Checks
Gate, on one FIT window. Gaps are divided by |gap to additivity|. The log prints no term and no signed amount.
1. The explicit group against the lab's forward (`curv.raw`), 111 branches. 2. L(1) against `curv.stream`; L(0).
3. The tangent recursion carried forward against the adjoint, D and each K type. 4. The fast pass (`node_fast`, adjoint inside the group) against the channel pass (`node`), all terms and sites.
5. dL/dt against the first difference of L. 6. K_head against the second difference of the last norm alone. 7. K and D against `frozen.py`'s variant T with 55 gates.
8. K_norm against FULL minus the model whose stream norms are linearised at the node. 9. Solo paths of groups 5 and 21 against their true losses.
K_qk, K_att and K_act have no separate outside check. Their sum has one (7 minus 6 and 8), and the closure.
Once, on CPU in float64 with the real weights (`f64.py`): G + D + K against the second difference of L, with the step halved four times.
