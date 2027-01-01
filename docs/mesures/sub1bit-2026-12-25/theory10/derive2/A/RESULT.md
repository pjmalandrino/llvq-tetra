# Agent A: check of the two-way cut (2026-12-30)

**Verdict.** The central claim stands: with exact derivatives Z_T = FIXED and Z - Z_T = DIRECT, with no remainder, in the code's setting.
Proof: the recursion below. Check: 24 toy nets, both paths, gaps at 1.2e-15 or less. Four statements of DERIVATION.md need correcting. None overturns the cut.
Numbers are *toy* unless marked *computed* (arrays on disk, POST HOC) or *measured* (quoted from RESULTS.md files).

## 1. What is wrong or loose in DERIVATION.md

1. **Steps 1 to 3 lose P0 on the sources.** The text composes P0 with M_k only. The gate source must be P0 E_j(h_j), because E_j is not zero at position 0.
   Read to the letter, the pair sum of Step 3 misses DIRECT by a median of 4.2 %, up to 164 % (path o). With P0 on the source the gap is 8.8e-16.
   P0 is redundant on the response J_E_k x: groups are causal and x is zero at position 0. The code is right; the text is not.
2. **"The upstream group's Jacobian J_E never enters the direct part" is true for a pair, false for the sum.**
   Within a pair (j, k) the Jacobian of j never appears (relative move 0 over 24 orders when J_E_j is changed at fixed E_j).
   In the whole DIRECT only the SHALLOWEST gated group is absent. Changing any other gated Jacobian moves DIRECT by a median of 112 %, at least 4.4 %.
   Two routes: a middle group is downstream in another pair, and it sits in the transport T of pairs that cross it (order a, d, b, c: J_E_d moves DIRECT by 25 % though d has no upstream partner on the other axis).
   Context groups' J_E also sit in every T.
3. **Step 5, "small errors of size eps" must mean small WEIGHT displacement, not small function error.** Counter-example: multiply one coded factor by 3 and divide the next by 3.
   E_k is unchanged to rounding, but the weight path is another path. The gap between paths then falls as eps^2 while NL falls as eps^3:
   the paths disagree at LEADING order, and the relative gap of NL grows as eps shrinks (.38 at eps .5, 25 at eps .01).
   The real container met this: v was stored at 2,300 to 4,000 times the original's norm (*measured*, curv/RESULTS.md). Path 'w' is defined only after a gauge is chosen.
4. **"eps^3 in NL" assumes the context errors shrink too.** With context held at eps .5, q - p is O(1), and GN, NL_fixed and NL_direct are all eps^2.
   That is nearer to a real panel, whose context is coded. The two paths still agree at leading order there.

Minor: E names both the unembedding and the error. "No remainder" holds for exact derivatives, not for the stencil (section 2).
The cut has no telescoping order, but it is a grouping of terms with the FULL transport M, J_E included. Removing J_E from the transport first would define another "direct".
Step 4: with A = 0 the rest of FIXED moves too (median 47 %), so FIXED at A = 0 is not "FIXED without its D2E share".

## 2. Correspondence with the code (frozen.py = fz, curv.py = cv)

| Term | Code |
|---|---|
| h_{k+1} = P0[h + F + g E] | fz 29-42 (`step`), last line fz 42; P0 = `fix0`, cv 66 |
| F_k, coded_k (pre-norm included) | `raw(org, ..)`, `raw(cod, ..)`, cv 56-57 |
| E_k real / map / k0 | fz 27 / fz 28 / fz 28 without its last term |
| gates u, 1-u, v, 1-v | `pt`, cv 98; read at fz 46 |
| mode full: g E(h) | fz 39, 41, `how == "live"` |
| mode T: g* E(h) + (g - g*) e | fz 41, else branch; e kept at the node by fz 40 (point 0 of S5, fz 19 and 55); g* = `node`, fz 48 |
| mode F: g e for every jump | fz 37, `how == "const"`, chosen at fz 47 |
| f = norm(h_N) | fz 49 |
| f_u, f_v, f_uv | `diffs`, fz 50-52 |
| GN = z_u'(diag q - qq')z_v | `covp`, fz 67, called at fz 76 |
| (q - p)' z_uv | `weight` and `inner`, fz 63-66; q is FULL's at the node for every mode |
| DIRECT, FIXED | <q-p,Z> - <q-p,Z_T>, and <q-p,Z_T>: columns 1 and 2 of `out`, fz 76 |
| integral over the square | the four `NODES`, fz 69; equal weights |
| A_k on the output side | `(o - oH) @ A[k-1]`, fz 28; A, cH, oH from cv 72 |

Places where the code leaves the algebra's setting:

| Place | Breaks Z - Z_T = DIRECT? |
|---|---|
| `fix0` | No. Affine, same constant in every mode and at every point. It adds P0 to every term, sources included. |
| final norm | No. FULL and T share h_N, x^u and x^v, so D2norm(x^u, x^v) cancels exactly. |
| real context = `raw(cod)` (fz 32-35) | No. F + E = coded; rounding only. It is live in FULL and in T. |
| context in map and k0 | No. `jump` with g = 1, live in FULL and in T. |
| restored groups (fz 31) | No. g = 0; they still carry J_F and D2F. |
| groups before the earliest gated one (fz 23-25) | No. Run once; x^u = x^v = 0 there. In all modes they are live. |
| unembedding | No. Linear, applied after the state, same q - p. |
| subset `ix` (cv 34) | No. A linear selection made after the pass. Position 0 is not read. C is averaged on the same subset. |
| **stencil S5, h = .2** | **YES, at order h^2.** T and FULL differ in their pure u-u and v-v terms, so their errors do not cancel. |
| **2 x 2 Gauss rule** | Not at a node. It breaks "integral = C", and it does so differently on each path. |

Stencil in the toy at h = .2: relative error on DIRECT median 4.0 %, max 25 %; at h = .1, 1.0 % and 7.8 %; order h^2.
On the real model the gap was 1.5 % (4.78 against 4.85, *measured*, one NOISE panel). frozen/RESULTS.md says the step "does not affect" the two-way cut. "Weakly affects, on one panel" is what was shown.

For kind k0, E is constant, so T and FULL are the same function and the check Z = Z_T is a check of the code, not of the theory.

## 3. The toy (toy_a.py, check_exact.py)

9 groups on 5 positions, D 8: causal two-head attention and gated MLP, each pre-normed, position-0 reset, final RMS norm, 24-way softmax. 24 nets = the 24 depth orders of a, b, c, d.

| Check | Gate path | Weight path |
|---|---|---|
| T's f_u, f_v against FULL's, max | 0 | 4.8e-16 |
| 2b Z_T against FIXED, max | 5.2e-16 | 7.1e-16 |
| 2b Z - Z_T against DIRECT, max | 1.1e-15 | 1.2e-15 |
| 2c four pairs, signs + - - +, max | 8.8e-16 | 9.0e-16 |
| 2a closure, 10 x 10 Gauss, median (max) | 3.1e-11 (1.3e-2) | 5.7e-10 (1.7e-2) |
| 2a closure, 2 x 2 Gauss, median (max) | 7.6e-3 (.81) | 7.8e-3 (2.2) |

- Median |C| is .16. The two worst nets a path close to 5e-9 or better at 40 x 40, so their gap is quadrature.
- Depth order: when b lies above a, the same formula holds with the roles exchanged: J_E of the deeper group on the error of the shallower. The sign does not change. All 24 orders pass.
- 2d: J_E = A after J_F, and A = 0 gives DIRECT = 0 and D2E share = 0. Both are exact by construction. With A on, the D2E share is 16 % of |FIXED| (median), so A enters FIXED too.
- **Weight path, new:** the T variant generalises to any path: add P(h, g*) + P(h*, g) - P(h*, g*). It isolates DIRECT to 1.2e-15. This makes the weight-path cut measurable on the real model.

PROVEN (algebra). T_P has the same value, the same M_k and the same source dP/dg(h*, g*) at the node. Its u-v derivative lacks only J_h[dP/dg] applied to the other axis's response.
P_gg gu gv is zero, because a gate sits on one axis. The recursion is linear in y, so FULL minus T is the transported sum of the missing sources.

## 4. Path dependence in the toy (check_paths.py, check_paths_fine.py)

Pooled gap = rms over nets of (w - o), over the rms of the part on path o. All errors scaled together. The last two rows use 30 x 30 nodes.

| eps | \|E\|/\|F\| | KL(1,1) | dir/fix on o, w | gap GN | gap NL_fixed | gap NL_direct | gap NL | signs kept of 24 (fix, dir) |
|---|---|---|---|---|---|---|---|---|
| .01 | .016 | 1.4e-4 | 1.29, 1.29 | .000 | .002 | .002 | .003 | 24, 24 |
| .02 | .033 | 5.8e-4 | 1.28, 1.29 | .000 | .005 | .005 | .005 | 24, 24 |
| .05 | .083 | 3.5e-3 | 1.24, 1.19 | .001 | .011 | .013 | .013 | 24, 24 |
| .1 | .17 | 1.4e-2 | 1.12, 1.05 | .003 | .019 | .027 | .026 | 23, 24 |
| .2 | .34 | 6.5e-2 | .98, .99 | .015 | .041 | .061 | .053 | 24, 23 |
| .5 | .86 | .45 | .91, .84 | .080 | .20 | .13 | .086 | 21, 19 |
| 1 | 2.3 | 2.1 | .46, .50 | .56 | .76 | .53 | .49 | 22, 21 |

- Observed orders between eps .01 and .05: GN 2.0 to 2.1, NL_direct 3.0, NL_fixed 2.6 to 3.2, gaps 3.8 to 4.2. **The claim of leading-order agreement holds on both parts.** The relative gap is first order in eps.
- The cut stops being the same object between eps .2 and .5: the median relative gap a net passes 10 %, then reaches 23 to 25 %. At eps 1 it is half the part or more.
- The ratio direct / fixed is more stable than the parts: medians within .07 at every eps.
- One net at eps 1 still misses closure by .3 rms C at 30 x 30. Read that row through its medians (relative gaps .32 fixed, .54 direct).
- |DIRECT| / |FIXED| is about 1 in random nets. The toy gives no support to dominance of DIRECT. The real 5.78 against 1.51 (*measured*) is a property of the trained model or its errors, not of the algebra.

## 5. What the real model says at .5 b/w

*Computed*, POST HOC, real_paths.py on curv/rw-A.npz and curv/ra12-A.npz: same 8 panels, same 8 windows, 1e-3 nat.
The total NL is close on the two paths: r .96 [.89, .99], slope of weights on gate 1.16 [1.04, 1.30], same sign on 7 of 8 (q07s, inside noise, flips).
Its rms is 5.86 on the gate and 7.21 on weights, and the rms gap is 2.51, or 43 % [16, 74] of the gate's. That figure is one panel: q07h (-4.71 against -11.59), where closure fails on both paths (+3.43, -2.96).
Without q07h the gap is 11 %. Two of 8 gaps pass 2 paired SE (q03s, q12s). GN: r .99, gap 15 %.
So NL as a whole is mildly path dependent at .5 b/w. **The FIXED / DIRECT split was never measured on the weight path**: rw-A.npz holds GN and NL only.
In the toy the total hides opposite shifts of the parts (gap .086 on NL, .20 and .13 on its parts at eps .5), so stability of NL does not prove stability of DIRECT.

## 6. Status

- PROVEN: Steps 0 to 4 with P0 on the sources; Step 5's general formula; the generalised T; leading-order agreement for small weight displacement.
- OBSERVED ON TOYS: orders, the eps where the paths part, |DIRECT| near |FIXED|, stencil error of a few percent.
- CONJECTURED: that dominance of DIRECT over FIXED on the real model also holds on the weight path.

## 7. The measurement I would ask for (NOT run)

FIXED and DIRECT on the gauge-fixed weight path, .5 b/w, the 8 panels of rw-A, 16 windows, modes FULL and T only, with T = `raw_t(k,h,g*) + raw_t(k,h*,g) - raw_t(k,h*,g*)`.
- Gates: FULL equals rw-A.npz on its 8 windows; T's f_u, f_v equal FULL's up to h^2; h = .1 beside .2 on one panel; 3 x 3 nodes on q07h.
- Line: rms DIRECT above rms FIXED, and the same sign of DIRECT on both paths on at least 7 of 8. If it fails, the dominance claim must name its path.
- Cost: *estimated* 800 s of Mac GPU at 2 x 2, scaled from stage s1 (2,202 s for 12 panels and 17 streams a node). The weight path may be slower.

Files: toy_a.py, check_exact.py/.txt, check_paths.py/.txt, check_paths_fine.py/.txt, real_paths.py/.txt. Seeds 0 to 23 (nets), 99 (perturbations). Run `python -B <script>`; 35 s, 2 min, 45 s, 1 s.
