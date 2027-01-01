# The two-way cut of the nonlinear term: derivation by the main session (2026-12-30, 16:34)

Status: algebra by hand, read against `theory10/frozen/frozen.py`. Not yet checked by a second party. Agent A checks it.
No measurement here. Nothing sealed.

## Setting (as coded)
Groups k = 1..N-1 act on the stream: h_{k+1} = P0[ h_k + F_k(h_k) + g_k E_k(h_k) ], with E_k = coded_k - orig_k and P0 the
reset of the first position to a constant (`fix0`, affine). Final state f = norm(h_N), logits z = f E^T (linear).
Gates (`pt`): g_a = u, g_d = 1 - u, g_b = v, g_c = 1 - v; context groups g = 1; restored groups g = 0.
D(u, v) = KL(p || q(u, v)). The contrast is C = D(1,1) - D(1,0) - D(0,1) + D(0,0), which is the integral of D_uv over the
unit square, whatever the path.

## Step 0, exact: C = GN + NL
D_u = (q - p)' z_u. D_uv = z_u' (diag q - q q') z_v + (q - p)' z_uv = GN + NL. Code: `covp` and `inner(d, Z["full"])`.

## Step 1, exact: the recursion of the mixed derivative
Write M_k = I + J_F_k + g_k J_E_k (the Jacobian of the gated group at the node, composed with P0), gu_k = dg_k/du,
gv_k = dg_k/dv (each is +1, -1 or 0; no gate depends on both; no gate is curved in u or v).
First order: x^u_{k+1} = M_k x^u_k + gu_k E_k(h_k), and the same in v.
Mixed: y_{k+1} = M_k y_k + [D2F_k + g_k D2E_k](x^u_k, x^v_k) + gu_k J_E_k x^v_k + gv_k J_E_k x^u_k.
Final: f_uv = J_norm y_N + D2norm(x^u_N, x^v_N).

## Step 2, exact: the two-way cut
With T_{k->N} the product of the M's from k to N-1 (identity when empty):
  f_uv = FIXED + DIRECT
  FIXED  = J_norm sum_k T_{k+1->N} [D2F_k + g_k D2E_k](x^u_k, x^v_k) + D2norm(x^u_N, x^v_N)
  DIRECT = J_norm sum_{k gated} T_{k+1->N} J_E_k(h_k) [gu_k x^v_k + gv_k x^u_k]
Variant T of frozen.py (a gated group adds g* E_k(h) + (g - g*) e_k) has the same node state, the same M_k and the same
first-order sources gu_k e_k, so the same x^u, x^v; its mixed recursion lacks exactly the last two terms. Hence
Z_T = FIXED and Z - Z_T = DIRECT, with no remainder. Z_F is not used: the two-way cut has no telescoping order.

## Step 3: the pair form (this is agent 2's boxed term)
x^v_k is the transported sum of the v-sources upstream of k: x^v_k = sum_{j in {b, c}, j < k} gv_j T_{j+1->k} E_j(h_j).
So DIRECT = J_norm sum over ordered pairs (j upstream, k downstream, on different axes)
              gu_k gv_j  T_{k+1->N} J_E_k(h_k) T_{j+1->k} E_j(h_j)      (and u, v exchanged).
Four pairs for a quadruplet: (a,b), (a,c), (d,b), (d,c), each ordered by depth, with signs +, -, -, +.
Reading: the DOWNSTREAM group's error Jacobian applied to the UPSTREAM group's transported error. Causal and one-sided:
the upstream group's Jacobian J_E never enters the direct part.

## Step 4: where A enters (map model)
`jump` in frozen.py: E_k(h) = e_clean_k + [F_k(h) - F_k(H_k)] A_k, A_k a D x D matrix acting on the OUTPUT side, the same
at every position. So J_E_k = (output-side A_k) o J_F_k, exactly, at every state. With A = 0 the direct part and the
D2E part of FIXED vanish. Proposition 2 is the question of when the real J_E_k, applied to the directions
T_{j+1->k} E_j(h_j) and read through (q - p)' E J_norm T_{k+1->N}, is close to A_k o J_F_k.

## Step 5: other paths
Replace g_k E_k(h) by a path P_k(h, g) with P_k(h, 0) = 0 and P_k(h, 1) = E_k(h) (for example the interpolation of the
weights). Then M_k = I + J_F_k + J_h P_k, the source is gu_k dP_k/dg, and
  DIRECT = J_norm sum_{k gated} T_{k+1->N} J_h[dP_k/dg](h_k, g_k) [gu_k x^v_k + gv_k x^u_k].
The FORM of the cut does not depend on the path: the direct part is always the Jacobian of the gate's velocity field
applied to the other axis' first-order response. Its VALUE does: only the average of dP_k/dg over g is fixed (it is E_k).
For small errors of size eps, dP_k/dg = E_k + O(eps^2), so the two parts agree across paths at their leading order
(eps^3 in NL) and differ at the next. At .5 b/w eps is not small. `theory10/curv/` holds a weight-path run (rw) to read.

## What is NOT shown here
- Any size statement. Nothing above says DIRECT is larger than FIXED; that is the measurement (5.78 against 1.51 rms).
- The (q - p) weighting is common to both parts and is not derived further.

## CORRECTIONS after agent A's check (2026-12-30, 16:46; A/RESULT.md, scripts rerun by the main session)
The cut stands: with exact derivatives Z_T = FIXED and Z - Z_T = DIRECT, no remainder (24 toy nets, all depth orders
of a, b, c, d, both paths, gaps at most 1.2e-15). Four statements above are wrong or loose. The code is right.
1. Steps 1 to 3: the gate source is P0 E_j(h_j), not E_j(h_j). E_j is not zero at position 0. Without P0 on the source
   the pair sum misses DIRECT by a median of 4.2 % in the toy.
2. Step 3: "the upstream Jacobian never enters" is true INSIDE a pair and false for the sum. A gated group's J_E sits in
   the transport T of every pair that crosses it, and it is the downstream Jacobian of another pair. Only the
   shallowest gated group's J_E is absent from DIRECT. Context groups' J_E sit in every T.
3. Step 5: "small errors" must mean a small WEIGHT displacement in a fixed gauge. Regauging two coded factors (x 3 and
   / 3) leaves E unchanged and makes the two paths disagree at leading order. The weight path needs a gauge.
4. Step 5: "eps^3 in NL" needs small context errors too. With a coded context held fixed, q - p is O(1) and GN,
   NL_fixed and NL_direct are all of order eps^2 in the gated errors. That is the case of the real panels.
Also: the cut is exact for exact derivatives; the stencil at h = .2 leaves an error of order h^2 on DIRECT (toy: 4 %
median; real: 1.5 % on one noise panel). With A = 0 the rest of FIXED moves too. A T variant exists for any path:
P(h, g*) + P(h*, g) - P(h*, g*). In random toy nets |DIRECT| is about |FIXED|: the algebra gives no dominance.
