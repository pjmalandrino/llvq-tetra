# The frozen-jump split of the term that vanishes at the intact model. Frozen before any panel is split

Order: main session, 2026-12-30, operator's go at 13:00, definition revised after hand-back. Mac GPU, 0 dollar. EXPLORATORY: these windows were read this
morning (curv/), and the 12 panels were selected on them. One model (Qwen3-0.6B-Base), one container (.5 b/w).

## Object
Output gate, as curv/. Group k adds F_k(h) + g_k E_k(h), E_k = coded_k - orig_k; g_k = 1 for context groups, the gate for a, b, c, d, 0 for restored
groups. Same 12 panels (curv/sets.json, "beyond"), same 2 x 2 Gauss-Legendre nodes, same step h = .2. NL = E (q - p)' z_uv, q of the FULL model at the node.
At a node with gate g*_k and stream h*, let e_k = E_k(h*).
- FULL: every jump live. Mixed derivative Z.
- T: a gated group adds g*_k E_k(h) + (g_k - g*_k) e_k; context jumps live. Z_T.
- F: every jump is g_k e_k. The model is the original network with injected constants. Z_F.
With the same q - p: NL_orig = <q-p, Z_F>, the original's nonlinearity alone. NL_transport = <q-p, Z_T - Z_F>, every jump's effect on
transport and on curvature. NL_direct = <q-p, Z - Z_T>, the response of a gated jump to the other gate, R E'(x) x_other. NL_resp = transport + direct.
**NL = orig + transport + direct BY CONSTRUCTION. That sum is not a check.** The checks are g1 to g5 and the closure GN + NL - C.
The split is a telescoping one: transport is measured with the direct term absent. NL_orig is taken at the coded model's node state, not at the original's own state.
Two kinds of model: REAL, and MAP (P3: jump = e_clean + [F(h) - F(H)] A), each at its own node state. The two NL_orig therefore use the same network at two different states with two sets of constants.

## A first definition was dropped before any measurement
It froze only the pair of gated jumps (variant P) and called Z - Z_P the direct term. That object also holds the gated groups' own transport (g* E') and their
second derivative (g* E''), since the gate at a node is .21 or .79. CPU toy (toy_definition.py, .txt; float64, exact derivatives, 20 random nets): Z - Z_P is at
a median relative distance of .33 from the direct term (.17 to 1.31), Z - Z_T at 7e-16 at most. The toy shows that the objects differ. It says nothing about sizes in the real model.

## Windows
The first 16 windows of ra12-A: validation chunks 64-79, tokens 0 to 1,023 of each 2,048-token chunk. The code asserts that no window is a second half of chunks 64-127 (the AutoQuant confirmation lot).
Never the test split. The cross uses the first 8. Lines b and m are judged on the 16 windows common to the real and the map stage.
Timing before the seal (NOISE panel q17h, 4 FIT windows): 43 s real, 41 s map, so *estimated* 4,050 s for stages 1 and 2 at 16 windows, under the 4,800 s rule.

## Gates (NOISE quadruplets, never panels; FIT windows)
- g1 FULL against the code of ra12-A (curv.nodes): largest window gap 4e-9 nat on NL, 1e-9 on GN (final code). TOLERANCE on the sealed windows: 1e-3 a node and window, asserted in main.py
  against ra12-A.npz, rm-A.npz and rk-A.npz; the real gap is reported.
- g2 K0: |transport| and |direct| at most 2.2e-6 nat a window. PASS.
- g3 Mutant, jumps frozen at their clean value: NL_orig moves by -19, +41, -15, +7 (1e-3) on the four windows of q17h. CAUGHT.
- g4 Step. h = .1 against .2, q17h, mean of 4 windows (1e-3): direct +.07, transport -1.71, orig +1.79 (orig itself -8.5). Down to h = .025, orig goes -8.47, -6.68, -6.24, -6.09.
  The direct term is stable (4.78, 4.85, 4.85, 4.83). THE STEP h = .2 BIASES NL_orig AND NL_transport BY A LARGE AMOUNT, with opposite signs. Their sum is not affected.
  Richardson from .2 and .1 gives -6.08, the converged value. So F is also run at h = .1.
- g5 First derivatives of T against FULL: largest relative gap .0213, .0056, .0014, .0006 at h = .2, .1, .05, .025. It falls as h^2: equal up to the finite difference. PASS.
PRIMARY numbers use h = .2 for every part, as ordered. BESIDE: the same lines with NL_orig by Richardson. Where the two verdicts differ, both are stated and the line is called step-dependent.

## Lines (12 panels decide; every score also without q07s and q07h, beside)
A line holds by its point value. It is "separated" only if the 95 % window bracket (4,000 draws, panels fixed) excludes the threshold.
- b1: |NL_resp| > |NL_orig| on more than 6 of 12, real.
- b2: R1 of the map's NL_resp against the real NL_resp > 0.
- b3: same sign, same pair, on at least 9 of 12.
- b4: R1 of NL_orig against NL >= .8, real ("the original's nonlinearity nearly suffices").
- m5: rms over panels of NL_direct above rms of NL_transport, real; on the small-context panels (8) and on the half-context panels (4).
- m6: map NL_orig against real NL_orig, R1 > .5.
- **m7, CENTRAL**: map NL_direct against real NL_direct, R1 > 0 AND same sign on at least 8 of 12.
- m8: cross, rms over panels of the curvature term above half the rms of N_A - N_0.
- m9: map NL_transport against real NL_transport, R1 > 0.
- x1 (mine): NL_direct alone against NL, real, R1 > .3.
- x2 (mine): NL_orig and NL_transport cancel: their r over panels is under -.7, real. If so, |resp| against |orig| (b1) compares two large opposite numbers and says little.

## Reading rules, sealed
b4 holds: "the lost-response operator is a direct factor of the term that vanishes at the intact model" is dead as a claim about NL. b1 and m7 both fail: unsupported.
b1, b2 and m7 hold: supported on these panels, exploratory. Any other case: mixed, said as such.

## The cross (stage 3, agent 2)
Per position, N_xy = <q_x - p, Z_y>, x and y in {map, K0}. Identity: N_A - N_0 = <q_A - q_0, (Z_A + Z_0)/2> + <(q_A + q_0)/2 - p, Z_A - Z_0>. First term: change of output
distribution. Second: change of logit curvature. The crossed products are diagnostics, not realisable networks. K0 closes poorly (35 % rms, morning addendum).
