# Which term of the exact Hessian identity gives the wrong sign of the intact-model Gram? Frozen before any panel is decomposed

Order: main session, 2026-12-30, with the second reader's amendment (journal 325). Mac GPU (MPS), 0 dollar. The WikiText-2
test split is never read. Code: curv.py, path.py, main.py, analyze.py. Panels: yesterday's, `interact/panels.json`.

## The identity, derived again
D = KL(p || q), q = softmax(z), so dD/dz_i = q_i - p_i and d2D/dz dz' = F(q) = diag(q) - q q'. For two parameters x, y:
D_xy = z_x' F(q) z_y + sum_i (q_i - p_i) d2 z_i / dx dy. The first term is the output geometry (GN). The second (NL) is
exactly zero where q = p. On the square t_a = u, t_d = 1 - u, t_b = v, t_c = 1 - v (0 restored, 1 coded), the corners
(0,0), (0,1), (1,0), (1,1) are the allocations T+ab, T+ac, T+bd, T+cd, so
C = g00 - g01 - g10 + g11 = integral of g_uv = C_GN + C_NL, for any smooth path between the corners.

## C IS PATH INDEPENDENT, ITS SPLIT IS NOT
Two paths join the same corners. OUTPUT GATE: group output = (1 - t) orig(h) + t coded(h), h the stream it receives. WEIGHT
PATH: weights = orig + t (coded - orig). The brief asked for the weight path and for an A0 that reproduces yesterday's Gram P4.
These two requests are incompatible: P4 is the Gram of the output gate.
**The output gate is primary.** It was chosen because the raw weight path FAILED the closure gate on non-panel quadruplets
(q17s: a window gap up to .16 nat against a C of .0008) and because its A0 is P4. The choice was made before any panel
decomposition was read. Every verdict below holds on a named path; "a term that vanishes at the intact model explains the sign"
is a statement about a path.
What the three mechanisms mean on the output gate: the parameters are the 55 gates, not the weights. The Jacobian is
d logits / d gate: the group's coded-minus-original output, carried to the logits by the rest of the network at its current state.
The NL term is E (q - p)' d2 z / du dv through the gates: how one group's gate changes the effect of another's on the logits.
It is NOT weight-space curvature. A gate enters its own group linearly, so all of the NL comes from the groups downstream.

## Why the raw weight path failed (gate3.log, gate4.log; measured, FIT window 0, q17s)
- The integrand is not smooth at the scale of the path near its two ends. On the diagonal (33 points) g jumps from 1.68 at u = 0
  to 10.8 at u = 1/32, stays between 11.3 and 11.7, and falls back from 10.8 to 1.69 in the last 1/32. GN and NL have rms sizes of .61
  and 1.03, and two stencils (1/64, 1/32) disagree by .70 and 2.15. In the middle the two stencils agree. The output gate
  is smooth on the same scan: rms .0032 and .0077, stencils agree within .00001 and .0005.
- The cause is measured: the container stores the attention's v at about 2,300 to 4,000 times the original's norm and o at a
  relative error of 1.0. Their product has a relative error of about .97. It is a gauge between v and o: halfway along the raw path
  the group's output is 1,400 to 2,000 times the original's.
- FIX (curv.py, load_anchor): one scalar a k/v head brings v to the original's norm and multiplies o back. The function is unchanged
  (corner gap 3e-6). After it, q17s closes within .0014 a window. The weight path below is this gauge-fixed one. It uses one
  of many possible gauges, so its split depends on the gauge too.
- Even so A0 on the weight path is not P4 (q17s +.022 against +.0013; q16 -.021 against +.0036). The tangent of the weight path at
  the original is 1.9 to 3.0 times the full jump in norm, with cosines of .60 to .85.

## Gates reached (NOISE quadruplets, never panels, container .5 b/w)
- Corners against yesterday's function: largest window gap 3e-6 nat. A0 against yesterday's Gram, same PRED windows: 7.5e-6.
  Map model against yesterday's P3 on PRED: 3e-6. float32 readout on the GPU against float64 on the CPU: 1e-6 on GN and NL. The
  brief asked for float64; float32 is used because this gap is negligible.
- Closure on the output gate, 12 FIT windows, 2 x 2 Gauss-Legendre nodes, step h = .2 (five states a node): mean gaps +.00006,
  +.00003, -.00022, +.00037 on the four panels, each within 1.5 SE of zero; rms a window .00014 to .0015. 3 x 3 nodes cost 2.25 times more
  and were not clearly better. SEALED NUMERICS: 2 x 2, h = .2. TOLERANCE: mean gap of a panel under .0006 nat (median |C| beyond noise is .005).
- D'' code on a synthetic direction (the four groups of q16 only): |GN + NL - direct D''| under .004 on GN of .6 to 2.7 (gate).
  On the weight path the same gap reaches .25 on a GN of 5.

## Objects and lots
Qwen3-0.6B-Base, 55 groups, yesterday's bench convention. Anchors: A = .5 b/w container; C = 1.0 b/w container
`theory7a/w/Q06`; B = independent GPTQ 3 bits. CORRECTION of the brief: `theory/untrained/b1.0` is another container (1.396 nat, not 1.243);
refpoint measured Q06 (refpoint/ADDENDUM-1.md).
EVAL = validation chunks 64-95. "First 16 windows" = chunks 64-79. The C of yesterday's 32 panels is ALREADY KNOWN: R-A EXPLAINS a known
number. Known too: P3, P4, P5 of each panel, hence C - P4. Blind: every GN, NL, metric and Jacobian effect, R-B, R-C, R-D, the new contexts of R-E, the
split of the map model. sets.json was drawn from yesterday's |C|/SE and a seed, no new data.

## Definitions
A0 = E z_u0' F(p) z_v0 at the intact model. A1 = mean over the square of E z_u0' F(q) z_v0. A1b = mean of E z_u' F(p) z_v.
Metric effect: A1 - A0 (metric first) or GN - A1b (Jacobian first). Jacobian effect: GN - A1 or A1b - A0. The headline is the mean
of the two orders; both orders are reported. Curvature effect: NL. C = A0 + metric + Jacobian + curvature, up to the closure gap.
LARGEST mechanism = largest median share |x| / (|metric| + |Jacobian| + |NL|). SE: window bootstrap, 4,000 draws, paired.

## Readings
- R-A: output gate; 12 panels beyond noise on 32 windows, the 20 others on the first 16. Weight path: 8 panels (the 4 all-MLP beyond
  noise and the 4 with attention of S6), 16 windows.
- R-B: D''(s) = GN(s) + NL(s) at s = 0, 1/16, ..., 1 for all groups, three anchors, both paths, 16 windows. CAUTION: GN >= 0, so a
  negative D'' implies a negative NL; "NL makes it" is then an identity, not a finding. What is measured is whether, where and by how much.
  A sign change of a CROSS term does not prove a curvature inversion: a PSD matrix can have negative off-diagonal entries. R-A (cross) and R-B
  (diagonal) are two readings. D'' is itself path dependent.
- R-C: the split on the 8 panels S8 (highest |C|/SE, one a quadruplet) on anchors B and C, 16 windows.
- R-D: every coding error scaled by s on the output gate. Split at s = .25, .5 on the 6 panels S6; corners at .75; corners and A0 at .125 on
  the 12 panels. CUT for budget: no split at .75.
- R-E: 8 quadruplets of S8, 3 new 27-group contexts each, same type composition as the half context (equal served bytes checked), 32
  windows, KL, top-1 and CE. The half context itself is known. No decomposition there (budget).
- R-F: P3 against C, C - A0, NL, metric + Jacobian; the same split applied to P3's own propagated model on the 12 panels, 16 EVAL windows.

## Lines (odds in PREDICT.md)
- (a) sign(NL) = sign(C) on at least 9 of the 12 panels beyond noise. KILL "the curvature term explains the wrong sign" if the median
  |NL|/|C| is under .50. Beside: does A0 + NL get more signs right than A0 + metric and A0 + Jacobian?
- (b) the largest mechanism on the 12 panels, output gate.
- (c) D''(s) < 0 beyond the 95 % interval at one level or more of the .5 b/w path; odds a path.
- (d) mean |NL| / mean GN along the output-gate path rises GPTQ < 1.0 b/w < .5 b/w, and is under .50 on GPTQ.
- (e) at s = .125, C(s)/s^2 has the sign of A0 on at least 10 of 12 panels and r >= .90 with it.
- (f) at least 2 of the 8 quadruplets of R-E change sign between two equal-byte contexts, both beyond 2 SE.
- (g) the sealed P3 against C - A0: R1 above 0 and above the 95th percentile of shuffled pairings, and above the R1 of A0. Partly known
  (yesterday's C, P3 and P4 are public; I have not computed it).
- (h) the map model's own NL against the real NL, 12 panels: r >= .50 and R1 above 0. This is the clean form of the central question.
- (i) the two paths disagree on the dominant mechanism (largest pooled |x|) on the 8 panels. If they do, it goes in the verdict.

## What would make the idea uninteresting
- (a) killed: the vanishing term is small and the cause is in the Jacobian or the metric.
- (i) true with NL dominant on one path only: "the vanishing term explains the sign" is then a property of the parametrization.
- (h) failed with (g) held: P3 tracks C without carrying the vanishing term in the same way.
- NL as large on GPTQ 3 bits as on the .5 b/w container: no regime to explain.

## Budget (*estimated*)
1,518 s of lock used by the gates and the smoke test (NOISE panels, FIT windows; it also wrote the 1.0 b/w R-B on 4 FIT windows and one GPTQ NOISE panel; the R-B file was not read). Sealed stages: about 45,000 window-passes, 8,000 to 9,000 s. Order: rb-A, ra12-A, rm-A, rb-C, rb-B, rc-C, rc-B, re-A,
ra20-A, rw-A, rd-A. rd-A does not start if 9,100 s are used, no stage starts after 10,300 s.
