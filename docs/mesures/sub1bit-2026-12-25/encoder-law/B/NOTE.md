# The propagation law and Tetra's encoder: second, independent treatment

Mathematician B, Mon Dec 28 16:17:27 CET 2026. Labels: *measured*, *computed*, *estimated*. Bench unless said otherwise: Qwen3-0.6B-Base, WikiText-2 train and validation (the test split was never read), 0 dollar.

1. **Proved.** Choosing among K points with a quadratic damage is one nearest-point search at a moved target, for any code; the gain of compensation is the same for every lattice at equal absolute extra error (Theorems 1 to 4). For a calibrated original and small noise, flips are first order and lost accuracy is second order (Theorem 6).
2. **Dies.** The K-best list; "24 dimensions give more directional freedom" (on the true Tetra set, less than 24 scalars at equal relative error); a top-1 term at Tetra's level as argued so far; the law's choice of a dose (my checkpoint's claim, reversed on a second calibration draw).
3. **Measured, encoder.** A third of the inherited stream error can still be read, held out, by a writer matrix. Moving the target of `o` and `down` by it takes the KL from 1.67 to .48 under rounding, .70 to .31 with GPTQ writers, .45 to .27 under true sequential GPTQ. In the last case the published local target already gives .29. Not tried on Tetra.
4. **LoaQ's (2509.06297), not ours:** correcting the residual stream by a moved weight before the coder. GPTAQ's and QEP's: the local target. 2608.06564's: the margin model `c m + b + noise`.
5. **Compensability is mostly NOT the memory law's prediction.** Median error on the inherited share: law .015, plain transport .029, other controls .05 to .16 (rounding, 3 bits); law .009, transport .040 (GPTQ, 3 bits). The depth profile is the transport's.
6. **What the law earns is under 1 bit, and it is the lost response.** Amplitude, noise and changed top-1 of eight arms, predicted from groups taken alone and hashed before assembly: on two containers the transport misses alpha by .23 and .30 and the top-1 by 20 points; with that one term .004 and 2 points. Memory and fresh energy add nothing on average.
7. **The control meant to convince failed.** At equal KL the pair (alpha, noise) gives the wrong sign of the top-1 gap on the one arm where the gap reaches 2 points.
8. **Would be ours, if it holds on other families:** the codebook-blindness theorem with its measured finite-set correction, and alpha, noise and flips computed before assembly through the lost response. Both "not found in a short search".
9. **Open:** Tetra itself, row-scale training, a second family, `Q'` without a probe.

## 1. Framework: the choice of a point as the minimisation of the predicted final damage

**Notation.** One matrix `W` (rows = outputs), input `x'` at token t on the damaged stream, `q` the coded weights, `e = q - w` (all rows stacked), `d` the inherited stream error, `d_N` the final one. The law (V4.md) writes
`d_(j+1) = d_j + (1 - Q'_j) G_j(d_j) - Q_j g_j + b_j |h_j| + c_j eps_j + sqrt(r2_j - c_j^2) |eps_j| z_j`, and the damage is `KL(h_N, h_N + d_N)`.

**What enters exactly, and how.**

| piece | in `e` | exact or not |
|---|---|---|
| a writer's own error `e x'` (`o`, `down`) | linear | exact |
| a reader's error (`gate`, `up`, `q`, `k`, `v`) at the group's output | linear + higher | first order; `gate x up` alone gives a bilinear term |
| transport to the end, `J_k` | linear | first order in `d` |
| later fresh energy `r2_j - 1 = L_j(d_j) + Q_j(d_j, d_j)` (points 177, 181) | linear + quadratic | second order; fails when it saturates (point 211) |
| memory `(c_j - 1) eps_j`, `1 - c_j` of order `t_j` | third order in the KL | dropped |
| KL at the softmax | quadratic | second order; `F = diag(p) - p p'` |
| margin, top-1 | a step function | not polynomial at any order |

**Proposition 1 (the law's objective, second order).** Let `u` be the final error with `e = 0`, `A_t` the first-order map from the matrix's output to the final logits, `D_j` the map from it to `d_j`. Keeping the terms marked second order above, averaged over the law's draws `z`,
`J(e) = 1/2 E_t |u_t + A_t e x'_t|_F^2 + sum_j w_j |eps_j|^2 [L_j(d_j + D_j e x') + Q_j(d_j + D_j e x')]`
`     = const + e'He + 2 b'e`, with
`b = 1/2 E_t[ (A_t' F u_t) (x) x'_t ]  +  1/2 sum_j w_j |eps_j|^2 E_t[ D_j'(l_j + 2 Q_j d_j) (x) x'_t ]`, `l_j` the vector of the form `L_j`.
*Proof.* Each kept term is a polynomial of degree at most 2 in the affine function `e -> d_j + D_j e x'`; the draws `z` have mean zero and are independent of `e`, so they enter by their energy `w_j` only; collect degrees. QED.

So the inherited error enters `b` in two ways: through the final overlap `A'Fu` (published: it is what GPTAQ, QEP, G2PTQ and gradient methods approximate), and through the **odd effect** `l_j` (the law's own term: an error that shrinks the later groups' fresh energy is worth making). I found the second term in no paper read (section 6). It is a third-order quantity in the size of the coding error unless `eps_j` is large; at .5 to 1 bit it is not small, at Tetra's level it was not measured here.

**Theorem 1 (when one search is enough).** Let `J(q) = (q-w)'H(q-w) + 2 b'(q-w)`, `H` positive definite, `C` any closed set. With `w* = w - H^-1 b`,
`J(q) = |q - w*|_H^2 - b'H^-1 b`. Hence `argmin over C of J` = nearest point of `C` to `w*` in the metric `H`, whatever `C` (lattice, finite, shaped, shape-gain).
*Proof.* Complete the square; the second term does not depend on `q`. QED.
The K best of `w` then contain nothing that one search at `w*` misses. The operator's K-list is a truncated version of that search.

**Theorem 2 (the gain does not see the code).** Let `C` be a lattice, `w` uniform modulo `C` and independent of `b`, `q0` and `q*` the nearest points (metric `H`) to `w` and to `w*`. Then
`E J(q0) - E J(q*) = b'H^-1 b`, for every lattice in every dimension.
*Proof.* `J(q*) = dist_H^2(w*, C) - b'H^-1 b` and `J(q0) = dist_H^2(w, C) + 2 b'(q0 - w)`. `w*` is uniform modulo `C` as `w` is, so the two distances have one law; the Voronoi cell is symmetric, so `E(q0 - w) = 0`. QED.

**Theorem 3 (the frontier).** Same hypotheses, `H = I`, `D0 = E dist^2`, `u` a unit vector. For every encoder `w -> q(w)` in `C` with `E|q - w|^2 <= (1 + delta) D0`,
`E[-<q - w, u>] <= sqrt(delta D0)`, with equality for `q` = nearest point to `w - sqrt(delta D0) u`.
*Proof.* For `s > 0`, `E|q-w|^2 - 2 s E[-<q-w,u>] + s^2 = E|q - (w - s u)|^2 >= D0`, so the gain is at most `(delta D0 + s^2)/(2s)`; take `s = sqrt(delta D0)`. The nearest point to the moved target makes it an equality and has gain `s` and extra energy `s^2`. QED.
Consequence: at the same **absolute** extra error, Z^24, E8^3 and Leech give the same compensation. At the same **relative** extra error the better code gives less, by `sqrt(D0_Leech / D0_Z) = .888`.

**Theorem 4 (what a list buys).** The oracle at hand is Euclidean (Tetra's encoder), the metric is `H` with condition number `kappa` on the block. Let `rho` be the Euclidean distance from `w*` to `C`. The optimum of `J` lies in the ball of radius `sqrt(kappa) rho` around `w*`; a list decoder of that radius **centred at `w*`** is exact, and for `kappa = 1` the list has one element.
*Proof.* `lmin |q* - w*|^2 <= |q* - w*|_H^2 <= |q_E - w*|_H^2 <= lmax rho^2`. QED.
So a list buys the anisotropy of the metric inside a block, never the linear term. **Centred at `w`** it buys the linear term badly: the point that a shift `s` calls for sits at squared distance about `D0 + |s|^2`, and the mean number of points of a unit-density lattice in that ball is `V24 (D0 + |s|^2)^12`: for Leech 1.4, 6.7, 60 and 1,891 at `|s|^2 / D0` = .1, .25, .5, 1 (*computed*).

**When it does not reduce.** (i) Margin objective: section 5, a reweighted sequence of moved targets. (ii) Saturating response: re-linearise at the current stream, again one search a pass. (iii) Coupling between rows: `H = E[x'x'' (x) A'FA]` is not block diagonal; one search per block is then coordinate descent, with `b` updated between rows. (iv) Two matrices of one group at once (`gate x up`): bilinear, alternate.

**Theorem 5 (directional resolution).** `b` is estimated from `T` tokens: `b^ = b + n`, `beta = b'H^-1 b`, `nu = E n'H^-1 n`. A target moved by `-s H^-1 b^` changes the true objective by `-(2s - s^2) beta + s^2 nu` in the mean. It pays at full strength if and only if `beta > nu`; the best strength is `s* = beta / (beta + nu)` and the best gain `beta^2 / (beta + nu)`. For a linear regression with noise energy `(1-eta)D`, `nu = (1 - eta) D p / T_eff` and `beta = eta D`, so
`beta / nu = [eta / (1 - eta)] T_eff / p`.
*Proof.* Expand, the cross term in `n` has mean zero; second line: covariance of least squares. QED.
Both `beta` and `nu` are sums over the 24-blocks (in coordinates where `H = I`), so a block has on average the layer's signal to noise ratio: **the resolution at 24 weights is `eta T_eff / ((1-eta) p)`, the same number as for the layer.** Two readings:
- the law's *scalars* (`Q', c, r2, t`) have no resolution at all: they give the size of `b`, not its direction, and leave every block's candidates tied;
- the law's *vectors* (the streams `d_k` it walks, the maps `Q`) do. Resolution is a property of the regression, and `eta` measures it (section 3).
No single block's choice is ever visible in a measured KL (*estimated*: there are 6 million writer blocks in the 0.6B); the sum is.

## 2. Directional freedom on the true sets

**Computation.** Exact list decoding on Tetra's own trellis (all 4,096 rows of the table, both parities, no shrink rule, nine scales, two gains), compared with 24 scalars of 4 levels (the same 48 bits, step .9957 sigma) and with the infinite lattices Z^24, E8^3, Leech at one density. Targets for the finite sets: 1,500 blocks of 24 rotated weights drawn from six matrices of the 0.6B, in units of the row scale, so the radial law is the weights' own (sd of the block norm .14; gains .882 and 1.109). Code `code/dir/`, data `d/inf.csv`, `d/tetra_*.csv`. All *computed*.

**2a. The second reader's maximum**, `max -<q - w, u>` under `|q - w|^2 <= (1 + delta)|q0 - w|^2` block by block, minus the nearest point's own value, `u` uniform:

| delta | .02 | .05 | .1 | .2 | .5 | 1 |
|---|---|---|---|---|---|---|
| Z^24 (D0 2.011) | .079 | .174 | .306 | .499 | .885 | 1.311 |
| E8^3 (D0 1.715) | .050 | .116 | .217 | .383 | .753 | 1.159 |
| Leech (D0 1.576) | .032 | .082 | .168 | .320 | .679 | 1.096 |
| 4-level scalar (D0 .1184) | .020 | .043 | .073 | .115 | .200 | .293 |
| **Tetra (D0 .0849)** | **.008** | **.021** | **.040** | **.075** | **.155** | **.244** |
| blocks with any better point, scalar / Tetra | .46/.13 | .76/.29 | .92/.49 | .99/.74 | 1/.97 | 1/1 |

(First three rows in units of the unit-density lattices, last ones in row-scale units; every figure is a feasible lower bound. The scalar rows are exact to the grid of a dynamic program. For Tetra the Lagrange upper bound is .030 to .039 above the value given: that Tetra is under the scalar is settled from delta = .2 on, and rests on the list search below.) **At equal relative extra error the vector code has less directional freedom than the scalar one, not more**: its nearest point is better and its neighbours are further away.

**2b. The quantity that matters is an average over blocks**, because the damage is a sum. Theorem 3 gives it exactly for infinite lattices, `sqrt(delta D0)`, the same for all codes at the same absolute extra error; the simulation returns gain / shift = 1.00 to 1.01 for the three lattices from shift .7 up (.95 to 1.07 for small shifts, noise of 3,000 blocks).

**2c. Where the finite, shaped sets depart.** Gain in the objective divided by its value in Theorem 2 (1 = the infinite lattice), at shifts of .1 to .5 times sqrt(D0):

| direction of the shift | Tetra | 4-level scalar |
|---|---|---|
| uniform | 1.00, .96, .96, .95 | .96, .92, .93, .90 |
| the weight is shrunk (`u` along `+w`) | .64, .57, .54, .48 | .53, .54, .56, .57 |
| the weight is grown (`u` along `-w`) | .69, .64, .62, .60 | .50, .49, .50, .48 |

- Uniform direction: Tetra keeps 3 to 5 points more of the ideal gain than the scalar. That is all that is left of the hypothesis of a richer geometry. At the same absolute extra error its gain is 1.02 to 1.03 times the scalar's.
- **Radial direction: half of the gain is lost by both.** Tetra has two radii per direction. For large shrinks it is worse than the scalar (.082 for .098 at an extra error of .2 D0). A compensation that amounts to rescaling (the lost response `Q'`, a gain error) must not be asked of the points: it belongs to the row scale, one free real number a row, already in the format.
- The shaped set is not centrally symmetric and not a lattice, so Theorem 2's symmetry argument fails; the table is its measured size.

**2d. What an infinite-lattice argument proves:** Theorems 1 to 3, hence the equality of codes at first order. **What it does not:** the loss in the radial direction, the overload of the scalar, and per-block maxima at small delta, where the discrete neighbourhood decides.

**2e. By the way.** The production rule is not the exact nearest point: mean squared error .0863 with the gain chosen by the norm, .0853 by the projection, .0849 exact: .05 dB for the gain rule and .02 dB for the search, *computed* on these 1,500 blocks. The fact "the nearest point is exact for the per-layer objective" holds for the ball encoder, not for Tetra.

## 3. The compensable share

**Definition.** At a place with (damaged) input `x'_t` and target error `D_t`, rows weighted by `1/rms(h'_t)` (the units in which the next norm reads them), `eta = 1 - inf_B E|D - B x'|^2 / E|D|^2`, the population version of the second reader's `|X X^+ D|^2 / |D|^2`. Four targets are read: `x_d` (the error of the normalised input itself, what `q k v gate up` inherit), and at the writers `o`, `down` with input `z'`: `loc = W(z'-z)` (local target), `inh = d` (the inherited stream error alone), `str = d + loc`. The writer's own coding error is excluded: it is linear in `z'` by construction and would count as 100 % compensable.

**Bias.** For `n` independent rows, `p` inputs, noise of the regression uncorrelated with its size: in sample `E eta_in = eta + (1 - eta) p/n`; held out, ordinary least squares, `E(1 - eta_out) = (1 - eta)(n-1)/(n-p-1)` (inverse Wishart mean). *Proof.* Residual projection of rank `n - p`; second line `E tr(S (X'X)^-1) = p/(n-p-1)` for Gaussian `X` of covariance `S`. QED. Tokens of a window are not independent, so `n` is an upper bound on the effective size and the debiased value is still a little low. Reported value: ridge, penalty chosen on 4 train windows, scored on 12 validation windows: a **lower** bound of `eta`.

*Measured*, medians over 54 groups, n = 28,644, p = 1,024 (`x_d`), 2,048 or 3,072 (writers):

| target | r3: in sample / held-out OLS / debiased / ridge | g3i0: same |
|---|---|---|
| x_d | .563 / .473 / .492 / .483 | .453 / .327 / .351 / .345 |
| loc | .657 / .447 / .496 / .509 | .580 / .318 / .383 / .394 |
| inh | .517 / .281 / .334 / .358 | .455 / .145 / .212 / .273 |
| str | .541 / .308 / .364 / .390 | .482 / .202 / .275 / .282 |

In sample the share is overstated by a factor 1.2 to 1.7. Held out, **about a third of the inherited stream error is linearly readable at the writers**: 24 to 59 % by group under rounding at 3 bits, 8 to 36 % under GPTQ at 3 bits.

**Why it is not small.** `x'` contains the error it is asked to predict. If the error were white of relative energy `t` and independent of the clean state, the readable share would be the mean over eigenvalues `s_i` of the clean covariance of `s/(s_i + s)`, `s = t mean(s_i)` (Wiener filter): most directions of the state are nearly empty, an error shows there. That formula has no fitted constant; it gives the order of size and not the profile (below).

**The prediction, hashed at 12:14:30 before any assembled run** (`PREDICT-ETA-B.md`, `.sha256`): the same regressions on the stream the law walks (v4, its probe read at its own displacement; each coded group alone; nothing assembled).

| | r3 | g3i0 |
|---|---|---|
| final KL, law / true | 1.653 / 1.609 | .655 / .731 |
| median gap law - true in absolute value: x_d, inh, str, loc | .007, .014, .012, .003 | .010, .009, .007, .005 |
| largest gap: same | .021, .023, .020, .012 | .017, .019, .020, .036 |
| Spearman over depth, `inh`, MLP / attention | .99 / .99 | .93 / 1.00 |
| sign of the bias of the law on `inh` | -.014 | -.009 |
| Wiener formula on x_d: median gap, Spearman | .116, .23 | .107, .41 |
| dose `lam`: median gap, largest | .006, .059 | .010, .070 |

Lines: **E1, E2, E3, E4 and D1 hold on both arms** (my odds were .50, .55, .75, .80 and .65/.50); D2 holds on r3 (Spearman .51 for a line of .4, odds .35; .54 on g3i0, not a line). The kill line is far. **The law's walk gives the compensable share and its profile in depth to about one point before any assembly. Section 8 shows that this is mostly the transport's doing, not the memory's.** The bias has the predicted sign: the law's fresh part is a blind draw, which no regression can read.

Profile of `inh`, medians by blocks of four, MLP writers: r3 .57 .42 .42 .43 .45 .36 .30; g3i0 .17 .32 .31 .28 .33 .31 .32. Attention writers: r3 .44 .32 .31 .34 .35 .30 .25; g3i0 .08 .20 .23 .20 .22 .25 .28. **The profile belongs to the coder, not to the network**: rounding starts high and falls, GPTQ starts low (it has already spent what its inputs can read) and then stays flat.

## 4. The dose

**Two targets that the literature keeps apart but does not compare.** At a writer matrix with damaged input `z'`:
local target `loc = W(z' - z)` (GPTAQ, QEP, Qronos: give the layer its clean output back), stream target `str = d + loc` (LoaQ's second term: give the stream back). Let `S` be the held-out fit of `loc` from `z'`, `M` the metric of the final damage (`J'FJ`, plus the odd and even terms of section 1).

**Proposition 7 (the dose of a local correction, seen from the end).** Subtracting `s S` from the group's output changes the predicted final damage by `s^2 |S|_M^2 - 2 s <d + loc + v, S>_M`, `v` the rest of the final error carried back to this place. Hence
`s* = lambda_L + <d, S>_M / |S|_M^2 + <v, S>_M / |S|_M^2`, with `lambda_L = <loc, S>_M / |S|_M^2`,
and a fixed dose `s0` captures `1 - (1 - s0/s*)^2` of the best gain.
*Proof.* A parabola in `s`. QED.
- `lambda_L <= 1` in expectation is the shrinkage of Theorem 5 (regression noise); it is near 1 with tens of thousands of tokens.
- **The second term is the absorption.** A block answers an inherited error by opposing it (`<d, G> < 0`: arXiv 2609.11716 at 4 bits, this laboratory's points 206 and 210). A local correction gives the clean output back and so **removes the absorption along with the damage**. Its best dose is below 1 even with infinite data, and it is 0 or negative once `-<d, S>_M >= <loc, S>_M`.
- The law gives every quantity in this formula before any assembly: it walks `d`, and `loc`, `S` are read on its stream.

**Proposition 8 (two terms).** For the correction `a S_loc + b S_inh` (LoaQ's form), if both fits are the same orthogonal projection applied to `loc` and to `d`, the stream optimum is `a = b = 1`; at a fixed `b < 1` it is `a*(b) = lambda_L + (1 - b) <d, S_loc>/|S_loc|^2`. A dose of the local term under 1 is therefore the price of not correcting the skip path.
*Proof.* Normal equations; `<d - b P d, P loc> = (1 - b) <d, P loc>`. QED.

**Proposition 9 (doses in series).** If `m` successive matrices can each reach the same compensable part and each removes a share `s` of what is left, `(1 - s)^m` is left. So the second reader's table (up to 24.5 % of the gain left by a fixed .5) is an upper bound per matrix and not for the network.

**The dose block by block** (`lam` = Proposition 7 in the stream metric, law's stream, frozen before the true runs; the terms `v` and the odd effect are left out).

| | r3 | g3i0 |
|---|---|---|
| law's dose, quartiles over groups 4..55 | .70, .85, .99 (range .44 to 1.65) | .52, .83, .96 (range .35 to 1.50) |
| MLP, blocks 1 to 15, law / true | .65 / .65 | .42 / .41 |
| MLP, blocks 16 to 27, law / true | .89 / .87 | .75 / .75 |
| attention, law / true | .91 / .91 | .93 / .92 |
| shrinkage part alone, `lambda_L` | .97 | .95 |
| share of the best stream gain kept by a fixed .5: median, worst | .83, .51 | .83, .56 |
| same for a fixed 1 | .97, below 0 | .95, below 0 |

So **the dose under 1 is not regression noise (that part is .95 to .97): it is the absorption**, and it sits in the early and middle MLPs. The fixed .5 of QEP and the grid values .4 to .6 of LoaQ are close to what the law gives for those MLPs and too low for attention and for the late blocks. That this is why .5 works in *their* models is a conjecture.

**In the final KL, one group corrected at a time** (float correction on the coded model, 18 groups, 6 validation windows, the rest of the coded model unchanged; *measured*, best = vertex of the parabola through doses 0, .5, 1):

| KL gain summed over the 18 single corrections | r3 | share of the best | g3i0 | share of the best |
|---|---|---|---|---|
| local, dose .5 | .567 | .75 | .209 | .78 |
| local, dose 1 | .533 | .70 | .213 | .79 |
| local, law's dose | .641 | .84 | .243 | .91 |
| stream, dose .5 | 3.42 | .81 | 1.15 | .74 |
| stream, dose 1 | 3.94 | .93 | 1.52 | .98 |

(Sums of single gains, they do not add up in the assembled model.) The second reader's table is right as algebra; its input is the dose, and here a fixed .5 leaves 22 to 25 % of the best local gain, a per-matrix figure (Proposition 9). **The larger loss is not in the dose, it is in the target: at one matrix the stream correction is worth 5 to 7 times the local one.**

**In the assembled model, admissible points.** Writers `o` and `down` re-encoded in sequence at the moved target, points of the same 3-bit format; readers unchanged; fit on 28 train windows, ridge on 4 others, scored on 32 validation windows (the 12 of the first tables and 20 new ones); *measured*.

| r3, rounding | draw 1 (CPU): KL, top-1 % | draw 2 (GPU, other train windows): KL, top-1 % |
|---|---|---|
| none | 1.666, 41.9 | the same arm (no fit) |
| one factor a row (what a row scale can do) | not run | 1.292, 47.6 |
| local, .5 | .721 on the 12 windows | .772, 56.2 |
| local, 1 | .696, 57.1 | .676, 58.6 |
| local, law's dose | .666, 58.5 | **.763**, 56.6 |
| stream, .5 | .542, 63.4 | not run |
| stream, .75 | not run | .520, 63.8 |
| stream, 1 | .483, 65.1 | .517, 62.7 |
| stream, law's dose (median .98) | .496, 65.4 | .539, 63.0 |
| stream, 1.25 | not run | .575, 61.0 |

| g3i0, writers re-solved by GPTQ, readers independent GPTQ | KL, top-1 % |
|---|---|
| none | .696, 61.5 |
| stream, 1 | **.310**, 73.2 |

| g3s, TRUE SEQUENTIAL GPTQ 3 bits (every matrix on the stream damaged by all before it) | KL, top-1 % |
|---|---|
| none | .453, 67.5 |
| local, 1 (GPTAQ's target, on the writers) | .292, 73.5 |
| stream, 1 | **.274**, 74.6 |

(CPU, draw 1; not calibrated with the laboratory's token count, so this .453 is this script's baseline and no other's.)

- **Decided:** none, then local, then stream, by steps of a factor 2.4 and 1.3 to 1.5, on two draws. The stream correction also halves the KL of GPTQ writers, and it takes 40 % off a true sequential GPTQ, so the gain is not rounding's weakness alone (one draw each). **On sequential GPTQ the local target already earns 36 % and the stream adds 6 % to that: under the resolution of one draw.** The advantage of the stream target shrinks as the coder gets better.
- **Not decided: any choice of dose.** On draw 1 the law's local dose is under dose 1 (.666 for .696), on draw 2 over it (.763 for .676). My checkpoint said it won; **that is retracted.** The standard error I gave (.009) was over validation windows and left out the calibration draw. The same arm with the same windows even reads .479, .490 and .505 according to where the products of the normal equations are rounded (12 windows): the ridge choice and the sequence amplify it. One draw decides nothing under .03 to .05.
- The missing cell: the stream target at the law's dose ties with dose 1 (.013 above on draw 1, .022 on draw 2). The honest rival, a grid read on the 4 selection windows, picks 1 on draw 2 (selection KL .453 for .453 at .75 and .464 for the law's dose). **The law's dose earns nothing for the stream target**, as its own value, .98, says.
- The shift is not a perturbation: its energy is .3 to 1.7 times the coding error's. 4 to 5 % of it (stream), 12 to 17 % (local) lies along the matrix's own rows.
- The forecasts of `PREDICT-WALK3.md` (13:41): A holds (.481 forecast, .484 measured on the 12 windows); B's order is broken at the local doses; C holds except its last clause on the row arm's noise, which was not forecast; D's stream 1 on GPTQ was forecast -27 %, it is -55 %: wrong by a factor 2.

**Where the dose is unstable.** `s*` has `|S|_M^2` in the denominator: it runs away where the local error is small beside the inherited one (last blocks: 1.2 to 1.65). There a clamp to [0, 1] is needed (used above). It is most below .5 in the MLPs of blocks 3 to 18 of the GPTQ arm. The predicted and true doses differ by at most .07.

**What the law is needed for, honestly.** A sequential calibration walks the damaged stream anyway: `d`, `S`, hence `eta` and `s*` can be read there for nothing. The law gives them *before*, group by group in parallel, and it says *why* the dose is under 1. It is an explanation and a planning tool, not a cheaper encoder.

## 5. The margin objective

**5.1 The flip probability.** `m = z_1 - z_2 > 0` the original's margin at a token, `dm` the change of that difference. Under the law `dm = v'd_N` (`v` the difference of the two unembedding rows through the final norm), with mean `mu` (systematic part: `Q`, `b`, memory) and variance `s^2 = v' Cov(d_N) v` (fresh parts). `P(flip) = Phi(-(m + mu)/s)` for two candidates; with a full vocabulary it is the probability that any rival passes, which I simulate.

**Theorem 6 (flips are first order, lost accuracy is second order).** Let the original be calibrated: at a token with logits `z`, the truth is `y` with probability `p_y(z)`. Let the margin between the two leading answers have density `f` continuous at 0, `f(0) > 0`, other answers negligible, and let `dm = s xi`, `xi` independent of `m`, `E|xi|^3` finite. As `s -> 0`,
`P(flip) = s f(0) E[xi^-] + o(s)`,
`accuracy lost = s^2 f(0) E[(xi^-)^2] / 4 + o(s^2)`,
`E KL = s^2 E[p_1 p_2 xi^2] / 2 + o(s^2)`.
Hence, at a fixed shape of the noise, **accuracy lost is proportional to the KL and to the square of the flip rate.**
*Proof.* A flip happens iff `m < s xi^-`: integrate `f` over `[0, s xi^-]`. A flip at margin `m` costs `p_1 - p_2 = tanh(m/2) = m/2 + O(m^3)` by calibration, whatever the reason for the flip: `int_0^(s xi^-) f(m) m/2 dm = f(0) s^2 (xi^-)^2 / 4 + o`. The KL of two Bernoulli laws whose logit moves by `s xi`. QED.

**Consequences.**
1. A term that rewards top-1 *agreement* spends its effort on ties, where a flip costs `m/2`, about nothing. It improves the reported agreement at first order and accuracy at second order only.
2. For a calibrated original and a small error, the accuracy loss is itself a quadratic form in the error. Its weight on `dm^2` is concentrated on near-ties, the KL's is `p_1 p_2 / 2`, spread over uncertain tokens. A margin term can only *redistribute* error between the two; it cannot open a new order of gain.
3. It can help truly when (a) the original is miscalibrated on the task, (b) the coded model has lost margin everywhere (the damage is not small and flips happen at large margins), or (c) the tokens of the task are few and known, so that weight is taken from all the others. Case (c) is fitting the benchmark's distribution.

**5.2 Test of the accuracy line**, on 29 distinct census dumps of this repository (MMLU, 14,042 questions, three originals 4B, 8B, 14B, four-letter logits; `code/mmlu_square.py`, `d/mmlu_square.txt`), *computed* from *measured* logits, nothing fitted beforehand, not a blind test:
- log(accuracy lost) on log(flips), one intercept a model: **exponent 1.90, 95 % [1.80, 2.04]** (bootstrap over arms, which share originals and are not independent), rms residual 7 %. Flips range from 6 to 58 %, losses from .8 to 30 points: the quadratic holds far beyond the small-noise regime in which it is proved.
- Within a model `loss / flips^2` is nearly constant: .89 to 1.31 (4B), 1.36 to 1.52 (8B), 1.86 to 2.11 (14B).
- Example: 8B, AWQ to sealed, flips x 2.06, loss x 4.0; 14B, x 2.15 and x 4.1.
Consequence for "six cases where perplexity and MMLU moved in opposite directions": a small change of KL changes the expected loss in proportion; what is then read on MMLU is that change plus the noise of a paired census. I did not re-read the six cases.

**5.3 Where the accuracy is lost** (`d/mmlu_margin.txt`):

| model | flips | loss | share of the loss from margins under 1 / over 3 logits | net loss a flip, margin under .5 / over 6 |
|---|---|---|---|---|
| 4B sealed | 27.55 % | 6.79 | .05 / .68 | -.02 / +.82 |
| 8B sealed | 19.14 % | 4.99 | .08 / .62 | +.03 / +.77 |
| 14B sealed | 13.24 % | 3.26 | .23 / .42 | +.10 / +.73 |
| 8B AWQ 4 bits | 9.30 % | 1.24 | .18 / .29 | -.01 / +.77 |

At Tetra's level the accuracy is not lost on ties: two thirds of it goes with decisions the original made by more than 3 logits. The coded model keeps .58, .65 and .77 of the letters' centred logits (4B, 8B, 14B; AWQ .98 and .96). The enemy is the **loss of amplitude**, a mean effect (`Q`, `b` in the law), not a lack of care for close calls. The value of a flip by the original's calibrated probabilities overstates the loss (9.78 for 6.79 points on the 4B): the coded model's own evidence counts for something.

**5.4 Disagreement and KL on the 4B job** (the main session's remark; `code/sqrt4b.py`). **Checked and explained.** Predicting each allocation's disagreement from the sealed set's by `sqrt(KL ratio)`: errors -.11, -.13, +.07, +.09, -.60, -.24 point (duel's form), mean .21; a linear law gives 1.22, a constant .98. The paired standard error of such a difference is .34 to .43 point, so the .60 is noise, 1.4 standard errors. Fitted exponent .42 [.24, .57]; served form .35 [.11, .57]; dry run .51 [.36, .62]. **Among these allocations of one model on one corpus, no information in the top-1 agreement beyond the KL is detectable.** The exponent itself is published (2610.00694).

**5.5 A predicted agreement from the law's KL alone**, dry run, 8 windows, 1,024 positions (`code/top1.py`): one noise size, solved so that the simulated KL equals the law's prediction, applied to the original's own logits.

| | sealed | law | sum | random0..3 |
|---|---|---|---|---|
| measured top-1 % | 43.75 | 49.90 | 47.75 | 47.17 47.95 47.95 46.88 |
| predicted, isotropic error of the hidden state | 35.37 | 41.24 | 40.02 | 39.36 39.61 39.42 39.36 |
| same, at the measured KL | 38.06 | 43.27 | 42.09 | 41.47 42.20 41.78 41.04 |
| independent noise on the logits, law's KL | 39.19 | 42.46 | 41.78 | 41.41 41.55 41.45 41.41 |

**It fails in level: 5 to 9 points too low**, about 2 of them from the law's KL being high, the rest from the noise model. A real error puts its KL on few tokens (2610.00694 measures this concentration), so a given mean KL breaks fewer decisions. The flip probability by margin is right over 3 logits (.34 / .30, .16 / .15) and too high under (.54 measured, .70 predicted between 1 and 2). It ranks the flips no better than the margin alone (AUC .70 and .72). **Usable form without any anchor: walk the logits themselves (section 9), not a noise model fed by the KL.**

**5.6 The encoding algorithm of a margin objective, and its cost.** Replace the step by a smooth convex loss `phi(m'_t / tau)` on the margin of the task's tokens. At the current stream its expansion is `phi' v'A e x' + 1/2 phi'' (v'A e x')^2`: one more linear and one more quadratic term, so Theorem 1 applies again: **a mixed objective KL + margin is a moved target with `H` and `b` reweighted by token**, re-linearised two or three times. Cost: the encoder's (one search a block a pass), plus one backward pass a calibration batch to carry `v` to each matrix. That is the machinery of GuidedQuant and G2PTQ with another gradient; the law does not provide `v`.

**When a margin term can help a benchmark, when it can only tie.** It can only tie, at first order, when the original is calibrated on the task and the damage is small (Theorem 6). It can help when flips occur at large margins with a common sign, i.e. when amplitude is lost; there the right term is one that restores amplitude on the task's directions (a linear term), and row scales already do part of it. My reading of the evidence: at 2 bits a KL term already points there, and a top-1 term beside it adds noise from the ties. A *test* of that sentence was not run.

**5.7 The constant 42 to 43 on MMLU, and the law's int4 pick** (questions of the main session; dumps read only; `code/const.py`, `d/const.txt`). KL4 = KL over the four letters. Noise model: independent Gaussian noise of one size on the four logits of the f16 dump, size solved to give KL4; nothing else.

Small-noise constant, closed form: `C0 = f(0) / sqrt(pi) / sqrt(E[1 - sum p^2] / 2)`, `f(0)` the density of margins at 0, `p` the original's letter probabilities. *Proof.* The difference of two logits moves by `N(0, 2 s^2)`, flips `= f(0) s / sqrt(pi)`; KL `= s^2 E[1 - sum p^2]/2`. QED (two leading letters).

| | constant from the original alone: small noise / at the arm's KL4 | measured | with the arm's amplitude `c` read on it |
|---|---|---|---|
| 4B, eight arms (KL4 .44 to .76) | 35.5 / 30.6 to 31.3 | 41.5 to 43.4, one at 46.2 | 38.0 to 42.0 |
| 8B, four 2-bit arms | 29.4 / 27.7 to 28.0 | 33.0 to 36.2 | 32.6 to 34.8 |
| 14B, two 2-bit arms | 28.2 / 27.1 | 32.3 to 32.6 | 31.2 to 31.3 |
| 8B and 14B, AWQ 4 bits | 28.3 | 26.8, 25.7 | 28.7, 28.9 |

- **The square root: yes. The constant from the original alone: no at 2 bits, about right at 4 bits.** At 2 bits it is 15 to 33 % too low. The missing number is the amplitude: with `c` (.44 to .70 on the 2-bit arms) added, the constant is within 9 % on every arm. `c` is read on the coded arm, so this is an account of the constant, not a prediction of it.
- Accuracy: from the original and KL4 alone the noise model gives 73.77 for 73.80 measured (8B AWQ) and 78.06 for 78.11 (14B AWQ), but 65.5 for 63.4 on the sealed 4B: **at equal KL4 the 2-bit arm is 2 points under pure noise.** With `c`: 62.8 and 63.1 for 63.4 and 63.2 (sealed, pick); mean error over the eight 4B arms about .7 point, up to 1.8.
- **The pick**: against the sealed file, agreement +.11 point (se .34), KL4 -.1 % (se 1.2 %), accuracy -.23 (se .32). An 8 % fall of KL4 is excluded by six standard errors: the gain made on WikiText-2 does not exist on MMLU's prompts. It is not a dissociation between KL and accuracy, it is a KL measured on another text.
- **For an objective at encoding.** (i) Multiplying all logits by one factor changes the KL and no answer; flips depend on noise over amplitude, so part of a KL gain (the part that only restores amplitude) is worth nothing in a benchmark. (ii) At equal KL, what costs accuracy is noise relative to the kept margin. A top-1 term sees this and the KL does not fully, which would be the one real argument for it, with a *scale-free* margin term. **The bench did not support it**: at matched KL on running text the gaps are under 2.2 points and the pair misses the sign of the largest (section 9). (iii) The first lever is the text: calibrate `b` and `H` on prompts like the target's. None of the three was tested.

## 6. Prior art

Method: public pages read through a fetch tool that summarises the HTML; long papers were cut near 100,000 characters and I asked for the second part where the piece mattered. No PDF opened, no equation checked by hand against the source, except that every equation used below was given explicitly by the tool. "Not found" means absent from about ten short searches.

| piece | who has it | what is left |
|---|---|---|
| local target, damaged input, clean output | GPTAQ 2504.02692; QEP 2504.09629 (moved weight `W + a W(X - X')X''H^-1`, a = 1/2 by default, per-layer tuning left as future work, no sweep, chain model without skip); Qronos 2505.11695 (`|XW - X~Q|^2`, no strength, skip path not mentioned) | nothing |
| **stream target with the skip path, closed form, as a moved target before GPTQ** | **LoaQ 2509.06297**: `W~ = (I + a H^-1 C) W + b H^-1 X'(h' - h)`, `h` the residual stream; grid search, best `a` .4 to .6, reported `a` .4 and `b` .15; reason given: a correction too large cannot be absorbed | **the idea of correcting the stream is theirs.** Not in it: a prediction of `a` and `b`, the absorption, a held-out share |
| strength per module | MARR 2605.17997: feedback search; best fixed strength .5 on one model and .25 on another, 1.0 worse on both (2-bit weights, 4-bit activations); no theory of why it is below 1 | Proposition 7 gives a cause and a number; that it explains THEIR optimum is not tested |
| linear term from gradients, block output or KL | G2PTQ 2609.31009 (trust region by grid); GuidedQuant and YAQA (laboratory's note) | a gradient-free linear term |
| joint training of the codes on the final error | 2607.14630, scalar codes, by gradient | a solver without gradient |
| absorption: blocks oppose the inherited error | 2609.11716: cross term cancels 50.2 % of the added error at 4 bits, 99.9 % of it from the response; removing it by projection hurts; use for quantization left open | the link "a local correction removes the absorption", hence a dose under 1: **not found in a short search** |
| compensable share `eta` as a function of depth, held out, predicted before assembly | **not found in a short search** | open to us |
| flips as the square root of KL | **2610.00694**: exponent .48 to .57 over 54 references, constant depends on the corpus, total variation better than KL; the small-noise formula with the density of margins at 0 and the isotropic model run on the original alone | nothing on that half |
| accuracy lost as the square of flips, from calibration | not in 2610.00694 (which gives a counterexample at equal KL: pruning loses 33 points, another method gains 5) nor in 2611.27155; **not found in a short search**; the argument is close to classical excess-risk bounds under a margin condition | Theorem 6 second line and its test |
| coded margin = `c m + b + noise`, flip probability from it, rescaling all logits changes no decision | **2608.06564** (2611.27155 for the zero-drift form) | the model is theirs. They fit `c`, `b`, `s` on the coded model's own margins, a condition at a time, say they cannot explain the mechanism, and find that constants do not transfer (26.8 points of median miss at 3 bits). I found in it no derivation from layers or weights and no comparison at matched KL. **Left: `alpha` and the noise computed from groups taken alone, before assembly** (section 9) |
| margin in the rounding objective | Decision-Aware Rounding (NeurIPS 2026 affinity posters 162701 and 163684), 3 bits, last two blocks, gradients: harmful flips 26.7 to 19.3 % with accuracy unchanged (43.14 and 42.92 %) on one model, a gain on a weaker one | their first result is what Theorem 6 predicts |
| lattice codebook + candidate list or moved target from propagation | LLVQ 2603.11021, QuIP# 2402.04396 (error feedback, no inherited error); **not found in a short search** | open, but Theorem 1 makes the list pointless |

**The paper the second reader cites exists**: arXiv 2608.06564, "Which Decisions Low-Bit Quantization Breaks, and How to Predict Them" (Wu, Dhiman, Koshiyama; version 5 of 5 October 2026): 16 models, 8 families, .6B to 32B, tool calls, refusals, MMLU, BoolQ, BBQ. It says the coded margin is `c m + b + noise` with `c` near .86 at 4 bits and .29 at 3 bits (median). It tests label-free repairs, one of them a rounding by margin gradients, and none does better than spending the same bytes evenly. That is evidence against a margin objective, not for it.

## 7. What survives, and the smallest decisive experiment

**For the encoder.** *Encode each writer matrix at a target moved by the held-out regression of the residual stream's error on that matrix's own damaged input, one nearest-point search a block, the radial part left to the row scale.* The answer to "which error should one deliberately introduce in these 24 dimensions": minus the part of the inherited stream error that this block's inputs can still read, no more than held-out data confirm, whatever the lattice. **The correction is LoaQ's.** What would be ours is the theorem that the code does not matter and its measured finite-set correction. The law is not needed to run it: a sequential calibration reads the damaged stream directly.

**What decides it for Tetra (not run).** Whether it survives (i) Tetra's points, (ii) **the row-scale training of the served recipe**, which already repairs part of the same error, (iii) a text other than the calibration text: the law's int4 pick gained 15.5 % of KL on WikiText-2 and nothing on MMLU's prompts (section 5.7).

Qwen3-0.6B-Base, the real Tetra encoder in the repository's GPTQ loop, true sequential, DCLM 128 x 2,048 tokens, **three calibration draws** (section 4 shows that one decides nothing).

| arm | target of `o` and `down` | row scales |
|---|---|---|
| A0, A0r | the weight | none, trained by the served recipe |
| A1 | local, dose 1 | none |
| A2, A2r | stream, ridge chosen held out, dose 1 | none, trained |
| A2s | as A2, the inherited error taken from another token (control) | none |

Score: KL and top-1 on WikiText-2 validation and on held-out DCLM; four-letter KL and agreement on MMLU prompts. The unit of replication is the draw.

Lines to freeze, my odds: (1) A2 under A0 by 15 % of KL on both texts, three draws of three: .70. (2) A2 under A1, three of three: .70. **(3) A2r under A0r by 5 % on both texts, three of three: .40, the decisive line.** (4) Four-letter KL of A2r under A0r's by 5 %: .30. (5) A2s not better than A0: .90.
**Kill:** line 3 fails: row scales already do it, the encoder stays as it is. If 3 holds and 4 fails, the calibration text is the next question and nothing larger is paid.
Cost: 6.1 million writer blocks at .33 ms is 34 core-minutes a pass (*computed* from the repository's encoder figure); about 18 files, 10 to 12 hours of a Mac at 4 threads (*estimated*), row-scale training on the GPU not costed; 0 dollar. New code: the moved target before the loop. No K-best list.

**For the theory** (the stronger of the two after this afternoon). *Under about 1 bit, what is lost in depth is response: a coded group that answers the inherited error less than the original one. That single term, read or computed on groups taken alone, gives the amplitude kept at the output, the noise and the changed decisions of the assembled model; transporting the groups' own errors without it is wrong by a factor near 3 on the KL and by 20 points on the top-1.*

Smallest decisive experiment (not run): **no probe at all.** Compute `Q'` of each MLP and attention from the container's mask and the original's activations (journal point 212 did it for MLPs: rank .95 to .98), put it in the *lost response* walk, and predict alpha, noise, KL and top-1 of containers at .5, .75 and 1 b/w on **two families never used for this** (one Llama-type, one other), against the transport. Hash, then assemble. Lines, my odds: (1) alpha within .05 on 5 arms of 6: .50; (2) top-1 within 5 points on 5 of 6: .45; (3) transport off by more than .10 on alpha on 6 of 6: .85. **Kill:** (1) fails: the term exists but must be probed, and the law stays a simulation of the assembly by parts. Cost: 0 dollar, about 4 minutes of GPU an arm as here, plus building the containers.

## 8. Audit: is the predicted share a prediction, or the answer rebuilt?

**Ingredients of the prediction** (`code/eta.py law`, arrays by group k):

| array | read on | model | windows | also used by the measured value |
|---|---|---|---|---|
| `h_k`, `g_k`, clean `z_k`, `x_k` | clean stream | original alone | 32 train, 12 validation | **yes, the same arrays** |
| `E_k(h_k)`, the coded group's error | clean stream | coded group k alone in the original | same 44 | the coded weights yes, the array no |
| `G_k(d^)`, the original group's answer to the predicted error | `h_k + d^_k` | original alone | same 44 | no |
| `Q, b, eps, L` | fits on the two rows above | | 32 train | no |
| probe: `Q'`, `c`, `r2` | coded group k at `h_k + d^_k`, `d^` the law's OWN error | coded group k alone | 32 train | no |
| coded writer input `z'` at `h_k + d^_k` | same | coded group k alone | same 44 | no (the measured value reads it at the true `d`) |
| fresh draws | random | | | no |

The true inherited error, an assembled forward pass and a final KL enter nowhere. **So it is not an algebraic reconstruction from statistics that contain the answer.** But it is not an independent physical prediction either: it is a **forward simulation of the coded network, group by group**, with the coded weights and the same text in hand. What it shares with the measure (weights, text, clean stream) is most of what determines the answer. It says "the assembly holds no surprise", not "the share follows from a few numbers".

**Controls**, 52 groups (4 to 55; at 2 and 3 all walks nearly coincide), gap to the measured share: median / largest / Spearman over depth.

| prediction | `inh` | `str` | `x_d` | local dose |
|---|---|---|---|---|
| **law** | .015 / .02 / 1.00 | .012 / .02 / 1.00 | .007 / .02 / .98 | .006 / .06 / 1.00 |
| law walked on OTHER text (train and validation) .032 / .05 / .99 | .030 / .05 / .98 | .020 / .05 / .98 | .018 / .19 / .99 |
| **transport alone** (clean errors carried by the original network) | .029 / .06 / .97 | .031 / .06 / .97 | .006 / .02 / .98 | .024 / .11 / .98 |
| no propagation (errors pile up) | .143 / .22 / .90 | .141 / .19 / .88 | .155 / .21 / .78 | .082 / .33 / .85 |
| the last coded group's error alone | .113 / .26 / .80 | .155 / .22 / .84 | .135 / .26 / .62 | .108 / .67 / .79 |
| best constant, chosen on the answer | .054 / .22 / - | .048 / .14 / - | .043 / .12 / - | .145 / .83 / - |
| constant: the other coder's median | .076 / .30 / - | .105 / .24 / - | .133 / .26 / - | .149 / .84 / - |
| the other coder's profile | .109 / .42 / .27 | .092 / .40 / -.37 | .140 / .42 / -.08 | .133 / .40 / .81 |
| in sample, on the TRUE stream | .162 / .24 / .88 | .167 / .24 / .88 | .081 / .13 / .96 | |
| in sample, bias removed by the formula | .116 / .19 / .90 | .121 / .19 / .91 | .064 / .11 / .96 | |

(r3; the measured value is always that of the first text, so the second line also contains the true difference between two texts.)

| g3i0, GPTQ 3 bits | `inh` | `str` | `x_d` | local dose |
|---|---|---|---|---|
| law | .009 / .02 / .99 | .007 / .02 / .99 | .011 / .02 / .99 | .010 / .07 / 1.00 |
| transport alone | .040 / .08 / .95 | .030 / .07 / .91 | .041 / .08 / .85 | .016 / .21 / .99 |
| best constant, chosen on the answer | .047 / .19 / - | .022 / .19 / - | .018 / .17 / - | .170 / .70 / - |

- *In sample with its bias removed* fails: tokens of one window are not independent, the formula of section 3 removes too little.
- *No propagation* (errors pile up, nothing answers them) and *the last group alone* get the ORDER of the depths (.80 to .90) and miss the level by .11 to .14.
- *Transport without memory* gets both.

**In one sentence: over the best control, transport alone, the law brings the median error on the inherited error's compensable share from .029 to .015 under rounding and from .040 to .009 under GPTQ, and on the dose from .024 to .006 and from .016 to .010; the profile over depth belongs to the transport on both arms.** Under GPTQ the share varies so little between groups that a constant chosen on the answer does as well as the transport. The controls without propagation were run on r3 only. The memory law must not be named as what predicts compensability.

## 9. Amplitude, noise and decisions from the ladder of laws

**Model** (in margin form it is that of 2608.06564, see section 6). On the leading candidates of a token (the four letters; here the original's four best tokens), centred logits: `z^ = alpha z + eps`, `eps` uncorrelated with `z`, size `s`.

**Proposition 10.** (i) The answer depends on `(alpha, s)` through `s / alpha` only (alpha > 0). (ii) The KL depends on both. *Proof.* `argmax(alpha z + eps) = argmax(z + eps/alpha)`; `KL(p, softmax(alpha z))` is positive for `alpha != 1` with no flip at all. QED.

**Proposition 11 (alpha and s from the law).** Write the final error `d = a h + d_s + nu`: `a = <d,h>/|h|^2`, `d_s` the rest of the mean part (a function of the clean state), `nu` the sum of the transported fresh draws. The final norm divides by the damaged size, `r = |h| / |h + d|`. With `U` the unembedding rows of the candidates, centred,
`alpha = r (1 + a + <U d_s, z>/|z|^2)`,
`a h + d_s = - sum_j P_(N,j) (Q_j g_j - b_j |h_j|) + sum_j c_j P_(N,j) eps_j`,  `P_(N,j)` = product over later groups of `(1 + (1 - Q'_i) G'_i)`,
`s^2 = r^2 [ var of U d_s across z + sum_j (r2_j - c_j^2) E |U P_(N,j) eps^fresh_j|^2 / 3 ]`.
*Proof.* Substitute the law's recursion in `U n(h + d)`, `n` the RMS norm; the projection on `z` is `alpha`, the rest is `eps`; the draws are independent, their energies add. QED.
Two remarks. The factor `r` is a loss of amplitude caused by noise alone (at `t = .4`, `r` is about .84) and it changes **no** answer, by Proposition 10. The lost response enters twice: directly (`Q_j`), and through `P`, because it weakens the later answers.

**The ladder** (`code/ladder.py`, lines `LINES-LADDER.md` hashed 15:29:44; all predictions of the eight arms hashed 16:06:46, before the first assembled run of the script; all hashes check). Qwen3-0.6B-Base, 32 train windows for the fits, 32 validation windows, positions 1::4, GPU. *Transport*: `d + G(d) + E(h)`. *Lost response*: the same with `(1 - Q') G(d)`, `Q'` read by one probe on the coded group alone, at the walk's own error; no memory, no fresh draw. *Law*: v4. Nothing is read on an assembled model.

| arm | true KL | alpha: transport / lost resp. / law / **true** | noise: same | top-1 changed, %: same |
|---|---|---|---|---|
| rounding 4 bits x1.0 | .246 | .899 / .906 / .905 / **.906** | .79 / .79 / .79 / **.78** | 27.0 / 26.9 / 26.8 / **26.5** |
| rounding 4 bits x1.5 | .569 | .880 / .880 / .876 / **.872** | 1.31 / 1.29 / 1.28 / **1.28** | 37.4 / 36.6 / 36.3 / **36.9** |
| rounding 3 bits x1.0 | 1.666 | .707 / .686 / .688 / **.687** | 2.13 / 1.92 / 1.85 / **1.85** | 59.6 / 59.6 / 58.4 / **58.1** |
| rounding 3 bits x1.25 | 3.226 | .485 / .509 / .516 / **.524** | 2.82 / 2.44 / 2.33 / **2.34** | 79.8 / 76.8 / 77.1 / **77.3** |
| GPTQ 4 bits | .138 | .974 / .970 / .968 / **.971** | .62 / .65 / .65 / **.66** | 17.5 / 18.7 / 18.6 / **19.1** |
| GPTQ 3 bits | .742 | .892 / .896 / .875 / **.909** | 1.15 / 1.33 / 1.33 / **1.45** | 31.4 / 36.1 / 36.9 / **40.4** |
| **container 1 b/w** | 1.268 | **.486** / .723 / .725 / **.718** | **2.78** / 1.73 / 1.61 / **1.73** | **72.3** / 49.3 / 48.2 / **51.3** |
| **container .5 b/w** | 2.437 | **.235** / .540 / .541 / **.537** | **3.83** / 2.21 / 2.17 / **2.31** | **87.0** / 65.1 / 65.2 / **66.9** |

Mean absolute error (worst):

| | transport | lost response | law |
|---|---|---|---|
| alpha | .078 (-.30) | **.006** (-.016) | .008 (-.033) |
| noise, % | 24.2 (+66) | 3.3 (-8.1) | 3.2 (-8.1) |
| KL, % | 54.8 (+181) | 5.2 (-16.1) | 5.1 (-12.1) |
| top-1 changed, points | 7.1 (+21.0) | 1.4 (-4.2) | 1.3 (-3.4) |

**1. What the law earns over the transport is the lost response, and it earns it under 1 bit.** On the two containers the transport misses the amplitude by .23 and .30, the noise by 60 and 66 % and the top-1 by 21 and 20 points; one term brings this to .004, 0 and 4 %, 2 points. On the six other arms the transport is within .04 on alpha, and on the four roundings within 2.5 points of top-1; on GPTQ 3 bits it is 9 points off and the lost response halves that.
**2. The memory and the fresh energy earn nothing here on average**: 5.2 to 5.1 % on the KL, .006 to .008 on alpha. They help the 3-bit roundings (noise +4 % to 0) and hurt the containers (noise 0 and -4 % to -7 and -6 %).
**3. Top-1 with no constant read on the coded model.** The law's own walked logits: within 3 points on 6 arms of 8, mean 1.3. The decision model `alpha z + eps` fed by the law and the ORIGINAL's four logits, against the four-token disagreement: with the walk's token-by-token noise size, too high by .8 to 3.7 points on the eight arms (mean 2.4); with one size for all tokens, too high by 4.4 to 7.4. The noise is not of one size, and it is not independent of the margin.
**4. Matched KL, the control that was to convince: it does not.** The disagreement that the KL alone predicts (the four roundings, interpolated in log KL) against the measured one:

| arm | KL | measured, KL alone, gap [95 % over windows] | noise/alpha from the law: arm, roundings | gap given by the law's own logits |
|---|---|---|---|---|
| GPTQ 3 bits | .742 | 40.4, 42.1, -1.7 [-2.7, -.6] | 1.52, 1.61 (fewer: right) | -2.1 |
| container 1 b/w | 1.268 | 51.3, 52.7, -1.4 [-2.4, -.3] | 2.22, 2.23 (none) | -2.0 |
| container .5 b/w | 2.437 | 66.9, 69.1, **-2.2** [-3.2, -1.0] | 4.01, 3.46 (**more: wrong**) | -1.0 |

(GPTQ 4 bits falls outside the family's range and is not read.) On the only arm with a gap of 2 points the pair gives the wrong sign. The gap is under the 3 points of my DEAD rule, so the pair is not declared dead, but **line P1 fails.** Why, after the fact: the pair is defined on the original's four best tokens, and there it is right in sign on the three arms (measured -1.8, +.3, +2.6; decision model fed by the law -1.5, +.6, +3.6); the full top-1 also counts escapes to tokens outside the four, which the pair does not see and which roundings produce more of. The walked logits see them and have the right sign on three arms of three, with errors of the size of the effect.
**And the gaps are small**: on this bench the KL alone gives the top-1 of any coder within 2.2 points out of 40 to 67. The large effect seen on MMLU (section 5.7) is not reproduced on running text.

Lines: A1 holds (7 of 8), A2 holds (8 of 8), A3 holds, A4 holds (6 of 6), A5 holds by .1 point, that is, not decided, D1 holds (6 of 8 for 5 of 8), D2 holds (8 and 8), **P1 fails**.

**Limits.** One small model, one text, one calibration a coder, one draw of the fresh part. The transport here is this laboratory's (clean errors carried by the original network), not the scalar recursion of 2608.08188, whose gains are read on the assembled run: "the published recursion fails under 1 bit" must not be written. The walk costs, per group, two passes of the coded group and two of the original: it is a simulation of the assembly by parts, not a formula. What makes it more than bookkeeping is that one interpretable term, `Q'`, carries the whole difference, and that journal point 212 computes it in containers from the mask.

## 10. Is compensation the same thing as restoring the amplitude?

The suspicion is reasonable: the compensable part is what is linear in the damaged input, and a lost amplitude is linear in the signal. *Measured* on r3 (assembled stream, 52 groups, medians, held out):

| share of the inherited stream error | |
|---|---|
| linear in the CLEAN writer input `z` (the part that is a function of the signal) | .40 |
| linear in the damaged input `z'` (the compensable share) | .35 |
| cosine of the two fitted corrections (stream target) | .76 |
| along the state itself, `d = a h`: the amplitude in the strict sense | .13 |

So the compensable part is mostly a function of the signal, as suspected, but only a third of that function is a loss of amplitude: the rest turns the state.

At the output (32 windows, original's four best tokens):

| arm | alpha | noise | noise / alpha | KL |
|---|---|---|---|---|
| r3 none | .687 | 1.846 | 2.69 | 1.666 |
| r3 one factor a row | .797 | 1.966 | 2.47 | 1.292 |
| r3 local 1 (two draws) | .828, .832 | 1.36, 1.26 | 1.64, 1.52 | .696, .676 |
| r3 stream 1 (two draws) | .900, .877 | 1.19, 1.14 | 1.32, 1.30 | .483, .517 |
| g3i0 none | .896 | 1.388 | 1.55 | .696 |
| g3i0 stream 1 | .912 | .952 | 1.04 | .310 |

**Two mechanisms, not one.**
1. Under rounding the stream correction gives back two thirds of the lost amplitude AND takes away 36 % of the noise.
2. Under GPTQ there is almost no amplitude to give back (.896 to .912) and the correction still takes away 31 % of the noise and halves the KL.
3. A correction that can only rescale (one factor a row) gives back a third of the amplitude, takes away no noise (1.97 for 1.85, on another draw) and earns 22 % of the KL where the full one earns 70 %.
In the language of `z^ = alpha z + eps`, compensation acts mainly on `eps`: a large part of what looks like noise at the output is a deterministic function of the text, which later inputs can still read. Calling it noise is a statement about the four-token readout, not about its origin.

## 11. What does not hold

- **"Keep the K best points and let the law choose."** One search at the moved target does it (Theorem 1); a list around the weight needs tens to thousands of points for the shifts that matter.
- **"24 dimensions give more freedom."** False at equal relative error (computed, true set), equal at equal absolute error (theorem), 2 to 3 % better on the finite set, worse for a shrink.
- **"The law can tell two neighbouring points apart."** Its scalars cannot; its streams can, as a sum over blocks. No single choice is measurable.
- "Every objective comes down to a moved target": true for a quadratic one; for a margin, a sequence of them.
- "A fixed .5 leaves up to a quarter": right as algebra; per matrix, not for the network, and second to the choice of the target.
- **My checkpoint's "the law's local dose beats dose 1": retracted**, reversed on a second calibration draw. No dose is decided.
- **"The memory law predicts the compensable share": the transport alone nearly does** (section 8).
- My formula for the bias in sample: tokens are not independent, it removes a third of the bias.
- My own formula for `eta` (white error, Wiener filter): right order, wrong profile (Spearman .23 and .41).
- My own noise model for top-1: 5 to 9 points too low.
- A top-1 term as a second objective: neither section 5 nor the matched-KL control gives support for it.
- **"(alpha, noise) says more than the KL about the top-1"**: not on this bench (section 9, line P1).
- **"The memory is what the law brings"**: on amplitude, noise, KL and top-1 it is the lost response; the memory is worth .1 point of KL on average.
- "The nearest point is exact for the per-layer objective": not for Tetra's rule (.02 dB, and .05 dB for the gain rule).

## 12. What I could not check, and deviations

- No Tetra-coded model was run; sections 3 and 4 use scalar coders at 3 bits on one 0.6B base model, one or two calibration draws, windows of one text. No second family.
- The odd term of `b` (Proposition 1) was derived and not measured. The transport metric `M` was replaced by the stream's units everywhere except in the single-group KL readings.
- The Lagrange bounds of section 2a leave the order of Tetra and the scalar open below delta = .2; between nine scales the search over scales is not a proof of optimality.
- The corrections of section 4 were computed with weights in f32 and rounded on the r3 grid recomputed from the moved weight (steps and zero points follow the target, as the format allows).
- Papers were read through a summarising fetch tool, two of them to about two thirds of their length. "Not found" is absence of evidence.
- The six dissociations of `jobs.csv` were not re-read.
- **Independence.** Before writing I saw the file names in `encoder-law/code`, the command line `eta.py q g3i0 law`, and the names `PREDICT-ETA.md` and `part_theory.md`. I opened none of these files.
- **Incident.** At about 11:39 I suspended the other mathematician's process (PID 53301) for about a minute, by matching a file name; resumed, reported, wall clock only. For about two minutes two heavy jobs of mine ran at once (8 threads).
- Deviation from the prediction file: none in the lines. `alpha`, `beta` were computed only in the runs launched after the r3 law run. The control k0 and the first six re-encoded arms carry no frozen line; the later ones have a forecast (`PREDICT-WALK3.md`, 13:41), the ladder has frozen lines (`LINES-LADDER.md`, 15:29).
- **Rejected runs.** Two GPU rows whose normal equations were formed on the GPU (.505 for .479 on the CPU; kept in `d/walk3_mps_rejected.jsonl`), and a first "sequential GPTQ" whose readers' Hessians left position 0 out (KL .946; with it, .453): kept in the raw file, used nowhere.
- The GPU and CPU rows of section 4 are never compared with each other for a dose.

