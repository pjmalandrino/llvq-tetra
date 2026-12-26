# What is under kappa = Z0 / (S - A0)? (seventh theory agent, 2026-12-26)
Labels: measured / computed / derived / fitted. Local, one coder seed, validation split only.

## 0. Verdict
1. MECHANISM FOUND, on two models and both containers: kappa is a product of four large effects that nearly cancel (section 7). The compressed network answers its own errors with a lower gain (factor .45 to .75) than the
   original network, which offsets super-additivity (1.3 to 1.8) and the coherence of the errors (1.2 to 1.8). The container constant is made afterwards, by the closed-form refit, not by the assembly.
2. NOT DERIVED: 0.94 and 0.80. No cheap reading of kappa came out, and no blind prediction of Z0 is offered. The one additive rule read on Q06 failed blind on Pleias.
3. The brief's reading (saturation lowers, coherence raises) is wrong as posed: random signs are super-additive (1.7 to 2.7 times S'), the true assembly is below them all.
4. No unit (KL either way, Bhattacharyya, Hellinger, angle) adds.

## 1. Exact statements (derived)
Setting. Groups i = 1..G, W(t) = W_fp + sum_i t_i delta_i, F(t) = E KL(p || p_t). F(0) = 0, grad F(0) = 0, s_i = F(e_i), S = sum s_i.
T1 (growth polynomial, exact, no small-error assumption). For subsets A let m(B) be the Moebius coefficients: F(1_A) = sum_{B in A} m(B).
   Keep each group independently with probability p. Then phi(p) = E F = sum_k p^k M_k, M_k = sum_{|B|=k} m(B), M_1 = S. So
   phi'(0) = S, phi(1) = joint, and joint / S = 1 + (M_2 + M_3 + ...) / S. The slope at 0 of phi(p) / (p S) is M_2 / S, the sum of all pair terms.
   Proof: E of the indicator that B is kept = p^|B|. []
T2 (signs). With eps uniform on {-1,1}^G: E F(eps) - mean over i of the even parts = the terms of F even in every t_i and involving at least two groups;
   at order 2 there are none, so sat = E F(eps) - sum_i [s_i(+) + s_i(-)] / 2 starts at order 4: (1/4) sum_{i<j} F_iijj + ...
   The variance of F(eps) at order 2 is sum_{i<j} F_ij^2 : it measures the random size of the pair terms, the true joint's distance to the mean is their SUM. []
T3 (no reading from the singles). At order 2 the true joint is one corner of the cube; two containers with the same s_i can have any coh between
   -(S) and (G-1) S (Cauchy-Schwarz with equal s_i). So kappa is not a function of the per-group losses: a second statistic is necessary. []

## 2. The raw assembly (map splices, no refit on the compressed stream), Qwen3-0.6B, 1.0 b/w. Measured: meas_Q06_*.log, path_Q06_*.log
Output-frame errors (DEVIATION-1: a flip of the WEIGHT error is meaningless, the attention coder changes basis; 610 nats for nothing). A0 left original. 8 validation windows of 1,024; KL in nats.
| | neurons | products |
|---|---|---|
| S'(+), S'(-), mean | 1.075, .943, 1.009 | 1.677, 1.404, 1.540 |
| sign-randomized joint, mean (se), sd of a draw, min, max | 1.812 (.041), .329, 1.304, 2.867 (32 draws) | 4.016 (.225), 1.191, 2.690, 8.093 (24 draws) |
| true joint F(+1) | 1.185 | 1.930 |
| mirror joint F(-1) | 3.815 | 5.450 |
| F(+1) / S'(+) | 1.102 | 1.151 |
| sign mean / mean single | 1.80 | 2.61 |
| subsets p = 1/8, 1/4, 1/2, 3/4: KL / partial sum | 1.07, 1.03, 1.04, 1.08 | 1.03, 1.11, 1.01, 1.06 |
Exact split F(+1) = singles + saturation + even coherence + odd coherence, with singles = mean of (+,-), sat = sign mean - singles, even = [F(+)+F(-)]/2 - sign mean, odd = [F(+)-F(-)]/2:
   neurons  1.185 = 1.009 + .803 + .688 - 1.315        products 1.930 = 1.540 + 2.475 - .326 - 1.760
- Saturation goes the WRONG way: with random signs damage is super-additive (1.8, 2.6 times the sum). The true assembly lies below EVERY random-sign draw, on both containers.
- One group alone cannot tell +e from -e (ratio .88, .84). The assembly can, by a factor 3.2 and 2.8. The protection is a joint, odd effect.
- Near additivity (1.0 to 1.15 at every subset size) is a cancellation of terms each as large as the sum, not an absence of interaction.

## 3. What carries the protection. Measured: contr_*.log, resp_*.log (Q06)
Not the volume: writing e = -alpha g + r, alpha the least-squares shrink (alpha follows the map's E, Spearman .97), alpha alone costs .13, r alone .92, r mirrored 5.59. SHRINK refuted.
Identity R (exact, telescoping). h intact stream, d inherited error, e_i = g_hat_i - g_i:   d_{i+1} = d_i + [g_hat_i(h_i + d_i) - g_hat_i(h_i)] + e_i(h_i).
   The assembled error is the SAME sources e_i(h_i) as in the map, transported by the COMPRESSED network. The map transports each one by the ORIGINAL network. []
   So kappa_raw = [how the compressed network's gain differs from the original's] x [how the sources add up]. The two are read apart by F(eps, eta): g(h+d) + eps e(h) + eta [e(h+d) - e(h)].
| Q06, nats | neurons | products |
|---|---|---|
| mean single sum (+,-) | 1.009 | 1.540 |
| RANDOM source signs, compressed network (eta 1), mean (se), sd | **.963** (.029), .083 | **1.531** (.069), .196 |
| random source signs, original network (eta 0) | 1.305 (.045), .126 | 2.035 (.061), .172 |
| random source signs, mirrored response (eta -1) | 8.29 (.21) | see resp_Q06_product.log |
| true sources: eta 1 (the true joint), eta 0, eta -1 | 1.169, 3.658, 11.88 | 1.930, 6.289, 14.79 |
| reversed sources: eta 1, eta 0 | .630, .621 | .846, .820 |
Reading. (i) With random signs the sources add up to the map's sum, .955 and .994 of it, IF the compressed network carries them. (ii) The same sources in the original network cost 3.1 and 3.3 times the
true joint. (iii) What is left over 1 in kappa_raw is the coherence of the sources: +.21 nat (neurons), +.40 (products).
Gain at small amplitude (gain_*.log): the same random sources at 1/8 of their size cost .69 (neurons) and .76 (products) in the compressed network of what they cost in the original one;
at 1/2, .67 and .70. So the lower gain is a linear property of the compressed network, already there for infinitesimal errors. At full size random sources are super-additive in the original
network (1.29, 1.32 times the sum), and the lower gain cancels that excess: .955, .994. Two numbers measured apart whose product is 1; the equality itself is measured, not derived.

## 4. Where the container constant is made (measured: singles_*.log, ln_*.log, seq*.log; one closed-form refit of `down`, block after block, on the compressed stream)
The refit reproduces the recipe: excess loss 1.054 and 1.526 nat for Z0 1.105 and 1.520.
| Q06, KL in nats | neurons | products |
|---|---|---|
| S' (these windows; the map's train windows give 1.195 and 1.878) | 1.066 | 1.677 |
| raw joint, A0 original / A0 compressed | 1.169 / 1.585 | 1.930 / 2.285 |
| after the refit, A0 original / A0 compressed | 1.136 / 1.169 | 1.591 / 1.631 |
| kappa raw, A0 original | 1.097 | 1.151 |
| kappa after the refit, A0 compressed | 1.097 | .972 |
| block-error energy returned by the refit | 6 % | 6 % |
| raw joint = L + N (lambda), A0 original | .389 + .754 (.362) | .940 + .930 (.526) |
| after the refit | .241 + .880 (.292) | .374 + 1.194 (.356) |
- A0: compressed it adds .42 and .36 nat to the raw joint, .03 and .04 after the refit. This is why the rule subtracts A0.
- The raw assembly does not separate the containers. The refit does: it returns 3 % of one and 18 % of the other, at equal energy returned. What it returns is L, and it adds N.
- A refit of the top 1,488 columns of the product's `down` returns 10 % instead of 18 %: the number of columns accounts for about half (K1 inconclusive by its own bands, 9 and 13).

## 5. The error dial (measured: dial_Q06_*.log, .npy; output frame, A0 original, 8 windows of 1,024, positions 1::8 so 1,024 positions; Z and kappa move by up to 6 % with the position sample)
| | t | S | A0 | Z | kappa | lambda | lambda/S | L | N | KL(q,p) | mean -lnBC | -ln mean BC | 1-BC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| neurons | .125 | .0162 | .0015 | .0221 | 1.360 | .009 | .55 | .000 | .022 | 1.37 | 1.37 | 1.35 | 1.35 |
| | .25 | .0654 | .0063 | .0836 | 1.279 | .034 | .51 | .003 | .081 | 1.39 | 1.31 | 1.28 | 1.26 |
| | .5 | .2652 | .0323 | .3202 | 1.208 | .115 | .43 | .034 | .286 | 1.39 | 1.30 | 1.17 | 1.12 |
| | .75 | .6092 | .1057 | .6636 | 1.089 | .225 | .37 | .138 | .525 | 1.27 | 1.19 | 1.03 | .96 |
| | 1 | 1.1080 | .2383 | 1.1429 | 1.032 | .362 | .33 | .389 | .754 | 1.18 | 1.14 | .97 | .86 |
| products | .125 | .0245 | .0015 | .0367 | 1.495 | .012 | .49 | .000 | .036 | 1.50 | 1.49 | 1.47 | 1.46 |
| | .25 | .0990 | .0063 | .1432 | 1.446 | .048 | .48 | .006 | .138 | 1.63 | 1.51 | 1.42 | 1.40 |
| | .5 | .4057 | .0323 | .5224 | 1.288 | .164 | .40 | .071 | .451 | 1.46 | 1.40 | 1.18 | 1.11 |
| | .75 | .9458 | .1057 | 1.0602 | 1.121 | .330 | .35 | .317 | .744 | 1.27 | 1.24 | 1.03 | .92 |
| | 1 | 1.7343 | .2383 | 1.8694 | 1.078 | .526 | .30 | .940 | .930 | 1.14 | 1.19 | .98 | .81 |
The last four columns are joint over sum of singles in that unit. No unit adds along the dial: every one crosses 1 or stays above it.
- kappa is not a constant and not near 1 by law: it starts at 1.36 and 1.50 (coherence of the sources, second order) and falls through 1 near our damage size.
- The containers differ at the perturbative end by 10 % and come closer as damage grows (4 % at t = 1). At equal S products stay 7 to 11 % above. The order is the reverse of the recipe's.
- lambda / S lies on one decreasing curve of S for both containers (exploratory, seen after the fact): .55 .51 .49 .48 .43 .40 .37 .35 .33 .30 for S from .016 to 1.73. The N part does not collapse.
- S is quadratic to 2 % up to t = 1/2 on neurons, 3.5 % on products; at t = 1 it is 7 % and 11 % above the parabola.

## 6. Pleias-350m, blind on the raw assembly (measured: resp_PLE_*, meas_PLE_*, singles_PLE_*, ln_PLE_*)
| KL in nats, A0 original (.002 here) | neurons | products |
|---|---|---|
| S'(+), S'(-), mean | 1.175, 1.017, 1.096 | 1.879, 1.433, 1.656 |
| true joint; kappa raw | 1.643; 1.398 | 2.438; 1.297 |
| whole-error random signs, mean (se), sd, min, max (24 draws) | 2.509 (.057), .460, 1.753, 3.660 | 5.130 (.320), 1.494, 3.482, 10.45 |
| mirror joint F(-1) | 10.69 | 11.23 |
| subsets 1/8, 1/4, 1/2, 3/4: KL / partial sum | 1.06, 1.17, 1.30, 1.34 | 1.07, 1.10, 1.24, 1.34 |
| random SOURCES: compressed network; original network | .983 (.085); 1.911 (.213) | 1.342 (.108); 2.989 (.344) |
| true sources in the original network | 5.800 | 8.681 |
| after the refit, A0 compressed: KL; excess loss; kappa (KL) | 1.432; 1.354; 1.219 | 1.846; 1.787; .982 |
| raw L + N (lambda) | .795 + .823 (.475) | 1.347 + 1.069 (.587) |
| after the refit | .437 + 1.024 (.370) | .557 + 1.275 (.410) |
| products, half the columns free | | KL 2.014 = .713 + 1.301 (.454) |
The recipe's own Z0 on this model is lower than my refit's by 15 % (neurons) and 13 % (products): dose, metric and 64 windows are missing here. On Q06 the two agree within 5 %. Not explained.

## 7. What happens underneath kappa
kappa = Z0 / (S - A0) is a chain of four factors, each measured apart, none of which is constant:
| | Q06 neurons | Q06 products | PLE neurons | PLE products |
|---|---|---|---|---|
| a. random sources in the original network / mean single sum (super-additivity of plain error) | 1.29 | 1.32 | 1.74 | 1.80 |
| b. same sources, compressed / original network (its lower gain) | .74 | .75 | .51 | .45 |
| c. true sources / random sources, compressed network (coherence) | 1.21 | 1.26 | 1.67 | 1.82 |
| (mean single sum / S') | .95 | .92 | .93 | .88 |
| kappa raw = product | 1.10 | 1.15 | 1.40 | 1.30 |
| d. refit, A0 included, over raw joint with A0 original | 1.00 | .845 | .87 | .76 |
| kappa after my refit (KL, these windows) | 1.10 | .97 | 1.22 | .98 |
| journal's kappa (excess loss, map windows) | .925 | .809 | 1.005 | .790 |
Statement 1 (identity R, exact). The assembly carries the map's own sources through the COMPRESSED network, the map carries them through the original one.
Statement 2 (measured, 4 pairs of 4). The compressed network has a lower gain: the same sources in the original network cost 3.1 to 3.6 times the true joint, and the true joint is below every one of the 104
   assemblies whose errors keep their size and take a random sign. (32 + 24 + 24 + 24 draws.) A sign draw also
   mirrors the group's response, which raises the gain; that, not the direction of the sources, is what makes it worse: with the compressed response kept, random sources cost LESS than the true ones (factor c).
Statement 3 (measured, 4 of 4). A single group cannot show it: +e and -e cost the same within 12 to 24 %, their assemblies differ by 2.8 to 6.5 times.
Statement 4 (measured, 4 of 4). The closed-form refit lowers L, the move towards the unigram, and raises N. The products' kappa is low because their refit has more to return (L raw 1.7 to 2.4 times the
   neurons') and more free columns to return it with: share of lambda kept .81, .78 on neurons, .68, .70 on products, .76, .77 on products with half the columns free (61 % and 96 % of the container gap closed; second blind).
   Why a linear refit reaches L and not N: L is a common rescaling of the context part of the final state, a linear function of the stream; N is by definition what that map leaves. (argument, not a proof
   that the refit must find it; the output-side map alone returns little, theory5.)
Consequence. 0.94 and 0.80 are not constants of nature: along the error dial kappa goes from 1.36 / 1.50 at zero damage down through 1 at ours. They are values of a product of four factors near one working point.

## 8. Can kappa be read cheaply? NO, with what is here
- No frozen formula for Z0 on a held-out pair is offered: none of a, b, c, d is obtained without running all splices together. The transfer from Q06 to Pleias failed on level where it was tried
  (G1 on one container and by a hair on the other, G3, G5, K4, K5).
- theory7b proves the reason (T1, T6, T7). My numbers for it: same per-group errors up to sign, joints from 1.30 to 2.87 (Q06 neurons), 2.69 to 8.09 (Q06 products), 1.75 to 3.66 and 3.48 to 10.4 (PLE).
- Cheapest reading: the raw assembly is one forward pass (seconds), the refit alone about 4 min a model on this GPU, no gradient step: it gave Z0 within 5 % on Q06 and 15 to 18 % high on Pleias.
"Will this quantization be good?" From one-group measurements: the ranking of containers yes (journal), the level no. The level needs the compressed network itself, because what
decides it is how that network answers its own errors. Two things to look at first: the gain of the compressed network (factor b) and its lambda before the refit (what a refit can give back).

## 9. Frozen lines
| line | asked | measured | verdict |
|---|---|---|---|
| H1 | flipped singles .80 to 1.20 | .877, .837 (Q06) | HELD |
| H2 | sign mean / S' = kappa (.94, .80) | 1.69, 2.39 | REFUTED |
| H3 | raw assembly, products lower by 8 to 25 % | higher by 4 % | REFUTED |
| H4 | coherence positive | -.63, -2.09 nat | REFUTED |
| H5 | mean -ln BC adds with random signs, 5 % | 2.11, 3.06 | REFUTED |
| P1 | slope at 1/4 gives F(-1)/F(1) within 1.25 | 1.93 for 3.27 | REFUTED |
| P2 | contraction law gives products F(1) within 15 % from t = +-1/4 | 1.831 for 1.930 | HELD |
| P3 | products: sign mean over 1.3, F(+1) under it, mirror over 1.8 | 2.61, yes, 2.82 | HELD |
| P4 | T of products over T of neurons | .256 against .328 (at 1/4) | REFUTED |
| R1 | the recipe's ridge lowers products' singles by 8 % | 0.0 % | REFUTED |
| R2 | refit joint / S' equal within 6 % | 1.098, .972 | REFUTED |
| R3 | refit gives the container ratio 1.376 within 8 % | 1.447 | HELD (5.2 %) |
| C1, C2 | the volume alone carries the protection | 2.77; .84 (Q06 neurons) | REFUTED (products not run) |
| C3 | alpha follows E: rank over .9, ratio .8 to 1.2 | .97, .88 | HELD (neurons) |
| X1 | source mirror / true under 1.6, eta 1 | .54, .44 | HELD to the letter; the sign does matter, by 2 |
| X2 | random sources in the compressed network fall 2/3 of the way | below the true joint | HELD |
| X3 | true sources in the original network over 1.8 | 3.13, 3.26 | HELD |
| D1 | kappa(1/8) over 1.20, containers within 12 % | 1.360, 1.495 (10 %) | HELD |
| D2 | kappa falls by .10 or more | .33, .42 | HELD |
| D3 | no collapse on S at 5 % | 11, 11, 7 % apart | HELD (no collapse) |
| D4 | S/t^2 within 10 % up to 1/2 | 2 % | HELD |
| D5 | neurons / products under 1.05 at every t | .91 .88 .94 .97 .96 | HELD |
| K1 | capacity: return under 9 %, refuted over 13 % | 10.1 % | UNDECIDED |
| K2 | L ratio over 1.8, return 75 % L | 2.42; over 100 % | HELD |
| K7 | lambda/S constant 20 % from t = 1/2 to 1 | .43 to .33, .40 to .30 | REFUTED |
| G1 (blind) | random sources add, .90 to 1.10 | .897, .810 | REFUTED |
| G2 (blind) | true sources in the original network over 2 | 3.53, 3.56 | HELD |
| G3 (blind) | raw kappa 1.00 to 1.25, containers within 10 % | 1.40, 1.30 (7.5 %) | REFUTED (first half) |
| G4 (blind) | sign mean over the true joint | 1.53, 2.10 times | HELD |
| G5 (blind) | -ln mean BC adds within 5 % | 1.294, 1.118 | REFUTED |
| K3 (blind) | refit ratio 1.35 within 10 %, return larger on products by 6 points | 1.320; 10.6 against 24.3 % | HELD |
| K4 (blind) | L ratio = S ratio squared, 20 % | 1.69 for 2.56 | REFUTED |
| K5 (blind) | lambda/S equal within 15 % | .404, .312 | REFUTED |
| K6 (blind) | the refit lowers L, does not lower N | yes, yes | HELD |
| K8 (blind) | half the columns: lambda kept over .738 | .775 | HELD |

## 10. Limits
One seed of the coder, 8 validation windows of 1,024, two models, one rate. Position sampling moves a joint by up to 6 % (1::4 against 1::8). Random-source means on Pleias have standard errors of 8 to 11 %, so
G1 on neurons (.897, se .077) cannot be told from .90 nor from 1; on products (.81, se .065) additivity fails by three standard errors. S on these windows is 11 % under the map's on Q06, 3 % over (neurons) and 4 % under (products) on Pleias, so my kappa and
the journal's are compared by their ratio, not by level. The refit is a plain version of the recipe's. Clock times written inside PREDICT-2 to PREDICT-7 were typed by hand and run ahead of the
file dates by up to 20 minutes; the file dates are the record. Hashes: PREDICT.sha256. The first run (void/) flipped weight errors and is discarded, see DEVIATION-1.
The dial used 8 windows of 1,024 and the output frame, not 20 windows and weight interpolation.

## 11. Files
lib7.py, build.py, seq.py, seq2.py, seq3.py (refit: own ridge, sequential, half the columns), meas.py, path.py, contr.py, resp.py, gain.py, singles.py, ln.py, dial.py, table0.py; logs of the same names; w/ the splices.
