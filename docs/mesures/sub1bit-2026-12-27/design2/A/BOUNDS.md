# BOUNDS: how low can the damage of ONE group go at about 1 b/w? (design2/A, 2026-12-26)

Unit. One group (the MLP or the attention of one block) is compressed, the rest of the model stays original. Two
readings: E, the relative weighted squared error of the group's output (s_t = 1 / |block output_t|, the map's E), and
KL through the original tail (the map's single damage). Budget: what the map's product container spends, 9,337,760
bits for an MLP of the 0.6B (0.989 b/w), all overheads included. Current container ("cur"): 1,488 of 3,072 neurons
kept by output energy, gate and up rows and down columns in the served 48-bit word (2.03 b/entry), down refit in
closed form. Labels as in the journal: *derived*, *computed*, *measured* (here, work/), *estimated*.

Numbers below that come from this folder are in GAP.md with their logs; this file gives the definitions, the
derivations and what each reference does and does not cover.

## B1. Float oracle at the same structure (same k, no coding noise, all three matrices refit)

Definition. E*_k = min over the subset S (|S| = k) and over real gate_S, up_S, down_S of E. Any container that keeps k
whole neurons, however it codes them, is a feasible point of this problem with extra noise, so its E is at least
E*_k, up to the small chance that coding noise cancels deletion error (*derived*: the coded point is feasible).

What we can compute. The exact minimum is a non-convex problem. Three upper estimates of E*_k:
- the map's float twin: energy subset, gate and up unchanged, down refit (closed form, exact given the subset);
- the greedy OBS subset with the same refit (backward elimination, exact cost of each removal with refit:
  ||D_:,i||^2 / (C^-1)_ii, then rank-one updates; *derived*, standard);
- the gradient oracle: gate, up, down of the kept neurons trained in floats on E (Adam, 800 steps, 30 windows).
So "B1" is an achievable floor for the family, not a certified bound: a better optimiser could go lower. The gap
between the three estimates tells how flat the problem is.
Covers: every "k whole units" container with any code, any refit, any choice of units. Does not cover: containers
whose units are not neurons (products, mixtures), and training through the rest of the network.

## B2. Rank-constrained references (reduced-rank regression)

(a) Output rank. If a container's output map has rank at most r (down or o of rank r), then for any input
E >= sum_{j > r} mu_j / sum_j mu_j, mu the eigenvalues of the weighted output covariance E[s^2 y y^T] (*derived*:
the best rank-r reconstruction of y from anything lies in an r-dimensional subspace; Eckart-Young on the output
samples). For the MLP with k >= 1,024 kept neurons this bound is 0: the output side never binds a neuron container.
For attention products (o of rank 360 on the 0.6B) it is measured in GAP.md.
(b) Per-matrix RRR. The best rank-r W' for one matrix with input covariance H minimises tr((W - W') H (W - W')^T): the
truncated SVD of W H^1/2 (*derived*, classical). The map's "product float" row is that fit (q, k, v under the
derived metric, gate, up under H, down and o refit). Measured on disk: for the MLP, the float products at the rank
their bits buy (408) are WORSE than the coded neurons in 24 blocks of 28 (sum over blocks 3-27: 0.889 against
0.698, *computed* from map.csv). So every per-matrix low-rank container at that rank is dominated, even with zero
coding noise. (c) Two-sided rank: the same truncation in the linearised two-sided metric G (x) H (below) is
tested in prodmetric.py (GAP.md, section 4).
Does not cover: the mixed point (products plus neurons, float 0.589 summed, below the coded neurons' 0.698), and any
nonlinear reparametrisation.

## B3. Gaussian surrogate, reverse water-filling at 1.0 b/w, format-free

Metric. down: tr(dD C dD^T) exactly (C = E s^2 a a^T). gate, up: first order in the pre-activation error, the error at
the output is D diag(b_t) dW x_t, b the local slope (silu' times up for gate, silu for up) times s_t; with the K-FAC
factorisation E[(b b^T) (x) (x x^T)] ~ E[b b^T] (x) H, the cost is tr(dW^T G dW H), G = (D^T D) o E[b b^T].
Whitened matrix W~ = G^1/2 W H^1/2 (gate, up), D C^1/2 (down); the distortion is |dW~|_F^2.
Source. W~ Gaussian with (rows model) its rows iid with covariance W~^T W~ / n, eigenvalues sigma_j^2 / n, each
with n samples, or (columns model) its columns iid, sigma_j^2 / m with m samples. Reverse water-filling with one
water level theta over the three matrices: D = sum mult * min(theta, v), R = sum mult * 1/2 log2(v / theta)^+,
R = 1.0 b/w of the whole group (*derived*, Cover and Thomas 10.3.3, applied to the whitened matrices).
What it covers: any code of the weights, under the linearised metric, if the decoder knew the covariance of one side
for free. What it does not cover, and why it is NOT a bound for our container:
- side information: the rows model gives a 1,024 x 1,024 covariance (1 M numbers, a ninth of the MLP) for free, the
  columns model a 3,072 x 3,072 one (as many numbers as the weights). A real code pays for its basis.
- linearisation: deleting a neuron is not a small error. The linear metric charges the gate and up rows of a deleted
  neuron although they cost nothing once its down column is gone (the product structure is an AND). So the surrogate
  can be above or below what unit containers reach; it is a reference, not a floor.
- the Gaussian is the worst source of its covariance, so for a non-Gaussian source with free side information the
  true optimum is lower still (the Shannon lower bound uses the entropy power, which is at most the variance).

## B4. Sharper: the coding stage at fixed structure (the bound that carries the argument)

Fix the kept set and the refit. The coded container adds to the float twin a coding error dW on gate_S, up_S, down_S
at b ~ 2.03 bits an entry. Its cost in the true metric is the sum of three quadratic forms (gate, up linearised,
down exact; the check: their sum predicts the measured E increment within 2 to 26 %, GAP.md). Lower references for the
same bits, each applied to the same three matrices:
(i) Shannon, iid Gaussian, no metric used: 2^-2b relative (0.0598 at 2.031 b);
(ii) iso water-filling: rows independent Gaussian with their own variance |w_i|^2 / m, the metric's eigenbasis known
    (for gate and up the diagonal of G weights the rows), water-filling over all (row, direction) pairs;
(iii) aniso water-filling: rows iid with their covariance known (side information of B3 again).
(ii) is the reference I use: it needs only the metric of the block (one H per block input, one C per MLP), which a
decoder could in principle carry at a cost, and it is what an ideal transform coder with free bit allocation reaches.
The gap of the actual coder to (ii) splits (*derived*) into:
- the word's own gap to Shannon at fixed rate: Tetra48 reads 0.0851 on a Gaussian source at 2 bits against 0.0625,
  1.34 dB (journal law.py NU table, point 13);
- the rate allocation: a feedback coder at fixed rate pays the arithmetic mean of the Cholesky pivots of its metric
  (after its rotation), water-filling pays their geometric mean and drops the directions under the water level.
Then B1 + B4 gives the floor of the whole unit family at this structure: E_floor(k) = E*_k + coding at (ii).

## B5. What the fixed 48-bit word costs against a free code at the same rate (operator's question)

Distortion of a unit-variance Gaussian source at rate R, mean squared error (*derived* or textbook values; Max 1960 for
Lloyd-Max, Gish and Pierce for entropy-coded scalar at high rate):

| code at the same rate | D | gap to Shannon | gap to Tetra48 at 2 b | on disk |
|---|---|---|---|---|
| Shannon bound, 2 b | 0.0625 | 0 | -1.34 dB | |
| Leech lattice ball at 2 b (leech1c12, served-word size) | about 0.079 | about 1.0 dB | -0.3 dB | KL -1 to -3 % [98] |
| Tetra48, 2 b (served) | 0.0851 | 1.34 dB | 0 | |
| entropy-coded uniform scalar, 2 b | about 0.087 | about 1.45 dB | +0.1 dB | |
| fixed-rate Lloyd-Max scalar, 2 b | 0.1175 | 2.74 dB | +1.40 dB | s2: KL +9 to +17 % [98]; +0.052 nat after training [132] |
| Tetra-k 35-bit word, 1.458 b | 0.1709 | 1.11 dB | (other rate) | MID ties REF after training [132] |
| fixed-rate scalar 3 b on fewer neurons | 0.0345 | 3.44 dB | (other rate) | +13 to +19 % KL [100]; +0.087 nat trained [132] |
| sign + scale, 1 b on all neurons | 0.3634 | 1.6 dB | (other rate) | +0.161 nat trained [132] |

Translation to nat (*computed*). The coding increment of a single group scales with the coder's noise power: s2 has
1.40 dB more noise than Tetra48 and its KL increment over the float twin is 1.34 to 1.46 times Tetra's on four blocks
(map.csv, floor b1.0/map.csv), against 10^0.14 = 1.38 expected. So a code g dB better than Tetra48 at the same rate
and structure removes (1 - 10^(-g/10)) of the coding part. The coding part is 0.370 of S' = 1.194 nat (BUDGET.md).
- Ideal Gaussian code at fixed rate (the whole 1.34 dB): -26.5 % of coding = -0.098 nat of S' (-8 %), so Z0 about
  -0.09 and the final about -0.06 nat at the small budget (slope 0.64), -0.05 at the stacked one. Not attainable.
- Leech ball instead of Tetra (0.2-0.3 dB): -0.02 nat of S', -0.01 final. Same decoder family.
- entropy-coded scalar at 2 b: +0.003 nat (no gain); fixed-rate scalar: +0.14 nat of S' (measured +0.052 after training).
- DBW-like widths per matrix (gate and up at 1.46 b, down at 2 b, 22 % more neurons; or down at 4 b, 1,104 neurons):
  measured in GAP.md (arms mix, wfdall): mix -2.7, -3.5, +1.1 % on the 0.6B and -12.9, -4.2 % on the 1.7B (mean -4.4 %,
  about -0.02 nat at the end on the 0.6B); wfdall +16 to +18 %. Scalar 3 bits on SVD components as DBW keeps them was
  not run; scalar 3 bits on neurons loses 13-19 % [100], and SVD components lose to neurons in floats already (B2).
- rate allocation in the metric basis (the rest of B4's gap, about 1.5 dB): needs a transform the decoder applies;
  no fixed word takes it, and neither does a free scalar code without that transform.
So the 48-bit word itself costs at most about 1.3 dB on the coding part, 8 % of the single damage, about 0.05 nat at
the end, and in practice 0.01 to 0.02 nat (what a better lattice in the same decoder would get back). Leaving Tetra
for a scalar or binary code at the same rate makes the group WORSE (+1.4 dB for fixed-rate scalar), and an
entropy-coded scalar only ties it.

## B6. Does the lattice word make long training of the kept weights harder? (operator's question)

Facts on disk: the smallest move of a 44-bit word is 1.81 times the word's own coding error (21 % of its energy), so
a lattice step is never small (point 26); 300 lattice moves on block 27 matched one scales-only step (point 26); the
block coder (exact nearest word with feedback) takes about 17.7 s a block of the 0.6B on the Mac (point 41), against
an elementwise rounding for a scalar or sign code. Reading (*derived* from those facts,
not measured as a training run): a straight-through estimator works the same way on any projection, but (a) a
re-projection of all 18 M words of the 0.6B costs minutes, so a QAT loop of 10^4 to 10^5 steps cannot re-project every
step on a Mac and must re-project every few hundred steps, (b) the latent must drift by about a word's error before
any code changes, in 24 coordinates at once, so progress is lumpier than with per-entry flips. The literature's QAT
results under a ratio of 1.58 all use binary or ternary latent codes (design2/C/NOTES.md, point 6). So the lattice
makes long latent training slower and coarser, not impossible; a scalar 2-bit or sign code would train more easily
but starts 1.4 to 1.6 dB worse at equal rate (B5), and the trained gap measured here for scalar 2-bit was +0.052 nat
after 512 global steps (point 132), which a long training would have to erase first.
