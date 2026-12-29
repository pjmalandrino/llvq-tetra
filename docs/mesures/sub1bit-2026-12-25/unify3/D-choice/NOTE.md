# D-choice: the theory of the choice (unify3, lead D, 2026-12-28). Lines 2 to 15 are the summary
1. RESULT, the step (IDENTITY, exact; the split is the second reader's and is the three-point identity of a Bregman divergence, KNOWN): for a legal change c of the anchor, dL = l + C + R, and the slope is a scalar product in the Fisher metric of the anchor's outputs, l = -<e, v>, e = p/q - 1 the anchor's error, |e|^2 = E chi2(p||q), v the tangent logits of c, |v|^2 = E Var_q(v) = 2C at second order. Hence ONE number decides: the step ratio t* = -l/(2C) = cos(e, v) |e|/|v|; the change gains iff t* > 1/2, and gains C (2 t* - 1) (APPROXIMATION, second order; OURS as a reading; the model is Newton's step, KNOWN).
2. RESULT, checked post hoc on the second reader's audit.csv (*computed*): t* > 1/2 gives the measured sign on 30 and 31 of 32 swaps on V5 and 32 of 32 on V6, corr(gain, C(2t* - 1)) = .997 to .999; V6 fails (12 of 32) with the SAME alignment as V5 (cos .09 against .12) because its moves are twice as coarse, sqrt(C/L_A) = .20 against .11: t* = .43 against 1.06. Read on the selection lot, t* separates the swaps that gain on new examples at AUC .94 and .91; the slope alone at .61 and .53.
3. RESULT, the noise is in the slope only (OBSERVATION, his file, 4 x 32 swaps): the slope read on the selection lot keeps .69 (V6) and .77 to .83 (V5) of itself on new examples, the cost keeps .88 to .95 (corr .94 to .96). So the choice needs a relative precision 1 - 1/(2t*) on the slope: .64 on V5 (noise .16: safe), .22 on V6 (noise .24: a coin).
4. THEOREM (selection; KNOWN: the breeder's equation): choosing the top of m candidates by a score of correlation rho with the true gain yields mu + rho sigma e(m), e(m) the mean largest of m normal draws. COROLLARY (break-even, OURS as a use): at equal compute a predictor that screens m_P candidates beats a direct measure that screens m_D iff rho_P/rho_D > e(m_D)/e(m_P), about sqrt(ln m_D/ln m_P); if a candidate costs the predictor as much as a measurement (c >= 1) it never wins. Sealed and HELD on his V5 (P2): the formula gives the realised gain of his seven methods within 10 to 27 % (rank .89), and 48 noise-free direct measures reach .96 of the gradient's pick among 1,024.
5. PROPOSITION (level, asked by main; proof in 5.2): if the joint is an increasing function of the plain sum on the candidate set, NO law of the level changes the choice. Write ln joint = u + k, u = ln(plain sum), k the interaction factor. A law with differential error s_eta (its error on k ACROSS candidates; a common bias cancels) beats the sum iff s_eta < s_k sqrt(1 - r^2) s_T/(s_u + r s_k); what it can win is (1 - rho_sum) s_T e(m), SECOND order in s_k/s_u when the sums are spread, FIRST order (s_k e(m)) when the sums are equalised. *Computed*: 4B's seven sets s_u = .062, s_k = .018 observed, .016 after the window noise (.0086), F's differential error .011, v4's .016: something to win, about half a per cent of KL, at 2.7 times the cost of measuring. Ladder, 14 arms: the sum's factor is the SAME for containers (1.18) and 4-bit grids (1.19); the class effect of 2.9 belongs to K0, not to the sum; the one pair of 23 that the sum inverts and the laws order right is sequential GPTQ 3 bits against a coarse 4-bit rounding on the 0.6B (factors apart by .21 in log, sums by .15). Tomorrow's class test must equalise the plain sums and needs classes whose joints then differ by 12 % or more.
6. RESULT, several changes at once (IDENTITY at second order, KNOWN as the Fisher Gram; the two regimes are OURS): gain(S) = L_A - |e - sum v_i|^2/2. Restoration moves (each removes its own error source) are additive: knapsack. Compensation moves (each adds a perturbation that happens to oppose the total error) all draw on the same e: positive Fisher covariances, the diagonal forecast overstates. Sealed and HELD on his V3 (P4): realised over forecast on the same lot falls from .93 at 8 moves to .71 at 64 on 16 seeds of 16.
7. RESULT, reliability (APPROXIMATION, one parameter): the share of a selected gain that survives on new examples is lambda(n) = n/(n + n_0). From his four published medians (post hoc): gradient + Fisher n_0 = 378 examples, read .40 at 256, predicted .84 at 2,048, read .84; stream target n_0 = 178, predicted .92, read .90. The stream target wins at small lots because its n_0 is smaller, not because its direction is better.
8. RESULT, sample size (APPROXIMATION, checked on 21 pairs of 4B sets, *computed*, not blind): the per-position sd of a paired KL difference is .51 to .88 (median .71) times 2 sqrt(L_A C); positions inside a window count as independent (design effect .8). One median int4 switch on the 4B needs about 300 windows for z = 2.5, the largest 4; eight windows pick the best of the seven sets 95 times of 100, so "a direct measure costs 1" is four times too kind to the laws.
9. MY SEALED RULE AT SHRINKAGE 1/2: SAFE AND USELESS. P1b held (mean gain non-negative on V6) only by abstaining on 31 swaps of 32; P1a, P1d, P1f FAIL; P3b KILLED (17 % of the direct rule's gain on big changes). Declared secondary, shrinkage 3/4: 13 acted, 9 gain, mean -0.115 thousandth of a nat for an oracle abstention of -0.259 and a forced choice of +0.519. The shrinkage has to be ESTIMATED (split halves), not set; the rule I would now freeze is in 3.6.
10. THE THREE FAILED USES, one reading (*computed* from journal numbers): each sat on a flat part of the landscape at the noise floor. 4B: the best linear pick, the sum's and the law's are within 5.5 % in the sum's own currency. Dose: stream target .327 to .334 of the uncorrected KL between strengths .75 and 1, 256 calibration draws needed to separate them. List: a quadratic objective has a moved target; a legal point gains iff it lies in the Fisher ball through the anchor centred at the Newton point, and that ball shrinks with the reliability of the slope.
11. FOR THE COMPASS: f(targets, existing, KL, top-1) = optimum has a computable local form at the existing model: slopes from one backward pass, costs and cross costs from K sampled-class backward passes, about ten pass-equivalents for ALL candidates, then a held-out verification of at most four. The propagation law is not an input of that form (the assembled anchor gives its slopes exactly); it is an input of the DUAL problem (bytes at a target KL), where the level matters, and of choices between objects whose interaction factors differ.
12. FOR THE CRITERION: today's "no" becomes "yes for the real gradient at the anchor with the step ratio and an estimated shrinkage" on synthetic nets only (V5: one gradient = 60 to 80 exact direct measures), UNTESTED on a language model; it stays "no" for the propagation law on choices inside one object, with a stated condition (line 5) under which it could turn. Cost: 10 passes for the local model, 4 for the verification.
13. PREDICTIONS: sealed before any row of his CSV files (0b08bdf4, 22:07:31; addendum 1 cffe2995, 22:20:18; addendum 2, F0, after the 4B check). P2a, P2b, P2c, P4a, P4b, P4c, P1b, P1c, P1e, P1g, P3a, P3c HOLD; P1a, P1d, P1f FAIL; P3b KILLED. Needing a run: F0 (the noise law on the 0.6B, kill outside .35 to 1.2), F1 (rule R: at most 25 % harmful among acted), F2 (bundle size from the Fisher Gram within a factor 2), F3 (the best strength rises with the calibration size as a reliability, odds .40).
14. FIRST EXPERIMENT (section 8, about one hour of Mac GPU, no download): on the 0.6B with a container's MLP masks applied as pure deletions, three depths, 256 sampled swaps a site and bundles of them; step 0 (15 minutes, one forward and six backward passes) reads lambda, t*, cos and C/L_A and says BEFORE any candidate is assembled whether a single swap is resolvable; then rule R against the forced top slope, the stream target, the plain sum, the clean map, and a direct measure of twelve bundles, regret at equal passes.
15. NOT OURS: the identity, Newton's step and the trust region, the Fisher metric and its sampled estimate, the breeder's equation, the winner's curse and its shrinkage (Tweedie, James-Stein), sample splitting, self-concordance of the log-partition (Bach 2010), the moved target (both encoder notes), integer quadratic programmes for mixed precision. OURS: the step ratio as the product of an alignment and a granularity with its reading of V5 against V6; the ball that shrinks with the slope's reliability; restoration against compensation; the level proposition; the noise law's check; the break-even's evaluation.

Labels as in COMMON.md. Numbers: *measured* (a run of the lab or of the second reader, source given), *computed* (by
me from files on disk, script in `checks/`), *estimated*. Scripts and raw outputs: `checks/p1.py` to `p4.py`,
`p1b.py`, `b4.py`, `b4pos.py`, `level.py`, `mc.py`, `mc2.py`, `mc3.py`, `ineq.py`, each with its `.out`.
No model was loaded, no GPU used, the lock `CPU-MODEL` was not taken, the test split was not read, his code was not
run, nothing was written outside this directory. All scripts: nice 10, seconds each.

## 0. What was read

`unify3/COMMON.md`; `unify2/SYNTHESIS.md` (first 20 lines, parts A, D, F, G, H) and `DOSSIER.md` in full; the second
reader's report in full and his `README.md`, `PLAN5.md`, `PLAN6.md`, `PLAN3.md`, `audit.py`, `fifth.py`, `third.py`,
`score_all` in `study.py`; journal points 222, 223, 228 to 231, 236, 239, 240, 252; `encoder-law/NOTE.md` section 3;
`tetra4b/full/` (table, reading, log, arrays), `tetra4b/LINES.md`; `theory10/ladder/table.csv`. Not read: the four
notes M1, M2, M3, CRIT beyond what the synthesis quotes; the prior-art files (I name classical objects from
memory and say so); the other leads' directories.

## 1. The decision problem

**Objects.** M the reference with output law p_x at unit x (a scored position with its context); A the anchor
(existing compressed state) with q_x; a set of legal changes c of equal byte cost, c = 0 the identity; q_x^c the
output after c. Target distribution D over units. L(c) = E_D KL(p || q^c), A1(c) = P_D(argmax q^c = argmax p).
Gain g_c = L(A) - L(c), g_0 = 0. Admissible: A1(c) >= A1(A) - eps. The compass at fixed bytes is
c* = argmax over admissible c of g_c, and its dual is "fewest bytes with L <= a target and A1 >= a floor".

**What a rule sees.** A direct measure on n units: ghat_c = g_c + eps_c, Var eps_c = s_c^2/n, cost 1 a candidate for
n = n_0. A predictor: a score with a level error (a common offset or factor), a ranking quality rho (its
correlation with g across the candidates), a fixed cost c_0 and a cost c a candidate. A rule returns one change or
the identity. Its value is V = E g(chosen); its regret is the best admissible gain minus V; its harm is
P(g(chosen) < 0 and chosen != 0).

**The four things that are not the same** (the second reader's lesson, made exact below): the level (L of a
candidate), a difference (g between candidates), the first derivative (slope along a move at the anchor), the
second derivative (cost of the move, and cross costs between moves). A choice at fixed bytes inside one object
never needs the level.

## 2. Regret of a choice: selection, the winner's curse, the break-even

**T1. THEOREM (selection formula). KNOWN UNDER ANOTHER NAME**: the breeder's equation, selection differential
(Lush; Cochran 1951 for two stages; from memory). Hypotheses: across candidates (g_c, s_c) are exchangeable and
jointly Gaussian with correlation rho; g has mean mu and sd sigma. Then the candidate of largest score among m has
`E g = mu + rho sigma e(m)`, and the regret against the best of the same m is `(1 - rho) sigma e(m)`.
Proof: g = mu + rho sigma z + sqrt(1 - rho^2) sigma w, z the standardised score and w independent of every score;
the selected z has mean e(m) and the selected w mean 0. e(32) = 2.07, e(48) = 2.23, e(576) = 3.08, e(1,024) = 3.25;
e(m) is about sqrt(2 ln m). Monte Carlo: `mc.out` part A (1.865 for 1.863, 2.450 for 2.436).
A LEVEL ERROR (any increasing map of the score) does not enter. The ranking quality enters linearly, the number
of candidates through sqrt(ln m) only.

**T2. THEOREM (winner's curse and its correction). KNOWN UNDER ANOTHER NAME**: regression to the mean, Tweedie's
formula, James-Stein shrinkage; "a posterior mean is not biased by selection" (Dawid 1994, from memory).
A direct measure is a predictor of quality rho_D(n) = (1 + s^2/(n sigma^2))^(-1/2); write lambda = rho_D^2, the
reliability. Selecting the top of m on ghat: the observed gain of the winner is mu + sigma e(m)/rho_D, its true gain
mu + rho_D sigma e(m); the ratio of the two excesses over mu is lambda. Given ghat, g is Gaussian with mean
mu + lambda (ghat - mu) and variance (1 - lambda) sigma^2, whatever the selection; so
`P(harm | acted) = Phi(-(mu + lambda (ghat - mu))/(sigma sqrt(1 - lambda)))`.
Monte Carlo: `mc.out` part B (posterior 2.554 for a true 2.532; harm .014 for .013).

**T3. COROLLARY (break-even at equal compute). OURS as a use; elementary.** Budget B in direct measures on the
full lot n_0. The direct rival may choose its lot size: m = B n_0/n candidates at reliability rho_D(n):
`V_D = sigma max over n of rho_D(n) e(B n_0/n)`. The predictor screens m_P = min(M, (B - c_0)/c):
`V_P = sigma rho_P e(m_P)`. The predictor wins iff
`rho_P / rho_D > e(m_D)/e(m_P)`, about `sqrt(ln m_D / ln m_P)`.
(i) If c >= 1 the predictor needs rho_P > rho_D. A predictor that is the lot's measurement plus an independent model
error eta has rho_P = rho_D/sqrt(1 + Var eta/Var ghat) <= rho_D: it never wins. (ii) If the candidate set is no
larger than the budget, measure. (iii) A predictor a hundred times cheaper than a measurement, B = 32: it needs
rho_P >= .64 rho_D (m = 1,024) or .47 rho_D (m = 100,000) (`mc.out`). The logarithm makes "cheap" a weak lever and
"ranks well" a strong one.
**Two stages** (screen m with the predictor, verify the k best with a direct measure, keep the best verified).
APPROXIMATION, checked by Monte Carlo to .07 sigma (`mc3.out` part H):
`V_H = sigma [rho_P ebar_k(m) + sqrt(1 - rho_P^2) rho_R e(k)]`, ebar_k(m) the mean score of the k best of m, rho_R the
reliability of the direct measure for the part of g the predictor does not explain. With m = 1,024, rho_P = .75,
k = 4: 2.72 sigma for 2.43 with the predictor alone and 1.13 with a direct measure of seven random candidates.

**Evaluated with today's numbers.**
- Second reader's V5 (*computed* from `proxy_pairs.csv`, `proxy.csv`; sealed P2): over 32 sites mu = -.38 and
  sigma = 1.03 thousandths of a nat for an anchor at 135.6. rho of the seven methods .54 (stream target) to .79
  (real gradient); predicted gain 1.45 to 2.27, realised 1.06 to 1.93, ratio .73 to .90, the formula too high on 7
  of 7 (the upper tail is thinner than a Gaussian's: the best of 48 is at 1.77 sigma for e(48) = 2.23). The best
  of k noise-free direct measures reaches .57, .74, .89, .96 of the gradient's pick at k = 8, 16, 32, 48: one
  forward and one backward pass of the anchor are worth 60 to 80 exact measurements there (extrapolated from the
last two points). On that bench a
  predictor wins at equal compute by an order of magnitude. That predictor is the real gradient at the assembled
  anchor, not a propagation law: the "clean map" has rho .75 for the gradient's .79 and costs more.
- 4B (*computed* from `run.log`): one pass of 32 windows 2.99 s and one KL .72 s, so 3.7 s a measured set
  (1.9 s on 16 windows); the law's search took 1,190 s for 233 predictions on 16 windows, 5.1 s each: c = 2.7. By
  (i) the law could not win that search at equal compute, whatever its accuracy; 630 sets could have been
  measured in the same time. The plain sum has c_0 = 179 s (95 measures on 16 windows) and c = 0: its pick is
  19.6 thousandths under the mean of the four random sets, 2.0 to 2.3 times their spread (8.5 predicted, 10.0
  read on four); a direct search of 95 random sets on 16 windows would reach .86 x e(95) = 2.1 spreads
  (*estimated*, Gaussian, from a spread read on four sets). At equal compute the plain sum itself only ties a
  random direct search on this object.
- Direct measure, lot size (*computed*, `b4.out`, resampling the 32 validation windows): choosing among the seven
  sets on 1, 2, 4, 8, 16 windows leaves a regret of 7.6, 4.0, 1.7, .45, .01 thousandths and finds the best 51, 66,
  80, 95, 100 times of 100; law's pick against sum's pick: 85 % at 4 windows, 95 % at 8.
- Calibration-draw floor (journal 228: .03 to .05 nat between two builds): a difference Delta between two
  strengths needs (2 x .04/Delta)^2 draws: 7 for .03, 256 for .005. Stream target, independent GPTQ 3 bits
  (encoder-law/NOTE.md section 3, *measured* there): .435, .367, .334, .327 of the uncorrected .751 at strengths
  .25, .5, .75, 1: between .75 and 1 the difference is .005 nat. "No winner between strengths" is what the
  floor predicts, and the value of predicting the strength there is at most .005 nat. On the output target
  (.909, .976, 1.164, 1.561) the strength matters by .49 nat and the law's forecast had the right direction.

## 3. The step

### 3.1 Identities

**I1. IDENTITY. The second reader's; KNOWN UNDER ANOTHER NAME**: the three-point identity of a Bregman divergence
(Chen and Teboulle 1993, from memory), KL(p || softmax z) being the Bregman divergence of the log-partition.
`KL(p||q') - KL(p||q) = <q - p, dz> + KL(q||q')`; averaged, `dL = l + C + R`, l = E <q - p, v>, v the tangent logits
of the change, C = E KL(q||q') >= 0, R = E <q - p, dz - v>. Checked on 10^6 random pairs to 1e-9 (`ineq.out`).

**I2. IDENTITY (the slope is a Fisher scalar product). KNOWN**: Riesz representation in the Fisher-Rao metric of
the output law; the Hammersley-Chapman-Robbins inequality is its Cauchy-Schwarz. Define on functions of the class
`<a, b> = E_x Cov_(q_x)(a_x, b_x)`. With e_x = p_x/q_x - 1 (the likelihood ratio, centred under q):
`l = -<e, v>`, `|e|^2 = E chi2(p||q)`, `|v|^2 = E Var_q(v) =: F`.
Proof: Cov_q(p/q - 1, v) = sum_j (p_j - q_j) v_j. Consequence: |l| <= sqrt(E chi2 x F) (0 violations on 10^6 pairs).
EXACT, no expansion. At small anchor error chi2 = 2 KL (ratio 1.01 at KL .004, 1.05 at .04, 1.75 at .40, 14 at
1.5: `ineq.out`), so |e|^2 is about 2 L_A only for a mild anchor.

**I3. THEOREM (the cost along a logit segment). KNOWN**: generalised self-concordance of the log-partition (Bach
2010, lemma 1, from memory). If the logits move linearly, z + t dz, then C_x(t) = KL(q || q_t) is convex,
C(0) = C'(0) = 0, C''(t) = Var_(q_t)(dz), and with r = max_j dz_j - min_j dz_j,
`Var_q(dz) (e^(-r) + r - 1)/r^2 <= C_x(1) <= Var_q(dz) (e^r - r - 1)/r^2`.
Proof: |third central moment| <= r x variance, then integrate twice. No violation on 10^6 pairs beyond rounding
at r < 1e-4. So C = F/2 within a factor 1 +- r/3 for a logit range r under 1, and |dKL_x| <= r_x for every unit.

### 3.2 The step ratio

**D1. DEFINITION and APPROXIMATION (second order; Newton's step, KNOWN).** Along the direction of a legal change,
psi(t) = t l + t^2 F/2; minimum at `t* = -l/F = -l/(2C)`, gain l^2/(2F) there, zero gain again at 2 t*. The legal
change is the point t = 1: it gains iff `t* > 1/2`, and gains `C (2 t* - 1)`. By I2,
`t* = cos(e, v) x |e|/|v|`,
an ALIGNMENT (how much of the move points at the anchor's error) times the inverse of a GRANULARITY (the size of
the move against the size of the error); with chi2 = 2 KL, |e|/|v| = sqrt(L_A/C). Dropped: R, and the departure of
C from F/2 (I3).

**O1. OBSERVATION (post hoc, *computed*, `p1b.out`; second reader's 128 audited swaps, evaluation lot).**

| | V5 clean map | V5 real gradient | V6 clean map | V6 real gradient |
|---|---|---|---|---|
| anchor KL, thousandths of a nat | 135.6 | 135.6 | 53.8 | 53.8 |
| cos(e, v), median (with chi2 = 2 KL) | .125 | .119 | .087 | .090 |
| sqrt(C/L_A), median | .107 | .102 | .199 | .207 |
| t*, median | 1.06 | 1.08 | .43 | .42 |
| swaps with t* > 1/2, and swaps that gain | 30, 32 | 31, 32 | 12, 12 | 12, 12 |
| corr(gain, C (2 t* - 1)) | .999 | .997 | .999 | .998 |
| oracle abstention on the 32 chosen swaps, mean | -1.925 | -1.885 | -.259 | -.246 |

The best of 576 or 1,024 swaps has the same alignment with the anchor's error on both benches, about a tenth.
V6's unit is a larger share of the network (48 units, width 24), so its smallest legal move costs 4 % of the
anchor's KL against 1.1 %: the legal step overshoots the Newton point. One bench, two architectures, post hoc.

**C1. COROLLARY (required precision). OURS.** With the cost known, a slope read with relative error x gives the
right sign iff `x < 1 - 1/(2 t*)`. *Computed* on the selection lot: needed .64 on V5 and .22 (clean map), .20
(gradient) on V6; the relative sd of the slope between lots is .16, .15 and .24, .23. V5 is four noise units from
the boundary, V6 one. A mask at a one-swap local optimum of ANY proxy has every t* <= 1/2 in that proxy's metric,
so near a proxy optimum the candidates crowd t* = 1/2 and the choice is a small difference of two terms each
much larger than it.

**O2. OBSERVATION (the noise is in the slope).** On the 4 x 32 audited swaps the slope's ratio of means between
the two lots is .685, .688 (V6) and .830, .790 (V5), with correlation .67 to .71; K = C + R has ratio .88 to .95 and
correlation .94 to .96. The cost can be read once, on few examples; the slope cannot.

### 3.3 The discrete version: swaps, bit moves, lattice points

**T4. THEOREM (the ball). Under the second-order model. The completion of the square and the moved target are
KNOWN (OBS, GPTQ, both encoder notes, journal 231); the shrinking ball is OURS.** Legal moves D of a group of
parameters, tangent logits v_D = J D, F = J' Sigma_q J in the mean, gradient g. Newton point D* = -F^+ g. Then
`psi(D) = |D - D*|_F^2/2 - |D*|_F^2/2`.
(i) The best legal move is the legal point nearest D* in the metric F. (ii) A legal move gains iff it lies in the
F-ball centred at D* through the anchor. (iii) If the slope is known with reliability lambda (T2: its posterior
mean is lambda times its reading, prior mean 0), the moves with a positive expected gain are those in the ball
centred at lambda D* through the anchor: the ball shrinks linearly with the reliability of the gradient; at
lambda = 1/2 it is the ball of diameter [anchor, D*]. (iv) Quantum: a legal move in the ball has |D|_F <= 2 lambda |D*|_F,
so if d_min is the smallest F-length of a legal move, NOTHING gains unless `lambda |D*|_F >= d_min/2`, that is unless
the continuous (float) improvement of the group, |D*|_F^2/2, exceeds `C_min/(4 lambda^2)`, C_min the cost of the
smallest legal move. Proofs: (i), (ii) by the identity; (iii) replace g by lambda g; (iv) triangle inequality.
Reading for swaps: t* = <D, D*>_F/|D|_F^2. Reading for a lattice code whose encoder already took the nearest point
of the local target: the local part of D* lies in the anchor's own cell, so a move can only come from the
cross part of the gradient (the inherited error seen through the cross Fisher block), which is the moved target;
a list of neighbours adds nothing to it, as both mathematicians proved. What is added here: with a slope read at
reliability lambda the moved part must be multiplied by lambda. That is a "dose", and it is a property of the
calibration lot, not of the network (F3, odds .40: the published strengths under 1 may be all self-correction).

### 3.4 Sample size

**A1. APPROXIMATION (noise law). OURS as a planning rule; its first line is I2.** The paired difference at a
unit is delta_x = <q - p, dz> + KL(q||q'); by I2 its first term is bounded by sqrt(chi2_x Var_x), so
`sd_x(delta) is about 2 sqrt(L_A C)` when chi2 is near 2 KL and the two factors are weakly correlated. NOT a bound.
**OBSERVATION** (*computed*, `b4pos.out`, the 21 pairs of the 4B's seven sets, 8,192 scored positions, C taken
as .623 times the sum of the singles of both versions of every group that differs, nothing fitted): measured
per-position sd over that scale = .51 to .88, median .71; design effect of a window .54 to 1.19, median .80
(positions inside a window are as good as independent for a paired difference); per-window sd of a paired
difference = 4.3 thousandths x sqrt(number of groups that differ), range 2.6 to 5.6. Not blind (the table was
read first), one object.
Consequence, `n >= z^2 x 2 L_A C/g^2` scored positions to certify a gain g at z. For a move at t* this is
`n >= 2 z^2 L_A/(C (2t* - 1)^2)`: the smaller the move against the anchor's error, the more units it needs. 4B
(*computed*): the median single switch (gain .60 thousandth) needs 296 windows of 256 scored positions for
z = 2.5, the largest (5.0) needs 4. Small moves must be certified in bundles: for additive moves the z of a
bundle of k grows as sqrt(k).

### 3.5 Abstention with a proved bound

**T5. THEOREM (held-out verification). KNOWN UNDER ANOTHER NAME**: sample splitting; the empirical Bernstein
bound (Maurer and Pontil 2009, from memory for its constants). Let a candidate be proposed by ANY procedure
that did not see the lot S2 of n independent units. Paired differences d_u = L_u(c) - L_u(A), |d_u| <= b (by I3,
b is the largest logit range of the change; or clip). Act iff
`mean(d) + sqrt(2 Vhat ln(2/alpha)/n) + 14 b ln(2/alpha)/(3 (n - 1)) < 0`.
Then P(act | the change is harmful, E d >= 0) <= alpha, for every sample size, every number of candidates
searched before, every predictor. With k candidates verified on S2, alpha/k each. The top-1 floor is the same
statement on the per-unit agreement change, bounded by 1 (or an exact binomial on the discordant positions),
and the two bounds add. Proof: the bound is a one-sided confidence limit for E d that holds with probability
1 - alpha; the proposal is independent of S2. In practice a one-sided t at level alpha is used (asymptotic).
Its power is given by A1. This is the only abstention here with a distribution-free bound, and it costs k
passes on a lot that the choice never sees.

**T6. THEOREM (model-based abstention, no second lot). KNOWN**: empirical Bayes, local false discovery rate
(Efron, from memory). Under T2's two-level Gaussian model for the slope, with K = C + R read without error
(O2), acting iff `(-lambda lhat - K)/(s sqrt(lambda)) >= z_alpha` (s the standard error of the slope) makes the posterior
probability of harm of every change acted on at most alpha, and so the expected share of harmful changes among
those acted on, whatever the number of candidates. Monte Carlo (`mc2.out` part C, z = .67, alpha = .25): harmful
share .14, .08, .03, .17, .00 in five settings. It holds as far as the model does; lambda and s are read on the lot.

**T7. THEOREM (top-1). KNOWN** (the second mathematician's "flips are first order", journal 230; derivative of
a probability). If the anchor's margin m_x for the reference's winner and its drift a_x along the change have a
joint density, d A1/dt at 0 = f_m(0) E[a | m = 0]: the agreement moves at FIRST order in the step, with either
sign, and its change is at most P(|m_x| <= r_x). 4B (*computed*): between the sealed set and the law's pick 375
positions lose the agreement and 508 gain it, of 8,192: a net +1.62 points made of 883 flips, se .36. The floor
is a noisier constraint than the KL; it should be verified by T5, not predicted.

### 3.6 The rule I would now freeze for a blind run (asked by main)

My sealed rule H set the shrinkage at 1/2 by a minimax argument. It failed as a rule to use: 1 swap of 32
acted on in V6 (P1a), none on the gradient's choices (P1f), 17 % of the direct rule's gain on V1's big changes
(P3b). The reading afterwards: lambda was .69 on V6 and .77 to .83 on V5; a fixed value is either too timid or
unsafe. **Rule R**, with the shrinkage estimated on the lot by split halves:
1. Lots: S1 = S1a + S1b (two halves of the selection lot, disjoint documents), S2 (verification), S3
   (evaluation, read once, after everything is hashed).
2. One backward pass of the KL on each half gives the slopes lhat_a, lhat_b of EVERY candidate of the site;
   lhat = their mean. K sampled-class backward passes give the costs Chat and the cross costs (4.2).
3. **Shrinkage estimator**: r = Pearson correlation of lhat_a and lhat_b over the candidates of the site;
   `lambda = 2r/(1 + r)` (Spearman-Brown, KNOWN). If r <= 0, keep the anchor at that site. Centre mhat = mean of
   lhat over the candidates; noise variance s^2 = (1 - lambda) Var_c(lhat).
4. Score `D_c = mhat + lambda (lhat_c - mhat) + Chat_c` (for a bundle: the shrunk slopes summed, plus the quadratic
   form with cross terms). Shortlist the four lowest with D_c < 0 and `-D_c >= .67 s sqrt(lambda)` (T6 at alpha = .25).
   Empty shortlist: keep the anchor.
5. Run the shortlist on S2. Act on the candidate of lowest mean paired difference iff its one-sided t is beyond
   the level .10 divided by the size of the shortlist AND the lower limit of its top-1 change is above -eps (T5).
   Otherwise keep the anchor.
What is proved: step 5 alone bounds the probability of acting on a harmful change by .10 (asymptotic t; exact
with T5's limit). Steps 2 to 4 decide the power and the regret only. What is NOT shown: that rule R keeps a
positive gain on a language model (F1); the split-half estimator could not be run on the second reader's files,
which hold no half-lot slopes and no per-candidate table for V6.
On his files the nearest computable thing is the declared secondary S(3/4) (lambda = .76 computed before any row
from his V1 concordance): V6 clean map 13 acted, 9 gain, mean -0.115; V6 gradient 12 acted, 9 gain, -0.096; V5
27 and 28 acted, all gain, 87 % of the forced gain kept; V1 big changes 18 acted, 3 harmful for the direct
rule's 5, 88 % of its gain.

## 4. Several changes at once

### 4.1 The identity and the two regimes

**I4. IDENTITY (second order). KNOWN**: the Fisher Gram, the Gauss-Newton model; "even additive logit moves give
a non-additive KL" is the second reader's remark. For moves with tangent logits v_i and V_S = sum over S,
`gain(S) = <e, V_S> - |V_S|^2/2 = L_A - |e - V_S|^2/2`,
`gain(S) = sum_i gain(i) - sum_(i<j) <v_i, v_j>`.
The best bundle is the subset whose summed logit move is nearest to the anchor's error: a closest-vector problem
with coefficients fixed at 1, and no bundle gains more than L_A. gain is a submodular set function iff every
<v_i, v_j> >= 0 and supermodular iff every one is <= 0 (KNOWN for quadratic set functions).

**Two regimes. OURS as a distinction.**
- RESTORATION: the anchor's error is a sum of parts e = sum e_i, roughly orthogonal, and move i removes part i
  (a matrix goes back to a finer code). Then v_i = e_i, <v_i, v_j> = 0, t*_i = 1, gain(S) = sum |e_i|^2/2: additive,
  the knapsack on singles is exact, no cross term is needed (`mc2.out` part E: 17.672 for 17.672). The signature
  is t* = 1: the gain equals the cost and half the slope.
- COMPENSATION: move i adds a perturbation unrelated to the error's sources that happens to oppose the total
  error (a swap in an optimised mask, a re-encoding toward a moved target, a strength). Every slope is a
  projection on the same e, so moves selected for their slope have positive covariances: gain is submodular on
  the selected set, the marginal gain of a move falls as the bundle grows, a move rejected once stays rejected
  (lazy greedy is exact for that), and the diagonal sum overstates.

**T8. THEOREM (granularity floor for chains of improving moves). OURS; elementary.** If every available move has
|v| >= s and an alignment at most kappa with every residual e - V_S met on the way, then a chain of individually
improving moves stops with |e - V_S| >= s/(2 kappa): it cannot bring the KL under `C_min/(4 kappa^2)`, and the share of
L_A it can recover is at most `1 - 1/(2 t*_max)^2`. Proof: a move improves iff cos x |residual| > |v|/2. The bound
is loose: in a toy with random directions the greedy with cross terms recovers .07 and .35 of L_A for bounds of
.56 and .92 (`mc2.out` part D). My first closed form, L_A (1 - 1/(2t))^2, was wrong (it assumed orthogonal side
effects; the greedy exploits their cancellation) and is withdrawn.

**O3. OBSERVATION (sealed P4, HELD; *computed* from `bulk.csv`, V3, 16 seeds, selection lot).** Realised gain over
diagonal forecast, on the lot the scores were read on: gradient + diagonal Fisher .934 at 8 moves, .706 at 64,
lower at 64 on 16 seeds of 16; slope alone .781 and .561. In the toy, taking every move that gains alone gives
1.40 for a forecast of 2.47, and 2.99 for 14.63, while the greedy with cross terms gives 3.37 and 17.25.

### 4.2 What the cross terms cost

**I5. IDENTITY. KNOWN**: the Fisher information as the covariance of the score; its Monte Carlo estimate (the
second reader's 4.2). With y_x drawn from q_x and b_i = <D_i, grad log q(y)> summed over the lot,
E[b_i b_j] = sum_x Cov_(q_x)(v_i, v_j). One backward pass gives b_i for EVERY candidate move in the network at the
cost of scalar products; K independent passes give the whole Gram with a relative error sqrt(2/K) on a diagonal
entry and sqrt(F_ii F_jj/K) on a cross entry. A backward pass a window is the same compute as one on the lot, so
32 windows and 4 draws give K = 128 (12 % on the diagonal) for the price of 4 backward passes of the lot.
So the whole local model at the anchor, slopes, costs and cross costs of every candidate, costs one forward
pass, two half-lot backward passes and about four sampled backward passes: of the order of ten forward-pass
equivalents, c_0 = 10, c = 0. It is the only predictor in this note with c < 1. It is not a propagation law.

## 5. Structure of the search

### 5.1 What separability buys

Write the damage of an allocation x (which matrices take which code) as L(x). If L(x) = phi(sum_i a_i(x_i)) with phi
increasing (PROPOSITION 5.2 (i)), the knapsack on the singles a_i is the exact optimum, greedy by density is
exact for the fractional relaxation, and no predictor that is an increasing function of the plain sum changes
the answer. In the restoration regime this is the second-order truth (4.1). Failures of separability are the
cross terms <v_i, v_j>, the non-additivity of the logits themselves (the propagation: a block answers the others'
errors), and the saturation of the KL (a common concave phi, harmless for the choice).

**O4. OBSERVATION (4B, seven sets, *computed*, `b4.out`, `level.out`; not blind).** joint = .623 x plain sum,
residual sd 5.4 thousandths (1.8 % of KL); two constants (attention groups .74, MLP groups .58) leave the same
residual (5.4): not identified on seven points. The gain of one switch g_k is 2.06 thousandths on average in the
sum's currency (attention .61, MLP 3.50; per byte the MLP's is 2.3 times the attention's: this, not a law, is the
"exchange of o_proj for down_proj"); singles read on 16 train windows and on 32 validation windows correlate at
.88 (attention .69, MLP .85), and the two best linear picks share 25 groups of 30.
FLAT PLATEAU: in the validation sum's currency the best linear pick is worth 128.7, the pick from train singles
125.8, the run's sum pick 124.0, the law's pick 121.7, the four random sets 68 to 93, the sealed set 37.9. The
top four are within 5.5 %: what any better predictor can still win there is 7 thousandths of sum, about 4 of
joint, and a paired difference between two such sets has a standard error of 1.9 to 2.9 on 32 windows.
THEOREM (flat maximum; KNOWN UNDER ANOTHER NAME: the envelope argument, the "flat maximum" of decision
analysis): at a knapsack optimum the marginal items have nearly equal densities, so exchanging them costs their
density gap, which vanishes with the spacing of the sorted densities; a continuous strength at its optimum has
a regret quadratic in its error. A predictor's value is concentrated where the landscape is not flat.

### 5.2 When can a law of the LEVEL change a choice (asked by main)

**PROPOSITION L. OURS; elementary.** Candidates c, plain sum S_c, joint L_c, k_c = ln(L_c/S_c) the interaction factor,
u_c = ln S_c.
(i) If k is constant on the candidate set, or more generally L = phi(S) with phi increasing, the plain sum and
the truth have the same argmin, and so does every law of the form psi(S) with psi increasing: a law that corrects
the level by a common factor (.623 on the 4B, 1.135 on the containers) makes the sum's choice exactly, and its
regret is the sum's whatever its accuracy on the level.
(ii) Let u and k have standard deviations s_u, s_k and correlation r across the candidates (Gaussian), s_T the sd
of u + k. The sum ranks with quality `rho_sum = (s_u + r s_k)/s_T`. A law that reads k with an error eta independent
across candidates, of sd s_eta (its DIFFERENTIAL error: its common bias does not count), ranks with
`rho_law = (1 + s_eta^2/s_T^2)^(-1/2)`. By T1 the regrets, in log KL, are (1 - rho) s_T e(m). The law beats the sum iff
`s_eta < s_k sqrt(1 - r^2) x s_T/(s_u + r s_k)`,
and what it wins at best is `(1 - rho_sum) s_T e(m)`, which is `s_k^2 (1 - r^2) e(m)/(2 s_u)` when s_k << s_u (second
order: spread sums protect the plain sum) and `s_k e(m)` when the sums are equal (first order, and any law with a
positive correlation wins).
(iii) To be seen, the win must exceed the noise of the lot on a paired comparison (A1), and the law's own cost
must leave it more candidates than a measurement would have (T3).
Proof: (i) composition of increasing maps. (ii) corr(u, u + k) and corr(u + k + eta, u + k), then T1. Monte Carlo:
`mc3.out` part L (regret of the sum .52 % of KL for .49 by the formula; the law .10 for .10; with an error of .030
the law LOSES by 1.05 %).

**Evaluated on the 4B's seven sets** (*computed*, `level.out`): s_u = .062, s_k = .0184 observed, r = -.27. The
window noise of a set's k about the mean of the seven, by a bootstrap of the 32 windows with the joint and the
sum resampled together, is .0086 (rms): the true spread of the interaction factor is about .016, and it is
there (variance ratio 4.6 on 6 degrees of freedom). Threshold for a law: .0185. Differential errors, same
currency: v4 .0155, F .0110, the train assembly .0170 (another lot); less the window noise: v4 .013, F .007. So
F and, barely, v4 have something to win on this set, and the stake by (ii) is about .5 % of KL at m = 64 (up to
s_k e(m), 3 to 5 %, if the search is confined to sets of equal sum). Read: the law's pick is 1.8 % under the
sum's (z = 2.7), bought at 2.7 times the price of measuring. This corrects my checkpoint: the interaction factor
does vary across the seven sets beyond the window noise; what the residuals of the laws do not show is which law
captures it (4.5, 3.3, 5.4 thousandths for v4, F and the sum on seven points are not separated).

**Evaluated on a set that mixes classes of damage** (*computed* from `theory10/ladder/table.csv`, 14 arms, 3
models; the plain sum's row and each law's row):

| class | arms | joint/sum, mean | sd of k | F: sd of ln(F/joint) | v4 | K0 mean, sd |
|---|---|---|---|---|---|---|
| containers, .6 to .9 b/w | 6 | 1.18 | .052 | .033 | .036 | +1.07 (x 2.9), .030 |
| 4 bits (2 GPTQ, 3 roundings) | 5 | 1.19 | .078 | .037 | .032 | -.01, .088 |
| GPTQ 3 bits | 3 | 1.28 | .232 | .120 | .123 | -.08, .295 |
| all | 14 | 1.04 to 1.64 | .111 | .056 | .067 | .58 |

The plain sum's interaction factor is the SAME for containers and for 4-bit grids (difference of the class means
.005 in log, under the within-class spread and under every law's differential error). The factor near 3 that
separates the classes is K0's error, not the sum's: against K0 a law wins everything; against the plain sum, on a
container-against-grid pair of equal sum, F or v4 would order the pair with probability Phi(.005/(.035 sqrt 2)),
about .54: a coin. Where the factor does spread is between CODERS at one rate: 1.04 for sequential GPTQ 3 bits
on the 0.6B, 1.23 for the same on SmolLM2, 1.64 for independent GPTQ on Llama, 1.19 to 1.29 for the three
roundings. On the 23 pairs of arms of one model and two classes the plain sum inverts ONE, and it is the case
the proposition describes: 0.6B, sequential GPTQ 3 bits (sum .524, joint .545) against rounding 4 bits with a
step of 1.53 (sum .453, joint .583); the sums differ by .145 in log, the factors by .214; K0, F and v4 all order
the pair right. It is the only pair of the 23 with |u_a - u_b| < |k_a - k_b|, and the two arms do not have the same
bytes: an illustration of the condition, not a decision won. What separates the factors there is whether the
coder compensates the error it inherits (sequential GPTQ: joint within 4 % of the sum) or not, which is not the
lost-response class. Caveats: three models, levels from .14 to 2.8 nat, k is not read at equal sum, one
calibration draw.
Across OBJECTS the factor moves from .62 (the 4B, sum 60 % too high) to 1.64 (sum 39 % too low): the level law
earns its keep between objects, that is in the dual problem (which rate reaches a target KL), not in the choice
inside one.

**What tomorrow's class test must satisfy** (DESIGN RULE from (ii) and (iii)): (a) candidates of equal bytes whose
PLAIN SUMS are equalised, |u_a - u_b| <= s_k/2, else the sum decides and the test is silent on the law; "the same
single-group error" in the programme's row 2 does this by construction, and it must be checked on the lot, not
assumed; (b) the classes' joints at equal sum must differ by at least 2.5 sqrt(2) times the larger of the lot's
standard error on k (1 to 3.5 % an arm in the ladder) and the law's differential error (.03 to .12): 12 % for a
law like F on containers and 4-bit grids, 40 % at 3 bits; (c) the prediction of k hashed before the joint; (d)
the plain sum, NOT K0, as the rival. If the four perturbations at equal single-group error give joints within
12 % of one another, the class identity may still be true as a statement on kappa and has no decision use
against the sum. The ladder suggests where a factor does differ at one model and near-equal sums: a coder that
compensates inherited error against one that does not (.21 in log on the 0.6B); a fifth arm of that kind in the
class test would give the laws a pair they can win.

### 5.3 What the propagation law has to supply, by decision

| decision | what decides | order | cheapest exact source | what a propagation law can add |
|---|---|---|---|---|
| one of m moves at one site (swap, bit move, lattice point) | l_c + C_c, shrunk | first and second derivative along each move; the level cancels | one backward pass at the anchor (all slopes); tangent or sampled Fisher (costs) | nothing in passes: it would replace an exact gradient by an estimate that costs more (journal 236) |
| a bundle of moves over sites (compensation) | the same plus <v_i, v_j> | second derivative across moves | K sampled backward passes | nothing |
| an allocation at fixed bytes (restoration) | singles a_i up to a common increasing map; then k | differences of level, one a source; then the spread of k | the singles (c_0 = the number of sources) | only the spread of the interaction factor across near-optimal sets: s_k = .016 on the 4B |
| a continuous strength | zero of a first derivative | flat at the optimum | a grid of three builds, or the moved target at lambda | the direction on the output target; nothing resolvable on the stream target |
| the rate that reaches a target KL (dual) | L itself | level | assembling one candidate (.9 %) | a level within 3 to 14 % without assembling: this is where the level law is an input |
| a choice between objects of different class at equal sum | k by class | level ratio | assembling each | everything, if the classes' k differ by more than the law's differential error |

## 6. Checks on files, in one place

**Sealed, second reader's files** (`PREDICTIONS.md` 0b08bdf4, hashed 22:07:31 before any row; addendum cffe2995,
22:20:18, before any row of `bulk.csv` and after P1 to P3 were read).

| line | file | predicted | read | verdict |
|---|---|---|---|---|
| P1a | audit.csv, V6 clean map | rule H acts on 2 to 14 of 32 | 1 | FAILS |
| P1b | same | mean with abstention < 0 (kill line) | -0.029 thousandth | holds, on one swap |
| P1c | same | at least 60 % of acted swaps gain | 1 of 1 | holds, empty of content |
| P1d | same | at or below -0.139 | -0.029 | FAILS |
| P1e | same, tangent form | mean < 0 | -0.029 | holds |
| P1f | V6 real gradient | mean < 0 | 0 acted, mean 0 | FAILS |
| P1g | V5 clean map | at least 14 acted, at least 50 % kept | 22 acted, 78 % kept | holds |
| P2a | proxy files, V5 | 5 of 7 methods within [.65, 1.35] | 7 of 7 (.73 to .90) | holds |
| P2b | same | rank at least .75 | .89 | holds |
| P2c | same | best of 48 direct in [.75, 1) of the gradient's pick | .957 | holds |
| P3a | V1 big changes | at most 4 harmful of 32 | 0 (2 acted) | holds, by abstaining |
| P3b | same | at least .9 of the direct rule's gain | .175 | KILLED |
| P3c | V1 small changes | at least .75 | .84 | holds |
| P4a | bulk.csv, V3 | ratio lower at 64 than at 8 on 12 seeds of 16 | 16 of 16 | holds |
| P4b | same | median ratio at 64 at most .80 | .706 | holds |
| P4c | same | slope alone under gradient + Fisher | .561 under .706 | holds |

The question of the brief, "do your step rule and abstention rule, fixed before reading, turn V6's 12 of 32 into
a non-negative mean gain": YES in the letter (-0.029), by acting once. In substance NO: the rule sealed as
primary gives up the gain, and the form that works (shrinkage 3/4: 9 good of 13, mean -0.115, 44 % of the
oracle abstention) was a declared secondary whose value was computed before reading but not chosen. For every
shrinkage tried (1, 3/4, 1/2, 1/3) the mean with abstention is non-positive on V6; the top-1 floor is broken on
new examples for 0 or 1 swap.

**Post hoc on the same files** (not sealed): O1, O2, C1; the AUC of t* read on the selection lot for "gains on
new examples", .942 and .908, against .921 and .879 for the direct measure of the lot and .613 and .529 for
the slope. On V3 the gain on new examples is .36 of the gain on the lot for the gradient bundle and .65 for the
stream target (`p4.out`).
**The reliability law** (APPROXIMATION; T2 with mu = 0 gives the surviving share lambda = sigma^2/(sigma^2 + s^2/n)
= n/(n + n_0), n_0 = s^2/sigma^2 the noise-to-signal of one example). From the four medians of his V4 table
(gain on the selection lot, gain on new examples; *computed* by hand from his report, medians not paired):
gradient + sampled Fisher 14.77 and 5.96 % at 256 examples, so lambda = .404 and n_0 = 378; forecast at 2,048:
.844; read 8.74/10.41 = .840. Stream target 11.91 and 7.03 %, lambda = .590, n_0 = 178; forecast .920; read
8.51/9.45 = .900. One parameter a method fitted at one size, one size forecast, two methods, one bench. If it
holds, two predictors are compared by (gain at infinite lot, n_0), and the stream target's lead at small lots
(his H12, H16) is a smaller n_0, not a better direction.

**4B and ladder** (not blind): 5.1, 5.2, 3.4, 2.

## 7. The three failed uses and V6, in one frame

| use | what was asked of the law | why the regret did not move | number |
|---|---|---|---|
| int4 sets on the 4B (222, 223) | a level, used as a difference | the law's level correction is common to the sets (i of L); the remaining spread of k is .016; the plateau is flat; c = 2.7 | -1.8 % of KL, z 2.7; MMLU not moved |
| compensation dose (228, 231) | a continuous optimum | flat plateau on the stream target, floor .03 to .05 a draw | .005 nat between .75 and 1 |
| list of lattice neighbours (231) | a re-ranking | quadratic objective: the moved target is the answer; the gaining set is a ball through the anchor (T4) | closed by two computations there |
| V6 swaps (252) | a slope | legal step past the Newton point, t* = .43; needed precision .22 for a noise of .24 | 12 of 32 |

The common cause is not that the predictors are inaccurate on the level. In each case the quantity that
decides was a difference of the order of the noise of the lot, on a part of the landscape where a better
predictor wins little. The quantities to compute BEFORE such an experiment are: the spread of true gains over
the candidate set against the lot's noise (rho_D), the step ratios, the spread of the interaction factor, and
the cost of a candidate against a measurement.

## 8. Protocol for the Mac, one page (the 0.6B, no download, about one hour of GPU)

**Object.** Qwen3-0.6B. Anchor: the original with the MLP masks of the known .5 b/w container applied as pure
deletions (kept neurons untouched, attention original), so that a swap is exact and of equal cost. Sites: three
MLPs, at a quarter, a half and three quarters of depth. WikiText-2, windows of 512, position 0 out.
**Lots** (disjoint documents, hashes of the token ids written first): S1a, S1b 16 train windows each; S2 32
train windows; S3 32 validation windows, read once. The test split is never read.
**Candidates** (seeded, listed and hashed before any pass): a site: 256 unit swaps drawn uniformly (one kept
unit out, one removed unit in) and the identity; bundles: for each method the k best of its own order,
k = 8, 32, 128.
**Step 0, before any candidate is assembled** (one forward pass, two half-lot backward passes, four sampled-class
backward passes; the unit of compute below is one forward pass of 32 windows): L_A; slopes of the 256 swaps on
each half; lambda by split halves; costs and the Gram; t*, cos(e, v), sqrt(C/L_A) of every swap; from A1 the number
of windows a single swap and a bundle need for z = 2.5. All written and hashed. GATE: if the best single swap
needs more than the 32 windows of S2, the single-swap arm is declared "not resolvable on this lot" in advance and
only bundles are scored.
**Methods, each with the same budget of 14 units** (10 for the local model, 4 for verification):
1. identity; 2. a random bundle; 3. local reconstruction of the block; 4. stream target (the second reader's
flux score); 5. plain sum: single-unit damages times a constant (a subsample of 64 units, 64 passes of the
suffix: over budget, reported with its true cost); 6. the lab's clean map or v1 supplying the slope WITHOUT the
assembled anchor (the criterion's own arm); 7. real gradient, forced top slope, diagonal bundle; 8. rule R of
3.6 with the cross costs; 9. direct measure of twelve bundles (the three sizes of methods 3, 4 and 7, and three
random ones) on S1, the best taken if its paired mean is negative; 10. direct measure on 8 windows of
forty-eight bundles (same compute as 9).
**Frozen before S3 is read**: every method's decision at every site and size, its forecast of the gain, its
abstentions.
**Reported, by site and pooled**: the regret against the best decision of the common list on S3; the share of
harmful changes among those acted on; the abstention rate; the top-1 change and the breaches of the floor (1
point); the gain on S3 over the gain on S1 (lambda realised) beside lambda forecast; realised over forecast for
bundles; the passes actually spent. Paired by window, standard errors over windows, three calibration draws of
the lots if time allows.
**Lines** (F1, F2 of `PREDICTIONS.md`, F0 of `PREDICTIONS-ADDENDUM-2.md`): F0 per-position sd of a paired difference = .35 to 1.2 times
2 sqrt(L_A C) for every bundle scored; F1 rule R: mean gain with abstention >= 0 at each depth and at most 25 %
harmful among acted, forced top slope harmful on 30 % of sites or more; F2 the realised gain of the diagonal
bundle peaks at a size within a factor 2 of the size where the Gram's forecast peaks.
**Reading of the outcomes.** If method 8 does not beat 9 and 10: the local model has no use at equal compute on
this object, and no cheaper predictor can (T3 i). If 8 beats them and 6 does not reach 7: the propagation law has
no role in choices at an assembled anchor. If t* sits under 1/2 at every site: the masks are at a local optimum
of the KL for single swaps and only bundles or another kind of move can gain; say so and stop.

## 9. What does not hold

- The half-slope rule (shrinkage 1/2) as a usable rule: P1a, P1d, P1f fail, P3b is killed.
- The Gaussian selection formula as an equality: 10 to 27 % too high on V5, on 7 methods of 7.
- My first bundle formula L_A (1 - 1/(2t))^2: wrong, withdrawn (4.1).
- "The 4B's residuals are all window noise" (my checkpoint): wrong for the interaction factor, whose spread
  (.016) exceeds its window noise (.0086); right only as "the laws are not separated from one another on seven
  points".
- The noise law as a bound: it is a scale, .51 to .88 on one object; the rigorous bound uses chi2, which the 4B's
  tails (top 1 % of positions carry 18 % of the KL, largest 18 nat) make far larger than 2 KL.
- t* > 1/2 as a criterion beyond single swaps on small synthetic nets: R was 3 to 8 % of the slope there; on a
  language model with whole-matrix moves it is unknown.
- "A propagation law as an input of the choice" at an assembled anchor: nothing in this note needs it; the
  exact gradient is cheaper and ranks better on the only bench where both were run (V5: .79 against .75).
- A class effect on the plain sum's factor between containers and 4-bit grids: not in the ladder's fourteen
  arms (1.18 against 1.19).

## 10. What I could not check

- Rule R itself: no file holds half-lot slopes or per-example variances; lambda by split halves is untested.
- The sampled Fisher Gram and its K: taken from the identity; the second reader did not run the cross form.
- Anything on a real language model's slopes: no gradient at an assembled anchor is on disk as far as I looked;
  the 4B check covers the noise law and the level proposition only, and it was not blind.
- The spread read on four random 4B sets (10.0 thousandths) carries a wide interval; the "tie" of line 2's
  evaluation is an estimate, not a measurement.
- The reliability law lambda(n) = n/(n + n_0): four medians of the report, two of them used to fit; unpaired.
- The names and constants quoted from memory: Bach 2010, Maurer and Pontil 2009, Dawid 1994, Chen and Teboulle
  1993, Cochran 1951, Efron; integer quadratic programmes for mixed precision with cross-layer terms exist in
  print and were not looked up. No web query was made.
- Whether the ladder's class means of k survive at equal sum on one model: the arms differ in level by a factor
  20.
- The second reader's 14 CSV files were read as delivered; his code was not run; his per-seed dependence (two
  sites a network) is ignored in my counts.
