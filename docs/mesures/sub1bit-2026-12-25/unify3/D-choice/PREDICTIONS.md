# D-choice: sealed predictions (written before any evaluation column of the second reader's CSV files is read)

Author: the mathematician of lead D (theory of the choice), unify3. Hash and date are in `PREDICTIONS.sha256`.

## What I had seen when this file was hashed

- The second reader's report `reader2-cpu/Rapport-Claude-CPU.md` in full, hence every AGGREGATE it prints: the tables
  of his sections 6 and 7 (V5 and V6 medians by method; the autopsy means of slope, cost, rest on both lots; the two
  retrospective filters: 23 accepted with 11 losers, 22 accepted with 10 losers, means -0.122 and -0.139 thousandth
  of a nat).
- `README.md`, `PLAN5.md`, `PLAN6.md`, `audit.py`, `fifth.py`, the function `score_all` of `study.py` (code, for the
  meaning of the columns). His code was not run.
- The HEADER line of each CSV file in `reader2-cpu/results/` and of `localcheck.csv`, and their line counts. No data
  row of any of them. In particular no value of: `audit.csv` (any column, either lot), `proxy_pairs.csv`,
  `proxy.csv`, `candidates.csv`, `ranking.csv`, `causal.csv`.
- For the 4B: `tetra4b/full/table.csv` and `tetra4b/full-reading.txt` in full, the names and shapes of every array
  of `tetra4b/full/*.npz`, and the first six values of the short arrays (the per-window KL of `joints.npz`, `ver`,
  the per-window predictions). The 4B is therefore NOT a blind object for me: nothing below is sealed on it.
- `encoder-law/NOTE.md` section 3 (the dose tables), journal points 222, 223, 228 to 231, 236, 252.

## The rules, fixed here

Notation on a lot of examples, for one legal change c applied to the anchor A (reference p, anchor q, candidate q'):
`dL = KL(p||q') - KL(p||q) = l + C + R` (the second reader's identity), `l` the slope, `C = KL(q||q') >= 0` the cost
of the step, `R` the rest, `K = dL - l = C + R`. A hat means "read on the selection lot".

**Rule H (half-slope rule, the discrete trust region at reliability one half).** Act on c iff
`lhat < 0` and `lhat / 2 + Khat < 0` (the change still gains on the selection lot when its slope is halved), and
the top-1 agreement read on the selection lot does not fall by more than .01. Otherwise keep the anchor.
Equivalent readings: `t* = -lhat / (2 Khat) >= 1` when `Khat > 0` (the legal step does not go past the minimum of
the lot's own quadratic model along its direction); the legal point lies in the ball whose diameter is the segment
from the anchor to the Newton point, in the metric of the cost.
Two forms by what `Khat` costs: H-direct, `Khat = dLhat - lhat` (the candidate is run on the selection lot);
H-tan, `Khat = (tangent KL change) - lhat` (tangent logits, no pass of the candidate).
**Rule S(lambda) (shrunk-slope choice among several candidates).** Score `lambda * lhat_c + Khat_c`; pick the lowest;
act iff it is negative (and the agreement filter holds). `lambda = 1/2` is the rule sealed here; `lambda = 3/4`
is reported beside it as a declared secondary (it is the reliability I compute a priori from his V1 concordance
of 83.6 % between the selection lot and new examples: tau = .672, rho = sin(pi tau / 2) = .87, rho^2 = .76).
`lambda = 1/2` was chosen before any row was read, by a minimax argument and not by a fit: it is the largest
shrinkage for which selecting by slope is not mostly selecting noise (signal variance equal to noise variance).

## P1 (the second reader's `audit.csv`; arrays on disk)

Rows `arch = V6`, `method = clean` (the 32 swaps of which 12 gain). Decision from the rows `sample = cal` only
(columns `linear`, `diff`, `acc_delta`, `tangent_kl`); score from the rows `sample = test`, column `diff`
(negative is a gain), an abstention counting 0.
- P1a. Rule H-direct acts on 2 to 14 of the 32 swaps. Odds .80.
- P1b. KILL LINE. The mean of the test `diff` over the 32 sites, abstentions at 0, is strictly negative (a
  non-negative mean gain is what the brief asks; I say strictly positive gain). If it is >= 0 the rule is dead on
  this file. Odds .80.
- P1c. Among the swaps acted on, at least 60 % lower the test KL. Odds .65. Kill: under 50 %.
- P1d. The mean of P1b is at or below -0.139 thousandth of a nat (the reader's "direct KL on selection falls"
  filter). Odds .50. Not a kill line.
- P1e. Rule H-tan (no pass of the candidate) gives the same sign as P1b: mean test `diff` < 0. Odds .70.
- P1f. Same rule on `arch = V6`, `method = anchor`: mean test `diff` < 0. Odds .75.
- P1g (the price of abstaining where nothing was wrong). On `arch = V5`, `method = clean` (32 gains of 32, mean
  -1.925), H-direct acts on at least 14 swaps and keeps at least 50 % of the forced-choice gain (mean at or below
  -0.96). Odds .65. Kill: under 40 % kept (mean above -0.77): then the rule's cost in the easy regime is too high
  to ship it without an estimated lambda.

## P2 (the second reader's `proxy_pairs.csv` and `proxy.csv`, V5; arrays on disk)

The selection formula (the breeder's equation): a method that picks the top of M candidates by a score of
correlation rho with the true gain g (mean mu, standard deviation sigma over candidates) realises
`mu + rho * sigma * e(M)`, `e(M)` the mean of the largest of M standard normal draws.
For each of the 32 sites, from its 48 uniformly sampled swaps: `g = kl0 - kl` (`kl0` from `proxy.csv`), mu and
sigma its mean and standard deviation, rho_X the Pearson correlation of g with minus the score of method X (X in
K0, half, clean, frozen, iso, anchor, flux). Predicted gain of X at the site: `mu + rho_X sigma e(1024)`. Realised:
`X_gain` of `proxy.csv`.
- P2a. For at least 5 of the 7 methods, (mean over sites of realised) / (mean over sites of predicted) lies in
  [0.65, 1.35]. Odds .55. Kill: fewer than 4 of 7.
- P2b. Across the 7 methods the Spearman rank correlation between mean predicted and mean realised is at least
  .75. Odds .65. Kill: under .50.
- P2c (the break-even, evaluated). A noise-free direct search over k = 48 random swaps (the largest true g among
  the 48 sampled, mean over sites) reaches between 75 % and 100 % of the mean realised gain of the `anchor`
  pick, and stays below it. Odds .55. Kill: above 100 % (then 48 direct measurements already beat a gradient at
  the anchor on this bench) or under 60 %.

## P3 (the second reader's `candidates.csv` and `ranking.csv`, V1, trained networks; arrays on disk)

Per case (seed, code in mask or round, big in 0 or 1; 16 seeds, 32 candidates a case), selection-lot columns only:
`lin`, `fisher`, `direct`, `ac_direct`, `ac_tan`, `klcal0`, `acal0`. Rule S(1/2)-direct: score
`lin/2 + (direct - klcal0 - lin)`, filter `ac_direct >= acal0 - .01`, act iff the lowest score is negative.
Rule S(1/2)-Fisher: score `lin/2 + (fisher - lin)`, filter `ac_tan >= acal0 - .01`. Realised gain
`kl0 - true_kl`, an abstention counting 0; harmful = acted and `true_kl > kl0`. Rivals from the same files: the
reader's `direct_gain` and `tan_gain` (his lowest-KL choice with the same filter and the anchor allowed).
- P3a. On the 32 "big" cases, S(1/2)-direct is harmful in at most 4 cases. Odds .60. Kill: more than 6.
- P3b. On the 32 "big" cases, the mean realised gain of S(1/2)-direct is at least .9 times the mean of the
  reader's `direct_gain`. Odds .50. Kill: under .7 times, or a negative mean.
- P3c. On the 32 "small" cases, the mean realised gain of S(1/2)-direct is at least .75 times the mean of his
  `direct_gain` (the price of a shrinkage that is too strong where the lot is reliable). Odds .65. Kill: under .5.

## Predictions that need a run (stated now; none can be decided from disk)

- F1 (assembled known arm of the 0.6B, 3 depths, unit swaps of a container's MLP mask, 16 + 16 selection
  windows, 32 verification windows, 32 evaluation windows; NEEDS: an assembled model). With lambda read by
  split halves (Spearman-Brown on the two half-lot slopes over the candidates of a site), the rule
  S(lambda) with the cross Fisher cost has, on the evaluation lot, a mean gain with abstention >= 0 at every
  depth and at most 25 % harmful among the changes acted on; the forced top-slope swap is harmful on at least
  30 % of the sites. Kill: mean gain with abstention < 0 at two depths of three.
- F2 (same arm; NEEDS: an assembled model). Bundles of the k best single swaps chosen one by one: the realised
  gain as a function of k has a maximum, and the k of that maximum is within a factor 2 of the k at which the
  bundle's predicted quadratic gain `-(sum of slopes) - (1/2) |sum of tangent logits|^2` (cross Fisher terms
  kept, sampled-class backward passes) is largest; the diagonal sum of single gains keeps rising past it.
  Kill: realised gain still rising at twice the predicted k.
- F3 (NEEDS: assembled models at 4 or more lot sizes). The best strength of a compensation whose target is
  estimated on n calibration windows rises with n as a reliability, `d*(n) = d_inf / (1 + n_0 / n)`: between
  n = 8 and n = 64 windows it rises by at least .10 on the output target (GPTQ 3 bits, 0.6B). Kill: a change
  under .05 with a split-half reliability of the target that moves by more than .15. Odds .40 (the strength under
  1 may be all self-correction, journal 231, and none of it estimation noise).
