# Sealed predictions of lead C (decision link on a target text)

Written before any array that could decide them was read. Read before this file: the notes and journal points
named in COMMON.md, the HEADER lines (lines starting with `#`) of the MMLU dumps, the key names and shapes of
`tetra4b/full/*.npz` and `encoder-law/B/d/lad_*.npz`, `tetra4b/full/PICKS.json`, `table.csv`, `full-reading.txt`,
`tetra4b/t7/mmlupair.txt`, and the printed tables `encoder-law/B/d/{ladread,mmlu_square,mmlu_margin,sqrt4b}.txt`.
So I HAVE seen, for most census dumps: flips and accuracy loss (pooled), and for about sixteen arms the pooled
four-letter KL, amplitude and noise. I have NOT seen: any per-subject number (except the five subject lines of
mmlupair.txt), any total-variation number, any number of the three dumps `mmlu-q5-down-{0-11,12-23,24-35}.csv`,
the four-letter KL of the q5 arms, any per-question or per-position distribution, the singles array, and no
pass of any model has been made by me.

Notation. z, zh: the four letter logits of the original (f16 census dump) and of an arm. p, ph their softmax at
temperature 1. m: the original's margin between its best and second letter. flip: argmax zh != argmax z.
K4 = mean KL(p || ph). TV4 = mean of (1/2) sum |p - ph|. "Census arms": every dump with `limit=census` of a size
whose question hashes equal those of that size's f16 census dump (docs/data/mmlu-dumps, docs/mesures/*-brut,
tetra4b/t7). "2-bit arms": all census arms that are not AWQ. Subjects: the 57 of the dump.

## S1. Inside MMLU, the target dependence of the flips is carried by the ORIGINAL's margins
For an arm and a subject s, phi_s = flip rate. Predictor M1: the arm's flip rate by bin of m (edges 0, .5, 1,
1.5, 2, 3, 4, 5, 6, 8, 10, inf) read on the 56 OTHER subjects, averaged over the margins of the questions of s
(so: the arm's flip curve from other texts, the target's margins from the original alone). Rival M0: the arm's
pooled flip rate on the 56 other subjects. SSE_k = sum_s n_s (phi_s - pred_k,s)^2, N_k = sum_s pred_k,s (1 -
pred_k,s) (binomial noise), E = 1 - (SSE_1 - N_1) / (SSE_0 - N_0).
- S1a. Median of E over the census arms >= .60. KILL: median < .35. My odds .60.
- S1b. Same with the per-question KL in place of the flip (bin means; noise term = sum over subjects of the
  within-subject variance of the per-question KL around the bin prediction divided by 1, i.e. the plug-in
  sampling variance of a subject mean times n_s). Median E >= .45. KILL: median < .20. Odds .50.
Needs: arrays on disk.

## S2. Flips against total variation on a task readout
First-order statement to be derived in the note: flips / TV -> R = f(0) / int_0^inf f(m) k(m) dm, k(m) =
sech^2(m/2)/2, f the density of the original's margin; R = 1 exactly for a locally flat density, whatever the
law of the noise. From the margin shares printed in mmlu_margin.txt I compute R about 1.34 (4B), 1.25 (8B),
1.22 (14B) for two candidates; with four letters and a finite noise the ratio is lower.
- S2a. flips / TV4 is in [.80, 1.30] for at least 80 % of the census arms of the three sizes, while
  flips / sqrt(K4) spans a ratio of at least 1.5 between its smallest and largest arm. KILL: more than 35 % of
  the arms outside the band. Odds .65.
- S2b. Each AWQ census arm has flips / TV4 between .75 R and 1.00 R of its size, R recomputed from the f16
  dump with f(0) = share of m < .5 divided by .5. KILL: any AWQ arm outside [.65 R, 1.10 R]. Odds .55.
- S2c. Every 2-bit arm of a size that has an AWQ census arm has a LOWER flips / TV4 than that AWQ arm (the
  contraction of the logits adds total variation and no flip). KILL: more than 2 arms above. Odds .70.
Needs: arrays on disk.

## S3. The 4B pick, re-read with dumps made in September on MMLU itself
g(x) = K4(q5 shipped) - K4(x) for x in {down 0-11, down 12-23, down 24-35, all 36 down_proj, all 36 o_proj,
o_proj and down_proj}.
- S3a (separability on the target). [g(0-11) + g(12-23) + g(24-35)] / g(all down) in [.85, 1.25], and
  [g(o) + g(down)] / g(o and down) in [.90, 1.30]. KILL: either outside [.75, 1.40]. Odds .60.
- S3b (the exchange rate is not the running text's). Per matrix, MMLU ranks the middle third FIRST of the three
  (largest g), while the running-text law's pick dropped blocks 14 to 23 and kept 0, 3 to 13 and 25 to 34 (known
  from PICKS.json). KILL: the middle third is LAST on MMLU. Odds .60.
- S3c (retrodiction of T7 from September's dumps; the outcome -0.1 % (se 1.2 %) is known to me, the inputs are
  not). c_o = g(o)/36, c_1 = g(0-11)/12, c_2 = g(12-23)/12, c_3 = g(24-35)/12, kappa = [K4(dclm) -
  K4(dclm-down1223)] / g(12-23). Predicted change of the pick against the sealed file: D = kappa (25 c_o + 10 c_2
  - 10 c_1 - 10 c_3), as a share of K4(sealed). CLAIM: D / K4(sealed) in [-6 %, +10 %], that is, MMLU's own
  additive accounting does NOT promise the -8 to -15 % read on running text. KILL: D / K4 < -6 % (then the
  exchange rates agree with the running text's and my account of the non-transfer is dead), or > +15 %
  (additivity or uniformity inside a third fails). Odds .50.
Needs: arrays on disk.

## S4. The token map of noise sizes from the original ALONE (0.6B, running text, the eight ladder arms)
From the rotation identity, for a gap direction isotropic in the complement of the final state, the residual
energy of token t on its candidate set S_t is sin^2(theta_t) A_t, A_t = |C U_(S_t) diag(Gamma)|_F^2 (C centres
over the four candidates, U the unembedding rows, Gamma the final norm's gain), and for an absolute gap of one
size sin^2(theta_t) goes as B_t = 1 / |h_(N,t)|^2. Both are functions of ONE pass of the original.
e_t(arm) = squared residual of the pooled fit C q = alpha C z + (rank intercept) + eps on `lad_true_<arm>.npz`.
Tokens: the first 8 validation windows of the ladder, positions 1, 5, ..., 509 (1,024 tokens).
- S4a. Spearman(A_t B_t, e_t) has a median over the eight arms >= .25 and is >= .15 on each. KILL: median
  < .12. Odds .55.
- S4b. A synthetic coder on the ORIGINAL (one more pass: at the output of every group but block 0's attention,
  add an isotropic Gaussian vector of norm .3 |g_(k,t)|, position 0 left clean, seed 0), residual energy
  e^syn_t by the same fit: median Spearman(e^syn_t, e_t) >= .30. KILL: < .15. Odds .55.
- S4c. Gaussian noise of size s_arm sqrt(A_t B_t) (s_arm set so that the pooled energy equals the arm's, alpha
  and intercept of the arm) on the original's four logits: mean absolute error of the four-token top-1 change
  over the eight arms at most .65 of the one-size model's on the same tokens. KILL: above .90. Odds .45.
Needs: one or two passes of the original 0.6B on CPU (8 windows of 512), arrays on disk.

## S5. Sample size: the spread of the per-question KL from flips and discordance alone
Coupling formula of the note: sd of the paired KL difference of two arms = sd of one arm's per-question KL
times sqrt(c (1 - rho^2)), c between 4/3 (heavy-tailed token scale) and 2 (one scale), rho = 1 - (d / phi)^2 / 2,
d the discordance between the two arms and phi their flip rate against the original. With the journal's
numbers for the pick against the sealed file (d = .144, phi = .2752, paired se .0052 on 14,042, K4 = .4378):
- S5. The coefficient of variation of the per-question KL of the sealed 4B census dump is in [1.9, 2.5].
  KILL: outside [1.6, 2.8]. Odds .55.
Needs: arrays on disk.

## S6. Accuracy on a target from the original's margins and stakes
Stake r(bin) = P(original right | bin of m) - P(second letter right | bin of m), read on the f16 dump with the
answers (original and labels only, all subjects). Predicted loss of subject s for an arm: L_s = c_arm times the
mean over the questions of s of [flip curve of the arm on the other subjects](bin) r(bin), c_arm one factor
fitted on the other subjects.
- S6. Over the 2-bit census arms, the n_s-weighted correlation over the 57 subjects between L_s and the
  measured loss (original's accuracy minus the arm's) has a median >= .45. KILL: median < .20. Odds .55.
Needs: arrays on disk.
