# B-closure: sealed lines for the second model (SmolLM2-360M, container .5 b/w), stage 4

Written after the 0.6B run (cpu/*.npz, all read): there, at the container anchor, the marginal benefit B_m of
restoring one group is ranked by the real gradient at the anchor (Spearman .919) and not by the single KL (-.103);
sum of B over blocks = 1.09 KL(A); B_m/s_m 3.07 (attention) and .53 (MLP); K0 of a thinning of the MLPs by .36 is
5.29 times its singles; a uniform thinning of every group by .36 costs .044 nat. Stage 2's S2-f (the energy closure's
negative benefits on SmolLM2's last four blocks) I now expect to FAIL, as S2-a, b, c did on the 0.6B.
Nothing of SmolLM2 was run by me. Its block arrays on disk (duel/windows/truth_s_n0.5.npz) and single KLs were read.
Bench: as stage 1, model s, weights theory10/e1/keep/s_n0.5.tar.gz, 8 validation windows of 512, 63 groups.

R1 (RANKING, the criterion's rivals). Over the 63 single-group restorations: Spearman(B_m, first-order gradient at
   the anchor) >= .85, and Spearman(B_m, single KL s_m) <= .40. REFUTED by either bound. Odds .65.
R2 (additivity of marginals). Sum over blocks 1..31 of B_l / KL(A) in [.85, 1.35]. Odds .65.
R3 (type). Median of B_m/s_m over attention groups >= 1.5 times the median over MLP groups. Odds .60.
R4 (instability of K0 for a coherent loss, original model alone). Thinning the MLP writers of blocks 1..n-1 by .36:
   K0 / sum of singles >= 2.5, superposition of the singles / sum in [1.2, 2.6]; and the THINNED network (every
   group's output times .64) has a KL under .15 nat. REFUTED by any of the three. Odds .55.
Needs: one CPU chain on SmolLM2 (original and the coded weights on disk).
