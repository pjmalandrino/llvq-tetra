# B-closure: sealed predictions, stage 2 (before the CPU run; after the disk numbers)

Read since stage 1 (cb84c6a5): the VALUES of duel/windows/truth_*.npz (BL) and pred_*.npz (s), unify2/M2/
c1_block_terms.npz, tetra4b/full/*.npz (disk/b1_4b.txt, b2_cross.txt, d1_terms.txt, d2_stage2.txt), and one SMOKE
run of cpu_exp.py on 2 validation windows of 64 tokens (code check; I saw there a pooled amplitude deficit of .15
to .4 along depth, kappa .4 to .6, and a correlation .93 between the first-order gradient and the true change of
KL of single-group restorations). Verdicts already in: B1 FAILS (ST1 22.9 % for the rival's 1.85 %: the closure as
sealed is far WORSE, not "not separated"); B2 holds in substance (closure 24.0 %, rival 12.8 %, rival's clause
[4, 12] missed by .8).
Stage 1's B3 (a) used M2's A = -.136 as the whole gain shift; the block arrays say the net shift is -.055 and the
local benefit is far from Q. I expect B3 (a) and (b) to FAIL as written. The lines below are the closure's own
numbers, from disk, frozen before any pass of the real run.

Bench: as stage 1 (Qwen3-0.6B-Base, anchor A = container .5 b/w, 8 validation windows of 512). The closure numbers
come from 32 windows of 1,024 (duel/windows/truth_q_n0.5.npz), the truth from 8 windows of 512.
B_l = KL(A) - KL(A with BLOCK l original), l = 1..27. s_l = sum of the two single KLs of block l's groups.
Closure E (energy, read on the anchor): B_l^E = lam_A (Rout_l - gam_l R_l) prod_(j>l) geff_j, lam_A = KL(A)/R_end.
Table in disk/d2_stage2.txt: median B_l^E / s_l = .11, sum_l B_l^E = .20 KL(A), top five {1, 20, 21, 22, 27}.

S2-a (sub-additivity of marginal damage). sum over l = 1..27 of B_l / KL(A) in [.10, .45] (closure .20; the plain
     sum's singles add to .80 of the joint). REFUTED above .60. Odds .55.
S2-b. Median over blocks 2..26 of B_l / s_l <= .35 (closure .11). REFUTED above .50. Odds .55.
S2-c (RANKING, blocks). Spearman(B_l, B_l^E) > Spearman(B_l, s_l) over l = 1..27. REFUTED if lower. Odds .45.
S2-d (allocation). KL(container on blocks 14..27 only) / KL(A) in [.65, .81] (closure .727; plain-sum share .559).
     And [KL(blocks 0..13 only) + KL(blocks 14..27 only)] / KL(A) >= 1.15 (closure 1.40 in gap energy).
     REFUTED outside [.60, .86], or if the sum of halves is under 1.0. Odds .50.
S2-e (RANKING, groups, the criterion's rivals at one anchor). Over the 55 single-group restorations, with
     P_sum = s_m (plain sum), P_E = -dR_m prod_(j>m) geffR_j, P_T = -dT_m prod_(j>m) geffT_j (dR, dT: change of the
     gap energy and of the ANGULAR gap energy right after the group, read on the anchor's stream with one
     evaluation of the alternative group; geff = (state after - clean source)/state before, read on the anchor),
     P_grad = -<grad of KL at the anchor's stream, change of the stream> (one backward pass of the anchor):
     (i) P_grad ranks best: Spearman(B, P_grad) >= .85 and above the three others. Odds .65.
     (ii) Spearman(B, P_T) >= Spearman(B, P_sum) + .10. Odds .45.
     (iii) Spearman(B, P_T) >= Spearman(B, P_E). Odds .60.
     REFUTED each by its own inequality.
S2-f (second model, only if the lock and the clock allow: SmolLM2-360M, container theory10/e1/keep/s_n0.5.tar.gz).
     The closure's block benefits are NEGATIVE on blocks 28..31 (-.03, -.05, -.03, -.01 nat) where the single KLs
     are the largest of the model (.09 to .20). PREDICTED: for at least two of these four blocks, restoring the
     block to the original improves KL(A) by less than 25 % of its single KL. REFUTED if all four improve it by
     more than 50 % of their single KL. Odds .50.
Needs: S2-a to S2-e the same CPU run as B3 to B5. S2-f a second CPU run (SmolLM2, weights on disk in a tar).
