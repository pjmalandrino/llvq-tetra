# B-closure: sealed predictions, stage 1

Written after reading: unify3/COMMON.md, unify2/SYNTHESIS.md, unify2/DOSSIER.md, unify2/M2/NOTE.md, journal points
222, 223, 226, 232, 236, 239, 240, 252, the CODE of duel/ (arm.py, laws.py, lab.py), theory10/ladder (blib.py,
geo.py, law.py), M2's scripts c1, c3, c6, and the HEADERS (keys, shapes) of duel/windows/*.npz and tetra4b/full/*.npz.
No VALUE of any array read. What I know from the texts and may not claim as predicted: on the 4B the plain sum is
+57.6 to +65.4 % on the seven allocations (so times the sealed set's constant it is within about 3 %), Spearman
.964; on the six ladder containers the plain sum times 1.135 is at 4.7 %; M2's printed medians (A = -.136 on the
0.6B at .5 b/w, gamma .96).

Notation. Groups k = 0..2N-1 (attention, MLP of each block), block l = k // 2. s_k(o): KL of group k coded alone
with option o. A candidate c gives one option a group. Scalar closure: R' = ghat R + S, ghat the coded block's
gain on the inherited gap, S its source.

## On disk (no run)

B1 (4B, seven allocations, level and ranking; arrays: tetra4b/full/singles_validation.npz, PICKS.npz, joints.npz).
Closure ST1: KL(c) = sum_k s_k(c_k) (1 - tau)^(number of Tetra-coded matrices among the 72 after k in depth order),
tau read on the SEALED allocation alone (its joint is the existing model's). Rival: KL(c) = c0 sum_k s_k(c_k), c0
read on the sealed allocation alone. On the six other allocations:
  PREDICTED: no separation. |MAE(ST1) - MAE(rival)| <= 1.0 point of KL error; both Spearman over the seven within
  .05 of each other. This is a predicted NEGATIVE for the closure on this object.
  REFUTED (good news) if ST1's MAE is lower than the rival's by more than 1.0 point. My odds for the negative: .75.

B2 (21 duel arms, two models, class constants carried ACROSS models; arrays: unify2/M2/c1_block_terms.npz,
duel/windows/pred_*.npz, truth_*.npz joint only).
Closure SC: R_N = sum_l Q_l prod_(j>l) (gamma_ref_j + A_C), KL = lam_M R_N; gamma_ref as M2 (the model's low-damage
arms, the arm left out), lam_M = 3.305, 2.964 (M2's); A_C = iota_C (1 - geometric mean of gamma_ref over blocks
5..n-3), iota_C = median over the OTHER model's arms of class C of A/(1 - gamma) with A = median over blocks 5..n-3
of (RI + PI + CI)/R. Classes: container; GPTQ independent 3 bits; GPTQ sequential 3 bits; rounding 3 bits; 4 bits
and more. Rival: KL = c_C x plain sum, c_C = median over the OTHER model's arms of class C of joint / plain sum.
  PREDICTED: the rival wins. MAE(rival) in [4, 12] %, MAE(SC) in [10, 35] %, and MAE(SC) > MAE(rival).
  REFUTED if MAE(SC) <= MAE(rival). My odds for the negative: .75.

## On CPU (one pass family: original Qwen3-0.6B-Base and coded weights on disk, 8 validation windows of 512)

Bench: as duel/ (block 0's attention original, position 0 restored after every group, KL on positions 1::4), 8
validation windows of 512 tokens, CPU. Anchor A: the .5 b/w container theory10/chen/w/q_n0.5 in every group but
group 0. KL(.) is the joint KL to the original on these windows.

B3 (RANKING of single-group moves at an existing compressed model). For m = 1..55: B_m = KL(A) - KL(A with group m
restored to the original); s_m = single KL of the container's group m in the original network, same windows.
The closure says B_m / s_m = (readout ratio) x prod over the blocks after m of (ghat_j / gamma_j): the plain sum
over-ranks EARLY groups, by the lost response of everything coded after them.
  (a) PREDICTED: least-squares slope of ln(B_m / s_m) on the block index m // 2, over the groups with B_m > 0 and
      s_m > 0: +.15 per block, line [+.07, +.25]. REFUTED under +.04 or above +.30. Odds .55.
  (b) PREDICTED: Spearman(B_m, s_m exp(.15 (m // 2))) - Spearman(B_m, s_m) >= +.10 over the 55 groups.
      REFUTED if <= 0. Odds .55.

B4 (an ALLOCATION fact). KL(container on blocks 14..27 only, original on blocks 0..13) / KL(A) >= .80, and it
exceeds the plain sum's share (sum of s_m over blocks 14..27) / (sum over all) by at least .15.
  REFUTED if the ratio is under .70 or exceeds the plain-sum share by less than .05. Odds .50.
  (The closure's own number for this ratio, from truth_q_n0.5.npz, will be added in stage 2 before the run.)

B5 (amplitude matching; the test of the two-moment closure's source term (a - q) g). Premise: the anchor's stream
is thinned: a = 1 - <hhat, h>/|h|^2 pooled over tokens (position 0 out) at the input of the last block >= .10.
For the 36 groups of blocks 10..27, sigma_m = pooled <hhat_m, h_m>/|h_m|^2 (ONE scalar a group):
  PREDICTED: KL(A with group m := sigma_m x original group) < KL(A with group m := original group) on at least 60 %
  of the 36 groups, and the sum over the 36 of the difference is positive. That is: in a thinned stream the best
  option for a group is NOT the most faithful one.
  REFUTED if under 50 % of the groups, or the summed difference <= 0, or the premise fails (a < .05). Odds .50.

What each needs: B1, B2 arrays on disk. B3, B4, B5 the original 0.6B and the coded weights theory10/chen/w/q_n0.5
on CPU (lock unify3/CPU-MODEL), no download, no GPU, validation windows only.
