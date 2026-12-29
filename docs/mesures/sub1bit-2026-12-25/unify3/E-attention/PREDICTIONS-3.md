# Lead E (attention): third sealed file. The sign under rounding, the flip under GPTQ, the part along the gap

Asked by the main session at 22:23 (journal 257). Disclosed, already seen when writing: M1's table (same arrays as the
main session's recount: attention kappa +.040 rounding 3 bits, -.028 GPTQ 3 bits on the 0.6B, 41 % negative at first
order for 81 % at the real gap), the main session's three facts (the part along the gap +.0047 under GPTQ, no sign
under rounding), the whole log of my pass on the 1.0 b/w container, and the FIRST THREE groups of my pass on the 0.6B
rounding 3 bits (kappa .041, .042, .034, of which the pattern part .043, .037, .035; slope of the coded logits on the
original ones .968, .972, .951). Not seen: any GPTQ pass, any slope at the displaced stream, the field T below.

Derivation (note, section 6b). With a head norm a coder acts on the DIRECTIONS of q and k: lhat = (1 - lam) l + noise,
lam = 1 - cq ck. To first order in lam the pattern error is a readout of ONE field of the ORIGINAL group, the derivative
of each head's output with respect to its inverse temperature, T_a(x)_t = O_a V_a Cov_{A_t}(x_s, l_ts):
    E_pat(x) = - sum_a lam_a(x) T_a(x) + zero-mean noise.
White coder (rounding): lam is the same at the clean and at the displaced stream, so I_pat = -lam (T(x') - T(x)): the
coded pattern answers the gap less, a lost response. Calibrated coder (GPTQ): the error of q and k is pushed out of
the calibration inputs, lam ~ 0 on the clean stream and lam' > 0 on the displaced one (the gap is off the calibration
set), growing as the square of the gap: I_pat = -lam' T(x'), a LEVEL, not an increment. The gap itself flattens the
original pattern (it rotates queries and keys under the same norm): G_pat ~ -mu T. So I_pat is along +G: a GAINED
response; and it is a multiple of the head's own temperature field, which is not in the span of G: if T is opposed
to the gap, the interaction has a part along the gap.

Lines. Needs: one CPU pass a model and arm (8 train windows of 512, position 0 restored, block 0's attention original):
0.6B with rounding 3 bits (step x1) and with the independent GPTQ 3 bits of `shuffle/w/q_g3i0`.
- C1 (where the shrink is). Per block, lam = 1 - the pattern-weighted slope of the coded logits on the original ones
  (median over heads), at the clean stream and at the displaced one. GPTQ: lam(displaced) > lam(clean) in at least
  22 blocks of 27, and median lam(clean) under half of rounding's median lam(clean). Rounding: the ratio
  lam(displaced)/lam(clean) has a median in [.7, 1.4]. Kill: GPTQ's lam larger on the clean stream in 14 blocks or
  more; or rounding's ratio outside [.5, 2].
- C2 (where the sign is). GPTQ: kappa_pat < 0 in at least 20 groups of 27, and the writer part (o and v together) has a
  median kappa of -.005 or more. Kill: kappa_pat >= 0 in more than half the groups.
- C3 (the size, group by group). The prediction I_pat ~ -[sum_a lam_a(x') T_a(x') - sum_a lam_a(x) T_a(x)], with lam_a read on the
  logits of each stream, gives kappa_pat: same sign in at least 80 % of the 27 groups on each arm, Spearman rank at
  least .6 on each arm, median of predicted over measured in [.5, 1.5]. Kill: rank under .3 or sign agreement under
  60 % on either arm.
- C4 (the part along the gap). GPTQ: <I_pat, d>/|d|^2 > 0 in at least 20 groups of 27 and the pattern part carries at
  least 60 % of the group's <I, d>/|d|^2 (median). The prediction of C3 gives its sign in at least 80 % of groups.
  Kill: the pattern part carries under 30 % of it (then the part along the gap is the writer's, and my reading is
  wrong).
- C5 (the direction). On both arms the gap flattens the original pattern: the slope of the displaced logits on the
  clean ones is under 1 in at least 24 blocks; and <T(x'), G> < 0 in at least 22 groups of 27. Kill: under 14.
- C6 (no head norm). SmolLM2-360M, rounding 3 bits: the same prediction of C3 with lam read on the logits gives a
  pattern lost response under a third of the 0.6B's (median kappa_pat under .013). Kill: above .03. Odds .5.
