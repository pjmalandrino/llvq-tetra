# Lead E (attention): fourth sealed file. The GPTQ gain is EVEN in the gap (disk only)

Written while the GPTQ pass waits for the CPU lock. Seen: M1's table for the attention kappa at s = 1 and at first
order (median -.028 and +.0066 on the 0.6B's GPTQ arm; 81 % and 41 % negative), the names of the variables of
`theory10/direction/d/q_g3i0.npz` (d, e, G_s, e_s for s = 1, -1, .25, -.25). Not seen: any value at s = -1 or +-.25 for an
attention group; any <I, d>.

Derivation (PREDICTIONS-3, note 6b): under a calibrated coder the logits' shrink exists only off the calibration
stream and grows as the SQUARE of the gap, so the pattern part of the interaction is a level, even in s (the stream
is h + s d), while the original response G_s is odd. Then kappa(s) = kappa_first_order + c s with c < 0: the gain at
s = 1 is a LOSS at s = -1, and it is four times smaller at s = +-.25. Under rounding the shrink is the same at both
streams, the pattern part is an increment, odd in s, and kappa does not change sign with s.

Lines, attention groups (27), token-normalised sums, arrays `theory10/direction/d/` (needs: arrays on disk):
- D1. GPTQ (q_g3i0 and b_g3i0): kappa(-1) > kappa(+1) in at least 22 groups of 27 on each arm, and kappa(-1) > 0 in at
  least 20. Kill: kappa(-1) <= kappa(+1) in more than half the groups of either arm.
- D2. GPTQ: the odd part of kappa is linear in s: the median over groups of [kappa(1) - kappa(-1)] / [kappa(.25) - kappa(-.25)] is in
  [2.5, 6] (4 if exactly linear). Kill: under 1.5 or above 10.
- D3. GPTQ: the interaction's part along d is even: <I(-1), d> has the sign of <I(+1), d> in at least 20 groups of 27
  (I(s) = e_s - e), while <G_-1, d> has the sign opposite to <G_1, d> in at least 25. Kill: same sign in under 14.
- D4. Rounding (q_r3, b_r4): kappa(-1) and kappa(+1) have the same sign in at least 22 groups of 27, and
  |kappa(1) - kappa(-1)| is under half of |kappa(1) + kappa(-1)| (median). Kill: opposite signs in more than half.
- D5. MLPs under GPTQ, control: kappa(-1) and kappa(+1) have the same sign in at least 25 of 27 (no level term there).
