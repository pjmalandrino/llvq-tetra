# Departure 1 of the level and gap decomposition, written by the main session after the sealed reader ran (2026-12-31)

**Fact.** The sealed line C0 FAILS. Three of its four parts pass: closure on L(1) (mean .003 of |gap|, rms a window .063),
the partial closures at T = .25, .5, .75 (.001, .001, .004), and the halving of every panel for G, D, K_head, K_norm and
K_act (.001, .001, .000, .012, .013 of |gap|). The fourth fails on two terms: K_qk moves by .139 and K_att by .142 of |gap|
(limit .05). By the seal, "nothing below is read": no sealed verdict exists for D1 to D3 nor for H1 to H3.

**Where the failure sits** (my recount, `mainsession-2026-12-31/level_recount.py`). On one of the 4 control windows K_qk
moves by +.232 nat and K_att by -.261 nat when the panels are halved. Their SUM moves by .003 of |gap| in the mean, and the
sum of the seven terms by .002. So the split between the two attention curvatures is not resolved by the quadrature on
that window; the five other terms and the attention total are.

**What I do, and its status.** Decided AFTER seeing the table, so it is a post hoc reading and is named so wherever used.
- D1 to D3 use I_D, the level and the gap only. Each of those passes every part of C0. I give their amounts as an UNSEALED
  reading, with the sealed thresholds beside them, and no sentence says "the sealed line holds".
- K_qk and K_att are given only as their sum, "attention curvature".
- Stage `axes` is NOT run under this seal. If the norms' shares of the gap are wanted, a second seal is written first, with
  the attention curvature as one term and the halving control kept at .05.
- A path-free check is proposed beside this file's journal point, because the split between G and D belongs to the diagonal
  path: on a path where the gates move one at a time, I_D is zero by construction.
