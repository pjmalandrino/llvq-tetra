# What price the theory prescribes (provisional, 2027-01-01 01:08; HYPOTHESES.md and -2.md hashed before the numbers)

## Answer
1. Price a MOVE, not a restoration, and do not multiply an in-place slope by S1's curve. That formula (S2, S3, REP) is twice too steep.
2. With a slope w_i available, use, with no fitted number, t = sqrt(s_i(m) / s_i(h)) and s_i the isolated KL:

   **gain_i(h -> m) = w_i (1 - t) - s_i(h) (1 - t)^2**

   As a cost table for the existing solver: **P_i(m) = s_i(m) + (w_i - 2 s_i(h)) t**.
3. This form is only as good as the level of w_i. It works with R (*computed*, `check_price.out`: rms .021 nat over six arms, .099 for S2's
   formula). It does NOT work with L as stored (rms .092): L is 37 % high in KL (M2/RESULT.md), and w - 2s is a small difference.
4. Without the assembled model, the price closest to the prescription is **S1 itself**, not S3 nor REP. Scale irrelevant to the choice.
   One scale on S1 leaves .009 nat over the six arms (`price_posthoc.out`; agent `law/` finds the same number independently).
   The S1 arm was never built. It is the test I would run first on the present menu (40 min, `prices/alloc_S1.json`).

## Derivation in six lines
Let D(x) be the KL of the built model, p the original, q the state at h, u_i(m) the change of group i's output AT THE DAMAGED INPUT it reads.
(1) Exact: D(h) - D(m) = (q - p)' delta - D(q || q_m). First term linear in the move, second always a loss.
(2) Linear logits: = g_i' u_i - (1/2) Var_q(T_i u_i), g_i read at the DAMAGED state. At the clean state g_i = 0: no slope exists there.
(3) ASSUMED: the error at level m is t times the error at h. Then the linear term scales as (1 - t), the variance as (1 - t)^2, and
    isolated KL as t^2. That gives the formula. S2's (1 - t^2) has slope 2 w where the truth has w.
(4) ASSUMED: own curvature in place = own isolated KL. Good from block 3 or 4 on, wrong in block 0 (M2/IDENTITY.md).
(5) Lost Response makes the joint loss nearly additive (real / sum of solos 1.20 at .5 b/w, .67 at .970). If D = K sum_i s_i after each
    rebuild, the price of a move is K (s_i(h) - s_i(m)): S1. This is the limit w_i = 2 s_i(h) of the formula, K left free.
(6) The re-fit of `o` and `down`. If it minimised the KL, the envelope theorem would let us freeze it: first-order price unchanged. It
    minimises a local stream error instead, so the slope must be read on RE-FITTED weights. Hence R on the isolated cells votes wrong
    and R on HAND votes right (agent 2's block 0 / block 27 table). Here the theory says where to read, not how large the term is.

## Term by term
| price | state the slope is read on | level dependence | own curvature | re-fit | verdict |
|---|---|---|---|---|---|
| S1 | none (clean) | exact, isolated | inside (it is the whole price) | on the clean stream | right limit if the joint loss is additive; best on the arms |
| S3 (L) | predicted, isolated weights | (1 - t^2), wrong | missing | missing | two errors, same sign, and a level 37 % high |
| REP | predicted, virtually re-fitted | (1 - t^2), wrong | missing | yes | right state, wrong formula, level too high |
| S2 (R) | real HAND | (1 - t^2), wrong | missing | yes | right slope; repaired by the formula above |
| agent 2's g'u + (1/2) Var | predicted | exact: the actual u_i(m) | yes | if u is taken after it | **this is the prescription in full** |

## What is missing from every existing price
- u_i(m) at the damaged input. It contains, beyond the clean error, the response the group gets back with its bits. Giving a group more
  structure returns its answer to upstream damage, and that answer is a cost: 2 |a| |DF|^2 (DERIVATION.md). No stored price charges it.
- The curvature, which only matters through (1 - t)^2 for moves, and through the level.
- Agent 2's formula with g on the predicted state needs no assembled model. Its weak point is the predicted level, not the formula.

## For the selector tonight
- Cheapest consistent change: keep S1 as base; if an in-place slope is used, put it in the formula of point 2, never in S2's.
- Do not expect much from it on this menu: the repaired price moves the level of the prediction more than the choice.
- Do not put L or REP in the formula of point 2 without first correcting their level.

## Warning for a solver (added 01:18; the table rises with bits in 2 groups of 84 with R)
The cost table of point 2 is not always decreasing in bits: where w_i < 2 s_i(h) (1 - t), more bits cost more under it. That is the formula speaking
(restoring a group can hurt, as 12 of 84 did in `X/`), but it also happens when w_i is just noisy. Let the solver choose the cheaper level; do
not force monotonicity. And do not read point 2 as an improvement already shown: it was tested on six arms that were read before.
