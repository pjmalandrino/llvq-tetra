# Why Lost Response works: report (2027-01-01 01:18)

## Verdict
1. **The sign is derived, and it passed a test that could have killed it.** What saves the real network is that the coder's error, as a function of
   the input, moves AGAINST the original's answer. It is not the size of the error, and not "damage makes blocks answer less".
   Flip the sign of the error function (same clean error norm at every group and token): the saving becomes a loss.
   Fixed sources over live: **2.77 and 2.16 at +.5 and +.25, .53 and .30 at -.25 and -.5** (*measured*, 2 train windows, CPU, `mirror.out`).
   Pure removal of structure, no re-fit: 3.08, 2.13, .58, .41.
   What this test is worth: for small t, ln(ratio) is odd in t for ANY smooth error, since both networks start from the same first order. So M4
   is close to automatic. The information is the sign, and that it still holds at half dose. It kills "size" and "saturation", not every rival.
2. **Why removal has that sign.** A removed part is silent. Damage cannot corrupt it. Fixed sources subtract what it would have said on
   the clean text while the original, on the damaged stream, no longer says it. White noise of equal clean energy saves almost nothing: 1.16 against
   3.07 for the coder (*measured*, 1 window, `removal_w1.out`).
3. **The size is NOT derived.** It follows from one rate, the original network's amplification per unit of response, which is measured
   (`T/dose.npz`). With that rate the eight mirror ratios come out within 25 % (*computed*, post hoc, `gain_law.out`). Two choices made after the
   fact help it: the rate at dose .3, and the gain pooled over groups. With the plain mean of the gains the misses reach 56 %.
4. **Price.** S2, S3 and REP use a level dependence that is twice too steep. Repaired, with no fitted number, S2's slope predicts the six
   arms at .021 nat rms instead of .099. But the stored price closest to what is realised is **S1**, whose arm was never built.

## Predictions, all written before the numbers
| | result | outcome |
|---|---|---|
| P1 re-fit imitates the removed part under damage (J > 0) | 54 of 54 groups; cosine .22 MLP, .12 attention | held |
| P2 normal equations, ratio in [.95, 1.25] | .82 (.93 with the builder's token weight, post hoc) | **failed** |
| P3 clean errors add up, they do not cancel | coherence 1.10, above 1 on all windows | held |
| P4a energy recursion, isotropic errors | 1.52 for 1.74 | held |
| P4b same, coder's errors | 1.73 for 2.42, two of four miss 20 % | **failed** |
| P5 sum of slopes = 2 D | R .88 held; L .81, under the interval | half |
| P6 repaired price on six arms, ratio in [.5, 1.5] | five of six (.75 to 1.26; X 1.73), spread 2.3 and not under 2 | **missed**, not refuted |
| P7a, b removed part under damage | energy does not grow; cross term positive 54 of 54 | held |
| P7c its correlation with the clean one, MLP, in [.45, .85] | .35: it forgets more than I said | **missed** |
| P8 kept part corrects, removed part is noise | cosine gap -.01 and -.03 raw, +.04 and +.01 token-normalised | **failed** |
| P9 noise coder under 1.2 | 1.16 | held |
| P9 pure removal at full dose above 2 | 1.02 | **refuted as written** |
| M1 mirror, positive side | right sign, above both intervals (2.5 and 1.6) | **missed in size** |
| M2, M3, M4 negative side, pure removal, oddness | odd part 6 to 13 times the even part | held |

On P9: both pure-removal networks sit at 8.5 to 8.7 nat, near the ceiling. At half dose the same coder gives 3.08. I ran that after seeing 1.02.
P8 was my bridge to arXiv:2609.11716. It is down. I have no derived reconciliation with it.

## Derived, consistent, broken
- **Derived** (`DERIVATION.md`): the exact split of the local saving into a term odd in the error and a term even in it; the sign for removed
  structure, up to one cancellation; the sign of J at one group.
- **Only consistent**: one rate turning the response gain into a ratio of losses; S1 as the limit of additive joint loss.
- **Broken**: the size; the alignment of new errors with transported ones; energy as a stand-in for KL (REAL has more response energy than CUT
  and a lower loss). The low-rank transport story is at most second order.

## Price (`PRESCRIPTION.md`)
gain(h -> m) = w (1 - t) - s(h) (1 - t)^2, t = sqrt(s(m)/s(h)). In full: g'u + half the variance, agent 2's form, with u read at the
damaged input. Use it with R. Do not use it with L or REP as stored, their level is too high.
S1 with one scale (.53, fitted on F, so a diagnostic) leaves .009 nat on the arms. Agent `law/` found both figures separately.
**A tension I cannot resolve**: S1 predicts whole rebuilt arms best, and ranks single restorations inside a kind not at all (-.22, +.07, -.05, point 417).
A rebuild re-fits what follows, a restoration does not. That would explain it. It is not tested. And no arm was ever chosen by S1 alone, so S1 has
not yet been flattered on its own optimum and then corrected.

## The experiment that would make it a finding
**Equal error, opposite ranking.** Two coders with the same clean error energy at every group: the real one, and white noise. Read the sum of the
55 solo losses and the joint loss of each, plus the mirrors at +-.5, 16 windows.
- My derivation: noise is CHEAPER alone and DEARER together. Joint over sum of solos about 1.2 for the coder (known), above 2 for noise.
- Rival: near-additivity belongs to the network or to the size of the error. Then both ratios are about 1.2.
- First sign, 1 window: noise .40 against 1.03 with no response at all, then 2.65 against 2.15 live.
- Cost: about 6 minutes of Mac GPU on the .5 b/w container, 12 with the .970 one (*estimated* from F, S and W run times). No launcher written.
- Why it matters for AutoQuant: an isolated price would prefer rounding error to removal at equal solo KL, and the built model would disagree.

## Limits and departures
- First round on 1 window, not the 2 announced: the load stayed at 8 to 9.5. Mirror on 2 windows, train split. No brackets.
- .5 b/w container only. Nothing here was measured on the .970 one.
- Mirror coders are counterfactual functions, not codable weights.
- **I broke the load rule once**: `mirror.py` started at load 8.7 and ran three minutes before I paused it. It was resumed by a script at load under 7.
- Arm results on F were used for P6 and the price comparison, never to choose a rule. The .53 scale is fitted on F.
- Novelty of the mirror test: not searched.

Files: `HYPOTHESES.md`, `HYPOTHESES-2.md` (hashed 00:53:40 and 00:58:12), `check_stored`, `check_price`, `price_posthoc`, `removal` (`removal_w1.out`),
`read_removal`, `mirror`, `gain_law` (`.py`, `.out`, `.npz`).
