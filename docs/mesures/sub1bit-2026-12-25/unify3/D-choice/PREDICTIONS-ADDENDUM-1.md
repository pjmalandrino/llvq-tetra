# D-choice: addendum 1 to the sealed predictions (bundles; written before any row of `bulk.csv` is read)

Seen before this addendum: everything listed in PREDICTIONS.md, the results of P1 to P3 (my scripts `checks/p1.py`,
`p2.py`, `p3.py`, which read `audit.csv`, `proxy.csv`, `proxy_pairs.csv`, `candidates.csv`, `ranking.csv`,
`causal.csv`), the code `third.py` and `PLAN3.md`, the header line of `bulk.csv`, and the report's table of V3
(median gains on new examples by method for 8 moves, 64 moves, 64 moves three times). Not seen: any row of
`bulk.csv`, in particular no value of `pred_gain` (the diagonal forecast: the sum of the single predicted gains of
the moves taken together) nor of `cal_gain` (the gain realised on the selection lot itself).

Claim under test (note, section on bundles): moves chosen one by one for a favourable slope all draw on the same
error of the anchor, so their tangent logits have positive Fisher covariances and the diagonal forecast overstates
the bundle, the more so the larger the bundle. On the SAME lot the slope has no sampling error, so the ratio
`cal_gain / pred_gain` isolates what a diagonal forecast leaves out (cross terms, and the error of a diagonal
Fisher read from one sampled class an example).

## P4 (the second reader's `bulk.csv`, V3, turn 1; arrays on disk)
- P4a. Method `fisher`: the ratio `cal_gain / pred_gain` is lower at budget 64 than at budget 8 on at least 12 of
  the 16 seeds. Odds .70. Kill: 8 seeds or fewer.
- P4b. Method `fisher`, budget 64: the median ratio is at most .80. Odds .65. Kill: above .95 (then the diagonal
  forecast is right for 64 simultaneous moves and cross terms need not be kept at that size).
- P4c. Method `linear` (slope only, no cost): its median ratio at budget 64 is below the `fisher` ratio at
  budget 64. Odds .85. Kill: above it.
- P4d. Method `flux` (stream target, a quadratic local objective whose forecast contains its own diagonal cost):
  no prediction on the ratio (its forecast is in another currency); reported only.
