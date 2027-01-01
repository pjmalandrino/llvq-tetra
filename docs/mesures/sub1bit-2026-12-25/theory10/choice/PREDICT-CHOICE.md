# Forecasts for the choice experiment (lead D; written with LINES-CHOICE.md, before step 0)

What I know of this object when writing: the 1.0 b/w container of the 0.6B has a joint KL of 1.243 nat and deletes
.516 of the MLP units (mask/RESULTS.md, read today); nothing of the masked-only anchor, of any slope, cost or
swap on it. The noise law was read on the 4B only; rule R has never been run anywhere.

| id | forecast | odds | kill or note |
|---|---|---|---|
| C1 | the anchor's KL on EVALUATE is between .4 and 1.2 nat | .70 | |
| C2 | the gate says NO for single swaps at all six sites (more than 32 windows needed) | .90 | |
| C3 | lambda by split halves: median over sites between .3 and .9 | .65 | below .3: the lot is too small for any slope rule |
| C4 | step ratios: at every site at least 100 of the 512 swaps have t* > 1/2 on the lot (unshrunk), and the median t* of those is between .6 and 3 | .55 | |
| C5 | R's bundle size n* is between 16 and 256 at 4 sites of 6 or more | .50 | |
| C6 | F0 holds (noise law within [.35, 1.2], design effect within [.4, 2]) | .45 | at 1 nat chi2 is far above 2 KL; if it fails it fails HIGH (r > 1.2) |
| C7 | F1 holds (R acts on at least 2 sites, none harmful, mean change <= 0) | .50 | |
| C8 | G1, the forced unshrunk diagonal set, is harmful on at least 2 sites of 6 | .50 | |
| C9 | F2 holds at 4 sites of 6 | .45 | |
| C10 | F3' holds at 4 sites of 6 | .40 | |
| P-G1 | R's realised change is lower than G1's, interval excluding 0 | .40 | not separated .40, G1 lower .20 |
| P-FL | lower than the stream target's | .30 | not separated .35, FL lower .35 |
| P-PS | lower than the plain sum's | .60 | |
| P-CM | lower than the clean map's | .50 | |
| P-DG | lower than the guided direct measure's | .25 | not separated .45, DG lower .30 |
| P-DR | lower than the random direct measure's | .65 | |
| C11 | on EVALUATE the best set of the common list at a site lowers the KL by less than 3 % of L_A | .60 | a small stake: one MLP of 28, 512 swaps of about 1,500 |
| C12 | PS's second-order single damages correlate at .8 or more with the exact ones on 16 units | .60 | |

What each outcome would say. If P-DG goes to DG: at equal passes a handful of direct measures of cheaply ordered
sets is the method, and the local model's only use is to order. If R is not separated from G1 and G1 is never
harmful: on a pure-deletion anchor the moves are restorations (t* near 1 or above), nothing overshoots, and
shrinkage with verification costs passes for no gain. If FL wins: the stream target's lower noise (its n_0)
beats an exact but noisier direction at 32 windows, as on the second reader's V4 at 256 examples. If the gate is
wrong (a single swap would have been resolvable), the noise law is wrong low.
