
### 6.9 The second model: SmolLM2-360M, container .5 b/w (sealed R1 to R4 and S2-f; cpu_s/)

KL(A) = 3.078 nat; sum of the 63 singles 3.142 (factor .98 on these windows; 1.07 on the duel's). Class numbers,
medians from group 10 on: attention q .45, kappa .57, Y .48, r2 .99; MLP q .42, kappa .49, Y .54, r2 .47.

| | 0.6B | SmolLM2 |
|---|---|---|
| Spearman of the restoration benefit with the gradient at the anchor | .919 | .945 |
| with the single KL | -.103 | +.021 |
| with the energy scores (stream target, angle target, two closures) | -.13 to +.10 | -.26 to -.12 |
| share of the best 10's benefit: gradient, single KL, random | .97, .41, .47 | 1.00, .61, .28 |
| median B_m/s_m: attention, MLP | 3.07, .53 | 1.58, .29 |
| groups whose restoration RAISES the KL | 1 of 55 | 6 of 63 |
| sum of block benefits / KL(A); of group benefits | 1.09; 1.10 | .63; .67 |
| KL(second half only), KL(first half only), over KL(A) | .59, .54 | .57, .69 |
| K0 / KL(A); with the coherent scalars removed | 3.09; 1.06 | 2.84; 1.01 |
| thinned network with the container's q_k, over KL(A) | .19 | .18 |
| thinning of the MLP writers by .36: K0 / singles; superposition / singles | 5.29; 1.97 | 4.33; 2.04 |
| every group x .64 (thinned network), nat | .044 | .014 |
| gradient's level: sum of first-order benefits over the measured sum | 1.51 | 1.67 |

What carries over: the ranking by the gradient, the failure of the single KL and of the energy scores, the type
effect, the K0 instability and its cure, the cheap thinned network. What does not: the additivity of the marginal
benefits (1.09 on one model, .63 on the other), so "the joint is the sum of what each group costs in context" is
one model's fact. S2-f: the energy closure's negative benefits on SmolLM2's last four blocks are positive (.059,
.083, .101, .034 nat for single KLs of .10 to .18).
