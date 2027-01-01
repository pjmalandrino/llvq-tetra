# PREDICTIONS (frozen before synth2/memory.csv, synth2/d/*.npz, *.npy or any per-group column is opened)
Seen before this file, so NOT claimed as predictions: every median and rms quoted in synth/NOTES.md, synth2/NOTES.md and synth2/PREDICT-*.md, in particular: c nearly coder-independent at the common displacement on five coders (sd .027); lam of the GPTQ MLPs 1.78 against 1.82 for rounding there; medians on own streams (attention, MLP) c and energy of rtn2 .055/.29 .045/.82, rtn3 .226/1.061 .178/.861, rtn4 .769/1.157 .78/1.092, gptqh8 .396/1.329 .327/1.423; true attention energy 1.47 against 1.02 in v3 on gptqh8; the pre-norm overlap ranks groups at .77 to .89 and is too high as a level (+.11 to +.42). The header of memory.csv was seen, no row.
Notation: r2 = |eps'|^2/|eps|^2; c = <eps,eps'>/|eps|^2; rho = c/sqrt(r2); kappa = (r2 - c^2)/(1 - c^2), so r2 = c^2 + kappa(1 - c^2). n1, n2 = input overlaps of cN.py. k0(n) = 1 - arccos(n)/pi.
Rows: trained 0.6B unless said; "common" = common displacement, scale 1.
| # | prediction | line | from | my probability |
|---|---|---|---|---|
| P1 | c is coder-independent, GPTQ included (MLP, common): c of gptqh8 minus c of rtn3 | rms <= .06; refuted over .10 | DERIVE 1, c = 1/s. Weak: lam was seen | .85 |
| P2 | r and rho are NOT: MLP, common, six coders (rtn3, rtn4, gaus, neurons, product, gptqh8). Median over groups of the sd across coders of ln r and of ln rho, over that of ln c | ln r >= 1.5 times, ln rho >= 1.2 times; refuted if both under 1 | DERIVE 1 and 4 | .65 |
| P3a | energy orders by the coder's S (MLP, common): GPTQ over rounding, median ratio of r2 | in [1.3, 2.5]; refuted under 1.1 | S = (H + damping)^-1 prices the displacement dear | .7 |
| P3b | same, whole-neuron deletion over rounding | under .9 | error follows what the block reads | .65 |
| P3c | same, weight noise and 4 bits over 3 bits | each within [.9, 1.1] | all near isotropic, first order in the weight error | .7 |
| P4 | form of the energy across the scales .25 to 4 of the own displacement, ONE constant a group fitted by least squares on r2: r2 = c^2 + kappa(1 - c^2) against r2 = 1 + nu a (a energy-weighted) | rms error of the nu form >= 1.5 times that of the kappa form, MLP, on at least 5 of the 8 arms; attention >= 1.2 times on at least 5 | the energy is bounded, 1 + nu a is not | .75 |
| P5 | same comparison inside one displacement, over the ten deciles of a (own, scale 1) | >= 1.5 times on at least 5 of 8 arms, both kinds | same | .65 |
| P6a | attention: Spearman over groups of r2 (rtn3, common) with the block's own output energy ratio abs(g')^2/abs(g)^2 | >= .6; refuted under .3 | the pattern factor is common to both | .6 |
| P6b | MLP, rtn3, common: r2 above the block's own output energy ratio | in at least 80 % of the groups | an isotropic coder pays the whole displacement, a trained map reads little of it | .7 |
| P7 | attention energy is not monotone in the damage: over scales .25 to 4 (rtn4, rtn3, gptqh8, own), the median r2 has an interior or first-half maximum over 1.1 and is lower at scale 4 | on 2 of 3 arms | sink releases mass first (energy up), then the pattern flattens and contents decohere | .6 |
| P8a | MLP: the tangent-kernel formula cT = (2 n2 + n1^2 k0(n1))/3 has smaller rms against measured c than n12, for rtn3, rtn4, gaus, on own, common, isotropic | 9 of 9 cells | DERIVE 2 | .75 |
| P8b | its bias is positive but at most half of that of n12 (same cells) | on 7 of 9 | the subtraction of the explained part is not in cT | .4 |
| P9 | MLP: c = n1^m with m fitted on the common rows predicts the isotropic rows (rtn3) better than 1/(1 + lam a) with lam fitted there | rms ratio under .8 | the turn is the right abscissa, a is not | .6 |
| P10 | MLP, rtn3, own and common: median of ln c / ln n1 | in [2, 3.5] | each term is a product of two or three overlaps | .6 |
| P11 | random twin R, rtn3, own scale 1: median r2 of the MLPs in [.85, 1.15], of attention in [.85, 1.25]; lam_arm in [.4, 1.2] | three sub-lines | the norm conserves energy when nothing is aligned; lam = 1/2 to about 1 | .6 each |
| P12 | assembled truth: rms over groups of ln(r2 predicted / r2 true): r2 read on the single group against v3's 1 + nu a formula. Attention, all T arms | the formula's rms at least 1.5 times the reading's on 6 of 8 arms | most of the located failure is the FORM 1 + nu a, not the reading | .65 |
| P13 | small displacement: (1 - c) at scale .5 over (1 - c) at .25, rtn4, median | in [2.3, 4] | quadratic in the turn, less the linear part along h | .6 |
