# CHECK: predictions against synth2/d (scripts TOY/check.py, check2.py, posthoc_t.py; logs beside them)
Hashes in PREDICTIONS.sha256, clock in clock.txt. 27 MLP and 27 attention groups, one model, one seed.
| # | measured | verdict |
|---|---|---|
| P1 c of GPTQ equals c of rounding (MLP, same displacement) | rms .009, median +.002 | HELD (line .06) |
| P2 ln r at least 1.5, ln rho at least 1.2 times ln c, six coders | 1.01; 1.51 | first MISSED, second HELD. Post hoc, without the two 1-bit coders: 4.9 and 5.2 |
| P3a energy, GPTQ over rounding | 1.396 | HELD |
| P3b whole-neuron deletion under .9 of rounding | 1.09 | REFUTED |
| P3c weight noise, 4 bits over 3 bits | .99, 1.01 | HELD |
| P4 kappa constant over scales beats 1 + nu a | 0 arms of 8; on MLPs its rms is 1.3 to 3.6 times larger (median group) | REFUTED. r2 at 4 times the displacement reaches 2 to 7: not bounded by my form |
| P5 same inside one displacement, at least 1.5 times, both kinds | attention 5 of 8, MLP 3 of 8 | REFUTED as written (attention alone holds) |
| P6a attention r2 ranked by the block's own output energy | Spearman -.09 | REFUTED |
| P6b MLP r2 above the block's own output energy in 80 % | 30 % | REFUTED |
| P7 attention energy peaks then falls | rtn3, rtn4, gptqh8 all rise up to scale 4 | REFUTED (it falls on rtn2 only) |
| P8a tangent-kernel formula beats n12 | 7 of the 7 cells on disk (rtn3 common = own, rtn3 isotropic not measured) | HELD on what exists |
| P8b its bias at most half of n12's, positive | 4 of 7 | REFUTED as written. Isotropic: bias -.005, -.007 |
| P9 c = n1^m transfers to isotropic better than the lam curve | rms .078 against .292 (m 2.96) | HELD |
| P10 ln c / ln n1 in [2, 3.5], rtn3 | 2.75 | HELD |
| P11 random twin R | r2 MLP 1.034, attention 1.045 HELD; lam_arm 2.15 REFUTED (line .4 to 1.2) | 2 of 3 |
| P12 r2 READ on the single group beats 1 + nu a on the assembled truth, attention | 6 of 8 arms by 1.5 or more; hybrid: true 1.467, read 1.329, formula 1.018 | HELD |
| P13 (1-c) at .5 over .25, rtn4 | attention 3.01, MLP 2.45 | HELD |
| Q1 twin R, formula cT, MLP | rms .018 against .073 (own only on disk; c is about .03 there, so an easy test) | HELD, weak |
| Q2 twin G | r2 1.29 MLP, 1.23 attention (lines 1.1, 1.15) | REFUTED on energy; overlap part not on disk |
| Q3 twin G, lam at small a in [.5, .9] | .61 (48 rows) | HELD |
| Q4 c = n1^2.96, frozen exponent, rtn2 and gptqh8 | rms .056, .089 against .130, .135 for a fitted lam | HELD. Fails on the 1-bit arms: .25, .27 (exponent 6.5 there) |
| Q5 same on attention, transfer to isotropic, rtn4 | .056 against .116 (m 4.3) | HELD |
| F1 to F3, A1 to A3 (PREDICTIONS-3) | not on disk at the time of writing | OPEN |
Tautologies to keep apart: gptqh8 and rtn3 have the same attention coder, so their equality at one displacement is a control; the exact algebra kappa <-> r2 predicts nothing by itself.
Post hoc: inside one displacement ONE constant r2 a group follows the deciles as well as kappa does, and better than 1 + nu a on all 8 arms (median rms, attention: .030 against .126 on 4 bits, .055 against .254 on the hybrid). Another agent reached the same diagnosis independently (synth2/NOTES.md, re-reading).
