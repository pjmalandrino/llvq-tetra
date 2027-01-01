# PREDICT-2, frozen Sun Dec 27 08:29:11 CET 2026, before mirror.py has run (meas.py is running, none of its output read beyond a 2-group plumbing check)
Verdict expected: the contraction lives entirely in the part of the inherited error that is EVEN in the weight error (second order), not in the first-order noise.
Derivation behind it: for the energy of group k fixed, the slope is linear in d. If upstream weight errors are symmetric and independent of dW_k, E[slope] = <G, E d>, and E d contains only even orders. So d_e = (d(+dW) + d(-dW))/2 must carry the sign, and d_o = (d(+dW) - d(-dW))/2 must give a slope of random sign.
Seen before (disk, groups_q.csv): odd slope over t is nearly the same at 4 and 3 bits (-2.1, -1.8 residual; -.7, -1.2 raw), consistent with second order. Not a prediction.
| line | prediction | range | P |
|---|---|---|---|
| E1 | even share of the slope, sum over the 27 MLPs, r3, r3's own raw energy | .8 to 1.2, with |d_e|^2 under .25 of |d|^2 | .75 |
| E2 | sign: slope(d_e) < 0 on 25 of 27 or more; slope(d_o) < 0 on 8 to 19 of 27 (r3 MLPs) | both | .65 |
| E3 | halving every weight error divides slope(d_e) by about 4 (ratio r3h/r3) | .20 to .33 | .8 |
| E4 | four random twins give the same slope(d_e) as r3 | ratio .75 to 1.33 each, median over MLPs | .75 |
| E5 | under GPTQ, attention: slope(d_e) on g3's own energy positive or over -.3 t; on r3's energy, same d, negative | both | .55 |
| E6 | origin of d_e: clean curvature C .4, interaction I .5, own second order O .1 of the slope (r3 MLPs) | C .2 to .7 | .45 |
| E7 | best combination of the clean writes (one number a group, "uniform attenuation") carries | .3 of slope(d_e), range .1 to .6 | .6 |
KILL: if the even share is under .5 on MLPs (r3), the account "second-order loss of signal" is dead and I say so.
