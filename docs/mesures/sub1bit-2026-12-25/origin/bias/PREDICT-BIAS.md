# PREDICT-BIAS: joint KL after the correction (window median, 32 validation windows), sealed before any corrected run
Formula for variant (i), fixed from origin/pair/NOTE.md (there: share about .10; gain 11 % at Omega 1.0, 30 % at 1.7 to 2.1, 43 to 57 % at 3.2, 60 % at 3.8, 45 % at 6.0): gain = min(.60, 1.5 x share x Omega), share = offset energy over clean error energy pooled over the coded groups (each over hbar^2), Omega over all coded groups, both with the two halves of the train windows crossed (out/omega.json). A first formula written before I saw the references' shares (.55 (1 - exp(-(Omega-1)/1.2)) min(1, share/.10)) is given beside; it is not the sealed one.
| object | KL before | share | Omega | sealed gain (i) | sealed KL after (i) | first formula: gain, KL | my guess for (ii), KL after |
|---|---|---|---|---|---|---|---|
| q_n0.5 | 2.381 | .0030 | 2.48 | 1.1 % | 2.354 | 1.2 %, 2.353 | 2.26 (-5 %) |
| q_n1.0 | 1.225 | .0027 | 1.89 | .8 % | 1.216 | .8 %, 1.216 | 1.19 (-3 %) |
| s_n0.5 | 3.193 | .0032 | 4.21 | 2.0 % | 3.129 | 1.6 %, 3.141 | 3.00 (-6 %) |
| s_n1.0 | 1.950 | .0040 | 4.07 | 2.4 % | 1.903 | 2.0 %, 1.911 | 1.85 (-5 %) |
| q_g3i0 | .735 | .238 | 4.41 | 60 % (cap) | .294 | 52 %, .355 | .29 |
| q_r3x1.0 | 1.660 | .199 | 1.28 | 38 % | 1.027 | 11 %, 1.470 | 1.00 |
| q_r4x1.0 | .236 | .243 | 1.08 | 39 % | .143 | 3.5 %, .228 | .14 |
Tolerance I hold myself to: the sealed KL after (i) within 25 % of the measured on average over the seven (mean absolute relative error); the containers' gains under 5 % each.
Weak points known now: the formula was read on classes whose share is near .10 and on MLP writers only; the references' shares are 2 to 3 times that and mostly in the attention; the containers sit 2 to 3 nat from the original, where a clean-stream offset may not be the offset of the model's own stream. The (ii) column is a guess, not a formula.
