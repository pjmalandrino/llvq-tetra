# PREDICT-PAIR: the offset law, its fit on the ten known arms (NOT blind) and its predictions for two blind classes

Law (all inputs from the ORIGINAL network: weights, a token sample of its activations, and quarter-amplitude passes of the original carrying the clean errors; no coded model):
  J_bc = 1.12 x Kfl x exp(-kappa) x (1 + 33 eps c_f^2),   J = J_bc + 1.6 x Ko
  Ko  = first-order KL of the OFFSETS m_k = L_k abar_k of the 26 MLPs carried together by the original (16 x K0 at quarter amplitude), nat
  Kfl = the same for the fluctuating part e_k - m_k;  kappa = lost response in the metric iso, from the weights (class test's table; for a projector in a random basis it is r / D = the clean error);  eps = clean error;
  c_f = same-token cross-block coherence of the fluctuating part, identity transport: sum_{k != l} E<e~_k, e~_l>/(hbar_k hbar_l) over sum_k E|e_k|^2/hbar_k^2 (train token sample)
The four constants were fitted by hand on the 20 known numbers below. Fitting is not predicting: the ten arms are NOT blind.

## Known arms (first 4 validation windows for Ko, Kfl, J, J_bc; PS and the 32-window ratios from the class test)

| level | class | kappa | Omega (offset coherence) | offset share | c_f | Ko | Kfl | law J_bc | measured J_bc (4w) | law J | measured J (4w) | law J/PS (4w PS) | measured J/PS (32w mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | N | 0 | 1.02 | 0.078 | -0.002 | 0.0131 | 0.0826 | 0.0926 | 0.0939 | 0.1136 | 0.1081 | 1.15 | 1.09 |
| 0.05 | P | 0.05 | 1.66 | 0.098 | 0.045 | 0.0355 | 0.0980 | 0.1048 | 0.1024 | 0.1615 | 0.1458 | 1.50 | 1.32 |
| 0.05 | R | 0.047 | 3.19 | 0.124 | 0.444 | 0.1503 | 0.1579 | 0.2237 | 0.2194 | 0.4642 | 0.5077 | 2.80 | 3.06 |
| 0.05 | RA | 0.139 | 1.10 | 0.000 | 0.015 | 0.0014 | 0.1864 | 0.1818 | 0.2152 | 0.1840 | 0.2149 | 1.11 | 1.11 |
| 0.05 | M | 0.077 | 3.43 | 0.080 | 0.068 | 0.0459 | 0.1940 | 0.2027 | 0.1861 | 0.2761 | 0.2700 | 1.55 | 1.46 |
| 0.15 | N | 0 | 1.02 | 0.078 | -0.002 | 0.0396 | 0.2506 | 0.2807 | 0.3165 | 0.3440 | 0.3598 | 1.14 | 1.15 |
| 0.15 | P | 0.155 | 2.05 | 0.085 | 0.097 | 0.1012 | 0.3582 | 0.3595 | 0.3892 | 0.5215 | 0.5766 | 1.49 | 1.66 |
| 0.15 | R | 0.146 | 3.23 | 0.091 | 0.523 | 0.2552 | 0.4860 | 1.1078 | 1.1014 | 1.5161 | 1.7937 | 3.70 | 4.12 |
| 0.15 | RA | 0.355 | 1.09 | 0.000 | -0.003 | 0.0043 | 0.7905 | 0.6208 | 0.6245 | 0.6278 | 0.6238 | 1.24 | 1.14 |
| 0.15 | M | 0.218 | 3.97 | 0.078 | 0.111 | 0.1427 | 0.7710 | 0.7369 | 0.6140 | 0.9653 | 0.8536 | 1.63 | 1.43 |

In-sample (NOT blind): mean absolute error of the law's J against the 4-window joint 8.4 %, of J_bc 7.0 %; law J/PS against the 32-window J/PS: mean absolute error 7.8 %, rank correlation 0.855.
Kill line of the order (rank correlation below .9 or mean absolute error above 25 % on the ten ratios): evaluated above, in sample; my odds that it holds were not sealed before I saw the numbers.

## Blind classes (matrices built, sha256 in par_blind_*.json; NO pass of a coded model and NO single-block pass of them has been run)
Qs: rank cut of the writer in ONE random orthonormal basis of the stream shared by the 26 blocks, at the same clean error. Qi: the same with an independent basis a block.

| level | class | kappa | Omega | offset share | c_f | Ko | Kfl | K1 (whole, first order) | predicted J_bc, nat, first 4 windows | predicted J, nat, first 4 windows |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | Qs | 0.05 | 6.03 | 0.117 | 0.374 | 0.0623 | 0.1023 | 0.1632 | 0.1342 | 0.2339 |
| 0.05 | Qi | 0.05 | 1.26 | 0.115 | 0.020 | 0.0203 | 0.0983 | 0.1129 | 0.1048 | 0.1373 |
| 0.15 | Qs | 0.15 | 6.03 | 0.114 | 0.407 | 0.1549 | 0.3534 | 0.4673 | 0.6203 | 0.8681 |
| 0.15 | Qi | 0.15 | 1.67 | 0.109 | 0.062 | 0.0640 | 0.3345 | 0.3681 | 0.3286 | 0.4310 |

Predicted ratios: J / PS and J_bc / PS = the nat predictions above over the plain sum of the 26 single-block KLs on the same 4 windows, which is measured AFTER this seal (the law does not predict PS).
On the 32 windows (primary statistic, window median; mean beside): predicted joint = predicted ratio (4 windows) x measured plain sum (32 windows), with and without the bias correction.
Ordinal predictions: at both levels J/PS of Qs above J/PS of Qi by a factor of at least 1.3; the bias correction lowers the joint of Qs by at least 25 % and of Qi by at least 10 %; J_bc/PS of Qi within [.85, 1.25].
KILL LINES (blind part): (K1) mean absolute error of the 8 predicted nat numbers (4 arms, with and without correction, first 4 windows) above 25 %; (K2) Qs not above Qi in J/PS at either level;
(K3) the correction lowers the joint of Qs by less than 10 % at either level. The variable (offset accumulation) dies on K2 or K3; the fitted law dies on K1.
My odds: K1 holds (error at most 25 %) .40; K2 holds .90; K3 holds .85. The four constants come from five classes of which one alone (the SVD cut) fixes the coherence term: that term is the weakest.
Blindness: I know the ten known arms entirely. Of Qs and Qi I know the weights-side numbers and the first-order passes of the ORIGINAL above, nothing of a coded model.
