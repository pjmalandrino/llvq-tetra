
## 3. The second formula, final = Z0 / (1.12 + 0.18 Z0) (collect.py, pairs.csv, forms.py, forms.log, pure.py, pure.log; computed from logs on disk)
24 pairs: 15 from Qwen3-0.6B arms of the current recipes, 1 from the 1.7B, 2 Pleias, 4 SmolLM2 and 2 Llama (card runs, from FINDINGS 111 and 121), all 512 global steps.
Older containers (B4, G512, MB4, MG, LS...) and other step counts are in pairs.csv and are not used in the fits. Percent, log error:
| form | rms on the 5 CR points (fitted) | rms on the other 19, CR constants | rms fitted on all 24 | rms leaving one group of runs out | F at Z 0.3, 4 |
|---|---|---|---|---|---|
| Z/(a+bZ) | 0.9 | 3.4 (worst +7.2) | 2.7 | 3.6 | .249, 2.25 |
| a Z^g (g = .878) | 1.3 | 2.6 | 2.3 | 2.4 | .262, 2.55 |
| Z(a - b ln Z) (.755, .094) | 1.0 | 2.6 | 2.3 | 2.4 | .260, 2.50 |
| Z(a + b e^-Z) (.65, .29) | 0.7 | 2.5 | 2.2 | 2.3 | .260, 2.62 |
| a ln(1+bZ) | 0.8 | 3.2 | 2.7 | 3.4 | .250, 2.28 |
| A(1-e^-kZ) | 1.1 | 3.5 | 2.8 | 3.8 | .247, 2.22 |
| Z(a - bZ) | 1.6 | 4.0 | 3.0 | 4.2 | .244, 2.12 |
| a + bZ | 3.3 | 3.1 | 3.0 | 5.5 | .266, 2.78 |
| Z/(1+bZ), one constant | 5.0 | 4.7 | 4.7 | 5.2 | .278, 1.93 |
| aZ, one constant | 8.5 | 6.6 | 5.7 | 5.9 | .221, 2.94 |
Floor: runs with the same Z0 within 2 % (7 pairs) end up to 8.3 % apart; that is a pure error of 3.2 % (sd), as large as the residual of every two-parameter form. THE FORM IS NOT IDENTIFIED: six forms are level, and the quoted one is not the best on the 19 points it was not fitted on.
What survives: final/Z0 falls as Z0 grows (constant ratio: 5.7 % against 2.3 %), exponent 0.88. What the first formula misses: SmolLM2 at 0.5 b/w -7.4 %, Llama +6.7 and -4.2 %.
final is not a function of Z0: Llama starts at 1.391 and 1.584 and ends at 1.060 and 1.057 (measured, FINDINGS 121). Two starts, one end, as a projection says (theory4a R9).
Derivations tried:
1. L and N with constant shares: wrong sign (T9). Now with both sides measured at 0.5 b/w (split05.log, 0.6B, CRK_b0.5_s0 and CR_b0.5_s0_g512): before KL 2.147 = L 0.689 + N 1.458, after 1.481 = L 0.520 + N 0.962. L keeps .755, N keeps .660.
   At 1.0 b/w (1.7B): .86 and .74; L/KL is .17 at 1.0 and .32 at 0.5. The mix moves towards the part that is kept MORE, and the ratio still falls, because BOTH shares fall. The form has to come from that, and nothing here derives it.
2. A fixed share of a hidden energy (T8): produces every form, so nothing. With the only energy measured apart, the squared amplitude of the assembled error (theory/tscan.log), the predicted ratio is flat, .88, .89, .88, where .81, .76, .68 is measured. REFUTED for that coordinate. (beta needed 1.5 per nat, the scan gives about 0.13.)
3. Riccati descent dF/dt = -k F^2: gives Z/(1+bZ), a = 1. Fails: 4.7 %.
4. Fixed budget of movement, or a fixed span under a quadratic loss (R9): the ratio rises with Z or is constant. Wrong sign.
Hence: a fit. Wording for the paper: "512 steps leave about three quarters of the excess at 1 nat, and a smaller share when the damage is larger (exponent 0.88, 24 runs, scatter 2.3 %, replicate scatter 3.2 %)".
Where the forms can be told apart (over 10 % apart): Z0 under 0.15 or over 3.5 nat. No planned run is there.
P5 (frozen 0.72 or more for L before; refuted under 0.68): measured 0.689. MISSED, not refuted. The stage lowers N more than L at 0.5 b/w too, by 1.4 to one (34 % against 24 %), not two to one; and my guess that the order would reverse is wrong.
