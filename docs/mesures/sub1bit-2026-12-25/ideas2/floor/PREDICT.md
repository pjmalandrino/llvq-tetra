# Can the spread of the unit energies predict the best width? Written 2026-12-25 before any new splice

## P0, the formula (primary; zero fitted constant). Input: unit energies of a group, budget in bits
Sort the energies e_1 >= e_2 >= ... Let c(b) = bits one unit costs at b bits a number, scales and index included; k(b) = the units
the budget buys; T(k) = sum of e_i for i > k over the sum of all e_i; D(b) = the coder's relative error at that width on a flat metric.
    L(b) = T(k(b)) + D(b) (1 - T(k(b)));  best width = argmin over b, best count = k(b).
Unit energies: neuron = second moment of its activation (each token over the block output's energy) times |its column of down|^2; SVD
component = squared singular value of W chol(H), one share a matrix, mean of gate, up, down; channel = as ch_map.py.
D measured on the first 1,488 rows of block 20's gate matrix with H = I: 1 bit .3631, 1.6 .1901, 2 .1186, 2.33 .0821, 2.67 .0604, 3 .0373,
4 .0114; lattice 0.96 .3346, 1.46 .1720, 2 .0847.
The noise gain of 1 was adopted after seeing that it is .98 in median over the neuron splices of the existing map (block 27: .15).

## P1, the rival: L = a T + g D (1 - a T), a and g read off one float and one coded splice of the EXISTING map (one width)
Not a formula of the energies alone. Known before measuring: for SVD, a = 3.2 (the cuts of the three matrices add, P0 takes their mean).
This is a known weakness of P0; if the sum is right the SVD optimum is 2 and P0 fails there.

## Predictions, best width on the scalar grid (kept), runner-up in L
| group, budget | P0 | P1 | status |
|---|---|---|---|
| (a) neurons, block 27, 1.0 | 4 (755); order 4 < 3 < 2.67 < 2.33 < 2 | 3; order 3 < 2.33 = 2.67 < 2 = 4, nearly flat | prediction (earlier claim: 3) |
| (b) neurons, block 9, 0.5 | 1.6 (894); lattice 1.46 | 3, flat; lattice 2 | RETRODICTION |
| (b) neurons, block 20, 0.5 | 1.6 or 2 tied; lattice 1.46 | 2; lattice 2 | RETRODICTION |
| (b) neurons, block 9, 1.5 | 2 (2,295); lattice 2 | 2.33; lattice 2 | RETRODICTION |
| (b) neurons, block 20, 1.5 | 2.33 (1,966); lattice 2 | 3, flat; lattice 2 | RETRODICTION |
| neurons, blocks 3, 9, 20, 26, 1.0 | 1.6, 1.6, 2, 2 | 2, 2.33, 2.33, 2 | RETRODICTION |
| (c) SVD components, block 9, 1.0 | 3 (rank 249), 2.33 and 2.67 close | 2 (rank 374) | prediction |
| (c) SVD components, block 20, 1.0 | 3 (rank 249) | 2 (rank 374) | prediction |
| (d) value channels, block 9, 1.0 | 2.33 (424 of 1,024), flat to 3 | none | prediction, not measured here |
| (d) value channels, block 20, 1.0 | 3 (331), flat from 2.33 | none | prediction, not measured here |

## Lines
The predictor (P0) is refuted if it misses the measured best width by more than one step of the grid (2, 2.33, 2.67, 3, 4) on block 27, or if
it predicts the same best width for neurons and for SVD components while the measurements differ by a step or more. Best width = lowest mean
KL among the scalar arms; ties within 2 paired se are reported. P1 is read by the same lines, separately. Added by me, stricter: P0 is
also wrong on SVD if it misses the measured best by more than one step on block 9 or 20 (the explanation of DBW's 3 bits rests on it).
Full curves: p0.txt, p1.txt.
