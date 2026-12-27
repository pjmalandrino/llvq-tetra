# INCLUSION: their quantities on our arms, and the interaction term I measured against v4's prediction
**Our implementation of 2608.08188's quantities, not reproduced (GATE-RESULT.md). None of their published numbers appears here.** Measured on 32 validation windows, position 0 out, block 0's attention original, 25 unseen arms on three models. By block: d/inclusion.csv (R_l, Q_l, G_l, I/C, overlaps, v4's I). Raw energies by group: windows/truth_*.npz.

## Verdict
1. **The energy of I is predicted: 25 arms of 25 inside the factor 1.5 (V5), .79 to 1.27 times the measured one.** The prediction was frozen before each joint. K0 says 0 by construction. Block by block, from one third of depth on, 95 to 100 % of the blocks of every arm are inside.
2. **It is biased high: 24 arms of 25 between 1.03 and 1.27, one at .79.** In the FIRST third of the 0.6B the prediction is 1.4 to 2.5 times too large. V5 does not look there.
3. **The direction is predicted in part only.** The cosine between v4's mean part of I and the true I has a median by group of .44 to .60 on ordinary quantizers at up to 1 nat, so the mean part accounts for 20 to 37 % of the energy of I. The rest is the fresh draw, 55 to 76 % of v4's predicted energy there: its size is known, its direction is not. At .5 b/w the cosine is .87 and .90 and the mean part accounts for 72 and 83 %.
4. **What this is not.** c, r2 and Q' are READ on each coded group at a displaced train stream. V5 therefore tests that a group read alone, at the displacement the law predicts, behaves as it does in the assembly. It is not a derivation of I from the weights.
5. K0's stream points closer to the true one than v4's on most ordinary arms (last group, 0.6B GPTQ 3 independent: cosine .75 against .72) but its energy is wrong (.71 against .95 of the true one; 3.0 to 3.3 times at .5 b/w). v4 gains by the energy, not by the direction.

## Definitions
- Groups: I = E(h + d) - E(h) at each attention or MLP, d the true inherited error, over the energy of the clean state after the group, both groups of a block summed. v4: |-Q'G + (c-1) eps|^2 + (r2 - c^2)|eps|^2 on its OWN stream.
- Block: I = T - P - C with P, C of the whole block, their equation 11. "I/C by thirds" is their panel a (mean shares, block 0 out).

| model, arm | joint | I/C by thirds, whole block (measured) | energy of I, groups: v4 / measured by thirds | all from n/3 | fresh share of v4's I | cosine, v4's mean part of I with the true I: own stream, true stream (median) | explained energy at best (cos squared) |
|---|---|---|---|---|---|---|---|
| l_r5x1.5 | 0.062 | 0.05 0.07 0.06 | 1.14 1.18 1.22 | 1.19 | 0.63 | 0.57, 0.59 | 0.33 |
| l_r4x1.5 | 0.318 | 0.22 0.30 0.24 | 1.16 1.20 1.22 | 1.20 | 0.57 | 0.58, 0.63 | 0.35 |
| l_g3s0 | 0.431 | 0.29 0.51 0.42 | 0.96 1.21 1.18 | 1.18 | 0.65 | 0.44, 0.52 | 0.20 |
| l_g3i0 | 0.752 | 0.50 0.96 0.67 | 1.15 1.28 1.26 | 1.27 | 0.56 | 0.46, 0.58 | 0.21 |
| q_r6x1.29 | 0.020 | 0.01 0.02 0.01 | 1.99 1.24 1.21 | 1.24 | 0.74 | 0.54, 0.55 | 0.28 |
| q_r5x1.42 | 0.109 | 0.03 0.08 0.06 | 1.91 1.23 1.17 | 1.21 | 0.71 | 0.55, 0.56 | 0.29 |
| q_g4s0 | 0.132 | 0.05 0.14 0.12 | 2.50 1.21 1.14 | 1.17 | 0.74 | 0.48, 0.50 | 0.25 |
| q_g4i0 | 0.143 | 0.05 0.15 0.13 | 2.53 1.21 1.14 | 1.17 | 0.76 | 0.47, 0.49 | 0.23 |
| q_g3s0 | 0.545 | 0.19 0.53 0.50 | 1.98 1.16 1.12 | 1.14 | 0.65 | 0.52, 0.57 | 0.28 |
| q_g3s1 | 0.563 | 0.19 0.57 0.51 | 1.99 1.16 1.12 | 1.14 | 0.66 | 0.51, 0.57 | 0.27 |
| q_r4x1.53 | 0.583 | 0.15 0.38 0.32 | 1.80 1.19 1.15 | 1.18 | 0.63 | 0.54, 0.60 | 0.31 |
| q_g3i1 | 0.731 | 0.22 0.78 0.62 | 1.96 1.11 1.07 | 1.09 | 0.65 | 0.52, 0.60 | 0.28 |
| q_g3i0 | 0.750 | 0.23 0.75 0.63 | 2.01 1.09 1.07 | 1.08 | 0.66 | 0.52, 0.59 | 0.28 |
| q_n0.5 | 2.402 | 0.63 1.29 1.00 | 1.43 1.03 1.01 | 1.03 | 0.12 | 0.87, 0.94 | 0.72 |
| q_r3x1.5 | 4.615 | 0.74 1.79 1.50 | 1.63 1.05 1.07 | 1.07 | 0.32 | 0.70, 0.81 | 0.52 |
| s_r6x1.5 | 0.022 | 0.01 0.02 0.01 | 1.14 1.12 1.19 | 1.15 | 0.67 | 0.54, 0.54 | 0.31 |
| s_r5x1.58 | 0.098 | 0.04 0.08 0.06 | 1.22 1.12 1.18 | 1.15 | 0.65 | 0.55, 0.57 | 0.32 |
| s_g4s0 | 0.122 | 0.05 0.10 0.14 | 1.14 1.13 1.18 | 1.16 | 0.59 | 0.60, 0.62 | 0.37 |
| s_g4i0 | 0.143 | 0.05 0.10 0.15 | 1.12 1.12 1.17 | 1.15 | 0.60 | 0.58, 0.59 | 0.35 |
| s_r4x1.46 | 0.401 | 0.16 0.27 0.24 | 1.31 1.15 1.19 | 1.18 | 0.62 | 0.57, 0.61 | 0.32 |
| s_g3s1 | 0.487 | 0.24 0.43 0.47 | 1.18 1.19 1.25 | 1.22 | 0.55 | 0.58, 0.64 | 0.36 |
| s_g3s0 | 0.499 | 0.24 0.44 0.47 | 1.15 1.17 1.23 | 1.20 | 0.56 | 0.58, 0.64 | 0.35 |
| s_g3i0 | 0.697 | 0.26 0.50 0.63 | 1.16 1.14 1.20 | 1.17 | 0.58 | 0.57, 0.63 | 0.33 |
| s_n0.5 | 3.212 | 1.09 1.40 1.17 | 1.06 1.05 1.02 | 1.04 | 0.06 | 0.90, 0.97 | 0.83 |
| s_r3x1.14 | 4.444 | 3.40 2.76 1.58 | 0.95 0.74 0.84 | 0.79 | 0.25 | 0.59, 0.79 | 0.31 |

## Their recursion on our arms
Rhat/R after the last block, gains read on the assembled run. It closes within 14 % on 22 arms of 25. It does not on the two .5 b/w arms (2.33 and 4.09) and on SmolLM2's 3-bit rounding (.69). v4's own R over the true R, with no assembled pass, is .87 to 1.20 on all 25 and .99, 1.00 at .5 b/w.
l_g3i0 0.95 (R 0.293, v4's R over R 1.20); l_g3s0 1.07 (R 0.190, v4's R over R 1.00); l_r4x1.5 1.04 (R 0.181, v4's R over R 1.05); l_r5x1.5 1.01 (R 0.042, v4's R over R 1.01); q_g3i0 0.97 (R 0.227, v4's R over R 0.95); q_g3i1 0.99 (R 0.214, v4's R over R 0.95); q_g3s0 1.08 (R 0.182, v4's R over R 0.99); q_g3s1 1.07 (R 0.179, v4's R over R 1.00); q_g4i0 1.04 (R 0.052, v4's R over R 0.98); q_g4s0 1.07 (R 0.046, v4's R over R 0.99); q_n0.5 2.33 (R 0.297, v4's R over R 0.99); q_r3x1.5 0.95 (R 0.733, v4's R over R 1.01); q_r4x1.53 0.97 (R 0.154, v4's R over R 1.02); q_r5x1.42 1.00 (R 0.034, v4's R over R 1.00); q_r6x1.29 1.00 (R 0.007, v4's R over R 1.00); s_g3i0 0.90 (R 0.176, v4's R over R 1.05); s_g3s0 1.14 (R 0.132, v4's R over R 1.09); s_g3s1 1.14 (R 0.132, v4's R over R 1.10); s_g4i0 0.99 (R 0.045, v4's R over R 1.01); s_g4s0 1.02 (R 0.038, v4's R over R 1.02); s_n0.5 4.09 (R 0.403, v4's R over R 1.00); s_r3x1.14 0.69 (R 1.218, v4's R over R 0.87); s_r4x1.46 0.96 (R 0.116, v4's R over R 1.02); s_r5x1.58 1.00 (R 0.031, v4's R over R 1.00); s_r6x1.5 1.02 (R 0.007, v4's R over R 1.00)
