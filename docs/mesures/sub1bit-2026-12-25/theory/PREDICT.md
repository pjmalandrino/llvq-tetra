# Predictions of the theory agent, 2026-12-25

## Honest status of blindness
Not blind on the trained ratios of SmolLM2-360M: before this file existed, the coordinator's message gave me its outcome (block stage
0.90 to 0.96 of S, global-stage factors 0.685 to 0.784). Nothing below counts as a prediction of those numbers. Still unread by me when this
is written: any one-pass model of SmolLM2 with all blocks compressed and no training (it does not exist), its maps at 0.5, 0.75 and 1.5
b/w, any map or run of Llama-3.2-1B, FINDINGS point 111, the job logs.

## Definitions
S = sum over groups of the KL of one compressed group alone. E0 = KL of the model with all groups compressed together from the same
untrained splices (built on the ORIGINAL stream, first position restored at every block output), same windows as S. E1 = KL after the block
stage. Measured on Qwen3-0.6B, 1.0 b/w, 6 windows of 1,024 tokens: S 1.570, E0 2.051 (E0/S 1.31; MLP groups only 0.97, attention only 1.92), after
sequential closed-form `down` 1.581, after the block stage 1.279 (E1/E0 0.62, E1/S 0.81).

## P1. E0 is the quantity that carries, S is not (SmolLM2-360M, 1.0 b/w)
If the block stage removes the same share of E0 in both models, E0/S on SmolLM2 = 1.31 x 0.93/0.71 = 1.7 (band 1.5 to 1.95).
Uses the counterexample; what is predicted is E0, unmeasured. Refuted below 1.45: then the family difference is made by the block stage,
not by composition. Above 1.95: composition over-explains, E1/E0 is not carried either.
Rival, stated because it is the naive reading: the 0.6B's own group ratios (0.97 MLP, 1.92 attention) carried to SmolLM2's shares would give
E0/S about 1.2 to 1.3. P1 and the rival cannot both hold.

## P2. No constant ratio exists even inside one model
E1/S in KL on the same tokens is not constant with the rate on the 0.6B (it rises as the damage falls); the constancy of 0.71 comes from the
excess cross-entropy over KL moving the other way. Predicted for SmolLM2 and Llama: held-out KL over S rises from 0.5 to 1.5 b/w by 10 % or
more. Refuted if it is flat within 4 % or falls (with S measured at each rate).

## P3. Llama-3.2-1B
E1/E0 between 0.52 and 0.72 with the same recipe and budget, whatever E1/S is. S alone does not predict E1 to better than 25 %.
MLP: neurons win in all blocks past the first 4; best precision at 1.0 b/w is 1.5 to 2.33 bits (balance law code/cut = s / (2 ln2 b)).

## P4. Rate function from the spectra (numbers in PREDICT-2.md, computed from the original weights before the maps are read)
KL(rate) = KL_float(1.0) x tail(rate)/tail(1.0) + KL_code(1.0) x (1-tail(rate))/(1-tail(1.0)), per block, no fit.
