# Predictions, theory agent 4a, 2026-12-25 22:21 CET. None of the logs Z0_Qwen3-1.7B*, Z0_SM_b1.5, Z0_SM_b0.75, Z0_Q06_b0.75 was opened; FINDINGS was read up to point 120.
Quantity: zero-step excess (nat) on the runs' own 20 validation windows. S and A0 (block 0's attention): first-position-restored maps where they exist, theory2/maps.py.
STATUS OF THE METHOD. These numbers are NOT outputs of the first-order calculation: it needs the weights and the splices at the target rate, which exist only at 1.0 b/w on Q06 and SM. They are a
rule on the map: Z0 = c (S - A0), read as "block 0's attention is taken back, everything else keeps the same share". c = 0.94 is fitted on SM at 1.0 alone (1.432 / 1.522). Checked on points already known to me:
Q06 1.0: 1.123 for 1.105; Q06 0.5: 2.004 for 2.043; Q06 1.5: 0.663 for 0.647; SM 0.5: 2.93 for 2.506 (MISS, a group of 0.89 nat).
| run | rule | best guess | refuted outside |
|---|---|---|---|
| Qwen3-1.7B 1.0 b/w | 0.964 | 0.96 | 0.88 to 1.05 |
| Q06 0.75 | 1.438 | 1.45 | 1.34 to 1.55 |
| SM 0.75 | 1.904 | 1.80 (the largest group is 0.36 nat: part of the saturation seen at 0.5) | 1.67 to 1.93 |
| SM 1.5 | 0.830 | 0.84 | 0.77 to 0.91 |
The best guesses for the last three also use the trained block stages already in FINDINGS (1.440, 1.784, 0.801) over a stage/Z0 factor of 0.99, 0.99, 0.95, so they are weaker tests than the 1.7B.
Rival on the 1.7B: Z0/S of the 0.6B gives 0.86, of SM 1.10.
E0 (nothing repaired, excess) = 1.28 S: 1.7B 1.50 (1.35 to 1.70); Llama-3.2-1B 1.97 (1.75 to 2.20); Q06 0.75 2.66; SM 0.75 2.60; SM 1.5 1.14. The 1.28 is measured on two models, not derived.
Llama-3.2-1B Z0: NOT A PREDICTION. The coordinator's message gave me 1.391 before this file was hashed. The rule reads 0.94 x (1.536 - 0.029) = 1.417 (+1.9 %).
Cannot predict: E0 and Z0 from a map alone by linear response (the cross terms and the readable share need weights, text and splices); anything off the calibration domain; any rate where one group exceeds about 0.4 nat.
