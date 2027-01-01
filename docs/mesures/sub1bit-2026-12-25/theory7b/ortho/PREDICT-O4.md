# Blind replication, frozen from the 0.6B before any ortho run on Pleias (p) or SmolLM2 (s). Known there from resp: joint/S' of raw deletion 2.035, 2.040, deletion + refit 1.627, 1.409, neurons 1.398, 1.097, noise 0.5 + refit 1.454, 1.349, noise 0.3 raw 1.875, 2.354.
So the d = 0 and d = 1 ends are NOT blind; blind are d = 0.5, d = 1.5, both scales, and the scaled neurons. Changes are relative to d = 0 of the same kind and model (noise d = 0 is the 0.5 noise, not run there).
| arm | 0.6B | predicted on p and s, each | band |
|---|---|---|---|
| deletion d = 0.5 | -10.3 % | -14 % | -8 to -22 |
| deletion d = 1.5 over d = 1 | +9.8 % | rises, +10 % | +2 to +25 |
| noise d = 0.5 | -11.8 % | -13 % | -6 to -22 |
| noise d = 1.5 over d = 1 | +16.4 % | rises, +16 % | +5 to +30 |
| deletion, scale a group | -1.7 % | -2 % | -6 to +2 |
| deletion, scale a row | -3.7 % | -4 % | -10 to 0 |
| noise, scale a group | -5.1 % | -5 % | -12 to +2 |
| noise, scale a row | -7.4 % | -8 % | -16 to 0 |
| neurons x 1.2 over neurons | -0.6 % | 0 % | -5 to +5 |
| neurons x 0.8 over neurons | +7.0 % | +8 % | +2 to +16 |
B1. At least 16 of the 20 lines inside their band. Refuted under 13.
B2 (the claim, again). Neurons x 1.2 has c1 over 0.35 and a joint/S' within 5 % of the neurons'. If it costs over 10 % more on both models the claim lives again.
