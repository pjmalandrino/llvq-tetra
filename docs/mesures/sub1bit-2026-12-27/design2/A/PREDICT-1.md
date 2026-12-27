# PREDICT-1, frozen before ana_mlp.py is run (design2/A)

Measurement: deletion alone in floats with the closed-form refit of `down`, exact output metric, held-out on the map's
16 KL windows, MLP of blocks 3, 9, 20, 26 of Qwen3-0.6B-Base, k = 1,488 kept neurons.

1. Gate: the energy subset reproduces the map's float E (0.1701, 0.1505, 0.0779, 0.1517) within 10 % on every block.
2. A greedy OBS subset (backward elimination with refit) lowers the deletion E against the energy subset by 5 to 20 %
   (central 10 %) on every block; I do not expect more than 25 % anywhere.
3. A random subset reads at least 1.8 times the energy subset's E.
