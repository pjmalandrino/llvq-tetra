# PREDICT-2, frozen before gap_mlp.py is run (design2/A)

Single-group splices of the MLP, read as the map (KL through the original tail, 16 train windows), blocks 20, 3, 26
of Qwen3-0.6B-Base at 1.0 b/w asked (k = 1,488), CPU. "cur" = the map's coded neurons.

1. Gate: my CPU rerun of cur reproduces the map's coded KL (0.0212, 0.0463, 0.0785) within 10 %, float within 10 %.
2. obs (greedy OBS subset) coded: KL -1 to -6 % against cur (central -3 %).
3. orac float (gate, up, down of the kept neurons trained in floats, 800 steps): E -8 to -20 % against the float twin
   of cur; orac coded: KL 0 to -6 % against cur (central -2 %): most of the float gain dies in the code (point 58).
4. wf240 (top 240 neurons get a second 2-bit layer on gate, up, down, fewer neurons kept at equal bits): within
   +-5 % of cur. wfd480 (second layer on down only, top 480): -0 to -6 % (central -2 %).
5. Summary claim: no single arm reaches -15 % of cur's KL on any of the three blocks.
