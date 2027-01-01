# PREDICT-3, frozen after block 20 of gap_mlp.py was read and before blocks 3 and 26 (design2/A)

Read so far (block 20, KL): cur 0.0213, obs -1 %, orac coded -7.5 %, wf240 +21 %, wfd480 +12 %.
New arms: mix (gate and up of the kept neurons in the 35-bit word, 1.458 b, down in the 48-bit word, more neurons at
equal bits: a DBW-like width per matrix) and wfdall (down at 4 bits on every kept neuron, fewer neurons).

1. Blocks 3 and 26: cur reproduces the map (0.0463, 0.0785) within 10 %.
2. orac coded: -3 to -10 % against cur on both blocks (central -6 %).
3. obs coded: 0 to -4 %.
4. mix: within +-6 % of cur on blocks 20, 3, 26 (central 0).
5. wfdall: worse than cur by 5 to 30 % on every block.
6. No arm reaches -15 % on any block.
