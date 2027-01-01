# PREDICT-5, frozen before prodmetric.py is run (design2/A)

Float rank-408 products of gate and up (no coding), MLP of blocks 3, 20, 26 of Qwen3-0.6B-Base, `down` refit then
cut to rank 408 under its input metric; E on the map's 16 KL windows.
1. "H only" (the map's metric) reproduces the map's product float E (0.294, 0.199, 0.301) within 15 %.
2. "G x H" (two-sided linearised metric, the one under which the format-free surrogate puts its optimum near 0.05-0.09)
   lowers the float E against "H only" by 10 to 35 %.
3. "G x H" in floats stays above the neurons' float E (0.170, 0.078, 0.152) on all three blocks and above the
   neurons' CODED E (0.241, 0.146, 0.234) on at least two of three: the surrogate's room is not reached by products.
