# PREDICT-4, frozen before gap_attn.py is run (design2/A)

Attention of blocks 3, 14, 26 of Qwen3-0.6B-Base, 1.0 b/w asked, products (q 360, k 264, v 264, o 360), map protocol.
1. Gate: product coded and float reproduce the map (coded 0.0120, 0.0104, 0.0244; float 0.0065, 0.0051, 0.0127)
   within 10 %.
2. Float oracle (the four products trained jointly in floats on the attention's weighted output, 400 steps):
   KL -10 to -30 % against the float twin; coded the container's way: -3 to -12 % against the coded container.
3. Output-rank bound at the rank of o: the share of the weighted attention output outside its best 360-dimensional
   subspace is under 0.05 on every block, far below the float twin's E (0.14, 0.14, 0.11): o's rank is not what binds.
