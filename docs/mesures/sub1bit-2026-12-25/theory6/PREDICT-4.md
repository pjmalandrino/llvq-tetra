# theory6 predictions, file 4 (2026-12-26, about 02:40 CET). The global stage as a small aligned move.
Seen before: gains_q.log (the stage moves every scale by about 3 %, mean 0; least-squares gains take the model from 1.046 to 1.950: shrinkage is dead as a mechanism), py_q.log (quadratic form: best step 1.22 times the stage's own along the same line).
Interpolate the weights and norms of CN_s0 linearly: W(s) = W0 + s (W1 - W0), s = 1 is the tuned model.
T. If the stage works in the linear regime of the scales: s = 0.5 takes 70 to 85 % of the gain of s = 1; s = 1.5 is within 0.03 nat of s = 1; s = -1 costs 0.35 to 0.8 nat more than s = 0.
U. The same relative moves with their values permuted among the channels of each vector (random direction, same size) cost 0.02 to 0.15 nat: the move is small and its direction is everything.
V. The 1.7B, split.py: same as Q06 and SM: c of the linear part and of the residual part within 25 % of each other outside block 0; sum of N of the moved singles over N of the joint 0.5 to 0.85; N(joint) over sum of N(real singles) 0.5 to 0.7.
