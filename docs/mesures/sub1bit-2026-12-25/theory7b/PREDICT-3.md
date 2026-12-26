# Frozen lines, natural witness (theory7b, w2.py), written while w1.py is in its singles; no joint read yet.
Qwen3-0.6B, 1.0 b/w. Attention: the products of theory/untrained/b1.0, untouched, same in every arm. MLP error of block l, five kinds, each scaled by one amplitude a_l > 0 so that the single KL on A equals the one of the first arm:
  ref  neurons, coded (theory/untrained/b1.0), a = 1;  neu2 neurons, coded, built again by theory7a (other calibration draw);  prod products, coded (theory7a);
  rdel a random half of the neurons deleted, the rest exact, seed 0;  gaus Gaussian noise on up, gate, down, each tensor's noise norm = 0.3 of the tensor's norm before scaling, seed 0.
M2. Matching as line M (2 % a group and 1 % on S, on A). An arm that fails is void.
W5 (unchanged, PREDICT-2): joint(prod)/joint(ref) between 0.75 and 0.95 on A and on B.
W6. joint(neu2)/joint(ref) within 0.93 to 1.07 (same container, another draw).
W7. max/min of the joint over the five kinds, on B, at least 1.10. Refuted under 1.05: the map would then determine the joint for natural errors, to 5 %.
W8. joint(gaus)/joint(ref) under 1.
Floor used (theorem T4 of NOTES): if two models with one map have joints in ratio r, no map-only rule has relative error under (r-1)/(r+1) on both.
