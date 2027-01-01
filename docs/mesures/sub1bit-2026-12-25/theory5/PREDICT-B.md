# Part B: Qwen3-1.7B at 1.0 b/w, zero-step run (Z0G_Q17_b1.0*, not opened, not finished). Written after one reading (CN_s0) and the original models' L(lambda); before the 1.7B's reconstruction exists.
Not independent of what I know: map sum S = 1.175, block 0 attention about 0.09 to 0.15, measured joint/sum 1.50, readable share 0.30, final/Z0 between 0.67 and 0.77.
Two routes that disagree, so the run chooses:
- FORGETTING route (lambda as the variable). Joint loss 1.50 x 1.175 = 1.76. Repair multiplies the loss by 0.68 on the 0.6B and 0.88 on SmolLM2 (KL); half way 0.76 (readable share says 0.70); recipe over SEQ* 0.89. Z0 = 1.76 x 0.76 x 0.89 = 1.19 nat.
- MAP route (no lambda, 0.94 (S - A0)): 0.96.
| | forgetting route | map route | refutes the forgetting route |
|---|---|---|---|
| zero-step excess, 20 validation windows | 1.19 (1.07 to 1.31) | 0.96 (0.90 to 1.03) | under 1.03 |
| final excess after the global stage alone | 0.90 | 0.73 | |
If Z0 is in 1.03 to 1.07, neither wins.
On that model, zero-step, my readings: best temperature scale under 1; exact share of the true KL carried by the unigram path with one lambda: 0.10 to 0.35; pure temperature path under 0.05; permuted unigram under 0.05.
Llama-3.2-1B at 1.0 b/w (RETRODICTION, 1.391 known): forgetting route needs the joint loss of the splices, not measured there; map route 1.42. So on Llama lambda predicts nothing today.
