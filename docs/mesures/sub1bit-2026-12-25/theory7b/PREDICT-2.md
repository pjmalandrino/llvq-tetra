# Frozen lines, part 1 (theory7b). The witness on Qwen3-0.6B, 1.0 b/w, untrained coded splices of theory/untrained/b1.0 (neurons in the MLP, products in attention).
Group k gets W_fp + a_k (W_hat - W_fp). a_k = +1 (what compression makes) or a_k = -t_k, t_k > 0 solved so that the single-group KL is the same on window set A (validation windows 0-3, first 1,024 tokens, positions 1::4,
first position restored as in the map). Set B = windows 4-7, never used for the match. S = sum of singles.
M (matching). After the match every group's single KL on A is within 2 % of its target and S within 1 %; on B, S(signed) / S(ref) within 5 % of 1. If M fails the witness is void.
W1 (typical sign draw). 12 random sign vectors: sd of the joint / mean between 0.03 and 0.15 on A. Refuted outside.
W2 (mean). mean over the 12 draws / joint of the reference between 0.70 and 1.05.
W3 (adversarial). The two sign vectors that maximise and minimise eps' G eps (G = Fisher Gram of the odd parts of the single displacements, read on A) give joints whose ratio max/min on B is at least 1.4. Refuted under 1.2.
W4 (second-order law). Spearman between 1/2 eps' G eps and the measured joint over the draws plus the two extremes, on A, at least 0.7. Refuted under 0.4.
W5 (natural witness). MLP errors of the PRODUCT container, scaled group by group so that each single KL equals the neuron container's, attention unchanged: joint(product)/joint(neurons) at identical maps between 0.75 and 0.95
    (the run level says 0.80/0.94 = 0.85). Refuted as a witness if inside 0.95 to 1.05.
