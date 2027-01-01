# IDEAS: tools from the literature that this work does not use yet (2026-12-26)
Everything marked (mine) is a derivation or a guess made here. Nothing was run.

1. WEIGHT-NOISE KERNEL (Khan et al. 1906.01930, READER; linearised Laplace). Output covariance under Gaussian weight error: K(x,x') = J(x) S J(x')^T.
   Use (mine): c = tr K(x,x') / tr K(x,x) for a whole group, with J the group's own weight Jacobian. J changes with the input: attention weights and gates move.
   Fact it would explain: the group forgets faster than its normalised inputs turn. The input overlap alone omits the change of J. It would also explain why c hardly depends on the quantizer, and predict where it should (errors that are not noise-like).
   Cost: a few noise draws per group. Closest to a derivation of the memory.

2. TWO NULL MODELS IN CLOSED FORM (mine, from the linear recursions of 2610.16020, READER). Isotropic error E, input x, inherited error d orthogonal to x, t = |d|^2/|x|^2.
   No normalisation: error kept whole, c = 1, energy 1 + t. Accumulation.
   With normalisation: c = 1/sqrt(1 + t), energy 1. Replacement at constant energy.
   Two such factors in a product (a gate times a value, or key times query): c = 1/(1 + t), if the two errors are independent. This is the shape of the fitted law with lam = 1, but in t and not in a = |G|^2/|g|^2.
   Fact it would explain: the form 1/(1 + lam a), and why lam differs between groups (a and t are not proportional). Test: plot c against t instead of a.

3. SEPARATE ENERGY FROM DIRECTION (Zhou et al. 2608.08188, PAGES). Their recursion holds when the block's error keeps its energy, whatever c is (see PRIOR, C2).
   Fact it would explain: why published energy recursions work although the error is renewed. It gives the second law a target: predict e. The null of item 2 says e = 1; attention under GPTQ on the MLPs reads 1.47, so the excess is the thing to explain.

4. ATTENTION AS THE PLACE WHERE ENERGY IS CREATED. Search extracts only (ABSTRACT level): the softmax is the most quantization-sensitive step in one study of diffusion models; zero-mean noise on keys biases the softmax weights upward after the exponential.
   Fact it would explain: the energy of the attention residual that the law underestimates. Test: c and e with the attention map frozen at its clean value. I found no paper that does this for quantized LLMs.

5. PATH INTEGRAL OVER ALL GROUPS TOGETHER (Aumann-Shapley, as used in 2607.12266, READER). All group errors are switched on together and gradients are averaged along the path.
   Fact it would explain: point 153, where the end-point gradient ranks the groups but overstates the falls, and the averaged Jacobian closes the budget. The exact ledger is a relative of this tool: cite it, together with conductance (1805.12233, ABSTRACT) and attribution patching.

6. SATURATION AGAINST AMPLIFICATION (2607.12266, READER). f(S) = c(1 - prod(1 - a_i)) is sub-additive by construction.
   Fact it would explain: the 2-bit arm, which reads the ceiling whatever the law. Use it as the high-damage limit, the linearity theorem (2411.17525, READER) as the low-damage limit, and place super-additivity between the two.

7. RESPONSE WITH EXPONENT ABOVE 2 (Ferreira da Silva and Heimersheim 2606.24964, READER). Downstream response to a rotation toward a feature grows with a power above 2; random directions give 2.
   Fact it would explain (guess): rotated residuals cost 1.5 to 2 times the true ones, and sums of small aligned errors cost more than the sum of their costs. Test: the exponent of KL against the scale of each group's error.

8. NOISE CUSHIONS (Arora et al. 1802.05296, READER). Ratio of a layer's gain on signal to its gain on noise, larger after training.
   Fact it would explain: lone errors shrink in the trained network and grow in the random twin. Gives a per-layer constant already named in the literature.

9. DEPENDENT RATE ALLOCATION (Ramchandran, Ortega, Vetterli 1994, ABSTRACT extract only). Bit allocation when the distortion of a stage depends on the choices upstream, with a monotonicity property that prunes the search.
   Fact it would use: single-block damage is a poor guide for allocation in place. Read the paper before using it: I could not open it.

10. LOSS ON SHIFTED INPUTS (2610.11226, READER). Rank candidates by error under H + D instead of H, where D is the second moment of the input shift.
   Fact it would explain: C6. A coder fitted to the clean Hessian can be worse on the displaced stream. Test: Hessian-metric error of the bad attention groups on the displaced stream. It would not explain a loss read on the group ALONE, where the input is clean, so check first which positions carry that KL.
