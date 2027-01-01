# Part C, written before comp.py has run (its real-error numbers partly known from theory4b/ret_b.log: lambda over energy 0.99, 0.91, joint 1.03 on the 1.7B; the NOISE arms and the 0.6B, SmolLM2 ratios are not known to me).
WIENER LAW (candidate for "how a random error becomes a systematic one"): in the final state, context part w, compressed w^ = w + e. If the network answers damage as an optimal estimator does, e is orthogonal to w^
(not to w), so lambda_S = -<e,w>/<w,w> = |e|^2/|w|^2: the systematic loss equals the energy of the error. A plain additive error gives ratio 0; an error with the norm restored gives 1/2; the estimator gives 1.
Predicted: lambda_S / energy in 0.8 to 1.2 for real errors, singles and joint, on the 0.6B and SmolLM2; for injected noise of the same covariance 0.7 to 1.2. Refuted if a joint ratio is outside 0.7 to 1.3, or if noise gives about 1/2.
Composition with noise in place of the real errors: joint/sum of KL below the real one's.
