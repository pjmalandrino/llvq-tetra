# Frozen before any variant is trained (known: realsplit.log, computed from theory6's saved files; toy net0/net1 of the first task)
Fact read first: on the three real models moved errors ADD in final-state energy (joint/sum .99, 1.29, .98) and the KL per unit of energy doubles (1.86, 1.94, 1.91). So the compounding is made by the softmax, not by the blocks.
Hypothesis H: it is the presence of CONFIDENT positions. The Fisher metric is near 0 where p is near a point mass, so a small error costs nothing there and a finite one costs a lot: KL is convex in the noise energy. A toy whose predictions are all soft cannot show it.
Protocol P (theory6/split.py, "moved"): clean-stream error of each group, rolled along the sequence by one random shift, one random sign a position, first position restored after every group; in the joint each error is rescaled by |damaged stream| / |clean stream|.
factor = joint KL / sum of single KLs, single amplitudes set so that every group costs the same and the sum is 0.6 nat (real: .51 to .79). Threshold for "on": 1.3.
Ingredient -> expected factor
a depth 12, 24 (soft source): under 1.3. b no norm, post-norm: under 1.3. c1 soft lag (needs a token 8 back, soft): under 1.3. d tied: under 1.3. f superposition (source rank 128, width 32): under 1.3.
c2 copy (repeated segment, confident): ABOVE 1.3. g sharp (confident positions decided by the previous token alone, nothing to move): ABOVE 1.3. This is the control that separates copying from confidence.
e training length: matters only where the source has confident positions (copy at 300 steps under 1.3, at full length above).
H1 in every net the energy ratio is in 0.8 to 1.3 (transport adds) and factor = energy ratio x KL-per-energy ratio with the second carrying the excess.
H2 the KL-per-energy ratio is predicted within 15 % by the INTACT net alone: isotropic Gaussian noise on its final state, phi(E) = KL(E)/E, ratio phi(E_joint)/phi(E_single).
H3 container order after repair (kappa of deletion above kappa of low rank at equal S, the real .94 against .80): I expect no ingredient to flip it by itself. Coin toss on "sharp" and "copy".
