# Frozen, Qwen3-0.6B, before any contraction statistic and any joint of the refitted arms is read (known already: joints of neurons, products, rdel, gaus, mirror)
Seven MLP kinds: neurons, product, rdel (random half deleted, no refit, amplitude about 0.65), gaus (weight noise, no refit), rdelr, gausr (same with `down` re-solved by least squares), mirror. All but product matched on each single KL.
H-C (the coordinator's contraction hypothesis). c1 = <e, f^>/(|e||f^|), c2 = <e, f>/(|e||f|), rho = |f^|^2/|f|^2, output frame, per MLP, weighted by the single KL.
C1. The kinds sorted by c1 (or by rho) are in the order of joint/S': Spearman at least 0.85 over the seven for one of the two. Refuted under 0.7 for both.
C2. At equal map the refit lowers the joint by at least 10 % for deletion AND for noise. Refuted if it fails for either.
C3. My guess against the hypothesis: rdel has rho under 1 (its error is minus a part of f) and still costs near gaus, so rho does not place rdel. Held if rho(rdel) < 1 and joint(rdel) > 1.2 joint(neurons).
R1. The MLP Jacobian gain on the typical inherited error (energy, compressed over original) orders the seven by joint/S' with Spearman at least 0.85. Refuted under 0.7.
