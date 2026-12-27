# PREDICT-REAL, frozen Sun Dec 27 01:57:47 CET 2026 before TOY/real.py runs
Question: why trained MLPs forget 2 to 6 times faster under the error they inherit than under an isotropic one of equal norm.
Two explanations. SPECTRUM: d lies in directions the block reads strongly; any vector of the same covariance would do. SIGNAL LOSS: d is correlated with the token's own h, it cancels part of what the block was responding to, a first-order (odd) term in d.
Test on Qwen3-0.6B-Base, numpy, CPU, train windows, rounding 3 and 4 bits of synth2, d read on the TRUE assembled stream, c of the raw coding error of each MLP and attention group alone.
Variants of equal norm token by token: d ; -d ; d of another token (shuffled) ; d without its component along h ; isotropic.
R0 gate: median c (MLP, d, 4 bits) within .08 of .78, isotropic exponent p under half of the real one. Otherwise nothing is read.
R1 odd part (c(-d) - c(d))/2 is at least a third of 1 - c(d) at scale .25 of the 3-bit stream, median over MLPs. P = .65.
R2 shuffling takes back at least half of the gap in ln p between d and isotropic (signal loss). Under a quarter: spectrum. P(at least half) = .5, P(under a quarter) = .25.
R3 the component along h alone explains under a third of the gap. P = .6.
