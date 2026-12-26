# Third file, frozen before s7.py was run (2026-12-25, about 20:52)
Known when written: equal relative noise on the attention output costs, 0.6B, validation, 0.083, 0.0076, 0.0033, 0.0039 nat at blocks 0, 1, 3, 9.
Claim: block 0 is expensive because its attention output is nearly the whole stream there. Share_l = energy of the attention output over the energy
of the stream just after it is added (position 0 left out; block 0 of the 0.6B: 0.99). Prediction: share at blocks 1, 3, 9 at least 5 times below block 0's, and the four
KLs proportional to the share within a factor 2. Refuted if a share above 0.4 is found at block 1, 3 or 9.
