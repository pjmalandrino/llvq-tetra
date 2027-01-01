# PREDICT-REAL2, frozen Sun Dec 27 02:00:58 CET 2026, after the first 4-bit run (2 windows of 256), before any other rate
Seen: at scale .25 MLP exponent p: d 2.52, -d .18, shuffled 1.16, isotropic 1.22. The interaction energy I2 = 1 + r2 - 2c is the same for all six directions (.023 to .024). The excess is an odd, token-correlated term.
Step table corrected: my first run indexed synth2's STEP by bits where it is indexed by levels, so its grid was a little coarser than 4-bit synth2. The 4-bit run is redone.
Derived: K symmetric gives d/ds K(h,h+sd) at 0 = half of d/ds K(h+sd,h+sd). So 1 - c = I2/2 + (1 - r2)/2 with I2 of second order and 1 - r2 of first order in s.
Derived: for a weight error independent of h with mean zero, d is uncorrelated with every function of h at first order in dW; the correlation is born at second order. So alpha/sqrt(t), alpha the odd slope at fixed d, should grow like the amplitude of the damage: along the coder's OWN rate the odd loss goes like t, and p on own streams tends to a constant above 1 at small damage.
S1 alpha/sqrt(t) at 3 bits over 5 bits: at least 2 (median over MLPs). P = .65. If it stays within 1.3: the correlation is there at any damage, the derivation is wrong or the rounding error is not mean-free.
S2 at scale .25, I2/t agrees between d, shuffled and isotropic within 15 % on MLPs at every rate. P = .7.
S3 the shuffled d stays within .3 of isotropic in p at 3 and 5 bits. P = .65.
