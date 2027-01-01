# Added after check R was read, before the corrected code was run
Check R gave R1 .709 (between .65 and .75: NOT HELD, NOT REFUTED) and an anomaly: restoring block 2 v+o costs .165 nat rehearsed, .003 in
truth; block 2 MLP .036 against -.003. Cause proposed from the builder's source, not from a fit: `sink._hessian` keeps position 0 in the
Hessian of q, k, v up to block 2 and of gate, up up to block 1; my noise metric dropped it, so the surrogate error is unbounded
in the direction of position 0. Correction: same rule as the builder. Nothing else changes.
Expected, same windows, blocks 0 to 2 only: block 2 v+o above -.03 and block 2 MLP above -.015. If block 2 v+o stays under -.08 the cause is wrong,
and the price of blocks 0 to 2 must be replaced by S3's.
