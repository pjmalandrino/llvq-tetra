# Departure 1 of P: the adjoint split, added after the first seal and before any run

First seal: 2026-12-30 22:03:39 (kept as SEAL-1-superseded.sha256). Nothing of P had run when it was replaced.

Why: math agent M1 (theory10/derive2/M1/RESULT.md, 22:36) derived that the sign of the direct term comes from one
part of the adjoint at the downstream group (own / up / rest), and that part was not saved. `swap.py` now saves
E_own, E_up, E_rest (and the same for the swap-1 response) per pair, node and window, with a closure gate (own + up
+ rest equals E within 2 % of rms, or the run stops) and a check of the "gates off" states against frozen.py.
`read_p.py` gains the command `split`. The 28 older columns are bit-identical on two dry panels (agent P's report);
LINES.md is unchanged, every sealed line and verdict keeps its code.

Secondary readings, written before the run, M1's thresholds as it wrote them (they are NOT sealed lines):
- of the 32 bare pairs (before the gate signs), at least 21 with a negative direct term and signed mean over rms at
  most -.30; 16 or fewer negative, or a mean at or above 0, kills the claim; 17 to 20 unresolved;
- E_up negative in at least 26 of 32; at 20 or fewer the mechanism is dead;
- MLP downstream negative more often than attention downstream (not a killer).
Caveats recorded before the run (agent P): under an exact contraction E_up as a whole is not negative in every
pair, only its square part is, and the square is not saved on the real model; so a few positive E_up do not refute
the square. The 32 pairs come from 8 quadruplets already seen: brackets resample quadruplets and windows.

Order of the night, set by the main session: swap (gate, one) before cut24, because the swap carries the test of
the mechanism. Cost of stage `one`: about 2,400 s instead of 840 (*estimated*).
