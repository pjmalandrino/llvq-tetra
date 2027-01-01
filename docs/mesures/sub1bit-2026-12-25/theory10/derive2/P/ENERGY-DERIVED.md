# Derived readings of the energy stage, declared before energy.npz exists (main session, 2026-12-30)

The reviewer's exact split of the linearised up part, for a real coder. With y = J_F x, e = J_E x, alpha =
-<y, e>_M / |y|^2_M = -FE/FF, r = e + alpha y (so <y, r>_M = 0), rho = -<x, y>_M / |y|^2_M = -XF/FF:

    XE + FE = -alpha |y|^2 (1 - rho) + <x, r>_M

Both terms come from the five saved energies, no new measurement:
    contraction term  C = FE (1 - rho) = FE + FE XF / FF
    residual term     N = XE - FE XF / FF            (the non-scalar part of the coder read against x)
Checked by hand: C + N = XE + FE. It is an identity; it is never a finding.

What will be read, per pair and pooled, MLP downstream and attention downstream apart, sums over tokens, nodes and
windows before any ratio, brackets over quadruplets and windows:
- the sign of C and the sign of N; the share |N| / (|C| + |N|);
- how many of the 32 pairs have the sign of XE + FE set by C (same sign as C) and how many by N against C.
No threshold is attached: these are descriptive readings beside the sealed lines EN1 to EN3. Statement they
inform: "the contraction term carries the sign" needs C of the sign of XE + FE in most pairs AND |N| smaller than
|C| in most pairs; if N decides the sign in more than a third of the pairs, the scalar picture is not enough.
