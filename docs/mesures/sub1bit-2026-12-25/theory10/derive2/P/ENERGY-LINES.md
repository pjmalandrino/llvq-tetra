# LINES of the energy stage (the "up" part of the direct term, linearised), sealed before any run of P is read

Sealed by the main session on 2026-12-30, hashes in ENERGY-SEAL.sha256. Written before the swap of P has run and
before `read_p.py split` exists as an output: E_up is not known when these thresholds are fixed.
Source: agent P's proposal (report of 23:16), M1's POLAR.md, the reviewer's polarisation form. Same 8 panels, 32 bare
pairs, nodes and N/lot.json train windows as swap stage `one`. Sums over tokens, nodes and windows before any ratio.

Objects, for a pair (j upstream, k downstream) at a node of the gated model: x the error of j carried to the input
of k; F = J_F x for the original group k; Er = J_E x for its error; M the pulled-back Fisher metric at the node.
FE = <F, Er>_M, XE = <x, Er>_M, FF = |F|^2_M, XF = <x, F>_M, XX = |x|^2_M. Linearised UP = g_j (XE + FE).

- EN1. FE < 0 in at least 26 of the 32 pairs. Killed at 20 or fewer. It says the coder contracts on the relevant
  direction in the downstream metric. A low bar for a truncating coder: holding it does not confirm the mechanism.
- EN2, THE LINE THAT DECIDES. XE + FE < 0 in at least 26 of 32. Killed at 20 or fewer. EN1 holding with EN2 killed
  means: the contraction is there and damping beats the square; "the square gives the sign" is then false on this
  model. 21 to 25: unresolved.
- EN3, the right to interpret. Linearised UP and the finite E_up of swap stage `one` have the same sign in at least
  26 pairs and R1 at least .5. Killed at 20 or fewer or R1 at or under 0. If EN3 fails, EN1 and EN2 say nothing
  about E_up.
- Reported with no verdict: a_eff = -FE/FF, rho = -XF/FF, rho_E = -XE/FE where FE < 0, |Jx|/|x| = sqrt(FF/XX), each
  for MLP downstream (17 pairs) and attention downstream (15) apart, with and without q07s; every failure of the
  sign listed with its cause. M1's prediction, written before: failures concentrate where attention is downstream.
- Brackets resample quadruplets and windows together. The 32 pairs come from 8 quadruplets already seen: this is a
  test of mechanism on known panels, not of generalisation.
- True by construction, never a finding: the polarisation identity; FE = -a FF for a scalar contraction.
