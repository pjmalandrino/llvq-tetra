# Second round, written after reading P1 to P9 on ONE window and before any mirror network is run (2027-01-01)

What the first round changed. PRUNE read 1.02 (predicted above 2.0): refuted as written. Both of its networks sit at 8.5 to 8.7 nat, near
the ceiling, so the ratio is blind there; that is my reading, tested here. NOISE read 1.16 (predicted under 1.2).
The algebra behind it, with E = Q - F the error as a FUNCTION of the input, e = E(h*), DE = E(h) - E(h*):
  |DF + e|^2 - |DF + E(h)|^2 = -2 <DF, DE> + |e|^2 - |E(h)|^2          (exact, one group, same h)
The first term is -2 a |DF|^2, a = <DE, DF>/|DF|^2, the lost response. It is not about size. It is odd in E. The second is even in E, and
zero if the error energy does not move. So the theory says: FLIP THE SIGN OF THE ERROR FUNCTION AND THE GAIN MUST BECOME A LOSS.

## Mirror test
Q_t = F + t E for t in {+.5, +.25, -.25, -.5}, E of the real .5 b/w coder, then E of CUT. The clean errors at +t and -t have the same norm at
every group and token. Same windows (first two of N/lot.json). Ratio r = L(fixed sources) / L(live).
M1. Real coder: r(+.5) in [1.2, 2.5], r(+.25) in [1.05, 1.6].
M2. Real coder: r(-.5) under .85, r(-.25) under .95.
M3. CUT: r(+.5) above 1.2 and r(-.5) under .85.
M4. Odd part dominates: |ln r(+t) + ln r(-t)| under half of |ln r(+t) - ln r(-t)|, both t, both errors.
Refuted if any ratio at -.5 is above 1, or any at +.5 is under 1.
Rival A (size of the error, saturation of the loss, "a damaged stream makes every block answer less"): r above 1 on both sides.
Rival B (compensation needs the re-fit, the original weights removed do nothing): M3 fails while M1 and M2 hold.
Confidence: M1 60 %, M2 75 %, M3 70 %, M4 65 %.
