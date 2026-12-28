# M1: what the spectra of the stored maps should look like, frozen before rot/fit/*.pt is opened

Allowed by the main session after my checkpoint (one file in memory at a time, CPU, 2 threads, read only).
What I know of these files when writing: rot/fit.py and rot/base.py (code only). Each file holds, a group k, the
ridge maps `Z` (clean error on clean output, centred) and `Zp` (interaction on response), both D x D over |h|, fitted
on 20 train windows on the assembled coded stream. Convention read in the code: `e ~ g Z'`, `I ~ G Zp'`, so in my
notation `Q = -Z` and `P = -Zp`. Arms: r3, g3i0, one1 (0.6B; one1 is the 1.0 b/w container of theory7a), s_r3, s_one1
(SmolLM2-360M). I have opened none of them and seen no number computed from them. Already known to me and NOT blind:
the scalar shadows on the 0.6B at 1.0 b/w from other arrays (kappa .27 to .32, chi .80, matrix share about .76 at
.5 b/w, projector index .61 at .5 b/w computed from energies), written in NOTE.md before this file.

## Readings, for a real D x D matrix M with eigenvalues lam_i
    m(M)     = mean of Re lam = tr M / D
    im(M)    = sum |Im lam| / sum |lam|
    in(M)    = share of eigenvalues with -.05 <= Re lam <= 1.05 and |Im lam| <= .10
    pi(M)    = Var(Re lam) / (m (1 - m))            (only when 0 < m < 1)
    rms(M)   = sqrt(mean |lam|^2)
Eigenvalues are invariant under the similarity `P = S^(1/2) T S^(-1/2)`, so they read T without knowing S.
Medians over the MLP groups (odd k >= 3). Attention groups are reported beside, with no prediction.

## Why (NOTE.md, Theorems A, B, C)
A mask makes `P = S_r S^(-1)` under hypothesis H, similar to `T = S^(-1/2) S_r S^(-1/2)`: real spectrum inside [0, 1],
mean = the removed share, variance between `alpha m (1 - m)` (generic position, alpha = D/N = .333 on the 0.6B, .375
on SmolLM2) and `m (1 - m)` (an exact projector). The kept neurons' own coder and the ridge add a zero-mean matrix:
a complex scatter around that real spectrum. An unbiased additive coder gives a zero-mean random matrix, the visible
part of the weight error: eigenvalues scattered in the complex plane around 0, no sign.

## Lines
- X1 (containers one1, s_one1): median im(P) <= .25 ; median in(P) >= .85 ; median m(P) in [.20, .70]. Odds .50.
- X2 (additive r3, g3i0, s_r3): median |m(P)| <= .05 ; median im(P) >= .40. Odds .65.
- X3 (contrast): on each model, median im(P) of the container is under half that of r3. Odds .60.
- X4 (projector index, containers): median pi(P) in [.35, .80]: above generic position, under an exact projector.
  A scalar attenuation would give a value near 0. Odds .45. (The scatter of X1 inflates it; I do not correct.)
- X5 (clean map against response map, containers): im(Q) <= .30 in median, and m(Q) < m(P) on at least 22 MLPs of
  27 on the 0.6B and 25 of 31 on SmolLM2. Reason: the mask and the refit are chosen on the clean output, so the lost
  share of the clean output is selected to be small, and the lost share of the response to an inherited error is not
  (a regression to the mean under selection). Odds .60.
- X6 (size of a zero-mean P, r3 on the 0.6B): median rms(P) in [.06, .30]. If P were an iid matrix that explains
  `.47 x iota = .08` of the response energy, rms would be .20; a strongly non-normal product can sit far below. Odds .45.
Refuted: X1 if any of its three medians is outside on either container; X2 if any arm has |m(P)| > .05 or im < .40;
X4 outside the window on either container; X5 if either count is missed.
Mon Dec 28 19:35:36 CET 2026
