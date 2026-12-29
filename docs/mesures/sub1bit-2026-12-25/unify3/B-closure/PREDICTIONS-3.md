# B-closure: sealed numbers for the class test (theory10/class), part A: the first factor

Asked by the coordinator at 22:31. Written after reading theory10/class/LINES-CLASS.md (e3ad432d), build.py and
cbench.py as they stood at 22:50 (design only: no number of that run exists; its directories windows/ and stats are
empty or absent), journal points 254 to 261 (with A-weights' smoke kappas .000, .35, .41, .43, .52, .71 quoted in
the lines), the coordinator's message of 22:53 (another lead: a first-order coherence factor of 1.0 to 1.3 on the
containers where K0 / sum is 3.2 to 3.8), and my own CPU tables of 22:49 (cpu/thin.npz, cpu/classq.npz; original
Qwen3-0.6B-Base, 8 validation windows of 512, no coded group of the class test built or run by me).
What my tables say (measured, 8 windows of 512):
- a pure thinning of the MLP writers of blocks 1..27 by q = .36, the original network carrying it (the K0 form):
  K0 2.479 nat, sum of the 27 singles .469, K0 / sum 5.29; the superposition of the singles' final gaps read at the
  head .922 (1.97 times the sum; 1.39 at .3 of the amplitude); the same gaps made incoherent by random signs 1.08.
  K0's final stream is at tan^2 = 4.1 from the clean one: the K0 recursion of a coherent loss is UNSTABLE (a full
  response on a thinned stream), so K0 / sum has no perturbative closed form; the superposition has one.
- my reading of the six candidates' own coherent loss q = -tr(L C W')/tr(W C W') (C unweighted, my windows): sign
  code q/D = .81 (D .36 to .54 over blocks 1..26, q .34 to .46); pruning, plain SVD cut, deletion q/D = 1.00
  (within .05 by block); RA has q = D by construction; noise q = 0.

Closed form (zero pass a candidate once the original's table exists: the single KL s_k of a thinning of each
writer by q0, one suffix pass of the ORIGINAL a writer):
    PS   = sum_k s_k [ (q_k/q0)^2 + r (D_k - q_k^2)/q0^2 ]               r: cost of incoherent over coherent energy
    SUP  = c_coh sum_k s_k (q_k/q0)^2 + c_inc sum_k s_k r (D_k - q_k^2)/q0^2
with c_coh = 2.0 to 2.3 at these amplitudes (my table; 1.39 in the small-amplitude limit), c_inc = 1.08, r = 1.15
(assumed, not measured: range .8 to 1.5). K0 is NOT given by a closed form; my number for it is the measured
blow-up of the coherent part (5.3 to 6.5 times its singles) plus the incoherent part amplified 1.5 to 2.5 times.

## Sealed, per class (the class test's own readouts: PS, SUP, K0 on 32 validation windows of 1,024, 26 MLPs)
          SUP / PS   line            K0 / PS   line
  N       1.08       [1.00, 1.20]    1.00      [.85, 1.20]
  S       1.38       [1.20, 1.60]    2.9       [2.1, 4.0]
  P       1.50       [1.30, 1.80]    3.3       [2.4, 4.5]
  R       1.50       [1.30, 1.80]    3.3       [2.4, 4.5]
  RA      1.50       [1.30, 1.80]    3.3       [2.4, 4.5]
  M       1.50       [1.30, 1.80]    3.3       [2.4, 4.5]
C1 (ORDER). K0 / PS of N is the lowest of the six by a factor of at least 2. Odds .85.
C2. Among P, R, RA, M (same D, same q): the largest K0 / PS over the smallest is at most 1.35, and the same for
    SUP / PS at most 1.20. Odds .55. (This is the claim: at equal clean error the first factor is fixed by the
    coherent share q^2 / D and by nothing else of the class.)
C3. S sits below the mean of P, R, RA, M on both ratios. Odds .60.
C4 (level of the plain sum from the original alone). The six PS are within a factor 1.6 of one another, and each
    within [.75, 2.0] nat. Odds .45 (r is assumed; my windows are 512 tokens, theirs 1,024).
Each line is refuted by its own bounds. If the test's own q_k and D_k (it computes kC and DC in the clean metric
before its seal) differ from mine by more than .05, the closed form is to be rescored with its numbers and that
rescoring is not blind for the level, only for the form.
What it needs: nothing more from me. Their K0, PS, SUP by class.
