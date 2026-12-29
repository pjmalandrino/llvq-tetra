# LINES-F3: the corrected laws for additive coders, scored on the duel's bench (F-threebits, unify3, 2026-12-28)

Asked by the main session at the checkpoint (journal 257): the law for additive coders as a formula a programmer can
run, scored, sealed first. Code: `f3.py` (one arm), `main.sh` (the queue), the harness copied from theory10/ladder with
one path changed (`core.py`: SY) and one environment variable added (`law.py`: NWT, default 32, for the smoke only).
Hashes of this file and of the code are in LINES-F3.sha256; `main.sh` refuses to start if any of them moved.

## 1. The laws (notation of unify2/SYNTHESIS.md A.1; x the law's own stream at group k, H the clean stream)
G = F(H + x) - F(H): one pass of the ORIGINAL group. e: the group's clean error (one coded pass on the clean stream,
read once an arm, as every law of the journal does). Weights: Delta_m = coded - original, delta_m = |Delta_m|^2/|W_m|^2,
lambda_m = -<Delta_m, W_m>/|W_m|^2.

No probe on a displaced stream (the original and the weights only):
    K0    x+ = x + G + e
    K0k   x+ = x + (1 - kappa_k) G + e
          kappa_k = lambda_v + lambda_o (attention) or lambda_gate + lambda_up + lambda_down (MLP)        [first moment: weights]
                    + c_type x mean_m delta_m if the coder is a rounding (white), c = .8 attention, .15 MLP  [second moment, F2 a]
          for a calibrated coder the second term is left out (its noise is small where it was calibrated).
    K0s   x+ = x + (1 - kappa_k) G + sqrt(s_k) e
          s_k = sum_m sum_t |Delta_m in_m(H + x)|^2 / sum_m sum_t |Delta_m in_m(H)|^2, in_m the input the ORIGINAL group gives
          matrix m on each stream (hooks on the original's seven linear maps; position 0 out)             [F3: weights x original]
The two constants c come from theory10/direction/d (0.6B rounding 3 bits: kappa .040 and .007 at delta .0486; the 1.7B
at 4 bits agrees: .0085 and .0015 at .0108). They were never fitted on a KL.

Same three probe passes as v4 (train windows, the law's own stream; duel/laws.py fit4, unchanged random stream):
    v4    x+ = x + G + e - Q'G + (c - 1) eps + sqrt(r2 - c^2) |eps| z L'
    v4c   v4 + beta_c u,   u = x + G - Q'G + (c - 1) eps (the carried part),   beta_c = <u, w>/<u, u>,   w = eps' - c eps
          (the part v4 draws blind), read at the three probe scales and interpolated in t as c and r2 are; the draw's
          energy becomes r2 - c^2 - |beta_c u|^2/|eps|^2 (never below 0).
    v4a   v4c in attention groups, v4 in MLPs.
    v4b   v4 + b_u u + b_x xi, xi = e - eps (the explained part of the clean error), (b_u, b_x) the joint least squares of
          w on (u, xi): the law made exact in LOCAL energy on the train windows.
What still needs a probe: Q', c, r2, beta_c. What does not: G, e, lambda, delta, s_k.

Diagnostics, run after an arm's predictions are hashed: T (the assembly: the joint), oA (v4 with the TRUE interaction
in attention groups, at the law's own stream), oM (the same in MLPs). They use the coded group on a displaced stream
and are not predictions.

## 2. Arms, and what is blind
Tranche 1, KNOWN (duel/windows holds their joint, K0 and v4): q_g3i0, q_r3x1.5, s_g3i0, q_g3s0, s_g3s0, l_g3i0, l_g3s0,
s_r3x1.14. Tranche 4, known: q_g3i1, q_g3s1, s_g3s1. Tranche 3, known, 4 bits: q_g4i0, q_r4x1.53, s_r4x1.46, s_g4i0,
l_r4x1.5. Tranche 2, NEW, never assembled on this bench by anybody as far as the journal says: q_r3x1.0, q_g3i5,
s_g3i5, q_r4x1.9, s_r4x1.9, l_g3i1 (each law's prediction is hashed by f3.py before that arm's assembly).
What I had seen when this was written: the joint and the errors of K0, v4, F, v1 and the plain sum on the 23 known
arms of duel/windows (out/k0delta.txt); the group grain of theory10/direction/d on four arms (q_r3 at step x1,
q_g3i0 with OTHER weights than the duel's: theory10/chen/w/g3i0 has another hash than the duel's q_g3i0; b_r4, b_g3i0);
the block grain of the 23 arms (out/p2.txt); the residual reading res_{g3i0,r3,c1.0}.npz; the depth diagnostic of
q_g3i0. So: for me no known arm is blind in K0 or v4. Blind for me on EVERY arm: K0k, K0s, v4c, v4a, v4b, oA, oM. Blind
in every respect: the six new arms (of q_r3x1.0 I know the direction study assembled it on these windows; I have not
read its KL).
Before this file was hashed the script was run end to end against a MOCK of the harness only (mock/laws_mock.py: a
tiny random network, no model of the lab, seconds of CPU): it exercises every line of f3.py and judge.py and says
nothing about any result. A CPU smoke on the real 0.6B (2 validation and 2 train windows, under the lock
unify3/CPU-MODEL) is queued behind another lead's job; its outcome is in smoke_cpu.out when it exists. main.sh starts
with its own 2-window smoke on the GPU and stops if it fails. `judge.py` reads table.csv and prints every line's verdict.

## 3. Lines (errors are (law - joint)/joint in per cent, means over 32 windows)
G1 v4c on the failing cell. Stored v4 on the 11 known 3-bit arms: +18.5, -12.4 (Llama), -11.3, -11.5, -6.8, -7.0, +6.7
   (0.6B), +5.2, +10.2, +13.2, -4.5 (SmolLM2): mean absolute error 9.75, one arm outside 15 %. v4c: (a) within 15 % on
   every known 3-bit arm run; (b) its mean absolute error on those arms is under v4's by at least 2 points;
   (c) on q_g3i0 it is in [-7, +4]. KILL: v4c's mean absolute error is not under v4's on the arms run, or q_g3i0
   stays under -9. My odds: .45.
G2 which coherent part counts. On q_g3i0: v4a is above v4c (the MLPs' negative part left out), in [-4, +10]; v4b, the
   locally exact one, is at -9 or lower (the part against the clean error pulls it back under v4c). KILL of the
   reading "the two parts do not travel alike": v4b within 5 of zero and nearer zero than v4c. Odds that the
   reading stands: .5.
G3 the oracles (R3 of PREDICTIONS-5.md). On q_g3i0: oA has an error in [-4, +4] and a final energy ratio of at least
   .96 (v4: about .88); oM has an error of -8 or lower. KILL: oA under -7. Odds: .55.
G4 K0k on roundings (no probe). q_r3x1.5: |error| at most 12 (K0 +34.8). On the known rounding arms run among
   q_r3x1.5, s_r3x1.14, q_r4x1.53, s_r4x1.46, l_r4x1.5 its mean absolute error is under K0's (11.4 on the five).
   Said beforehand: it WORSENS q_r4x1.53 (K0 +1.3) and s_r3x1.14 (K0 -8.5, a saturated arm). New arms: on q_r3x1.0
   K0 is 8 to 16 % high and K0k within 8; on q_r4x1.9 K0 is 3 to 14 % high and K0k within 7. KILL: K0k's mean
   absolute error above K0's on the rounding arms run, or K0 low on q_r3x1.0. Odds: .6.
G5 K0s on calibrated coders (no probe). (a) the median over groups of s_k at the end of the recursion is above 1 on
   every independent GPTQ arm, and s - 1 under sequential calibration is under half of the independent value on each
   model. (b) K0s takes back at least a third of K0's error on the three independent 3-bit arms: above -23 (q),
   above -9.2 (s), above -16.8 (l). (c) it raises no sequential arm whose K0 is already too high by more than 5
   points. KILL: s at most 1 on an independent arm, or K0s farther than K0 on 2 of the 3 independent arms. Odds: .5.
G6 the new arms. v4c's mean absolute error on the six is at most v4's; on q_g3i5 v4 is low (-6 to -16) and v4c is
   above it. KILL: v4c farther than v4 on 4 of the 6. Odds: .5.
Reported whatever falls: the table by regime of K0, K0k, K0s, v4, v4c, v4a, v4b (mean absolute error, worst arm,
arms within 15 %), with v4's and K0's stored values beside the rerun ones.

## 4. Cost and order
One arm: the fit (as v4's), seven recursions of the original with draws, three diagnostics with the coded group:
about 9 minutes on the Mac GPU for the 0.6B (*estimated* from the ladder's 12 minutes an arm with builds), plus 4
to 6 minutes when GPTQ weights must be rebuilt (gq2.py, as the ladder did). `main.sh "1 2" 9000`: tranches 1 and 2,
about 2 h 30, arms cut beyond the allowance. No download. The lock encoder-law/GPU-BUSY is taken and released by
main.sh, which first waits for theory10/e1/GPU-FREE and first runs a 2-window smoke.
