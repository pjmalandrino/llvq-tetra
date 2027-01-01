# LINES of the dose arm (P9), sealed before any run on the real model

Sealed by the main session on 2026-12-30, hashes in SEAL.sha256 beside this file. Source: SPEC.md section 6 (Opus
agent), copied without change below. Operator's go: journal point 353 (the three theory experiments may run tonight,
each sealed before it runs). Stages run: gate, tan, fin. The optional source dial (src) is not run tonight.
Windows: N/lot.json, 16 WikiText-2 train chunks. No validation window, no test split.
The agent's odds at the end are its own estimate and bind nothing.

> **P9, the dose arm.** 8 small-context panels, q07s apart, 16 train windows of N/lot.json, .5 b/w. The gated groups' error response is rotated by R(t) at fixed node, sources, transports, GN and FIXED. Pooled over 7 panels and 2 isotropic seeds, debiased, brackets over quadruplets, windows and seeds together.
> - **P9a, PRIMARY.** rho_mean = rms mean DIRECT at 90 degrees over the real one, <= .5.
> - **P9b.** rho_size >= .67.
> - **P9c.** rho_mean of the band null <= .5.
> - **P9d.** Finite response dial, 8 windows: C(t) - C(0) against (cos t - 1) D(0) + sin t D_r, no fitted scale: R1 >= .4 and slope in [.5, 2] at 180 degrees, and at 90 for each seed.
> - **Reading.** A: P9a and P9b hold: the direct term is large in the mean because its contributions share a sign; coherence explains it. B: P9a holds, P9b fails: the alignment is token by token first; "coherence" is not the word. C, KILL: rho_mean >= .7: any response of equal norm gives the same direct term, and C2 is dead. Between .5 and .7: unresolved. If the bracket of rho_mean contains .5, the verdict is given with "not separated".
> - P9c fails while P9a holds: the cause is the subspace the error lives in, not its direction inside it.
> - P9d fails: at finite size the direct term does not steer the KL contrast. P9a to P9c stand, but nothing may be said on degradation.
> - **Reported either way**: every panel, q07s, both seeds, sizes and coherences of both parts, GN and FIXED under the finite dial, C and the KL level at every angle, whole-error dial included. The curve of DIRECT against t is not reported as evidence.

"Coherence explains the DOMINANCE" may be written only for outcome A, and as "DIRECT loses its mean at unchanged FIXED". No ratio of means is scored.

My odds: A .55, B .20, unresolved .15, C .10. P9c .70. P9d .50.
