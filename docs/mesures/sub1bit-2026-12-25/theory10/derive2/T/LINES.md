# LINES of the dose-by-response family, sealed by the main session before the stage run

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. Follows point 397 (the closest published analysis, arXiv:2609.11716, 4 bits) inside the theory plan the operator
validated (point 379); the lines were fixed by the main session in the brief (point 398), before the agent wrote any code.
No loss and no hidden error of the family has been read on any real window; the gates (CPU by the agent, GPU by the main
session) kept identity gaps and "finite or not" only.
Main session's notes, written before the stage:
- My forecasts, as odds. T1 holds (the whole original response is worse than none at full dose): 85 %. T3 holds over the
  six values: 55 %; if not, the minimum sits at a = -.75. T2 (the response helps at dose .03): holds 35 %, killed 45 %,
  not separated 20 %. T1h holds 75 %. T2h holds 40 %. L / t^2 equal within 20 % between the doses .03 and .1 at a = 0: 70 %.
  L at a = -1 and full dose lies under REAL's 2.556: 70 %.
- If T1 and T2 both hold I will write the allowed sentence and add at once that the dose is a counterfactual and that the
  published intervention is another one. If T2 is killed I will say that this family shows no counteraction in the loss
  and that it does not contradict the published result, which reads hidden error under another intervention at 4 bits.
- The crossing dose, if any, is an interpolation and is not quoted as a measurement.


**Object.** SPEC.md. L in nat; H = relative hidden error at the last state, median over positions, then mean over windows. R(t) = value at a = 0 minus value at a = -1. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the 16 lot windows.

**State of knowledge at the time of writing, all at t = 1 and on the same 16 windows.** REAL 2.556, FS (a = 0) 7.249. One common gain of -.397 gives 3.077 (`../G/`). Sets of gains a group, with means from -.35 to -.72, give 1.88 to 3.54, the lowest losses at the strongest damping (`../H/`). So L(1, a) is already known to fall from a = 0 to about -.4. Not known: a = -1, a = +.25, any dose under 1, any hidden error of the family. The gate keeps only gaps and "finite or not".

| line | statement | holds | killed or fails | the number that decides |
|---|---|---|---|---|
| **V0** validity | REAL and FS are those of F; a = -1 is h* + t x running sum; arrays finite | 1e-5 nat; 1e-5 relative | any fails: **nothing below is read**. Networks of the family not finite, and nothing else wrong: marked NOT FINITE, the rest is read | the worst window |
| **T1** | At full dose the original response HURTS | bracket of R(1) on L above 0 | KILLED: bracket under 0 | R(1), loss |
| **T2** | At dose .03 the original response HELPS | bracket of R(.03) on L under 0 | KILLED: bracket above 0 | R(.03), loss |
| **T3** | At full dose L increases with a over the six values | each of the five steps has its bracket above 0 | DOES NOT HOLD: reported with the place of the minimum | the five steps |
| **T1h** | T1 on the hidden error | bracket of R(1) on H above 0 | KILLED: bracket under 0 | R(1), H |
| **T2h** | T2 on the hidden error | bracket of R(.03) on H under 0 | KILLED: bracket above 0 | R(.03), H |

A bracket that contains 0 is NOT SEPARATED. A line that needs a network that is not finite is NOT READ.

**Reported, no verdict.** L, top-1, cross-entropy and H at the four places for the 25 networks; growth of H along depth; R at the four doses; L / t^2; by dose, the a of the lowest L and of the lowest H; the dose where R changes sign, interpolated in log t, on R and on R over the value at a = -1.

**Reading T1 and T2 together.**
| T1 | T2 | sentence allowed |
|---|---|---|
| holds | holds | On this model and along these errors, the effect of the original response on the loss changes sign with the dose |
| holds | killed | The original response hurts at both ends: no change of sign in this family |
| killed | any | Keeping the whole response is better than keeping none at full dose, even if a part of it is better still (T3) |
| any | not separated | Nothing on the sign at the small dose |

The same table serves T1h and T2h. If loss and hidden error disagree, both are stated.

**What the lines can say.**
- Each network is defined and its loss is exact. No expansion enters.
- R compares all of the response with none of it, at the same injected errors.
- If the sign changes, the cause lies in the size of the damage: the directions of the injected errors, the text and the weights are the same at every dose.

**What they cannot say.**
- **Scaling the errors by t is a counterfactual on the original network. It is not a coder at another rate.**
- The directions of the errors are those of the half-bit coder at every dose. A 4-bit coder errs elsewhere.
- a = -1 and a = +.25 are not networks that a coder produces. Nor is any a: the coded network changes its response group by group.
- **The published 4-bit analysis uses another intervention**: it replaces the update error by an orthogonal one of the same norm. Agreement or disagreement of signs is not a replication, nor a refutation.
- One model, one coder, train text.
- R reads the two ends only. If the best a is in the middle, R can be 0 while the response matters at every a (planted case of the reader). T3 and the lowest a by dose are there for that, and T3 exists at t = 1 only.
- T3 is not blind: the fall from 0 to about -.4 is known. Its open part is a = -1 to -.5, and a = +.25.
- The dose where the sign changes is an interpolation between four doses, on point estimates. It has no bracket. Its place depends on the scale on which R is read.
- H weighs channels by their size: a few very large channels of this stream can set it.
- A lower hidden error is not a lower loss.
- With 16 windows a bracket of this kind excludes a true value in about 8 % of draws, not 5 % (*computed*, `../F/read_fixed_synth.txt`). Five verdicts are read, on the same windows, without a correction.
