# LINES of the shape family, sealed by the main session before the stage run

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. Follows point 402 inside the theory plan the operator validated (point 379); the lines were fixed by the main session
in the brief (point 403), before the agent wrote any code. No network with a source other than COD has been read on any
real window; the gates kept identity gaps and "finite or not" only.
Main session's notes, written before the stage:
- As the draft says, U2, U2h and U3 are lines on ISO alone, with thresholds near 3.7, 2.4 and 5.8.
- My forecasts, as odds. U1 (the response damps an isotropic error in hidden error at dose .03): holds 20 %, killed
  60 %, not separated 20 %. U1L: holds 15 %. U2: holds 75 %. U2h: holds 75 %. U3: holds 65 %. Among the five sources at
  dose .03, the largest A belongs to NAT or OUT rather than to COD: 55 %. PERM within 25 % of COD in A at dose .03: 60 %.
- If U1 is killed and U2 holds, the allowed sentence is "the shape sets the size, not the sign", and the candidate that
  would reconcile this journal with the published 4-bit analysis is dead in this family; I will say so.
- The cosine between the error a block reads and its response is reported, not judged; it is the statistic nearest to
  the published one and I will quote it with that caution.


**Object.** SPEC.md. A = L(a = 0) / L(a = -1), ratio of the means over 16 windows. A_h: the same on the relative hidden error at the last state (median over positions, then mean over windows). Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows, the same draws for every network.

**State of knowledge at the time of writing.** The COD networks are known, from `../T/read_dose.txt`: A = 3.69, 8.49, 5.76 and A_h = 2.42, 3.22, 2.88 at the doses .03, .3, 1. No network with another source has been read. The gates keep gaps and "finite or not" only. **So U2, U2h and U3 have a known numerator: they are lines on ISO alone.** U2 needs A(ISO) under about 3.7, U2h needs A_h(ISO) under about 2.4, U3 needs A(ISO) under about 5.8.

| line | statement | holds | killed | the number that decides |
|---|---|---|---|---|
| **V0** validity | COD is T; a = -1 is h* + t x running sum, five sources; norms equal; arrays finite | 1e-5 nat; 1e-5 relative; 1e-5 relative | any fails: **nothing below is read**. Networks other than COD not finite, and nothing else wrong: marked NOT FINITE, the rest is read | the worst window |
| **U1** | Dose .03, ISO: the original response HELPS on the hidden error | bracket of A_h under 1 | bracket above 1 | A_h(ISO, .03) |
| **U1L** | The same on the loss | bracket of A under 1 | bracket above 1 | A(ISO, .03) |
| **U2** | Dose .03: more amplification for the coder's errors than for isotropic ones | bracket of A(COD) / A(ISO) above 1, paired | bracket under 1 | the ratio, loss |
| **U2h** | U2 on the hidden error | the same on A_h | bracket under 1 | the ratio, A_h |
| **U3** | U2 at dose 1 | bracket of A(COD) / A(ISO) above 1, paired | bracket under 1 | the ratio at t = 1 |

A bracket that contains 1 is NOT SEPARATED. A line that needs a network that is not finite is NOT READ.

**Reported, no verdict.** The same numbers for PERM, NAT and OUT; A(COD) over A of each other source; the order of the five sources by A and A_h at each dose; the cosine of a block's response with the error it reads, and the growth of that error, by quarter of the depth, at doses .03 and 1; the cosines and the coherence of the sources.

**Reading U1 and U2 together (hidden error: U1, U2h; loss: U1L, U2).**
| ISO | COD against ISO | sentence allowed |
|---|---|---|
| holds | holds | On this model, at this dose, the response damps isotropic errors and amplifies the coder's: the sign depends on the shape |
| killed | holds | The response amplifies both, the coder's errors more: the shape sets the size, not the sign |
| killed | killed or not separated | The amplification is not special to the coder's errors: the candidate explanation is dead here |
| not separated | holds | The coder's errors are amplified more; nothing on the sign for isotropic ones |

A row that is not in the table gets no sentence beyond its two verdicts. If loss and hidden error disagree, both are stated.

**What the lines can say.**
- Every network is defined and its loss is exact. No expansion enters.
- At a given group and position the five sources have the same norm. What differs between two sources is directions only.
- PERM separates "shaped like a coding error" from "computed on this text". NAT and OUT show whether activation-like directions are enough.

**What they cannot say.**
- **An isotropic source is not a 4-bit rounding error.** A rounding error lives in weight space, depends on the input, and reaches the stream through the block's own output map. ISO is drawn in the stream.
- **Equal norms at the injection do not mean equal effects at the output, even without any response.** The 55 sources can add up or cancel (coherence), and the final norm and head weigh directions differently. A divides by the a = -1 network of the same source for that reason, but A itself changes with the size of the damage (3.7 to 8.5 for COD). Equal t is not equal damage, so a difference of A between two sources is a difference at equal injection.
- **The published 4-bit analysis uses another intervention, on other models.** Agreement or disagreement of signs is not a replication, nor a refutation.
- "Direction" includes the relations between groups and between positions. ISO has none; COD, PERM, NAT and OUT have some. The lines do not separate the direction inside one group from those relations.
- PERM has the norm of this text's error at each position, not its own. NAT is one other window, not a distribution.
- One model, one coder, train text, one draw of the noise.
- Five sources tried. Three of them have no line, and a finding on them is an observation.
- The cosine and the growth ratio of a block are medians over positions along the a = 0 network. They do not multiply up to A_h.
- A few very large channels can set the hidden error and the direction of NAT.
- With 16 windows a bracket of this kind excludes a true value in about 8 % of draws, not 5 % (*computed*, `../F/read_fixed_synth.txt`). Five verdicts are read on the same windows, without a correction.
