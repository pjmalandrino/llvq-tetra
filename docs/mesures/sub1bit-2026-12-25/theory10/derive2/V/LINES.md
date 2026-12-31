# LINES of the confirmation experiment, sealed by the main session before the stages fit and run

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. Follows agent 2's review (point 406) inside the theory plan the operator validated (point 379); the lines were fixed
by the main session in the brief (point 407) and in one addition (the size-matched stand-ins, B3 and B4), before any number.
Nothing has been read on the new lot, not even REAL or FS; no loss, distance or J of a new stand-in has been read anywhere.
The stages build and gate ran before this seal and printed identity gaps only.
Main session's notes, written before the stages fit and run:
- My forecasts, as odds. A1: 85 %. A2: 75 %. A2c (5 of 5): 10 %. A3: 90 %. B1: 85 %, and the random structure ends UNDER
  the real loss (it answers so little that it is close to no response): 70 %. B2: 90 %. B1n: 70 %. B2n: 85 %.
  B3: 80 %. B3n: 70 %. B4: 55 %. B4n: 50 %. Part C: the term after the head, L_add - L_REAL, is positive: 60 %;
  KL(REAL || add) under KL(REAL || CUT): 40 %.
- B1, B2 and their "n" twins compare structures of equal size whose answers differ in amplitude too; I will not read
  them as a statement on direction. B3 and B4 are the lines on direction, with the agent's three caveats kept: matched
  on one probe, one number a group, and a large c amplifies what a random subspace adds that the original never did.
- A1 to A3 repeat known results on new text of the same split: a confirmation, not a new finding.
- If A2 fails or is partial on the new lot, point 401's S1 is weakened and I will say so in the same breath.


**Object.** SPEC.md. Amounts in nat, 16 windows of `lot2.json`. rel_X = (L_X - L_REAL) / L_REAL. D_X = mean KL(REAL || X). J = (L_CUT - L_REAL) - (L_FS - L_RECON). Ratios of means; brackets 2.5 and 97.5 %, 4,000 resamplings of the windows, the same draws for every quantity.

**State of knowledge at the time of writing.** Known: all of `../S/` on the windows of `../N/lot.json` (FS over REAL 1.82 to 3.05; CUT within 15 % on 4 sets of 5, PARTIAL on `early`; J 1.663 on `full`, positive in the five sets). So A1, A2 and A3 repeat known results, and A2c is expected to miss. Not known, not printed, not saved: any loss on the new lot, REAL and FS included; any loss, distance, size or gain of CUT_perm and CUT_next on any window, plain or scaled; any c_k; any number of part C.

| line | statement | holds | fails | the number that decides |
|---|---|---|---|---|
| **V0** validity | four identities; the three structures have the coder's sizes; CUT is that of `../S/`; REAL and FS finite | every window and set within 1e-5 nat; 696 neurons in 28 blocks; ranks 168 / 120 / 120 / 168; CUT within 1e-6 | any fails: **nothing below is read** | the worst window |
| **A1** | FS over REAL above 1.5 | lower end above 1.5 in the five sets | one set misses | the worst bracket |
| **A2** | CUT predicts the loss of `full` | bracket of rel inside [-.15, +.15] | wholly outside [-.30, +.30]; else PARTIAL | rel of CUT on `full` |
| **A2c** | CUT predicts the five sets | 5 of 5: COMPOSES | else DOES NOT COMPOSE; the count is printed | the worst of five |
| **A3** | J above 0 | lower end above 0 in the five sets | one set misses | the worst bracket |
| **B1** | the coder's choice matters for the loss of `full` | abs(rel(CUT_perm)) - abs(rel(CUT)): bracket above 0 | bracket under 0: KILLED; else UNDECIDED | that difference, paired |
| **B2** | the coder's choice matters for the outputs on `full` | D(CUT_perm) / D(CUT): bracket above 1 | bracket under 1: KILLED; else UNDECIDED | that ratio, paired |
| **B1n, B2n** | the same for CUT_next | same | same | same |
| **B3** | at matched size, the DIRECTION the coder kept matters for the outputs on `full` | D(CUT_perm_s) / D(CUT): bracket above 1 | bracket under 1: KILLED; else UNDECIDED | that ratio, paired |
| **B4** | the same for the loss of `full` | abs(rel(CUT_perm_s)) - abs(rel(CUT)): bracket above 0 | bracket under 0: KILLED; else UNDECIDED | that difference, paired |
| **B3n, B4n** | the same two for CUT_next_s | same | same | same |

**B1 and B2 compare structures of equal SIZE**: same neurons a block, same ranks. Their answers differ in amplitude as well as in direction. **B3 and B4 compare answers of equal AMPLITUDE under one probe**: matched on NAT_0.5, not on the real damage. The factor c_k is a fitted number, one a group, block-local.

If a new network has values that are not finite on a set, it reads FAILS there and the rest is read; J is then not defined on that set, which misses A3; a B line whose stand-in or CUT is not finite on `full` is NOT READ.
**Reported, no verdict.** Part C: the two terms of J, KL(REAL || add) against KL(REAL || CUT), the logit defect. Exploratory: sizes, gains and cosines of the three stand-ins, block by block; rel and D / D_FS of every stand-in in the five sets; the c_k by kind and half of depth; the gains of the scaled stand-ins under both probes; share of the coder's score held by each.

**What the lines can say.**
- A1, A2, A3 held: the readings of `../S/` are not an accident of its 16 windows.
- B1 and B2 held: at the same number of neurons and the same ranks, the coder's choice gives an answer closer to the coded network than a random choice, or than its own second choice. Amplitude and direction are not separated.
- B2 and B3 held: the direction counts for the outputs, beyond the amplitude measured under one probe. B4 says the same of the loss.
- B2 held and B3 not: the amplitude is enough to explain what B2 saw, within the bracket.
- B3 KILLED: at matched size the other structure is closer to the coded network than the coder's own.
- B2 held and B1 not: the outputs tell the structures apart, the loss does not.
- B1 or B2 KILLED: the coder's choice is not what makes CUT work. The amount removed is enough.
- Part C: how much of J is there once the logits add, and how much is a defect of the logits.

**What they cannot say.**
- **The new lot is still train text of the same split.** Same corpus, same 1,024-token windows. It confirms on windows, not on another text.
- **Same size in parameters is not same size of answer.** CUT_perm and CUT_next keep less of the energy, so they should answer less. A held B1 or B2 can come from that alone. B3 and B4 are there for that.
- **Matched under one probe is not matched on the trajectory.** The real damage differs from NAT_0.5 in direction and in size, and the answers are not linear. The ratios under ISO_0.5 show how far c moves with the probe. A held B3 or B4 can still hide a residual mismatch of amplitude.
- **c_k can be large**, since a random subspace answers little. A large c also amplifies the part of that answer that has nothing to do with the original's. A held B3 is then partly a statement on amplified noise.
- c_k is one number for a whole group: q, k, v and o are not matched one by one, nor are positions or channels.
- **A random subspace in the coder's metric is one family of alternatives among many.** One draw a block, one seed, uniform in the output space. The spread over draws is not measured.
- CUT_next is a poor structure by the coder's own score, by construction. It is not a rival choice.
- A random structure can lower or raise the loss. B1 uses distances from REAL, in either direction.
- **RECON is an artificial network.** No coder makes it. J is an interaction between two interventions, not a cause.
- **Part C locates the interaction relative to the head, and does not give its cause.** The last norm counts as before the head.
- J depends on the scale: it is an interaction in nat of KL. In another unit it can change size or sign.
- CUT uses the coder's choice, made on 32 train windows. The clean-stream errors are measured, not derived.
- One rate, one coder, one model. The five sets overlap and share the lot; the brackets carry the 16 windows only.
