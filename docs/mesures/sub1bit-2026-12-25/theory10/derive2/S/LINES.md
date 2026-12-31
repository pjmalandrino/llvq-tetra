# LINES of the structure experiment, sealed by the main session before the stages fit and run

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. Follows points 394 to 396 inside the theory plan the operator validated (point 379); thresholds fixed by the main
session in the brief (point 395), before the agent wrote any code; RECON, the split along the trajectories and the stream
sizes were added at agent 2's request (point 396), before any number. No gain or share of CUT or REFIT, no loss of a new
network, no split and no stream size has been read on any real window. The stages build and gate ran before this seal and
printed identity gaps only.
Main session's notes, written before the stages fit and run:
- What was already known, beyond the draft's paragraph: on 28 December the mask route as a LAW failed over ten containers
  (`mask/RESULTS.md`: the response from the removed neurons within 15 % on 3 of 10, mean error 26.8 %), while it was close
  on this container. So a held S1 here would not be a new law; what is new in this design is the exact network, the five
  sets, the attention cut, and the outputs.
- My forecasts, as odds. The coder re-fits `down` and `o` so that the kept part carries the clean output of the removed
  part; CUT does not. So I expect CUT to answer LESS than the coded group and to end UNDER the real loss. S1 (CUT predicts
  `full`): 25 %; if it does not, rel of CUT on `full` is negative: 70 %. R1 (REFIT predicts `full`): 50 %. S2 (CUT
  composes): 10 %. R2 (REFIT composes): 25 %. S3: 5 %; R3: 20 %; D / D_FS of REFIT on `full` under .25: 50 %.
  Structure carries more than half of the squares of the lost answer in the MLPs along the full trajectory: 80 %.
  RECON alone stays close to FS on `full` (rel above +1): 60 %.
- Two stand-ins are tried. If only one predicts, I name it and say that two were tried.
- A held R1 with a failed S1 says the re-fit matters; it is still a description from the coder's own float pass, and the
  clean-stream errors are measured, not derived.


**Object.** SPEC.md. Amounts in nat, 16 lot windows. rel_X = (L_X - L_REAL_c) / L_REAL_c. D_X = mean KL(REAL_c || X). Ratios of means; brackets 2.5 and 97.5 %, 4,000 resamplings of the lot windows.

**State of knowledge at the time of writing.** Known: points 387 to 394, so L_REAL_c and L_FS_c of the five sets, and the coded gains by group under three probes. Not known, not printed, not saved: any gain or share of CUT or REFIT, c, any loss of a new network, the split along the trajectories, the stream sizes.
**Not blind on the MLPs.** `../../mask/RESULTS.md` (28 December, same container, validation windows, another law) already put the answer of the REMOVED neurons in a recursion. On this container the loss came within .3 % (law MA, with the attention's answer still read by a probe) and the removed share was close to the measured one (.44 against .43, median over MLPs). At .6 to 1.0 b/w on the same model it read 11 to 41 % too high. The attention cut has never been tried.

**Verdict on the loss.** PREDICTS THE LOSS: bracket of rel inside [-.15, +.15]. FAILS: wholly outside [-.30, +.30]. Else PARTIAL. **On the outputs.** REPRODUCES: bracket of D_X / D_FS under .10. DOES NOT: its lower end above .50. Else PARTIAL.

| line | statement | holds | fails | the number that decides |
|---|---|---|---|---|
| **V0** validity | REAL_c, FS_c are those of H in the five sets; R = Q gives REAL_c, R = F gives FS_c; REAL_c, FS_c and checks finite | every window within 1e-5 nat | any fails: **nothing below is read** | the worst window |
| **S1** level | CUT predicts the loss of `full` | PREDICTS | FAILS | rel of CUT on `full` |
| **S2** composition | CUT predicts all five sets | 5 of 5: COMPOSES | else DOES NOT COMPOSE | the worst of five brackets |
| **S3** outputs | CUT reproduces REAL_c on `full` | REPRODUCES | DOES NOT | D_CUT / D_FS on `full` |
| **R1, R2, R3** | the same three for REFIT | same | same | same |

If a new network has values that are not finite on a set, it reads FAILS there and the others are read. **Reported, no verdict:** CUT_g and RECON; L_FS - L_CUT, L_FS - L_RECON and their sum against L_FS - L_REAL; the split of the lost answer along the trajectories; the stream sizes; the gains against `../H/fit.npz`.

**What the lines can say.**
- A held S1: with the clean-stream errors given, the level of the joint loss follows from the original weights and the coder's choice of what to keep. No number is fitted to any damaged stream.
- A held S2: the same holds for other sets of coded groups, at this rate.
- S1 failed and R1 held: the closed-form re-fit of `down` and `o` matters for the answer to damage, the quantizer does not.
- Both failed: structure as defined here does not carry the correction. RECON says what the other part does alone.

**What they cannot say.**
- **CUT uses the coder's choice of structure, which was made on calibration data** (32 train windows): which neurons, which subspace. "No fitted number" is not "no data".
- **The clean-stream errors E_k(h*_k) are measured on the coded weights.** Only the answer to damage is derived.
- One rate, one coder, one model. The mask experiment above got worse as the rate rose.
- The networks need the clean stream and the original weights. They cannot be deployed.
- For the attention, CUT is one definition among several (SPEC section 2). A failure there does not separate "structure is not the cause" from "this cut is not the right one".
- REFIT is the builder's float twin, not the exact state just before the quantizer.
- S1 can hold by compensation between attention and MLP. S2, S3 and the table by kind are there for that.
- A right loss is not the right outputs: S3 is read apart from S1.
- A coded group answers less than F for two reasons that CUT does not separate: fewer parts, and a cut chosen on clean text.
- The split structure + reconstruction is exact but its parts are not orthogonal: their shares do not add to 1. The two effects on the loss need not add either.
- The five sets overlap and share the lot. Two stand-ins are tried; the better one is not a result by itself.
- The brackets carry the 16 lot windows only.
