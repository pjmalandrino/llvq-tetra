# LINES of experiment W, DRAFT. The main session edits it, renames it LINES.md and seals

**Object.** SPEC.md: the .970 b/w container of the hand recipe, untrained, against the .5 b/w one of `../V/`. Amounts in nat, the 16 windows of `../V/lot2.json`. rel_X = (L_X - L_REAL) / L_REAL. J = (L_CUT - L_REAL) - (L_FS - L_RECON). Ratios of means over windows; brackets 2.5 and 97.5 %, 4,000 resamplings of the windows. The same windows and the same draws serve both containers.

**State of knowledge at the time of writing.** Known: `../S/` and `../V/` at .5 b/w. On these 16 windows, `full`: FS over REAL 2.848 [2.772, 2.929], rel of CUT +.084, J +1.573. Known of the .970 container: what its build logged, the KL of the same recipe on validation text (.944 nat on 44 windows of 2,048 tokens; the 518 stored tensors are bit-identical to that build's; there block 0's attention is coded and the first position follows the container), and the sizes of its structure. Not known, not printed, not saved: any loss, distance, ratio or J of any network of W on any window.

| line | statement | holds | fails | the number that decides |
|---|---|---|---|---|
| **V0** validity | five identities; the 28 stream errors the build logged come back; sizes as announced; arrays finite | every window and set within 1e-5 nat; logged errors within 1e-4 relative; 1,464 neurons, 480 value channels, ranks 336 and 240; REAL, FS, the solo losses and the stream sizes finite | any fails: **nothing below is read** | the worst one |
| **W1** | FS over REAL above 1.5 on `full` | bracket above 1.5 | bracket under 1.5: KILLED; else UNDECIDED | that ratio |
| **W2** | FS over REAL is LOWER at .970 than at .5 b/w, `full` | paired bracket of ratio(.970) - ratio(.5) under 0 | bracket above 0: KILLED; else UNDECIDED | that difference |
| **W3** | CUT predicts the loss of `full` | bracket of rel inside [-.15, +.15]: PREDICTS | wholly outside [-.30, +.30]: FAILS; else PARTIAL | rel of CUT on `full` |
| **W4** | J above 0 on `full` | bracket above 0 | bracket under 0: KILLED; else UNDECIDED | J |

The number of sets where CUT predicts is printed. If CUT is not finite on `full`, W3 reads FAILS and W4 is NOT READ. If RECON is not finite there, W4 is NOT READ.

**Reported, no verdict.** The ratio FS over REAL of the four other sets. REAL and FS over the sum of the solo losses (1.20 and 3.41 at .5 b/w, on the FIRST lot: other windows, not paired). NORESP over REAL. D_CUT / D_FS. The relative size of the damage by quarter of depth. Everything by set, beside the .5 b/w values.

**What the lines can say.**
- W1 held: the original answer to damage is worse than the coded one on a second container too.
- W3 and W4 held: the restriction to the coder's structure gives most of that difference there too, although the structure of v and o has another form.
- W2 held: the two containers do not have the same ratio, on the same text.

**What they cannot say.**
- **W2 is not a statement on the rate alone.** The .970 container was coded block after block on the DAMAGED stream, with closed-form re-fits of o and down that compensate upstream damage. The .5 one was coded one group at a time inside the ORIGINAL model. A difference between the two mixes the rate, the form of the structure (value channels against ranks) and the mode of calibration.
- **The clean-stream error of the .970 container is not that of a coder calibrated on the clean stream.** Its re-fits aim at the damaged input. At the clean point part of E_k(h*_k) is a correction with nothing to correct. FS keeps that correction and cancels its response: FS over REAL can be raised by this alone.
- **CUT leaves out the re-fits.** It uses the original o and down. If W3 fails, the re-fits may be the cause and not the structure. This design does not separate the two.
- **Route (a) for q and k carries the quantizer's error in the span**, and projects in the plain output space, not in the recipe's metric. The q and k pieces of CUT are thus approximations of what the coder kept. The MLP, v and o pieces are exact restrictions.
- CUT reads the first position's key and value from the container, from block 3 on. They are the original's constants, so CUT and Q agree there by construction.
- W1 to W4 rest on 16 train windows of one corpus. The brackets carry the windows only: one container a rate, one build, one model.
- The loss at .970 b/w is smaller. J in nat is therefore not comparable with J at .5 b/w. J over L_REAL is printed beside it.
- L is the KL of a network with the attention of block 0 original and the first position restored. It is not the loss of the shipped container.
- NORESP on a partial set also removes the answer of the original groups. It does not isolate the coded ones there.
- RECON is an artificial network. J is an interaction between two interventions, not a cause.
- The external reference of V0 checks the coded weights and the stored vectors through a stream error. It is not a loss, and it uses text that calibrated the container.
