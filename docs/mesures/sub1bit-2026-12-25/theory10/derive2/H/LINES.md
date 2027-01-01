# LINES of the derived gains, sealed by the main session before the stages fit and run

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. Follows point 391 inside the theory plan the operator validated (point 379); thresholds fixed by the main session in
the brief (point 392), before the agent wrote any code. No block-local gain, R2, cosine, damage size, nor any loss of the four
partial sets or of a new network has been read on any real window.
Main session's notes, written before the stages:
- Rule added to V0. If V0 fails ONLY because some gain networks have values that are not finite, those networks read FAILS
  on that set and the other lines are read with the same thresholds by the main session's own code on `derived.npz`. Any
  other failure of V0: nothing is read.
- My forecasts, as odds. H1 (SHR on `full`): predicts 30 %, partial 40 %, fails 30 %. H2: at least one of the six probes
  predicts `full` 55 %; if one does, it is a NAT probe rather than an ISO one 65 %. H3: TRAJ composes (5 of 5) 35 %; at
  least one block-local set composes 20 %. H0: FS over REAL is above 1.5 in each of the four partial sets 70 %; the ratio
  is larger for `late` than for `early` 60 %.
- The best of six probes is not a result, as the draft says. If exactly one probe predicts and the others fail, I will
  write "one size and one direction of probe gives the level" and nothing more.
- A set where FS already predicts does not test the gains (the reader's note), and I will not count it for H3 in the text.
- Whatever the verdicts, the gains by group and the damage by group are exploratory.


**Object.** SPEC.md. Amounts in nat, 16 lot windows. rel_X = (L_X - L_REAL_c) / L_REAL_c, a ratio of means. phi_X = (L_FS_c - L_X) / (L_FS_c - L_REAL_c). Brackets: 2.5 and 97.5 %, 4,000 resamplings of the lot windows.

**State of knowledge at the time of writing.** Known on `full` (point 391): REAL 2.556, FS 7.249 (rel +1.84), one fitted gain 3.077 (+.20), TRAJ 2.503 (-.02); all 54 TRAJ gains in [-1, 0]. Not known, not printed, not saved: any block-local gain, R2 or cosine, the damage, and every loss of the four other sets, REAL and FS included. The gate ran the networks on one window outside the lot and kept only "finite or not".

**Verdict of a gain set on a set of groups.** PREDICTS THE LOSS: bracket of rel inside [-.15, +.15]. FAILS: bracket wholly outside [-.30, +.30]. Else PARTIAL.

| line | statement | holds | killed or fails | the number that decides |
|---|---|---|---|---|
| **V0** validity | On `full`, REAL and FS are those of F and TRAJ is that of G; gains 0 is FS_c, exact dE is REAL_c; arrays finite | every window within 1e-5 nat, all finite | any fails: **nothing below is read** | the worst window |
| **H1** shrinkage | SHR, read at the clean point with no probe, predicts the loss of `full` | PREDICTS | FAILS | rel of SHR on `full` |
| **H2** probes, six lines | The gains of one probe predict the loss of `full` | PREDICTS | FAILS | rel of that probe on `full`, each read on its own |
| **H3** composition, eight lines | A gain set predicts the loss of all five sets of groups | PREDICTS in 5 of 5: COMPOSES | any other count: DOES NOT COMPOSE | the worst of its five brackets |
| **H0** reported | L_REAL_c, L_FS_c and L_FS_c / L_REAL_c | no verdict | no verdict | none |

**Reported either way.** L, rel, D_X / D_FS with D = mean KL(REAL_c || X), top-1 agreements, cross-entropy; phi where the lower end of L_FS_c - L_REAL_c is above .2 nat, else "not defined". The reader prints a note on a set where FS itself PREDICTS: that set does not test the gains. Exploratory, no verdict: each gain set against TRAJ, the gains by group, the damage by group, R2.

**What the lines can say.**
- A held H1 or H2 is a prediction of the joint loss from 54 block-local numbers plus the 55 clean-stream errors. No pass of a jointly coded model enters it.
- A held H3 says the same numbers serve for other sets of coded groups, at this rate.
- If TRAJ holds on `full` and fails elsewhere, gains fitted on the full damage are tied to that damage.
- If H1 holds, the change of the error under damage has about the size of the shrinkage already visible at the clean point.

**What they cannot say.**
- **A held H1 or H2 is still not a derivation of the gain from the coder's parameters** (rate, shape, scale rule). The gains are measured on the coded weights.
- The probe sizes .25, .5 and 1 were chosen by hand, and so were the two directions.
- **Six probes were tried.** The best of six is not a result. H1 has no such choice.
- One rate, one coder, one model, and text of the same split for the fit and for the lot.
- The networks need the clean stream, and the original weights. They cannot be deployed.
- A right loss is not the right outputs. D_X / D_FS is reported and has no line.
- A failed H1 does not kill the gain model. SHR also reads any part of the error that lies along F at the clean point without being a gain (toy B).
- The brackets carry the 16 lot windows only: not the choice of the 8 fit windows, nor the draw of the Gaussian directions.
- On a set where FS is already close, a PREDICTS says nothing about the gains.
- The five sets overlap and share the lot. Five PREDICTS are not five independent confirmations.
- FAILS and PARTIAL do not say why: a wrong gain, a gain that depends on the size of the damage and the part of dE that no gain carries look the same here.
