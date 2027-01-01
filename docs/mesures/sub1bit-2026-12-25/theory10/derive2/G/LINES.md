# LINES of the gain model, sealed by the main session before the stages fit and run

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. This experiment follows point 387 inside the theory plan the operator validated (point 379); thresholds were fixed
by the main session in the brief (point 388), before the agent wrote any code. No gain, R2, cosine nor loss of a new network
has been read on any real window.
Main session's notes, written before the stages:
- 54 live gains, not 55: group 1 reads the clean stream in every network. Accepted.
- Rule added to V0. If V0 fails ONLY because LIN has values that are not finite, J1 and J2 read KILLED (the first-order
  network diverges), and G1, G2 and S are read with the same thresholds by the main session's own code on `gain.npz`,
  since the sealed reader prints nothing in that case. Any other failure of V0: nothing is read.
- The hypothesis is mine (point 387). My forecasts, as odds. G1: phi of G_scalar inside [.7, 1.3] 45 %; above 1.3 15 %
  (the part of dE that a gain does not carry is extra damage in REAL, a gain network that drops it can end UNDER REAL);
  between .3 and .7 30 %; under .3 10 %. G2: holds 10 %, partial 60 %, killed 30 %. J1: holds 25 %, partial 35 %, killed
  or not finite 40 % (the damage is large, 2.6 nat, and the tangent is taken at the clean point). S: not separated 50 %.
  G_one recovers at least .8 of what G_scalar recovers: 60 %. Mean gain negative in both kinds: 90 %; mean gain between
  -.8 and -.2: 65 %.
- A held G1 with a failed G2 is a level, as the draft says, and I will not call it a law.
- Whatever the verdicts, the table of the a_k is exploratory: it has no line.


**Object.** SPEC.md. Amounts in nat, 16 lot windows. phi_X = (L_FS - L_X) / (L_FS - L_REAL): 0 is FS, 1 is REAL. D_X = mean KL(REAL || X). Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows, ratios of means. The gains are fitted on 8 other train windows, along the real trajectory.

**State of knowledge at the time of writing.** Known on the lot (point 387): L_REAL = 2.556, L_FS = 7.249. Not known, not computed on any real window and printed or saved: a gain, an R2, a cosine, the loss of any gain model or of LIN. The gate ran these networks on one window outside the lot and kept only "finite or not".

| line | statement | holds | killed | the number that decides |
|---|---|---|---|---|
| **V0** validity | REAL and FS are those of `../F/`; gains 0 is FS; exact dE is REAL; arrays finite | every window within 1e-5 nat, all finite | any fails: **nothing below is read** | the worst window |
| **G1** gain, loss | 54 gains, one a group, recover the loss that FS adds | bracket of phi inside [.7, 1.3] | upper end under .3, or lower end above 1.7 | phi of G_scalar |
| **G2** gain, outputs | The same network gives REAL's output distributions | upper end of D_X / D_FS under .10 | lower end above .50 | D / D_FS of G_scalar |
| **J1** first order, loss | The first-order response of the error at the clean point recovers the loss that FS adds | as G1 | as G1 | phi of LIN |
| **J2** first order, outputs | The same network gives REAL's output distributions | as G2 | as G2 | D / D_FS of LIN |
| **S** placement (control) | Which group has which gain matters, beyond their distribution inside a kind | bracket of L(G_scalar_shuf) - L(G_scalar) excludes 0; above 0: the fitted placement is better | not a kill: a bracket that contains 0 reads "not separated" | that difference |

Anything between holds and killed: PARTIAL. G_one, G_kind and G_chan: same numbers, no verdict.

**Reported either way.** L, phi, D, D / D_FS with brackets; top-1 agreement with the original and with REAL; cross-entropy; the count of windows where |L_X - L_REAL| < |L_FS - L_REAL| / 4; the table of the a_k; their means by kind and by half; R2 on the fit windows and on the lot; cos(dE, dF).

**Reading G1 and G2 together.**
| G1 | G2 | sentence allowed |
|---|---|---|
| holds | holds | 54 gains describe the change of the coding errors under damage, for the loss and for the outputs |
| holds | partial or killed | They give the right loss with other outputs: a level, not a description of REAL |
| killed | any | A gain a group does not account for the 4.69 nat |

**What the lines can say.**
- Each network is defined and its loss is exact. No path and no expansion enters G_scalar.
- LIN has no fitted number. If J1 and J2 hold, the change of the errors is first order in the damage, at the size the damage has here.
- If G1 is killed, no other placement or value of the 54 gains is excluded: only the least-squares ones on the real trajectory.

**What they cannot say.**
- **A held G_scalar is a description with 54 fitted numbers. It is not a derivation of the a_k from the coder**, and it does not say why a coded block loses gain.
- The gains are fitted on other text of the SAME split. Nothing on validation or test text.
- One rate, one coder, one model.
- The fit reads the REAL trajectory, so the gains already know the damage they are to describe. G_scalar is not a prediction made from the original network.
- G_scalar and LIN need the clean stream. They cannot be deployed.
- A high R2 does not imply a held G1, and a low one does not kill it. R2 weighs channels by their size, and a few channels of this stream are much larger than the rest.
- G_chan has 1,024 times more numbers than G_scalar. It is reported, and a better G_chan does not rescue a killed G1.
- S is one permutation. It compares with one other placement, not with the set of placements.
- phi near 1 can come from errors that cancel in the loss. G2 is there for that.
- With 16 windows a bracket of this kind excludes a true value in about 8 % of draws, not 5 % (*computed*, `../F/read_fixed_synth.txt`).
