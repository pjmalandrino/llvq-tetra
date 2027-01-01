# LINES of the fixed-source model, sealed by the main session before the real stage

Sealed on 2026-12-31, hashes in SEAL.sha256 beside this file. Source: the Opus agent's LINES-DRAFT.md, copied below without
change. This check was added by the main session after point 384, inside the theory plan the operator validated (point
379): it asks the question of the level decomposition without any path. No L_FS nor variant of a lot window has been read.
Main session's notes, written before the stage:
- My forecasts, as odds: F1 holds (L_FS above L_REAL) 85 %; L_FS over L_REAL between 1.3 and 2.5: 60 %, above 2.5: 25 %,
  under 1.3: 15 %; the late half (blocks 14 to 27) carries more of the excess than the early half: 65 %; fixing the MLP
  groups costs more than fixing the attention groups: 55 %.
- F1 and F2 are one result, as the draft says. The number that matters is the SIZE of L_FS - L_REAL.
- L_FS - L_REAL is not -I_D. Point 384's -3.27 nat belongs to the diagonal path; this amount belongs to no path.
- A held F1 does not repair C0 of `L/` and seals nothing there.


**Object.** 55 coded groups, .5 b/w container, 16 train windows of `../N/lot.json`, first position restored. FS: every group adds the error it makes on the CLEAN stream, the network that carries it is the original one (SPEC.md). Amounts in nat, signed. A mean over windows decides. Brackets: 2.5 and 97.5 %, 4,000 resamplings of the windows. **No fitted scale.**

**State of knowledge at the time of writing.** Known on these same windows (point 384): L_REAL = 2.556, sum of the solo losses 2.128, gap_REAL = +.427 [.253, .598], and I_D = -3.27 along the diagonal, an unsealed reading. So F1 is expected to hold; its kill is the informative side. Not known, not computed on the lot: L_FS and the four partial variants.

| line | statement | holds | killed | the number that decides |
|---|---|---|---|---|
| **V0** validity | REAL is the L(1) of `L/`, window by window; the identities hold | every window within 1e-4 nat of `L/solo.npz`; the three other identities within 1e-3 nat | any fails: **nothing below is read** | the worst window |
| **F1** response | The response of the coding errors to upstream damage lowers the loss: L_FS > L_REAL | bracket of L_FS - L_REAL above 0 | bracket under 0 | L_FS - L_REAL |
| **F2** gap | Errors made on the clean stream and carried by the original network already lose more than the sum of the solo losses: gap_FS > 0 | bracket of gap_FS above 0 | bracket under 0 | gap_FS = L_FS - sum of solo |
| **F3** place | none | reported | reported | the four variants minus L_REAL; early minus late, attention minus MLP; FS minus the sum of the two parts |

A bracket that contains 0: unresolved.

**Reading F1 and F2 together** (gap_REAL has a bracket above 0; if not, the role is not read).
| F1 | F2 | sentence allowed |
|---|---|---|
| holds | holds | The response counterbalances: without it the gap would be larger |
| killed | holds | The response adds to the gap; a part of the gap exists without it |
| killed | killed | The whole gap comes with the response: without it the joint loss is under the sum |
| unresolved | any | The effect of the response is not separated from 0 on 16 windows |

F1 held makes F2 held nearly automatic, because gap_FS = gap_REAL + (L_FS - L_REAL). It must not be counted as a second success.

**Reported either way.** The table a window; the count of windows on each side; the mean with one window left out; gap_FS / gap_REAL with its bracket; L_FS / L_REAL; top-1 agreement and cross-entropy; the share of the mean carried by the 1 % largest and 1 % smallest positions.

**What the lines can say.** FS is a counterfactual network. Its loss is exact, at all orders, and no path enters it. A signed statement on L_FS - L_REAL is a statement on two networks, not on a term of an expansion.

**What they cannot say.**
- FS is not a network one can deploy: its sources need the clean stream.
- FS removes the response of the ERROR E_k, not the response of the original groups. "The network's response" is too wide a word.
- L_FS - L_REAL is not -I_D. The two sizes are not compared. A held F1 does not repair C0 of `L/` and does not seal D1 to D3.
- F1 does not say why the errors respond that way (shrinkage, saturation, alignment). It is not a mechanism.
- F3 is not a decomposition: the parts need not add, and FS_early also changes what the live late groups read.
- Nothing about another rate, coder, model, or about validation or test text.
- Brackets carry the windows only. With 16 windows a 95 % bracket of this kind excludes a true 0 in about 8 % of draws, not 5 % (*computed*, `read_fixed_synth.txt`). A held F1 whose low end is close to 0 is weak.
