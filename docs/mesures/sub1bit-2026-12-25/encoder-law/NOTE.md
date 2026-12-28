# Can the memory law choose the lattice points of Tetra?

**No: the law has no directional resolution between neighbouring points, and none is needed.** For any quadratic objective the inherited error moves the TARGET, `w -> w - S^-1 b`; one nearest-point call there is optimal and no list of K can beat it (proved, section 1, exact search in the metric `S`; on the true Tetra set the shift keeps 92 to 95 % of its value).
**Vector coding buys no extra freedom of direction**: on the true Tetra set the reach along a wanted direction is .038, .100, .310 at 1, 5, 20 % of extra local cost, against .046, .179, .499 for a 4-level scalar grid (computed, synthetic targets).
**Worth an experiment:** correcting `o_proj` and `down_proj` toward the clean STREAM. Real-valued bound, own coding error left in: KL x .45 on GPTQ 3 bits, x .30 on rounding 3 bits (measured, one model, no grid). **Not worth one:** K-best, a predicted dose (no winner between strengths), a margin objective meant to replace the KL.
**Theirs:** the shift (GPTAQ, QEP), the stream target (LoaQ, strengths by grid), K-best on a shifted target with a closed-form strength (2602.05902). **Perhaps ours** (not found in a short search): the share of the inherited error a layer can remove, by depth, predicted before any assembled pass (median gap .006 to .007 on three coders of one small model; the lost response does the work, the memory terms almost none); and why a clean-OUTPUT target must be weak.

Mathematician's note, 2026-12-28. Every number is *measured* (a model was run), *computed* (from formulas, synthetic data or files on disk) or *estimated*. "Proved" means the proof is written here under the stated assumptions. 0 dollar; validation windows only; nothing in the repository was edited. Unless said, the model is Qwen3-0.6B-Base. Scripts: `code/`, streams: `code/bench/`. Forecasts hashed before their runs: `PREDICT-ETA`, `PREDICT-CEIL`, `PREDICT-SPLIT`. The hashes are local, with no outside timestamp.
Two terms. **Stream error** `d`: damaged minus clean residual stream. **Share kept**: slope of the coded logits on the original's.

## 1. The formulation

Setting. Layer `W` (rows = outputs), inputs `x_n` of the damaged model at token `n`, weight `v_n` a token. `rho_n` is the output error this layer inherits and is asked to correct. One row `i`, one block of 24 coordinates `B`, `z = q - w` the error of the candidate `q`, `x_n` its restriction to `B`, `r_n` the row's residual with every other block fixed.

`J(q) = sum_n v_n (r_n + z.x_n)^2 = const + z'Sz + 2 b'z`, `S = sum v_n x_n x_n'`, `b = sum v_n r_n x_n`.

**P1 (the shift; elementary).** For `S` positive definite and ANY admissible set `C`, finite or not, lattice or not: `argmin_C J = argmin_C |q - (w - s)|_S`, `s = S^-1 b`. *Proof.* `J = const + |z + s|_S^2 - |s|_S^2`. []
So the inherited error moves the target. It does not rank neighbours. K-best under `|q - w|` re-scored by `J` can only reach a subset of what one nearest-point call on `w - s` minimises exactly.
Conditions, all needed: (a) the objective is quadratic in `z`; (b) the search is exact in the metric `S`. Leech search is Euclidean, so exact only for `S` proportional to the identity; Tetra's encoder is its own rule (rank regions, two scales), not an exact search.
A dense output metric `M` instead of the identity changes `b` (it mixes the rows) and multiplies `S` by `M_ii`: still a shift. Token weights change `S` and `b`: still a shift. So KL through its Fisher metric, GuidedQuant's weights and a clean-output target are all shifts.
At the level of the whole row the shift is `W* = W - H^-1 b`: this is QEP's and GPTAQ's update. *Known.*

**What the law supplies.** For a stream error `d` entering group `k`: `d_(k+1) = d + (1 - Q') G(d) - Q g + b|h| + c eps + fresh`.
| quantity | needed for | source | gradients |
|---|---|---|---|
| direction of the shift, `s` | which weights move | calibration tokens on the damaged and the clean model: `H`, `b` | no |
| dose `lambda` | how much of `s` | two scalars a group: `<d,G>`, `|G|^2`; `Q'` for the coded group | no |
| `c` | only if the inherited error is predicted instead of read (section 3) | the law, computed on MLPs | no |
| dense `M` (which outputs matter) | mixing rows | NOT in the law (it carries averages) | yes, or many forward probes |
The law's `M` is a scalar a block (its map `Q'` mixes outputs only, which is again a change of `b`). A scalar factors out of `J` and changes no choice inside a layer. So the law has **zero** resolution between two neighbours by construction, and none is missing: the data give the direction, the law can only give the dose. Main session's guess, confirmed.

**P5 (a non-quadratic objective).** Let `F(q) = mean_n f(D_n + z.a_n)`, `f` smooth on a scale `tau`, `D_n` what all other blocks have done. If `n_B` blocks contribute alike, `z.a_n` is of order `sd(D)/sqrt(n_B)`. Taylor: `F = F(0) + b'z + z'Az/2 + O((sd(D)/tau)^3 n_B^(-3/2))`: at the scale of one 24-vector a smooth objective IS quadratic, whatever it is globally, provided its gradient and curvature are refreshed as the encoder advances. A 0.6B model has 2.5e7 blocks.
*Computed* (synthetic logistic flip objective, Leech lists, `margin_block.py`), share of the gain of the best of 256 candidates:
| move of one block over the sd of the rest | K = 8, objective evaluated exactly | one call on the shifted target |
|---|---|---|
| 1 | .99 | -.30 |
| .3 | .91 | .83 |
| .1 | .82 | .99 |
| .02 | .73 | 1.00 |
| .002 | .78 | 1.00 |
So a list wins when one block moves a decision by a third of what everything else does, and loses below a tenth. The operator's K-best idea survives in two places only: (i) units much larger than a 24-vector, with an objective evaluated exactly (whole matrices, blocks of codes: the allocation problem, not the encoder); (ii) the metric `S` far from round, where K-best is a better search of the same quadratic (known: +0.195 dB at width 8, *measured* here on 2026-12-16). A third case is formal: the curvature `A` of a flip objective is negative on tokens already flipped; if `S + A` stops being positive definite there is no finite shift, and a list or a trust region is needed.

## 2. The resolution question

**P2 (price of a shift on an infinite lattice).** Target uniform over a cell, `S = I`, nearest-point rule. Moving the target by `s` gains exactly `|s|^2` net and costs exactly `|s|^2` of local distortion, for every lattice in every dimension. *Proof.* `w` uniform modulo the lattice implies `w - s` uniform, so `e' = q' - (w - s)` has the law of `e = q_0 - w`: mean 0 (the cell is symmetric), energy `G_L`. `E|q' - w|^2 = E|e' - s|^2 = G_L + |s|^2`; `J(q_0) = G_L`, `J(q') = E|e'|^2 - |s|^2 = G_L - |s|^2`. [] The lattice enters through `G_L` alone.
**P3 (how many neighbours).** At equal density the MEAN number of points within `r` of a uniform target is `V_24 r^24` for every lattice. *Proof.* Unfold the sum over the cell. [] The second reader is right that this fixes neither the distribution nor the directional reach. Hence the next table, his quantity.

**Second reader's quantity**: `max -<q - w, b>` over admissible `q` with `|q - w|^2 <= (1 + delta)|q_0 - w|^2`, `b` a random unit vector; mean gain over `q_0`. *Computed.*
| set | mean energy a weight (row rms 1) | delta 1 % | 5 % | 20 % |
|---|---|---|---|---|
| **true Tetra set**, repository's encoder, 48-bit word, gain bit, radii of rotated 0.6B weights, 3,000 targets | .0860 | .038 | .100 | .310 |
| **scalar, 4 levels** (2 b/w, same source) | .1189 | .046 | .179 | .499 |
| Leech, infinite, exact over 256 neighbours, over the cell radius | | .015 | .066 | .243 |
| Z^24, infinite, same density, same unit | | .028 | .124 | .348 |
The scalar grid reaches FURTHER along a wanted direction than the Leech code at every budget, absolute or relative, bounded or not. The two bounded rows are traced by moving the target, so they are lower bounds on the exact maximum (on the infinite lattices the trace reads 5 to 14 % low; *computed*, `front.txt`). That margin does not touch the order at 5 and 20 %; at 1 % (.038 for .046) the order on the bounded sets is not secure, but the exact lists on the infinite lattices give it too. The reason is plain: scalar errors are bought one coordinate at a time.
This is an advantage only in the relative sense. In total cost the Leech code stays ahead at every shift, because it starts 1.41 dB lower (.0860 for .1189).
**On the true finite set, is a shift still priced as in P2?** Net gain over `|s|^2`, `|s|^2` in units of the coding energy:
| | .05 | .2 | .5 | 1 | 2 |
|---|---|---|---|---|---|
| true Tetra | .95 | .93 | .93 | .92 | .92 |
| scalar 4 levels | .89 | .87 | .87 | .86 | .85 |
| theory, infinite lattice | 1 | 1 | 1 | 1 | 1 |
Tetra's finite, shaped set loses 5 to 8 % of the shift's gain, the 4-level grid 11 to 15 % (clipping). So P1 and P2 hold on the served object to within 8 %, and vector coding does help a little here: it saturates less. That is the only trace of the hypothesis I found.
**What K buys** (Leech, *computed*, `resolve.txt`), share of the shift's gain captured by the K nearest to the UNSHIFTED target:
| shift energy over cell | K = 2 | 4 | 8 | 16 | 64 | 256 | one shifted call |
|---|---|---|---|---|---|---|---|
| .05 | .59 | .85 | .96 | .99 | 1 | 1 | 1 |
| .2 | .40 | .65 | .80 | .89 | .98 | .99 | 1 |
| 1 | .22 | .38 | .50 | .60 | .75 | .84 | 1 |

**P7 (signal against noise).** Let `eta` be the population share of the inherited error linear in the layer's input, `p` inputs, `N` independent tokens. The estimated shift gains, net and held out, `eta - (1 - eta) p/(N - p)` of the inherited energy (ordinary least squares, Gaussian design); the best shrink of the estimate is `SNR/(1 + SNR)`, `SNR = eta (N - p)/((1 - eta) p)`. Per 24-vector signal and noise are both multiplied by `24/p`: the ratio is the same for one block, a row or a matrix. With `eta = .2`, `p = 2560`, `N = 131,072` the ratio is 12.5. Token correlation lowers `N`. Resolution is therefore a matter of `eta` and `N/p`, not of the law's 4 to 5 % error on the total KL: that error is common to all candidates and cancels in a choice.
Check in a GPTQ loop on synthetic data (`shift_toy.txt`, inherited 5 times the coding energy, `eta = .2`): limit -.79 dB; the shift gives -.74 dB at `N/p` = 60, -.52 at 10 with the shrink, and +1.83 dB (worse) at 2 with a full dose. Re-ranking after the loop gives -.42, -.26 and +.48.


## 3. The dose

**P6 (a clean-output target has a finite best strength; elementary, the reading is ours).** `e` the inherited error in the stream, `r` the group's answer to it, `w` its own coding error, `R` the part of `r` that is linear in the layer's input. A target that removes a share `a` leaves `e + r + w - a R`, of least energy at `lambda* = <e + r + w, R>/|R|^2`. With `w` orthogonal and `R` the regression of `r`:
`lambda* = 1 + cos(e, R) |e|/|R|`, `|R| = sqrt(eta_G) |r|`.
A trained block opposes what it inherits (`cos < 0`, published: 2609.11716), so removing its whole answer removes a self-correction: hence a strength under 1. And only a share `eta_G` of the answer can be removed, so `|R|` is small and the departure from 1 is multiplied by `1/sqrt(eta_G)`, about 2. **This factor was missing in my first checkpoint and in the second reader's table.** QEP's theorem (a larger strength always lowers the local residual) is not contradicted: it does not see `e`.

*Measured*, 0.6B, independent GPTQ 3 bits, assembled stream, map on 20 windows, read on 8 others, medians by third of depth:
| | attention | MLP |
|---|---|---|
| cos(e, whole answer) | -.12, -.05, +.05 | -.28, -.24, -.05 |
| cos(e, removable answer) | -.12, -.03, -.02 | -.25, -.21, .00 |
| old formula `1 + <e,r>/|r|^2` | .70, .89, 1.13 | .57, .50, .89 |
| **lambda\*** | .40, .77, .17 | .17, .27, .97 |
| share of the best gain taken by .5 | .91, .83, under 0 | under 0, .26, .76 |
| groups with lambda* under .25, where .5 does harm | 7 of 27 | 11 of 27 |
| **lambda\* on 3-bit rounding** | .71, .80, 1.18 | .33, .45, .94 |
| groups under .25 on rounding | 0 of 27 | 2 of 27 |
| **lambda\* on the .5 b/w container** | .21, .56, 1.50 | .04, .27, 1.09 |
| groups under .25 on the container | 6 of 27 | 12 of 27 |
The formula `1 - (1 - .5/lambda*)^2` of the second reader is right; his numbers used my old lambda*.
Correction to my second checkpoint: I said the removable answer opposes `e` more than the rest. It does not (same cosines). It is smaller.

**FLOAT CEILING, NO GRID** (`bench/ceil.py`; forecasts hashed 13:59 before the first corrected pass; maps on 32 train windows, KL on 32 validation windows, uncorrected KL .7510, top-1 60.5). Writers `o_proj` and `down_proj` receive real-valued weight changes. An upper bound, not an encoder result. KL after over before:
| target | .25 | .5 | .75 | 1 | law's dose by group | dose read on the assembled train stream |
|---|---|---|---|---|---|---|
| A, clean OUTPUT of the group: law's forecast | | 1.029 | | 1.906 | 1.137 | |
| A: *measured* | .909 | .976 | 1.164 | 1.561 | 1.145 | 1.112 |
| B, clean STREAM: law's forecast | | .449 | | .451 | .432 | |
| B: *measured* | .435 | .367 | .334 | .327 | .329 | .324 |
| C, clean stream, the writer's own coding error left in: *measured* | .482 | .450 | | .472 | | .443 |
| U, only the writer's own coding error undone: *measured* | | | | .759 | | |
Standard errors on paired differences are .002 to .012 nat.
- **The target decides; between strengths, no winner.** The best A is .91; every C is .44 to .48. Rule taken from the second mathematician's retraction: nothing under .05 nat between two strengths is decided by one calibration draw. C's three strengths are within .025 nat here and .15 on rounding, where .5 and 1 are within .006.
- **Second coder** (rounding 3 bits, uncorrected 3.069, target C only, no law forecast): .349 at .25, .302 at .5, .304 at 1, .298 at the read dose; U .578. Weight change at .5: .28 (attention) and .23 (MLP) of the weight's norm, for a coding error of .27 and .29. On GPTQ: .17 and .15, for .29 and .31.
- **B is not the honest bound.** With real weights it also undoes the writer's own coding error, which no grid allows; that alone is worth .76. I saw this after the fact and ran C and U under a second hashed forecast (C at 1: .50 forecast, .47 read; U: .70 forecast, .76 read). **Bound to keep: KL x .45 on GPTQ, x .30 on rounding.** It still supposes that the new coding error is no larger than the old one.
- Grid on train windows (energy at the end, 6 held-out windows): it picks 1 for B and .5 for A.
- Lines: C1 (B within 20 % of the law's ratio) **fails**, the law is 22 to 38 % too high; for A it is within 6 % at .5 and at its own dose, 22 % at 1. C2 holds (dose 1 on A raises the KL by 56 %). C3, C4, C6, C7 hold. C5 fails: I bet that A at .5 left at least .85 of the stream energy after two thirds of depth; read .80, law .82. The law was right and I was not.
- **Energy is not KL.** The dose that is best in energy group by group, on A, ends with 29 % less stream energy and 11 to 15 % MORE KL. A greedy energy dose is not a rule to ship.
- The law's lambda* against the one read on the assembled stream: median gap .018 for A (correlation .99), .06 for B.

**Predicted KL and layer objective.** On A, a fixed .5 against lambda* group by group changes the stream energy by at most 2 points a group (median), and the assembled KL goes the wrong way. So the second reader's "up to a quarter of the gain" is a quarter of a quantity that is worth at most 9 % of the KL here.
**Which third is near 1?** The last, for MLPs (.97 on GPTQ, .94 on rounding). Attention has no stable profile (.40, .77, .17 on GPTQ; .71, .80, 1.18 on rounding).

**With the coded group.** Its own answer is `(1 - Q')r`; the target still to apply is `1 - (1 - lambda*)/(1 - Q')`, negative when the coder has already lost more answer than the best target removes (*computed*, not tested).
**Memory `c`.** It plays no part when the inherited error is READ on the damaged model. If it is PREDICTED from groups coded alone, the best linear prediction of the assembled residual from the lone one is `c eps`, by definition of `c`: strength times `c`, gain times `c^2/r2`. So `c` is a dose for parallel encoding only.
**Undefined or unstable** where `eta_G |r|^2` is near 0: the first two blocks (held-out share .05 to .07). Clip to [0, 1.5].

**Against the second mathematician's grid run** (his numbers as relayed to me: 3-bit rounding with a grid, 12 windows, joint 1.609; local target 1 gives .693, law's dose .664, stream target at .5 gives .537). We agree on the stream target: his ratio .33, my bound .45 on another coder. We DISAGREE on the output target: he gains 57 % at dose 1, I lose 56 %. Known differences: his target acts on every matrix, mine only on the writers and on the group's answer as a whole; his coder is plain rounding, mine GPTQ. Not resolved. My statement "a full output target does harm" is therefore limited to that object.


## 4. Top-1

**The two metrics.** For one token with top-two margin `m > 0` and a perturbation of the margin of variance `s^2`, `u_12 = u_1 - u_2` the difference of the two unembedding rows, `Sigma` the covariance of the final error after the norm: `s^2 = u_12' Sigma u_12`. The KL uses the Fisher matrix `U'(diag p - pp')U`; with two live tokens it is `p(1-p) u_12 u_12'`, half height at `m = 1.76`. The chance of a flip is `Phi(-m/s)`; its derivative in `s^2` gives the quadratic surrogate `w(m,s) u_12 u_12'`, `w = phi(m/s) m/(2 s^3)`: rank one a token, null at `m = 0` and at large `m`, peak at `m = s`.
**P8 (small noise, margin density `rho_0` flat near 0; elementary).** Flips `= rho_0 s/sqrt(2 pi)`. KL `= rho_0 s^2/4`. Expected accuracy lost IF the original's probabilities are calibrated, `E[(p_1 - p_2) 1(flip)] = rho_0 s^2/8`. *Proof.* `int_0^inf Phi(-m/s) dm = s/sqrt(2 pi)`; `int m Phi(-m/s) dm = s^2/4` with `p_1 - p_2 = tanh(m/2) ~ m/2`; `int_0^inf p(1-p) dm = 1/2`. [] Checked numerically (`regret.txt`): within 2 % up to `s = .3`; at `s = 2` the loss factor is .094 for .125.
Consequences:
1. Agreement goes as the square root of the KL (published: 2610.00694, up to about .25 nat). It is not a different axis at small noise, it is the same axis on another scale.
2. Expected ACCURACY loss is of the same order as the KL and in fixed ratio to it at small noise. The flips that agreement counts and accuracy does not are those at tiny margins, where the original is itself undecided.
3. So the KL is already the principled local objective for accuracy when the original is calibrated. A margin objective differs from it only (a) at large noise, where the useful weight `w tanh(m/2)` peaks near `m = s` and passes the Fisher half height once `s > 1.8`; (b) on a uniform shrink of the logits, which the KL charges and top-1 ignores.
Main session's proposal ("a margin objective may be the principled way to aim at what MMLU measures"): refuted at small noise, open at large noise.

**What the MMLU files say** (*computed* on existing full-split dumps of the 4B, 14,042 questions, 15 arms against FP16; `mmlu_flips.txt`):
- pick agreement orders 94 of the 94 pairs of arms over 1 point apart; so does the KL over the four letters (94 of 94). The likelihood of the right letter orders 80. The dissociation here is between LIKELIHOOD (the perplexity family) and MMLU. It is not between KL and top-1. Example: the gain-map correction lowers the four-letter negative log likelihood from 1.319 to 1.254, raises the KL from .813 to .866, lowers agreement from 57.5 to 51.4 and MMLU from 51.25 to 48.08. The KL sees it.
- Limit: these are KL and agreement read ON the MMLU prompts. KL or top-1 on running text can still miss MMLU: 3 directions of the unembedding at one position decide a question.
- across arms, flips go as KL^.59 and accuracy lost as KL^1.11 (P8: .5 and 1).
- what a flip costs, by third of the original's margin (cuts at 2.30 and 6.66), sealed 4B: 17.1 points of questions flip in the low third for 1.27 points lost (.07 a flip); 8.3 for 3.71 (.45); 2.1 for 1.80 (.84). Saving every low-margin flip is worth at most 1.27 of the 6.79 points.

**The second reader's caveat (it also preserves wrong answers).** Exactly: `accuracy = accuracy of the original - (right to wrong) + (wrong to right)`. A label-free margin term at its perfect optimum reproduces the original's picks: it can only TIE the original (70.17 here), and on the way it also removes the lucky flips. Sealed 4B: right to wrong 13.55, wrong to right 6.77, net 6.78 for 27.55 points of flips: a saved flip is worth .25 point on average, .10 to .45 across the arms. It HELPS while the coded model is under the original; it cannot pass it; it is worth most at mid and high margins. To pass the original one needs labels.
His mixed objective is consistent with this, with one correction: the weight should be the regret `p_1 - p_2`, not closeness to the boundary, or the term spends its effort where a flip costs .07.

**Is the square-root link computable from the original alone?** *Computed*, `sqrt_const.txt`, 17 arms of the 4B on 14,042 MMLU questions, the two T7 dumps of today included.
- Yes for its small-noise value. Adding equal independent noise to the ORIGINAL's four letters, with no arm read, gives disagreement = 37 to 38 points x sqrt(KL) up to a KL of .02. That constant is a property of the original's margins.
- No for the arms. The same pure-noise model bends down (34 at KL .15, 31 at .4 to .8), while the arms read 31.5 (AWQ) to 52.2 (gain map). At equal KL it misses the disagreement by 6.7 points on average, always too low except on AWQ.
- What is missing is ONE number an arm: the surviving share `b` of the original's centred logits (.22 to .96). With `b` read on the arm and the noise set by its KL, the model gives the disagreement within 1.5 points and the accuracy with a mean error of +.17 point (.0 to 1.9 an arm).
- So "42 to 43 times" is not a constant. It is where arms with `b` near .5 to .6 fall. On my count the sealed file reads 41.6, qkv, gate/up, attention 38.3 to 38.4, the MLP arm 35.6. The main session's 42 to 43 is not reproduced (convention to compare).
- A contraction costs disagreement and accuracy ONLY through the noise beside it: with `m' = b m + noise s`, the pick depends on `s/b`. The KL charges `b` and `s` separately. Two arms at equal KL can therefore differ in agreement: a clean statement of what a KL objective misses, and it is a matter of scale, not of margins.
- T7: pick minus sealed, on MMLU's own prompts: agreement +.11 [-.56, +.78] point, four-letter KL -.0005 [-.0107, +.0097], accuracy -.23 [-.86, +.40]. Main session's point 223 is confirmed: on these prompts the pick is not nearer the original. The 8 to 15 % of KL gained on WikiText did not transfer.
- 2608.06564 has the same two numbers (`c`, noise) and the same flip formula, fitted on margins; it does not use the KL at all and says the constants must be fitted on the shipped object (borrowed ones miss by 18 to 33 points at 3 bits). 2610.00694 has the square root, says the coefficient depends on the corpus, and prefers total variation, whose ratio to flips stays near 1.05. The link "small-noise constant from the original, departure explained by the surviving share" was not seen in the parts I read.

**Paper of August 2026.** It exists: arXiv 2608.06564 (Wu, Dhiman, Koshiyama; 16 models, 8 families, MMLU included), read in two passes covering the whole page through a reading tool, tables only in part. It fits `m' = c m + b + noise` per condition and predicts flips by `Phi(-(c m + b) sign(m)/s)`; surviving share of the margin .83 to .86 at 4 bits, .19 to .54 at 3, about 0 at 2. It tried margin-gradient rounding and margin-based protection of layers: no gain in flips at equal bytes. It leaves open the mechanism of the contraction, and any objective solved layer by layer. A second paper, the NeurIPS 2026 entry 156960 (abstract read), finds an isotropic theory of flips 3.5 to 454 times too low.

## 5. Where it sits in the encoder's loop
Repository, read-only: `llvq-quant/src/gptq.rs`, `quantize_layer_capturing`; `llvq-llm/src/calib.rs`.
Today: block `t` is calibrated on the DAMAGED inputs, with target `W x'`. No term sees the inherited error: neither `W (x' - x)` nor the stream error.
- **The shift.** `W* = W - lambda C H^-1`, `C = sum v_n D_n x_n'` accumulated beside `H`, applied to the weights once BEFORE the block loop and before the row scale is fixed. The GPTQ feedback then runs unchanged. The gain bit and the row scale are recomputed on `W*`. Points, 48-bit word, decoder and kernels are untouched: only the values of the codes change.
- **Two choices of `D`.** (i) clean-output target of one layer, `D = W(x' - x)`; (ii) for the two writers `o_proj` and `down_proj`, the whole stream error after the group. (ii) needs `o` and `down` coded last in their group, with the stream error read after the other matrices are coded, which the present order (one capture a block) does not do.
- **Cost** (*estimated* from the code's description of two passes a block). One more stream to carry (the clean one), one cross product `d_out x d_in` a matrix, two triangular solves on a factor that exists. No extra call to the lattice encoder. Of the order of +50 % of the forward time and nothing on the search, against x K for a list.
- **A K-best list** would sit at `quant.quantize(v, ..)`, one call a row and a block. Its cost was *measured* at 48 times the encoding time for width 8. By P1 and P5 it is the wrong tool for the inherited error. It stays the tool for a non-round metric `S`.
- **Risk of the present code.** The damping and the calibration of 64 windows (131,072 tokens for 2,560 inputs) are set for `H` alone. The cross product needs its own shrink (P7).


## 6. Prior art
Status of each line: "page read" = the whole HTML text was passed through a reading tool, tables and formulas possibly incomplete; I did not see the typeset paper. "part" = the first 100,000 characters. "abstract" = that only.
| piece | reference | status | what it does | what it leaves open |
|---|---|---|---|---|
| clean target | GPTAQ 2504.02692 | page read | `|Q x' - W x|^2` in GPTQ's loop, full strength; 2 bits: Llama-3-8B 23.2 to 13.4 of perplexity | no strength discussed |
| clean target | Qronos 2505.11695 | page read | same target, exact alternating solver, scalar grids | no strength; no profile |
| strength | QEP 2504.09629 v3 | page read | `W + a W d x' H^-1`, `a = 1/2` everywhere, 0 for the MLPs of one 70B; says automatic learning of `a` is future work. Its theorem says a larger `a` always lowers the LOCAL residual | why 1/2 beats 1 is not explained. The second reader's quote is right |
| strength, searched | MARR 2605.17997 | page read | feedback loop on the module's cosine, start .25. Best fixed: .5 (Llama-2-7B), .25 (Llama-3-8B); 1 is worse | states no reason for optima under 1 |
| strength, heuristic | FADE 2601.02455 | part | weight statistics through a sigmoid into [.1, .8], speech models | no link to propagation |
| strength, closed form, AND K-best | "Regularized Calibration with Successive Rounding" 2602.05902 (our note calls it CoreQ) | page read | shifted target `W C_a H^-1`; `a* = clip(-<(W - Q)X_q, U>/|U|^2)`, `U = W(X_f - X_q)`; beam of K on the triangular form. K = 1 to 6 moves perplexity 6.41 to 6.33 (3 bits). Sweep of `a` at 3 bits, Llama-3-8B: accuracy 65.8, 69.5, 70.5, 68.3, 55.5 at 0, .25, .5, .75, 1 | scalar grids; local criterion; no propagation, no profile, no share |
| K candidates | OJBKQ 2602.08376 | part | K randomised Babai points, best local residual, mixed clean and damaged target (fixed) | same |
| VQ, candidate pools | CoS-VQ 2610.37336 | part | top codewords at several scales, local layer error | no inherited error seen in the part read |
| GPTQ = Babai | 2507.18553 | search summary | equivalence with nearest plane | |
| **stream target, closed form, before GPTQ** | **LoaQ 2509.06297** | page read; I learned of it from the second mathematician's text (INDEPENDENCE.md) | `W~ = (I + a H^-1 C)W + b H^-1 (sX)'(s'h' - sh)` on `o_proj` and `down_proj`; `a` = .4, `b` = .15 by grid; 2 bits, Llama-2-7B: GPTQ 6875, GPTAQ 1269, Qronos 1505, LoaQ 214 of perplexity | why the strengths are under 1 (it says one layer absorbs little); the removable share |
| flips and KL | 2610.00694 | part | flips go as margin density times sqrt(KL), 19 models; analysis only | no objective |
| flips, predicted | 2608.06564 | page read | section 4 | mechanism; any layer-wise objective |
| margin in a calibration loss | 2609.36828 | part | Huber on the change of the top-two margin at 256 risky states, multimodal, 4 bits | no comparison of margin against KL for that term |
| margin to select data | 2608.21019 | part | low-margin prompts as calibration text; objective unchanged | |
| margin weighting, diffusion LLM | 2606.06547 | search summary | | |
**The operator's combination, K-best plus an inherited-error target, is published for scalar rounding (2602.05902).** On a lattice: not found in a short search. By P1 it would not deserve a claim.
**Not found in a short search** (about ten queries, index possibly late): (a) a strength DERIVED from the cancellation between the response and the inherited error; (b) the held-out compensable share of the inherited error and its depth profile; (c) that share predicted before assembly; (d) a margin or regret objective carried by a propagation law. Absence of evidence.

## 7. The smallest decisive experiment (designed, not run)
**Question.** Does the clean-stream target survive the Tetra grid, and does a predicted share add anything to a fixed strength?
**Object.** Qwen3-0.6B, all matrices in Tetra through the repository's GPTQ loop, sequential, DCLM-edu calibration, three calibration draws. CPU encoder, Mac; validation split only.
**Arms**, one variable each: (0) today's target; (1) stream target on `o_proj` and `down_proj`, strength .5; (2) the same at strength 1; (3) LoaQ's published pair (.4 and .15); (4) stream target at the strength given by 6 held-out calibration windows; (5) the row-level shift replaced by a re-ranking of 8 candidates, same objective.
**Read.** Joint KL, top-1, per window; the norm of the weight change over the norm of the weight; the coding error before and after the shift; then, only if (1) holds, MMLU on the 4B.
**Lines I would freeze** (odds):
- X1. Arm 1 cuts the KL by 25 % or more against arm 0 on the mean of three draws: .60. **Kill under 10 %.**
- X2. Arms 1, 2 and 4 are within 10 % of one another: .65. If so the dose needs no law and no search.
- X3. Arm 5 is worse than arm 1 on 3 draws of 3: .85.
- X4. Arm 1 beats arm 3: .50. If not, there is nothing to claim beyond LoaQ on this point.
- X5. The coding energy after the shift is within 10 % of the one before: .60. If it grows with the weights, the bound of section 3 was optimistic.
**What it costs.** *Estimated*, not timed: the repository records one 0.6B Tetra A/B of two arms at 35 min on this Mac (`sph-ppl-0.6b-2026-09-22`), so 18 encodings are about 5 h of CPU; 0 dollar. The Rust change is small and unwritten: a second stream, one cross product, one solve before the loop. Arms 0 and 1 on one draw settle X1's kill line in under 1 h.
**What would kill the idea of this note.** X1 under 10 %. And for the law's part: X2 true and X4 false together.

## 8. The compensable share: what is predicted, and is it a prediction?

**Definition.** `eta_k`: share of the energy of the inherited stream error at group `k` that a linear map of the group's input removes, HELD OUT. Input `(h + d)/|h + d|`, target `d/|h|`, tokens weighted by `1/|h|^2`, intercept allowed (constant part: .11 attention, .16 MLP of the energy), ridge. 32 validation windows of 1,024: 20 fit, 4 choose the ridge, 8 score.
**Bias.** With `df` effective inputs and `N` tokens, in sample is high by `(1 - eta) df/N`, held out is low by as much. `df/N = .036`, so .024 if tokens were independent. They are not: in sample minus held out is .13, which is the bias of about a third of the tokens. True `eta` lies between the two readings, about .06 over the held-out value.

**Ingredients.**
| array | model | windows | the law's eta | the measured eta |
|---|---|---|---|---|
| clean streams `h_k` | original | validation | yes | yes |
| the group's answer at a displaced stream | original | validation | at the LAW's stream | (the coded one, at the true stream) |
| the coded group's error at the CLEAN stream, vectors | coded group alone | validation | yes | not directly |
| fit `Q, b`, shape of the residual | coded group alone | train | yes | no |
| probes `Q', c, r2` at a displaced stream | coded group alone | train, at the law's own displacement | yes | no |
| assembled coded model | | | **never** | yes |
| regression map of eta | | validation, 20 + 4 windows | refitted on the law's stream | refitted on the true stream |
| windows that score | | validation, same 8 | same | same |
**Verdict of the audit.** It is not an algebraic identity: no assembled pass enters, and the interaction it leaves out could have moved eta. It is not a prediction from the original model either: every coded group has been run on the SAME validation tokens, and most of `d` is the sum of those errors carried by the original. "Predicted before any assembled pass and before any correction" is allowed. "Predicted from the original", "independent" and "without data" are not.

**Rivals** (same truth, groups 4 to 55, `rivals.py`):
| predictor | GPTQ 3 bits | rounding 3 bits | .5 b/w container |
|---|---|---|---|
| **law v4** | -0.007 / 0.007 / 0.02 / 0.99 | +0.002 / 0.006 / 0.02 / 0.97 | +0.005 / 0.007 / 0.03 / 0.85 |
| law without its memory terms (`c = r2 = 1`) | -0.003 / 0.005 / 0.02 / 0.99 | +0.012 / 0.012 / 0.03 / 0.98 | +0.010 / 0.010 / 0.03 / 0.86 |
| plain recursion, no interaction | -0.043 / 0.043 / 0.08 / 0.94 | +0.073 / 0.073 / 0.12 / 0.83 | +0.314 / 0.314 / 0.49 / 0.21 |
| constant, the arm's own mean (read) | -0.011 / 0.046 / 0.17 / none | +0.026 / 0.048 / 0.27 / none | -0.007 / 0.015 / 0.06 / none |
| assembled model on TRAIN, in sample, `df/N` bias removed | +0.103 / 0.103 / 0.15 / 0.96 | not run | not run |
| groups' own linear share, no propagation | -0.046 / 0.047 / 0.96 / 0.66 | +0.035 / 0.046 / 0.39 / 0.01 | +0.413 / 0.413 / 0.50 / -0.06 |
| another coder's true profile (GPTQ 3 bits) | not run | -0.169 / 0.169 / 0.55 / -0.17 | +0.090 / 0.090 / 0.22 / 0.15 |
| another coder's true profile (rounding 3 bits) | +0.169 / 0.169 / 0.55 / -0.17 | not run | +0.248 / 0.248 / 0.58 / 0.00 |
| another coder's true profile (.5 b/w container) | -0.090 / 0.090 / 0.22 / 0.15 | -0.248 / 0.248 / 0.58 / 0.00 | not run |

Each cell: median gap / median absolute gap / largest gap / rank correlation. True `eta`, mean and range: GPTQ 3 bits 0.33 (0.16 to 0.43); rounding 3 bits 0.51 (0.41 to 0.78); .5 b/w container 0.24 (0.18 to 0.28).

By third of depth, true / law:
| | GPTQ 3 bits | rounding 3 bits | .5 b/w container |
|---|---|---|---|
| first | 0.29 / 0.27 | 0.56 / 0.55 | 0.22 / 0.22 |
| middle | 0.30 / 0.29 | 0.49 / 0.49 | 0.25 / 0.26 |
| last | 0.39 / 0.39 | 0.45 / 0.48 | 0.24 / 0.27 |

**What the law adds, in one sentence:** over the plain recursion it adds the LOST RESPONSE `Q'`, which brings the median gap from .043 to .005 on GPTQ, .073 to .012 on rounding and .314 to .010 on the container; the memory terms then change it by -.002, +.006 and +.003 (positive = nearer the truth).
The plain recursion errs on both sides (low on GPTQ, high on the two others) and is worse than a constant on rounding and on the container. On the container the true profile is nearly flat, so a constant (.015, but READ on the assembled model) is almost as good as the law.
The profile belongs to the coder: rising with depth on GPTQ, falling on rounding, a low arch on the container. One arm's true profile is worse than a constant for any other.
"Plain recursion" is our implementation (accounting K0: clean errors carried by the original, interaction set to 0). The published reduced recursion was not reproduced here (journal, point 171), so these rows say nothing about that paper.


**The main session's lead.** Share of each piece of a group's new error that is linear in the stream after it (*measured* on the law's stream, GPTQ 3 bits, medians attention / MLP): static part linear in the group's output .80 / .29; lost answer .56 / .31; the answer to `d` .25 / .19; residual `eps` .07 / .06; fresh draw .07 / .01. Rounding: static .62 / .51, answer .45 / .31, `eps` .02 / .03. Container .5 b/w: static .10 / .09, answer .26 / .18, `eps` .02 / .02. So: **on the three coders the residual is not compensable; the static linear part is on the two ordinary coders and is NOT on the container; the answers are nowhere the main compensable part** except by default on the container. An answer to an unreadable error is unreadable. (`fresh` is a blind draw, yet .10 to .16 of it is readable on rounding and the container: the stream after the group contains the draw itself, so any error is a little readable in the stream it has entered. Small shares carry that floor.)

**My own forecast, scored** (hashed 11:33, GPTQ arm and beyond):
- E1 **holds on the container only**: `eta` is .30 / .35 on GPTQ and .48 / .49 on rounding (attention / MLP), where I had .05 to .25; .24 / .25 on the container, inside .15 to .40.
- E2 **fails**: the container's share is the LOWEST of the three.
- E3 **holds** (median absolute gap .007, .006, .007 for a line of .05). E4 **holds** (rank .99, .97, .85).
- E5 **fails**: the writer's reading is UNDER the stream's for `down` (.27 for .35; .45 for .49; .18 for .25).
- E6 **splits by coder**: false on GPTQ and rounding (the static linear part is the readable one), true on the container (.10 / .09 for it, .26 / .18 for the answer). `eps` passes .05 on GPTQ only.
- The flat profile I derived does not hold: rising on GPTQ, falling on rounding, a low arch on the container.


## 9. Amplitude, noise and overlap
**P9 (what a stream correction does to the amplitude; elementary).** Clean stream `h`, error `d`, corrected error `d' = d - Z(h + d)` with `Z` the full-strength regression of `d` on the damaged stream. Then the surviving share of `h` in the corrected stream is `A' = 1 + E<d',h>/E|h|^2 = 1 - E|d'|^2/E|h|^2`.
*Proof.* The residual is orthogonal to the regressor, `E<d', h + d> = 0`, and `E<d', d> = E|d'|^2`; subtract. []
So the best correction in energy does not bring the amplitude back to 1. It leaves the shrink of a Wiener filter, equal to the noise it could not remove. As the noise falls the amplitude comes back with it.
**P10 (the norm ties amplitude and noise).** The final RMS norm divides by `|h + d|`. If `h + d = A h + n`, `n` orthogonal to `h`, the normalised output is `cos t (h/|h|) + sin t (n/|n|)`, `tan t = |n|/(A|h|)`. A uniform loss `A` disappears; what the logits show as a loss of amplitude is `cos t`, made by the noise. For an isotropic readout, (surviving share)^2 + (noise over signal)^2 = 1: ONE number, not two.
**Is the compensable part the amplitude loss?** Contained, not equal. The amplitude loss is the projection of `d` on `h` itself, one scalar; the compensable part is the projection on every linear function of `h + d`. `(1 - A)^2 |h|^2 / |d|^2 <= eta` at the population level.

**Read on the final logits** (`z' = share z + noise`, centred over the vocabulary; 0.6B, 32 windows; assembled rows *measured*, law's rows *computed*):
| stream | share kept | noise over signal | sum of squares | top-1 |
|---|---|---|---|---|
| GPTQ 3 bits, assembled | .916 | .406 | 1.00 | 60.5 |
| same, law without memory terms | .934 | .382 | 1.02 | 64.9 |
| same, plain recursion | .936 | .334 | .99 | 68.5 |
| same, law v4 | not saved | not saved | | 64.4 |
| same, corrected (C, .5) | .957 | .265 | .99 | 72.9 |
| rounding 3 bits, assembled | .609 | .574 | .70 | 25.2 |
| same, law v4 | .632 | .568 | .72 | 25.0 |
| same, law without memory terms | .644 | .570 | .74 | 24.9 |
| same, plain recursion | .649 | .604 | .79 | 20.8 |
| same, corrected (C, .5) | .940 | .381 | 1.03 | 53.6 |
| .5 b/w container, assembled | .817 | .463 | .88 | 32.7 |
| same, law v4 | .814 | .456 | .87 | 34.8 |
| same, law without memory terms | .818 | .466 | .89 | 34.9 |
| same, plain recursion | .512 | .696 | .75 | 12.8 |
- **P10 holds on GPTQ** (1.00: the loss of amplitude is the shadow of the noise, one number) **and fails on plain rounding** (.70) and on the container (.88): there a second number is needed.
- **The law gives both numbers without an assembled pass**: within .023 and .006 on rounding, .003 and .007 on the container.
- **Does the stream correction restore the amplitude? Yes where it was lost** (rounding .61 to .94), and it lowers the noise on both (.41 to .27, .57 to .38). The correction removes the linear part of `d`: its projection on the signal shows as amplitude, the rest as noise.
- **Not the same thing.** GPTQ keeps .92 of the amplitude and still has a third of its stream error compensable. Most of the compensable part is linear in the signal without being along it.
- **How many objects?** Two, not three. Propagation carries one stream error with a linear and a non-linear part; compensability is the size of the first, a reading OF the propagation. Decision is the second object: it needs the pair (share kept, noise) and the original's margins.
- **Flips from the law, no constant fitted on the assembled model.** Argmax of the law's own final stream: agreement 64.4 for 60.5 measured (GPTQ), 25.0 for 25.2 (rounding), 34.8 for 32.7 (container). The plain recursion gives 68.5 on GPTQ. The two-number margin formula reads the kept pairs 4 to 5 points too low (72.6 against 77.4 on the law's GPTQ stream): the noise is not Gaussian, or not independent of the margin.
- **Not done:** the same test on the 4B's MMLU dumps. I found no file holding the law's final stream of the 4B at the answer positions. Section 4 uses the share read on the arm, not predicted.


## 10. Answers to the second reader
1. **Scope of the shift.** He is right that a margin objective is not quadratic. But at the scale of ONE 24-vector a smooth margin objective is quadratic (P5), and one shifted call does as well as the best of 256 candidates once a block moves a decision by under a tenth of what the rest does. A real block is far below. K-best survives for large units and for a non-round metric.
2. **Freedom of Leech.** His quantity was the right one; it is computed on the true Tetra set (section 2). The verdict does not change: the 4-level scalar grid reaches further at 1, 5 and 20 %. He is also right that equal mean counts imply nothing on directions: the refutation now rests on his quantity, not on the second neighbour. Targets are synthetic, with the real radii and random directions `b`; real directions are not tested.
3. **Dose.** Formula right, input wrong (my old lambda*). On the output target the best strength by group goes from .17 to .97 on GPTQ, .33 to 1.18 on rounding and .04 to 1.50 on the container (medians by third). Worth at most 9 % of the KL on the one arm where it was assembled. On the stream target the strengths are not separated: no winner.
4. **Compensable share.** His `eta` is the one measured, with ridge and held out. Can the law predict it and its depth profile before any correction? Yes on the arms of section 8, with the limits of the audit.
5. **His four controls**, as far as my files go. Does the plain recursion predict amplitude and noise? Roughly: the amplitude to .02 on GPTQ and .04 on rounding, the noise 18 % too low on one and 5 % too high on the other. On the .5 b/w container it fails outright (share .51 for .82, noise .70 for .46). Its top-1 is off by 8.0, 4.5 and 19.9 points; the law's by 3.9, .3 and 2.0. Are the memory terms needed? Hardly: without them the noise is 6 % low on GPTQ and within 1 % on the two others, and top-1 moves by .5, .1 and .1 point. The lost response is what matters. Top-1 without a fitted constant: section 9. Two quantisations of close KL and different amplitude: on the 4B dumps, qkv (KL .405, share .70) reads 24.4 points of disagreement and the sealed file (KL .438, share .58) 27.6; over 17 arms the share explains the departure from the square root within 1.5 points, with the share READ on the arm.
6. **Mixed objective.** It can only tie the original; weight by regret, not by closeness (section 4).

## 11. What does not hold
- "Many near-equidistant neighbours, so a direction is almost free in Leech": false on the true set.
- "The response is the compensable part": false on the two ordinary coders, where the static linear part is. "The static linear part is compensable" is false in turn on the .5 b/w container.
- "A margin objective is the principled way to aim at MMLU": refuted at small noise (P8); on the 4B dumps the four-letter KL orders 94 of 94 pairs, as agreement does.
- "42 to 43 times the square root of the KL" as a constant: 31.5 to 52.2 over 17 arms.
- Mine, withdrawn: "the dose has a small ceiling" (computed on the whole response); "the removable response is the part that opposes" (same cosine, smaller size); ceiling B as an honest bound; the flat profile and the low range of `eta` (hashed forecast); C1 and C5.
- "A full clean-output target does harm" is NOT general: one coder, writers only, and the second mathematician's grid run finds the opposite.

## 12. What I could not check
- **No ceiling for the .5 b/w container.** The split of section 3 is not defined there: the coded writer is not an entry-by-entry perturbation of the original (coding error over weight 1.0), and the run diverged (KL 16 to 18). Target B on it was queued and did not get the GPU in time, unless section 3 says otherwise.
- Everything on streams is ONE model, Qwen3-0.6B-Base, one calibration draw, 8 scoring windows for `eta`, 32 for the KL. The bench keeps block 0's attention original and restores position 0.
- The bound (KL x .45 on GPTQ, x .30 on rounding) supposes the new coding error is no larger than the old. The weight change is not small: at strength .5, .28 (attention) and .23 (MLP) of the weight's norm on rounding, close to the coding error itself, and .17 and .15 on GPTQ, half of it. No Tetra encoding was run on a shifted target.
- The true-set computation uses synthetic targets and is traced by shifts: a lower bound on the constrained maximum.
- Papers were read through a tool that summarises pages; no typeset proof was checked. "Not found" means about ten queries.
- My four-letter agreements differ by up to .1 point from the main session's: ties between half-precision logits are probably broken differently.
- Independence: I saw the second mathematician's section 6 by accident (`INDEPENDENCE.md`), and some of his results through the main session.
