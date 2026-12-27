# PREDICT-T: pinned choices and the agent's forecast for the threshold run, frozen before any SmolLM2-360M number of this run
Written Sun Dec 27 12:09:48 CET 2026. The frozen lines are the main session's (wgptq/LINES-THRESHOLD.md and addenda 1 to 3, hashes checked at 12:01). The forecast below is mine and stands beside them.

## Pinned choices
- Model HuggingFaceTB/SmolLM2-360M (f8027fd0eaee), 32 blocks. Groups: 31 MLPs and 31 attentions, block 0 left out (its attention stays original and its MLP inherits nothing). Not virgin: the duel read c, r2 and joints on it under the law's displacement (medians known to me: assembled r2 .44, 1.31, 1.16, 1.02 as in LINES-THRESHOLD.md). No d against -d was read by me or by the shuffle bench.
- Windows: WikiText-2 train, 1,024 tokens, permutation rng(11): the first 8 are read, the next 24 fit the maps of the residual (20 to fit, 4 to choose the ridge). Position 0 out.
- Error: coded minus original output at the same input, every token divided by |h|, h clean. RAW: as is. Residual: explained part removed as in shuffle/PREDICT-M.md.
- d for upstream coder i: true assembled stream, every group before coded by i (attention and MLP), block 0's attention original. -d its opposite.
- Coders: r4, r3 grouped rounding (128, min-max, zero point); g3i0 grouped GPTQ 3 bits, independent, seed 0, 64 windows of 2,048 disjoint from the 32 above; one1 the container on disk theory/untrained/smol1.0 at 1.0 b/w: MLP "neurons", attention "product" (theory/build_smol.py, 12 calibration windows of another permutation; a possible overlap with the 32 windows is not excluded).
- T7: the assembled 1-bit number belongs to a .5 b/w container, ours is at 1.0 b/w. Read on all 62 groups pooled.
- L, Q as frozen, by group, r2 a ratio of sums over the 8 x 1,023 tokens. a_c = median over groups with Q(.25) > 0 of -.25 L/Q.
- T1 ratios Q(1)/Q(.25) and L(1)/L(.25): formed by group, then median over all groups; ratio of medians printed beside. A cell = coder x (MLP or attention), 8 cells.
- T5: share = groups with r2(d) < 1 at scale 1, raw. Spearman with mean ranks for ties. Both clauses must hold.
- t = median over tokens of |d|^2/|h|^2 times s^2, that of the upstream coder.
- Common part: mean over positions 1 to 1,023 of d itself in each window; own part: d minus it. X5: median over groups of |L(d)-L(com)-L(own)|/|L(d)|, each coder under .20. X6: 8 cells, each with L(own) < 0 on 2/3. Raw decides, residual beside.
- Cross matrix: diagonal from the same coder's run. Cell = median over groups of L(.25)/t. X2 reads "in every column" on MLPs. X3 on singular values squared, not centred. Lines on MLPs; attention printed beside.
- R: E = (coded - original) times the gains of the group's norm; token median, then median over blocks. X7, X8: gate and up blocks pooled in one median. Matrix a_c = -(sum over tokens of 2 h'Bd/|h|^2) / (sum of d'Bd/|h|^2), median over blocks with a positive even term; if under half of the blocks have one, the matrix has no crossover and the cell counts as the largest (inf). X9: 20 cells (4 coders x 5 matrices), against the raw a_c of the group (MLP or attention).
- Verdicts: 10,000 bootstrap draws of blocks, the same blocks for all coders and both kinds of group. HOLDS if the point satisfies the line and at least 90 % of the draws do; FAILS if the point does not and at most 10 % do; else NOT DECIDED, with the point reading written. Point verdicts are always given, since the frozen "dead" clause is written on points.

## Forecast (probability that the line holds BY THE POINT) and numbers
| line | odds | numbers |
|---|---|---|
| T1 | .80 | 7 cells of 8 |
| T2 | .65 | MLP a_c: 1 bit 2.2, r3 1.0, g3i0 .60; attention 1.4, 1.1, .3 |
| T3 | .70 | same |
| T4 | .75 | MLP .8, attention 1.0 |
| T5 | .55 | rank .85; the bands are the weak clause |
| T6 | .85 | weakest: r4, 25 of 31 |
| T7 | .85 | 1 bit 1.7, g3i0 .55 |
| X1 | .90 | |
| X2 | .85 | |
| X3 | .85 | .97, for the reason given in addendum 2 |
| X3b | .65 | gamma .12 |
| X4 | .30 | a .65, b .25 |
| X5 | .90 | gap about .01 |
| X6 | .50 | GPTQ attention the weakest cell |
| X7 | .75 | R: g3i0 3, r3 1.4, one1 1.0 |
| X8 | .45 | |
| X9 | .45 | rho .5 |
Bench check, not SmolLM2: probe3.py on Danube r3, groups 2 to 6, gives shuffle's r2 to the last printed digit on 16 readings; read.py exercised on Danube's groups 2 to 9 (4 MLPs, 4 attentions, four coders). I read that output before settling the X odds above; the main session's lines do not know it.
Files frozen with this one: probe3.py, gq2.py, ids.py, read.py.
