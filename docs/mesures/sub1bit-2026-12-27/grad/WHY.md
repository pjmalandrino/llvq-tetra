# WHY g.d < 0 for the true inherited error
Verdict: the contraction is real, not an artifact of the residual, and it does not come from the coder of the group. Upstream weight noise makes the CLEAN blocks answer less (curvature, second order: attention pattern first, then the MLP's gate). The stream loses part of what they should have written; the next group's internal activity falls; its error, which is carried by that activity, falls with it. To leading order slope = -A_k t, A_k a number of the clean block.
Qwen3-0.6B-Base, train windows only, one model, Sun Dec 27 09:27:41 CET 2026. MEASURED here unless said. "Slope" = d/ds of r2 at s = 0, raw error, median over 27 groups. r3 = rounding 3 bits, g3 = GPTQ 3 bits, both built here.

## The candidates
| | cause | prediction that could fail | result |
|---|---|---|---|
| H1 | lost response: d holds the attenuation of what upstream groups wrote | the part of each write error predicted by the group's own clean answer carries the slope | **KEPT, refined.** It carries .97 (r3) and .76 (g3) on MLPs, 1.03 and .83 on attention, for .55 and .33 of the energy of d |
| H1a | ... because the upstream CODERS shrink their answer | the coders' explained parts, carried through the net, hold the slope; random unbiased errors do not contract | **DEAD.** Shares .50 / .50 (r3), .37 / .63 (g3). Four purely random upstream errors give the same slope |
| H1b | ... as a uniform shrink, one factor a group | the best combination of the clean writes carries it | minor: .33 to .5 of the even slope |
| H2 | shared hard directions: upstream residuals aim at this group's S | the residual write errors carry the slope; a random twin of this group's error does not contract | **DEAD** for r3 (share .03; twin -.165 for -.193 on MLPs). In g3, .24 of the slope is there. In attention the twin contracts only about half as much (-.134 for -.249): the actual error counts there |
| H3 | nonlinearity | the linear readings S y already contract as much as the group | **HALF RIGHT, twice.** Rounding: readings nearly flat (-.013, -.057), the fall is made after them. Upstream too: the curvature of the clean blocks makes the loss |
| H4 | artifact of the refit | raw error, or a map fixed on the clean stream, shows no contraction | **DEAD.** Raw -.193 (23 of 27), map fixed -.503 (27), refitted -.430 (27). But removing the explained part doubles the effect for r3; quote raw and residual apart |
| H5 (mine) | parity: only the part of d even in the upstream weight error has a mean effect | flip the sign of every upstream weight error: d_e = half sum, d_o = half difference; d_o must have no steady sign | **KEPT**, with a fluctuation larger than I forecast. See below |
| H6 (mine) | the norm: noise takes room in the denominator, each block answers less | the denominator's curvature carries .25 to .8 of the slope | **DEAD**: .06 to .10 on MLPs, .14 to .19 on attention |
| H7 (mine) | the common part of d (same for all tokens) contracts | slope of the mean part negative | **OPPOSITE**: it usually expands; it hides the contraction in GPTQ attention (DERIVE section 5) |

## The decisive reading: the mirror (mirror.py, 8 windows)
| source of d | t (MLP groups) | slope(d) | slope(d_e) | slope(d_e)/t | slope(d_o) |
|---|---|---|---|---|---|
| r3 | .246 | -.211 | -.243 | -1.31 | +.079 |
| r3, error halved | .055 | -.023 | -.057 | -1.20 | +.037 |
| g3 | .095 | -.123 | -.098 | -1.10 | -.008 |
| g3, halved | .021 | -.024 | -.022 | -1.11 | -.004 |
| four random twins | .285 to .296 | -.297 to -.356 | -.272 to -.305 | -1.08 to -1.25 | -.023 to -.055 |
(energy read: r3's error of the group, always the same, so only d changes)
- Share of the summed slope in d_e: 1.38 (r3), .88 (g3), .83 to .94 (twins); attention .86 to 1.07. It is over 1 for r3 because that one draw's d_o happens to push up.
- By origin, share of the even slope: curvature C of the clean blocks .94 to .97; interaction I about 0; own second order O .02 to .05 (MLP). Attention under g3: C .73, O .28.
- C by nonlinearity (mech.py), MLP groups: attention pattern .52 to .61, gate times up .27 to .35, norm denominator .06 to .10. Attention groups: .29 to .36, .30 to .42, .14 to .19. The order of the split puts cross terms with the norm in N.
- **A_k is a number of the clean block**: across the 8 sources, Spearman of slope(d_e)/t with r3's: .93 to .99 (MLP), .94 to .99 (attention); median relative gap 3 to 21 %. It runs from about 0 (blocks 16, 19) to 3.6, and is NEGATIVE (expansion) on the last MLP.
- Attack on it (profile_.py): error in MLPs only, in attentions only, in blocks 0 to 8 only: Spearman .89 to .96, median ratio .78 to 1.21. Random factor per group (sd .7 in log), t = .006 and .014: .85 to .95, ratio .82 to 1.17. The first version of that arm FAILED (Spearman .37 and .44): it had t = 9 to 13, outside any small-t law.
- What the fall is: the clean energy of the group's internal activity (gate times up, or the mixed values), a quantity without any coder, has slope -.193 under r3's d, the same as r3's error; Spearman .85 (MLP), .79 (attention). Under g3's d, .96 and .92.
- It is NOT that the clean weights read less: |W y|^2 rises for gate, q, k (22 to 26 groups of 27, r3 d) and falls only for up and v. The fall is in the product and in the mixing. Why the product falls is not derived.

## Predictions, scored (PREDICT-1 to 8, hashed before each reading)
Held: L1, L2, L3, L6, L7, L9, E3, E4, E7, S1, S3, S5, S6 (the iso formula fails in relative terms on r3's q and k, where the rise is under .01), W3, X1 to X4, Y2, Y3, Z1.
Failed: L4 in attention (twin/r3 .54, line .67); L5 (no exception at 256 tokens); L8 for g3 (.65 for .70); E1 as written (share 1.38 for at most 1.2, |d_e|^2 .52 of |d|^2 for .25; the kill line, under .5, is not met); E2's second half (d_o negative on 7 groups, line 8 to 19); E5; E6 (C .97 for at most .7); S2 (q and k positive); S4 in attention (cosine about 0); S7 for up; W1 (killed the idea of selective reading by the clean weights); W2; line N of PREDICT-6 and with it the closed form; Y1.
Y1 was rerun with a repaired arm (Z1), declared as a second attempt.

## What the data already on disk decided
groups_q.csv has raw and residual, and "-other": enough to kill H4 and to see the common part. It cannot separate H1 from H2, nor see parity: that needed the mirror.
