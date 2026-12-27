# BLIND: the blind experiment of STATEMENT.md on h2o-danube3-500m-base
**Verdict: DEAD. On MLPs all three sources of three fail the kill line, on the Spearman correlation (.59, .30, .62 for a line of .70). The block-by-block constant A_k does not carry over from random noise to a real coder on this family.** Attention passes (one failure of three), but the line kills on either type. The companion test on the shuffle's CSV HOLDS in all eight cells.
Written Sun Dec 27 09:34:23 CET 2026. *Measured*, CPU, 0 dollar, 8 train windows of 256 tokens, 15 MLPs and 15 attentions, one draw of the twin. Forward checked against transformers: relative logit gap 2e-6.

## Kill line, by source and type
Forecast in brackets. Line: Spearman at least .70, ratio within .67 to 1.5; void if median t over .5.
| type | source | median t | Spearman of A_k with the frozen table | median ratio | result | curvature share |
|---|---|---|---|---|---|---|
| MLP | rounding 3 bits | .263 | .593 (.88) | 1.16 (1.05) | FAIL | 1.19 |
| MLP | GPTQ 3 bits | .260 | .300 (.88) | 1.15 (1.05) | FAIL | 1.35 |
| MLP | rounding, blocks 0 to 4 only | .145 | .621 (.75) | 1.27 (1.15) | FAIL | 1.17 |
| attention | rounding 3 bits | .277 | .886 (.88) | 1.21 (1.05) | ok | .98 |
| attention | GPTQ 3 bits | .261 | .689 (.85) | .79 (.95) | FAIL | 1.05 |
| attention | rounding, blocks 0 to 4 only | .138 | .789 (.80) | .90 (.95) | ok | .99 |
- No arm is void. The curvature clause (share under .5) does not kill.
- 10 to 90 % bootstrap over groups for the MLP Spearmans: .29 to .86, -.10 to .74, .34 to .82. With 15 groups they are wide, and .70 is inside all three. That was known and priced before the run; the rule is on the point value.

## Forecast against result
- P(not dead) was .62: wrong. The GPTQ MLP Spearman (.300) is below my 80 % range (.68 to .97); rounding (.593) is below its range too; the other four Spearmans and all six ratios are inside theirs.
- slope(d_e) negative on 13 of 15 or more in all six cells: held (15, 13, 14 on MLPs; 14, 14, 14 on attention).
- Curvature share .7 to 1.05: attention inside, all three MLP values above.

## What this kills and what it leaves
- Killed: "A_k is a property of the clean block and of the shape of its own error; it does not depend on the upstream coder or on where the error was made." The sentence in STATEMENT.md must not be used.
- Not killed, and not promoted: the median ratios are inside the band in the six cells, and the even part of the slope is negative on 84 groups of 90. These were not the kill line. A one-number-per-model version would be a NEW statement needing a new family.
- The first claim of the lab, contraction under the true d, is seen again here: slope(d) negative on 14, 14, 14 of 15 MLPs and 14, 13, 14 of 15 attentions.

## Where it failed (post hoc, changes nothing)
MLP of block 1 under GPTQ reads A_k = -1.27 where the table says +1.16; the last MLP reads +.67 (rounding), -1.12 (GPTQ), -.47 (first blocks only) where the table says .04. In these the interaction I and the blocks' own second order O are as large as the curvature C or larger (last MLP under rounding: C 2.02, I -1.80, O .46; block 1 under GPTQ: C .53, I .36, O -2.16). On the 0.6B, I was about 0 over the sum of the MLPs. So "the clean curvature does it all" is not true block by block here. A summed share over 1 (1.17 to 1.35) already says that the other parts oppose it. Why these blocks differ is not explained. I did not recompute the Spearmans without them.

## Companion test (shuffle/groups.csv, model = d, residual, scale .25)
Line: odd(d) minus odd(other token's d) negative on 80 % of the groups (12 of 15) in every cell. **HOLDS, 8 cells of 8.**
| type | coder | odd part under d | under another token's d | difference | negative (forecast) |
|---|---|---|---|---|---|
| MLP | rounding 3 | -.047 | +.027 | -.066 | 14 (15) |
| MLP | rounding 4 | -.010 | +.005 | -.016 | 14 (14) |
| MLP | GPTQ 3 | -.027 | +.018 | -.049 | 15 (15) |
| MLP | 1-bit container | -.229 | -.012 | -.211 | 15 (15) |
| attention | rounding 3 | -.035 | +.050 | -.060 | 14 (14) |
| attention | rounding 4 | -.008 | +.004 | -.011 | 14 (14) |
| attention | GPTQ 3 | -.023 | +.023 | -.040 | 15 (13) |
| attention | 1-bit container | -.141 | +.037 | -.179 | 14 (15) |
- Medians over 15 groups, *computed* from the bench's file.
- The raw error (not the line) gives 13 to 15 in the eight cells. The GPTQ attention exception is there again on the raw error: odd(d) negative on 8 of 15, and 13 of 15 once the common part is removed.
- What it says: the token's own part of the inherited error lowers the residual's energy, on two families and four coders. It says nothing about A_k. The 15 groups share one upstream error, so they are not 15 independent trials. The main session had read this file for other statistics, not this one.

## Deviations and incidents
1. The first hash command ran while a generator script had failed: PREDICT-BLIND.md, dtable.py and djudge.py were hashed at 09:29:54, but dglib.py, dbuild.py and dmirror.py did not exist yet. They were hashed in the next command, before any number of this family.
2. The diff showed that dmirror.py forgot the factor .3 of the twin. It was never run. dmirror_b.py is the same file with that factor, hashed before the coders were built.
3. Order kept: table AK.csv hashed at 09:32:19, before the three sources were run.
4. STATEMENT.md, DERIVE.md and WHY.md were not edited. WHY.md and STATEMENT.md still state A_k as on the 0.6B: read them with this file.
5. GPTQ here is my own build, calibrated on 128 windows of 256 tokens. On this family it makes as large a t as rounding (.260 for .263), against .095 for .246 on the 0.6B. Not investigated.
Files: AK.csv, blind1.pt, blind2.pt, djudge.out, companion.out, PREDICT-BLIND.md. The coders were deleted; dbuild.py rebuilds them in 75 seconds.
