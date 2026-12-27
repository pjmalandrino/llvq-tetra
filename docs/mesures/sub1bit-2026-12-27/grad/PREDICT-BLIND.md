# PREDICT-BLIND: the blind experiment of STATEMENT.md on h2oai/h2o-danube3-500m-base (0ac6d9d2999a)
Written Sun Dec 27 09:29:54 CET 2026. No number of this family has been computed or read by me: I have opened config.json, the tensor names and the list of token files, nothing else. The model is not virgin for the lab (shuffle/, synth/), only for these quantities.

## The line, copied verbatim from STATEMENT.md (sha256 c318e838...)
>  1. random twin of 3-bit rounding times .3: read A_k = -slope(d_e)/t for every group, energy read = 3-bit rounding's own error at group k. Freeze and hash the table A_k.
>  2. then 3-bit rounding, 3-bit GPTQ, and rounding in the first third of the blocks only: read slope(d_e) and t at every group, with the mirror run.
>  Prediction: slope(d_e) = -A_k t, no constant fitted.
>  **Kill line: dead if, on MLPs or on attention, two sources of the three have a Spearman correlation of A_k under .70 or a median ratio outside .67 to 1.5.** Also dead if the clean curvature carries under .5 of the even slope.
>  Arms with median t over .5 are void, not passed.

## Pinned choices
- Forward: dglib.py, a copy of glib.py without q and k norms (plain Llama), checked against transformers (gap of logits under 1e-3 or I stop). Float32, CPU, 6 threads.
- Windows: WikiText-2 train, 256 tokens, permutation rng(5) as on the 0.6B; the first 8 are read; 128 others calibrate GPTQ (independent Hessians on the clean stream, damping .01). Position 0 out.
- 16 blocks; block 0's attention is never coded; groups read: 15 MLPs and 15 attentions (blocks 1 to 15).
- Sources: twin = Gaussian error with the row-and-group-of-128 sizes of 3-bit rounding, times .3, one draw, seed 7. round = my r3 (groups of 128, min-max grid with zero point). gptq = my g3. third = r3 in blocks 0 to 4 (16 // 3 = 5 blocks), original weights after.
- Mirror run: the same with every upstream weight error's sign flipped. d_e = half sum. slope(d_e) = 2 <G, d_e> / K, G the gradient of half the RAW energy of r3's error at group k on the clean stream, each token divided by |h|^2. t = mean over tokens of |d|^2 / |h|^2 for the unflipped run. A_k = -slope(d_e)/t. All as in mirror.py.
- Spearman over the 15 groups of a type between a source's A_k and the twin's. Median ratio = median over groups of source over twin, signs kept.
- A source fails for a type if its Spearman is under .70 OR its median ratio is outside .67 to 1.5. Dead if two or three sources fail for MLPs, or two or three for attention.
- Void: median t over the type's groups above .5. A void source counts neither way; dead still needs two failures; if two or more sources of a type are void and it is not dead, that type is void.
- Curvature clause (the text does not name its arm; I pin it here): share = sum of the C part over sum of the even slope, by source and type; dead if under .5 for two sources of three on MLPs or on attention.
- Scripts written before this file and hashed with it: dglib.py, dbuild.py, dmirror.py, dtable.py, djudge.py.

## Forecast (80 % range)
| source | MLP Spearman | MLP ratio | attention Spearman | attention ratio |
|---|---|---|---|---|
| round | .88 (.68 to .97) | 1.05 (.8 to 1.4) | .88 (.68 to .97) | 1.05 (.8 to 1.4) |
| gptq | .88 (.68 to .97) | 1.05 (.8 to 1.4) | .85 (.65 to .96) | .95 (.7 to 1.3) |
| third | .75 (.45 to .93) | 1.15 (.7 to 1.7) | .80 (.5 to .95) | .95 (.6 to 1.5) |
Curvature share .9 (.7 to 1.05) in all six. slope(d_e) negative on 13 of 15 or more in all six cells.
P(not dead) .62; P(some source void) .10; P(curvature clause kills) .05. Weakest point: with 15 groups a Spearman of true value .85 falls under .70 about one time in seven.

## Companion, on shuffle/groups.csv, rows model = d (file not opened yet)
Line, verbatim: "odd part of r2 under d minus odd part under another token's d is negative on 80 % of the groups or more, residual error, each coder, MLP and attention, scale .25."
Odd part = (r2(x) - r2(-x))/2, displacement names "d", "-d", "other", "-other", column r2, scale .25. 80 % of 15 = 12 groups. It holds only if every cell (coder by type) reaches 12 of 15.
Forecast: MLP cells 15, 15, 14, 15 (r3, g3i0, r4, one1); attention 14, 13, 14, 15. P(all cells hold) .65. Weakest: GPTQ attention.
