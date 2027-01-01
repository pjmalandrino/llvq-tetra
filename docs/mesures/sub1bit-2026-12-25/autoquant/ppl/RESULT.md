# N9 and Tetra AutoQuant on one perplexity scale, Qwen3-0.6B-Base

Wed Dec 30 16:57:45 CET 2026. Research done with SCUB. Exploratory, post hoc. Perplexity, KL and top-1 are *measured*; bytes and rates are *computed*. The WikiText-2 test split and the confirmation lot were not read.

## 1. Verdict

1. **The sub-1-bit recipe matches the best AutoQuant allocations near 3.1 b/param, at 61 % of their bytes.** N9 reads 19.24 and 19.16 at 1.893 b/param (141.0 MB). `free/mid` reads 19.00 (S1) and 19.19 (S2) at 3.098 b/param (230.8 MB). The perplexity gap is not separated over the 20 windows. On KL, S1 is ahead of N9 (.488 against .536, difference -.049 [-.073, -.019]).
2. **N9 beats the hand recipe and every allocation measured here that kernel 4E accepts** (`prod`, 2.97 to 3.27 b/param). These read 20.84 to 23.65, and the hand recipe reads 23.06.
3. **AutoQuant is ahead of N9 from 3.55 b/param.** `free/high` S1 reads 16.35, all int4 15.91 (rounded) and 14.41 (GPTQ).
4. **This compares two whole pipelines, not two formats.** N9 was trained end to end on WikiText-2 train, the corpus family of this reading. The AutoQuant weights had no training and were calibrated on dclm-edu. How much of N9's lead comes from that is not measured.

## 2. Gates

All pass. One evaluation function serves both families: the sandbox's transformers model, dense float32 weights, on mps.

| gate | expected | read | relative gap | tolerance | |
|---|---|---|---|---|---|
| G1 original, N9 lot | 11.817644 | 11.817640 | -3.5e-07 | 1e-04 | PASS |
| G2 N9 seed 0 | 19.243004 | 19.243004 | +2.7e-09 | 1e-03 | PASS |
| G2 N9 seed 1 | 19.156826 | 19.156826 | -1.0e-08 | 1e-03 | PASS |
| G3 free/mid/r/S1 kl | 0.497313 | 0.497313 | -9.5e-07 | 2e-03 | PASS |
| G3 free/mid/r/S1 ppl | 22.304134 | 22.304151 | +8.1e-07 | 2e-03 | PASS |
| G3 ref/allT kl | 1.143199 | 1.143198 | -9.8e-07 | 2e-03 | PASS |
| G3 ref/allT ppl | 42.139761 | 42.139792 | +7.3e-07 | 2e-03 | PASS |
| G3 hand/mid/r kl | 0.687879 | 0.687878 | -9.7e-07 | 2e-03 | PASS |
| G3 hand/mid/r ppl | 26.603475 | 26.603489 | +5.2e-07 | 2e-03 | PASS |

## 3. Main table: first 20 validation windows of 2,048 tokens

40,940 predicted tokens. KL (nats a token) and top-1 agreement are against the original, on the same positions. Last column: log-perplexity difference to the mean of the two N9 seeds, with a 95 % paired bootstrap over windows. Positive means worse than N9.

| model | whole model MB | whole model b/param | coded matrices b/w | perplexity | KL | top-1 % | nats against N9 |
|---|---|---|---|---|---|---|---|
| original | 1192.1 | 16.000 | 16.000 | 11.82 | 0.0000 | 100.00 | -0.485 [-0.514, -0.457] |
| N9/s0 | 141.0 | 1.893 | 0.970 | 19.24 | 0.5376 | 66.69 | reference (mean of seeds) |
| N9/s1 | 141.0 | 1.893 | 0.970 | 19.16 | 0.5351 | 66.60 | reference (mean of seeds) |
| ref/allT | 207.6 | 2.786 | 2.178 | 35.42 | 1.1081 | 53.56 | +0.612 [+0.550, +0.678] |
| free/low/r/S1 | 218.9 | 2.938 | 2.384 | 20.68 | 0.5747 | 65.14 | +0.074 [+0.043, +0.110] |
| free/low/r/S2 | 218.9 | 2.938 | 2.385 | 20.39 | 0.5674 | 65.64 | +0.060 [+0.029, +0.095] |
| prod/low/r/S1 | 221.0 | 2.966 | 2.422 | 23.65 | 0.7073 | 61.19 | +0.208 [+0.170, +0.252] |
| prod/low/r/S2 | 221.0 | 2.966 | 2.422 | 23.20 | 0.6892 | 61.52 | +0.189 [+0.154, +0.230] |
| prod/mid/r/S1 | 230.7 | 3.096 | 2.599 | 22.29 | 0.6472 | 62.34 | +0.149 [+0.112, +0.190] |
| prod/mid/3-option S1 | 230.7 | 3.096 | 2.599 | 21.21 | 0.5965 | 63.94 | +0.100 [+0.066, +0.138] |
| free/mid/r/S1 | 230.8 | 3.098 | 2.600 | 19.00 | 0.4876 | 67.63 | -0.010 [-0.041, +0.027] |
| free/mid/3-option S1 | 230.8 | 3.098 | 2.600 | 18.58 | 0.4679 | 68.72 | -0.033 [-0.062, +0.000] |
| prod/mid/r/S2 | 230.8 | 3.098 | 2.601 | 22.00 | 0.6371 | 63.04 | +0.136 [+0.101, +0.174] |
| free/mid/r/S2 | 230.9 | 3.098 | 2.601 | 19.19 | 0.5058 | 67.04 | -0.001 [-0.031, +0.035] |
| hand/mid/r | 230.9 | 3.099 | 2.602 | 23.06 | 0.6852 | 61.70 | +0.183 [+0.147, +0.223] |
| prod/high/r/S1 | 243.2 | 3.264 | 2.826 | 20.84 | 0.5857 | 64.02 | +0.082 [+0.048, +0.120] |
| prod/high/r/S2 | 243.3 | 3.266 | 2.828 | 20.90 | 0.5889 | 64.08 | +0.085 [+0.050, +0.121] |
| free/high/r/S1 | 264.6 | 3.551 | 3.214 | 16.35 | 0.3349 | 71.92 | -0.161 [-0.190, -0.128] |
| free/high/r/S2 | 264.6 | 3.551 | 3.214 | 17.24 | 0.3969 | 70.46 | -0.108 [-0.137, -0.077] |
| ref/all4 | 321.6 | 4.317 | 4.250 | 15.91 | 0.3029 | 73.03 | -0.188 [-0.214, -0.163] |
| ref/all4g | 321.6 | 4.317 | 4.250 | 14.41 | 0.2166 | 77.51 | -0.287 [-0.314, -0.261] |

- `ref/all4g` is int4 written by GPTQ. `r` is the rounded int4 writer.
- **The two 3-option rows are not in `DECISIONS.json`.** They come from `MIXWRITER.json`, solved after the pilot.
- The original is counted at f16.

## 4. Cross-check: the pilot lot

64 windows of 1,024 tokens, 256 positions each, the pilot's own positions. N9 was run through the function of section 2, which reproduces three rows of `table.csv` to 1e-6, not through `bench.py` itself.

| model | whole model MB | whole model b/param | KL | top-1 % | perplexity | source |
|---|---|---|---|---|---|---|
| original | 1192.1 | 16.000 | 0.0000 | 100.00 | 13.88 | measured here |
| N9/s0 | 141.0 | 1.893 | 0.5592 | 66.04 | 22.62 | measured here |
| N9/s1 | 141.0 | 1.893 | 0.5455 | 66.23 | 22.37 | measured here |
| ref/allT | 207.6 | 2.786 | 1.1432 | 51.98 | 42.14 | `table.csv`, reproduced |
| free/low/r/S1 | 218.9 | 2.938 | 0.5926 | 64.42 | 24.41 | `table.csv` |
| free/low/r/S2 | 218.9 | 2.938 | 0.5821 | 64.54 | 24.01 | `table.csv` |
| prod/low/r/S1 | 221.0 | 2.966 | 0.7175 | 60.47 | 27.53 | `table.csv` |
| prod/low/r/S2 | 221.0 | 2.966 | 0.6950 | 61.02 | 27.00 | `table.csv` |
| prod/mid/r/S1 | 230.7 | 3.096 | 0.6550 | 61.76 | 25.98 | `table.csv` |
| free/mid/r/S1 | 230.8 | 3.098 | 0.4973 | 66.96 | 22.30 | `table.csv`, reproduced |
| prod/mid/r/S2 | 230.8 | 3.098 | 0.6429 | 62.66 | 25.65 | `table.csv` |
| free/mid/r/S2 | 230.9 | 3.098 | 0.5162 | 65.80 | 22.50 | `table.csv` |
| hand/mid/r | 230.9 | 3.099 | 0.6879 | 61.55 | 26.60 | `table.csv`, reproduced |
| prod/high/r/S1 | 243.2 | 3.264 | 0.5929 | 63.43 | 24.30 | `table.csv` |
| prod/high/r/S2 | 243.3 | 3.266 | 0.5922 | 64.06 | 24.28 | `table.csv` |
| free/high/r/S1 | 264.6 | 3.551 | 0.3384 | 71.64 | 19.12 | `table.csv` |
| free/high/r/S2 | 264.6 | 3.551 | 0.3976 | 70.09 | 20.12 | `table.csv` |
| ref/all4 | 321.6 | 4.317 | 0.3066 | 72.16 | 18.48 | `table.csv` |
| ref/all4g | 321.6 | 4.317 | 0.2233 | 76.81 | 16.88 | `table.csv` |

**The order around N9 is the same on both lots, in perplexity.** `free/mid` S1 is just ahead of both seeds and S2 falls between them; every `prod` allocation is behind both. This is not an independent confirmation: 20 of the 64 pilot windows are second halves of the main lot's windows.

## 5. Caveats

1. **The embedding evaluated is not the embedding counted, in both families.** Every row was evaluated with the original float embedding and tied head. The accounting charges int4 g64 (4.5 b), 87.5 MB. The perplexity with the quantised embedding is not measured, for either family. The comparison is on equal terms, but no row is the reading of a complete file of that size.
2. **Embedding share.** It is 62 % of N9's bytes and 38 % of `free/mid`'s. The whole-model ratio is 1.64; on the coded matrices alone it is 2.68.
3. **N9's bytes are an account, not a file.** They are 427,198,208 bits for the matrices, including 617,984 bits for the stored first-position vectors, plus the same embedding and norms as AutoQuant. The N9 script prints 1.8943 b/param because it counts 51,200 stored factors again as parameters. N9's norms are trained and evaluated in f32, counted in f16.
4. **Data.** N9: WikiText-2 train, 128 windows of 2,048 tokens for the blocks, then 2,048 steps on windows of 512. AutoQuant: dclm-edu for the encodings, WikiText-2 train for the choice of allocation.
5. **N9's variant was chosen on these same 20 windows** (point 194 of `FINDINGS.md`), which favours it. The AutoQuant allocations were fixed before any validation reading, except the two 3-option rows.
6. **Small sample.** Two seeds for N9, one calibration draw for AutoQuant, one 0.6B model. The intervals cover windows only.
7. **Text only.** The pilot found that text KL does not predict ARC. N9 was not read on ARC here.
8. **Serving.** Kernel 4E does not accept the `free` allocations with k in int4. No N9 kernel was measured.
9. **ShamAN-Q cannot be placed in this table.** Its 22.96 at .97 b/w is a TEST figure read in its paper, not rerun. N9 already read 21.77 on test (mean of 21.86 and 21.68, point 202 of `FINDINGS.md`). AutoQuant has no test reading.

## 6. Cost

538 s of GPU lock on the Mac: 417 s for the full run, 121 s for a first attempt stopped by a JSON type error during G3; the gates it had reached passed, and the full run replayed them all. 0 dollar.

## 7. Files

`eval_ppl.py`, `run_ppl.sh`, `report.py`, `per_window.npz` (windows x KL, top-1, cross-entropy), `table.json`, `allocations.json`, `gates.json`, `report.txt`, `eval.log`, `eval_attempt1.log`, `gpu_seconds.txt`, `RESULTS.sha256`.
