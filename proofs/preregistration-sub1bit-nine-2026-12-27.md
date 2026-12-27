# Preregistration: Qwen3-0.6B-Base at 0.973 bits a weight, nine times the block-stage steps, two seeds

Written 2026-12-27 from `final/PREREG-DRAFT.md` of the run directory, before any step of the two jobs. After the stamp this file is not edited; a
deviation goes beside it, in `preregistration-sub1bit-nine-2026-12-27-ECARTS.md`.

- Operator's go: 2026-12-27, about 15:05, "Ok c'est parfait" in answer to the question "two seeds, nine times the steps, variant by the written rule, cap 15 $"; then about 15:15, "Go" to commit this file without push and to 128 calibration windows. Spending cap: 15 $, set for L4 cards. Then about 16:42, "Go a100", after being told that the A100 is expected at about 10.9 $ for two seeds and that its worst case by timeouts exceeds 15 $ (see section 8).
- sha256 of this file: ____ (in the journal, not here)
- OpenTimestamps: ____

## 1. Question

At the bit rate ShamAN-Q reports (0.973 b/w) and on the same checkpoint, does our recipe, given nine times its block-stage steps, reach a
lower WikiText-2 test perplexity than the two published methods: NanoQuant 27.56, ShamAN-Q 22.96? Both figures are *reported*, not rerun here. The original
model reads 12.66 in both accounts.

## 2. Object

- Model: `Qwen/Qwen3-0.6B-Base`, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. 440,401,920 projection weights in 28 blocks.
- Rate asked: 0.973 b/w. Expected: 0.9699 (products) or 0.9700 (channels), the printed accounts of the Mac runs.
- Recipe, block stage: whole neurons kept in the MLP; products in q and k, 48-bit words; derived metric for q, k, v; closed-form `down` with its dose; first
  position stored from block S on, S found by the rule. 128 calibration windows of 2,048 tokens of the WikiText-2 train split, 4 held out.
- Budget: 1,152 + 4 x 1,728 = 8,064 steps a block, nine times the 896 of the Mac runs. Global stage unchanged: 2,048 steps on
  2,048 train windows of 512 tokens, 16 held out.
- Code: commit `df52737c`. Image `Pier-Jean/llvq-runner-sub1bit@9e11a364993f0b80597e52863ce4df0c20ecb6fc`; its `ops/sub1bit` files and coder crates
  have the same git hashes as that commit.
- Command: `ops/jobs/sub1bit-cuda.sh`, MODE=nine, VARIANT=channels, FLAVOR=a100-large, CALIB=128, TIMEOUT_OVERRIDE=3h, SEED=0 and 1.
  The draft named l4x1; no L4 card was free on 2026-12-27 (a smoke queued 24 minutes without starting, then cancelled, never billed) and
  the operator chose the A100 ("Go a100"). The recipe had never run on an A100 before the smoke of section 3. sha256 of the printed job scripts:

```
0b7e5a2ff1a9d2550f71b5ea1ef92a08ae218f6d6a002bbb077361ac94852f9b  channels, a100-large, seed 0
217dd4d4f1b9e3c7271c66996e804e2a9b5e7d85716511cf456a12a8c4c92ac9  channels, a100-large, seed 1
```

## 3. Variant rule

Input: the stacked run on the Mac (`rcompile_ch.sh 0`, outputs CH48_s0 and CH48_s0_g2048), read on validation, 20 windows. V is the number after the arrow on
the line `perplexity X -> V on 20 windows` of `CH48_s0_g2048/log.txt`.

- **channels** if V is at most 21.45 (line A1 of `wgptq/LINES-STACK-DAMP.md`, frozen at 14:15 before that run) and its printed rate is at most
  0.975 b/w;
- **products** otherwise, including if that run crashes or gives no number.

No other result of the stacked run changes the choice. If the rule gives channels, a smoke of that variant on the card must first end with
exit code 0. Otherwise nothing is launched and the operator decides.

| stacked run | value |
|---|---|
| validation before the global stage | 23.786767 |
| validation after the global stage, V | 20.277031 |
| held-out KL, before then after | 0.77036 then 0.60976 |
| rate printed | 0.970019 b/w (0.957178 code only) |
| **variant** | **channels** (V at most 21.45, rate at most 0.975) |
| smoke of that variant on the card (job, exit code) | job 6b31320ade475a52db2d3d42, a100-large, exit code 0 (`job rc 0`), 481 s of running time (0.33 $); value channels named in v and o of blocks 0 to 3; account 0.970019 b/w |

For reference, the products at the same budget, same seed: 27.69 then 22.11 (point 169).

## 4. Measurements

1. **Validation**, by the job: perplexity on the first 20 windows of 2,048 tokens of the WikiText-2 validation split, before and after the global stage.
2. **Reload**, on the Mac: the weights fetched from the bucket, checked against SHA256SUMS, read again on the same 20 windows.
3. **Test, once, at the very end**: only when both seeds have passed 1 and 2 and the rate check. Both files are read in one
   session. No training, selection or rerun follows. Both values are published whatever they are.

Test protocol, the one that gave 26.19 (point 77, `CN_s0_test`), unchanged: WikiText-2 raw test split tokenized whole; cut into **146
consecutive windows of 2,048 tokens** (299,008 tokens), the remainder dropped; each window scored on its own with no context carried over;
298,862 predicted tokens; perplexity = exp(total negative log-likelihood / predicted tokens); float32, Mac GPU. The original reads 12.660088.
One change of command, not of protocol: `sandbox.py --load-recon` cannot load the stored first position, so the same
function `sandbox.perplexity` is called through `sink_global.py --steps 0`. It scores the unchanged model twice in one pass of the command;
the two numbers must be equal.

Earlier readings of the test split on this model, for the record: 124.13 (20 windows), then 33.00, 32.66 and 26.19 (146 windows). They came from
older recipes. This recipe has never been read on test.

## 5. Rate

Bits stored for the seven projection matrices of the 28 blocks, divided by their weights: codes, row and column scales, constants, indices of the kept neurons
and channels, and the stored first position. The global stage adds no bit. The number is the `total` of the `sum` line of the job's account.
Embeddings (tied with the head) and norms stay at 16 bits and are outside this figure, as in the published ones as we understand
them. The whole-model figure is published beside it: about 4.90 b/param with 16-bit embeddings, 1.89 with 4.5-bit ones (products, *computed*).

## 6. Endpoint and lines

Primary endpoint: T, the median of the two seeds' test perplexities (for two values, their mean), always printed with both values.

| line | holds if | forecast, channels | forecast, products |
|---|---|---|---|
| L1 beats NanoQuant | T < 27.56 | above .99 | above .99 |
| L2 within 1.0 of ShamAN-Q | T <= 23.96 | .87 | .43 |
| L3 beats ShamAN-Q | T < 22.96 | **.60** | **.13** |
| L4 under 22.0 | T < 22.0 | .27 | .02 |

Source: the referee's *estimates* (`design2/R/STACK.md`, 2026-12-26). The L3 figures are his, at equal bits: .60 for the base with cheap additions, taken here for
channels, and .13 for the base alone, taken for products. The other lines are *computed* from them with his 80 % ranges (20.9 to 23.7 and
22.4 to 25.1) and a normal law in nats. His medians are 22.2 and 23.7 at the run's own bits; at equal bits these odds imply 22.7 and 24.1.
Three limits: he assumed 512 calibration windows and this run has 128; his additions include more than channels; he wrote before points
169 and 184, both better than expected.

Cross-check, *computed*, not the forecast: from the products' measured 22.11, plus the test-against-validation gap of the older recipe (0.068 nat, one
model), times his factor of 0.85 to 0.97 for each fourfold of steps, products land between 21.7 and 24.5 on test, 23.0 in the middle.

If the seeds fall on both sides of a line, the line is judged on T and the text says that the seeds disagree. A distance to a line under 0.026 nat (about
0.6 of perplexity), the largest seed gap seen, is reported as "not separated from seed noise".

## 7. Failure of the run itself

A seed is invalid, and its test perplexity is not read, if any of these holds:
- the job does not end with exit code 0 and a passed SHA256SUMS check, or reaches its timeout;
- the rate is above 0.975 b/w;
- the reload differs from the job's validation perplexity by more than 0.1 % (about 0.02). The CPU and the Mac GPU differ by 0.01 % on
  4 windows, *measured*;
- the two numbers of the test command differ.

An invalid seed can be rerun once, same seed and settings, with the operator's go, before any test read. If only one seed is valid in the
end, it is read and published as a one-seed result and no line is declared held. A poor validation perplexity is a result, not a failure: the
test is read all the same.

## 8. Cost ceiling

Card: a100-large at 2.50 $ an hour. Expected, *estimated* from the smoke's own clock on this card (`cuda_port/estimate.py --smoke`, 481 s measured): about 109 min
and 4.56 $ a seed plus start-up, so about 9.5 $ for two seeds side by side. The smoke cost 0.33 $ (*measured* time, *computed* cost). Ceiling set by the
timeouts: 2 jobs of 3 h = 15.00 $, plus the smoke: 15.33 $. A job that reaches its timeout is lost (a run has no resume) and its seed is invalid by
section 7. The operator's cap is 15 $; he chose the A100 knowing its worst case could pass it. A rerun is outside this ceiling.

## 9. What will not be claimed

- Nothing about other models, sizes or rates: one model of 0.6B parameters, one rate, two seeds. No error bar is drawn from two seeds.
- Not that value channels alone bring the gain. In the run that introduced them (K1, -0.120 nat), the arm also re-solves the kept
  columns of `o` in closed form. The two effects are not separated, here either.
- Not an equal training budget. The rivals' figures are read in their papers. Both calibrate on 128 windows of 2,048 tokens; our global stage reads
  2,048 windows of 512, four times as many tokens.
- Nothing about text outside WikiText-2. An earlier sub-1-bit model of this project lost far more on other corpora (point 59).
- No speed or memory figure: the model is evaluated from dense reconstructed weights.
- A miss of L3 does not show that the format cannot reach ShamAN-Q, only that this budget and recipe did not.
