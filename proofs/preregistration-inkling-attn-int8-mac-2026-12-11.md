# Prereg: Inkling 2 Mini's attention in int8 g64, the quality reading on the Mac (2026-12-11)

Written before the first measurement of this lot. Not edited after its timestamp; deviations go in `-ECARTS.md`
beside it. Operator's order relayed by the main session: parts a and b of section 9 of
`docs/mesures/inkling-150-etude-2026-12-11.txt`, on this Mac, at 0 $, no card job, not part c (GSM8K). Predictions
signed by the main session. Nothing is served by this lot: the switch it adds is off by default and refused outside
candle's attention.

## Question

Lever L1 of the study holds Inkling 2 Mini's attention matrices on the card as int8 instead of BF16, converted at
load: the file does not change, a visit reads 1.37 GB a token instead of 2.58 (*computed*). The study estimates the
quality cost at under 0.03 % of perplexity by scaling the int4 g128 cost by the error energy (*estimated*); no int8
reading exists. Does int8 g64 attention stay inside the +-0.12 % band, before any kernel is written?

## The object

Every matrix the CUDA kernels `ad_products` and `ad_out` read: `wq`, `wr`, the sink, `gate_attn`, `wk`, `wv`, `wo`
in each of the 24 layers, and the key and value `weight_proj` of the four dynamic layers (176 matrices, 646,004,736
weights, *computed* from the file's header). Each is the BF16 value narrowed to binary16, quantized by
`llvq-llm/src/embedquant.rs` `quantize_affine` at 8 bits in groups of 64 along the input (f16 scale and bias), and
decoded as `RawTensor::to_f32` decodes. Two implementations of that one rule: `ops/inkling/attn_q8.py` (part a) and
`inkrun --attn-q8 on` (`Inkling::round_attention_q8`, part b). Control C1: the SHA-256 of the decoded values in the
same order is the same in both; the Python side reads `d4cb2bf2096e58abb9f2486a70a0cf835b88123fa882fd77cf344937a0dcef71`
(written by `attn_q8.py build` before this prereg, no model loaded). If C1 fails, the lot stops and reports.

## Method

a. The reference reading. The harness of 2026-11-22 as `curve.py` runs it (transformers 046bdb8cc2, float32, MPS),
   the curve's 8 WikiText-2 windows of 2,048 (fingerprint f1acc067bf1b610c), the cached native teacher. Two arms:
   - `k00_attnq8`: the served file (k00: lattice experts, int4 g64 tables) with the attention in int8 g64. Paired
     window by window with k00's rows of 2026-12-05 (KL 0.0880, top-1 88.66 %).
   - `attnq8_only`: the attention in int8 g64 alone, every other tensor native. Beside `attn_int4_only` of
     2026-11-22 (the four int4 g128 matrices alone: KL 0.0170, top-1 94.50 %).
   Reported: KL against the native model with its bootstrap interval over windows, top-1, and for `k00_attnq8` the
   paired difference to k00 (KL, top-1, NLL) with its bootstrap interval.

b. The band, in the engine. `inkrun --score-prompt on --nll-out` on Metal, the protocol of
   `inkling-mac-fenetre-ppl-2026-11-27.txt`: the six WikiText-2 test windows of 2,048 (2,047 positions each) and the
   two joined texts of 6,144 (6,143 positions each) of that lot, the same files (their sha256 in that lot's
   `texts.sha256`). Two arms that differ by one switch: `served` (`--attn-q8 off`) and `q8` (`--attn-q8 on`). Both
   run `--attn candle`, so attention is held in f32 and the `q8` arm holds the decoded values; every other flag is
   that lot's reference (fused glue, int4 head, pieces of 512, score chunks of 128, slack 1,024, full window). The
   binary is built from this lot's commit; its sha256 goes in the raw files. One guarded job, `nice`, a hard limit
   per run, 45 s between runs, `served` then `q8`, text by text. Paired by position with that lot's statistics
   (ratio = exp(mean paired difference of NLL, q8 minus served) - 1, 95 % interval from 1.96 standard errors).

## Decision rule

- Primary: the joined texts pooled (12,286 positions). PASS: the point AND its 95 % interval are inside +-0.12 %.
- Secondary: the single windows pooled (12,282 positions). Reported against the same band; it does not decide.
- Part a does not decide the verdict. Its figures are reported against the predictions below.
- On PASS the journal says L1 clears the Mac quality gate for the card work (study section 10, step 2), and that
  the card ppl stays owed. On FAIL it says L1 costs quality beyond the band and the card kernels are not written on
  this reading alone; the operator decides.
- The resolution is about +-0.07 % (the 2026-11-27 lot): a cost under that reads as inside, not as zero.

## Signed predictions (the main session, before the run)

| quantity | predicted |
|---|---|
| primary pooled point (b) | inside [-0.03 %, +0.03 %] |
| primary, point and interval inside +-0.12 % (the rule) | PASS |
| KL of `attnq8_only` against native (a) | below 0.0170, the int4 g128 trial of 2026-11-22 (`attn_int4_only`) |
| KL of `k00_attnq8` against native (a) | within 0.001 of k00's 0.0880 (the study's prediction) |

## What this lot does not do

No card, no paid run, no CUDA code. No GSM8K (part c). No default changes; nothing served. One machine; at most
12,286 positions a pool: a cost under about 0.07 % is not resolved.
