# Prereg: Inkling 2 Mini on CUDA, the attention rows read as int8 g64 in the GEMV kernels (lever L1, 2026-12-11)

Written before the run. Not edited after its timestamp; deviations go in `-ECARTS.md` beside it.

## Question

The largest single item of a decode step on CUDA is reading the attention weight rows: 2.584 GB of BF16 a token
(*computed*, 48 visits of `ad_products` and `ad_out`), 3.84 ms of the 13.8 ms step on an L40S and about 10.5 ms of the
28.15 ms step on an L4 (*computed* from the stage A census, `docs/mesures/inkling-visite-a-2026-12-11.txt`). Held as
int8 with a scale and a bias a group of 64, the same rows are 1.373 GB. Does the step get faster by the bytes saved,
and do the logits stay within a KL of 0.005 of the BF16 model's?

The quality of the values is already read on the Mac: int8 g64 attention alone sits at KL 0.00256 [0.00190, 0.00329]
from the native model, perplexity +0.0121 % [-0.0997, +0.1240] on the served file (*measured*,
`docs/mesures/inkling-attn-int8-mac-2026-12-11.txt`). The operator accepts this class B change tonight if the speed
gain is real, with a KL comparison as its only quality check: no MMLU, no GSM8K.

## Object and method

`inkrun --attn-q8 on` and `inkrun --q8-ab R` against the served BF16 rows, at the commit of this prereg. On CUDA with
the dense attention, the BF16 rows are read back at load, put in int8 g64 by `inkling::attn_q8::pack` (binary16, then
`embedquant::quantize_affine` at 8 bits), and read by three kernels of their own unit (`kernels/ink_attn_q8.cu`):
`ad_products_q8`, `ad_out_q8`, `ad_widen_q8`. The file does not change. Each weight is formed as the Mac reading formed
it, `fma(s, q, b)`, exactly the reader's `s * q + b` because `s * q` is exact; then one fma into the row sum. No
integer dot product: dp4a would quantize the activation, which no reading has measured.

The Mac gate holds (`llvq-cuda/tests/ink_attn_q8_matches_dense.rs`, `llvq-llm/src/inkling/attn_q8.rs`): the packer's
decoded values equal the Mac rule bit for bit; `ad_widen_q8` writes the decoded matrix bit for bit; `ad_products_q8`
and `ad_out_q8` equal, bit for bit, the dot of the decoded matrix in their stated order, and lie within
gamma_n sum|w x| of the exact dot (the largest ratio seen is 2.6e-3 of that bound); 14 mutants killed, each site
counted. The SHA-256 of the decoded values, in the order of `Inkling::round_attention_q8`, is the Mac's
`d4cb2bf2096e58abb9f2486a70a0cf835b88123fa882fd77cf344937a0dcef71` when the BF16 values are the native file's. The
Mac does not see NVRTC, the card's `cvt.f32.f16`, nor any time; this run does.

Job `ops/jobs/inkling-attn-q8.sh`, one `l4x1` (the default) and, on the operator's word, one `l40sx1`; the whole
stack (`--moe four --glue fused --attn fused+scores --head int4 --events off`), the image at the commit of this prereg:

- oracle first;
- preflight: base then `--attn-q8 on` at a 4-token prompt and 3 steps; q8 must print the digest above; the job stops
  at the first failure;
- `--q8-ab 5` at 32 tokens, full cache: both forms held, five rounds, each a new cache, the prefill and 31 steps of
  each arm, the first arm alternating; per arm the median of each round and the round range; the greedy tokens of
  round 0; then a teacher-forced pass on WikiText-2 window w0, prefill of 32 tokens and 300 positions, each arm on its
  own cache: KL of q8 from base per position (f64, on the logits the step returns), max |logit difference|, top-1
  agreement;
- the same rounds with `--p1 all` on both arms, no KL;
- base and q8 alone (BF16 dropped) at 32 tokens and at 2,000 tokens of w0, bounded cache: tokens, step, device memory
  at the end, peak at 2,000;
- base and q8 with `--kernel-times on`: the census, and the GB/s of the two int8 kernels over the bytes they read a
  token (`attention_q8_bytes_per_token`).

## Decision rule

The ratio is base's median step over q8's, round by round, in the `--q8-ab` process without phase 1; its median and
range are over the five rounds. The KL is the mean over the 300 teacher-forced positions.

- q8 is a SERVED CANDIDATE on a card if its median ratio is at least 1.08 AND its lowest round is above 1.00 AND the
  KL mean is at most 0.005 AND the preflight digest is the Mac's.
- A KL mean above 0.005 with the digest the Mac's is a fault in the kernels or in NVRTC's code, not a quality result:
  the lever is not served and the fault is looked for.
- A ratio between 1.00 and 1.08 with the round range above 1.00 is a real gain below the bar: the lever is not served
  tonight, and the operator decides whether to stack it with phase 1 (the `--p1 all` rounds inform that).
- Otherwise (ratio at or below 1.00, or a round range crossing 1.00) the lever is not served.
- Each card decides for itself; the rule is applied to the L4 first. A ratio is never carried across cards.

The tokens, the VRAM, the `--p1 all` rounds and the census are readings, not gates.

## Signed prediction (this session, before the run)

Times are *estimated* from the stage A census and the study's row rates; bytes are *computed*.

| quantity | L40S | L4 |
|---|---|---|
| int8 rows a token | 1.012 GB products, 0.361 GB out | same |
| attention row time, today | 3.84 ms | 10.5 ms |
| attention row time, q8 | 2.45 ms [2.0, 2.8] | 6.2 ms [5.3, 7.0] |
| step saved | 1.4 ms [1.0, 1.8] | 4.3 ms [3.5, 5.2] |
| step, base to q8 | 13.8 to 12.4 ms | 28.15 to 23.9 ms |
| ratio q8 over base | 1.11 [1.08, 1.15] | 1.18 [1.14, 1.22] |
| ratio with `--p1 all` on both arms | 1.12 | 1.19 |
| GB/s, `ad_products_q8` | 600 [520, 690] | 230 [200, 260] |
| GB/s, `ad_out_q8` | 520 [430, 640] | 215 [180, 250] |

- Verdict: SERVED CANDIDATE on both cards; the L40S is the closer one to the bar.
- Digest: the Mac's, on both cards.
- KL mean 0.0028 [0.0015, 0.0045]; top-1 agreement 290 to 297 of 300; max |logit difference| 0.3 to 1.5.
- Tokens: the greedy tokens of q8 differ from base's before the 32nd step on at least one of the three prompts
  (top-1 disagreement near 2 % a position).
- Memory at the end, q8 alone minus base: -0.61 GB [-0.66, -0.55]; the peak at 2,000 tokens drops by as much, and
  stays inside 16 GB (base about 8 GB today).
- Whole model: the file is unchanged (2.490 b/param as stored); the card copy of the attention loses 0.606 GB, 0.186
  b/param over the 26,070,385,152 text parameters, so 2.473 becomes 2.287 b/param in the kernel accounting
  (*computed*), under 2.8.
- Load: the conversion adds 10 to 30 s to each q8 load.

Signed: this session, 2026-12-11.

## Cost (*estimated*)

12 to 18 minutes on an `l4x1`, $0.16 to $0.24 at 0.80 $/h; 10 to 15 minutes on an `l40sx1`, $0.30 to $0.45 at 1.80
$/h. Ten loads, two of them five rounds of two arms, one with 600 teacher-forced steps. 40-minute timeout each, so
at most $0.53 on the L4 and $1.20 on the L40S.
