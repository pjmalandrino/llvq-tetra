# Prereg: the block drafter's levers, old path against prep and fused in one job (2026-12-12)

Status: timestamped on 2026-12-12 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-draft-levers.sh`, L40S first, L4 if no L40S: 14 to 18 minutes on `l40sx1`, $0.42 to
$0.54; 20 to 26 minutes on `l4x1`, $0.27 to $0.35 (*estimated*). Hard cap: the 35-minute timeout, $1.05 / $0.47.
It needs a new image, published at the commit that adds this file. The Space build itself costs nothing.
Measured code: commits 28a98ff3 and 730eeb24 (`debit/inkling-nuit-refacto-2026-12-12`) and the commit that adds this file.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-draft-levers-2026-12-12-ECARTS.md`.

## Why

The drafter takes 15.6, 13.9 and 12.8 % of auto's decode on the L40S under base (reasoning, code, chat), 16.4, 15.0
and 14.3 % under q8+five (*measured*, `docs/mesures/inkling-nuit-cuda-2026-12-12-brut/`). Its fixed-K cost fits
1.85 ms a pass plus 0.62 ms a draft on the L40S and 3.12 plus 1.49 on the L4 (*computed*). Across the two cards the
fixed part splits into about 1.18 ms that does not move with the card and 0.67 ms of bandwidth on the L40S
(*computed*). The head kernel reads 259 MB a draft in 0.405 ms on the L40S, about 74 % of peak (*measured* kernel,
*computed* bytes), and stays. What the levers attack is the rest: about 239 candle launches and 25 host copies a
block, 32 launches, 3 host copies and one read back a draft (*computed* from the code, at about 4.2 us an op).
`docs/mesures/inkling-draft-head-2026-12-12.txt` holds the decomposition.

## Object

`inkrun --draft-levers old,prep,fused` (`inkling::draft::DraftLever`), off by default. Each lever after `old` adds an
auto arm on the same drafter weights.

1. `prep`, class A by construction: the same candle ops on the same values, fewer times. The rope tables once a
   block (old: once a head group, six times) and once a commit (old: three times); the inverse frequencies uploaded
   at load; the mask rows and the recurrent head's two biases cast at load. CPU test
   `prep_drafts_what_old_drafts`: same drafts and same probability bits in f32 and f16 across seven commits, past
   the local window; eight mutants of the prep path, each applied at exactly one site, all killed.
2. `fused` (with `prep`), class A by design: the chains of candle ops between two cuBLAS products as eight NVRTC
   kernels of their own unit (`llvq-llm/kernels/ink_draft.cu`): residual add and RMS norm, the query and key norms
   and the rope, the attention softmax with its scale and casts, the recurrent head's input, bias, gates and output,
   and the pick (softcap, maximum, first argmax, sum of exponentials, read back as two floats). Every cuBLAS
   product, the sigmoid, the silu and the attention products stay candle's. Each kernel follows candle 0.9.2's
   arithmetic and reduction orders. Host replay `llvq-cuda/tests/ink_draft_matches_candle.rs`: 19 cases byte for
   byte against a transcription of candle's kernels, no output word left at the poison; 21 mutants, each applied
   exactly once, all killed.

The served decode units do not move: glue 83b2073f, phase 1 glue e7013f96, attn 52fcac0a, attn q8 bd8772a9, attn
rows cc33d1d4, the same sha256 before and after (computed on the host from their composition).

## Job

`ops/jobs/inkling-draft-levers.sh`, the inputs and pins of `ops/jobs/inkling-headline-levers.sh`:

- preflight: 16 tokens under q8+five, every arm, both gates.
- `spec-base`, then `spec-q8five` (`--attn-q8 on --p1 five`): the six held-out prompts
  (`ops/inkling/spec-prompts-heldout-2026-12-12.json`), 200 new tokens, `--spec-moe shared --spec-k auto` with rule
  5,0.8,0,0,8,0, arms plain, auto (path old), auto-prep, auto-fused. Round 0 the gates, then 3 timed rounds, the arm
  order rotated a prompt and a round, in one process.
- Round 0 also runs the lever check: a plain decode of each prompt that drafts the longest chain (7 drafts) at every
  position under each path, each path on its own context committing the same taps through its own code, and
  compares tokens and probability bits with `old`. The drafting and the commits of that check run under the kernel
  profile: the census of sections (embedding, block, f_rnn, recurrent head, head, pick, commit), each with its time
  to queue.

## Gates

1. Token identity: every drafted generation equals plain under the same switches (`gate_identical`), every arm.
2. Draft identity (class A): every chain of `prep` and of `fused` equals `old`'s, tokens and probability bits, at
   every position of the check (`draft_identical`), in both configurations.

A gate failure stops the reading of every speed of that lever; the fault is looked for first.

## Signed predictions (this agent)

- Gate 1 passes for every arm: 0.97 (the target's tokens do not depend on the drafter; the risk is a fault outside
  the drafter).
- Gate 2 for `prep`: 0.95. For `fused`: 0.75. The risks: a BF16 rope difference whose float rounding lands on a
  BF16 tie (double rounding the host replay cannot meet), or the card's `tanhf` and `expf` built differently by
  NVRTC than by candle's nvcc build.
- Census, L40S: the block's time to queue under old 0.9 to 1.4 ms, under fused 0.25 to 0.5 ms; a draft's recurrent
  head and pick together under old 0.12 to 0.2 ms to queue, under fused 0.04 to 0.08.
- Auto-fused over auto on reasoning, L40S: 1.03 to 1.07 under q8+five, 1.03 to 1.06 under base. Code and chat
  1.02 to 1.06. On the L4: 1.02 to 1.05 on reasoning.
- Auto-prep over auto: 1.00 to 1.02 everywhere.

Basis (*computed*): fused removes about 170 launches and 24 host copies a block and about 23 launches and 3 host
copies a draft, about 0.95 ms plus 0.10 ms a draft at 4.2 us an op, so about 1.4 ms of the 4.7 ms auto drafts a pass
on reasoning (28.5 ms a pass under q8+five): 1/(1 - 0.164 x 0.30) = 1.052. Prep removes about 0.29 ms a pass.

## Decision rule

- A lever is kept, as a default of `--spec` to be set by its own commit, if both gates pass for it in both
  configurations and auto with it on reasoning is at least 1.03 times auto (path old), median of the 3 timed rounds'
  ratios, same process, in the configuration served (q8+five) and not below 1.00 under base.
- If the gates hold and the ratio is under 1.03, the switch stays off and the reading is written down.
- `prep` is part of `fused`: if `fused` is kept, `prep` needs no decision of its own.
