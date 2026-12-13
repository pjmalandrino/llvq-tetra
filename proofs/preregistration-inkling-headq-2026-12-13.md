# Prereg: do the head's q and the rows' p on the card make speculative sampling of Inkling 2 Mini faster in `llvq serve`, on an L40S, with the same distribution? (2026-12-13)

Status: timestamped on 2026-12-13 before any measurement of the two levers on the model, on the Mac or on a card
(OpenTimestamps, `.ots` beside this file).
Cost: one L40S job, about 38 minutes, 32 to 44 (*estimated*), $1.14 at 1.80 $/h; timeout 50 minutes (at most
$1.50). Job: `ops/jobs/inkling-headq.sh`.
Measured code: `llvq-llm/src/decode/card.rs` and `phases.rs`, `llvq-llm/src/decode/sample.rs` (`verdict_src`),
`llvq-llm/kernels/ink_headq.cu` (sha256 `91ee1858`), `llvq-llm/src/inkling/headq_cuda.rs`, `draft.rs`
(`next_sampled_card`), `spec_cuda.rs` (`CardRows`), at the commit the job's image is built from.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-headq-2026-12-13-ECARTS.md`.

## Why

The sampling job of 2026-12-13 (`docs/mesures/inkling-sampling-2026-12-13.txt`) fitted the head's sampled pass at
15.89 ms + 4.67 ms a verified draft, against 15.22 ms + 2.99 ms greedy (*computed*, a least-squares line). Two host
costs explain the 1.68 ms a draft in order of size, and the server timed neither: the head's q over 200,058 tokens on
the host for each draft (its row of logits read back, a softmax), and p on the host for each verified row (its row
read back, the plain sampler's weights). Two levers move them to the card:

- `--sampled-head-q card`: the head's q drawn on the card by `hq_draw`, 40 bytes read back a draft. The card's q is
  integer weights `rint(exp((c - m) / T) 2^34)` of the softcapped logits, exact as integers; the draft is drawn from
  it with one value of the stream, and the acceptance test and the residual read that same q. So the answers keep the
  plain sampler's distribution. A seed gives another draft than the host's q: this lever is claimed in distribution
  only.
- `--sampled-row-p card`: each acceptance test decided from the card's sums of the drafted rows (`hq_rowstats`) when
  their rigorous bounds on the kept mass decide it, the row read on the host otherwise. A rejection and a full
  acceptance still read their one row. At `top_p < 1` every row is read on the host, by name. The tokens and the
  stream are the host path's for every seed; only the `ln p` of a draft accepted on the bounds is an estimate.

`--sampled-phases on` times the phases of every pass on the host (the drafter's forward, its q, the rows read, the
tests, the residual) and logs them a line an answer.

## A seed gives one answer (fixed before the levers are measured)

The card gate of refactor 2 (job 6b1ede42) read the plain sampled server's 358 answers equal to the sampling job's
(6b1e8e17) for the same prompt and seed, and the speculative server's 28 timed sampled answers all different. The
cause, in the code: the sampled auto rule priced its draft counts from wall-clock means, and the counts decide how
many values of the stream a pass reads. The distribution stayed exact; the seed did not. Since commit 06627ed8 the
sampled rule prices from a fixed table in plain steps (`CostTable`, Inkling 2 Mini's L40S table of 2026-12-13:
V(2..8) 1.327 to 2.424, a draft 0.139, `llvq-llm/src/decode/auto.rs`), overridable by `llvq serve --sampled-costs`;
greedy decoding keeps its measured prices. This job is the first to run it on a card, so `h0` is both the base of the
levers and the measure of the fixed table: `h0` against the sampling job's head server (107.79 tok/s on reasoning at
T 1.0) is reported, not ruled, as the table's cost. Estimated: within 1 % on the L40S, where the table is the
measured steady state; on a card whose real ratios differ by 20 %, about one draft a pass off the best count, 1 to 3
% of tok/s (*estimated*: the expected tokens a second are flat near their maximum). That is the thing to measure on
another card.

## What is compared

Five `llvq serve --local` runs on one L40S, one after the other, all with int8 attention and every form option named:

- `plain`: `--speculative off --speculative-sampling off`. The reference.
- `h0`: the served head (`--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule
  tuned`) with `--sampled-phases on`.
- `h1`: `h0` and `--sampled-head-q card`.
- `h2`: `h1` and `--sampled-row-p card`.
- `hc`: `h0` and `--sampled-head-q check --sampled-row-p check`, a short set: the card's draw replayed on the host
  from its own weights, and every test the bounds decide decided again on the host; any difference refuses the
  request by name.

DFlash2 is not run: its q stays on the host (16 candidates), and the rows lever serves it through the same
`RowSource` (`spec_cuda.rs`, `rows_logits`), tested on the host with sparse drafts only. It would add 11 minutes.

`plain`, `h0`, `h1` and `h2` answer the set of `inkling-sampling.sh` on `/api/chat` with `think: true`: the greedy
identity set (30 answers), the sampled timed set at T 1.0 / top_p 1.0 then T 0.7 / top_p 0.9 (seven prompts, round 0
then rounds 1 to 3, the same seeds), a sampled second turn and stream, the distribution set (`mtbench-084`, 5 tokens,
seeds 0 to 299), then the **repeat set**: round 1's seven sampled requests at T 1.0 again, same seeds. `plain` and `h2` also answer the **first-token set**: `mtbench-084`, one new token, T 1.0, top_p
1.0, seeds 0 to 1,999. `hc` answers the sampled timed set's round 0 at both settings and the distribution set.

Before the servers, one `inkrun` process writes the f32 logits of the prefill's last position for `mtbench-084`'s
held-out ids (`--logits-out`, `--n 1`), in the server's form: the exact distribution of the first sampled token.

## Quantities

- tok/s per kind and setting, `eval_count / eval_duration` summed over a kind's prompts in a round, median over
  rounds 1 to 3 with the round range; each lever over its base round by round (`h1 / h0`, `h2 / h1`, `h2 / h0`),
  median and range (*measured*).
- Per arm and setting, from the server log: the five phases in ms a pass and the rest of the decode (*measured*,
  host timers); tokens a pass; for `h2`, the tests decided on the card, straddled and read on the host.
- Peak memory used per server (`nvidia-smi`, every 250 ms).

## Gates (every one must pass for any lever to be kept)

1. Greedy identity: `h0`, `h1`, `h2` against `plain`, 30 of 30 answers equal (text, reasoning, `eval_count`,
   `done_reason`). The levers touch sampled answers only.
2. Distribution, two-sample chi-square at 1e-3 of the 5-token texts, 300 against 300: `h0`, `h1`, `h2` each against
   `plain` (tokens 3 to 5 come from a speculative pass).
3. Mean `ln p` of the timed sampled answers, each speculative arm minus `plain` within 3 standard errors (Welch), at
   both settings. `h2`'s `ln p` of a draft accepted on the bounds comes from the midpoint of the bounds on the kept mass,
   off by at most half their relative width: under `2^-17` when no cut is possible, at most about 0.6 % when the f32
   running share of a 200,058-token row could cut a tail (`card::bounds`).
4. First token: the 2,000 answers of `plain` and of `h2` each against the dump's exact distribution, chi-square at
   1e-3, cells of expected count 5 or more, the rest pooled. Token 1 is drawn by the plain sampler from the prefill on
   every path, so this checks the card's prefill and sampler, not a lever; it is the end-to-end control of the
   dump's mapping. Power by simulation at n = 2,000 (*computed*, 400 trials, on two stand-ins: a peaked row of top
   0.67 over 12 cells and a flat row of top 0.12 over 48): 0.24 and 0.66 against a total variation of 0.03 moved from
   the top token to the second, 0.92 and 1.00 at 0.05, 0.98 to 1.00 against a temperature off by 10 %. Size 0.000 in
   400 trials. The job recomputes the power on the dump's own distribution and prints it.
5. Check arm: zero refused requests, no `check` refusal in its log, at least 100 tests decided on the card's bounds
   and every head draft replayed.
6. A seed gives one answer: on each of `plain`, `h0`, `h1`, `h2` the repeat set equals round 1's answers (7 of 7,
   text and `eval_count`); across server starts, `h1`, `h2` and `hc` (the head's q on the card in all three, the rows
   decided as the host decides) give the same answer to every shared sampled request; `plain` gives the sampling
   job's 388 answers, digest for digest (`ops/inkling/plain-reference-2026-12-13.json`). `h2` equal to `h1` is also
   the rows lever's identity claim, answer for answer.
7. Each server's load line names its form (`card_served_guard`), and `h1`, `h2`, `hc` name their sampled levers.

## Keep rule

A lever is proposed as the served default when every gate passes and, at T 1.0, its tok/s over its base is x1.03 or
more on reasoning and x0.99 or more on every kind: `h1` over `h0` for the head's q, `h2` over `h1` for the rows' p. At
T 0.7 the rows lever runs the host path by design; its ratio there is reported, not ruled. A lever that does not pass
stays off; the operator decides.

## Predictions (signed before the job)

From the fitted 1.68 ms a draft, about 0.45 ms of q on the host a draft (Mac microbench) and about 0.36 ms of p a row
(plain server):

| quantity | prediction | range |
|---|---|---|
| `h1 / h0`, T 1.0 reasoning | x1.05 | x1.02 to x1.09 |
| `h1 / h0`, T 1.0 code / chat / edit | x1.04 / x1.04 / x1.06 | x1.00 to x1.10 |
| `h2 / h1`, T 1.0 reasoning | x1.025 | x1.00 to x1.05 |
| `h2 / h1`, T 1.0 chat | x1.01 | x0.99 to x1.03 |
| `h2 / h1`, T 0.7 (host path) | x1.00 | x0.98 to x1.02 |
| `h0` draft q, ms a pass, T 1.0 reasoning | 1.3 | 0.8 to 2.5 |
| `h0` rows read + accept, ms a pass, T 1.0 reasoning | 1.2 | 0.7 to 2.0 |
| `h2` tests decided on the card, share of drafted tests at T 1.0 | 0.95 | 0.85 to 0.995 |
| `h1` tokens a pass over `h0`, T 1.0 reasoning | 1.00 | 0.95 to 1.05 |
| peak memory, `h2` over `h0` | +0.00 GiB | -0.05 to +0.10 |
| `h0` tok/s over the sampling job's head server, T 1.0 reasoning (cross-job, reported) | x1.00 | x0.97 to x1.03 |
| gate 6, a seed gives one answer | all pass | |
| gates | all pass | |

The head-q lever is expected to pass the keep rule and the rows lever to fall short of x1.03 on reasoning.
