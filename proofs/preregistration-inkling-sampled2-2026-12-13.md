# Prereg: does drawing each sampled pass on the card, no row read back, make speculative sampling of Inkling 2 Mini faster in `llvq serve` on an L4, with the same distribution? (2026-12-13)

Status: timestamped on 2026-12-14 before any measurement of the draws lever on the model, on the Mac or on a card
(OpenTimestamps, `.ots` beside this file).
Cost: one L4 job (`l4x1`, 0.80 $/h), about 45 minutes, 38 to 55 (*estimated*), $0.60; timeout 60 minutes (at most
$0.80). Job: `ops/jobs/inkling-sampled2.sh`.
Measured code: `llvq-llm/src/decode/sample.rs` (`verdict_card`, `draw_on_card`), `llvq-llm/src/decode/card.rs` (the
draws on the card), `llvq-llm/kernels/ink_sampdraw.cu` (sha256 `cdd8d390`), `llvq-llm/src/inkling/headq_cuda.rs`
(`card_pstats`, `card_sample_draw`), `spec_cuda.rs` (`CardRows`), `draft.rs` (`next_sampled_card`), at commit
`86841d1e` or the commit the job's image is built from, whichever is later on this branch.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-sampled2-2026-12-13-ECARTS.md`.

## Why

Job 6b1f0229 (`docs/mesures/inkling-headq-2026-12-13.txt`, L40S) timed the phases of a sampled pass on the host. The
"rows read" phase is the largest, 5.19 ms a pass on reasoning at T 1.0 under the served head, 2.7 to 12 ms over the
kinds. Its journal reads it as mostly the wait for the target's rows pass on the device, not the transfer: the rows' p
lever reads 0.81 to 2.38 fewer rows a pass and the timer does not fall; a 0.8 MB row over PCIe is 0.03 to 0.16 ms. What
the host still does a pass under the head's q on the card (h1, reasoning, T 1.0): the acceptance tests with the
plain sampler's p of each verified row, 0.95 ms; the residual or final draw, 0.37 ms; the read of 2.8 rows.

`--sampled-draw card` moves all of it to the card. A pass's rows stay on the device. The target's `p` of a row is the
card's integer weights `P_y = rint(exp((l_y - max l) / T) 2^34)` (no nucleus), `p(y) = P_y / SP` exactly:

- one launch (`sd_pstats`) gives, for every row of the pass, `SP` and `P_x` of the token drafted after it, 32 bytes a
  row back;
- each acceptance test `u < min(1, p(x) / q(x))` runs on the host from two integers, the uniform from the request's
  stream in the host path's order, `q(x)` the draft's own (the head's card q, `W_x / SQ`; a copy's point mass, 1);
- at the first rejection one launch (`sd_draw`) draws from `max(0, p - q)` normalised, the draft's weights recomputed
  on the card from the head's projection as `hq_draw` computes them (their total checked against the draft's), the
  residual's weights `rint((P_y / SP - q_y) 2^52)`, the token the first whose running sum in token order exceeds
  `floor(u53 ΣR / 2^53)`, one value of the stream; after a full acceptance the same draw from `p` alone. 48 bytes back.
- `ln p` of each emitted token is `ln(P / SP)` of the card's own `p`.

A pass at `top_p < 1` (the nucleus is a sorted f32 running sum the card does not compute), or one holding a draft whose
`q` is on the host, runs the host path by name and is counted (`draw_host`).

What is exact. The method is lossless for the `p` it judges with, so the emitted tokens follow the card's `p`: the
softmax at `T`, each weight rounded to `2^-34` of the largest, `expf` within CUDA's documented 2 ulp. The plain
sampler's `p` is the same softmax in f32. The tokens are not the host path's for a seed (the final draw scans in token
order, the plain sampler's in descending weight), so the claim is the distribution, and one answer a seed on a given
card and build. Host twins of both kernels drive the engine's exact-enumeration chi-square tests, a pass-level
chi-square, an enumeration of the residual draw in token order, the seed-for-seed agreement of `card` and `check`, and
nine mutants, each caught by name (the commit that adds this prereg lists them).

The head's q on the card (`h1`) passed its keep rule on the L40S (x1.107 on reasoning, E2 of the headq prereg). This
job also measures it on an L4, the card the product targets below the L40S.

## What is compared

Five `llvq serve --local` runs on one L4, one after the other, int8 attention, every form option named:

- `plain`: `--speculative off --speculative-sampling off`. The reference.
- `h0`: the served head (`--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule
  tuned`) with `--sampled-phases on`; the fixed cost table of the sampled rule (the target's, unchanged).
- `h1`: `h0` and `--sampled-head-q card`.
- `h3`: `h1` and `--sampled-draw card`.
- `h3c`: `h1` and `--sampled-draw check`, a short set: every statistic and draw replayed on the host from the card's
  integers; any difference refuses the request by name.

`plain`, `h0`, `h1`, `h3` answer, on `/api/chat` with `think: true`, the prompts and seeds of `inkling-headq.sh`, with
shorter answers so that four servers fit on an L4: the greedy identity set (24 answers and 6 second turns, 64 tokens
each), the sampled timed set at T 1.0 / top_p 1.0 then T 0.7 / top_p 0.9 (seven prompts, round 0 then rounds 1 to 3,
the same seeds, 128 tokens each), a sampled second turn and stream, then the repeat set (round 1's seven sampled
requests at T 1.0 again, same seeds). The 300-seed distribution set is not run: the two gates below replace it. `plain`
and `h3` also answer the two distribution sets on `mtbench-084` at T 1.0 / top_p 1.0: the position-3 set (seeds
20,000 to 20,999, 3 tokens each) and the position-5 set (seeds 30,000 to 30,999, 5 tokens each). `h3c` answers the
sampled timed set's round 0 at both settings.

Before the servers, one `inkrun` process decodes `mtbench-084`'s held-out ids greedily for 6 tokens in the server's
form and writes the f32 logits of each position (`--n 6 --logits-out`): row `j` is the exact distribution of token
`j + 1` after the prompt and the greedy tokens before it.

## Quantities

- tok/s per kind and setting, `eval_count / eval_duration` summed over a kind's prompts in a round, median over
  rounds 1 to 3 with the round range; each lever over its base round by round (`h1 / h0`, `h3 / h1`, `h3 / h0`),
  median and range (*measured*).
- Per arm and setting, from the server log: the five phases in ms a pass and the rest (*measured*, host timers);
  tokens a pass; for `h3`, the passes drawn on the card and those sent to the host by name.
- Peak memory used per server (`nvidia-smi`, every 250 ms).

## Gates (every one must pass for a lever to be kept)

1. Greedy identity: `h0`, `h1`, `h3` against `plain`, 30 of 30 answers equal (text, reasoning, `eval_count`,
   `done_reason`).
2. A seed gives one answer: on each of `plain`, `h0`, `h1`, `h3` the repeat set equals round 1's answers (7 of 7,
   text and `eval_count`); across server starts, `h3` and `h3c` give the same answer to every shared sampled request;
   at T 0.7 / top_p 0.9, where every pass of `h3` runs the host path by name, `h3` gives `h1`'s answers, request for
   request. The L40S jobs' answers are not compared: other lengths, another card.
3. The first text token (the repaired first-token gate of E2 of the headq prereg): the 1,000 answers of the position-3
   set of `plain` and of `h3`, each against the dump's exact distribution. Both sides keyed by the server's rendering
   (a special token renders as nothing, whitespace removed); expected `P(t1) P(t2 | t1) P(k)` for each key `k` of row
   2, `t1`, `t2` the greedy tokens (the role marker and the reasoning opener, each near probability 1), the rest pooled;
   chi-square at 1e-3, cells of expected count 5 or more. Under `plain` this is the plain sampler and the mapping's
   control; under `h3`, token 3 comes out of the first speculative pass. Power by simulation (*computed*,
   `ops/inkling/sampled2-power.py`, 400 trials, on the stand-in row read from job 6b1f0229's plain answers, top 0.99):
   0.53 against a total variation of 0.01 moved from the top token to the second, 1.00 at 0.03, 0.09 against a
   temperature x1.1, 0.00 at x0.9 (a sharper row moves almost no mass); size 0.003. The job recomputes it on the dump.
4. Beyond the first token: the position-5 set of `plain` and of `h3`, the answers whose text starts with the greedy
   tokens 3 and 4 (`The user` in job 6b1f0229, 99 % of answers), their fifth token against row 4 of the dump, keyed
   and pooled as in gate 3. Under `h3` tokens 3 to 5 come out of speculative passes: drafts accepted, residuals and
   final draws on the card. Power on the stand-in (`wants` 0.946, `asks` 0.047, 970 answers): 0.06 at a total
   variation of 0.01, 0.72 at 0.03, 0.22 against a temperature x1.1, 0.03 at x0.9; size 0.000.
5. Check arm: zero refused requests, no `sampled draw check` line in its log, at least 100 passes drawn on the card.
6. `h3` draws on the card: at T 1.0, at least 90 % of `h3`'s passes are drawn on the card (a pass with a host-q draft
   is the other case); at T 0.7 / top_p 0.9, none.
7. Mean `ln p` of the timed sampled answers, each speculative arm minus `plain` within 3 standard errors (Welch), at
   both settings (`h3`'s from the card's `p`).
8. Each server's load line names its form (`card_served_guard`), and `h1`, `h3`, `h3c` name their sampled levers.

## Keep rule

A lever is proposed as the served default when every gate passes and, at T 1.0, its tok/s over its base is x1.03 or
more on reasoning and x0.99 or more on every kind: `h1` over `h0` for the head's q, `h3` over `h1` for the draws. At
T 0.7 the draws lever runs the host path by design; its ratio there is reported, not ruled. A lever that does not pass
stays off; the operator decides.

## Predictions (signed before the job)

The house record: predictions run 1 to 2 points high on average; servers of one form differ by up to 1.5 % across
jobs. The figures below take a point off what the phase timings give.

From the L40S phases scaled to an L4 pass about twice as long (*estimated*): `h3` removes about 1.3 ms of host work a
pass on reasoning (the tests' p 0.95 ms, the residual 0.37 ms, the rows' transfer 0.1 to 0.4 ms) and adds two short
launches (0.1 to 0.3 ms). Removing a 5 ms readback from a 27 ms pass would be about x1.2, but the journal of job
6b1f0229 shows the 5 ms is mostly the device's own work, which the lever does not remove. What would make it fail:
the host work being smaller on the L4 host than on the L40S's, `sd_draw` (one block over 200,058 tokens with f64
divisions, a slow path on this card) costing more than 0.5 ms, or the rows pass already hiding the host work.

| quantity | prediction | range |
|---|---|---|
| `h3 / h1`, T 1.0 reasoning | x1.03 | x1.00 to x1.07 |
| `h3 / h1`, T 1.0 code / chat / edit | x1.02 / x1.02 / x1.04 | x0.99 to x1.07 |
| `h3 / h1`, T 0.7 (host path by name) | x1.00 | x0.98 to x1.02 |
| `h1 / h0`, T 1.0 reasoning | x1.05 | x1.02 to x1.09 |
| `h1 / h0`, T 1.0 code / chat / edit | x1.04 / x1.03 / x1.04 | x1.00 to x1.08 |
| `h0 / plain`, T 1.0 reasoning | x1.25 | x1.10 to x1.40 |
| `h3` accept + residual, ms a pass, T 1.0 reasoning | 0.3 | 0.1 to 0.8 |
| `h3` rows read, ms a pass, T 1.0 reasoning, against `h1`'s | -0.3 ms | -1.5 to +0.5 |
| `h3` passes drawn on the card, T 1.0 | 0.99 of passes | 0.95 to 1.00 |
| `h1` and `h0` the same answers, sampled requests | 98 % | 90 to 100 % |
| peak memory, `h3` over `h1` | +0.00 GiB | -0.05 to +0.10 |
| gates | all pass | |

The head's q is expected to pass its keep rule on the L4; the draws lever to sit at the threshold, x1.03 on
reasoning, and to be kept only if the L4's host work is at least the L40S's.
