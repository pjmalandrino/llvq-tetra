# Prereg: does speculative sampling make sampled answers of Inkling 2 Mini faster in `llvq serve`, on an L40S, with the same distribution? (2026-12-13)

Status: timestamped on 2026-12-13 before any measurement of the method on the model, on the Mac or on a card
(OpenTimestamps, `.ots` beside this file).
Cost: one L40S job, about 27 minutes, 22 to 38 (*estimated*), $0.81 at 1.80 $/h; at most 40 minutes ($1.20) by its
caps, timeout 50 minutes (at most $1.50). Job: `ops/jobs/inkling-sampling.sh`.
Measured code: `llvq-llm/src/decode/sample.rs` (the method), `llvq-llm/src/inkling/spec_cuda.rs`
(`decode_served_spec_sampled`), `llvq-runtime/src/inkling.rs` (the server's sampled branch), at the commit the job's
image is built from.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-sampling-2026-12-13-ECARTS.md`.

## Why

Above temperature zero the server decodes one token a step: the speculative loop serves greedy answers only. The
replay of 2026-12-13 (`docs/mesures/inkling-spec-sampling-replay-2026-12-13.txt`) read, teacher-forced on greedy text,
4.84 / 4.37 / 3.03 tokens a pass for DFlash2 and 3.62 / 3.27 / 2.22 for the head at T = 1.0 and 7 drafts on
reasoning / code / chat (*measured*, optimistic by construction). Lossless speculative sampling is now in the engine:
drafts drawn from the drafter's q, kept with probability min(1, p/q), the first refusal replaced by a draw from
max(0, p - q), a full block followed by a draw from p, p the plain sampler's own weights. Its host tests show the
distribution of the plain sampler by chi-square at 1e-6 on toy targets. This job measures its speed in the server,
and checks its distribution on the model.

## What is compared

Three `llvq serve --local` runs on one L40S, one after the other, all with int8 attention (`--attn-q8 on`, the
served default):

- `plain`: `--speculative off`. A sampled answer is one step a token (the reference).
- `head`: `--speculative on`, the local file without a `drafter` field. Sampled answers by speculative sampling with
  the head (`--speculative-sampling` on, the default).
- `dflash2`: `--speculative on`, the local file naming `"drafter": "dflash2"`. The same with DFlash2.

The draft count is the served rule TUNED (5,0.8,0,0,8,0) in its sampled form: the count of the head's drafts decided
draft by draft on the calibrated confidence read before each draw; copies of the context behind the copy gate, as
point masses.

Each server answers, on `/api/chat` with `think: true`:

1. **Greedy identity set** (T = 0): the six held-out prompts of `ops/inkling/serve-prompts-perf-2026-12-13.json`
   (200 new tokens), round 0 then rounds 1 to 3, and a second turn after each prompt's round 0 answer: 30 answers.
2. **Sampled timed set**, at T = 1.0 with top_p 1.0 (the model's own `generation_config.json`, the drafter card's
   defaults), then at T = 0.7 with top_p 0.9 (the server's default nucleus): the seven prompts of the same file,
   the edit prompt capped at 600 new tokens (2,400 in the greedy jobs; the cap keeps the plain server's sampled edit
   under a minute a round), round 0 then rounds 1 to 3, the seed of a request `1000 x temperature-index + 100 x round +
   prompt index`, so every round has its own seeds. Then one sampled second turn and one streamed sampled answer at
   T = 1.0.
3. **Distribution set**: one chat prompt (`mtbench-084`), 5 new tokens, T = 1.0, top_p 1.0, seeds 0 to 299: 300
   requests. Token 1 is drawn by the plain sampler on both paths and token 2 by the engine's first plain step; tokens
   3 to 5 come from a speculative pass.

Diagnostics: one `inkrun` process in the server's form (`--embed-tables`, `--moe-rows batch`, `--attn-bias device`,
`--attn-q8 on`), both drafters, arms plain, `auto`, `auto-copy-gate+head` and their DFlash2 twins, one held-out prompt
a kind, one timed round: greedy tokens a pass. Its plain greedy answers are checked against the plain server's
(the cross-check gate); without one prompt in agreement, no `inkrun` figure is read.

## Quantities

- tok/s per kind and temperature, `eval_count / eval_duration` summed over a kind's prompts in a round, median over
  rounds 1 to 3 with the round range (*measured*).
- **Primary: the ratio of a speculative server over the plain server, same temperature, kind and round**, median and
  range of the 3 rounds.
- Tokens a pass and drafts accepted a pass, per server, kind and temperature, from the server's log line of each
  speculative answer (`speculative sampling: N tokens in P passes ...`): `(N - 1) / P` over every pass, plain steps
  and copied passes included.
- Memory: the card's memory used, polled by `nvidia-smi` every 250 ms over each server.

## Quality gates

- **Greedy identity**: each speculative server's 30 greedy answers equal the plain server's (text, reasoning,
  `eval_count`, `done_reason`), 30 of 30. The greedy path is untouched by this work; a miss is a regression.
- **Distribution**: for each speculative server, a two-sample chi-square test of homogeneity between its 300 answers
  of the distribution set and the plain server's, a cell being the answer's text (reasoning and content: a function of
  the five tokens, so equal token distributions give equal text distributions). Cells whose pooled count is under 10
  are merged into one; the test needs at least 2 cells. Passes at a false-alarm rate of 1e-3 a test (two tests, 2e-3
  for the family).
- **Mean log-probability**: the server logs, per sampled answer, the mean `ln p` of its tokens after the first under
  the distribution they were drawn from (`plain sampling: ... mean ln p` on the plain path, `speculative sampling:
  ... mean ln p` on the other, the stop token left out on both). Per temperature, over the 28 answers of the timed set
  (7 prompts, 4 rounds), the speculative server's mean of the per-answer means minus the plain server's lies within
  3 standard errors (Welch's, from the two sets' spreads). Four tests (two servers, two temperatures), about 1 % for
  the family under a normal approximation.
- The first token's distribution against a logits dump is not tested: the first token is drawn by the plain sampler on
  both paths, so that test would be true by construction, and the server writes no logits. The distribution set reads
  tokens the speculative path draws instead.

A failed quality gate stops the reading of that server's speed: the method is then wrong somewhere, and the default
turns off until it is found.

## Decision rule (written before any measurement)

Per drafter (`head`, `dflash2`), both temperatures:

- **KEEP** speculative sampling on by default for that drafter if every quality gate passes, and the ratio over the
  plain server is at least x1.10 on reasoning and code and at least x0.95 on chat and edit, at both temperatures.
- **OFF** otherwise: `--speculative-sampling` defaults to off for that drafter, the code stays, and the report names
  the kinds and temperatures that missed.
- The served drafter is the one the local file names; the head by default. A KEEP for DFlash2 does not change that
  default. The operator decides it.

## Predictions (signed before any measurement)

The basis: the measured greedy servers of `docs/mesures/inkling-perf-2026-12-13.txt` (head: reasoning 124.5, code
86.5, chat 79.0, edit 176.9; plain 71.8, 72.0, 71.9, 67.0 tok/s) and the replay's ratio DFlash2 over head (about x1.25
greedy, the DFlash2 card prereg's), slowed by:

- the literature's sampled-text loss, about 15 % of the tokens a pass at T = 1 (0.84 of greedy at T = 1 in DFlash's
  paper), taken as 0.85 at T = 1.0 and 0.81 at T = 0.7 with top_p 0.9 (the nucleus truncates p only, so a draft outside
  it is refused);
- the host's arithmetic, *measured* on the Mac by `decode::sample::tests::host_cost_of_the_method` on a 200,058-token
  row: the plain sampler's weights of one row cost 5.0 ms at top_p 1.0 (its full sort) and 1.25 ms at top_p 0.9, on
  both paths, a token; the head's q of one draft 0.5 to 0.7 ms (about 1.5 ms a token); DFlash2's q of 16 candidates
  nothing; a residual about 1 ms a refused pass. The plain sampled server pays the first cost too.

So, *estimated* on the L40S, a token costing `t_greedy / loss + host`:

- plain sampled: 52 tok/s at T = 1.0, 65 at T = 0.7 (against 72 greedy).
- dflash2 over plain at T = 1.0: reasoning x1.45 (x1.15 to x1.75), code x1.18 (x0.95 to x1.45), chat x1.10 (x0.90 to
  x1.30), edit x1.50 (x1.10 to x2.20).
- dflash2 over plain at T = 0.7: reasoning x1.55 (x1.20 to x1.90), code x1.18 (x0.95 to x1.45), chat x1.08 (x0.90 to
  x1.30), edit x1.70 (x1.20 to x2.40).
- head over plain at T = 1.0: reasoning x1.17 (x0.95 to x1.40), code x0.93 (x0.80 to x1.10), chat x0.95 (x0.85 to
  x1.05; the ledger idles the head where it does not pay), edit x1.50 (x1.10 to x2.20).
- head over plain at T = 0.7: reasoning x1.25 (x1.00 to x1.50), code x0.93 (x0.80 to x1.10), chat x0.95 (x0.85 to
  x1.05), edit x1.70 (x1.20 to x2.40).
- Tokens a pass, every pass counted, at T = 1.0: DFlash2 reasoning 3.0 (2.2 to 4.0), head reasoning 2.4 (1.8 to 3.2).
  Below the replay's by the sampled-text loss and by the plain steps of the rule.
- The quality gates pass: 30 of 30 on both servers, both distribution tests, the four log-probability tests.
- The memory peak of each speculative server within 0.10 GiB of its greedy peak (the method's arrays live on the host),
  under 14.9 GiB.
- Probability of KEEP: head 0.20 (code and chat are expected short), DFlash2 0.55.

The largest uncertainty is the host: the card's CPU is not the Mac's, and 5 ms a row at top_p 1.0 is a quarter of a
plain sampled step. A sort-free nucleus at top_p 1.0 would change the plain sampler's tokens for a seed (not their
distribution) and is not part of this job.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
