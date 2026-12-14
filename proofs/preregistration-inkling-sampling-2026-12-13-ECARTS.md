# Deviations from preregistration-inkling-sampling-2026-12-13.md (written 2026-12-13, before any card job)

The prereg is timestamped and is not edited. After the stamp and before any job, the plain sampler's full sort was
removed (`llvq-llm/src/nucleus.rs`), because its 5 ms a row was the largest term of the prereg's own host budget. The
job `ops/jobs/inkling-sampling.sh` is written to this file. Where the two disagree, this file holds. The rule, the
quality gates, the arms, the prompts and the caps do not change.

## D1. The measured code samples without a full sort

The plain sampler now sorts only the head of the row: the weights that can still move an f32 running sum. It draws the
same token as before for the same seed, at every temperature and `top_p`, ties included
(`docs/mesures/inkling-sampler-host-2026-12-13.txt`, § Identity). On the Mac, on 34 recorded rows of the model, a
plain sampled token costs 0.485 ms of host work at T = 1.0, top_p 1.0, against 3.068 ms before, and 0.207 ms against
2.506 at T = 0.7, top_p 0.9 (*measured*, host microbench, medians of 7 rounds). A speculative pass of 4 head drafts
costs 3.8 ms against 13.3 at T = 1.0.

The speculative path uses the same pieces. Two of its definitions moved. The mass of p is the exact sum of the kept
f32 weights, rounded once to f64, and the residual max(0, p - q) is scanned in token order. Its tokens for one seed
therefore differ from the code the prereg was stamped against; its distribution does not, and the engine's
distribution tests pass unchanged. The prereg compares distributions and never seeded tokens across the two paths,
so no gate moves.

The job's image must carry this code. The job stops on an `llvq` binary built before it, read from a string the new
sampler holds.

## D2. A new reading: the sampler's cost on the card's CPU

The prereg's largest uncertainty was the host: the card's CPU is not the Mac's. The job now reads it on the card,
with no new request. The plain server already answers the six held-out prompts greedy (rounds 0 to 3) and sampled at
T = 1.0 and T = 0.7 (rounds 0 to 3), with 200 new tokens each. The reading is the plain server's milliseconds a token,
sampled minus greedy, round by round, at each temperature (median and range of rounds 1 to 3). The edit prompt is left
out, because its sampled cap differs from its greedy one. This reading is a diagnostic. It decides nothing.

The difference includes the greedy pick's argmax, which the sampled step does not pay, so it slightly understates the
sampler's cost. It also includes any difference in answer length between the two sets, which changes the KV length a
token reads. Both are small at 200 tokens.

## D3. The signed predictions, restated

The prereg's formula is unchanged: a token costs `t_greedy / loss + host`, with t_greedy = 1/72 s and the same loss
factors (0.85 at T = 1.0, 0.81 at T = 0.7). Only the host term moves. The plain row's cost falls from 5.0 to 0.49 ms
at T = 1.0, top_p 1.0, and from 1.25 to 0.21 ms at T = 0.7, top_p 0.9. These are the Mac's figures; the card's CPU
may pay up to twice as much. The head's q (1.5 ms a token) and the residual (about 1 ms a refused pass) are taken as
before, because they were not made faster. For the speculative servers the host cost is paid by the pass, so the
saving a token is scaled by the token time across each prereg range.

Signed again, before any measurement on a card:

- plain sampled: 69 tok/s at T = 1.0 (67 to 71), 71 at T = 0.7 (70 to 72), against 72 greedy. The prereg read 52
  and 65.
- the sampler's cost on the card (D2): sampled minus greedy 0.4 to 1.0 ms a token at T = 1.0, 0.2 to 0.5 at T = 0.7.
- dflash2 over plain at T = 1.0: reasoning x1.69 (x1.34 to x2.04), code x1.25 (x1.01 to x1.54), chat x1.14 (x0.93 to
  x1.34), edit x1.78 (x1.30 to x2.61).
- dflash2 over plain at T = 0.7: reasoning x1.62 (x1.25 to x1.98), code x1.20 (x0.96 to x1.47), chat x1.09 (x0.91 to
  x1.31), edit x1.79 (x1.27 to x2.53).
- head over plain at T = 1.0: reasoning x1.24 (x1.00 to x1.48), code x0.91 (x0.78 to x1.08), chat x0.94 (x0.84 to
  x1.03), edit x1.78 (x1.30 to x2.61).
- head over plain at T = 0.7: reasoning x1.27 (x1.02 to x1.53), code x0.93 (x0.80 to x1.09), chat x0.95 (x0.85 to
  x1.05), edit x1.79 (x1.27 to x2.53).
- Tokens a pass, the quality gates and the memory peaks: as the prereg signed them.
- Probability of KEEP: head 0.20, unchanged, because the plain arm gained as much as the head on code and chat.
  DFlash2 0.65, up from 0.55, because code now clears x1.10 at its point prediction.

The ratios moved less than the plain figure. The old 5 ms row was paid on both paths, so removing it speeds up the
reference arm as much as the speculative ones. The speculative arms gain more on reasoning and edit, where a pass
carries several tokens and the old per-row cost was a larger share of a token.

## D4. Cost

Each server spends less time on sampled answers: the plain server about 0.8 minute less, the speculative ones about
0.5 minute each. One L40S job, about 25 minutes, 21 to 36 (*estimated*), $0.75 at 1.80 $/h. Caps and timeout as in
the prereg: about 40 minutes ($1.20) when the servers start, timeout 50 minutes (at most $1.50).

Signed: Claude Opus 5.5, for the operator, 2026-12-13.

## D5. Every form option named; the speculative servers on the wide rows and the device pick, rule TUNED (2026-12-13)

Written after the merge of `debit/inkling-rows-2026-12-13` into the measured branch, before any card job of this
prereg. The merge brings three options of `llvq serve`: `--spec-rows wide|shared`, `--device-pick on|off` and
`--spec-rule tuned|steady`. The rows job on an L40S (6b1e7ed283f78225c4a2791c, *measured* on servers) kept the wide
rows (x1.055 to x1.090 over shared) and the device pick (x1.019 to x1.060), and dropped STEADY (reasoning x0.986
[0.985, 0.992], chat x0.992), so the served defaults are wide, on and TUNED. The prereg's arms ran on the shared rows
and TUNED, the image's defaults when it was stamped. The job now names every form option on each
server's command line, so no arm depends on the image's defaults:

- plain: `--speculative off --speculative-sampling off --attn-q8 on --attn-window full`. It takes no rows option,
  because `llvq serve` refuses them with `--speculative off`.
- head and dflash2: `--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned
  --attn-q8 on --attn-window full`. The rule is the prereg's.
- Each local file names its drafter (`"drafter": "head"` or `"dflash2"`). The plain server's file names the head,
  which it never loads.

What each option does to a sampled answer:

- Wide rows: every rows pass of the sampled loop runs on the wide kernels, as the greedy one does.
- Device pick: never active on a sampled answer, by construction (`ServedSpec::sampled`), because the sampler reads
  whole rows. It serves the greedy identity set only, with the same tokens.
- TUNED in its sampled form, as the prereg names it. `--spec-rule steady`, not served and not in this job, applies
  only its pricing to a sampled answer: the first plain step after the prompt is not priced. That choice reads the
  step's position only, never a drawn token or a verdict, so it cannot bias the distribution
  (`decode::sample::tests::steady_sampled_gives_the_plain_distribution`).

The served-form guard is new in this job. Each speculative server's load line must name `auto rule TUNED
(5,0.8,0,0,8,0,0,0), sources copy-gate+head, rows kernels wide, greedy picks on the card (sampled answers on the
host)`, after `speculative: on for greedy answers and for sampled answers (speculative sampling)`, beside the int8
attention. The plain server's log must name the int8 attention. A server that fails it sets the job's exit code. The
`inkrun` diagnostics run in the same form (`--spec-moe wide --spec-auto 5,0.8,0,0,8,0,0,0 --device-pick on`). The
bench-equals-server cross-check is unchanged: it reads the plain arm, which no form option touches. The image must
carry the three options and the eight-field rule parser (`steady_plain`), or the job stops.

The quality gates, the decision rule, the prompts, the seeds and the caps do not change.

### The signed predictions, restated for the wide rows

The rows analysis of 2026-12-13 computed about 1.9 to 2.6 ms saved on a rows pass of several rows by the wide kernels
over the shared ones (*computed*, `proofs/preregistration-inkling-rows-2026-12-13.md`, from the `--rows-ab` gaps).
The plain server runs no rows pass and does not move. A speculative token costs `t = 1000 / (r x P)` ms, with `r` the
ratio of D3 and `P` the plain sampled server (69 tok/s at T = 1.0, 71 at T = 0.7). The wide rows take `s / n` ms off
each token, with `s` the saving of a pass and `n` the tokens a pass. So the new ratio is `1000 / ((t - s / n) x P)`.
The point uses `s` = 2.25 ms, the low end `s` = 1.9 on D3's low ratio, the high end `s` = 2.6 on D3's high ratio.

For `n`: the prereg's reasoning figures at T = 1.0 (head 2.4, DFlash2 3.0). Code and chat are the replay's figures
scaled by the same factor as reasoning (head 2.4 / 3.62, DFlash2 3.0 / 4.84): head code 2.17, chat 1.47; DFlash2 code
2.71, chat 1.88. At T = 0.7, `n` times 0.81 / 0.85. The edit takes `n` from 3 to 6, 4 at the point. `n` counts every
pass, plain steps included, and only rows passes save, so the restated figures are upper bounds where plain steps
are many: chat, and the head's code.

Worked example, DFlash2 reasoning at T = 1.0: `t = 1000 / (1.69 x 69) = 8.58` ms, `s / n = 2.25 / 3.0 = 0.75` ms, so
`1000 / (7.83 x 69) = 1.85`.

Signed again, before any measurement on a card:

- dflash2 over plain at T = 1.0: reasoning x1.85 (x1.42 to x2.32), code x1.35 (x1.06 to x1.71), chat x1.26 (x0.99 to
  x1.54), edit x1.90 (x1.34 to x3.09).
- dflash2 over plain at T = 0.7: reasoning x1.78 (x1.33 to x2.27), code x1.30 (x1.01 to x1.64), chat x1.21 (x0.98 to
  x1.51), edit x1.93 (x1.31 to x3.00).
- head over plain at T = 1.0: reasoning x1.35 (x1.06 to x1.66), code x0.97 (x0.82 to x1.19), chat x1.04 (x0.91 to
  x1.18), edit x1.90 (x1.34 to x3.09).
- head over plain at T = 0.7: reasoning x1.39 (x1.09 to x1.75), code x1.00 (x0.84 to x1.21), chat x1.07 (x0.93 to
  x1.22), edit x1.93 (x1.31 to x3.00).
- Plain sampled, the sampler's cost on the card, tokens a pass, the quality gates and the memory peaks: as D3 and the
  prereg signed them. The wide kernels change time, not tokens.
- Probability of KEEP: head 0.25, up from 0.20, because code is still under x1.10 at its point. DFlash2 0.75, up from
  0.65, because code and chat now clear their thresholds at their low ends or near them.

Cost: unchanged from D4. One L40S job, about 25 minutes, 21 to 36 (*estimated*), $0.75 at 1.80 $/h; caps about 40
minutes ($1.20), timeout 50 minutes (at most $1.50).

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
