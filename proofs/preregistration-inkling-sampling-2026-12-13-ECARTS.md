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
