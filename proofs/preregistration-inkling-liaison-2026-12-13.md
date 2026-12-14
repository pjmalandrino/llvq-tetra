# Prereg: the glue's sums in the tree order, the plain step of Inkling 2 Mini on an L4 (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L4 job, about 36 minutes, 30 to 45 (*estimated* from the L4 clock of `inkling-headline-levers`), $0.48 at
0.80 $/h; timeout 60 minutes (at most $0.80). Job: `ops/jobs/inkling-liaison.sh`. Not launched by the session that
wrote it: the launch waits for the operator's go.
Measured code: branch `noyau/inkling-liaison-2026-12-13`, at the commit the job's image is built from. One option of
`llvq serve` and `inkrun`, off by default: `--glue-sums chain|tree` (`Levers::glue_tree`).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-liaison-2026-12-13-ECARTS.md`.

## Why

Baseline, the L4 census of 2026-12-13 in today's served form (job 6b1f1d94, int8 attention, *measured*): the plain
step reads 24.64 ms [23.90, 25.17] of wall time, the host issues it in 8.53 ms, and its 889 drained kernels sum to
26.32 ms, of which the glue's eleven kernels take 7.45 ms (28 %). K11 showed that folding launches does not
pay (x0.93). This lever keeps the 456 launches and shortens the dependent chains inside seven of them: the router and
gate-down ran one warp an output, 72 and 144 FMAs a lane in series; gate-apply one warp for 16 channels in series;
post-attn, pre, pre-a and msg about 2n+1 block sums of 1,024 threads in series. The tree kernels
(`kernels/ink_glue_tree.cu`) use blocks of 256 threads, fixed trees, and one batched reduction for the block residual.
`docs/plan-noyau-liaison-2026-12-13.md` gives the table, kernel by kernel. No bit-identical form can shorten a dependent chain, so
this lever is class B by construction; the bit-identical alternative is the three folds of K11 that gained (A4, A5,
A6, about 0.54 ms a step on the L40S), which the note recommends next if this job DROPs.

The lever is CLASS B: another order of float additions, so other logits. Proved on the host before the job
(`llvq-cuda/tests/ink_liaison_matches_twin.rs`): each tree kernel equals its CPU twin bit for bit; each rows kernel
equals the plain launches row by row, so a speculative server under the tree order keeps the tokens of the plain server
under the tree order; the served chain kernel and the tree kernel differ by under 5e-6 of the output's RMS on
realistic activations; each guarantee has a mutant that turns it red.

There is no Mac reading: Metal's glue reduces in its own order (`simd_sum`), so the Mac cannot run the CUDA tree order
without a second implementation. The quality reading is in this job.

## Arms

Four `llvq serve --local` servers, one after the other, every option named, `--glue-sums` included:

| server | options |
|---|---|
| plain-chain | `--speculative off --speculative-sampling off --attn-q8 on --attn-window full --p1 none --glue-sums chain` |
| plain-tree | the same, `--glue-sums tree` |
| spec-chain | the served speculative form: `--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full --p1 none --fused-commit off --fold-packs off --glue-sums chain` |
| spec-tree | the same, `--glue-sums tree` |

Prompts: `ops/inkling/serve-prompts-perf-2026-12-13.json`, two a kind (reasoning, code, chat, 200 new tokens) and the
TypeScript edit `edit-ts-lru` (2,400 new tokens), on `/api/chat` at temperature 0 with thinking on. Round 0, then
three timed rounds, then a second turn after each round 0 answer of the six held-out prompts: 30 greedy answers a
server, the edit's four answers beside them.

Served-form guard (`card_served_guard`): each server's options line names its order (`glue sums chain|tree`), and only
a tree server logs `glue: the sums in the tree order (--glue-sums tree, class B)`.

`inkrun`, in the served form (int8 attention, `--embed-tables`, `--moe-rows batch --attn-bias device`, bounded window
1,024):

- `--n 128 --glue-ab 3 --glue-kl w0.json --glue-kl-from 32 --glue-kl-n 300`: the plain step, the two orders alternated
  round by round on one load; then the teacher-forced pass on 300 positions of WikiText window w0, each order on its
  own cache, the KL of tree from chain per position, the top-1 agreement, and each visit whose set of 8 experts
  differs between the orders (a flip), with the chain order's margin there.
- `--n 32 --kernel-times on`, once with `--glue-sums chain`, once with `--glue-sums tree`: drained microseconds and
  launch counts by kernel name.

## Quantities

- The plain step: the `--glue-ab` ratio of tree over chain in tok/s, round by round, median and range (*measured*).
- tok/s per kind and server: `eval_count` over `eval_duration` summed over a kind's prompts in a round, median of the
  three timed rounds with the round range; tree over chain per kind, round by round, plain and speculative.
- Identity within an order: spec-chain against plain-chain, spec-tree against plain-tree, 30 of 30 each
  (`card_identity_gate`).
- Between the orders: the number of answers (greedy and edit, every round) whose text or count differs, plain-tree
  against plain-chain and spec-tree against spec-chain, and the first different character of each.
- KL mean, median, p95, max; top-1 agreement out of 300; max |logit difference|; expert flips out of 14,400 visits.
- The census of each glue kernel under each order; launches a step equal under both orders.
- Memory: the card's memory used, polled every 250 ms, the peak per server and per `inkrun` run.

## Keep rule (written before the job)

**KEEP** if all hold:

- the plain step, the `--glue-ab` median, at x1.10 or more;
- no kind of the speculative servers under x1.00 (spec-tree over spec-chain, median of rounds);
- identity 30 of 30 within each order, and every server through its guard;
- KL mean at most 0.005, and top-1 agreement at least 290 of 300.

**DROP** otherwise. A DROP leaves `--glue-sums chain` the default, as it is today; nothing is reverted, the lever stays
selectable. A KEEP does not serve it either: serving the tree order by default is the operator's decision.

A tree kernel slower than its chain kernel in the census is read as a reason to send that family back to the chain
order in a later change, whatever the rule says for the whole.

## Predictions (signed before the job)

House record, read before writing these: past kernel predictions on this path ran 1 to 2 points too high, two of the
last six were losses (the nearest relative, the p1 `bar` lever, lost 0.17 ms on this card), and two servers of one form
differ by up to 1.5 % across jobs.

- Plain step, `--glue-ab` tree over chain: x1.07, range x1.04 to x1.10 (*estimated*: 2.05 to 2.71 ms saved of 24.64
  before the house discount, `docs/plan-noyau-liaison-2026-12-13.md`). P(x1.10 or more) = 0.25. So the keep rule most
  likely DROPs on its first line. What would make it fail outright (under x1.00): the tree kernels' 256-thread blocks
  spend more on their two-barrier reductions than the chains they replace, or the gate-apply blocks (72 a gate, 32
  channels each) read the message rows less well than one warp for 16 channels did.
- Census, L4, drained us a launch, chain (6b1f1d94) -> tree: post-attn 25.3 -> 11 to 14, gate-down 23.6 -> 11 to 14,
  gate-apply 20.9 -> 11 to 13, router 15.3 -> 9 to 11, pre 21.3 -> 11 to 14, pre-a 20.1 -> 11 to 14, msg 16.5 -> 9 to
  11. top8, sel, post-mlp and gate-norm within 3 % of their chain times. Launches a step equal under both orders.
- Plain servers, tree over chain per kind: x1.03 to x1.09 each.
- Speculative servers, tree over chain per kind: x1.01 to x1.05 each (a pass also runs the rows forms of the same
  kernels); P(no kind under x1.00) = 0.65.
- Identity 30 of 30 within each order: P = 0.97 (the host proof covers the kernels; the risk is a dispatch path the host
  does not run).
- Between the orders: 0 to 8 of the 34 answers of the plain servers differ, most likely 1 to 4, each late in its text
  (past character 300). The same count on the speculative servers.
- Quality: KL mean 0.0002 to 0.002, top-1 agreement 295 to 300 of 300, expert flips 0 to 15 of 14,400 visits, most likely
  1 to 5, each at a chain margin under 3e-5 (*estimated* from the recorded margins of 28,800 Mac visits, where 29 sit
  under 1e-5). The int8 attention against BF16, a larger change, read KL 0.000780 and 297 of 300 on the L40S.
- Memory: every peak within 0.05 GiB of its chain twin (the tree unit is a few hundred KB of code, no buffer).

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
