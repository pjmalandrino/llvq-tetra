# Deviations from the prereg of verify passes of up to 16 rows (2026-12-13)

The prereg [`preregistration-inkling-rows16-2026-12-13.md`](preregistration-inkling-rows16-2026-12-13.md) (sha256
`48072e9d`) is timestamped. It is not edited. This file states what the job does differently, written before the job,
not launched by the session that wrote it.

## E1. The card is an L4, not an L40S

The operator chose the card on 2026-12-13: flavor `l4x1`, 0.80 $/h, faster to get and cheaper than the `l40sx1` the
prereg names. Everything the prereg compares is two servers of one job on one card, so the comparison stands on an
L4. What does not carry over is every absolute figure: the prereg's references (arm s2 of `inkling-rows-2026-12-13`,
144.20 / 102.61 / 95.42 / 193.93 tok/s) and its pass costs (16.66 to 30.42 ms) are L40S figures. The job prints no
reference beside r8, and no ratio is divided across the two cards.

`ops/run.py bench` holds the L40S alone in its list of bench cards, so the job passes `--any-flavor`, as
`ops/jobs/inkling-copy-gate.sh` does for the same reason. The job's own check is now `STOP: not an L4`, on the name
field of `nvidia-smi` read exactly (`NVIDIA L4`), since the substring `L4` also matches an L40S.

## E2. The job is cut to fit 45 minutes

An L4's plain step is about twice an L40S's, so each arm takes about twice the time. At the prereg's size the job
would take about an hour. It is cut to:

- Servers: plain, r8 and r16. No `+cd` arm; the job refuses `CD` when it is set.
- Prompts: unchanged, two a kind (reasoning, code, chat) and the two edits (`edit-ts-lru`, `edit-py-ledger`).
- Rounds: round 0, then 2 timed rounds, not 3. A speculative server has 26 gated answers, not 32: (1 + 2) x 6
  held-out answers, 6 second turns, and the 2 edits of round 0.
- Two timed rounds give a range, not a median of three. Each figure is the midpoint of its two rounds with their
  range; each ratio is formed round by round, and its midpoint and range are read.
- `inkrun`: `--rows-ab` unchanged. `--spec` on the held-out prompts runs the auto arm only (`--spec-k auto`, not
  `1,3,5,7,auto`): it gives the cross-check and the pass log of the auto arm, from which V(rows) to 8 rows is read.
  `--spec` on the edits runs the first edit only (`--spec-per-kind 1`: `edit-py-ledger`, 2,400 new tokens).

Duration, *estimated* from the L40S plan of the prereg with each decode about twice as long: inputs 4 min, oracle 1,
plain server 8, r8 7, r16 7, rows-ab 4, spec held-out 3, spec edit 4: about 38 minutes, 32 to 45. $0.51 at 0.80 $/h.
Timeout 45 minutes, at most $0.60.

## E3. The keep rule is unchanged

r16 over r8, servers only. **KEEP** if each of the two edits reads x1.03 or more, no kind reads under x0.99, r16
passes the identity gate (now 26 of 26) and the served-form guard, and its peak is under 14.9 GiB. **DROP**
otherwise; a DROP leaves `--rows-max` at 8 by default. The ratio a kind reads is the midpoint of its two round ratios,
where the prereg reads the median of three.

## E4. The predictions, restated for the L4

Ratios are what transfers from one card to another, so the predictions are stated as ratios, each with its reasoning
on the L4. None is an L40S ratio carried over by division.

Reasoning. A pass of T rows costs a fixed part (launches, the weights every row shares) and a part a row (the experts
each row names, the attention and head of each row). On the L40S the slope was about 2.3 ms a row over a plain step
of 12.55 ms. The L4 has about a third of the L40S's memory bandwidth and of its arithmetic, but its plain step is only
about twice as long, because part of that step is launch time, which does not scale with the card. So the part a row
should grow by about 3 on the L4, the fixed part by about 2, and a pass of 16 rows saves relatively less against two
passes of 8: about 16 % of their cost on the L4 against about 20 % on the L40S (*estimated*, by that model). Which
rows a pass holds does not depend on the card: the copy width moves on the drafts kept, and the tokens are the same.

- `edit-ts-lru`, r16 over r8: x1.08, range x1.02 to x1.15. P(x1.03 or more) = 0.7.
- `edit-py-ledger`, r16 over r8: x1.07, range x1.01 to x1.14. P(x1.03 or more) = 0.65.
- reasoning, code, chat: x1.00 each, range x0.985 to x1.015. The copy gate opened on none of their passes before,
  so their passes stay at 8 rows or fewer and run the same units as r8.
- Identity 26 of 26 on both speculative servers. Peak of r16 within 0.15 GiB of r8's, under 14.9 GiB (the card has
  24 GB; the bar is the product's, not the card's).
- `--rows-ab` at context 500, drained: w16 over w8 about x1.6 (range x1.4 to x1.8), w12 over w8 about x1.3 (range
  x1.2 to x1.4); a heavier slope a row than on the L40S, by the reasoning above.
- The edit run of `inkrun`: more than a third of the copy arm's passes hold 9 to 16 rows.
- P(KEEP) = 0.5, below the prereg's 0.55: the gain should be smaller on this card, and two rounds leave a wider
  range.

What would make it fail, beyond the prereg's list: the L4's expert reads past 8 rows could cost more than three times
the L40S's a row, and one server an arm with two rounds does not separate a gain of 1.5 % from server variation.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.

## E5. The first run reads DROP

The first L4 run (bucket directory `inkling-rows16-l4x1-2026-12-13`, 2,192 s running, about $0.49) read r16 over r8,
two rounds, *measured*: `edit-ts-lru` x1.048 [1.047, 1.048], `edit-py-ledger` x1.052 [1.049, 1.056], reasoning
x0.992 [0.992, 0.993], code x0.990 [0.988, 0.992], chat x0.993 [0.988, 0.998]. Identity 26 of 26 on both servers,
peaks 9.55 and 9.61 GiB, every row of `--rows-ab` bit identical. Both edits pass x1.03, but code reads under x0.99,
so by the letter of the keep rule the verdict is **DROP**. It stands for that run. `--rows-max` stays at 8 by
default either way.

The last diagnostic, `inkrun --spec` on the edit, ran out of its 6-minute cap (exit 124), and the job then hit its
timeout after the servers and the summary were written. Its round 0 is in the raw log: 116 of 243 passes of the copy
arm held 16 rows.

## E6. What was looked for, and what was changed

The three kinds read lower under r16 by 0.2 to 1.5 % on 21 of their 24 answers (rounds 0 to 2 and the second
turns), and their passes never held more than 8 rows: `inkrun` under r16 copied none of their passes and verified 2 to 6 rows a pass. So the
question was what a pass of 8 rows or fewer does differently when the bound is 16.

Read in the code, at every site:

- The units. The attention rows (BF16, int8, folded), the finish's log scales, the glue rows and the int4 head each
  picked their unit from the pass's own row count, never from the bound: 1 to 8 rows ran the 8-row units under
  either bound.
- The buffers. None is sized by the bound. The expert slot limit (128) is a constant of the build, the same on both
  servers.
- The rule. The prior of 1 to 8 rows is the same values under both bounds. The copy width starts at 7 under both,
  and only a copy that proposes 7 drafts and keeps them all widens it. With no such copy, the rule decides every
  pass from the same inputs.

No site was found where a pass of 8 rows or fewer runs other work under `--rows-max 16`. What was changed makes that
a checked property instead of a property of five separate `if`s:

- One function, `fused::rows_unit(t)`, picks the unit for every site. It takes the row count and no bound.
- `fused::tests::rows_unit_is_the_eight_row_unit_to_eight_rows` checks it for 1 to 16 rows.
- `fused::tests::every_rows_unit_site_reads_rows_unit` checks on the sources that each site calls it and none
  compares the rows with a bound of its own. A one-site mutant (one site written back as `t <= ROWS_MAX`) turns it
  red. The CUDA half cannot run on the Mac, so this is a check on the sources, not a run of the kernels.
- `decode::auto::tests::a_sixteen_row_target_decides_eight_row_passes_as_an_eight_row_one` runs the rule on a
  target of 16 rows and on one of 8, on every case and source. It requires the same passes, rows and commits up to
  and including the first copy that keeps its full 7 drafts, and over the whole answer with the head alone or with
  no such copy.
- Three mutants are each seen by its test: the glue site written back as `t <= ROWS_MAX`,
  `rows_unit` cut at `t < 8`, and a copy width that starts at 15 under the 16-row bound.

The candidate left is the order of the servers. r8 ran second and r16 third, both after the plain server, on a card
whose power cap is 72 W. The loss is uniform over prompts and rounds, round 0 included, which is what a slower card
gives and not what a rare 16-row pass gives.

## E7. The second run

Same script, same arms, same rules, same prompts, same keep rule, same predictions as E4. What differs:

- The servers run plain, r16, then r8. If r16 still reads under r8 by about 1 % on the three kinds, the cost is the
  bound's and the order is cleared; if the sign turns, the first run's loss was the order.
- `--rows-ab` runs at 1, 2, 4 and 8 rows only, once under `--rows-max 16` and once under `--rows-max 8`, with
  `--kernel-times on`: the 8-row pass and its kernels under the two bounds, side by side. The 12- and 16-row passes
  were read by the first run (127.37 and 163.77 ms against 89.78 ms at 8 rows, all bit identical) and are not
  repeated.
- `inkrun --spec` on the edit decodes 1,200 new tokens instead of 2,400, under a cap of 8 minutes instead of 6.
- The output directory is new (`RETRY=2`).

Estimated 36 minutes, 32 to 42, $0.48 at 0.80 $/h, scheduling aside; timeout 45 minutes, at most $0.60. Not
launched.

Signed: Claude Opus 5.5, for the operator, 2026-12-14.
