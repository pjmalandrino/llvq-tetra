# Prereg: each routed expert decoded once for the slots naming it, on an L4 (2026-12-14)

Status: timestamped on 2026-12-14 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L4 job, about 34 minutes, 28 to 45 (*estimated* from the L4 plain step of job `6b1f1d9483f78225c4a36194`
and the clock of `inkling-pass-2026-12-13`), $0.45 at 0.80 $/h; timeout 60 minutes (at most $0.80). Job:
`ops/jobs/inkling-experts.sh`. Not launched by the session that wrote it: the launch waits for the operator's go.
Measured code: branch `noyau/inkling-experts-2026-12-14`, at the commit the job's image is built from. One option of
`llvq serve` and `inkrun`, off by default: `--experts-lead on|off` (`Levers::experts_lead`).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-experts-2026-12-14-ECARTS.md`.

## Why

On the L4 the routed experts take 8.6 ms of a 24.64 ms plain step, and they are the largest family of a verify pass
(`docs/plan-noyau-experts-2026-12-14.md`, census of job `6b1f1d9483f78225c4a36194`). The note finds two bounds. The
plain step still runs `moe_tetra_gu` and `moe_tetra_down` (75.0 and 55.1 µs a launch, drained), while the rows passes
run the wide kernels, which read 62.5 and 42.9 µs at one row on the same card. In a pass of T rows each slot costs
about the same whatever T (7.8 µs at one row, 6.8 at eight): the decode of the lattice codes, not DRAM, bounds the
pass. Consecutive rows share experts: 19.81 distinct of 32 slots at four rows, 29.98 of 64 at eight (*computed*,
WikiText routing of 600 tokens).

`--experts-lead on` does two things, both class A (the bits of today's kernels on every input):

- the plain step's gate/up and down through the wide kernels (`moe_slots_wide`, then `moe_union_combine`);
- a wide rows pass of two to eight rows through the lead kernels (`kernels/moe_lead.cu`, unit `moe lead`, pin
  `38ceca89`): the first slot naming an expert decodes each block once for up to G of its slots (G = 2 at two rows,
  4 above), found by one ballot in the kernel, with no table and no extra launch. A one-row pass stays on the wide
  kernels.

Proved on the host before the job: `llvq-cuda/tests/ink_rows_matches_served.rs`, command `L`, compares both forms with
the served one-row kernels run a row at a time, byte for byte, at 1 to 8 rows, with routings where every row shares,
none does, and one expert is named in every row, above 32 slots, and on the model's shapes; 8 one-site mutants, each
seen.

## Arms

Four `llvq serve --local` servers on one L4, one after the other, every option named, `--experts-lead` included:

| arm | options | role |
|---|---|---|
| p0 | `--speculative off --speculative-sampling off --attn-q8 on --attn-window full --experts-lead off` | today's plain server |
| p1 | the same, `--experts-lead on` | the lever, plain |
| s0 | `--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full --experts-lead off` | the served speculative form |
| s1 | the same, `--experts-lead on` | the lever, speculative |

Prompts: `ops/inkling/serve-prompts-perf-2026-12-13.json`, two a kind (reasoning, code, chat, 200 new tokens) and the
TypeScript edit `edit-ts-lru` capped at 600 new tokens, on `/api/chat` at temperature 0 with thinking on. Round 0, then
two timed rounds, and a second turn after each round 0 answer of the six held-out prompts: 24 greedy answers a server,
the edit's three answers beside them. Two timed rounds give a range, not a median: each figure below is the mean of
the two rounds with both rounds shown.

Guards: each load line against its flags (`card_served_guard`); the line `experts: lead (--experts-lead on)` present on
p1 and s1, absent on p0 and s0. A server whose lines are not its arm's is no arm.

## Quantities (servers, the headline)

- tok/s per kind and arm: `eval_count` over `eval_duration` summed over a kind's prompts in a round, for each timed
  round (*measured*).
- The plain step: p1 over p0, the three greedy kinds pooled (tokens over seconds), formed round by round; the two
  ratios and their mean.
- Each kind's ratio, p1 over p0 and s1 over s0, formed round by round.
- Memory: the card's memory used, polled every 250 ms over each server; the peak per server.

## Diagnostics (`inkrun` in the served form)

Each run: int8 attention, served embedding (`--embed-tables`), `--moe-rows batch --attn-bias device`, and
`--experts-lead off` or `on`.

- 64 greedy steps on `tokens.json` with `--logits-out`: the sha256 of the two forms' logits must be equal.
- `--rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500 --reps 3 --kernel-times on`: the time of a pass by row
  count (each round's median, the two processes paired round by round), the kernel census by launch name, and the
  lead unit's register and local-memory counts from its load line.

## Identity gate

p1 against p0, s0 against p0, s1 against p1: every greedy answer equal (text, reasoning, `eval_count`,
`done_reason`), 24 of 24 each, and the three edit answers equal. The two forms' `inkrun` logits: the same sha256.

## Keep rule (written before the job)

Class A lever:

- **KEEP** if the plain step (p1 over p0) reads x1.03 or more in both rounds, OR the 4-row pass (`inkrun --rows-ab`,
  w4 off over on) reads x1.08 or more in every round; AND no kind of p1 over p0 nor of s1 over s0 is under x0.99 in
  the mean of its two rounds; AND the three identity gates pass with every guard, and the two logits digests are equal.
  Then it may be served by default, in its own commit, reversible by `--experts-lead off`.
- **DROP** otherwise. A DROP leaves the option off by default, as it is today; nothing is reverted.

## Predictions (signed before the job)

House record, read before writing these: kernel predictions ran 1 to 2 points too high, two of the last eight were
losses, and two servers of one form differ by up to 1.5 % across jobs. Within one job the drift is smaller, but a
true gain under 1.5 % can still read either way.

Plain step, p1 over p0: 1.06 ms saved of 24.64 ms (*computed* from the census), x1.045; after the house discount x1.03,
range x1.01 to x1.05. By kind: reasoning, code, chat each x1.03 (x1.01 to x1.05); edit x1.02 (x1.00 to x1.04), its
longer context spends more of a step in the attention.

Rows passes, `inkrun --rows-ab`, off over on, a pass: w1 x1.00 (x0.99 to x1.01; the same kernels in both forms);
w2 x1.02 (x0.99 to x1.04); w4 x1.06 (x1.02 to x1.09); w8 x1.09 (x1.04 to x1.13). The one-row step `dseq` of the same
runs x1.04 (x1.01 to x1.05).

Speculative, s1 over s0: both halves pay, the passes and the plain steps between them. Reasoning x1.04, code x1.04,
chat x1.03, edit x1.04, each x1.00 to x1.08.

P(KEEP) = 0.50.

What would make it fail:

- Registers. The shared form of 2026-12-12 lost to the wide kernels by x1.6 at one row on its eight accumulators a
  weight row. The lead kernels carry 2 G accumulators and the slot list; if NVRTC spills or occupancy halves, the
  4-row pass reads at or under today's. The load line prints the counts.
- Imbalance. A leader warp does G slots' products and the others return: the warps that lead the most-shared experts
  set the kernel's tail. At eight rows the most-shared expert is named by about 6.6 slots, two groups in one warp.
- The decode share s. The rows estimate rests on s between 0.3 and 0.6 of a slot's time. Under 0.3 the 4-row pass
  gains under x1.04, and the rule reads DROP unless the plain step passes.
- The plain form adds one launch a visit (the combine, about 2.5 µs in flow, 0.12 ms a step) and drops the
  activation's staging in shared memory; on a step bound by latency the 1.06 ms can shrink to 0.6.

Census (`--rows-ab`, launch names): under `--experts-lead on`, `moe_lead_wide2_gu` and `moe_lead_wide2_down` at two
rows, `moe_lead_wide4_gu` and `moe_lead_wide4_down` at four and eight, in place of `moe_slots_wide_gu` and
`moe_slots_wide_down`; one row keeps `moe_slots_wide_*`; `dseq` runs `moe_slots_wide_*` and `moe_union_combine` in place
of today's one-row kernels. Predicted, lead over wide a launch: x0.85 to x1.00 at two rows, x0.65 to x0.90 at four,
x0.50 to x0.80 at eight. Registers of `moe_lead_wide4` within 16 of `moe_slots_wide`'s, no local bytes. A census
that disagrees on the names means the lever did not run, whatever the clock says.

Identity 24 of 24 on every pair, the edits equal, equal logits digests. Peaks within 0.05 GiB of the arm of the same
loop: the lever allocates nothing but its compiled module.

Signed: Claude Opus 5.5, for the operator, 2026-12-14.
