# Prereg: the int8 attention four weight rows a warp, on an L4 (2026-12-13)

Status: timestamped on 2026-12-14 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L4 job, about 38 minutes, 30 to 48 (*estimated* from the L4 plain step of job `6b1f1d9483f78225c4a36194`
and the clock of `inkling-pass-2026-12-13`), $0.51 at 0.80 $/h; timeout 60 minutes (at most $0.80). Job:
`ops/jobs/inkling-attn-mma.sh`. Not launched by the session that wrote it: the launch waits for the operator's go.
Measured code: branch `noyau/inkling-attn-mma-2026-12-13`, at the commit the job's image is built from. One option of
`llvq serve` and `inkrun`, off by default: `--attn-quad on|off` (`Levers::attn_quad`).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-attn-mma-2026-12-13-ECARTS.md`.

## Why

The int8 attention takes 3.11 ms of a 12.55 ms plain step on the L40S (`docs/mesures/inkling-rows-2026-12-13.txt`).
Its kernels give a warp one weight row, and each lane reads its chunk's sixteen activations at a 64-byte stride: one
warp load touches 16 lines. The design note `docs/plan-noyau-attention-2026-12-13.md` shows that this read, not the
arithmetic, bounds them (the dequantize-once lever gave x1.001 to x1.010), and it is what grows with the rows of a pass.

`--attn-quad on` runs four kernels (`kernels/ink_attn_quad.cu`, unit `attn quad`, pin `475adddf`) in which a warp takes
four weight rows and reads each chunk's activations once, by 16-byte loads: `ad_products_q8q`, `ad_out_q8q` (the plain
step) and `ad_products_rows_q8q`, `ad_out_rows_q8q` (the wide rows of a pass). Each row keeps today's chain: the same
chunks a lane, in the same order, through the same `q8_dot16` and `wsum`. So the bits are today's, class A.
Proved on the host before the job: `llvq-cuda/tests/ink_attn_quad_matches_q8.rs` compares the four kernels with
today's four byte for byte, and with a Rust replay, over the model's widths, boundary-straddling warps, an input off 16
bytes, 1 to 8 rows and the generator's corner groups; 14 one-site mutants, each seen.

## Arms

Four `llvq serve --local` servers on one L4, one after the other, every option named, `--attn-quad` included:

| arm | options | role |
|---|---|---|
| p0 | `--speculative off --speculative-sampling off --attn-q8 on --attn-window full --attn-quad off` | today's plain server |
| p1 | the same, `--attn-quad on` | the lever, plain |
| s0 | `--speculative on --speculative-sampling on --spec-rows wide --device-pick on --spec-rule tuned --attn-q8 on --attn-window full --attn-quad off` | the served speculative form |
| s1 | the same, `--attn-quad on` | the lever, speculative |

Prompts: `ops/inkling/serve-prompts-perf-2026-12-13.json`, two a kind (reasoning, code, chat, 200 new tokens) and the
TypeScript edit `edit-ts-lru` uncapped (2,400), on `/api/chat` at temperature 0 with thinking on. Round 0, then three
timed rounds, then a second turn after each round 0 answer of the six held-out prompts: 30 answers a server, the edit's
four answers beside them.

Guards: each load line against its flags (`card_served_guard`), and the line `attention kernels: four weight rows a
warp (--attn-quad on)` present on p1 and s1, absent on p0 and s0. A server whose lines are not its arm's is no arm.

## Quantities (servers, the headline)

- tok/s per kind and arm: `eval_count` over `eval_duration` summed over a kind's prompts in a round, median of the
  three timed rounds, with the round range (*measured*).
- The plain step: p1 over p0, the three greedy kinds pooled (tokens over seconds), formed round by round; median and
  range.
- Each kind's ratio, p1 over p0 and s1 over s0, formed round by round.
- Memory: the card's memory used, polled every 250 ms over each server; the peak per server.

## Diagnostics (`inkrun` in the served form, not the headline)

Each run: int8 attention, served embedding (`--embed-tables`), `--moe-rows batch --attn-bias device`, and
`--attn-quad off` or `on`.

- 64 greedy steps on `tokens.json` with `--logits-out`: the sha256 of the two forms' logits must be equal.
- `--rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500 --reps 3 --kernel-times on`: the kernel census by launch
  name, and the time of a pass by row count.

## Identity gate

p1 against p0, s0 against p0, s1 against p1: every answer equal (text, reasoning, `eval_count`, `done_reason`), 30 of
30 each. The two forms' `inkrun` logits: the same sha256.

## Keep rule (written before the job)

Class A lever, servers only:

- **KEEP** if the plain step reads x1.03 or more, no kind of p1 over p0 nor of s1 over s0 is under x0.99, the three
  identity gates pass 30 of 30 with every guard, the two logits digests are equal, and s1's peak is under 15.0 GiB.
  Then it may be served by default, in its own commit, reversible by `--attn-quad off`.
- **DROP** otherwise. A DROP leaves the option off by default, as it is today; nothing is reverted.

## Predictions (signed before the job)

House record, read before writing these: kernel predictions ran 1 to 2 points too high, two of the last six were
losses, and two servers of one form differ by up to 1.5 % across jobs. Within one job the drift is smaller, but a
true gain under 1.5 % can still read either way.

The base is the L4 census of today's served form (job `6b1f1d9483f78225c4a36194`, *measured*): a plain step of 24.64
ms of wall; products 101 µs and out 40 µs a launch; in a wide rows pass, products 95 / 129 / 252 µs and out 41 / 56 /
97 µs a launch at 2 / 4 / 8 rows. The arithmetic is in `docs/plan-noyau-attention-2026-12-13.md` section 3.

Plain step, p1 over p0: 1.1 to 1.6 ms saved of 24.64 ms, x1.05 to x1.07; after the house discount x1.04, range x1.02
to x1.07. By kind: reasoning, code, chat each x1.04 (x1.02 to x1.07); edit x1.03 (x1.01 to x1.06), its long context
spends more of the step in the attention scores, which this lever does not touch.

Speculative, s1 over s0: the rows form is where the lever pays. A pass of 4 rows saves 2.7 to 3.2 ms, one of 8 rows 8.9
to 10.1 ms, one of 2 rows 1.0 to 1.4 ms (*estimated*). Over passes of 30 to 60 ms at 2 to 8 rows: reasoning x1.07, code
x1.07, chat x1.06, edit x1.08, each x1.02 to x1.12, after the discount.

P(KEEP) = 0.60.

What would make it fail:

- The plain products on the L4 are at x1.44 of their DRAM floor. If the true L1 cost overlaps the DRAM read better
  than the count says, the plain gain shrinks to x1.02 or less and the rule, which asks x1.03 of the plain step, reads
  DROP even if the speculative servers gain.
- The rows gain rests on the activation loads being the per-row cost. If it is the per-row arithmetic instead (the
  dequantize-once lever's null result says not, but it was measured in another kernel), the quad rows kernels read
  near today's at 4 and 8 rows.
- 16 weight rows a block is 538 blocks for the products and 144 for the out projection: 2.5 blocks an SM on the L4's
  58 SMs for the out projection. A tail wave could eat the out projection's gain.
- Four chains a lane, each with up to 8 activation rows' accumulators in the rows form (32 floats), plus four chunks of
  codes: if NVRTC spills, the loop pays local memory traffic. The census would show the quad kernels at or above
  today's.

Census (`--rows-ab`, launch names): under `--attn-quad on`, `attn-dense-products-rows-q8q` and
`attn-dense-out-rows-q8q` in place of `attn-dense-products-rows-q8w` and `attn-dense-out-rows-q8w`. Predicted on the
L4, quad over today a launch, at 1 / 2 / 4 / 8 rows: products x0.85 / x0.83 / x0.66 / x0.40, out x0.80 / x0.78 / x0.62 /
x0.46, each +-0.12. A census that disagrees on the names means the lever did not run, whatever the clock says.

Identity 30 of 30 on every pair, equal logits digests. Peaks within 0.05 GiB of the arm of the same loop: the lever
allocates nothing but its compiled module.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
