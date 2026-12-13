# Prereg: two levers of the speculative server's verify pass, the commit and the packs, on an L40S (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L40S job, about 28 minutes, 24 to 40 (*estimated* from the clock of `inkling-rows-2026-12-13`), $0.84 at
1.80 $/h; timeout 50 minutes (at most $1.50). Job: `ops/jobs/inkling-pass.sh`. Not launched by the session that wrote
it: the launch waits for the operator's go.
Measured code: branch `debit/inkling-pass-2026-12-13`, at the commit the job's image is built from. Two options of
`llvq serve` and `inkrun`, both off by default: `--fused-commit on|off` and `--fold-packs on|off`.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-pass-2026-12-13-ECARTS.md`.

## Why

The census of `docs/mesures/inkling-rows-2026-12-13.txt` counts 1,225 launches in a pass of two rows at context 500
(19.81 ms), against a plain step of 12.55 ms. Two groups of those launches move nothing but bytes:

- **The commit (C).** After each verify pass, 192 launches (four convolution rings a visit, 48 visits) copy the rows
  the target kept into the rings. `--fused-commit on` builds one table of the 192 copies on the host
  (`inkling::commit_table::plan`), uploads it, and runs one launch (`kernels/ink_commit.cu`).
- **The packs (D).** Each visit of the wide attention rows runs two pack launches: a copy of the input rows into a
  fresh buffer, and the gate product `a * gate` into another. `--fold-packs on` reads the input in place when it
  starts on 16 bytes (it does on this model: every offset is a multiple of four floats) and forms the gate product
  inside the output projection (`kernels/ink_attn_rows_fold.cu`) by the same `__fmul_rn` on the same 16-byte loads.
  96 launches a pass fewer.

Both keep every bit, proved on the host before the job:

- C: `llvq-cuda/tests/ink_rows_matches_served.rs` (command `K`) runs the kernel text once over the planned table and
  the served `ad_kv_commit` and `glue_ring_commit` once a ring, and compares the arenas byte for byte, 8 cases;
  4 table mutants and 4 kernel mutants are each seen. The plan itself is replayed in Rust over 48 mock visits at 2,
  8 and 16 rows and every count kept, against what n one-row steps leave.
- D: `llvq-cuda/tests/ink_rows_q8_matches_q8.rs` (commands `f`, `g`, `b`, `x`) compares the folded projections and
  the unpacked products with the pack then the served wide kernel, 13 cases; 8 kernel mutants are each seen.

The 16-row pass (lead E16 of the same brief) was not built in this session: no arm of this job reads it.

## Arms

Four `llvq serve --local` servers, one after the other, in the served form: int8 attention, the head drafter, sources
`copy-gate+head`, `--spec-rows wide --device-pick on --spec-rule tuned`. Every server names every option, the two new
ones included, so that no arm leans on the image's defaults.

| arm | options beyond the served form | lever read against the arm before |
|---|---|---|
| plain | `--speculative off --speculative-sampling off` | the identity reference |
| s0 | `--fused-commit off --fold-packs off` | the server as served today |
| s1 | `--fused-commit on --fold-packs off` | C, over s0 |
| s2 | `--fused-commit on --fold-packs on` | D, over s1 |

Prompts: `ops/inkling/serve-prompts-perf-2026-12-13.json`, two a kind (reasoning, code, chat, 200 new tokens) and the
TypeScript edit `edit-ts-lru` uncapped (2,400), on `/api/chat` at temperature 0 with thinking on. Round 0, then three
timed rounds, then a second turn after each round 0 answer of the six held-out prompts: 30 answers a speculative
server (`card_identity_gate`), the edit's four answers beside them.

Served-form guard (`card_served_guard`): each server's load line names its arm, the two new levers included
(`commit fused|per ring, packs folded|kept`). A server whose line is not its arm's is no arm.

## Quantities (servers, the headline)

- tok/s per kind and arm: `eval_count` over `eval_duration` summed over a kind's prompts in a round, median of the
  three timed rounds, with the round range (*measured*).
- Each lever's ratio over the arm before it, formed round by round: median and range.
- Memory: the card's memory used, polled by `nvidia-smi` every 250 ms over each server; the peak per server.

## Diagnostics (`inkrun` in the served form, not the headline)

Each run: int8 attention, served embedding (`--embed-tables`), `--moe-rows batch --attn-bias device --device-pick on`,
and the arm's two levers.

- `--rows-ab 3 --rows-kinds w --rows 1,2,4,8 --contexts 500 --reps 3 --kernel-times on` for s0, s1 and s2: the
  commit check (every row bit identical to the one-row steps, which on s1 and s2 is the card's proof of the fused
  commit and the folds), the kernel census (launch counts and seconds by kernel) and the fT time by row count.
- `--spec 1 --spec-k 1,3,5,7 --spec-moe wide --spec-draft copy-gate+head --draft-path fused --spec-per-kind 1` for s0,
  s1 and s2: V(rows), the median verify seconds of a pass by row count, inside the loop.

16 rows are not timed: no build here holds them.

Bench-equals-server cross-check (`card_cross_check`): on each held-out prompt `inkrun` decodes, its plain answer must
be the plain server's. With no prompt passing, no `inkrun` figure of this job is quoted.

## Identity gate

Every answer of every speculative server equals the plain server's: text, reasoning, `eval_count`, `done_reason`, 30
of 30 a server. `inkrun`'s gate: no mismatch on any arm. `--rows-ab`'s commit check: every row bit identical.

## Keep rule, per lever (written before the job)

Each lever is judged on its own step (s1 over s0, s2 over s1), servers only:

- **KEEP** if no kind is under x0.99, at least two kinds read x1.01 or more, both servers pass the identity gate 30 of
  30 and the served-form guard, and the later server's peak is under 14.9 GiB.
- **DROP** otherwise. A DROP leaves the option off by default, as it is today; nothing is reverted.

## Predictions (signed before the job)

House record, read before writing these: the last kernel predictions ran 1 to 2 points too high, and two servers of
the same form differ by up to 1.5 % across jobs (`docs/mesures/inkling-rows-2026-12-13.txt` against
`inkling-refactor2`). So a lever whose true gain is under 1.5 % can read either way here.

Lever C, s1 over s0. About 0.6 ms a pass (*estimated*: 191 launches of a few microseconds, less one upload of a
7.7 KB table and one launch of 192 copies). Over a pass of 17 to 20 ms, after the 1 to 2 point discount: reasoning
x1.020, code x1.020, chat x1.020, edit x1.025, each x1.005 to x1.035. P(KEEP) = 0.55. What would make it fail: the
host stays ahead of the card during a pass, so a small launch costs only its few microseconds on the card and not
its host time; and the table goes up by `clone_htod` from pageable memory, which can hold the host until the copy is
staged. If that stall is longer than the host time saved, s1 reads at or under s0.

Lever D, s2 over s1. 0.3 to 0.7 ms a pass (*estimated*: 96 launches and two buffers fewer). Reasoning x1.012, code
x1.012, chat x1.012, edit x1.015, each x0.995 to x1.030. P(KEEP) = 0.40. What would make it fail: the folded
projection reads two activation buffers (a and the gate) in every weight row's warp where the packed one read one; at
8 rows that is 2 x 98 KB from L2 for each group of rows. If the int8 projection is bound by those loads, the fold costs
more on the card than the pack launch it saves. A buffer off 16 bytes would also send the pass back to the pack (the
log line then shows no change; the census shows `ad_pack_rows` still launched).

s0 reads within 1.5 % of arm s2 of `inkling-rows-2026-12-13`: 144.20 / 102.61 / 95.42 / 193.93 tok/s on reasoning /
code / chat / edit (*measured* there).
Both levers, s2 over s0: reasoning x1.03, code x1.03, chat x1.03, edit x1.04.
Identity 30 of 30 on every speculative server. Peaks within 0.05 GiB of s0's (the table is 7.7 KB; the two pack
buffers, 221 KB and 98 KB a visit at 8 rows, are transient), all under 14.9 GiB.
`--rows-ab` census (its launch names): s1 shows `ink-ring-commit` once a commit and no `attn-dense-kv-commit` or
`glue-ring-commit` after a rows pass; s2 shows no `attn-dense-pack-rows` or `attn-dense-pack-gate-rows`, and
`attn-dense-out-rows-q8wg` in place of `attn-dense-out-rows-q8w`. A census that disagrees means the lever did not
run, whatever the clock says.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
