# Prereg: verify passes of up to 16 rows for edits, on an L40S (2026-12-13)

Status: timestamped on 2026-12-13 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one L40S job, about 31 minutes with `CD=0` and 39 with `CD=1`, 26 to 46 (*estimated* from the clocks of
`inkling-rows-2026-12-13` and of the plan of `inkling-pass-2026-12-13`), $0.93 and $1.17 at 1.80 $/h; timeout 50
minutes (at most $1.50). Job: `ops/jobs/inkling-rows16.sh`. Not launched by the session that wrote it: the launch
waits for the operator's go.
Measured code: branch `debit/inkling-rows16-2026-12-13`, at the commit the job's image is built from. One new option
of `llvq serve` and `inkrun`, `--rows-max 8|16`, default 8.

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-rows16-2026-12-13-ECARTS.md`.

## Why

On the edit prompt the served loop reads 193.93 tok/s against 73.41 plain (`docs/mesures/inkling-rows-2026-12-13.txt`,
arm s2). Most of an edit is the file copied back, and a copied pass verifies at most 8 rows: an anchor and 7 drafts.
Inside the loop a pass of T rows costs 16.66 / 20.64 / 25.70 / 30.42 ms at T = 2 / 4 / 6 / 8, about 2.3 ms a row over
a plain step of 12.55 ms. A pass of 16 rows fully kept would give 16 tokens for about 48.8 ms (*estimated* by that
slope) where two passes of 8 give them for 60.8 ms.

`--rows-max 16` lets one verify pass hold 9 to 16 rows. What it changes:

- A pass of 8 rows or fewer runs the 8-row units, whose texts and hashes do not move. A pass of 9 to 16 runs 16-row
  units, each derived from its 8-row file by the edits of `llvq-llm/src/inkling/rows16.rs` (the rows bound from 8 to
  16, and sixteen log scales for `ad_finish_rows`), pinned at the end of `units_are_pinned`: attention rows, int8
  attention rows, folded projections, glue rows, head. The wide experts take up to 128 slots (16 rows of 8). The
  union and shared expert kernels hold 8 rows; `--rows-max 16` with `--spec-rows shared` is refused by name.
- The copy source may propose up to 15 drafts. Its width starts at 7, grows to 15 after a copied pass that proposed 7
  and kept them all, and goes back to 7 after a copied pass that kept fewer than half (`decode/copy.rs`,
  `CopyWidth`). The head keeps its own cap (5 drafts, `TUNED`).
- The cost prior of a pass of 9 to 16 rows is an *estimate*, the 8-row prior carried by the slope above
  (`ROWS_PRIOR_16`), and the greedy loop corrects it from every timed pass.
- Sampled answers verify 8 rows at most whatever the option says (`ServedSpec::sampled`).

Identity, proved on the host before the job: `llvq-cuda/tests/ink_rows_matches_served.rs` and
`ink_rows_q8_matches_q8.rs` build the probe from the 16-row texts and compare every row of a call of 1, 8, 9, 12 and
16 rows with as many one-row steps of the served kernels, byte for byte: the messages, the post-attention glue and its
commits, the attention with its rings, the experts at 16 rows of 8 (128 slots), the head, and every int8 and folded
form. 7 mutants of the 16-row texts are each seen (the log scale index wrapped at 8, the glue and int8 bounds left at
8 or one short, the head bound left at 8, a row index off by one past 8), and the 8-row texts themselves refuse every
call of more than 8 rows. The slot limit of the experts left at 64 turns `fused::tests` red. On the card, `inkrun --rows-ab` compares each row of the 12- and 16-row passes with the one-row logits.

## Arms

`llvq serve --local` servers, one after the other, in the served form: int8 attention, the head drafter, sources
`copy-gate+head`, `--spec-rows wide --device-pick on --spec-rule tuned`. Every server names every option, the new one
included.

| arm | options beyond the served form | read against |
|---|---|---|
| plain | `--speculative off --speculative-sampling off` | the identity reference |
| r8 | `--fused-commit off --fold-packs off --rows-max 8` | the server as served today |
| r16 | `--fused-commit off --fold-packs off --rows-max 16` | r8 |
| r8+cd | `--fused-commit on --fold-packs on --rows-max 8` (only with `CD=1`) | r8, a reading only |
| r16+cd | `--fused-commit on --fold-packs on --rows-max 16` (only with `CD=1`) | r8+cd |

`CD` is one variable of the job, named at launch: `CD=1` runs the two `+cd` arms, `CD=0` leaves them out. It follows
the verdict of `inkling-pass-2026-12-13` on the two pass levers, as the launcher states it.

Prompts: `ops/inkling/serve-prompts-rows16-2026-12-13.json`, two a kind (reasoning, code, chat, 200 new tokens) as in
`serve-prompts-perf-2026-12-13.json`, and two edits uncapped: the TypeScript `edit-ts-lru` (2,400 new tokens, the
text of the perf set) and the Python `edit-py-ledger` (3,200), built by the recipe of
`ops/inkling/build_copy_prompts.py` from `ops/inkling/copy-edit-2026-12-12/ledger.py`. All on `/api/chat` at
temperature 0 with thinking on. The six held-out prompts: round 0, three timed rounds, a second turn after each round
0 answer (30 answers). The edits: round 0, then three timed rounds on every speculative server; round 0 only on the
plain server, for identity. 32 answers a speculative server are gated (`card_identity_gate`).

Served-form guard (`card_served_guard`): each server's load line names its arm, `rows max 8|16` included.

## Quantities (servers, the headline)

- tok/s per kind and arm, the two edits apart: `eval_count` over `eval_duration` summed over a kind's prompts in a
  round, median of the three timed rounds, with the round range (*measured*).
- r16 over r8 (and r16+cd over r8+cd), formed round by round: median and range.
- Memory: the card's memory used, polled by `nvidia-smi` every 250 ms over each server; the peak per server.

## Diagnostics (`inkrun` in the served form, not the headline)

Each run: int8 attention, served embedding (`--embed-tables`), `--moe-rows batch --attn-bias device`, the levers of
r16 (`--fused-commit off --fold-packs off --rows-max 16`).

- `--rows-ab 3 --rows-kinds w --rows 1,2,4,8,12,16 --contexts 500 --reps 3 --kernel-times on`: the fT time by row
  count, the commit check at each count, each row against the one-row logits, and the kernel census.
- `--spec 1 --spec-k 1,3,5,7,auto --spec-moe wide --spec-draft copy-gate+head --draft-path fused --device-pick on
  --spec-per-kind 1 --spec-max-new 200` on the held-out prompts: V(rows) inside the loop at 2 to 8 rows, and the
  plain answers for the cross-check.
- `--spec 1 --spec-k auto --spec-draft copy-gate+head --spec-per-kind 2 --spec-max-new 2400` on
  `spec-prompts-copy-edit-2026-12-12.json` (its first two edits, `edit-py-ledger` and `edit-ts-lru`): the distribution
  of rows per pass of the copy arm, and V(rows) inside the loop at 9 to 16 rows from its pass log.

Bench-equals-server cross-check (`card_cross_check`): on each held-out prompt `inkrun` decodes, its plain answer must
be the plain server's. With no prompt passing, no `inkrun` figure of this job is quoted.

## Identity gate

Every gated answer of every speculative server equals the plain server's: text, reasoning, `eval_count`,
`done_reason`, 32 of 32 a server. `inkrun`'s gate: no mismatch on any arm. `--rows-ab`: every row of every pass bit
identical to the one-row reference, the commit check included.

## Memory (*computed*, before the job)

Every buffer sized by the rows of a pass, at 16 rows against 8, for this model (hidden 2,304, padded vocabulary
201,024, 24 heads of 128, 8 key heads, relative extent 1,024, 128 experts of 1,152, 8 a token, 48 visits), counted as
if all were live at once, which overstates the peak:

| buffer | bytes a row | at 8 more rows |
|---|---|---|
| the logits and the softcap's two intermediates, f32 | 2.41 MB | 19.3 MB |
| each visit's products and the two ring sources kept until the commit, 48 visits | 2.55 MB | 20.4 MB |
| the attention of one visit: packed inputs, finished rows, scores at a 9,000-position context | 1.03 MB | 8.3 MB |
| the experts of one visit: rotated inputs, gate and up, activations, down, outputs | 0.29 MB | 2.3 MB |
| block states, glue, drafter taps | 0.25 MB | 2.0 MB |
| keys and values appended before the commit, 48 slots | 0.2 MB | 1.6 MB |
| total | about 6.7 MB | about 54 MB, 0.05 GiB |

The five 16-row units add their modules, a few MB (*estimated*). The served peak of `inkling-rows-2026-12-13` (s2,
9.86 GiB, *measured*) plus 0.06 GiB is 9.92 GiB, under the bar of 14.9 GiB by about 5 GiB. The caching allocator may
keep the larger blocks of a 16-row pass, so the job polls the peak; it is not inferred.

## Keep rule (written before the job)

r16 over r8, servers only:

- **KEEP** if each of the two edits reads x1.03 or more, no kind reads under x0.99, r16 passes the identity gate 32 of
  32 and the served-form guard, and its peak is under 14.9 GiB.
- **DROP** otherwise. A DROP leaves `--rows-max` at 8 by default, as it is today; nothing is reverted.

With `CD=1`, the same rule reads r16+cd over r8+cd, reported beside it; the verdict on the option is r16 over r8.

## Predictions (signed before the job)

House record, read before writing these: kernel predictions ran 1 to 2 points high; two servers of one form differ by
up to 1.5 % across jobs. Inside one job the same form has not been run twice, so a kind can read x0.985 by server
variation alone.

- `edit-ts-lru`, r16 over r8: x1.10, range x1.03 to x1.18. P(x1.03 or more) = 0.75.
- `edit-py-ledger`, r16 over r8: x1.09, range x1.02 to x1.17. P(x1.03 or more) = 0.7. It has no figure of its own
  before this job.
- reasoning, code, chat: x1.00 each, range x0.985 to x1.015. The copy gate opened on none of their passes in
  `inkling-rows-2026-12-13`, so their passes stay at 8 rows or fewer and run the same units as r8.
- r8 reads within 1.5 % of arm s2 of `inkling-rows-2026-12-13`: 144.20 / 102.61 / 95.42 / 193.93 tok/s on reasoning /
  code / chat / `edit-ts-lru` (*measured* there).
- Identity 32 of 32 on every speculative server. Peak of r16 within 0.15 GiB of r8's, under 14.9 GiB.
- `--rows-ab`: w12 and w16 at context 500 cost about 2.3 ms a row over w8 in the loop and more drained: w12 about
  45 ms and w16 about 55 ms drained, against w8's 37 (*estimated* from the drained figures of the same journal).
- The edit runs of `inkrun`: more than a third of the copy arm's passes hold 9 to 16 rows.
- P(KEEP) = 0.55.

What would make it fail:

- The experts' cost a row grows past 8 rows. A pass of 16 rows names more distinct experts than one of 8, up to 128
  slots on 128 experts; the wide kernels read each slot's expert, so the bytes grow with distinct experts, not rows,
  and the 2.3 ms a row measured to 8 rows may be low past it.
- A copy kept to row 9 and refused there pays for a 16-row pass that keeps 9 tokens. The width falls back to 7 only
  after a pass that keeps fewer than half, so a file with renames every few dozen tokens can pay that cost often.
- The 16-row units compile on the first pass of more than 8 rows (NVRTC, a few seconds once a server). It falls in
  round 0, not timed, unless a round-0 answer never copies past 8 rows.
- Two servers of one form differ by up to 1.5 % across jobs, so a gain under that size on the edits, or a loss of
  that size on another kind, is not separated from server variation by one server an arm.

Signed: Claude Opus 5.5, for the operator, 2026-12-13.
