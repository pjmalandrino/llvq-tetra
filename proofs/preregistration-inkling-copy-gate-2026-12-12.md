# Prereg: the copy source behind a gate, on the fused drafter, CUDA (2026-12-12)

Status: timestamped on 2026-12-12 before any card job (OpenTimestamps, `.ots` beside this file).
Cost: one job, `ops/jobs/inkling-copy-gate.sh`, on `l40sx1`: about 27 minutes, $0.81 at 1.80 $/h (*estimated*,
section Duration), between 25 and 30 minutes. Hard cap: the 40-minute timeout, $1.20. It needs a new image, published
at the commit that adds the job script.
Measured code: commit `d31a26fa` on `debit/inkling-nuit-refacto-2026-12-12` (`inkrun --spec-draft copy-gate+head`).

A timestamped prereg is no longer edited. Deviations go in `preregistration-inkling-copy-gate-2026-12-12-ECARTS.md`.

## Why

The copy source (`--spec-draft copy-follow+head`) ran at 171.9 tok/s on whole-file edits on the L40S, x1.183 over the
head alone, and lost elsewhere: x0.958, x0.932, x0.979 of auto on reasoning, code and chat (*measured*,
`docs/mesures/inkling-copy-cuda-2026-12-12.txt`). It was not kept. The raw files of that job say why
(`docs/mesures/inkling-copy-gate-2026-12-12.txt`, *computed* from *measured* pass logs): not the matcher (1 to 3 us a
pass), but copied passes that keep nothing (23 of 114 on reasoning, 42 of 90 on code, 56 of 95 on chat) and the head's
passes cut short around them, about half of the loss each. On reasoning even the kept copies do not pay: they copy the
restated problem, where the head already keeps 5 drafts of 5.

## Object

`inkrun --spec-draft copy-gate+head`: copy-follow+head behind `inkling::copy::CopyGate::DEFAULT`. A copy is verified
only once the text has followed the matcher's source for 64 tokens in a row (`copy::run_before`); the gate closes after
3 copied passes in a row that kept no draft and opens again on the same evidence. Closed, the pass is the head's,
decision for decision (unit test `a_closed_gate_is_the_head_alone`). Every draft is verified by the model as before:
the output is the plain decode's, token for token. The drafter's path is `--draft-path fused` for both drafted arms.
No kernel source moved: the served units keep their texts (glue 83b2073f, phase 1 glue e7013f96, attn 52fcac0a,
attn q8 bd8772a9, attn rows cc33d1d4, draft b1702bfa, as the card logs give them).

The gate's threshold was chosen on the copy job's record by an offline replay (`ops/inkling/copy_gate_replay.py`):
every gate under 40 tokens opens on the restated reasoning problems (runs of 36 and 38 tokens) and loses there; 64
opens on neither held-out usage and once on each edit. The held-out prompts of this job are those the threshold was
read on: the held-out criterion below tests that the gate costs nothing where it stays closed, not that 64 generalises.

## Host evidence (before the job, *measured* on the Mac)

- Tests: `run_before` against a reference; the gate's opening and closing; copy-gate and copy-gate+head in every
  source test of the loop (token identity with plain decode on 4 host models, 8 caps); closed gate equal to the head
  alone pass for pass; the gate opening on a rewrite after a preamble. Two mutants, one site each, turn 3 and 2 tests
  red; restored, green. `cargo test -p llvq-llm` (debug, no
  feature): 89 `test result:` lines, 726 passed, 0 failed, 39 ignored.
- `cargo clippy -p llvq-llm --all-targets` (no feature; metal,fast-linalg), `ops/check-linux-cuda.sh clippy -p
  llvq-llm --features cuda --all-targets`, `CUDARC_CUDA_VERSION=12040 cargo clippy --target x86_64-unknown-linux-gnu
  -p llvq-cuda --all-targets`: zero warnings. The Linux half is type-checked; nothing of it ran.

## Arms, usages, configurations

- Arms: `plain`, `auto`, `auto-copy-gate+head`, both drafted arms on the fused drafter, rule 5,0.8,0,0,8,0, shared rows
  (`--spec-moe shared --spec-k auto`), in one process, the order rotated a prompt and a round. Round 0 is the token
  gate, then 3 timed rounds. `plain` is the gate's reference.
- Configurations: base, and `--attn-q8 on --p1 five` (q8+five).
- Usages: edit, the TypeScript prompt of `ops/inkling/spec-prompts-copy-edit-2026-12-12.json` (1,743 prompt tokens),
  2,400 new tokens; reasoning, code, chat, the six held-out prompts of
  `ops/inkling/spec-prompts-heldout-2026-12-12.json`, 200 new tokens. The Python edit would add about 9 minutes
  (*computed*) and is left out to stay under 30.

Run order, the job stopping on a failed gate: held-out q8+five, edit q8+five, held-out base, edit base.

## Gate

Token identity: every generation of every arm equals plain's, in every round of every run (`gate_identical`); every
report names the path `fused`, the arms `plain, auto, auto-copy-gate+head` and the source `copy-gate+head`. A failure
stops the job and no speed of that run is read.

## Keep criterion (fixed now)

The gated source is kept, and `copy-gate+head` becomes the proposed default of `--spec-k auto`, if all hold:

1. Edit: the median of the 3 round ratios `auto-copy-gate+head` over `auto` (same round, same process) is at least
   x1.080, in base and in q8+five.
2. Reasoning, code, chat: every one of the 3 round ratios is at least x0.990, for each usage, in base and in q8+five.
3. The token gate passes in every run.

Any miss: not kept, the flag stays off by default. The report prints the verdict line from these three rules.

## Duration (*estimated*, from the headline-final job's raw files)

The headline-final job's clock matched its billing within 0.3 minutes. Its edit runs, two arms, are reproduced by
pricing a round as every arm's prefill (18.0 s and 14.8 s, *measured* `first_s`) plus its decode, with 1.1 minutes of
load per run. Here a round of the TypeScript edit in base is 3 x 14.8 s of prefill, 35.6 s of plain, 15.9 s of auto,
about 14 s of the gated arm: 110 s, 4 rounds, 8.4 minutes with the load. Under q8+five (2,235 tokens there): 100 s a
round, 7.8 minutes. Held-out, 3.4 and 3.2 minutes with two arms, about 0.8 more each with the third. Inputs and the
oracle: 2.6 minutes.

| run | L40S |
|---|---|
| inputs, oracle | 2.6 min |
| held-out q8+five | 4.2 min |
| edit q8+five | 7.8 min |
| held-out base | 4.0 min |
| edit base | 8.4 min |
| total | about 27 min |

## Signed predictions (this agent), L40S

Basis (*computed*, `ops/inkling/copy_gate_replay.py` on the copy job's base record, fused factor 1.068 measured on
these edits between the copy and headline-final jobs): TypeScript edit x1.140 in all three rounds; with the gate
always open the replay is 0.9 % above the measured TypeScript ratio, so x1.13. The gate never opens on the six
held-out prompts in base. Under q8+five the tokens differ: in the copy job's 400-token q8+five round the TypeScript
edit opens the gate at position 253.

| configuration | usage | auto tok/s | gated tok/s | gated over auto | probability |
|---|---|---|---|---|---|
| base | edit | 147 to 155 | 163 to 178 | x1.09 to x1.17 | 0.75 |
| q8+five | edit | 150 to 160 | 162 to 185 | x1.07 to x1.20 | 0.60 |
| base | reasoning, code, chat | as headline-final within 1 % | auto within 0.5 % | x0.995 to x1.005 every round | 0.85 |
| q8+five | reasoning, code, chat | as headline-final within 1 % | auto within 0.5 % | x0.995 to x1.005 every round | 0.80 |

- Criterion 1 met in base: 0.85; in q8+five: 0.75.
- Criterion 2 met in both configurations: 0.85. The gate opens on no held-out prompt in base: 0.95; in q8+five: 0.90.
- Token gate in every run: 0.98.
- Kept (all three): 0.55.
- Duration on the L40S between 25 and 30 minutes: 0.70.
