# Prereg: drafted decoding of Inkling 2 Mini on the Mac with wide rows and an expected-gain draft length (2026-12-12)

Status: timestamped before any timed run of this lot (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, local Mac only. Deviations go in `preregistration-inkling-spec-wide-mac-2026-12-12-ECARTS.md`.
This lot follows `preregistration-inkling-spec-auto-mac-2026-12-12.md`, whose S1b, footprint and S2b ran on commit
`cae018e8`. Its `auto` arm failed (chat x0.906, code x0.900), and its fixed K stayed under plain (math K = 3 x0.923).

## What changed (commit `9cdc8fd9`)

1. `--wide-rows on`. The several-row attention products, the gate sums and the router read each weight row once for
   every row of the call. Gate: `inkverify xident` equal to the bit at 0:500 and 0:8190 with 2, 4 and 8 rows
   (`xident8`, `xident9`). Four row-index mutants were seen red (`m6` to `m9`). In `inkverify steady` (back-to-back
   calls with picks on the host, 3 rounds, dev measurement), a 4-row pass costs 2.54 one-row steps, against 2.82
   without the switch.
2. `K = auto` chooses, each pass, the draft count with the best expected tokens a second.
   - The drafter drafts while the estimated chance that every draft so far is taken stays at least `tau`.
   - The acceptance of a draft is measured on the run, by tenths of drafter probability.
   - The seconds of a call are measured by row count. The prior is 1 + 0.5 (rows - 1) one-row steps.
   - A count of 0 means a plain one-row step.
   - After two passes in a row that verify no draft, the drafter stays idle for 8 plain steps.
   - None of this changes which tokens come out.

## Steps

Each step goes through `~/.llvq-guard/heavy.sh`, after `uptime` and `memory_pressure -Q`, with one measurement per
hold. The common flags are `--level 2 --verify exact --rows-kernels on --wide-rows on --dtype f16 --tau 0.3`.

1. S1c, identity, under `/usr/bin/time -l`: `inkspec ident --kinds math,code,chat --per-kind 3 --max-new 200
   --k 3,5,7,auto`. That is 36 drafted lists against their plain list, and the drafted peak footprint.
2. Plain footprint: the same command with `--k none`, under `/usr/bin/time -l`.
3. S2c, speed, in three processes, one per kind: `inkspec bench --kinds <kind> --per-kind 2 --skip 3 --max-new 200
   --k 3,5,7,auto --rounds 5`. Five arms per prompt, rotated each round. One warm-up round is dropped. Each arm's ratio
   is taken over plain in the same round, as the median of 5 [min, max] over the kind's 2 prompts.

## Decision rule

- S1c holds if all 36 lists equal their plain list. Otherwise no speed is reported as a gain.
- The operator's gate for `auto`: at least x0.98 of plain on chat and on code, and at least the best fixed K on math.
  "At least" is read on the medians.
- Memory: the drafted peak minus the plain peak must be under 1.0 GB.

## Signed prediction (this agent, 2026-12-12, before any run)

The basis is the dev runs `dev5` and `dev6`: one prompt per kind, 160 tokens, one round each, not results.

- S1c: all 36 equal, probability 0.95.
- Fixed K = 3: math 1.05 to 1.25 (point 1.15), code 0.95 to 1.15 (point 1.05), chat 0.70 to 0.85.
- `auto`: math 1.05 to 1.20 (point 1.12, within 0.05 of the best fixed K), code 1.00 to 1.12, chat 0.97 to 1.03.
- I expect the gate to be decided on chat, near 0.98, and on math, where `auto` may sit just under K = 3.
- Added memory: 1.0 to 1.2 GB. This step does not change memory, so I expect that rule to fail again.
