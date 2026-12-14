# Prereg: drafted decoding of Inkling 2 Mini on the Mac with two MoE rows a simdgroup and a lighter drafter (2026-12-12)

Status: timestamped before any timed run of this lot (OpenTimestamps, `.ots` beside this file).
Cost: 0 $, local Mac only. Deviations go in `preregistration-inkling-spec-r2-mac-2026-12-12-ECARTS.md`.
This lot reruns `preregistration-inkling-spec-wide-mac-2026-12-12.md` on new code. Its steps, prompts, protocol and
decision rule are unchanged; that lot is S1c and S2c, this one is S1d and S2d.

## What changed against the wide lot

The code is commit `cf3c447d`.

1. `--moe-r2 on`: the several-row MoE gate/up and down run two output rows a simdgroup. This is the form of the
   `gu_r2` and `down_r2` levers of the one-row night branch. Gate: `inkverify xident` equal to the bit at 0:500 and
   0:8190 with 2, 4 and 8 rows (`xident10`). Two mutants were seen red (`m10`, `m11`). In `inkverify steady` (3 rounds,
   dev), a 4-row pass costs 2.26 one-row steps, against 2.53 without the switch.
2. The drafter converts its weights from the mapped BF16 bytes in one host copy, and it keeps the 103 MB token table
   of its recurrent head on the host. The drafts are the same: the accepted counts of the probes `memk1` and `memk1b`
   are equal.
   - The memory probes ran on one chat prompt of 60 tokens, as dev measurements.
   - Added peak at K = 1: 0.95 GB before the change, 0.84 GB after.
   - Added peak at K = 7: 1.16 GB before the change, 0.98 GB after.

## Steps

The common flags are `--level 2 --verify exact --rows-kernels on --wide-rows on --moe-r2 on --dtype f16 --tau 0.3`.
There is one measurement per guard hold.

1. S1d, under `/usr/bin/time -l`: `inkspec ident --kinds math,code,chat --per-kind 3 --max-new 200
   --k 3,5,7,auto`.
2. Plain footprint, under `/usr/bin/time -l`: the same command with `--k none`.
3. S2d, one process per kind: `inkspec bench --kinds <kind> --per-kind 2 --skip 3 --max-new 200 --k 3,5,7,auto
   --rounds 5`.

The baseline is plain decoding with the same switches. Those switches act on several-row calls only, so the plain
path is the served one-row path of this branch. The faster one-row path of the night branch is not on this branch, so
no ratio against it is measured here.

## Decision rule

The rule is unchanged from the wide lot:

- 36 of 36 lists must equal their plain list.
- `auto` must reach at least x0.98 on chat and on code, and at least the best fixed K on math (medians).
- The added peak must be under 1.0 GB, measured as the S1d peak minus the plain-footprint peak.

## Signed prediction (this agent, 2026-12-12, before any run)

- S1d: 36 of 36 equal, probability 0.95.
- Fixed K = 3:
  - math 1.05 to 1.20 (point 1.10);
  - code 1.00 to 1.12;
  - chat 0.72 to 0.85.
- `auto`:
  - math 1.05 to 1.18 (point 1.10);
  - code 1.02 to 1.12;
  - chat 0.99 to 1.03.
- Added peak 0.85 to 1.05 GB (point 0.97). The memory rule is a coin flip.
