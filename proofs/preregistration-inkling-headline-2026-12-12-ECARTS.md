# Deviations from the headline prereg (preregistration-inkling-headline-2026-12-12.md)

## 1. Card: L4 instead of L40S (2026-12-12, at submission)

The l40sx1 job 6b1ca4b283f78225c49f79bd was cancelled before it started: no L40S capacity. The same script ran on
l4x1 (6b1ca4b6cc12545d6563ce69), image of commit bd4f2eb1 (Space revision 4fb10375). The predictions were written for
L4 numbers, so they are read as written; no L40S number exists.

## 2. Job cut by the credit (2026-12-12, during step mem-q8five)

The Hugging Face prepaid credit ran out; the job was cancelled during `mem-q8five`, after `spec-base` (exit 01:45:32
UTC) and `spec-q8five` (exit 01:52:36). Measured: preflight, both spec runs (gate green in both). Not measured:
mem-q8five, mem-base (the peak with the drafter at 2,000 tokens), rows-base and rows-q8five (s4, s8). The predictions
on those quantities stay open; they are read on the rerun, not re-signed.

## 3. One timed round

SPEC_ROUNDS=1 as the script states: each spec cell is one timed round, with no range. The decision rule is read on
those single values and marked so in `docs/mesures/inkling-nuit-cuda-2026-12-12.txt`.
