# Deviations from the prereg of the tree-ordered glue sums (2026-12-13)

The prereg `preregistration-inkling-liaison-2026-12-13.md` is stamped and is not edited. Deviations are listed here.

## E1. The first launch was refused before submission

`ops/run.py bench` accepts only the L40S unless `--any-flavor` is passed, and the job script named `l4x1` without it.
The launch was refused on the Mac; no job was created and nothing was billed. The script now passes `--any-flavor`,
as `ops/jobs/inkling-l4-base.sh` does. Every figure of this job is an L4 figure and is stated as such; its baseline
is the L4 job 6b1f1d9483f78225c4a36194. Arms, rules and predictions are unchanged.
