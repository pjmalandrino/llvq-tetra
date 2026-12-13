# Deviations from the prereg of the pass levers (2026-12-13)

The prereg `preregistration-inkling-pass-2026-12-13.md` is stamped and is not edited. Deviations are listed here.

## E1. The first submission stopped at its own preflight and measured nothing

Job 6b1eecd5cc12545d6566ee2d (L40S, image f6e87fc5) ran 31 seconds, after 1,774 seconds of scheduling that are not
billed, and stopped with "this inkrun has no --fold-packs". `llvq serve --help` in the same image named both new
options, so the image was the right one. The stopped check searched the `inkrun` binary for the string `fold_packs`,
which is not how the option is tested elsewhere. No server started and no figure was read.

The job script now asks `inkrun` for its usage and looks for `--fold-packs` there. Nothing else changes: same arms,
same prompts, same rules, same predictions. Cost of the stopped job: about $0.02 (*computed*, 31 s at 1.80 $/h).

## E2. The second submission stopped at the same preflight line, for a fault of the correction

Job 6b1ef42ecc12545d6566faed ran 20 seconds after 903 seconds of scheduling and stopped with the same message.
The correction of E1 piped `inkrun usage` into `grep`: `inkrun` exits non-zero after printing its usage, and the job
runs under `pipefail`, so the pipe reported that exit whatever `grep` found. The check now captures the usage first,
as the script already did for `llvq serve --help`, and prints the first bytes of what it read if the option is
missing. No server started and no figure was read. Cost: about $0.01 (*computed*, 20 s at 1.80 $/h). Nothing else
changes.
