# Deviations from the prereg of the pass levers (2026-12-13)

The prereg `preregistration-inkling-pass-2026-12-13.md` is stamped and is not edited. Deviations are listed here.

## E1. The first submission stopped at its own preflight and measured nothing

Job 6b1eecd5cc12545d6566ee2d (L40S, image f6e87fc5) ran 31 seconds, after 1,774 seconds of scheduling that are not
billed, and stopped with "this inkrun has no --fold-packs". `llvq serve --help` in the same image named both new
options, so the image was the right one. The stopped check searched the `inkrun` binary for the string `fold_packs`,
which is not how the option is tested elsewhere. No server started and no figure was read.

The job script now asks `inkrun` for its usage and looks for `--fold-packs` there. Nothing else changes: same arms,
same prompts, same rules, same predictions. Cost of the stopped job: about $0.02 (*computed*, 31 s at 1.80 $/h).
