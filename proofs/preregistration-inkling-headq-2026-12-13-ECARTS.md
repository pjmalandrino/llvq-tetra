# Deviations from the prereg of the sampled card levers (2026-12-13)

The prereg `preregistration-inkling-headq-2026-12-13.md` is stamped and is not edited. Deviations are listed here.

## E1. One preflight line removed before the first submission

The job script searched the `llvq` binary for the log string `sampled phases: `. The same kind of check, a search of
the `inkrun` binary for `fold_packs`, stopped the pass-levers job 6b1eecd5cc12545d6566ee2d wrongly on the same day
(`preregistration-inkling-pass-2026-12-13-ECARTS.md`, E1). The line is removed before any submission of this job:
`llvq serve --help` is already required to name `--sampled-phases` and the five other options, and gate lines of the
job read the phases from the servers' logs. Arms, prompts, rules and predictions are unchanged.
