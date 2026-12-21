# Deviations from prereg DOCJEPA-E (2026-12-20)

The stamped file is `preregistration-docjepa-e2e-2026-12-20.md`. Raw report and log of the run:
`docs/mesures/docjepa-e2e-2026-12-21.{json,txt}`. The run used `ops/docjepa/e2e.py` and `run-mac.sh` as stamped,
unchanged.

1. **Who stamped.** The prereg says the operator stamps the file. The operator told the session to do it; the
   session ran `ots stamp` on the Mac at 22:16 on 2026-12-20, before the full run started at 22:17. The Bitcoin
   attestation was added by `ots upgrade` after the run.
2. **A timing probe before the stamp.** The smoke epoch has 6 steps, too few to project a duration. The session ran
   24 training steps of `jepa` and of `bi` on shuffled train questions, and one scoring pass over the validation
   split with untrained weights, to time them. The probe never read the test split, printed no ranking number, and
   its script is not in the repository. Measured: 15 s and 12 s for 24 steps, 11 s for the validation pass.
3. **One comparison outside the prereg.** `bi` minus Laya fine-tuned was computed after the run from the stored
   per-question rows, with the same `paired` function: -0.2 [-3.2, +3.0] on seed 0, -1.0 and -1.9 on seeds 1 and 2.
   It is exploratory and decides nothing in tables K and M.

Nothing else differs: bench, arms, grid, seeds, stopping rule and decision tables are those of the stamped file.
