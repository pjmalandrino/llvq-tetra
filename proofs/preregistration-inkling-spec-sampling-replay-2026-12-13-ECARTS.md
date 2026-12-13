# Deviations from preregistration-inkling-spec-sampling-replay-2026-12-13.md

Written after the run, on 2026-12-13. The prereg itself is not edited.

1. **C2 fails its written threshold.** The prereg asked sum min(p, p) = 1 within 1e-5 on every target row. The replay,
   in f32 over 200,058 entries, reads a worst deviation of 5.8e-6 at T = 0.6, 1.7e-5 at T = 0.8 and 3.6e-5 at T = 1.0
   (*measured*). The same logits in f64 give at most 1.3e-12 (`c2-f64-check.json`, script `c2-f64-check.py`, run after
   the replay). So the overlap code is right and the threshold was set below f32 rounding of a 200,058-term sum. The
   effect on any beta is below 4e-5, three orders under the differences the journal reads. The second half of C2 (the
   recursion with every beta = 1 equals the perfect-drafter walk) passes. By the prereg's letter no verdict is given;
   the journal states what the rule would say past this control, and the operator decides.
2. **The `uv` environment.** The prereg says the launcher of the DFlash2 replay. The script carries the same PEP 723
   dependency block and runs through `uv run`, but `uv` keys its environment by script, so the environment is
   `spec-sampling-replay-0485f7475230ac43`, not the DFlash2 replay's. Same declared dependencies, resolved the same day.
3. **C3 reads five arms**, not two: the shuffled-taps run reports every arm; the pass criterion reads the two proper-q
   arms only, as written.
