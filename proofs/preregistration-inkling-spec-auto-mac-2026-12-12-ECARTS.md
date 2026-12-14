# Deviations from `preregistration-inkling-spec-auto-mac-2026-12-12.md`

## 1. One head call for the rows, and a phase split (2026-12-12 01:10, before S1b and S2b)

After the stamp and before any timed run of this lot, `Inkling::forward_rows_stacked` was changed to run the final
norm rows through the head in one call instead of one call a row (commit `cae018e8`). `inkverify xident` at 0:500 with
rows 2, 4 and 8 holds every row equal to the one-row step to the bit (`xident6`). The code under test for S1b and S2b
is therefore `cae018e8`, not `85025636`.

`LLVQ_SPEC_PHASES` was added as a measurement mode: it drains the device at three points of a fixed-K pass. It is unset
in S1b and S2b. One dev run used it (`dev4`, one math prompt, 80 tokens), and it is not a result.

The dev runs `dev3` (auto wiring, 80 tokens, one prompt a kind) and `dev4` are dev runs, not results.
