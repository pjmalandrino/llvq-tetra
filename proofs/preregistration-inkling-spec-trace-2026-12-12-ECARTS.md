# Deviations from the spec-trace prereg (preregistration-inkling-spec-trace-2026-12-12.md)

## 1. One replay outlier set aside (2026-12-12, before the rule was chosen)

The replay reproduces w3 and w5 at a median error of 1.2 %. One cell, gsm8k-test-0000 w3, reads -45.8 %: it is the
first speculative run of the process, and its measured time holds the NVRTC compile and warmup of the rows kernels.
The 4 % rule is read on the median, as written; that cell is reported and not used to fit.

## 2. q8+five instead of q8+best for the second rows configuration

Phase 2 dropped down2 and gu2 (nuit-final job), so the second configuration timed is `--attn-q8 on --p1 five`, as
the prereg's setup line states. Noted for the readers of the rows-wide and nuit-final preregs, which name q8+best.
