# Prereg sections-x5: the surviving sectionings against Tetra inside the same GPTQ loop (2026-12-21)

Status: draft. Not timestamped. The operator validates the decision rule, then stamps.
Cost: $0, CPU only, no card, no job. About 25 min a run (`e8gptq` took 24 min on the same data).
Measured code: to be written under this prereg, on the model of `llvq-bench/src/bin/e8gptq.rs`; commit
recorded at stamping.
Owner: Simon. Depends on X2, which names the configurations, and on data the operator exports.

A timestamped prereg is no longer edited. A deviation is written in `preregistration-sections-x5-2026-12-21-ECARTS.md`.

## Question

On real rotated weights and inside the production loop, does each sectioning that X2 carried keep the error
ratio to Tetra that the Gaussian source gave it?

## Setup

```bash
cargo run --release -p llvq-bench --features archive,fast-linalg --bin sectionsgptq -- \
  <h.f64le> <rows.f64le> <n> <rows> <config> <damping> <c0> <c1>
```

Data: the v64 arm of `docs/data/tetra-diag-4b-2026-09-18`, 10 cells and 40 rows, rotated basis. The arrays
are not in the repository; the operator exports them and their sha256 are checked against `outputs.sha256`.

Loop: the configuration of `proofs/preregistration-e8-etape1bis-2026-09-18.md` section 2, unchanged.
Arm A: `TetraShapeGain` with the cell's centroids. Arm B: the sectioning, as a `BlockQuantizer`, at the two
row budgets of `rows_around`, interpolated to Tetra's rate.

Output: `docs/data/sections/x5-gptq.csv`, columns `config, family, row, bits_weight, err, err_weighted,
err_iso, arm`.

## Controls

1. The two arms put their error in the same place: their ratios to the isotropic error differ by less than 0.05.
2. Arm A reproduces the pooled weighted error of `docs/mesures/e8-etape1bis-2026-09-18.txt`, 6.5702e-1,
   within 1 %.
3. The sha256 of both input arrays match the manifest.

If a control fails, the primary is not read.

## What gets published, and what does not get compared

Published: the weighted error ratio B over A at equal rate, pooled and by family of matrices.

Not compared: this is a local activation metric over one projection. It is not the model's loss, perplexity
or MMLU, and no model claim is drawn from it.

## Decision rule

With J the weighted ratio B over A at equal rate, pooled, and G the Gaussian ratio X2 read for the same
configuration:

| result | reading |
|---|---|
| J within 0.03 of G | the Gaussian reading holds on real weights |
| J below G by more than 0.03 | real weights favour the sectioning; operator decides on a card run |
| J above G by more than 0.03 | real weights penalise the sectioning; the Gaussian figure is not carried to the paper as its error |
| the four families disagree in sign | not settled, operator decision |

The 0.03 margin is a proposal of this draft.

## Signed prediction

J equals G within 0.03 for every configuration. Rotated blocks of the 4B have kurtosis 3.01, and the E8
arm landed 0.056 above its Gaussian prediction on the same data.

Known flaw: one model, one calibration draw, 40 rows. A sectioning whose sections are not unions of tetrads
was never run through the loop.
