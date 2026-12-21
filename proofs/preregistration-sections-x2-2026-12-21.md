# Prereg sections-x2: Gaussian error of five equal sectionings against Tetra at 48 bits (2026-12-21)

Status: draft. Not timestamped. The operator validates the decision rule, then stamps.
Cost: $0, CPU only, no card, no job. Estimated one to two CPU-hours a configuration and seed; `12x2` the longest.
Measured code: `ops/sections/sectionbench.py`, `ops/sections/x2_gauss.py`, branch `papier/sections`; commit
recorded at stamping.
Owner: Simon.

A timestamped prereg is no longer edited. A deviation is written in `preregistration-sections-x2-2026-12-21-ECARTS.md`.

## Question

At 48 bits a block, by how many dB does each equal sectioning of the Leech code sit from Tetra on a Gaussian
source?

Only three sections of eight were ever encoded. The answer ranks the sectionings on fidelity and names the
ones carried to real weights.

## Setup

```bash
for c in 12x2 8x3 6x4 4x6 3x8 2x12; do for s in 1 2; do
  python ops/sections/x2_gauss.py --config $c --seed $s --blocks 20000 --train 4000 --workers 6 \
    --out docs/mesures/sections-x2-<date>-brut/
done; done
```

Single variable: the codebook. Everything else is shared by the two arms of a run.

- Source: N(0,1) blocks from `numpy.random.default_rng(seed)`, 20,000 a seed; the first 4,000 fit two Lloyd
  gain centroids on block norms, the other 16,000 are read.
- Reference arm: the served Tetra codebook, `sectionbench.tetra_sections()`, 47 bits.
- Split arm: `k = 24 / d` sections of `d` coordinates cut from `sectionbench.sextet_order()`, each holding the
  `n` cheapest rank vectors of each class. `rows_around(d)` gives the two budgets on either side of 47 bits;
  the result is interpolated linearly in bits to 47, and the arm reports 48 with the gain bit.
- Search: exact at each of the seven scales `ALPHA |x| / sqrt(24)` times 0.86, 0.93, 1.00, 1.07, 1.14, 1.21,
  1.28; the largest `<x, y> / |y|` wins.
- Gain: one bit, the served norm rule. Error: MSE a dimension of `gain * y / |y|`.

`8x3` is in the list as a control arm: three sections of eight with a row budget a class, against Tetra,
whose middle section ranks both classes together.

## Controls

1. `python ops/sections/test_sectionbench.py` prints `test result: 11 passed`.
2. The Tetra arm of every run reads 0.0851 within 1 % (X0 read 0.08507, `docs/mesures/sections-x0-2026-12-21.txt`).
3. The two budgets of every configuration bracket 47 bits, less than half a bit apart.
4. The two seeds of a configuration agree within two paired standard errors of their difference.

If a control fails, no number is published for that configuration.

## What gets published, and what does not get compared

Published: for each configuration and seed, the dB against Tetra at 48 bits with its paired standard error;
the figure of dB against the number of sections, with the ball at -0.375 dB and the bound at -0.60 dB.

Not compared: a Gaussian dB is not a model result. Under about 0.4 dB a codebook change has not carried its
sign to perplexity (`docs/CERVEAU.md` Q4). No MMLU or perplexity is predicted from this file.

## Decision rule

With D the dB against Tetra at 48 bits and SE its paired standard error, on both seeds:

| result | reading | next |
|---|---|---|
| D + 2 SE < 0 on both seeds | better than Tetra | X5 |
| D - 2 SE > +0.10 on both seeds | bounded on fidelity | stops here, unless X1 or X3 gives it a decode advantage |
| neither | equal to Tetra within noise, or worse by under 0.10 dB | X5 |
| the two seeds fall in different rows | not settled, operator decision | |

The 0.10 dB margin is a proposal of this draft.

## Signed prediction

| config | D, dB against Tetra | range |
|---|---|---|
| 12x2 | -0.10 | [-0.20, 0.00] |
| 8x3, control | 0.00 | [-0.03, +0.03] |
| 6x4 | +0.10 | [0.00, +0.25] |
| 4x6 | +0.25 | [+0.05, +0.50] |
| 3x8 | +0.40 | [+0.15, +0.80] |
| 2x12 | +0.70 | [+0.30, +1.30] |

Rationale: each section has its own cap. Three caps cost Tetra about 0.30 dB against one shared budget
(*measured*, `docs/mesures/innovation-tetra-v2-forme-2026-11-11.txt`), so fewer sections should recover part
of it and more sections should lose more.

Known flaw: the trend rests on one measured point. The sextet order is not the order X1 will find best, and
a section that is not a union of tetrads sees more Golay patterns, which this model ignores.
