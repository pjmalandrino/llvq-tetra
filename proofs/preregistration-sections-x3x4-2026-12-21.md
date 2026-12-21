# Prereg sections-x3x4: decode and encode cost of the sectionings, as ratios to Tetra (2026-12-21)

Status: draft. Not timestamped. The operator validates the decision rule, then stamps.
Cost: $0, CPU only, no card, no job. Minutes a configuration.
Measured code: to be written under this prereg in `llvq-bench` (feature `archive`); commit recorded at stamping.
Owner: Pierre. Depends on X1 (tables, orders) and on the encoder of X2.

A timestamped prereg is no longer edited. A deviation is written in `preregistration-sections-x3x4-2026-12-21-ECARTS.md`.

## Question

Against Tetra on the same machine, how much does a block cost to decode (X3) and to encode (X4) under each
sectioning that X1 did not bound?

## Setup

```bash
cargo run --release -p llvq-bench --features archive --bin sectionsbench -- <config> <n_blocks> <rounds>
```

One process times Tetra and the sectioning in alternating rounds, at least five rounds, on the same 100,000
words. A decoder is a reference scalar decoder: split the word, read the Golay bits, read one table row a
section, form the 24 integers. No SIMD and no GPU.

The words of a sectioning come from its exact encoder on N(0,1) blocks. X4 times the reference encoder of
`llvq_search::tetra` against the exact search of the sectioning, and reports both.

Output: `docs/data/sections/x3-decode.csv` (`config, machine, round, n_blocks, ns_block, ns_block_tetra,
table_reads, table_bytes`) and `x4-encode.csv` (`config, machine, round, n_blocks, us_block, us_block_tetra`).

## Controls

1. Each decoder returns exactly the point its encoder chose, on every word.
2. The reference Tetra decoder returns what `Tetra::decode` returns, on every word.
3. The process pins one core, and the load average before the run is in the raw output.

If a control fails, no number is published.

## What gets published, and what does not get compared

Published: the median over rounds of the ratio to Tetra, with the range formed round by round; the table
reads a block, which do not depend on the machine.

Not compared: an absolute time across machines; a CPU ratio with a GPU ratio. A CPU decoder does not see the
shared memory an SM divides between the tile and the tables.

## Decision rule

With R the median decode ratio to Tetra and [lo, hi] its range over rounds:

| result | reading |
|---|---|
| hi < 0.95 | decodes faster than Tetra on CPU |
| lo > 1.05 | decodes slower than Tetra on CPU |
| otherwise | equal within noise |

No sectioning is stopped by X3 or X4 alone. They place each one on the cost axis of the fidelity and cost
plane; the operator reads the plane with X2.

## Signed prediction

Decode: R grows with the number of sections, one table read a section. `12x2` reads 2 rows of a 1.1 MiB
table and is predicted slower than Tetra, R in [1.1, 2.5], because the table leaves the L1 of a CPU.
`6x4` and `4x6` are predicted within [0.9, 1.3].

Known flaw: no decoder other than Tetra's exists, so the ranges are judgement. CPU cache sizes differ from a
GPU's, which is why the ratio is not carried to the card.
