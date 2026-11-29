# Prereg DRAFT: the Leech ball under 2 bits a weight on the Qwen3-4B, quality first (2026-11-29)

DRAFT, not timestamped. Nothing is measured on a model before the operator has set the thresholds of the rule, the
open points at the end are closed, and this file is stamped under its final name.

## Why

Two published methods go under 1 bit a weight by factoring each matrix into binary factors and tuning them by
gradient: LittleBit (arXiv 2506.13771) and NanoQuant (arXiv 2602.06694), the second on Qwen3 from 0.6B to 14B. We
have never encoded a model under 2 bits. This campaign reads where the base method stands there: the Leech ball of
the source paper, GPTQ, no gradient, no Tetra. The readable format (a short Tetra word) is a second campaign and is
not part of this one.

## Object

Five encodes of Qwen3-4B, one job each through `ops/run.py` with `--features fast-linalg`, the recipe of the base of
2026-09-18 with two changes: every one of the 252 projections is in the lattice (`LLVQ_INT4_TYPES` unset), and the
codebook is the arm's.

```text
LLVQ_MODEL=Qwen/Qwen3-4B LLVQ_CALIB=dclm-edu  smoke 64 2048 12 4096 cuda nogs <codebook> 999 rot
```

| arm | codebook | points a block | b/weight on the projections | Gaussian MSE, shipped gain rule |
|---|---|---|---|---|
| R20 | `leech1c12` | ball m <= 12, 1 gain bit | 2.000 | 0.078 (the paper's Table 3) |
| R15 | `leech1c6` | ball m <= 6, 1 gain bit | 1.508 | 0.1527 |
| R12 | `leech0c4` | ball m <= 4, no gain bit | 1.193 | 0.2346 |
| R10 | `leech0c3` | ball m <= 3, no gain bit | 1.001 | 0.3093 |
| R07 | `leech0c2` | shell 2 alone, no gain bit | 0.733 | 0.4563 |

The rates are *computed* from the shell cardinalities. The Gaussian figures of R15 to R07 are *measured* on
2026-11-29 on 2,500 synthetic blocks with the bench's search (`llvq-bench`, one seed), outside any journal yet. No row
scale is trained, no int4 swap is made, and the embedding is not quantized in the reading.

## What is read

1. In each run, the perplexity of the checkpoint and of the encoded model on WikiText-2 test, 12 windows of 4,096,
   f32, and their ratio r. This is the protocol of every perplexity in `docs/ETAT.md`.
2. The rate of the projections as the run reports it, and the whole-model b/param *computed* with the embedding of
   the sealed files (int4 g64), tails counted.
3. Nothing on a card's memory and nothing on throughput: these codes have no layout a kernel reads, and no figure of
   VRAM is given for them. No MMLU: this stage reads perplexity only.

## Rule

The thresholds below are proposals. The operator sets them before the stamp.

- R20 reads outside 1.385 +- 15 % (the published 4B, `docs/fiche-4b.md`, calibration sigma 5.2 %): the instrument
  or the recipe is not the one assumed, and no other arm is read until the cause is known.
- r(R15) <= 1.30: the size-up bet is opened by its own prereg, the 14B at 1.5 bits against the sealed 8B in the same
  memory, on MMLU.
- r(R15) > 1.30 and r(R10) <= 1.81 (NanoQuant's ratio on Qwen3-4B at 1 bit, 14.29 against 7.89 in its own protocol):
  the base method holds against the published factorization at 1 bit and not at the size-up bet; the curve is
  written up as a map, and the next lead is which matrices keep their bits.
- r(R15) > 1.30 and r(R10) > 1.81: the base method without gradient is behind at 1 bit and is no sweet spot at 1.5.
  The result goes to the operator, who decides between a recalibration by gradient, a bit allocation by matrix, and
  closing the lead.
- Otherwise (an arm that does not finish, a perplexity that is not finite or above 1,000): the arm is reported as
  collapsed with its log, and the rule applies to the arms that remain.

A kill is the operator's decision. The comparison with NanoQuant is a ratio against each side's own checkpoint
perplexity, in two protocols that differ (2,048 against 4,096 tokens, their calibration on WikiText-2 itself), and is
labelled so wherever it is quoted.

## Signed predictions

A first-order model: the log of r grows as the Gaussian error of the code, from r = 1.385 at 2 bits.

- R20: r in [1.25, 1.55].
- R15: r in [1.7, 2.6], centre 1.9. r <= 1.30: 0.05.
- R12: r in [2.3, 5], centre 2.7.
- R10: r in [3, 10], centre 3.6. r <= 1.81: 0.05.
- R07: collapsed by the rule's last line, or r above 6: 0.8.
- The five jobs end on DONE: 0.7. The encoder has never run a shell cap under 12 on a model.

If these hold, the base method without gradient loses to the published factorization at 1 bit, and its 1.5-bit point
sits near that method's 1-bit point. The campaign is worth its cost because the slope it reads decides the next
lead, whichever way it falls.

## Cost

Five encodes at $3.55 and 77 minutes each on `rtx-pro-6000` (*measured* on the same recipe at 2 bits,
`docs/data/jobs.csv`, 2026-11-13): $17.75, *estimated*. Cap: $20. A lower shell cap searches fewer classes, so an arm
should not cost more than the 2-bit one; this is not measured.

## Open points, to close before the stamp

- The operator's thresholds for the rule, and whether R07 is worth its $3.55.
- NanoQuant's figures were read through a summary of the paper's page, not verbatim. They are read again in the
  paper before the stamp.
- Whether the fit of the gain centroids already shrinks the block at a low rate. On synthetic blocks a global shrink
  at zero bits takes a short Tetra word at 1 bit from 0.351 to 0.321 (*measured*, 2026-11-29); if the encoder does not
  shrink, one more arm with `LLVQ_GAIN_SCALE` is added to R10, and the A/B moves that one mechanism.
- The job script, and one dry run of `smoke` with `leech0c3` on three blocks of the 0.6B at $0, to see the encoder
  accept the cap before a paid job meets it.
