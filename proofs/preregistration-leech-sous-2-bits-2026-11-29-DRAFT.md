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

Six encodes of Qwen3-4B on the operator's Mac (M3 Max, 64 GB, Metal, `--features metal,fast-linalg`, $0), run by
`ops/lowrate-encode.sh`, the recipe of the base of 2026-09-18 with two changes: every one of the 252 projections is in
the lattice (`LLVQ_INT4_TYPES` unset), and the codebook is the arm's.

```text
LLVQ_MODEL=Qwen/Qwen3-4B LLVQ_CALIB=dclm-edu  smoke 64 2048 12 4096 metal nogs <codebook> 999 rot
```

| arm | codebook | points a block | bits a block | b/weight, projections | Gaussian MSE, shipped rule |
|---|---|---|---|---|---|
| R20 | `leech1c12` | ball m <= 12, 1 gain bit | 48 | 2.000 | 0.078 (the paper's Table 3) |
| R15 | `leech1c6` | ball m <= 6, 1 gain bit | 37 | 1.542 | 0.1512 |
| R12 | `leech0c4` | ball m <= 4, no gain bit | 29 | 1.208 | 0.2352 |
| R10 | `leech0c3` | ball m <= 3, no gain bit | 25 | 1.042 | 0.3085 |
| R10s | `leech0c3`, `LLVQ_GAIN_SCALE=0.86` | the same points | 25 | 1.042 | 0.2864 (rows) |
| R07 | `leech0c2` | shell 2 alone, no gain bit | 18 | 0.750 | 0.4557 |

The rate is the one the file pays: a ball's index takes a whole number of bits a block, which is what `smoke`
reports and the artifact writes (*computed*, locked by `llvq-search/tests/ball_rates.rs`). The ideal rates, the
logarithm of the point counts, are 1.508, 1.193, 1.001 and 0.733. The Gaussian figures of R15 to R07 are *measured*
on synthetic blocks, one seed ([leech-sous-2-bits-gauss](../docs/mesures/leech-sous-2-bits-gauss-2026-11-29.txt)).
No row scale is trained, no int4 swap is made, and the embedding is not quantized in the reading.

R10s moves one mechanism against R10. The encoder rounds the block norm and does not shrink the block toward its
projection (`fit_gain_centroids`, read on 2026-11-29); on Gaussian rows through the production quantizer the best
multiplier of the centroids at this code is 0.86, 6.8 % less error (*measured*, same journal). Whether that helps a
model under GPTQ's feedback is what the pair reads.

## What is read

1. In each run, the perplexity of the checkpoint and of the encoded model on WikiText-2 test, 12 windows of 4,096,
   f32, and their ratio r. This is the protocol of every perplexity in `docs/ETAT.md`.
2. 2. Two rates, both named wherever one is quoted: the bits a block of the table above over 24, and the effective
   rate `smoke` reports, which counts the tails. On the 4B the tails are 0.47 % of the projection weights and are f32
   on disk, so the reported rate is expected about 0.15 b/weight above the table (*computed*); at 1 bit that is 15 %
   of the file, where it was 7 % at 2 bits. The whole-model b/param is *computed* with the embedding of the sealed
   files (int4 g64).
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
- R10s against R10: r lower by 3 to 15 %: 0.6. Higher: 0.15.
- R07: collapsed by the rule's last line, or r above 6: 0.8.
- The six runs end on DONE: 0.7. The encoder has never run a shell cap under 12 on a model.

If these hold, the base method without gradient loses to the published factorization at 1 bit, and its 1.5-bit point
sits near that method's 1-bit point. The campaign is worth its cost because the slope it reads decides the next
lead, whichever way it falls.

## Cost

$0: the Mac encoded the 4B in 2 h 27 with Tetra and in 4 h 01 with the ball at 2 bits (*measured*,
[tetra-4b](../docs/mesures/tetra-4b-2026-09-06.txt)). Six arms are *estimated* at about 24 hours of that machine, one
after the other, at the ball's 4 hours an arm. A lower shell cap did not make the encode faster in the rehearsal: one
block of the 0.6B on four shared CPU cores took 202 s at cap 12 and 207 to 306 s at caps 2 to 6 (*measured*, a
rehearsal, not a timing of the object). On a card the same arm costs $3.55 and 77 minutes (*measured* at 2 bits,
`docs/data/jobs.csv`, 2026-11-13).

## Open points, to close before the stamp

- The operator's thresholds for the rule, and whether R07 is worth its four hours of the Mac.
- NanoQuant's figures were read through a summary of the paper's page, not verbatim. They are read again in the
  paper before the stamp.
- Done on 2026-11-29: `smoke` goes end to end on the CPU at caps 12, 6, 4, 3 and 2 on blocks of the 0.6B, and a
  cap-3 artifact reloads, seals and reads the same perplexity as the in-memory model (a rehearsal; its perplexities
  are not readings). Left: the same rehearsal on the Mac under Metal, through `ops/lowrate-encode.sh --rehearsal`.
