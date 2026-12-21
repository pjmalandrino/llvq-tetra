# Prereg sections-x1: the trellis and the table of every sectioning of the Leech code (2026-12-21)

Status: draft. Not timestamped. The operator validates the decision rule, then stamps.
Cost: $0, CPU only, no card, no job. Minutes of wall clock.
Measured code: to be written under this prereg in `ops/sections/x1_count.py`; commit recorded at stamping.
Owner: Pierre.

A timestamped prereg is no longer edited. A deviation is written in `preregistration-sections-x1-2026-12-21-ECARTS.md`.

## Question

For each way of cutting the 24 coordinates into sections, how many trellis states does each cut carry, how
wide is each section's index, and how large is its rank table?

Tetra cuts into three sections of eight and nothing else was ever counted. The answer says which sectionings
a decoder can hold in fast memory, before any error is measured.

## Setup

```bash
python ops/sections/x1_count.py --out docs/mesures/sections-x1-<date>-brut/
```

Sectionings: the equal ones `24x1, 12x2, 8x3, 6x4, 4x6, 3x8, 2x12, 1x24`, and the uneven ones `4.16.4`,
`8.16`, `12.4.8`, `8.4.4.8`.

For each, the script counts and does not assume:

1. The state bits at each cut. For a cut after the coordinate set P, the count is the rank of the Golay
   words restricted to P, plus the rank restricted to the complement, minus 12. The order of the coordinates
   is searched to minimise the largest cut, then the sum of the cuts.
2. A lower bound on that search: for each size m, the largest dimension of a subcode supported on m
   coordinates, by exhaustive enumeration of the supports.
3. The index bits a section: the 33 rank bits of the 47-bit word split in proportion to the section sizes,
   and the nearest integer widths that sum to 33.
4. The table: rows and bytes of the rank table of the largest section, two classes, `d / 2` bytes a row.
   `ops/sections/sectionbench.py::bound_for_rows` gives the exact bound for a row count.
5. The memory tier of that table on sm_80, sm_89 and sm_120, against sizes read in the vendor's
   documentation and quoted with their URL.

Output: `docs/data/sections/x1-sections.csv`, columns
`config, order, cut_pos, state_bits, section_dim, index_bits, table_rows, table_bytes, word_bits, tier_sm80, tier_sm89`.
A test fails when the file drifts from the count.

## Controls

1. Tetra is recounted: 6 state bits at cuts 8 and 16, a table of 4,096 rows and 16,384 bytes, a 47-bit word.
2. `1x24` reaches at most 9 state bits.
3. The searched order of each sectioning meets the lower bound of item 2 at every one of its cuts, or the
   journal says which cut does not and by how many bits.
4. The 4,096 Golay words have the weights 1, 759, 2576, 759, 1.

If a control fails, no number is published.

## What gets published, and what does not get compared

Published: the CSV, the figure of state bits by cut, the figure of table bytes against the largest section
with the cache sizes of each card.

Not compared: a table size is not a speed. No sectioning is called slower from this file alone.

## Decision rule

| result for a sectioning | reading |
|---|---|
| table of the largest section within 65,536 bytes | fits the L1 left at the served tile on sm_89; goes to X3 |
| table above 65,536 bytes and within the L2 of the target card | L2 resident; goes to X3, flagged |
| table above the L2 of the target card | bounded: not carried to X3 or X5 |
| otherwise | not settled, operator decision |

65,536 bytes is the L1 left by six 64-block tiles of the 102,400 bytes of an SM (*measured*,
`docs/mesures/tile-sweep-2026-09-09.txt`). The target card is the RTX 4060 Ti 16 GB.

## Signed prediction

State bits at the cuts, by the rule above and the weight hierarchy of the Golay code (8, 12, 14, 15, 16, 18,
19, 20, 21, 22, 23, 24, quoted from memory):

| config | state bits at its cuts |
|---|---|
| 12x2 | 8 |
| 8x3 | 6, 6 |
| 6x4 | 6, 8, 6 |
| 4x6 | 4, 6, 8, 6, 4 |
| 3x8 | 3, 6, 7, 8, 7, 6, 3 |
| 2x12 | 2, 4, 6, 6, 8, 8, 8, 6, 6, 4, 2 |
| 4.16.4 | 4, 4 |
| 8.16 | 6 |

Table bytes of the largest section, from `2^(1.375 d)` rows: about 180 at d = 4, 1.8 KiB at 6, 16 KiB at 8,
1.1 MiB at 12, 64 MiB at 16. Only `8x3` and `24x1` give integer index widths.

Known flaw: the weight hierarchy is from memory, and the state counts were computed by hand for one family
of orders. The 1.375 bits a coordinate ignore how the class bits are threaded between sections.
