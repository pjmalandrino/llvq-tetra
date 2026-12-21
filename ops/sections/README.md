# ops/sections: the common bench of the sectioning study

`sectionbench.py` searches, exactly, the nearest point of a sub-codebook of the Leech lattice cut into
sections. Tetra is the member with three sections of eight. The module takes any partition of the 24
coordinates and one bound per section and class.

It needs Python 3.10 or later and numpy. No GPU, no Mac.

```bash
python ops/sections/test_sectionbench.py                                   # the gates, 11 tests, under a minute
python ops/sections/x2_gauss.py --config 6x4 --dry-run                     # builds the codebooks, reads no error
python ops/sections/x0_calibrate.py --workers 4 --out /tmp/x0              # Tetra at 0.0851, about 1 min
```

## Defining a codebook

```python
import sectionbench as sb

# Two sections of twelve, the 2^16 cheapest rank vectors of each class in both.
order = list(range(24))                       # the coordinate order is the job of X1
rows = [sb.bound_for_rows(12, 1 << 16, q) for q in (0, 1)]
book = sb.Codebook([sb.Section(tuple(order[:12]), tuple(rows)),
                    sb.Section(tuple(order[12:]), tuple(rows))])
print(book.bits())                            # exact bits a block, the gain bit not counted

t = book.encode(x, factors=(0.86, 0.93, 1.00, 1.07, 1.14, 1.21, 1.28)).max(axis=1)
c = sb.fit_gain_centroids(np.linalg.norm(x_train, axis=1))
mse_dim = sb.block_sq_error(x, t, c, "norm") / 24
```

A `Bound(level, cut)` keeps the rank vectors below `level`, and those at `level` up to `cut` in
lexicographic order. `bound_for_rows(d, n, q)` returns the bound that keeps exactly the `n` cheapest of
class `q`; `q = None` ranks both classes together, as Tetra's middle section does.

A split rarely lands on 47 bits. Read two budgets on either side and interpolate, and say so.

## What a comparison must hold constant

Read Tetra and the split on the same blocks, with the same scales and the same gain rule, and publish
the paired difference with its standard error. `x0_calibrate.py` is the model to copy.

## Cost

Tetra takes 0.4 s for 256 blocks at one scale on one core. Two sections of twelve in natural order, the
example above, take 1.5 s for 64 blocks at one scale, close to an hour for 20,000 blocks at seven scales. The time grows with the number of distinct
Golay patterns a section sees, up to 4,096 for a section of 24, and with its level.

## Checking against the Rust decoder

`docs/mesures/sections-x0-2026-12-21-brut/rustpts-main.rs` prints points decoded by `Tetra::decode`.
Built against `llvq-search`, its output goes to `test_sectionbench.py --rust-points <file>`.

## The four experiments and their preregs

| experiment | owner | prereg | starts from |
|---|---|---|---|
| X1, counting | Pierre | `proofs/preregistration-sections-x1-2026-12-21.md` | `sectionbench.py` (`golay_words`, `bound_for_rows`, `sextet_order`) |
| X2, Gaussian error | Simon | `proofs/preregistration-sections-x2-2026-12-21.md` | `x2_gauss.py`, ready to run |
| X3 and X4, decode and encode cost | Pierre | `proofs/preregistration-sections-x3x4-2026-12-21.md` | `llvq-search/src/tetra/`, the tables of X1 |
| X5, real weights | Simon | `proofs/preregistration-sections-x5-2026-12-21.md` | `llvq-bench/src/bin/e8gptq.rs`, data from the operator |

The four preregs are drafts. No measurement of an experiment starts before the operator has validated its
decision rule and stamped the file. A dry run and the tests are not measurements.

A run leaves five pieces: the stamped prereg, the raw output with `files.sha256`, the journal from
`docs/templates/journal.md`, the CSV under `docs/data/sections/`, and the code. X0, the calibration of the
bench, is the worked example: `docs/mesures/sections-x0-2026-12-21.txt`.

`sextet_order()` is the coordinate order X2 uses: six tetrads of a sextet that refines Tetra's trio, so cuts
every 4, 8 and 12 positions fall on tetrads, octads and halves. It is not claimed to be the best order for
sections of 2, 3 or 6; finding that is X1.
