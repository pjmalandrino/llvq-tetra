# Deviations from the prereg of the several-row step on the Mac (2026-12-11)

The stamped prereg is `preregistration-inkling-verif-lignes-2026-12-11.md` (sha256 e14da31f...). It is not edited.

1. Step 4 split in two runs, on the coordinator's order (2026-12-11, 22:30): `verify --ctx 500` first, G2 and G3
   computed on it, then `verify --ctx 4000`. Same protocol, same binary, one process each. The gates read N = 500
   only, as written.
2. Second lean level, on the coordinator's standing order "if G2 fails, go after the 48 host routing syncs and the
   repeat_kv copies under the same identity gate, and remeasure". Diag at N = 500 (3 rounds) read c_lean(4) = 2.64
   before step 4 ran, so the code was written while step 4 ran on a copy of the stamped binary. Two switches, each
   off by default: `layers::set_rows_device_routing` (the routing of a several-row call stays on the device, top 8 by
   the glue's `top8` per row, experts by the one-row routed path, no read back) and `layers::set_grouped_rows` (the
   scores of the query heads of one key-value head as one matrix, no `repeat_kv` copy). `inkverify --level 2` turns
   both on with the three lean switches. Level 2 goes through the same G1 (`ident --level 2`), a mutant of each
   switch, then `verify --level 2` at N = 500 with the same protocol. G2 and G3 are read on the level that is
   reported, and the journal gives both levels.
3. Level 2 as first written (device routing plus grouped scores with no row bound) failed `ident --level 2`: the
   8-row calls differed at 500 and at 2000:2500 (every word, max 0.0056, same first maximum), 2 to 4 rows equal
   (`ident2.log`). Diag (`diag2.log`, 3 rounds, a loaded machine) put the difference on the grouped scores, and
   showed the per-row device routing slower than the host routing at 4 and 8 rows. Cause: candle's GEMM picks its
   32 x 32 tile for every product under 16 rows and a wider one from 16, and the grouped product of 8 rows has
   24. Fix: the grouped scores run in pieces of at most 15 / 3 = 5 rows, and only for calls under 16 rows, so every
   product stays on the one tile. The device routing moved to a level 3, not measured further. Level 2 is now the
   level-1 switches plus the grouped scores; it passed `ident --level 2 --rows 2,3,4,5,6,8` on the 3 windows
   (`ident2b.log`, 9,408 products read in place). The failed first form stands as its mutant: a grouped product
   with a different tile is seen red by `ident`.
