# Deviation 5 to the prereg of the Inkling 2 Mini size ladder, 2026-12-05

Written at 16:30, after every rung of ladders A and B and seven of the eight unsloth files were read. This one is
after the fact, and it is on the windows of the curve.

unsloth's UD-Q4_K_XL, 17.630 GB, reads 98.19 % of top-1 agreement. Our largest rung, `k28`, 17.585 GB, reads
96.28 %: native experts on every layer, and the two tables in int4 g64. That rung is the `tables_only` arm of
2026-11-22, so its whole loss is the tables. Above 14 GB the prereg's ladder spends bytes on expert layers that
cost almost nothing (0.0013 KL a GB for layers 20 to 23 from int4 to FP8) and never gives the tables back.

The operator asked on 2026-12-05 for the configuration that serves us best on the graph, which is not for a paper.
Two rungs are added, with the tables in BF16 as shipped, 1.332 GB more than in int4 g64 (*computed*):

- `t18`: the experts of `b18` (lattice on layers 0 to 5, int4 on 20 to 23, native elsewhere), BF16 tables.
- `t24`: the experts of `k24` (int4 on 20 to 23, native elsewhere), BF16 tables.

They are reported apart from ladders A and B, and the journal says they were chosen after reading the curve.
