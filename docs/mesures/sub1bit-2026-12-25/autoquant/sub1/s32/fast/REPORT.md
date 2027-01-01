# A faster price pass: report (2027-01-01, 03:20)

## Verdict
**The target is not met. Expect about 1.2 to 1.6 times faster with the same tables, not 2.5.**

| | S1 | L | lock held | label |
|---|---|---|---|---|
| 2026-12-30 | 6,054 s | 326 s | 6,477 s with R | *measured* |
| new pass, same tables (q+k top level on demand) | 3,850 to 5,060 s | 326 s | 4,180 to 5,390 s, R dropped (S3ROB never opens it) | *estimated* |
| the same with 8 price windows, tables move | 2,600 to 3,420 s | 326 s | 2,930 to 3,750 s | *estimated* |

REP comes on top and is unchanged: 550 to 650 s on CPU (fit 428 and 528 s, about 15 s a price window, *measured* in `M2/lr*.txt`).
No GPU clock of the new pass exists. The range comes from `estimate.py`: two busy resources, one **assumed** split between GPU and CPU algebra,
and a span of 1.15 (my guess) to 1.51 (what the old pass took) times the busier one. `gpu_check.sh` replaces it by a measurement.

Why so little: the coder was busy at most 82 % of the span (94 % with four processes), but the GPU work is about as large (4,000 s against
3,900, *estimated*). Halving the coder leaves the GPU. 60 % of that GPU work is the tail of the network and the KL reading, which are the price itself.

## Proven (*measured*, CPU, train windows)
`s1_fast.py` against `prices/s1.py` run as it is (`old.py`), same device:
| cells | calibration | price windows | result | file |
|---|---|---|---|---|
| blocks 1 and 3, 22 cells | 8 and 4 windows | 2 | prices and hand-level codes equal bit for bit | `compare_t8.txt`, `compare_t4.txt` |
| block 1, 10 cells, final file | the real 128 | 2 | the same | `compare_final.txt` |

Tolerance needed: none. The first two rows ran the file before its last clean-up (`s1_fast_v1.py`, old reading); the last row ran the final file.
Only the hand-level codes are stored, so equality of the other levels' codes is read from their prices.

Clocks, block 1, 128 calibration and 2 price windows, 2 threads, nice 10:
| | old | new | outside the coder |
|---|---|---|---|
| MLP | 401 s | 263 s | 231 to 98 s |
| attention | 378 s, 7 cells | 329 s, 6 cells | 287 to 252 s |

Shared machine: the attention pair did not see the same load. The coder gives the same codes at 1 and 2 threads (`bench_coder.txt`) and was 1.4 to 2.1 times
faster with 2. Ten threads were not run.

## What changes in the pass
1. MLP cells: attention once a block, not 11 times. Down's Hessian only if its solve declines (it never did in 112 cells).
2. v+o cells: one pass for the inputs of `o` in place of two. Costs 2.1 GB more memory in the attention process.
3. Coder at 10 threads, not 4. For a night when nobody uses the machine.
4. q+k at 480/336 on demand (`FAST_QK=2`, then `assemble.py`).

## Effect on the tables (*computed* from the stored prices; the stored S1, S3 and S3ROB tables are reproduced first)
Groups changed of 84, median [least, most]. Loss is read under the stored 16-window prices: summed price for S1 and S3, points of weakest gain for S3ROB.
| choice | S1 | S3 | S3ROB | loss S1 / S3 / S3ROB |
|---|---|---|---|---|
| changes 1 to 3 | 0 | 0 | 0 | 0, by equality |
| q+k top on demand, 281 of 308 cells | 0 | 0 | 0 | 0 |
| 12 windows | 5 [0, 9] | 6 [2, 10] | 6.5 [2, 13] | .02 % / .05 % / .40 |
| **8 windows** | 8 [3, 16] | 6 [2, 12] | 8 [4, 14] | .16 % / .09 % / .89 |
| 4 windows | 11.5 | 10 | 12 | .30 % / .26 % / 2.15 |
| for scale: 16 windows redrawn | 7 [4, 14] | 8 [0, 13] | 8 [2, 15] | .09 % / .10 % / .80 |
| v+o and MLP level 2 read on a line | 7 | 6 | 10 | .08 % / .12 % / .47 |
| one position in 2 | 8 | 8 | 8.5 | .12 % / .13 % / 1.02 |
| L maps on 16 calibration windows | 0 | 8 | 2 | 0 / .27 % / .12 |

q+k top on demand: the level is read on the log price, log bits line of the two lower ones. If a table takes it, that cell is made and the tables are
solved again. Masking the 28 stored cells asked for block 0 only, then nothing (`assemble_test.txt`). The idea came from seeing these tables,
so 0 changes is a check on the same data. The return step is what protects another model.
Eight windows cost about what redrawing 16 costs: fine to explore, not to rebuild a sealed table.

## Tried and dropped
- Hand level on 16 windows, the others on fewer, by ratio: no better than plain 8 windows (`ratio_study.txt`).
- One position in 2 or 4: a few positions carry the KL (spread 4 to 22 times the mean), so it costs more than dropping windows (`stride_study.txt`; blocks 0 and 1 only).
- A rewritten KL reading: no faster on CPU (.88 and .95) and less exact, up to .14 % against 64 bits, old one .014 % (`readcheck.txt`). Removed.
- The 3,584 backward passes: one pass over 128 windows a block, for the metric the coder uses on q, k, v. S3ROB needs them through the attention
  codes, which L and REP read too. They stay (25 s a block, *measured*).

## To know before trusting any price
The old pass on CPU does not give the stored MPS prices. New against stored, block 1, 2 windows: MLP up to 2.2 %, **v+o and q+k up to 7.7 %**, with q and k codes
almost all different (`compare_stored.txt`). The old and the new path agree on CPU, so this is the device, not the change. I did not find the
mechanism. It means a cell's price carries a draw of its codes. Moving every price by a random .5 % already changes 3 to 4.5 groups (`noise_study.txt`).
So "same table" can only be asked on the same device, with the same arithmetic.

## Hypotheses
| | expected | found | |
|---|---|---|---|
| H1 | lock 60 % (45 to 75); closed forms 25 % of process time; tail and reading 15 % | at most 82 %; 9 and 13 %; 20 and 14 % | lock and closed forms wrong |
| H2a | passes divided by 3, bit for bit | attention 11 to 2 a block, bit for bit; 2.4 times on the CPU clock outside the coder | half held |
| H2b | 10 threads, same codes, 2 times faster | same codes at 1 and 2; speed at 10 not measured | open |
| H3 | 8 windows: 9, 9, 10 groups | 8, 6, 8 | held |
| H4 | no sound way to skip a level | q+k top can be, on demand | wrong |
| H6 | 2,400 s, refuted over 4,000 | 3,850 to 5,060 estimated | refuted unless the GPU check says otherwise |
| H7, H9, H11 | cheaper reads that keep the table | all three move it | refuted |
| H10 | new reading within .1 %, under 1.3 times faster | .14 % off, slower | partly refuted |

I had seen the raw logs and `RESULT.md` before writing H1 to H6, which the file says.

## Risks
- The equality is proven on CPU, blocks 1 and 3. On MPS, and on the last blocks, it is expected and not shown.
- CPU rule: two of my runs overlapped from about 03:12 to 03:15 (4 threads), and the first allocation studies used about 1.5 cores beside a waiting run.
- `gpu_check.sh` was syntax-checked only, never run.
- The new pass needs its own folder (`FAST_OUT`). `rl.py` and the M2 scripts read `prices/cells`: to chain L and REP they need the new folder.
  I did not write that link.

## GPU request
`gpu_check.sh`, one run, 11 to 13 min expected (*estimated*). Block 3: new, old, then the two new processes side by side. Seal: `SEAL.sha256`.
Read: bit equality old against new, equality with the stored prices, and the side-by-side clock times 28, an upper estimate since block 3 has 25 blocks behind it against 13.5 on average.
Nothing else is asked. A full pass is only worth running for a new model or menu: today's prices exist.
