# Hypotheses, faster price pass (written before any computation of mine)

Already seen when this was written: `prices/RESULT.md`, the code of the pass, the raw logs `log_*.txt` in full and the first
30 to 60 lines of `box_*.log`, `robust.txt`. So the block durations and the four allocations are known to me. No total, split,
overlap, resampling or re-solve had been computed, and nothing had been run.

## H1. Where the 6,054 s go
The coder (`matquant` plus its numpy preparation) is behind one lock shared by the four processes, 4 threads.
- Lock held: 60 % of the span (45 to 75). Refuted under 40 %: then the pass is bound by the GPU or the other CPU algebra.
- Metric of q, k, v (the 3,584 one-block backward passes): 10 % of the attention processes' time (5 to 20).
- Closed-form solves of o and down: 25 % of the process time (15 to 35), mostly re-running the block on 128 windows.
- Tail to the end of the network plus the KL reading on the 16 price windows: 15 % (8 to 25).
- `fdcheck.py`, start-up, sink constants: under 5 %.

## H2. Exact changes (same numbers, to the bit on one device, or within 1e-4 relative where the arithmetic order moves)
- a. MLP cells: the attention of the block is the original's in all four levels, and it is recomputed 8 times on 128 windows. Keep
  the state after attention once a block, and collect the solve's moments in one pass. Window-block passes outside coder and tail:
  divided by 3 or more. Same prices to the bit on one device.
- b. More coder threads (4 to 12, on a 12+4 core machine): same codes to the bit; coder 2 times faster (1.5 to 2.5).
- c. One process for attention and MLP of a block: saves the second model, the second reference log-softmax, the second stream. Under 5 %.

## H3. Fewer price windows
8 of the 16 windows, 200 draws, against the 16-window table: S1 median 9 groups change (6 to 13), S3 9, S3ROB 10; the loss of
the new table under the 16-window price is under 1 % of its summed price. Time saved under 10 %, since only the tail shrinks.

## H4. Levels
q+k at 480/336 is chosen at block 0 only. Skipping it from block 1 on changes no allocation of S1, S3, S3ROB. It is a rule read on the
result, so it is not sound for another model or budget. A sound version is a bound (convexity or monotonicity), not a list.
I expect that no level can be skipped safely before the prices are known.

## H5. Backward passes
They give the input metric of q, k, v used by the coder in `_compress`. S3ROB needs them through the attention codes (S1 cells, and
L and REP read those codes). They run once a block, not once a level. Removing them changes the codes, so they stay; 32 windows in place of
128 would change the prices by less than the window noise (not to be proven tonight).

## H6. End to end
S1 6,054 s to 2,400 s (1,600 to 3,200) with exact changes only. L unchanged (326 s). REP on 16 calibration and 8 price windows: not a cost
of this pass; its CPU clock is in `theory10/derive2/M2`. Refuted if the estimate from measured parts stays over 4,000 s.
Fri Jan  1 00:51:21 CET 2027
