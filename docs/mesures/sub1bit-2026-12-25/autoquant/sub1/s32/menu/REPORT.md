# The menu widened where its bounds bind (2027-01-01)

## Verdict
Ready to price, not priced: no new cell has been measured, no GPU touched. The bounds do choose, and two kinds of them count.
1. **The ceiling of block 0's v+o is the best bound to lift, per bit.** On extrapolated prices, letting this one group pass 720
   channels raises S3ROB's gain over HAND by 7.6 / 11.7 / 4.3 % (S1 / S3 / REP). The q+k floor gives .5 / 8.1 / 19.6 %.
2. **All planned levels: +12.1 / +18.8 / +23.5 %** with S3ROB's rule. With the old menu's optima as yardstick: +16.6 / +16.8 / +16.7 %.
3. 23 of 28 q+k groups would go under 240/168 (17 at 144/96, 6 at 192/144), freeing 16.6 Mbit against S3ROB; 14.0 go to MLP
   neurons, 2.6 to v+o.
4. F KL expected: .835, interval .815 to .860, against .847 (the sealed guess, *estimated*). I do not expect .80.

All four are *estimated*: power law of KL in the size through the two nearest stored levels. Tested on levels already measured
(`extrap.py`, *computed*), it overshoots the true price by 1 to 7 % in median, with a range of -5 to +33 % a cell. So it tends to
understate what a new level is worth.

## Commands for the main session, in order
```
cd ~/llvq-sub1bit-runs/autoquant/sub1/s32/menu
nohup bash launch_menu.sh > launch.out 2>&1 &      # lock, 3 processes, then solves. Hard stop: under 40 min of lock
cat solve.log ; ~/llvq-sub1bit-runs/venv/bin/python -I families.py cells      # what each family is worth on measured prices
~/llvq-sub1bit-runs/autoquant/sub1/build/run_arm.sh S3MENU ~/llvq-sub1bit-runs/autoquant/sub1/s32/menu/table/S3MENU.json    # 40 min
```
GPU: about **28 min** of pricing (*estimated* from the phase clocks of `prices/box_*.log`), stopped at 34 min plus the block under
way; then 40 min for the arm (S3ROB took 2,402 s). If the launcher is stopped, run it again: finished blocks are kept.
`S3MENU.json` uses S3ROB's rule. Use `S3MENU-OLDNORM.json` instead only if a price's gain falls below S3ROB's in `solve.log`.
Kill line, fixed in `ADDENDUM.md`: no build if the "worst" figure of `solve.log` is under +10 %. The estimate (+12.1) is close to it.

## Cells priced (68)
| kind | new level | blocks | bits a group (blocks 3 to 27) |
|---|---|---|---|
| q+k | 192/144, 144/96 | 1 to 27 | 1,829,504; 1,334,912 |
| q+k | 576/408 | 0 | 5,290,880 |
| v+o | 840 | 0, 4, 25 | 5,245,632 |
| v+o | 960, 1,020 | 0 | 5,977,152; 6,349,632 (block 0) |
| MLP | 2,664 | 0, 2, 3, 4, 26, 27 | 16,586,560 |
| MLP | 3,048 | 26, 27 | 18,975,040 |

Order: block 0 opens the first attention process, blocks 26 and 27 the MLP process, so an early stop loses q+k cells, not ceilings.
Chosen with the law agent's advice: its q+k pair replaces my 168/120 and 120/72, for the same predicted value (`qklevels.txt`).
Dropped: MLP under 1,128 and v+o under 360. Those floors also hold 10 and 8 groups in S3ROB, but on extrapolated prices no group
takes 840 neurons and one takes 240 channels: those floors are not choosing. 120/84 is not codable (84 is not a multiple of 24).

## Checked
- The old menu gives `S3_ROBUST.json` byte for byte; the solver stops otherwise.
- The builder needs no change. `--account-only` passes on every new level in blocks 0 and 5, bits equal to `check_account.py`'s formulas
  (`check_builder.txt`). It accepts q and k ranks that are multiples of 24 under 1,024, channels that are multiples of 12, any neuron count.
- `price_menu.py` ran on CPU (4 calibration and 2 price windows, 2 threads, nice 10): attention block 4 in 153 s for 4 cells, MLP block 27
  in 350 s for 3 cells, with other agents on the machine; earlier, block 0 attention with the same ceilings in 313 s. The coder billed the
  predicted bits on all of them, and KL falls with the level everywhere. These prices are too rough to use (`smoke/`).
- The solver reads the output format of the pricer, and its table passes the builder (smoke cells, prices meaningless).
- The launcher's normal, failure and kill paths ran with a stand-in for python. NOT run: the GPU path, the resume, and the check of the hand
  level against the stored price, which a dry run cannot make.
- Each GPU process first prices the hand level of its first block again and stops if it is over 1 % from the stored price.

## Departures from the sealed menu and from agent 2's code
Exploration: the 308-option menu stays the reference. S3 and REP prices of a new cell are the group's slope at the hand level times its
S1 ratio, as in S3ROB. Agent 2's `robust()` stops on some menus because its 2e-7 check is under the solver's own tolerance; `maxmin` is the
same MILP with 1e-5. v is no longer coded for a q+k cell, where its result was thrown away.

## Hypotheses so far
Nothing is decided on measured prices. On extrapolated ones: H1 (12 groups or more under the floor) holds with 23, above my guess of 16;
H2 (4 to 18 Mbit) holds; H3 (60 % to MLP) holds with 84 %; H7 (MLP floor used) fails. H9 (the ceilings give over half of the worst-price
gain) fails: +3.1 of +12.1, because REP gains little from them.

## Risks
- **Low q+k ranks.** The price lets `o` be solved again in closed form on one isolated block, uncoded. With 23 blocks at low rank at once,
  the attention errors can add up where the refit no longer hides them. No built arm tests it. The ceilings-only table is the fallback:
  `solve_menu.py table-ceil --cells cells --plan --only vo840,vo960,vo1020,qk576,mlp2664,mlp3048` (+10.8 / +10.4 / +3.1 %,
  *estimated*: under the kill line, so build it only as a deliberate test of the ceilings).
- **Block 0 v+o.** The law agent notes that S1 may overprice it. It takes 1.9 Mbit more than at 720.
- Six S3 slopes of q+k are floored at 1 % of the median: for those groups S3 says "free", and only S1 and REP hold them back.
- The KL to the original on 16 train windows drives everything; the winner of a wider menu is a little more optimistic.
