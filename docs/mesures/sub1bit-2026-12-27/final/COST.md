# Cost of the final run (2026-12-27). Every duration of the run itself is *estimated*; nothing was launched.

**Take l4x1. Two seeds, run side by side: about 5.6 $ and 3.5 h of wall time (channels), or 5.2 $ and 3.3 h (products).
Range 5.2 to 6.2 $; pessimistic case 9.2 to 10.3 $ (last section).** Prices are those of `ops/run.py`: L4 0.80, L40S 1.80, A100 2.50 $/h.

## Estimates, nine times the steps, 128 windows

| card | products, one seed | channels, one seed | channels, two seeds | basis |
|---|---|---|---|---|
| l4x1 | 195 min (to 219), 2.60 $ (to 2.92) | 209 min (to 234), 2.79 $ (to 3.12) | 5.58 $ (to 6.24) | clock of the L4 smoke, checked on 6 paid jobs |
| l40sx1 | 82 to 250 min, 2.47 to 7.49 $ | about 126 min (101 to 167), 3.8 $ (3.0 to 5.0) | about 7.5 $ (6.0 to 10.0) | no job of this recipe ever ran there |
| a100-large | 91 to 240 min, 3.80 to 10.01 $ | about 131 min (99 to 188), 5.5 $ (4.1 to 7.8) | about 10.9 $ (8.2 to 15.7) | no job of this recipe ever ran there |

L4: my scaling of the smoke, phase by phase. `estimate.py --smoke` gives 198 min and 2.64 $ for products, start-up excluded.
The two others: products is the range `estimate.py` prints (Mac seconds times an assumed ratio); channels is the L4 clock with
an assumed speed-up of the training steps (1.5 to 2.9 on the L40S, 1.2 to 2.5 on the A100) and little change for the coder.
Submitted together, two seeds take the wall time of one, plus the queue (4 s to 7.5 min on the 13 paid L4 jobs, *measured*).

## Why the L4
- It is the cheapest in the central case, and the only card with a measured clock for this recipe.
- Training steps are about 70 % of the L4 job (136 of 195 min); the coder and the solves run on 8 vCPUs on both the L4 and the L40S.
- The L40S would save about 80 min of waiting for about 2 $ more on two seeds.
- The L40S becomes necessary if the run uses 512 calibration windows. The Mac shows 10.2 GB of GPU memory at 128 windows and
  the L4 smoke 4.5 GB at 16, so about 30 GB at 512 (*estimated*, linear), over the L4's 24.

## What the L4 estimate rests on
Smoke (job 6b2e78c3, Qwen3-0.6B, products, 4 blocks, 16 windows, *measured*): 0.036 s a training step, 46 s of coder a block,
0.242 s a global step, 5 min to find S. For 28 blocks, 8,064 steps and 128 windows, in minutes: training 136, coder 21, solve of
`down` 9, capture 5, metric 4, dose, teacher and losses 2, finding S and loading 5, global stage 11, start and copy 1.

The same kind of scaling, `estimate_points.py`, written before these jobs ran, against their real times (`hf jobs inspect`, *measured*):

| paid L4 job | estimated min | real min | real / estimated |
|---|---|---|---|
| SmolLM2-360M 0.5 b/w | 20 | 22.2 | 1.11 |
| SmolLM2-360M 0.75 | 25 | 26.8 | 1.07 |
| SmolLM2-360M 1.0 | 30 | 31.3 | 1.04 |
| SmolLM2-360M 1.5 | 40 | 40.9 | 1.02 |
| Llama-3.2-1B 1.0, 56 steps | 117 | 123.6 | 1.06 |
| Llama-3.2-1B 1.0, 0 steps | 117 | 121.4 | 1.04 (the estimate includes 3 min of training) |

So the high end adds 8 % and takes the solve of `down` as fully linear in the windows. Not covered by any job: a long training
phase (the longest so far is 56 steps a block). The time a step does not depend on the count on the Mac (0.045 s at 56 steps,
0.047 at 896, *computed* from the clocks).

## The channels variant: 7 % slower, not 76 %
The brief gives 224 s a block for the stacked Mac run against 127 for the base. The log read at 15:07 shows 124 s for block 1 (base:
116), then 175 to 180 s from block 3. The slowdown is also in phases whose code is the same in both variants (at the same block,
training 1.36 times slower, coding of the neurons 1.2), so it comes mostly from the load of the machine. At the small budget the
two variants took 2,275 and 2,183 s (+4 %). I use +7 %.

If 224/127 were nonetheless real on the card: 345 min and 4.59 $ a seed, 386 min and 5.14 $ at the high end. The second is
**over the 6 h timeout**, hence `TIMEOUT_OVERRIDE=7h` for channels. It costs nothing if the job ends on time.

## Ceilings (the job is billed to its timeout if it hangs)
| | one seed | two seeds |
|---|---|---|
| products, 6 h | 4.80 $ | 9.60 $ |
| channels, 7 h | 5.60 $ | 11.20 $ |
| smoke of the channels, 45 min (about 11 min and 0.15 $ expected) | 0.60 $ | |

Total to announce for channels: **about 5.7 $ expected, 11.80 $ at worst**. The final test read runs on the Mac: 0 $.

## Already paid
The 13 sub-1-bit jobs of 2026-12-25: 45,251 s of running time, 10.06 $ (*computed* from `hf jobs inspect` times the price; not
read on the billing page). Only two of them are in `docs/data/jobs.csv`; LAUNCH.md has the eleven missing rows. I found no spending cap
for this project in the journal; the latest cap on record (25 $, 2026-11-22) was for Inkling. The operator has to name one.
