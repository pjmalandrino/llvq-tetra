# GAP: the current container against the references of BOUNDS.md, group by group (design2/A, 2026-12-26)

All *measured here* unless marked: CPU, 2 threads, one coder seed, Qwen3-0.6B-Base, 1.0 b/w asked (MLP 0.9825 b/w,
attention 0.9796 b/w exact), the map's protocol (32 train windows for the fits, the map's 16 train windows for KL
through the original tail and for E). Paired differences over the 16 windows; "se" is the paired standard error.
Predictions frozen before each run: PREDICT-1 to PREDICT-7 (sha256 files beside them). Logs and CSVs: work/,
work/gap/*/map.csv, summary by work/summarize.py.

## 1. MLP, blocks 3, 20, 26 (and 9 for deletion only)

Single-group KL (E in brackets). "cur" is the current container (energy subset, Tetra48, `down` refit).

| arm | block 3 | block 20 | block 26 |
|---|---|---|---|
| cur, coded | 0.04635 (0.241) | 0.02130 (0.146) | 0.07845 (0.234) |
| map's coded row (GPU), gate | 0.0463 | 0.0212 | 0.0785 |
| float twin of cur (deletion alone, refit) | 0.03319 (0.170), -28 % | 0.01292 (0.078), -39 % | 0.06087 (0.152), -22 % |
| obs float (greedy OBS subset) | 0.03109 (0.163) | 0.01284 (0.077) | 0.06092 (0.149) |
| orac float (gate, up, down trained in floats) | 0.03119 (0.145) | 0.01136 (0.073) | 0.05906 (0.150) |
| **coded arms, vs cur** | | | |
| obs coded | -6.2 % (1.6 se) | -1.0 % (0.7 se) | +0.5 % (0.9 se) |
| orac coded | +1.7 % (0.6 se) | -7.3 % (6.4 se) | -3.8 % (3.7 se) |
| mix: gate, up 1.46 b (35-bit word), down 2 b, 1,824 neurons | -2.7 % (1.5 se) | -3.5 % (1.8 se) | +1.1 % (0.5 se) |
| mixd7: all three 1.46 b, 2,040 neurons | not run | +11.7 % (2.5 se) | not run |
| wfdall: down at 4 b (two words), 1,104 neurons | +18.3 % (12 se) | not run | +15.7 % (6.2 se) |
| wf240: second word on gate, up, down of the top 240, 1,248 neurons | not run | +20.9 % (14.5 se) | not run |
| wfd480: second word on down of the top 480, 1,320 neurons | not run | +12.3 % (10.4 se) | not run |

Deletion alone, exact closed form (ana_mlp.log, E, held-out), energy subset against greedy OBS at k = 1,488:
block 3 0.1704 / 0.1635 (-4.0 %), block 9 0.1508 / 0.1461 (-3.1 %), block 20 0.0780 / 0.0767 (-1.8 %), block 26
0.1529 / 0.1504 (-1.7 %); random subset 0.29 to 0.34. The OBS and energy subsets share 90 to 95 % of their neurons.

The coding stage in the true metric (bounds.log; relative to the output power, gate and up linearised, down exact),
same kept set, same bits (2.03 b/entry):

| block | coded (sum of 3) | measured E increment | Shannon fixed rate (x 0.734) | iso water-filling (B4 ii) | aniso (side info) |
|---|---|---|---|---|---|
| 3 | 0.0729 | 0.0712 | 0.0535 | 0.0430 (-2.3 dB) | 0.0073 |
| 20 | 0.0693 | 0.0678 | 0.0509 | 0.0360 (-2.8 dB) | 0.0060 |
| 26 | 0.0612 | 0.0822 | 0.0449 | 0.0336 (-2.6 dB) | 0.0057 |

The linearised sum predicts the measured increment within 2 % on blocks 3 and 20 and 26 % low on block 26.
Of the 2.3 to 2.8 dB to iso water-filling, 1.34 dB is the word's own gap to Shannon at fixed rate and 1.0 to 1.5 dB
is rate allocation over the metric's directions (*computed*).

Format-free Gaussian surrogate at 1.0 b/w (B3), E: block 3 0.091 (rows) / 0.063 (columns), block 20 0.054 / 0.043,
block 26 0.055 / 0.045, against cur 0.241, 0.146, 0.234 (4 to 6 dB below). Is that room real? The cheapest container
the surrogate points at, a rank-408 product fitted in its two-sided metric G (x) H, in FLOATS (prodmetric.log): E
0.294 (block 3), 0.185 (20), 0.324 (26), against 0.315, 0.215, 0.353 for the map's input-only metric (-7, -14, -8 %),
and still above cur CODED on all three blocks. The surrogate's room comes from free side information and from
linearising a deletion; no container tested reaches it.

Free diagonal metric scaling before the coder (AWQ-like, exact and free: norm weight for gate/up, the up/down neuron
symmetry for down), scale_test.log, summed true-metric coding error at exponents a = 0, .25, .5, .75, 1: block 3
0.0729, 0.0735, 0.0779, 0.0877, 0.1117; block 20 0.0693, 0.0729, ... (gate and up gain 3 to 8 % at a = .25-.5, down
loses more). The rate-allocation part of B4 is not taken by a free scaling.

### The gap table, MLP (KL, % of cur's single damage, *computed* from the rows above)

| reference | block 3 | block 20 | block 26 |
|---|---|---|---|
| B1, best float point found (deletion part only) | -6.3 % of the float twin | -12.1 % | -3.0 % |
| B1 kept after coding (orac or obs coded, best) | -6.2 % (obs, 1.6 se) | -7.3 % (orac, 6.4 se) | -3.8 % (orac, 3.7 se) |
| word's own gap: Shannon at fixed rate, same structure | -7.5 % | -10.4 % | -6.0 % |
| rate allocation in the metric basis (rest of B4 ii) | -4.1 % | -8.5 % | -4.2 % |
| **floor B1 + B4(ii): best float point + ideal water-filled Gaussian code** | **-16 %** | **-26 %** | **-12 %** |
| best decoder-compatible arm measured | -6.2 % | -7.3 % | -3.8 % |
| B2 output-rank bound | 0 (k > width) | 0 | 0 |
| B3 surrogate, format-free (not a floor) | -60 to -74 % in E | -63 to -71 % | -76 to -81 % |

KL of the floor: float part from the best float row, coding part = cur's KL increment times (iso / coded) of the
true-metric table, e.g. block 20: 0.01136 + 0.00838 x 0.519 = 0.0157 (*computed*).

## 2. Attention, blocks 3, 14, 26

| | block 3 | block 14 | block 26 |
|---|---|---|---|
| cur, products coded (q 360, k 264, v 264, o 360), KL (E) | 0.01179 (0.241) | 0.01031 (0.267) | 0.02392 (0.219) |
| map's coded row, gate | 0.0120 | 0.0104 | 0.0244 |
| float twin (rank cut alone) | 0.00652 (0.138), -45 % | 0.00512 (0.143), -50 % | 0.01267 (0.107), -47 % |
| float oracle (factors trained jointly, Adam) | no better point found: -3 % at 400 steps lr 1e-5 (block 3), none at 600 steps lr 2e-6 (14, 26) | | |
| B2 output-rank bound, E outside the best 360 dims (492 dims) | 0.061 (0.032) | 0.064 (0.030) | 0.038 (0.019) |
| value channels, coded (ideas2/container/final.txt, same protocol) | 0.0091, -21 % (7.7 se) | 0.0080, -23 % (19.7 se) | 0.0183, -25 % (9.1 se) |
| word's own gap (44-bit word, 1.21 dB to Shannon) on the coding part | -11 % | -12 % | -12 % |

Attention's coding part is 45 to 50 % of its single damage (the factors are coded twice over: A and B both carry
noise). The output-rank bound (0.04-0.06 in E) is a quarter to a half of the float twin's E (0.11-0.14): o's rank is
part of the cut, not all of it. The one measured container that takes 15 % or more of an attention group is the
value-channel cut (D2 of the first pass, already in the journal [89, 95], untrained), -21 to -25 % on these three
blocks and 27 of 28 blocks of the 0.6B.

## 3. Second model: Qwen3-1.7B-Base (PREDICT-7, PREDICT-8)

Block 20, map protocol, same code (work/gap/q17*/map.csv). Map's GPU rows: MLP neurons 0.0219 / 0.0154, attention
products 0.0100 / 0.0044.

| arm | MLP, KL (E) | vs cur | attention, KL (E) | vs cur |
|---|---|---|---|---|
| cur (2,976 of 6,144 neurons; products) | 0.02182 (0.162) | | 0.01024 (0.195) | |
| float twin | 0.01539 (0.096) | -29.5 % | 0.00441 (0.094) | -56.9 % |
| orac float / coded (300 steps) | 0.01476 / 0.02153 | -32.4 % / -1.4 % (1.5 se) | none found | |
| mix: gate, up 1.46 b, down 2 b, 3,624 neurons | 0.01901 (0.153) | **-12.9 % (10.0 se)** | | |
| value channels (ideas2/container/final.txt) | | | 0.0079 | -22 % against products 0.0102 |
| output-rank bound at o's rank 552 (E) | | | 0.037 | |

Block 9 of the 1.7B (PREDICT-8): cur 0.01556 (E 0.242), float twin 0.01124 (-27.7 %); mix (3,624 neurons) 0.01490,
-4.2 % (2.6 se); mixd7 (all three at 1.46 b, 4,080 neurons) 0.01553, -0.2 %; mix3 (gate, up at 0.958 b, down 2 b,
4,560 neurons) 0.01780, +14.4 % (5.3 se).

Widths per matrix (mix) over the five MLP groups measured: -2.7, -3.5, +1.1 % (0.6B blocks 3, 20, 26), -12.9, -4.2 %
(1.7B blocks 20, 9); mean -4.4 %. Keeping `down` at 2 bits matters: all three at 1.46 b reads +11.7 % (0.6B block 20)
and -0.2 % (1.7B block 9). The direction follows the coding table of section 1: `down` carries 54 to 58 % of the
coded noise in the true metric, and equal marginal distortion per bit across the three matrices asks for `down` about
0.5 to 0.9 bit above gate and up (*derived*: b_t - b_s = 1/2 log2(N_t / N_s), N from bounds.log).

## 4. Verdict of the gap
- MLP: the floor of the whole unit family (best float point found plus an ideal water-filled Gaussian code with the
  metric basis free) is 12 to 26 % under cur in single KL. The part a decoder of this kind can take was measured at
  0 to 7 %. The rest is the word's gap to Shannon (6-10 %, not takeable at a fixed rate: a Leech ball gives back
  1-3 %) and the rate allocation over metric directions (4-9 %, needs a data-dependent transform at decode; a free
  diagonal scaling does not take it).
- Attention: value channels take 21-25 % (known, untrained); the word's gap is about 12 % more on paper.
- On the second model the pattern repeats: MLP coding share 28-30 %, attention 57 %, float oracle -1.4 % coded,
  value channels -22 %. Widths per matrix (mix) reach -12.9 % on one 1.7B block, -4.2 % on the other, -1.7 % on
  average on the 0.6B.
- No measured mechanism other than the value channels reaches 15 % of a single group's damage.
