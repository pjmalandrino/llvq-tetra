# AutoQuant under 1 bit: design of the comparison at zero gradient steps

Written 2026-12-30, before any reading of part A. Research at SCUB. Nothing here was run on the GPU.
Labels: *measured* (read in a named log), *computed* (arithmetic, script named), *estimated* (my guess).
`SB` = `/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit`, `RR` = `/Users/pjmalandrino/llvq-sub1bit-runs`.

Files beside this one: `check_account.py` and `.out` (account), `options.json` (option table), `lots.py`, `lots.json`, `c4_lot.npy` (evaluation lots), `preview.py` and `.out` (what the existing maps would allocate; never a price).

## 1. Knobs

`--bpw` is a total rate, every stored value included. The final run asked for 0.973, that is 428,511,068 bits, and used 427,198,208 (0.970019 b/w): HAND leaves 1,312,860 bits unused (*computed*). The cap of every arm is HAND's bits, not 0.973.

| step | file, function | rule | result |
|---|---|---|---|
| 1. ranks q, k | `recipe.py:142 attention_ranks` | rank whose codes cost `--bpw` a weight, nearest multiple of 24 | 336, 240 |
| 2. channels v, o | `recipe_ch.py:49 sizes`, `channels.py:50 largest_count` | most channels, step 12, whose two matrices cost at most `--bpw` a weight | 480 of 1,024 |
| 3. first position | `recipe.py:124 first_position_line`, `recipe_ch.py:56 make_account` | k, v at position 0 stored from block S, one leaving state at the end | S = 3 |
| 4. neurons | `recipe_ch.py:56 make_account`, `recipe.py:134 largest` | all that is left, same count in each block, step 1 | 1,464 of 3,072 |

Bits billed, with w(x) = 48 ceil(x/24). H = 1,024.

| matrix | codes | scales (f16) | constants | indices |
|---|---|---|---|---|
| q, k at rank r, n outputs | r w(H) + n w(r) | 16 (r + n) | 64 | 0 |
| v at c channels | c w(H) | 16 c | 32 | 1,024-bit mask if c < 1,024 |
| o at c channels | H w(2c) | 16 (H + 2c) | 32 | 0 |
| gate, up at n neurons, each | n w(H) | 16 n | 32 | 0 |
| down at n neurons | H w(n) | 16 H | 32 | 12 n if n < 3,072 |
| first position | none | 16 (H + c) in blocks 3 to 27, plus 16 H in the last | none | none |

Other knobs: `--product-word` 44 or 48 (`recipe.py:41 PRODUCT_CODES`; 48 in the final run). A dense matrix is reached only when `--bpw` is at least 2. Metric, closed-form `down`, refit of `o`, dose and stored first position spend no choice of bits except the last.

Output of `check_account.py` (CPU, *computed*). Every row also equals the account in `RR/N9_channels_s0/job.log` (*measured*).

```
q     x28 codes    57953280 scales     1068032 constants        1792 indices           0  sum    59023104
k     x28 codes    27632640 scales      566272 constants        1792 indices           0  sum    28200704
v     x28 codes    27740160 scales      215040 constants         896 indices       28672  sum    27984768
o     x28 codes    55050240 scales      888832 constants         896 indices           0  sum    55939968
gate  x28 codes    84607488 scales      655872 constants         896 indices           0  sum    85264256
up    x28 codes    84607488 scales      655872 constants         896 indices           0  sum    85264256
down  x28 codes    83951616 scales      458752 constants         896 indices      491904  sum    84903168
first position 617984
HAND total 427198208 b/w 0.970019
budget at --bpw 0.973 428511068 left unused by HAND 1312860
qk  (240, 168)  blocks 0-2   2225024  blocks 3-27   2225024  against HAND   -890112
qk  (336, 240)  blocks 0-2   3115136  blocks 3-27   3115136  against HAND        +0
qk  (480, 336)  blocks 0-2   4400768  blocks 3-27   4400768  against HAND  +1285632
vo  360         blocks 0-2   2252352  blocks 3-27   2258112  against HAND   -746880
vo  480         blocks 0-2   2997312  blocks 3-27   3004992  against HAND        +0
vo  600         blocks 0-2   3742272  blocks 3-27   3751872  against HAND   +746880
vo  720         blocks 0-2   4487232  blocks 3-27   4498752  against HAND  +1493760
mlp 1128        blocks 0-2   7032640  blocks 3-27   7032640  against HAND  -2089920
mlp 1464        blocks 0-2   9122560  blocks 3-27   9122560  against HAND        +0
mlp 1848        blocks 0-2  11511040  blocks 3-27  11511040  against HAND  +2388480
mlp 2280        blocks 0-2  14198080  blocks 3-27  14198080  against HAND  +5075520
all lowest 322850432 all highest 647124224 gcd of increments 192 DP states 543479 groups 84 cells 308
```

## 2. Per-block control

**The code does not accept per-block values.** `sandbox.py` has `--spec-blocks` (lines 74 and 493), but `recipe.py:376` refuses it and `channels.py:152` stops when `by_block` is set. The account, `Products.ranks`, `WholeNeurons.kept` and `ValueChannels.count` each hold one value for all blocks.

Minimal change, in a copy `recipe_alloc.py` of `recipe_ch.py`, option `--alloc table.json` (a list of 28 rows `{q, k, c, n}`):

1. `make_account`: build the lines of each block from its row. No size search.
2. `ChannelRecipe._settle`: read the table, print it, refuse a total above 427,198,208.
3. `ChannelRecipe.step_train`: before calling the parent, set `ranks["q"]`, `ranks["k"]`, `kept` and `container.count` from row L.
4. Set `start_block = 3` (`sink.py:64`). `start_firsts` then skips `rule` and still computes the constants. Otherwise S would be searched with codes whose size depends on the allocation.
5. `check_coded` already compares coded bits with the account by block and matrix. Keep it.

The coders and closed forms are not touched. Estimated size: 40 lines.

Gates before any arm:
- a uniform table reproduces HAND seed 0 bit for bit (every reconstruction file, by sha256);
- one block at +24 neurons and another at -24 is accepted; +24 alone is refused;
- the total printed equals `check_account.total(table)`.

Closed forms that move with the size of a block. None assumes uniformity across blocks, but the three first items are not neutral:
- the ridge grids of `down` (`metric_ls.py:95 _solve`) and of `o` are scaled by the mean diagonal over all inputs, dropped ones included, so their scale shifts with n and c. The grid is by decades: mild;
- the dose (`metric_ls.py:146 _tail_kl`) reads KL through the ORIGINAL later blocks. It cannot see that a later block has fewer bits;
- the product coder seeds its rotation with the rate, so a change of rank also redraws the rotation (`recipe.py:223`). The rank to rate to rank round trip is exact for every multiple of 24 from 24 to 1,008 (*computed*);
- zero kept units is unsupported: rank 0 means DENSE, and an empty matrix breaks the solves.

## 3. Option table

84 groups: 28 blocks x {q+k, v+o, MLP}. q and k move together, in HAND's proportion. v and o share their channels by construction. All widths are multiples of 24 so that no word is padded beyond what HAND pads. Bits are *computed* (`options.json`), blocks 3 to 27, first position included.

| group | level | bits a block | against HAND |
|---|---|---:|---:|
| q+k ranks | 240 / 168 | 2,225,024 | -890,112 |
| | **336 / 240** | 3,115,136 | 0 |
| | 480 / 336 | 4,400,768 | +1,285,632 |
| v+o channels | 360 | 2,258,112 | -746,880 |
| | **480** | 3,004,992 | 0 |
| | 600 | 3,751,872 | +746,880 |
| | 720 | 4,498,752 | +1,493,760 |
| MLP neurons | 1,128 | 7,032,640 | -2,089,920 |
| | **1,464** | 9,122,560 | 0 |
| | 1,848 | 11,511,040 | +2,388,480 |
| | 2,280 | 14,198,080 | +5,075,520 |

**308 (group, level) cells**, 11 per block. HAND is in the table, so no arm is forced away from it. The levels 1,128 and 2,280 are also levels of the existing maps, which gives a cross-check. The span, about 0.75 to 1.5 times the HAND rate, is that of the earlier design D1 (`RR/design/DESIGN.md`).

Levels left out, with the reason:
- **Drop to zero: no.** The code does not support it. Journal 159 reads 13.9, 9.4 and 2.4 nat for skipping blocks 0, 1, 2, and .07 to .08 for a middle block, for an expected net gain of 0 to .03 nat.
- **Dense Tetra: no.** It costs four times the bits of a HAND group in the MLP. In journal point 23, arm L4 gave blocks 24 to 27 dense codes at 2.03 b/w and the rest .775: perplexity 169.55 against 128.66 before the global stage, 80.74 against 74.42 after, on 3.5 % fewer bits. A single-group price cannot be trusted across that jump. Note that the recipe bills a dense matrix at 2.03 b/w; the 2.18 of the brief is the pilot's account.
- **44-bit words: no.** They would add a second axis for q+k only. Widths 35 and 41 are not options of the recipe.

## 4. Prices at sub 1 bit

What the pilot does (`RR/autoquant/bench.py`): S1 `singles` (line 38) puts ONE coded matrix in the original model and reads the KL. S2 `slopes_anchor` (line 50) takes the gradient of the KL at the all-Tetra model, times the weight change of the option. S3 `fitmaps`, `lost`, `slopes_map` (lines 61 to 69) does the same with the coded state predicted from the clean one by a ridge map per group.

**S1 transposes.** Coded alone: one group, at one level, with the recipe's own coder and its closed-form last matrix (`o` or `down`) fitted on the original stream. Price: KL to the original at the end of the model. The stored first position is installed from block 3 in the reference as in the build, otherwise blocks 0 to 2 are charged for damage the recipe repairs (map sum of MLP blocks 0 to 2 at 1.0 b/w: .509 raw, .130 with the first position restored, *computed* from the `map.csv` files).

**S2 does not transpose as coded.** The channel cut turns the basis of v and o differently at each level, and a deleted neuron is not a small weight change. The inner product in weight space has no meaning here. The valid form is in function space, at the assembled HAND model of the same seed:

R_k = < dKL/dy_k , coded_k(x) - original_k(x) >, where x is the coded stream entering group k and y_k its output.

One forward pass of each model and one backward pass give R for the 84 groups. Journal 153 *measured* its rank correlation with the true in-place fall at .799 after the closed-form refit (56 groups, 0.6B, 1.0 b/w), against .118 for the isolated price. The per-level price is then

S2(k, level) = S1(k, level) x R_k / S1(k, HAND).

**S3, stated plainly.** Lost Response is defined for dropped neurons, channels and low rank: it acts on a group's output error, whatever made it. What is not defined is its prediction through the closed-form repair, since `down` and `o` are solved against the student stream and the clean map knows nothing of that solve. So S3 = the same formula with R_k replaced by L_k, the same product read at the state the clean map predicts from the isolated errors, position 0 left out. It is an approximation of S2 that avoids assembling the model. Here the assembled model exists anyway (it is HAND), so S3 saves nothing. It also did 18 to 55 % worse than S1 in the pilot. Its only role is to test the theory.

Under this form the three arms share one curve per group and differ by **one number per group**: isolated cost, in-place gradient, predicted gradient. The comparison tests one thing. It departs from the pilot's S2 and S3, and the addendum must say so. R and L values at or below zero are floored at 1 % of the median.

**Windows.** The prereg allows "the seed's draw". The 128 windows of the draw are those the build is fitted on, and 124 of them enter the solves. I propose positions 128 to 143 of the same seeded permutation (1,229 train windows) for every price, 16 windows of 2,048. They are WikiText-2 train and never fitted. The addendum must state this reading of the sentence. Moments for the isolated cells: draw positions 0 to 31.

**Existing data.**

| source | usable as | missing |
|---|---|---|
| `RR/crible/q06-bpw{0.5,0.75,1.5,2.0}/map.csv`, `RR/carto/Qwen3-0.6B-Base@da87bfb6/map.csv` (1.0) | S1 of the MLP at 696, 1,128, 1,488, 2,280, 2,976 neurons, seed 0 | seed 1; levels 1,464 and 1,848; stored first position |
| same files, attention | none directly: q, k, v, o as 44-bit products, one joint group | channels, 48-bit words, q+k apart from v+o |
| `RR/ideas2/container/final.txt` | cross-check of v+o at 492 channels, 1.0 b/w | every other count |
| `RR/langs/exp/adj_q_seq_neurons.npz` | nothing: R was read on validation windows | |

`recipe/plan_q06`, `recipe/rate_0.5` and `recipe/rate_2.03`, named in the brief, are plan and smoke runs, not container maps. **Prices should be measured again for both seeds.** The maps serve as a cross-check only.

## 5. Solver and budget

Exact multiple-choice knapsack, `RR/autoquant/opt.py solve`, unchanged. Unit 192 bits, 543,479 states, 84 groups (*computed*): seconds on a CPU. Budget 426,772,224 bits once the fixed 425,984 bits of the first position (hidden part) are paid. Set the tolerance to the whole budget, so that any total under the cap is allowed. Ties: the solver keeps the lowest total size, then the lowest level index; rows are shuffled with a fixed seed as in the pilot. Unused bits are reported and not spent. Each allocation is written with its sha256 before any build.

Preview from old maps (`preview.out`, *computed*, joint attention group, 56 groups, NOT a price):

| allocation by | groups moved | own score | read with the gradient score | unused bits |
|---|---:|---:|---:|---:|
| isolated map (S1-like) | 50 of 56 | -20.8 % | -5.2 % | 84,096 |
| gradient-scaled (S2-like) | 40 of 56 | -10.1 % | -10.1 % | 53,952 |

They differ on 27 of 56 groups. S1 takes neurons from blocks 7 to 17 and gives them to both ends of the model. That is a large move, and the shape L4 failed on.

## 6. Risks

1. **Prices read in the wrong state.** The recipe codes blocks in order and each closed form repairs what came before. Isolated costs barely rank the in-place falls (.118, journal 153). `RR/langs/exp/USE.md` *computed* that bits placed by the map would change the summed falls by +.02 nat (worse), and by R by -.11 nat at best.
2. **The gain expected is the size of the bar.** C1 asks for 5 % of HAND's KL, about .05 to .06 nat if HAND lands at 1.0 to 1.25 nat (*estimated*). Design D1 expected -.05 to -.10.
3. **Two seeds.** Resampling windows does not cover the seed. At zero steps the seed gap of this recipe is unknown until HAND is read. Journal 187 shows how loose this regime is: reshaping only the MLP coding error moved held-out KL from 1.258 to 1.169 (*measured*, one seed).
4. **Additive prices.** Groups interact. Journal 324 found interactions about ten times smaller than single prices at 0.5 b/w, on small moves around one anchor. Here 40 to 50 groups move at once.
5. **Attention against MLP.** Giving attention 15 % more bits everywhere raised perplexity from 34.255 to 34.993 before the global stage (journal 156). An arm that mainly shifts bits to attention should be expected to fail.
6. **Specialisation.** Prices, solves and F are all WikiText-2. The older container had a coded to original perplexity ratio of 6.66 on C4 against 2.38 on validation (`RR/deep/domain/NOTES.md`). C3 is the guard and it matters.
7. **Zero-step gains may not survive training.** Trained redistributions kept 26 to 37 % of what splices predicted (journal 56). A pass on C1 is not a promise for step 2.
8. **Silent uniformity**: S (frozen by the change above), the dose, and the ridge scale (section 2).

## 7. Cost

Mac GPU, 0 dollar. Rates come from: `RR/Z0_Q06_b1.0.log` (2,174 s, zero steps, 64 windows), the `seconds` column of the maps, `RR/autoquant/ppl/eval.log` (13.3 s for 20 windows).

| item | basis | one seed | two seeds |
|---|---|---:|---:|
| S1, MLP, 112 cells | 556, 476 and 834 s per 28 cells at 1,128, 1,488 and 2,280 neurons (*measured*), 650 s at 1,848 (*estimated*) | 2,520 s | 5,040 s |
| S1, v+o, 112 cells | 10 s a cell, *estimated* | 1,120 s | 2,240 s |
| S1, q+k, 84 cells | 8 s a cell, *estimated* | 670 s | 1,340 s |
| S2, R at HAND | about a minute in USE.md on 8 short windows; 16 windows of 2,048, *estimated* | 180 s | 360 s |
| S3, maps and pass | 7.7 + 63 s in the pilot; *estimated* here | 300 s | 600 s |
| builds S1, S2, S3 | 2,700 s each at 128 windows, *estimated* | 8,100 s | 16,200 s |
| build of the control X | same | 2,700 s | 5,400 s |
| gate: uniform table | one build, seed 0 | | 2,700 s |
| reading, 11 models | 108 windows and ARC, about 85 s a model, *estimated* | | 950 s |

Total about 34,800 s, **9.7 h of Mac GPU** (*estimated*). Without X, 8.2 h. HAND's own log will replace the 2,700 s. The neuron coder runs on the CPU (881 s of the 2,174 s), so the machine is loaded as well as the GPU. CPU only: account, solver, hashes, lots.

Cost to report under C5: S2 and S3 use S1's curves, so their calibration cost is S1's plus their own pass. S2 also needs an assembled HAND.

## 8. Evaluation lots

- **Pilot lots** (`autoquant/harness.py`, `lots.json`): prices on WikiText-2 train; PILOT = second halves of validation chunks 0 to 63; CONFIRM = second halves of 64 to 127, closed.
- **F was not virgin.** The pilot read the second halves of chunks 20 to 63 on other models. They never served to choose this recipe. State it in the addendum.
- **ARC** (`bench.py:99 arc_prompts`, `:105 arc`): ARC-Challenge **test** split, cached parquet, rows with exactly the labels A, B, C, D, permutation seed 20261229, first 300; log-softmax over the four letters after "Answer:". It is a public benchmark split, not the closed WikiText-2 one.
- **C4 was never read by the pilot**, but it was read in `RR/deep/domain/` (`ids_c4.npy`, built from the first 453 documents of the shard). Only one shard is cached: `en/c4-validation.00001-of-00008.json.gz`, snapshot 1588ec45. No download is needed.

Definitions to assert (`lots.py`, *computed* on CPU; validation was sliced up to chunk 63 only). Every window is 2,048 tokens and is scored on positions 0 to 2,046.

| lot | definition | sha256 of the int64 ids |
|---|---|---|
| F | validation chunks 20 to 63, shape 44 x 2,048 | `72b430790a0f164a1bdd06327c2cd005d98d75b574d9e4e4a6d1c7c5e36e773c` |
| V20 | validation chunks 0 to 19, 20 x 2,048 | `0c12ac7db688f4e2d8e1874cf6458cb5b5077cd5e655aaf1b1a8532a4171f995` |
| C4 | same shard, the 400 documents after the 453 already read, joined by a blank line, no special token, first 44 windows (`c4_lot.npy`) | `60f7bccd27d53d53583397d1adb17952aa6286faf0b20c7355108d8508b0c534` |
| ARC | `arc_prompts(300)` as in the pilot | assert count 300 and the original's 63.2 % |

The C4 windows can start or end in the middle of a document, like the WikiText ones. The rebuilt stream of the first 453 documents equals `ids_c4.npy` token for token, so the two C4 lots are disjoint by document.

**ARC reading.** Budgeted pilot allocations scored 24 to 43 %, chance is 25 %. At perplexity 30 to 40 the accuracy will probably sit at chance (*estimated*). Take the letter KL as the ARC reading and give the accuracy as a description only.

**Evaluator.** Copy `RR/autoquant/ppl/eval_ppl.py`. Changes:
1. `chunk()`: replace the limit 19 by 63 for whole windows, and assert the three sha256 above;
2. a loader like `n9(s)`, on `<out>` instead of `N9_channels_s*/global`: `sink.load_sink(m, out/"sink")` first, then `sb.load_recon(m, out/"recon")`, and the same count of 358 parameters (308 + 50, *computed*; check it on HAND);
3. lots F and C4, positions 0 to 2,046, and the two ARC functions of `bench.py`.
Gates: original 11.8176 on V20; the reader's V20 perplexity equals the script's own line for each build.

## 9. Recommendation

**Seal in the addendum**
- The table of section 3: 84 groups, 308 cells, HAND included, no zero level, no dense level.
- Three prices that share the S1 curves and differ by one weight per group: isolated cost (S1), gradient at the assembled HAND (S2), gradient at the predicted state (S3). Say that S2 and S3 depart from the pilot's.
- Price windows: positions 128 to 143 of the seed's permutation.
- Lots and hashes of section 8.
- **A control arm X**: S2's levels, permuted among blocks inside each group kind (permutation seed 7; redraw until the total is under the cap). If X does as well as S2, the gain is not the allocation's. The earlier paper design asked for this control and the current prereg does not have it.
- One more condition: the gain has the same sign on both seeds.
- Odds, *estimated*: C1 passes for S1 .15, S2 .35, S3 .20.

**Cut**
- First, q+k as a knob (keep 336 / 240): 224 cells, 0.4 h less, and the evidence says attention bits do not pay.
- Then S3's build. S3 is an approximation of S2, S2 costs three minutes, and S3 failed in the pilot. If the operator wants the theory tested, compute S3's allocation and build it only if it differs from S2's.
- Do not cut X or the second seed.

**What is most likely to make the comparison meaningless.** The isolated price does not rank the damage in the sequentially repaired model (.118). If S1 is then the only arm trusted, or if the arms are ranked without X and with an unknown seed gap, a gain or a loss of .05 nat says nothing about allocation. Read HAND's two seeds first: if their gap on V20 exceeds .03 nat of cross-entropy, say in the addendum that C1 has little power.

**Order of work**
1. HAND seeds 0 and 1 (running). Take timings; read only the V20 line.
2. Write `recipe_alloc.py`; pass the gates of section 2 (45 min of GPU).
3. Write and test the price script on 2 blocks. Seal the addendum: table, prices, windows, lots, X, code hashes.
4. S1 cells, then R at HAND, then L. Solve on CPU. Hash the allocations.
5. Build S1, S2, X, and S3 if it differs. Check bits and gates before reading anything.
6. One evaluation run over all arms, then the criteria in their order.
