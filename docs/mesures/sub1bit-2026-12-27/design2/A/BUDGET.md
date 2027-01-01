# BUDGET: where the nats of the current recipe sit, Qwen3-0.6B-Base at 1.0 b/w (design2/A, 2026-12-26)

Every number is read from a file on disk unless marked *computed* (arithmetic on those numbers) or *measured here*
(design2/A/work). Unit: nat. Single-group damages are the map's KL (16 train windows, untrained splice into the
original, `carto/Qwen3-0.6B-Base@da87bfb6/map.csv`); whole-model levels are excess cross-entropy on the 20 validation
windows, E = ln(ppl / 11.8176).

## 1. The chain from singles to the final model

| stage | level | source |
|---|---|---|
| S, sum of the 56 single-group damages (neurons in the MLP, products in attention, blocks 0-2 with the first position restored) | 1.512 | *computed* from map.csv + first3-q06-first-restored/map.csv; journal 1.517 [96] |
| S' = S without block 0's attention (repaired by the closed forms, 0.4 to 0.03 nat [144 iv]) | 1.194 | *computed* |
| raw assembly, every group compressed, no refit (E0) | 1.945 +- 0.046 | theory/NOTES.md table, [112] |
| after the sequential closed-form refit of `down`, dose (SEQ*) | 1.214 +- 0.033 | theory/NOTES.md, [112] |
| zero-step recipe (closed forms + stored first-token state), Z0 | 1.105 | Z0_Q06_b1.0.log, [113] |
| + 56 steps a block | 1.064 | CR_b1.0_s0.log, [108] |
| + 512 global steps (small-budget final) | 0.806 | CR_b1.0_s0_g512.log, [107] |
| zero steps + 512 global steps | 0.853 | Z0G_Q06_b1.0_g512.log, [125] |
| stacked budget (896 steps a block, 2,048 global, no stored state) | 0.658 val; test 0.727 (26.19) | CN_s0_g2048, [77] |
| estimate at equal steps with the published methods (about 8,000 a block) | test 0.588 (22.8) | [69, 77], estimate |
| target "under 20 on test" | test 0.457 | [157] |

## 2. The singles by kind and by cause (blocks 3-27 from map.csv; blocks 0-2 from the first-restored map)

| part | coded (current) | float twin (structure only) | coding = coded - float | share of S' |
|---|---|---|---|---|
| MLP, blocks 3-27 (whole neurons, 1,488 of 3,072, 2-bit word, `down` refit) | 0.698 | 0.497 | 0.202 (29 %) | 58 % |
| attention, blocks 3-27 (rank products, 44-bit word) | 0.346 | 0.178 | 0.168 (49 %) | 29 % |
| MLP, blocks 0-2, first position restored | 0.130 | not on disk | not on disk | 11 % |
| attention, blocks 1-2, first position restored | 0.021 | not on disk | not on disk | 2 % |
| attention, block 0 (single 0.318; after the closed forms about 0.03 [144 iv]) | 0.318 | 0.212 (unrestored map) | 0.137 (unrestored) | out of S' |
| first-token state: what restoring position 0 removes in blocks 0-2 (MLP 0.573 to 0.130, block 0 attention 0.499 to 0.318) | 0.62 of singles | | | handled by the stored state, 0.0019 b/w [70, 93] |

So, of S' = 1.194 nat (*computed*):
- (a) deletion alone with refit (MLP float twin) 0.497 + rank cut alone in attention 0.178 = 0.675, **57 %** (blocks 3-27);
- (b) coding the survivors: 0.202 + 0.168 = 0.370, **31 %** (blocks 3-27);
- blocks 0-2 (mostly MLP, not split into a and b on disk): 0.151, 13 %.
By kind: MLP 69 %, attention 31 %. Attention's coding share (49 %) is much larger than the MLP's (29 %).

Deletion alone, re-measured here (*measured here*, ana_mlp.log, exact closed form, held-out on the map's windows):
relative output error E of the float cut 0.1704, 0.1508, 0.0780, 0.1529 at blocks 3, 9, 20, 26, the map's float rows
within 1 % (0.1701, 0.1505, 0.0779, 0.1517).

## 3. By depth (singles, coded / float, map.csv)

| blocks | MLP coded | MLP float | attention coded | attention float |
|---|---|---|---|---|
| 0-2 (first restored) | 0.130 | - | 0.339 (block 0: 0.318) | - |
| 3-9 | 0.171 | 0.121 | 0.089 | 0.050 |
| 10-18 | 0.118 | 0.082 | 0.109 | 0.051 |
| 19-25 | 0.223 | 0.144 | 0.101 | 0.049 |
| 26-27 | 0.186 | 0.151 | 0.047 | 0.029 |

The MLP damage is U-shaped (cheap in the middle, dear at 19-27); the last two MLPs alone are 0.186, 16 % of S'.
In place, the order changes (attention of blocks 1-7 costs 4-9 times more in the assembly, the last two MLPs 5-8
times less [153]); this table is the single-group view, which is the object of this study.

## 4. By cause, through the chain (*computed*, ratios of section 1)

| cause | effect | source |
|---|---|---|
| (a)+(b) the singles | S' = 1.194 (S = 1.512 with block 0's attention) | section 2 |
| (c) composition, raw | E0 / S = 1.28 (1.945 / 1.512); for MLP-only errors of our container joint / S' = 1.10 [146]; attention errors 1.39-1.67 of their sum [150] | [112, 146, 150] |
| (c') closed-form repair on the compressed stream | E0 1.945 to SEQ* 1.214 (-38 %), to Z0 1.105 with the stored state; block 0's attention is most of it [117] | [112, 113, 117] |
| net: Z0 / S' | 0.925 (the 0.94 (S - A0) rule [124, 128]) | *computed* |
| (d) training, small budget | Z0 1.105 to 0.806 (-27 %); zero steps + global 0.853 | [107, 125] |
| (d) training, stacked budget | to 0.658 on validation (-40 % of Z0) | [77] |

Reading. The level is set by S' times about 0.93 (composition and repair nearly cancel for this container), then
the training keeps 0.60 to 0.73 of it. A single-group reduction of a fraction f of S' moves Z0 by about f (the level
rule is proportional, held on five models within 4-10 % [128, 134]), and the final by about 0.64 f Z0 at the small
budget (slope of final = Z0 / (1.12 + 0.18 Z0) at Z0 = 1.105, *computed*).

## 5. What under 20 asks of the singles (*computed*)

Under 20 on test is an excess of 0.457 nat against 0.588 estimated at equal steps: -0.131 nat, -22 % of the final.
- If the final scales in proportion to Z0 at the equal-steps budget (ratio 0.532): Z0 must fall from 1.105 to 0.86,
  -22 %, so S' must fall by about 22 %.
- If the small-budget law holds (final = Z0 / (1.12 + 0.18 Z0)), Z0 must reach 0.56 [157]: -49 % of S'.
So the 90 % must shrink by 22 to 49 % at equal training. The coding part (b) is 31 % of S': even a code with zero
noise at the same rate (impossible) would only just reach the optimistic end. The deletion part (a) is 57 %.

## 6. Not on disk
- The split of blocks 0-2 into deletion and coding with the first position restored (only coded rows exist).
- A float twin of the recipe's own attention ranks (336/264/264/336); the map used 360/264/264/360.
- Singles read on the validation split (the map reads train windows); the chain mixes the two, as the journal does.
