# Scope of the reviewer's S3.x pilot on Qwen3-0.6B

Read from the code and the logs, 2026-12-31. No GPU, no model pass. Times are *estimated* from *measured* logs; prices are *computed* from stored arrays.

## (a) What exists, what is missing
`prices/s1.py`, `one_block(L)`, already does this on the original stream, one block at a time, in the builder's own box (`common.make_box`, `start`, `advance`).

| step | function (in `ops/sub1bit/`) |
|---|---|
| channel choice at level c | `Channels.metrics` then `cut`: `rotation`, `turn_block`, `channel_energy`, `container.keep`, with `container.count = c` |
| closed form of `o` | `Channels._compress` for `("o",)`, which zeroes the dropped columns and calls `MetricBox._refit`; target `box.mid`, the original state after attention |
| neurons kept | `neurons.Pick._compress` before gate and up, on the stream with the attention as it stands |
| closed form of `down` | `DownLS._solve`; target is the original block output minus the incoming state, so installing a_m is enough |

Inputs: 128 calibration windows of 2,048 tokens (124 fit, 4 choose the ridge), 2,048 one-token sequences, S = 3. Output: weights in place.

Missing, about 80 lines: (1) two containers that zero what is dropped and code nothing (the shipped ones call the coder); (2) the reader of his normalised error on the 16 price windows, position 0 out; (3) the arms: B_H kept in memory, and the original MLP run on a_m. The builder's loss divides by the target's norm only; his N normalises both vectors.

To fix before a seal: whether q and k are the original's (S1's v+o cells) or coded at the hand rank (the build), and whether B_m chooses its neurons again (the build does) or keeps those of B_H.

## (b) How the local price departs from the build
| departure | in the build | cost of removing it |
|---|---|---|
| clean prefix | the block receives the coded stream; both refits also correct the error that arrives. At block 25 of arm X that error is .106 of the stream's energy (held out, first position excluded), and the refit of `o` moves its loss only from .1174 to .1161 | low: load HAND's blocks as prefix and advance two streams, 1 to 2 min if it replaces the clean one, about 22 min if both are run |
| float | v, o, gate, up are coded, then `down` is solved on the coded inputs and coded | about 28 min for 25 blocks x 3 levels |
| no dose | `down` moves by 0, 1/2 or 1 of the correction, chosen by KL through the original tail | needs the coded `down` three times: about 12 min more |
| one following group | all later blocks refit on the changed stream | not cheap: this is the build itself |
| local unit | KL in nat | `_tail_kl` reads KL through the original tail: 5 to 10 min |

The clean prefix is the serious one: on it the refit repairs only the cut, while in the build it mostly faces inherited error. With HAND's prefix, the deep block of a pair still does not see the change made at the shallow one.

## (c) Cost on the Mac
- Local prices. A block costs about 54 s: original output 2.2, metric 12.8, capture 2, then for each level refit of `o` 3.1, neuron choice 2.3, `down` 5.8, reading 1. The three control arms need no extra solve. 25 blocks: **about 24 min**, 20 to 30 with load.
- One allocation. Arm X, 2,380 s of lock: **build 2,253 s, evaluation 127 s**. The build is about 80 s a block; the coder is about 55 % of it. F alone reads in 40 s, about 60 s with loading. S2 took 2,679 + 171 s and S3 2,716 s in all by the journal.
- No resume exists. Restarting a pair from HAND's cached prefix would cost (28 - i) x 80 s, 19 to 33 min an orientation, plus about 30 lines and a bit-identity gate.

## (d) S2 and S4 on the 12 pairs (`pairs_s2_s4.md`)
P(level) = r x S1(level) / S1(480), r = R or TRUE; an orientation's price is the sum over the pair. **S2 and S4 disagree in sign on 4 pairs: (3, 15), (8, 20), (11, 23), (14, 26).** Only (8, 20) is stable under window resampling for both. (11, 23) is a coin toss for both. S1 opposes both on (5, 17), (7, 19), (9, 21).
Menu (`menu.out`): his three v+o costs are exact on blocks 3 to 27; blocks 0 to 2 cost 2,252,352, 2,997,312, 3,742,272. All 24 orientations bill 427,198,208. The MLP move is not a leftover: 1,464 to 1,128 frees 2,089,920, to 1,848 costs 2,388,480, so the pair is 298,560 bits OVER the cap and refused.

## (e) Risks
1. **Power.** On F the 95 % half-widths between two built arms were .0067 (S3 against S2, 34 groups differ) to .0117 nat. On the last three S2/S4 disagreements S2 predicts .0124 nat in all and S4 .0054 the other way. S2 predicted -.274 for its own arm and F gave -.090; at that ratio .0124 becomes .004, under the noise. Three pairs are too few.
2. **Rebuild noise is unknown.** The window interval leaves out ridge, dose and neuron choices that flip along the build. One seed.
3. **All arms agree.** On his toys the two-group arm did not separate from the group alone. That comparison needs a third build and is the least likely to separate.
4. F has been read for four arms and is exploratory. A joint build tests a set of choices, not 12 predictions.
5. The prices rank the three built arms correctly (S2, S3, X) under S1, S2 and S4 alike (`arms_check.out`). Ranking whole allocations does not discriminate between them.

## Proposed minimal pilot
| stage | what | Mac |
|---|---|---|
| 0 | write the script, dry run on CPU, seal arms, sign rule, windows and stop rule | 0 min GPU |
| 1 | local prices, HAND's prefix instead of the clean one, float, blocks 3 to 26, 3 levels, 4 arms | about 25 min |
| 2 | freeze the 12 signs of each arm. Contrast: every pair where the two-group arm and S2 disagree. **Stop if S2's or S4's summed \|D\| on them is under .010 nat**, or if fewer than 3 disagree | 0 |
| 3 | two builds that differ only on those pairs (one oriented by the two-group arm, one by S2), other pairs at 480/480; read F. HAND is already on disk | 2 x 39 = 78 min |

Total **about 1 h 45, or 25 min if stage 2 stops**. Pooling all disagreements into one contrast replaces his three pairs. It can say "the local rule beats S2 on this menu, one seed". It cannot credit Lost Response: that needs the frozen-response arm built too, 39 min more, and only if its signs differ. The .010 threshold is a proposal, 1.5 times the smallest half-width seen.
