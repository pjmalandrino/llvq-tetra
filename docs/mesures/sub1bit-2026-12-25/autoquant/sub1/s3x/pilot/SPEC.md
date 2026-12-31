# SPEC of the v+o pilot: S2vo against PAIRvo

Object: Qwen3-0.6B-Base, the hand recipe without training, seed 0. Menu: the v+o group of the 28 blocks at 360, 480, 600 or 720 channels. q+k (336/240) and the MLP (1,464 neurons) stay at the hand level. Cap 427,198,208 bits. Solver: `prices/solve.py`, its own `knap`, restricted to these 28 groups.
Blocks 0 to 2 are priced too: nothing in the code prevents it.

## Windows (WikiText-2 train, 2,048 tokens, seed 0's permutation)
124 fit windows, 4 windows that choose the ridge, 16 price windows (positions 128 to 143, those of S1 and R). The three sets are disjoint. Position 0 is out of every window error.

## Selectors
**S2vo**: P_i(m) = R_i S1_i(m) / S1_i(480), stored arrays. No v+o group is floored.

**PAIRvo**, block i, level m. Two streams reach the block: the original's (teacher, first position stored from block 3) and the one HAND's coded blocks 0 to i-1 produce (student).
1. Original weights in place. `Channels.metrics` and `cut`: heads turned, channels ranked on the student stream, m kept. q and k take HAND's coded weights.
2. v keeps its rows in float. o loses the dropped columns and is solved again (`MetricBox._refit`), target the teacher's state after attention.
3. MLP: the 1,464 neurons are **chosen again** on this stream, as the build does (`neurons.Pick`). `down` is solved again (`DownLS._solve`), target the teacher's output of the block.
4. Error e(y) = mean over positions 1 on of |y - y*|^2 / |y*|^2, the builder's token loss. Price = e at m minus e at 480.

Blocks 0 and 1 add the builder's second term, the relative error of the one-token sequences (weight 1), read on the 204 it does not fit; they do choose the ridge. From block 2 on the builder drops this term, and so does the price.

## The four arms
a_m is the state after attention at level m, F the original MLP branch, B_m the re-fitted one, y_480 = a_480 + B_480(a_480).

| arm | read | target |
|---|---|---|
| SOLO | a_m | teacher's state after attention |
| ORIG | y_480 + (a_m - a_480) + F(a_m) - F(a_480) | teacher's output |
| FROZEN | a_m + B_480(a_m) | teacher's output |
| PAIR | a_m + B_m(a_m) | teacher's output |

ORIG, FROZEN and PAIR have the same error at 480 by construction. **SOLO does not**: it is read at another point. Only its price coincides there, at 0.
`local.npz` also holds `errN`, the reviewer's version that normalises both vectors. It gives one reported column in `TABLES.md`, never an arm.

## What departs from the build
1. Float: v, o, gate, up and down are not coded. q, k and the prefix are.
2. No dose: `down` takes the full closed form. The build picks 0, 1/2 or 1 by KL.
3. One following group only. A deep block does not see the levels chosen above it: the prefix is HAND's at 480 everywhere.
4. The price is a relative squared error, not nats. Adding it across blocks is the hypothesis under test.

## Gates (no price printed), *measured*
| gate | wanted | found |
|---|---|---|
| gate1: S1's stored v+o KL, clean prefix, coded, blocks 3 and 4 at 360 and 600, 16 windows | 1e-3 relative | 0 |
| gate2: block 4 coded with the dose, HAND's prefix, against HAND's saved q, k, v, o, gate, up, down, channels, turn, stored value | 1e-6 relative | 0 |
| gate2: ORIG and FROZEN against PAIR at 480 | 1e-6 relative | 0 |
| gate2: 480 done again after 360, four arms | 1e-6 relative | 0 |
| CPU, 4 windows: SOLO and PAIR errors on the ridge windows against the builder's own figures, block 3 | none set | 0 and 7e-9 |
| `--account-only` on S2vo's table | under the cap | 3,840 bits unused |

gate2 was made to fail: on other calibration windows (CPU dry run) its build lines read .6 to 1.4.
Stage `prices` checks more: in every block the channels kept at 480 must be HAND's, else it stops.
Only blocks 3 and 4 are compared with stored results before that.

## Cost
gate1 134 s and gate2 137 s of lock (*measured*). prices: 30 min, 40 under load (*estimated*, 11 s a level and 65 s a block). tables: CPU, about 1 min. One arm: build 2,250 to 2,680 s, as arms X and S2, and reading about 80 s, so 39 to 46 min (*estimated*).

## Reading
`eval_f.py` calls `build/eval_lots.py`'s functions on V20 (gate against the build's log) and F. C4 and ARC are not read. The builder itself reads V20 at the end of a build, as for the earlier arms.
