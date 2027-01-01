P1 FAILS and P2 is NOT SEPARATED: in this small model the response is most concentrated after 1 % of training (half of the neurons carry all but .10 of it), then training spreads it again and it ends where it started (.36 at initialisation, .36 to .37 at the end); weight decay changes the concentration by .002 and .004 at comparable training loss, under the .01 line, with the unexpected sign.

# Origin of compressibility, training arm: results

Experiment agent, 2026-12-29. Four paired runs of an 8-block, width-256 transformer on WikiText-2 train, 8 checkpoints
each, 32 cells. Lines `LINES-TRAIN.md` 6c2099b2 and predictions `PREDICTIONS.md` 806e38bf hashed at 07:18:09, before
any training step of the runs. Measured 07:25 to 08:55: 73.8 min of Mac GPU for the four trainings (19.7, 18.9, 18.1,
17.1 min), 14.8 min for the 32 measurements, 0 dollar. Test split never read. Not blind to journal 293, 294, 304.
All numbers are *measured* unless marked; a cell is the mean over the 8 MLPs of the window median (64 validation
windows of 256, disjoint from the 32 selection windows). Full tables: `tables.md`; cells: `cells.json`; raw: `out/`.

## Verdicts against the sealed lines
| | sealed | measured | verdict |
|---|---|---|---|
| P1 | lost share (contribution rule) .40-.50 at init, under .35 at the end | .364, .362 at init; .366, .370, .359, .363 at the end | FAILS on both halves; kill line fires (no fall of .05 in any run) |
| P2 | lower with weight decay by .01 at comparable training loss, both pairs | +.0025 (A against B), +.0041 (C against D) *computed* | NOT SEPARATED (my 40 % branch) |
| P3 | half of the fall by the 10 % checkpoint | no net fall | VOID as written. What happened: the whole fall is in the first 1 % (.36 to .10), then a slow rise |
| P4 | pruning's joint over sum rises by .10 | .985, .961 at init; .908, .882, .936, .917 at the end; 3.5 to 3.6 at 1 % | FAILS: no rise; the kill line (fall of .05 in three runs) fires in two, so "flat" by the letter, non-monotonic in fact |
| P5 | not the same thing: raw rho <= -.6, residual under .4 | raw -.92, residual -.15 *computed* | HOLDS: they move together with training and are unrelated beyond it |
| P6 | plain SVD cut worse than pruning at equal clean error | SVD cut's joint KL is .75 to .77 of pruning's in the four runs | KILLED, opposite to the 0.6B (1.89 against .66) |
| P7 | 3-bit clean error higher at the end than at init; lower with decay at the same step | .106 at init, .071 to .073 at the end; decay -.0025 and -.0014 at the same step, +.0000 and +.0013 at comparable loss | first half KILLED, second half holds at the same step only |

## The table, one row a checkpoint
Columns: training and validation loss; lost share at half removal by rule (random, writer norm, clean energy,
contribution); Gini of the shares; effective rank over dimension of the contribution Gram (erK) and of the activations
(erA); coherence |G|^2 / sum |G_i|^2; clean error of the fixed coder (3 bits, 4 bits) and of pruning half the
entries; joint over plain sum at equal clean error .15 (noise N, pruning P); joint KL at .15 (N, P) and top-1 of P;
KL and top-1 of the fixed coder on the 8 writers (3 and 4 bits).

| run | % | train | val | rand | wnorm | energy | contrib | Gini | erK | erA | coh | ce3b | ce4b | ceP50 | j/s N | j/s P | KL N | KL P | t1 P | KL 3b | t1 3b | KL 4b | t1 4b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 10.62 | 10.62 | 0.50 | 0.47 | 0.37 | 0.364 | 0.23 | 0.80 | 0.203 | 1.00 | 0.106 | 0.0194 | 0.072 | 0.99 | 0.99 | 0.003 | 0.003 | 0.99 | 0.0018 | 0.986 | 0.0003 | 0.993 |
| A | 1 | 8.02 | 8.03 | 0.51 | 0.35 | 0.12 | 0.097 | 0.62 | 0.14 | 0.011 | 9.43 | 0.012 | 0.0023 | 0.013 | 1.09 | 3.53 | 0.001 | 0.004 | 0.87 | 0.0001 | 0.988 | 0.0000 | 0.994 |
| A | 5 | 5.52 | 5.68 | 0.50 | 0.34 | 0.17 | 0.156 | 0.54 | 0.12 | 0.035 | 7.62 | 0.014 | 0.0026 | 0.013 | 1.07 | 2.00 | 0.012 | 0.047 | 0.83 | 0.0011 | 0.964 | 0.0002 | 0.987 |
| A | 10 | 4.97 | 5.28 | 0.50 | 0.34 | 0.18 | 0.164 | 0.53 | 0.16 | 0.058 | 5.03 | 0.020 | 0.0037 | 0.016 | 1.00 | 1.58 | 0.020 | 0.061 | 0.82 | 0.0028 | 0.957 | 0.0005 | 0.982 |
| A | 25 | 4.09 | 4.88 | 0.49 | 0.39 | 0.24 | 0.222 | 0.44 | 0.28 | 0.123 | 2.96 | 0.035 | 0.0065 | 0.025 | 1.03 | 1.08 | 0.052 | 0.105 | 0.78 | 0.0106 | 0.922 | 0.0020 | 0.965 |
| A | 50 | 3.35 | 4.73 | 0.50 | 0.45 | 0.32 | 0.301 | 0.32 | 0.51 | 0.232 | 2.08 | 0.052 | 0.0096 | 0.037 | 1.00 | 0.96 | 0.117 | 0.173 | 0.74 | 0.0371 | 0.871 | 0.0064 | 0.944 |
| A | 75 | 2.72 | 4.88 | 0.49 | 0.48 | 0.36 | 0.347 | 0.25 | 0.67 | 0.339 | 1.69 | 0.064 | 0.0118 | 0.045 | 0.97 | 0.95 | 0.260 | 0.346 | 0.66 | 0.1017 | 0.792 | 0.0183 | 0.903 |
| A | 100 | 2.31 | 5.24 | 0.50 | 0.48 | 0.38 | 0.366 | 0.22 | 0.73 | 0.382 | 1.53 | 0.071 | 0.0130 | 0.049 | 0.91 | 0.91 | 0.499 | 0.638 | 0.56 | 0.2310 | 0.709 | 0.0439 | 0.862 |
| B | 0 | 10.62 | 10.62 | 0.50 | 0.47 | 0.37 | 0.364 | 0.23 | 0.80 | 0.203 | 1.00 | 0.106 | 0.0194 | 0.072 | 0.99 | 0.99 | 0.003 | 0.003 | 0.99 | 0.0018 | 0.986 | 0.0003 | 0.993 |
| B | 1 | 8.02 | 8.02 | 0.51 | 0.35 | 0.12 | 0.097 | 0.62 | 0.14 | 0.011 | 9.41 | 0.012 | 0.0023 | 0.013 | 1.09 | 3.53 | 0.001 | 0.004 | 0.87 | 0.0001 | 0.988 | 0.0000 | 0.993 |
| B | 5 | 5.51 | 5.67 | 0.50 | 0.35 | 0.18 | 0.160 | 0.53 | 0.13 | 0.037 | 7.30 | 0.015 | 0.0027 | 0.013 | 1.03 | 2.06 | 0.012 | 0.051 | 0.82 | 0.0013 | 0.969 | 0.0002 | 0.985 |
| B | 10 | 4.95 | 5.27 | 0.50 | 0.36 | 0.20 | 0.176 | 0.50 | 0.18 | 0.065 | 4.91 | 0.021 | 0.0038 | 0.017 | 1.01 | 1.64 | 0.021 | 0.068 | 0.82 | 0.0032 | 0.953 | 0.0005 | 0.982 |
| B | 25 | 4.02 | 4.87 | 0.51 | 0.40 | 0.26 | 0.242 | 0.40 | 0.35 | 0.146 | 2.76 | 0.038 | 0.0070 | 0.027 | 1.01 | 1.09 | 0.062 | 0.114 | 0.78 | 0.0145 | 0.914 | 0.0026 | 0.962 |
| B | 50 | 3.21 | 4.79 | 0.50 | 0.46 | 0.34 | 0.320 | 0.29 | 0.60 | 0.291 | 1.93 | 0.057 | 0.0105 | 0.040 | 0.99 | 0.94 | 0.163 | 0.242 | 0.71 | 0.0550 | 0.847 | 0.0104 | 0.933 |
| B | 75 | 2.53 | 5.07 | 0.50 | 0.47 | 0.37 | 0.356 | 0.23 | 0.72 | 0.380 | 1.60 | 0.068 | 0.0125 | 0.047 | 0.94 | 0.95 | 0.376 | 0.512 | 0.60 | 0.1625 | 0.753 | 0.0311 | 0.882 |
| B | 100 | 2.12 | 5.50 | 0.50 | 0.47 | 0.38 | 0.370 | 0.21 | 0.76 | 0.428 | 1.48 | 0.073 | 0.0135 | 0.051 | 0.87 | 0.88 | 0.713 | 0.905 | 0.50 | 0.3369 | 0.664 | 0.0695 | 0.835 |
| C | 0 | 10.59 | 10.59 | 0.49 | 0.47 | 0.37 | 0.362 | 0.23 | 0.82 | 0.214 | 1.00 | 0.105 | 0.0193 | 0.071 | 0.97 | 0.96 | 0.002 | 0.002 | 0.98 | 0.0017 | 0.986 | 0.0003 | 0.993 |
| C | 1 | 8.05 | 8.05 | 0.49 | 0.39 | 0.13 | 0.105 | 0.61 | 0.15 | 0.012 | 9.34 | 0.013 | 0.0023 | 0.014 | 1.01 | 3.61 | 0.001 | 0.004 | 0.91 | 0.0001 | 0.983 | 0.0000 | 0.994 |
| C | 5 | 5.53 | 5.68 | 0.49 | 0.35 | 0.17 | 0.153 | 0.54 | 0.12 | 0.034 | 7.49 | 0.014 | 0.0026 | 0.013 | 1.03 | 2.00 | 0.010 | 0.044 | 0.83 | 0.0010 | 0.973 | 0.0002 | 0.988 |
| C | 10 | 4.97 | 5.31 | 0.50 | 0.33 | 0.18 | 0.161 | 0.53 | 0.15 | 0.058 | 4.86 | 0.021 | 0.0038 | 0.016 | 0.97 | 1.69 | 0.019 | 0.067 | 0.81 | 0.0027 | 0.958 | 0.0005 | 0.981 |
| C | 25 | 4.11 | 4.88 | 0.50 | 0.37 | 0.23 | 0.219 | 0.43 | 0.33 | 0.144 | 2.85 | 0.036 | 0.0067 | 0.026 | 1.01 | 1.13 | 0.052 | 0.101 | 0.78 | 0.0110 | 0.923 | 0.0020 | 0.969 |
| C | 50 | 3.35 | 4.74 | 0.50 | 0.44 | 0.31 | 0.292 | 0.32 | 0.52 | 0.241 | 2.05 | 0.053 | 0.0096 | 0.037 | 1.01 | 1.01 | 0.117 | 0.174 | 0.74 | 0.0357 | 0.872 | 0.0063 | 0.937 |
| C | 75 | 2.74 | 4.87 | 0.50 | 0.47 | 0.35 | 0.340 | 0.25 | 0.65 | 0.319 | 1.70 | 0.065 | 0.0118 | 0.045 | 0.98 | 0.98 | 0.256 | 0.337 | 0.65 | 0.0976 | 0.798 | 0.0181 | 0.910 |
| C | 100 | 2.35 | 5.22 | 0.50 | 0.48 | 0.37 | 0.359 | 0.23 | 0.71 | 0.361 | 1.53 | 0.071 | 0.0131 | 0.049 | 0.91 | 0.94 | 0.506 | 0.639 | 0.55 | 0.2166 | 0.715 | 0.0428 | 0.870 |
| D | 0 | 10.59 | 10.59 | 0.49 | 0.47 | 0.37 | 0.362 | 0.23 | 0.82 | 0.214 | 1.00 | 0.105 | 0.0193 | 0.071 | 0.97 | 0.96 | 0.002 | 0.002 | 0.98 | 0.0017 | 0.986 | 0.0003 | 0.993 |
| D | 1 | 8.04 | 8.05 | 0.49 | 0.39 | 0.13 | 0.105 | 0.61 | 0.15 | 0.012 | 9.31 | 0.013 | 0.0023 | 0.014 | 1.01 | 3.60 | 0.001 | 0.004 | 0.91 | 0.0001 | 0.983 | 0.0000 | 0.994 |
| D | 5 | 5.53 | 5.68 | 0.50 | 0.35 | 0.17 | 0.153 | 0.54 | 0.11 | 0.033 | 7.38 | 0.014 | 0.0026 | 0.013 | 0.99 | 1.94 | 0.010 | 0.047 | 0.83 | 0.0011 | 0.974 | 0.0002 | 0.989 |
| D | 10 | 4.94 | 5.29 | 0.50 | 0.32 | 0.19 | 0.168 | 0.52 | 0.16 | 0.063 | 4.57 | 0.022 | 0.0040 | 0.017 | 0.98 | 1.66 | 0.022 | 0.067 | 0.82 | 0.0030 | 0.956 | 0.0006 | 0.980 |
| D | 25 | 4.05 | 4.86 | 0.50 | 0.38 | 0.25 | 0.235 | 0.41 | 0.36 | 0.158 | 2.70 | 0.039 | 0.0071 | 0.027 | 0.98 | 1.05 | 0.059 | 0.111 | 0.78 | 0.0145 | 0.915 | 0.0025 | 0.964 |
| D | 50 | 3.20 | 4.80 | 0.50 | 0.44 | 0.32 | 0.309 | 0.30 | 0.54 | 0.266 | 1.92 | 0.056 | 0.0103 | 0.039 | 0.99 | 0.99 | 0.164 | 0.231 | 0.71 | 0.0547 | 0.843 | 0.0102 | 0.928 |
| D | 75 | 2.55 | 5.05 | 0.50 | 0.46 | 0.36 | 0.347 | 0.25 | 0.66 | 0.351 | 1.61 | 0.067 | 0.0124 | 0.047 | 0.94 | 0.98 | 0.372 | 0.483 | 0.61 | 0.1545 | 0.755 | 0.0294 | 0.887 |
| D | 100 | 2.16 | 5.45 | 0.50 | 0.47 | 0.37 | 0.363 | 0.22 | 0.70 | 0.391 | 1.48 | 0.073 | 0.0134 | 0.050 | 0.88 | 0.92 | 0.665 | 0.855 | 0.51 | 0.3155 | 0.675 | 0.0642 | 0.842 |

Text plots, one character a checkpoint (0, 1, 5, 10, 25, 50, 75, 100 %), ' ' lowest, '@' highest, shared scale:
```
train loss                       [2.121, 10.621]  A |@*--:.  |   B |@*--:.  |   C |@*=-:.  |   D |@*=-:.  |
validation loss                  [4.733, 10.621]  A |@+.     |   B |@+.    .|   C |@+.     |   D |@+.    .|
lost share, contribution rule    [0.097, 0.370]  A |@ ::=#@@|   B |@ ::+%@@|   C |@ ::=#%@|   D |@ ::+#@@|
Gini of the shares               [0.211, 0.621]  A | @##+:  |   B | @##=.  |   C | @%#+:. |   D | @%#=:  |
eff. rank, contribution Gram     [0.115, 0.820]  A |@   :+#%|   B |@   -*%@|   C |@   -+#%|   D |@   -*#%|
eff. rank, activations           [0.011, 0.428]  A |=  .:+#%|   B |=  .-*%@|   C |=  .-+#%|   D |=  .-*%@|
clean error, 3 bits              [0.012, 0.106]  A |@   :=+*|   B |@   :=+*|   C |@   :=+*|   D |@  .:=+*|
joint/sum, pruning at .15        [0.882, 3.610]  A | @=:    |   B | @=:    |   C | @=:    |   D | @-:    |
joint/sum, noise at .15          [0.872, 1.086]  A |+@@+#*=.|   B |+@#**+- |   C |=*#=**=.|   D |=*++=+- |
joint KL, pruning at .15         [0.002, 0.905]  A |    ..-#|   B |    .:+@|   C |    ..-#|   D |    .:+@|
joint KL, 3-bit writers          [0.000, 0.337]  A |     .-*|   B |     .=@|   C |     .:*|   D |     .=@|
joint KL, 4-bit writers          [0.000, 0.070]  A |      :*|   B |     .=@|   C |      :*|   D |     .=@|
```

## What the runs say
1. WHEN: abrupt, at the very start, and then undone. At step 40 (1 %) the activations have an effective rank of
   .011 of 768 (about 9 directions), the response about 4 of 256, the neurons' contributions are aligned (coherence
   9.4 against 1.0 at init), the Gini is .62, and removing the 384 least contributing neurons loses .10 of the
   response (.03 in the last blocks, .21 in the first). From 5 % on, every indicator walks back monotonically: lost
   share .16, .16, .22, .30, .35, .36; Gini .54 to .22; effective rank of the contribution Gram .12 to .73.
   At the best validation loss (50 %, 4.73) the lost share is .29 to .32. The four runs agree to .01.
2. So in a model this small, training first CREATES concentration (a few shared directions: the unigram and
   early bigram solution) and then SPENDS it: as the loss falls the model recruits its neurons, and the response
   ends as spread as at initialisation. The initialisation is not at .5: the energy and contribution rules already
   find .36 there (Gini .23 from the spread of row norms and of gated activations); only the random rule sits at .50.
3. A FIXED coder hurts more and more as training goes on. 3-bit rounding of the writers: joint KL .0001 at 1 %,
   .003 at 10 %, .04 to .05 at 50 %, .22 to .34 at the end; top-1 agreement 98.8, 95.6, 86, 66 to 71 %. Its LOCAL
   clean error also rises from 5 % on (.012 to .071), so part of the growth is local; but at EQUAL clean error .15
   the joint KL still rises from .01 to .50-.71 (noise) and .05 to .64-.91 (pruning). The trained state is less
   tolerant at equal local error, not more: the later network turns the same relative error of its MLPs into more
   KL. A sharper output distribution is the obvious candidate (the late checkpoints memorise) and it was not
   separated from a change of propagation here.
4. WEIGHT DECAY does not act on concentration, it acts on the final damage. At comparable training loss, with decay
   against the twin (*computed* by interpolation; 50, 75, 100 %):
   lost share -.006, +.001, +.002 (A, B) and -.004, +.005, +.004 (C, D): nothing;
   3-bit clean error within .0013: nothing;
   3-bit joint KL -.011, -.031, -.027 and -.012, -.027, -.021 (10 to 25 % lower, same sign six times of six);
   KL at equal clean error, noise: -.028, -.056, -.060 and -.028, -.054, -.017; pruning: -.047, -.090, -.088 and
   -.036, -.071, -.035 (same sign twelve of twelve);
   validation loss -.07, -.11, -.07 and -.07, -.11, -.04.
   So the decay run is less damaged by the same coder at the same local error and the same training loss, and it
   also generalises better at that loss. The two facts were not separated: both pairs, two seeds, one dose.
   At the same STEP the decay run looks more concentrated (-.004 to -.020) only because it is less advanced.
5. Absorption (joint over plain sum) is not concentration. For noise it stays in .87 to 1.09 everywhere. For
   pruning it is 3.5 at 1 %, 2.0 at 5 %, 1.6 at 10 %, 1.1 at 25 % and under 1 from 50 % on (.88 to .94 at the end:
   sub-additive, the joint KL is then .6 to .9 nat). The super-additivity belongs to the collapsed state, where
   every MLP's error falls in the same few directions; it vanishes as the response spreads. Across cells the lost
   share and that ratio have rho -.92; inside a checkpoint, across runs, -.15.
   What does track concentration inside a checkpoint: the Gini (-.98), the effective rank of the contribution Gram
   (+.87), the 3-bit clean error (+.72) and the 3-bit KL (+.71) (*computed*, residual rank correlations, 28 cells).
6. The pair of journal 293 does not reproduce here. At clean error .15 and the 100 % checkpoint: noise .50-.71
   nat (lost response about 0), plain SVD cut .49-.70 (lost response .15), pruning .64-.91 (.20), neuron deletion
   1.16-1.64 (.21). The SVD cut is the mildest structured class, not the worst, and it removes half of the
   singular directions to reach .15. Deletion costs 2.3 times noise at the same clean error.

## What does not hold
- "Training creates concentration, from .5 to under .35": no. Neither end is right, and the path is not monotonic.
- "Weight decay concentrates": not at comparable loss, in either pair.
- "Absorption worsens as the network learns, in the joint over sum": the ratio falls to under 1.
- "The SVD cut is the dangerous class": not in this model.
- My own P7 mechanism (heavy tails raise the rounding error): the rounding error is lowest in the collapsed state
  and at the end is still under its value at initialisation.

## What a model this small cannot tell
- It is at capacity: 6.8 M block parameters on 2.5 M tokens seen 13 times. It has no spare neurons to leave idle,
  and from 50 % on it memorises (validation loss 4.73 then 5.22 to 5.50). The .23 of Qwen3-0.6B may be what an
  over-parameterised model on a large corpus keeps of the early concentration; this run cannot show that, and a
  one-epoch run on a larger corpus (dclm-edu is on disk) is the experiment that would.
- Two seeds and one dose of decay (.3): the 10 to 25 % lower KL with decay has the same sign everywhere but no
  interval; the seeds differ by less than the effect, which is all that can be said.
- KL at equal local error mixes propagation with the sharpness of the output distribution; a readout that
  normalises by the entropy or uses the logit displacement was not sealed and not run.
- Checkpoint 0 has almost flat logits: its KLs (.002) say little; its ratios near 1 are what linearity gives.
- 8 blocks: the joint over sum of a 26-block chain (1.66 for pruning on the 0.6B) has no room to build here.
- One level (.15), writers of the MLPs only; attention untouched except in the secondary all-matrix coder.

## Deviations
- Vocabulary restricted to the 38,805 train tokens + UNK (sealed). Timing pilot before the seal (sealed).
- `DEVIATION-1.txt`: after the seal, `.double().cpu()` became `.cpu().double()` at five sites of measure.py (MPS has
  no float64; the first measurement stage died on its first line with no number). No other change.
- `report.py` was written after the seal and hashed (07:20:59) before any measurement existed.
- Checkpoint 0 is identical inside a pair tensor by tensor (checked); the file hashes differ (archive metadata).
- Checkpoints kept in `ckpt/` (32 files, 2.0 GB).
