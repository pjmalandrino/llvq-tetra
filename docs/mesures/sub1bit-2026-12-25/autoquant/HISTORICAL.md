# HISTORICAL: the hand-found recipes

**THIS IS THE SEALED TARGET, NOT AN INPUT. NO OPTIMIZER CODE MAY READ THIS FILE, IMPORT A CONSTANT FROM IT, OR BE TUNED AGAINST A NUMBER IN IT.**
Only the final comparison script may open it, after the allocation file has been hashed.

Read on `main` on 2026-12-30. Paths are relative to the repository. Every score is *measured* unless labelled otherwise.

## 1. The recipes

| | 0.6B (instruct) | 4B | 8B | 14B |
|---|---|---|---|---|
| purpose | speculative drafter | published | published | published |
| Tetra | q, k, gate, up, down | q, k, gate, up; down outside blocks 12 to 23 | q, k, o, gate, up; down outside 10 to 26 | q, k, gate, up; down outside 10 to 28 |
| int4 g128 at encoding | v, o | v (36) | v (36) | v (40) |
| int4 g128 grafted after | none | o (36), down 12 to 23 (12) | down 10 to 26 (17) | o (40), down 10 to 28 (19) |
| embedding, head | int4 g64 | int4 g64 | int4 g64 | int4 g64 |
| encoding calibration | dclm-edu, 64 x 2,048 | same | same | same |
| row scales | as encoded | **TRAINED** | **TRAINED** | **TRAINED** |
| kernel b/weight | 2.6021 | 2.5953 | 2.3713 | 2.5217 |
| whole model b/param | 3.0990 | 2.732 | 2.6953 | 2.7305 |
| headline | perplexity only | MMLU **63.37** | MMLU **69.58** | MMLU **75.66** |

Journals: `docs/mesures/draft-0p6b-2026-11-07*`, `docs/data/paper2-chain.csv`, `docs/mesures/dclm-rowscales-2026-09-20*`, `docs/mesures/dclm-14b-rowscales-2026-09-22-brut/`, `docs/mesures/embed-q4-swap-2026-09-23*`, `docs/ETAT.md`.

## 2. What is "with training"

Only the row scales. They are fitted by `ops/llvqtune` with a KL loss on a paid card, the codes frozen, at zero added bits. All three published files carry them. The formats, codes and int4 records use no gradient step.

| | before | after row scales | after int4 grafts and int4 tables |
|---|---|---|---|
| 4B | 57.95 | 61.11 (+3.15) | 63.37 (+2.26) |
| 8B | 64.87 | 68.16 (+3.29) | 69.58 (+1.42) |
| 14B | 72.53 | 74.20 (+1.67) | 75.66 (+1.46) |

Differences are *computed* and may be off by .01 from rounding.

## 3. Is "recover the historical 4B with no post-training" well defined?

**Not yet.** 63.37 includes a training step, and the same composition without it was not found scored in any journal.

What was scored with no training, 4B:

| arm | MMLU | b/param |
|---|---|---|
| Tetra + v int4, dclm-edu | 57.95 | 2.7475 (int8 embedding) |
| same, C4 calibration | 56.37 | same |
| C4, v + o int4 | 58.07 | 3.0097 |
| C4, v + down int4 | 60.44 | 3.2807 |
| C4, v + o + down all int4 | 61.76 | 3.4778 |

Source: `docs/mesures/vod-int4-full-2026-09-18*`, `docs/data/paper2-chain.csv`.
The published composition without training should land near 60 to 61 (*estimated*: 57.95 plus the 2.3 to 2.9 points the grafts bring).
So an untrained 63.37 at 2.732 b/param asks AutoQuant for about 2.4 to 3.4 points that no untrained arm has shown (*computed* from that estimate). The best untrained arm on record is 1.6 points short while spending 27 % more b/param (*computed*).

Three usable readings, to be chosen by the operator:
1. **U, untrained twin.** Match or beat the published composition with its scales left as encoded, at equal bytes. It is well defined after one measurement, and fair.
2. **F, full target.** Reach 63.37 with no training at 2.732 b/param. It is well defined and hard.
3. **T, trained.** Run the same scale training on the automatic allocation and compare with 63.37. It is fair, and needs a paid job or a long local one.

**Noise.** The calibration draw alone moves the 4B's MMLU by 2.92 points, one standard deviation (`docs/ETAT.md:180`). One encoded file cannot establish a 2-point claim. Three draws of both arms are the minimum, and they still leave a standard error near 2.4 on the difference if the arms are unpaired (*computed*). Use the same draws for both arms.

## 4. The 0.6B recipe is a weak target

- It was made for a drafter's speed, not searched for quality.
- It is on the INSTRUCT model. The lab's bench, caches and token ids are on 0.6B-BASE.
- Its only scores are WikiText-2 TEST perplexities: 18.93 for the original, 39.69 coded, 40.30 sealed. AutoQuant never reads that split. They serve here as history only.
- Its KL must be measured fresh, as one more allocation, by the comparison script.

## 5. How the int4 types were found by hand

At 4B, one type at a time from Tetra to int4, 2,280 questions: down +3.79, o +2.77, up +1.88, q +1.81, k +1.30, gate +.97 (`docs/mesures/q5-alloc-int4-2026-09-16*`). About half of o's lead was a winner's curse.
At 8B, down beat o by .77 [.26, 1.28] at equal bytes. The 4B and the 14B still carry o.

## 6. A warning already paid for

- An automatic choice of the 4B's int4 matrices exists: `L/tetra4b/`, journals 219 to 223. At the sealed bytes it lowered the validation KL by 15.5 % and MMLU did not move (-.26 [-.89, +.36]).
- An analytic per-matrix scale map lowered the 4B's perplexity by 14.9 % and its MMLU by 3.06 points (`docs/mesures/errmap-mmlu-4b-2026-09-16*`).
- So the KL on WikiText is not a proxy for the 63.37. The calibration and selection text is part of the target.
