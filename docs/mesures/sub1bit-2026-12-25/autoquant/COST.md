# COST: what the 0.6B mission takes

**Superseded on lots, budgets and tests by `LINES.md` (2026-12-30).** Lots there: pilot = second halves of validation chunks 0 to 63; confirmation = second halves of chunks 64 to 127; no test split.


Draft of 2026-12-30. All totals are *computed* or *estimated* from cited logs. Nothing was measured for this file.
Machine: Mac, 16 cores, 64 GB. Price: 0 dollar. **No paid job is authorized and none is needed at 0.6B or 1.7B.**

## 1. Unit costs, 0.6B

| unit | value | label and source |
|---|---|---|
| one assembled model, one window of 1,024 | .18 s GPU | *measured*, `L/theory10/interact/`, journal 324 |
| one law propagation of a combination, one window | .20 s GPU | same |
| one group alone, one window, suffix only | .127 s GPU | *computed*: 223.6 s, 55 groups, 32 windows, `L/theory10/choice2/` |
| clean map fit; its pass | 7.3 s; 28.1 s for 55 groups on 32 windows | *measured*, same |
| gradient pass at the anchor, 32 windows | 118 s | *measured*, same |
| sampled Fisher at the original | 93.3 s | *measured*, same |
| one Tetra matrix, 4 threads | 9.7 s CPU wall | *computed*, `L/P3.log` |
| whole Tetra encode, v and o in int4, 12 threads | 1,012 s | *measured*, `docs/mesures/draft-0p6b-2026-11-07-brut/smoke.txt` |
| whole GPTQ int4 set | about 140 s | *computed*, file times of `L/shuffle/w/q_g3i0` |
| peak memory of a sandbox run | 5.3 to 6.2 GB | *measured*, `L/P3.log`, `A.log` |

The peak memory of the KL benches was not found in a log. The harness must record it.

## 2. Preparation and pricing, one calibration draw

M = 196, O = 2, selection on 32 windows. *Computed* from section 1.

| step | GPU | CPU wall | needed by |
|---|---|---|---|
| Hessians of the original, teacher logits | about 5 min (*estimated*) | 0 | all |
| 196 Tetra matrices, one job at 4 threads | 0 | 32 min | all |
| 196 int4, rounded and GPTQ | 0 | 3 min | all |
| S1, 392 singles | 27 min | 0 | S1, S4, S5 with an S1 first stage |
| S1a, 196 moves at the anchor | 19 min | 0 | S1a |
| S2 gradient, S2f Fisher | 4 min | 0 | S2 |
| S3, fit and 392 option errors | 3.5 min | 0 | S3, S5 |
| S4, Gram as a separate pass | 22 min; near 0 if the sketches are kept during S1 | minutes | S4 |
| S5, at most 49 exchanges by the law | 5 min | 0 | S5 |
| S5m, the same 49 measured | 5 min | 0 | S5m |
| knapsack solves | 0 | seconds | all |
| evaluation, 15 allocations at 3 budgets, 64 windows | 9 min | 0 | all |
| **sum** | **about 1 h 40** | **about 35 min** | |

**Totals per arm** without the shared encode, which every arm pays (35 min CPU, 5 min GPU):

| arm | own GPU |
|---|---|
| S0 | 0 |
| S1 | 27 min |
| S1a | 19 min |
| S2 | 2 min |
| S3 | 3.5 min |
| S4 | 27 to 49 min |
| S5 with an S3 first stage | 8.5 min |

So the encoding, not the pricing, is the main fixed cost. S5 costs about a third of S1's own pricing, and about .7 times S1's total once the shared encode is charged (*computed*: 48.5 against 67 min). So a bar of .5 on totals is out of reach with these figures, and line A3 is drafted at .8. See `OPEN-QUESTIONS.md`, question 5.

## 3. Recommended first experiment

One calibration draw, independent world, no compensation: S0 (8 draws), S1, S2, S3, and the transposed hand-made pattern, at three budgets, with both int4 writers.
- GPU: about 55 min (*computed*: 5 + 27 + 4 + 3.5 + about 14 of evaluation for the two writers). CPU: 35 min, which can overlap.
- Code before it: the four Python pieces of `INVENTORY.md` section 7, about 1 h 30 of my working time beyond the encode (*estimated*).
- It answers: does the chooser matter, by how much, does the law have room, and is the int4 writer the better lever.
- **Stop rule.** If S1 is within 3 % of the best arm at all budgets, S4 and S5 are not run beyond their KILL reading.
- It is one draw, so it reads sizes and gives no verdict.

## 4. The whole 0.6B mission

| block | GPU | CPU wall |
|---|---|---|
| section 2, three calibration draws | 5 h | 1 h 45 |
| compensation: C1, C3 and C4 on all-Tetra, 3 draws, 9 sequential encodes | 1 h 30 (capture about 10 min each) | 5 h |
| sequential encoding of finalists: 3 allocations, 3 draws, at B21 | 1 h 30 | 5 h |
| ablation at B21: 6 encodes, 1 draw | 1 h | 3 h 15 |
| gates, reruns, margin of 30 % | 2 h 40 | 4 h 30 |
| **total** | **about 12 h** | **about 20 h** |

- The sequential encodes take 32 min of CPU each. Three at 4 threads side by side leave 4 cores to the operator and cut the 20 h to about 8 h of wall (*estimated*).
- GPU blocks wait for the lock held by the fundamental research. At a 60 / 40 split this is two to three nights of the machine (*estimated*).

## 5. Later stages, locally

| | 1.7B | 4B |
|---|---|---|
| weights, relative to the 0.6B | 3.2 | 8.25 |
| download | none (Base is on disk) | about 8 GB, needs a yes |
| one Tetra encode | about 1 h 40 at 4 threads (*estimated*) | 1 h 47 (*measured*, dclm-4b-2026-09-18) |
| S1, 32 windows | 1 h 25 (*estimated*, scaled by weights) | 4 h 45 (*estimated*) |
| S3, 32 windows | 11 min (*estimated*) | 35 min (*estimated*) |
| quality reading | same KL bench | MMLU on Metal: 44 min for 2,280 questions (*measured*, `docs/archive/plan-de-test-v2-cuda.md`); 4 h 30 for the census (*estimated*) |
| **stage total** | **about 10 h** | **30 to 40 h with 3 draws and 2 arms** |

At 4B, S1 becomes the expensive arm. That is where a cheap chooser (S3, 35 min) pays, even if it only ties.
The 4B memory of S1 on the Mac was not checked. A cheap map on the 4B peaked at 14.28 GB (*measured*, errmap log).

## 6. What would need a paid job. None is authorized.

- Training the row scales of an automatic allocation at 4B (reading T): about 4 dollars last time (*measured*, `docs/data/jobs.csv`).
- Any MMLU through the served CUDA kernel, and any speed figure on a card.
- The 14B encode: 15 dollars on a card last time. The 8B encodes on the Mac in 3 h 47 (*measured*, 13,629 s, `docs/mesures/dclm-8b-2026-09-21-brut/run.log`).
- A MoE of the 30B class: not costed.
