# Addendum 1 to PREREG-SUB1.md: option table, prices, lots, and a one-seed first pass

Sealed by sha256 and date in `SEAL.txt` before any price is measured and before any automatic arm is built.
Source: `design/DESIGN.md` (Opus agent, 2026-12-30), account rerun by the main session (427,198,208).

## 0. One seed first (operator, 2026-12-30, 18:50)
The operator asked for one seed of the winning recipe against AutoQuant without training, as fast as possible.
- Seed 0 only in this first pass. HAND seed 1 is held (not run).
- Order of the builds: S2, then S1, then S3 if its allocation differs from S2's, then the control X.
- Each arm is read as soon as it is built, on F, V20, C4 and ARC, against HAND seed 0.
- What the first pass can state: the paired difference on F with windows resampled, one seed. It cannot state C1:
  C1 needs both seeds and the same sign on each. A first-pass result is labelled "one seed, not the sealed criterion".
- HAND seed 0's perplexity on V20 is read before the prices exist; no price, level or criterion depends on it.

## 1. Budget
Cap = the bits HAND bills, 427,198,208 with the recipe's account. The recipe's `--bpw` was 0.973 and HAND leaves
1,312,860 bits unused under it; the automatic arms do not get them. Unused bits of each arm are reported.

## 2. Options
84 groups: 28 blocks x {q+k, v+o, MLP}. 308 cells. HAND's level is in every ladder.
- q+k ranks: 240/168, 336/240 (HAND), 480/336. Words of 48 bits.
- v+o value channels: 360, 480 (HAND), 600, 720.
- MLP whole neurons (gate, up, down together): 1,128, 1,464 (HAND), 1,848, 2,280.
Not offered: dropping a group to zero (not in the code), dense Tetra (2.03 b/w in this account, too large a step),
words of 44 bits. Bits of each cell: `design/options.json`.
The first position is stored from block 3 in every arm (S frozen at 3).

## 3. Build
A copy of `recipe_ch.py` that takes a per-block table; the closed forms are untouched. Gate before any arm: the
uniform table reproduces HAND seed 0 bit for bit (same reconstruction hash, same perplexity).

## 4. Prices (departure from the pilot's S2 and S3, stated)
All prices are read on 16 windows of WikiText-2 train, positions 128 to 143 of the seed's permutation: the same draw
as the build, windows the build never fits. This is the reading given to "the seed's draw" in the prereg.
- S1(k, level): group k coded alone at that level with the recipe's coder and its closed-form last matrix, in the
  original model with the first position stored from block 3; KL to the original at the output.
- S2(k, level) = S1(k, level) x R_k / S1(k, HAND), with R_k = < dKL/dy_k , coded_k(x) - original_k(x) > read in the
  assembled HAND model of the same seed, one backward pass.
- S3(k, level): the same with R_k replaced by L_k, the same product read at the state Lost Response predicts from the
  original stream (ridge maps fitted as in the pilot), no assembled model needed.
- R or L at or below zero is floored at 1 % of the median.
The pilot's S2 (weight-space gradient at an anchor) has no meaning for deleted neurons and turned channel bases; this
is why the three arms share S1's curves and differ by one number per group.
S3 is built only if its allocation differs from S2's on at least one group; otherwise it is reported as equal.

## 5. Solver
Exact knapsack by dynamic programming on the bit increments (unit 192 bits), minimising the summed price under the
cap. Ties go to the level nearest HAND.

## 6. Control arm and seed rule (added to the criteria)
- X: S2's levels permuted among blocks within each kind (fixed permutation seed 0), same bits. It separates "an
  informed allocation" from "any non-uniform allocation".
- C1 is passed only if the gain has the same sign on both seeds taken alone, and the arm is also below X with an
  interval excluding 0.

## 7. Lots (token hashes in `design/lots.json`)
- F: validation chunks 20 to 63, 44 windows of 2,048 (sha 72b43079...). The AutoQuant pilot read the second halves of
  these chunks on other models at 2.4 to 3.2 b/w; no model of this comparison has read them.
- V20: validation chunks 0 to 19 (sha 0c12ac7d...).
- C4: 44 windows of 2,048 from the cached validation shard 00001-of-00008, documents after the 453 already read in
  `deep/domain/` (sha 60f7bccd...).
- ARC: the pilot's reading (ARC-Challenge, test split, letter distribution). Reported as KL of the letter distribution
  to the original; accuracy is given but is expected near chance at this perplexity and decides nothing.
Validation chunks 64 to 127 and the WikiText-2 test split are not read.

## 8. Cost announced
About 9.7 h of Mac GPU for two seeds, control included (*estimated*; HAND's log will refine the 45 min a build).
0 dollar.

## 9. What the records already say (so the outcome is not oversold)
- Isolated prices rank the in-place damage poorly after the closed-form refit: rank correlation .118, against .799
  for the in-place gradient (journal 153, *measured*). S1 is expected to fail; S2 is the arm that can pass.
- Expected gain of S2 at zero steps: .05 to .10 nat (*estimated*), the size of the 5 % bar.
- Trained redistributions kept 26 to 37 % of what was predicted before training (journal 56, *measured*).
