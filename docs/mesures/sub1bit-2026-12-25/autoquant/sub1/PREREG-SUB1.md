# AutoQuant under 1 bit: start point of the historical recipe, and the criteria of the comparison

Written 2026-12-30 before any measurement of this chantier. Sealed by sha256 and date in `SEAL.txt` beside this file.
Local runs only, 0 dollar. Research at SCUB.

## Question

Can a better initial allocation recover part of what training gives? The object compared is the model BEFORE any
gradient step: no block training, no global stage. The closed forms of the recipe (derived metric, closed-form `down`,
dose, stored first position) are part of the recipe and are applied the same way in every arm.

## Part A. The historical recipe before training (runs now)

Object: the recipe of the final run (`N9_channels_s0`, `N9_channels_s1`), same script (`recipe_ch.py --channels`), same
options, same model revision da87bfb6, same calibration (WikiText-2 train, 128 windows), seeds 0 and 1, with
`--steps0 0 --steps 0` and no global stage. Mac GPU.

Validity gates, read on the log of each seed, before the perplexity is read:
- A1. Original model on the 20 validation windows: 11.8176 (to 1e-3).
- A2. Account: total 427,198,208 bits, 0.970019 b/w, 1,464 neurons of 3,072 in each MLP, 480 value channels of 1,024,
  ranks q 336 and k 240, S = 3. Any other value makes the run invalid; it is reported with the gap, not explained.

What is read in part A: only the script's own line, perplexity on the first 20 validation windows of 2,048 tokens
(lot V20, the protocol of every historical number). The reconstructions are saved; nothing else is read on them
before the addendum below is sealed.

Prediction, *estimated*, no consequence attached: excess over the original between 1.00 and 1.25 nat, that is a
perplexity between 32 and 41. Known neighbours, *measured*: 35.67 at 1.0 b/w with the earlier container and zero steps
(journal 113); 21.77 after the nine-times block stage and 19.24 after the global stage for this recipe (seed 0).

## Part B. The comparison (criteria sealed now, option space sealed in an addendum before any automatic arm is built)

Arms, each on seeds 0 and 1, all at zero gradient steps:
- HAND: part A.
- S1: allocation from individually measured sensitivities.
- S2: allocation from the gradient price.
- S3: allocation from the Lost Response price.

Budget: every automatic arm bills at most 427,198,208 bits with the recipe's own account. Unused bits are reported.
The automatic arms draw from the same representations as the recipe (kept neurons, value channels, product ranks,
word width), per block instead of one value for all blocks. The exact option table is the addendum.

Data: prices and allocations use calibration data only (WikiText-2 train, the seed's draw). No validation window
enters a price or a choice. The WikiText-2 test split is not read. Validation chunks 64 to 127 are not read, whole
(the AutoQuant confirmation lot sits in their second halves).

Lots read on every arm, same positions for every reading (KL to the original, top-1 agreement, cross-entropy):
- F (primary): validation windows 20 to 63, whole, 44 windows of 2,048 tokens. The final run's variant was chosen on
  windows 0 to 19, never on these.
- V20 (historical): validation windows 0 to 19.
- C4 and ARC (generalisation): definitions in the addendum, taken from the AutoQuant pilot harness where it has one.

Criteria:
- C1 (primary). An automatic arm "improves the start point" if its mean KL on F is lower than HAND's, seeds pooled and
  paired, windows resampled, 95 % interval entirely below 0, AND the gain is at least 5 % of HAND's KL.
- C2. Perplexity and top-1 on F are reported with the same pairing. A KL gain with a top-1 loss whose interval
  excludes 0 is reported as mixed, not as an improvement.
- C3. Generalisation: an arm that passes C1 but has a higher KL than HAND on C4 with an interval excluding 0 is
  labelled specialised and is not carried to training.
- C4. Among S1, S2, S3, a ranking is claimed only between arms whose paired interval excludes 0.
- C5. Cost of calibration is reported for each arm in GPU seconds and in forward passes, prices included.
- Negative outcome: if no automatic arm passes C1, the statement is "at 0.970 b/w the uniform allocation is not
  beaten by these three prices at zero steps", with the intervals, and step 2 is not run.

Step 2 (not part of this seal): the same training as the final run on the arm that passes C1 and C3, under its own
prereg, with its cost announced and the operator's go. The prediction to seal then: our law final = a Z0 (journal
115 to 125, ratio 0.69 to 0.77 in excess nat) holds across allocations, never tested.

## Departures

Any departure is written beside this file, dated, never inside it.
