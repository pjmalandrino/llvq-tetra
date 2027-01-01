# Predictions for the container map of SmolLM2-360M

Written 2026-12-25, before any splice of this model was run: no KL of any container, coded or float, had been read.
Signed: the agent of `ideas2/family/`, for step 5 of `plan/METHOD-PLAN.md`. This file is not edited after its sha256 is
reported; a deviation is written beside it. It is not timestamped by a third party.

## Object

HuggingFaceTB/SmolLM2-360M, revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49. Llama architecture, 32 blocks, hidden 960,
MLP 2,560, 15 query heads on 5 key-value heads of 64, no q or k norm, tied head. Tool: `ops/sub1bit/carto_any.py`, the
defaults of `carto.py` (1.0 b/w asked, 32 train windows for the moments, 16 others for the KL, seed 0), launched by
`map_smol.sh`. Two passes: the full map ("as is"), then blocks 0 to 4 with `--restore-first` ("restored"), where the first
position leaves the spliced block with the original's state. "Wins" means the lowest coded KL. "Clear" means a paired
margin over 2 standard errors.

## What was known when this was written

- The two Qwen3 maps and their restored readings of blocks 0 to 2 (FINDINGS 79, 81 to 86). The rule comes from them.
- A reading of the original SmolLM2 on 20 validation windows, no splice (`ideas2/family/check-smol.log`, measured): the
  first position's state is ordinary after blocks 0, 1, 2 (1.2 to 1.7 times the median norm) and enormous after block 3
  (208 times), then nearly the same vector in every window (0.23 % of its energy changes) up to block 30. So block 3 makes
  that state. On the 0.6B it is block 2 that makes it, and the recipe's start block there is S = 3 (FINDINGS 70, 79).
- Hence S = 4 is expected here, S-1 = 3. The map does not measure S; the recipe's own rule does.

## Predictions

1. **MLP, body.** Neurons win from block 4 on, in all 28 blocks 4 to 31, as is.
   Refuted if neurons win fewer than 26 of these 28, or if another container wins one of them by more than 0.11 nat.
2. **MLP, the plan's criterion.** Counting blocks S-1 = 3 to 31, block 3 restored and the others as is, neurons win at
   least 27 of 29 (90 %). Refuted at 26 or fewer.
3. **MLP, exceptions.** Any clear win of products or of the mixed point is in blocks 0 to 3. Block 3 is the most likely
   place, since it makes the first position's state: at least one container reads there, as is, more than 0.1 nat and more
   than 3 times its restored KL. Which container breaks is not predicted: it was products on the 0.6B, neurons on the 1.7B.
   Refuted if a clear exception lies at block 4 or later, or if no container behaves that way at block 3.
4. **MLP, the cause.** With the first position restored, neurons win blocks 0 to 3, or are not clearly behind.
   Refuted if another container is clearly ahead of neurons in any of the four. This is the test of the sentence "the
   first position's state explains the exceptions".
5. **MLP, size.** Over blocks 4 to 31, the sum of neurons over the sum of products is between 0.45 and 0.70 (Qwen3, blocks
   3 to 27: 0.54 and 0.58). Outside the range the rule can hold, but its size does not carry over.
6. **Attention.** Products have the lower sum of KL over the 32 blocks, and also over blocks 4 to 31 alone, where no
   first-position accident helps them (Qwen3, blocks 3 to 27, heads over products: 1.17 and 1.49).
   Refuted if heads have the lower sum in either count.
7. **Attention, count.** Products win at least 24 blocks of 32 (Qwen3: 23 and 26 of 28). Refuted at 21 or fewer; 22 or 23
   is a miss of the count and not of the rule.
8. **Attention, exceptions.** Expected at the last block (heads win block 31, as they do block 27 on both Qwen3) and
   possibly at block 0. No cause is claimed for them, and the first position is not claimed to explain them.
9. **The chooser.** The defaults come out as neurons for the MLP and products for attention. With block S-1 on read as the
   format stores it, at most one group deviates by the plan's two thresholds (clear, and at least 0.11 nat).

## What each outcome means

- 1, 2 and 6 hold: the rule "neurons in the MLP, products in attention" carries to a second family.
- 1 or 2 refuted: the claim becomes "a procedure that chooses", not "a rule" (METHOD-PLAN, step 5).
- 4 refuted while 1 holds: the rule stands and its explanation of the exceptions does not carry over.
- 6 refuted: the attention default is specific to Qwen3.

## Confidence, stated before (estimated, a judgement)

1: 80 %. 2: 88 %. 3: 75 %. 4: 75 %. 5: 75 %. 6: 80 %. 7: 65 %. 8, block 31: 60 %. 9: 70 %. The two Qwen3 models are related, so
they count for less than two confirmations. Main reasons this could fail: the MLP is narrower (2.67 times the hidden size
against 3); without q and k norms the size of an error on q or k reaches the attention scores directly, which can hurt
products; three query heads share a key-value head instead of two, which changes what a kept head costs.
