# Method plan: from a recipe for Qwen3-0.6B to a procedure (2026-12-25)

## Verdict

1. Yes, the method is still too specific, but mostly in its evidence and its code. Only one value is set by hand for a given model: S.
2. Storing the first-token state should remove most of the map's exceptions. The rule then becomes short: store that state, neurons in the MLP, products in attention, and deviate only where a splice proves a large enough loss.
3. Two gaps weigh most. No second family has been mapped, and no training run has tested a choice on which the map disagrees with the default.
4. The off-domain gain transfers (read this morning, below), but the model is not usable: 7.6 times the original perplexity on GSM8K. Generality of the method and usability of the model are two separate claims.
5. All of it fits in about 9 h of Mac GPU time (*estimated*), 0 dollar. It needs one 0.72 GB download.

## The procedure, as a stranger would run it

Input: a model with a tied head, no bias and a gated MLP; a bit budget; a calibration text.

1. **Map.** Read the original model. S is the first block from which, in every later block, one constant vector replaces the first token's key and value with less error than the code makes (derived metric). If no such block exists, nothing is stored. Then splice each container into each block, untrained, at equal bits. From block S-1 on, read with the first position restored, since the format stores it.
2. **Choose.** The default for each group (MLP, attention) is the container with the lowest KL summed over blocks. A block deviates only if both hold: the paired margin exceeds 2 standard errors, and the saving is at least 0.11 nat. That floor is 0.03 / 0.26: the held-out KL gap between our two seeds (.722, .751), over the lowest share of a splice prediction that survived training (26 to 37 %, FINDINGS 56). Both come from the 0.6B; the floor is frozen before the second family.
3. **Train.** One command and one budget, stored vectors included. Steps, learning rates and window counts are constants, the same for every model. Ridge and dose are already chosen per block on held-out windows.
4. **Read.** WikiText-2 test once; the off-domain set; zero-shot tasks; b/param of the whole model.

Checked on the two existing maps: of the MLP exceptions, only block 2 of the 1.7B clears both tests, and it disappears once the first position is restored (1.030 to 0.046). Block 0 of the 0.6B is 1.1 standard errors. Heads at block 27 save 0.006 and 0.002 nat, so they are dropped, not explained. One exception survives: heads at block 0 of the 1.7B (0.136 nat, 2.7 se). The trainer has no heads container.

## Steps

GPU jobs share one lane. "CPU" can run beside them. Times are *estimated* from the measured runs unless marked.

| # | what is run | removes | time | gate, written before the run | if it fails |
|---|---|---|---|---|---|
| 0 | Off-domain reading of `CN_s0_g2048` (`ideas2/usable/`) | 2, in part | done, *measured* | excess loss falls off domain as on WikiText (-24 %): C4 -19, DCLM -22, GSM8K -21, ARC -26, docs -21, French -15 % | passed |
| 1 | New file `recipe.py`: `neurons.Pick` over `sink.SinkBox`, automatic S, the chooser, index bits from the MLP width, identity q/k norms for Llama models, total budget 0.973 b/w. Two-block smoke test | 4, 5, code tied to Qwen3 | smoke about 5 min an arm, CPU | S = 3 found alone on the 0.6B; with storage off and the old budget, blocks 0 and 1 of `CN_s0` reproduce (same bits, loss within 1 %) | fix before any GPU run |
| 2 | `global_tune.py` on `CN_s0/recon`, `--windows 512 --steps 3968`: the same 128 windows as the block stage, 8 epochs, as published | 6, protocol | 45 min, GPU; parallel with 1 | validation at most 23.9, NanoQuant's 27.56 brought to our validation scale (*computed*) | claim nothing against NanoQuant at equal data; the final run uses the matched protocol anyway |
| 3 | `recipe.py`, 0.6B, seed 0, neurons and stored state together | 5 | 1 h 35, GPU | at most 22.4: gain. 22.4 to 23.3: neutral, keep storage only if step 4 needs it. Above 23.3: harmful | drop storage; exceptions go back to splices |
| 4 | 1.7B, first 4 blocks trained, the rest original. Arms: neurons only; the raw map's choice (mixed at blocks 0 to 2); neurons and stored state | 3; the untested map | 1 h 10, GPU | the third arm is within 0.03 nat of the best, and the first is worse by more than 0.03 | if all three tie, training erases the exceptions: drop the map from the recipe and keep it as a diagnostic. If the raw map wins, keep the splices and drop the storage rule |
| 5 | Preregister, then map SmolLM2-360M with `carto.py` | 1 | 50 min, GPU | signed predictions: S exists; neurons win at least 90 % of MLP blocks from S-1 on; products win the attention sum | the claim becomes "a procedure that chooses", not "a rule". If the chooser picks another default, step 6 trains that one |
| 6 | SmolLM2-360M trained twice: chosen recipe, and products everywhere | 1 | 2 h 40, GPU, overnight | excess loss at least 12 % lower than products (half of the 0.6B's 24 %) | publish as a one-family result, with this negative in it |
| 7 | 0.6B with half WikiText, half DCLM-edu calibration (cached; C4 stays unseen) | 2 | 1 h 35, GPU, overnight | mean excess over C4, GSM8K, docs and French falls by at least 0.3 nat; WikiText excess rises by at most 10 % | the usability problem is capacity, not calibration text; say so and stop there |

Order: 1 and 2 together, then 3, 4, 5, with 6 and 7 overnight. If step 5 fails, step 4 decides whether the map is still worth publishing.

## The list, challenged

**Not real specificities.** Dose is chosen per block by held-out KL. Steps and learning rates are shared constants; the published methods also fix theirs. k uniform over blocks is an equal-budget rule, and moving bits along depth kept only 26 to 37 % of its prediction. The 2,048 first-token draws are a constant and matter only before block S.

**Reworded.** Point 3: the law is an explanation of the MLP result, not a selector. The splice chooses. No more work on an attention law.

**Missing from the list.**
- Every rule was written after seeing these two models. Only a preregistered third one is a test.
- Our bits are higher than the competitor's: 0.9834 b/w against 0.973 for ShamAN-Q and its NanoQuant reproduction on the 0.6B (*reported*, 2609.38521 section 5.1).
- NanoQuant reads 27.56 as published and 29.21 as reproduced in that paper. Our 26.19 is closer to 27.56 than those two are to each other.
- Whole-model cost: 4.90 b/param with the f16 table, 1.90 with a 4.5-bit table (*computed*; that table's quality was not measured in this run).
- Zero-shot tasks are missing; both published methods report them.
- The code assumes Qwen3: `metric.py` and `sink.py` call q/k norms, and `neurons.py` bills 12 bits an index, too few above 4,096 neurons (the 1.7B has 6,144). `carto.py` corrects this in its own accounts.

**What a reviewer would raise, in order.** One family; unequal bits and calibration data; WikiText only and no tasks; no trained test of the selector; one seed on test; table left out of the bits; not preregistered. They would not raise S, the dose, or block 27.

## Second family: SmolLM2-360M

`HuggingFaceTB/SmolLM2-360M`, revision f8027fd0, checked on the Hub today: 361.8 M parameters, 724 MB in bf16, Apache-2.0, not gated. Llama architecture trained by Hugging Face: 32 blocks, hidden 960, gated SiLU MLP of 2,560, 15 heads on 5 key-value heads, tied table, no bias, no q/k norm. The MLP half of `carto.py` should apply unchanged; the attention half needs the identity norms of step 1.

| alternative | why not first |
|---|---|
| Llama-3.2-1B (1.24 B, tied) | best third model: NanoQuant reports 25.59 for 9.74 on a 1B Llama 3. But the official repository is gated under the Llama 3.2 licence, and training takes about 3 h 30 |
| SmolLM2-1.7B (Apache-2.0, tied) | same lineage as the 360M, about five times the weights |
| OLMo-2-1B (Apache-2.0) | untied head, refused by `carto.py`; its block also normalises differently |
| Gemma-3-1B | gated; extra norms and a mixed attention pattern |

## Smallest publishable package

A short preprint: the 0.6B trained at 0.973 b/w with the matched protocol, on two seeds; its map; the first-token cause of the exceptions; the preregistered SmolLM2-360M map with its two trainings; the off-domain table, unfavourable as it is. Steps 1 to 6 suffice, plus a second seed (1 h 35). The rented run improves the number, not the argument.

Claim: container choice by measured splice at equal bits, with the first-token state as the cause of the exceptions. Not claimed as new: neuron selection against SVD (MoDeGPT, 2408.09632), per-layer measured allocation (ShamAN-Q, 2609.38521), storing the pivot token (IntactKV, 2403.01241). The block where the first-token state appears varies by model, 2 to 7 in ten models, and the state after it is "almost input invariant" (2605.08504): S must be measured, never copied. My searches found no equal-bit chooser between containers; that is weak evidence of novelty.

## To preregister before the rented run

- Model and revision, recipe commit, the S rule and the chooser with its two thresholds.
- Total bits at most 0.973 b/w, stored vectors included; b/param of the whole model beside it.
- Calibration text, windows, steps for both stages, and seeds. No choice after the first run.
- Test split read once a seed, after all seeds end. Report every seed, collapsed ones included.
- Prediction: about 21 on test (19.8 to 23.0, *estimated*). Under 20 is outside that range: a goal, not a prediction.
- Outcomes: below 22.96, beats ShamAN-Q; 22.96 to 27.56, beats NanoQuant only; otherwise, neither.
- The off-domain corpora and the zero-shot list, with their readings published whatever they say.
- Cost ceiling, and the rule that stops the run.
