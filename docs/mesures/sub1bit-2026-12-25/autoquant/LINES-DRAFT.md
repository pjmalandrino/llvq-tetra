# LINES, DRAFT, NOT SEALED

**Superseded on lots, budgets and tests by `LINES.md` (2026-12-30).** Lots there: pilot = second halves of validation chunks 0 to 63; confirmation = second halves of chunks 64 to 127; no test split.


**Draft of 2026-12-30. The operator approves before anything is hashed. No measurement may start on these lines before that.**

## Object and lots

Model: Qwen3-0.6B-Base, revision da87bfb6. Encoders: Tetra (`matquant_pinned`, sha256 to be recorded) and int4 g128.
Bench: windows of 1,024, one position in four, position 0 of the stream not restored, all 28 blocks coded. This is the served form. The older bench form (block 0's attention original, position 0 restored) is printed beside.

| lot | source | use |
|---|---|---|
| calibration, 3 draws | dclm-edu, 64 x 2,048 each, disjoint | Hessians, encoder targets |
| fit | WikiText-2 train, 16 windows not used before | clean map |
| selection | WikiText-2 train, 32 windows not used before | every price and every choice |
| check | WikiText-2 train, 32 other windows | acceptance of an exchange in S5 and S5m |
| evaluation | WikiText-2 VALIDATION, chunks 128 to 191 | the lines, opened once, after the allocations are hashed |
| reserve | VALIDATION, chunks 192 to 255 | one confirmation, if the operator asks |

Validation chunks 0 to 127 were read by earlier experiments. **The test split is never read.** `sandbox.py` and `smoke` read it by default, so the harness forbids both defaults.
Held out with no retuning: 1.7B, then 4B. Same code, same constants, same lots by rule.

## Statistic

Primary: mean KL(original || coded) over the 64 evaluation windows, paired window by window.
"Beyond noise" means: |mean difference| > 2 paired standard errors, AND the same sign on the 3 calibration draws.
Beside: top-1 agreement, perplexity, served bytes by the accountant, clock per stage, peak memory.
Budgets: B10 = 218.4 MB, B21 = 230.9 MB, B50 = 264.3 MB. Arms compared must agree in bytes within .1 %.

## Gates, before any line

- The accountant equals `rtbits` to the byte on the existing 0.6B sealed file.
- The Python int4 equals the served record bit for bit on 4 matrices.
- An allocation assembled from the cache equals the same allocation built directly.
- The four blindness tests of `DESIGN.md` section 5 pass, and their mutant fails.

## Lines, with odds that each HOLDS

| | line | odds | KILL |
|---|---|---|---|
| A1 | The hybrid S5 has a lower KL than S1 beyond noise on at least one budget | .20 | On none of three: the law leaves the allocator |
| A2 | S5 beats S5m, its measured twin, beyond noise on at least one budget | .05 | On none: no use of the law at this step is claimed |
| A3 | Total cost of S5, preparation and shared encoding included, is under .8 times S1's | .75 | At or over 1.0 times |
| A3b | Pricing cost alone, encoding set aside, is under .5 times S1's | .80 | At or over 1.0 times |
| A4 | S1 is within 3 % of the lowest KL found by any arm, at all three budgets | .60 | More than 10 % above it on two budgets |
| A5 | S1 beats the mean of the 8 random sets by 10 % or more, at all three budgets | .75 | Under 3 % on two budgets: allocation is not a lever on this menu |
| A6 | The order of S1, S5 and random is the same after sequential encoding, at B21 | .75 | S1 no longer under random |
| A7 | RECOVERY: at B21 the automatic allocation's KL is not above the hand-made recipe's beyond noise | .85 | Above beyond noise on 3 draws |
| A8 | BEAT: it is lower than the hand-made recipe's by 3 % or more, beyond noise | .65 | none; a failure is reported as a tie |
| A9 | Prices at the anchor (S1a or S2) beat S1 at B10 beyond noise | .45 | none; decides the default at small budgets |
| C1 | Stream target C3 lowers the all-Tetra KL by 10 % or more against C1, 3 draws | .50 | Under 3 %: the compensation lever is closed on Tetra |
| C2 | The law's dose C4 beats full dose beyond noise | .10 | Not beyond noise: C4 is dropped |
| W1 | At B21, GPTQ-written int4 lowers the KL by 3 % or more against rounded int4, same allocation | .60 | Under 1 % |
| X1 | The levers add: KL with all switches is within 20 % of the product of their separate ratios | .50 | none, descriptive |

A7 and A8 use the hand-made TYPE pattern re-encoded on the Base model by the same encoder and on the same draws. It is a transposed recipe, and the report must say so.
A failed KILL ends its lever on the 0.6B. No second version of a killed arm is run in the same mission.

## Ablation

At B21, from the default (S1, rounded int4, inherit C1, encoder scales), each switch is changed alone: `alloc` to random, `alloc` to S5, `writer4` to gptq, `inherit` to C3, `scales` to closed. Then all winners together. Six encodings a draw.

## Cost lines

Every arm reports, from an empty disk: calibration, encoding of the options it needs, pricing, solving, final encoding. Shared steps are charged in full to each arm that needs them. S1a and S2 pay for the anchor.

## Transfer, sealed with the rest

- 1.7B-Base: A1, A4 and A7 are read again with no constant changed. There is no hand-made recipe at 1.7B, so A7 uses the same transposed pattern.
- 4B: the reading U, F or T of `HISTORICAL.md` section 3 is chosen by the operator before the 0.6B lines are sealed.

## Known weaknesses of these lines

- One family (Qwen3) until the new-architecture stage.
- The evaluation text is WikiText. A gain there may not reach MMLU; it did not on the 4B.
- Three calibration draws bound the draw noise poorly.
