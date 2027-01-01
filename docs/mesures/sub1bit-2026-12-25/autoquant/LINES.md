# LINES: Tetra AutoQuant, 0.6B-Base

Final text of 2026-12-30, replaces `LINES-DRAFT.md`. It counts as sealed only once its hash is in `SEAL.sha256`.

## 1. Object

- Model: Qwen/Qwen3-0.6B-Base, revision da87bfb6. 196 matrices.
- Options: Tetra (`matquant_pinned`, sha256 9cd44618) and int4 g128 on the served grid (f16 step, f16 bias).
- Three independent switches: allocation; int4 writer (`r` = plain rounding, today's; `g` = GPTQ on the same grid); inherited-error compensation.
- Independent world: every matrix is coded once per option with the ORIGINAL stream's Hessians. An allocation is assembled, not re-encoded.
- Bench: windows of 1,024 tokens, 256 scored positions (one in four). All 28 blocks are coded. No position is restored. Embedding, head and norms stay original in every arm. Their int4 bytes are counted.
- Reference: the hand-made TYPE pattern re-encoded on Base by the same encoders on the same draw. It is a **transposed recipe**, not the historical file.

## 2. Lots

| lot | content | use |
|---|---|---|
| calibration draws 0, 1, 2 | dclm-edu shard 0, three disjoint blocks of 64 x 2,048 tokens | Hessians |
| FIT 16, SELECT 32, CHECK 32, DEV 4 | WikiText-2 train, first halves of 2,048-token chunks not used by the earlier pilots | clean map; prices and choices; acceptance of a hybrid; code checks |
| PILOT, 64 windows | validation, SECOND 1,024 tokens of chunks 0 to 63 | this experiment |
| CONFIRMATION, 64 windows | validation, SECOND 1,024 tokens of chunks 64 to 127 | the verdict, on three calibration draws, opened once, after the final allocation files and switches are hashed. **Closed in this mission** |
| ARC-Challenge, 300 questions | permutation seed 20261229, already read by an earlier experiment | secondary reading; it selects nothing |

The harness refuses the WikiText-2 test split and the confirmation lot. `test_lots.py` fails if either opens.

**Limits of these lots.**
1. The windows come from the same articles as the first halves, which earlier lots have read.
2. All 64 pilot windows have been read whole by an earlier gate (`duel/gate.py`: the first 131,072 validation tokens). 20 of them were also read by older perplexity runs.
3. **24 of the 64 confirmation windows have been read by exploratory benches**, on other coders and none on an allocation: chunks 64, 65, 72, 75, 76, 77, 79, 81, 82, 83, 84, 86, 88, 91, 94, 97, 100, 102, 111, 112, 120, 124, 125, 127. The other 40 were not, as far as the search below shows.
4. No unread validation text remains after this. There is no second confirmation.

**How this was established.** I searched every `*.py` of `llvq-sub1bit-runs` (not `venv`, `cuda_port`, `autoquant`) for each way validation tokens are loaded, then read the slices. I also read every `result.json` and every `lots.json`. Readers of confirmation windows: `ideas/sink/premise.py`, `coder/kl.py` with 8 windows, `deep/mechanisms/common.py`, and the random draws of `encoder-law/B/code/net.py` and `unify3/C-decision/code/s4_pass.py`, `s8_pass.py`, `s9_pass.py`, `s10_pass.py` (seed 3, positions 20 to 91). The list is in `confirm_audit.json`. A read by deleted code would not appear.
**Rule.** The confirmation's primary statistic uses the 64 windows. The 40 unread ones are reported beside. A verdict stands only if the 40 give the same sign. The 64 stay primary because the earlier reads were on other coders and selected nothing for this workstream.

## 3. Bytes and budgets

Accounting of `rtbits`: f16 tail, f32 row scale, 48-bit words without row padding, int4 g64 embedding, f16 norms. The accountant equals `rtbits` to the byte on the existing sealed file: 143,245,312 B of projections, 230,891,520 B for the model (*measured*).

| category | constraint | min | low | mid | high | max |
|---|---|---|---|---|---|---|
| free | none | 207,552,512 | 218,958,233 | 230,891,520 | 264,581,120 | 321,609,728 |
| production compatible | v int4; o and down Tetra or int4 per block; q, k, gate, up Tetra | 214,892,544 | 220,991,078 | 230,891,520 | 243,352,371 | 255,549,440 |

- Free: 10 %, 20.5 % and 50 % of the range. Production: 15 %, 39.4 % and 70 %. All *computed* in exact bytes.
- `mid` is the byte count of the transposed recipe, the same in both categories.
- The production constraint is read from `persist4e_cuda.rs:888-918` on main. No kernel was run.
- Every allocation lies in [.999 B, B].

## 4. Arms

| arm | price | assembled model needed |
|---|---|---|
| random | none, 8 seeds | no |
| S1 | KL of the original with one matrix coded, each option | no |
| S2 | gradient at the all-Tetra model, times (int4 - Tetra) | yes |
| S3 | the same slope at the coded model estimated by the clean map | no |
| S5 | S3, then the clean-map law on the ambiguous decisions | no |
| S5m | S3, then a direct measure on the same decisions | yes |
| hand | the transposed recipe, `mid` only | no |

Solver: exact knapsack in bytes. S5 and S5m run at `mid`, with the rounded writer, in both categories. Pairwise prices (S4), S1 at the anchor and Fisher prices are not in this version.

**Ambiguity, rule A.** V* is the optimum of the additive problem. For every matrix i and every alternative option o, force it and re-solve at the same budget: Delta(i,o) = V*(forced) - V*. SE(i,o) is the standard error over the 32 windows of the price difference between the two allocations. (i,o) is ambiguous if Delta < 2 SE. At most 24 are evaluated, smallest Delta / SE first. An infeasible one is "constrained".
**Rule B, the approximation.** One byte price lambda, midway between the best refused upgrade and the worst accepted one. (i,o) is ambiguous if the penalised gap is under 2 of its own standard errors. Same cap.
**Use.** Each ambiguous decision gives one whole allocation at the budget. Its KL change is predicted (S5) or measured (S5m) on SELECT. The part the additive prices miss is charged to the forced option, and the problem is solved again. The new allocation is kept if its mean KL on CHECK is lower, by the same method.
Reported for both rules: number flagged, overlap, final KL.

## 5. Statistics

- Primary: mean KL(original || coded), paired by window. rel(a, b) = (D_a - D_b) / D_b, with a 95 % interval from 10,000 paired bootstraps of the windows.
- **Lower beyond noise**: the interval of rel is under 0.
- **Non-inferior**: its upper bound is under **.03**. **Degraded**: its lower bound is above .03. Otherwise **undetermined**.
- Confirmation: D is averaged over the three draws, the windows are resampled jointly, and the three draws must agree in sign (or each lie under .03 for non-inferiority).
- **An arm WINS over S1 if** (i) its KL is lower beyond noise at a selection cost not above 1.25 times S1's, or (ii) it is non-inferior at a selection cost under .5 times S1's.
- Every arm's row carries, beside the KL: top-1 agreement, perplexity, ARC KL, served bytes, the three times (calibration, encoding, selection) and peak memory.
- "On a category" means at two of its three budgets at least, and degraded at none.
- At 4B, MMLU will have its own margin in points. **The number is open. It must be fixed before the 4B stage.**

## 6. Costs, measured

- **Total**: from an empty disk. Hessians + encoding of the options the arm uses + pricing + solving. Every shared step is charged in full to every arm that needs it.
- **Selection**: pricing with all its own preparation (map fit, assembly, teacher passes) + solving. Encoding is excluded.
- **Amortized, one more budget**: solving, plus the exchanges for S5 and S5m.
- **Amortized, one more model**: the total again. No cache transfers between models. Only the code and constants do.
- Peak memory is recorded per stage.

## 7. Lines

| | line | KILL |
|---|---|---|
| A1 | S5 wins over S1, by (i) or (ii), at `mid` in at least one category | It wins neither way in either category: the exchanges by the law leave the allocator |
| A1b | S5 is lower beyond noise than its own first stage S3 in at least one category | Not lower in either: the exchanges add nothing, whatever A1 says |
| A2 | S5 is non-inferior to S5m in both categories | Degraded in one, or S5 costs more than S5m while S5m is not worse: a direct measure replaces the law |
| A3 | Total cost of S5 is under .8 times S1's | At or over 1.0 |
| A3b | Selection cost of S5 is under .5 times S1's | At or over 1.0 |
| A4 | S1 is non-inferior to every other arm, at every budget of both categories | Degraded against one same arm at two budgets of a category: S1 is not the default |
| A4b | **S3 wins over S1 by way (ii)** in both categories | S3 degraded at two budgets of a category, or its selection cost at or over .5 |
| A5 | S1 is lower than the mean of the 8 random allocations by 10 % or more, at every budget, free | Under 3 % at two budgets |
| A6 | The order S1 under random holds after sequential encoding at `mid` (not in this experiment) | S1 not under random |
| A7 | **RECOVERY**: at `mid`, S1 is non-inferior to the transposed recipe, in both categories | Degraded |
| A8 | At `mid`, S1 is lower than it by 3 % or more, interval under 0, free | none; else reported as non-inferior or undetermined |
| A9 | S2 is lower than S1 beyond noise at `low`, free | none |
| R1 | Rules A and B: at least 80 % of rule B's flags are flagged by A, at `mid`, S3 prices, free | none; decides if B may replace A |
| W1 | At `mid`, transposed recipe: the GPTQ writer lowers the KL by 3 % or more, interval under 0 | Under 1 % |
| C1 | The stream target lowers the all-Tetra KL by 10 % or more, 3 draws | Under 3 % |
| C2 | The law's dose beats full dose beyond noise | Not beyond noise |

- A7 is judged on S1, the default arm. The same non-inferiority reading against the transposed recipe is reported beside for S3, S5 and S5m. It is **secondary**.
- C1, C2 and A6 are not run here. Their code does not exist. It needs its own seal before it runs.
- The pilot uses one calibration draw. **Its readings are provisional and no KILL is final.** The verdict belongs to the confirmation lot.
- For the pilot, KL differences below about 2 % depend on the draw as well as on the windows, and the draw is not sampled.

Inherited-error compensation (C1, C2) and sequential encoding (A6) are the planned SECOND experiment, with their own seal. They are not judged by this one.
