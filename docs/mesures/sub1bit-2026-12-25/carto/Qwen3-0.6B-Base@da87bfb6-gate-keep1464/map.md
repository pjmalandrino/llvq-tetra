# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.0 b/w asked. KL on 20 windows of 2048 tokens of the validation split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 20 | 0.0189 (0.0115), 0.967 | neurons |  |  | neurons |

Winners, coded: neurons 1. Winners, float: neurons 1. Margins over 2 standard errors: 0 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| neurons | 0.0189 | 0.0115 | 9122560 |
| best of each block | 0.0189 | 0.0115 | 9122560 |
