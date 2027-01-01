# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.0 b/w asked. KL on 20 windows of 2048 tokens of the validation split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 20 | 0.0414 (0.0249), 0.989 | 0.0311 (0.0186), 0.984 | 0.0185 (0.0109), 0.982 | neurons | 40.5% over mixed | 29.0 | neurons |

Winners, coded: neurons 1. Winners, float: neurons 1. Margins over 2 standard errors: 1 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0414 | 0.0249 | 9337760 |
| mixed | 0.0311 | 0.0186 | 9289056 |
| neurons | 0.0185 | 0.0109 | 9271840 |
| best of each block | 0.0185 | 0.0109 | 9271840 |
