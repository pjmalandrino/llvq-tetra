# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 0.5 b/w asked. KL on 4 windows of 2048 tokens of the train split, 8 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 9 | 0.0400, 0.472 | 0.0285, 0.460 | neurons | 28.7% over product | 7.5 |  |

Winners, coded: neurons 1. Winners, float: not run. Margins over 2 standard errors: 1 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0400 | nan | 4455008 |
| neurons | 0.0285 | nan | 4345600 |
| best of each block | 0.0285 | nan | 4345600 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 9 | 0.0187, 0.460 | product |  |  |  |

Winners, coded: product 1. Winners, float: not run. Margins over 2 standard errors: 0 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0187 | nan | 2895648 |
| best of each block | 0.0187 | nan | 2895648 |
