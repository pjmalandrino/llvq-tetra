# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.5 b/w asked. KL on 4 windows of 2048 tokens of the train split, 8 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 9 | 0.0187, 1.507 | 0.0090, 1.504 | neurons | 51.6% over product | 11.6 |  |

Winners, coded: neurons 1. Winners, float: not run. Margins over 2 standard errors: 1 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0187 | nan | 14220512 |
| neurons | 0.0090 | nan | 14198080 |
| best of each block | 0.0090 | nan | 14198080 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 9 | 0.0099, 1.499 | product |  |  |  |

Winners, coded: product 1. Winners, float: not run. Margins over 2 standard errors: 0 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0099 | nan | 9430560 |
| best of each block | 0.0099 | nan | 9430560 |
