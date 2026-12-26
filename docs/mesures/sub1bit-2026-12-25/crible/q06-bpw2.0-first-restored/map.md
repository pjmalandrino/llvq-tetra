# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 2.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0328, 1.967 | 0.0122, 1.963 | neurons | 62.8% over product | 7.8 |  |
| 1 | 0.0282, 1.967 | 0.0104, 1.963 | neurons | 63.1% over product | 7.5 |  |
| 2 | 0.0379, 1.967 | 0.0142, 1.963 | neurons | 62.6% over product | 7.9 |  |

Winners, coded: neurons 3. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0989 | nan | 55682208 |
| neurons | 0.0368 | nan | 55581600 |
| best of each block | 0.0368 | nan | 55581600 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 0.0935, 2.018 | product |  |  |  |
| 1 | 0.0049, 2.018 | product |  |  |  |
| 2 | 0.0057, 2.018 | product |  |  |  |

Winners, coded: product 3. Winners, float: not run. Margins over 2 standard errors: 0 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.1041 | nan | 38094048 |
| best of each block | 0.1041 | nan | 38094048 |
