# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0727, 0.989 | 0.0418, 0.982 | neurons | 42.6% over product | 9.1 |  |
| 1 | 0.0562, 0.989 | 0.0322, 0.982 | neurons | 42.7% over product | 8.0 |  |
| 2 | 0.0813, 0.989 | 0.0556, 0.982 | neurons | 31.6% over product | 8.8 |  |

Winners, coded: neurons 3. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.2102 | nan | 28013280 |
| neurons | 0.1295 | nan | 27815520 |
| best of each block | 0.1295 | nan | 27815520 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 0.3222, 0.980 | product |  |  |  |
| 1 | 0.0102, 0.980 | product |  |  |  |
| 2 | 0.0110, 0.980 | product |  |  |  |

Winners, coded: product 3. Winners, float: not run. Margins over 2 standard errors: 0 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.3434 | nan | 18489312 |
| best of each block | 0.3434 | nan | 18489312 |
