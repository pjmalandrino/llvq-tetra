# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 0.5 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.1134, 0.472 | 0.0862, 0.460 | neurons | 24.0% over product | 6.3 |  |
| 1 | 0.0852, 0.472 | 0.0599, 0.460 | neurons | 29.7% over product | 8.6 |  |
| 2 | 0.1106, 0.472 | 0.0902, 0.460 | neurons | 18.4% over product | 5.5 |  |

Winners, coded: neurons 3. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.3091 | nan | 13365024 |
| neurons | 0.2363 | nan | 13036800 |
| best of each block | 0.2363 | nan | 13036800 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 1.0077, 0.460 | product |  |  |  |
| 1 | 0.0190, 0.460 | product |  |  |  |
| 2 | 0.0213, 0.460 | product |  |  |  |

Winners, coded: product 3. Winners, float: not run. Margins over 2 standard errors: 0 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.0480 | nan | 8686944 |
| best of each block | 1.0480 | nan | 8686944 |
