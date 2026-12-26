# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.5 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0458, 1.507 | 0.0204, 1.504 | neurons | 55.3% over product | 8.4 |  |
| 1 | 0.0407, 1.507 | 0.0172, 1.504 | neurons | 57.7% over product | 7.9 |  |
| 2 | 0.0554, 1.507 | 0.0296, 1.504 | neurons | 46.6% over product | 7.4 |  |

Winners, coded: neurons 3. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.1419 | nan | 42661536 |
| neurons | 0.0673 | nan | 42594240 |
| best of each block | 0.0673 | nan | 42594240 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 0.1530, 1.499 | product |  |  |  |
| 1 | 0.0069, 1.499 | product |  |  |  |
| 2 | 0.0077, 1.499 | product |  |  |  |

Winners, coded: product 3. Winners, float: not run. Margins over 2 standard errors: 0 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.1676 | nan | 28291680 |
| best of each block | 0.1676 | nan | 28291680 |
