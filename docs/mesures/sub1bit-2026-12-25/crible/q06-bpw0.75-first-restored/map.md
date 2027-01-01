# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 0.75 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0874, 0.760 | 0.0589, 0.745 | neurons | 32.6% over product | 7.0 |  |
| 1 | 0.0681, 0.760 | 0.0421, 0.745 | neurons | 38.2% over product | 7.3 |  |
| 2 | 0.0915, 0.760 | 0.0679, 0.745 | neurons | 25.8% over product | 7.6 |  |

Winners, coded: neurons 3. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.2470 | nan | 21502944 |
| neurons | 0.1688 | nan | 21097920 |
| best of each block | 0.1688 | nan | 21097920 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 0.5448, 0.720 | product |  |  |  |
| 1 | 0.0131, 0.720 | product |  |  |  |
| 2 | 0.0142, 0.720 | product |  |  |  |

Winners, coded: product 3. Winners, float: not run. Margins over 2 standard errors: 0 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.5721 | nan | 13588128 |
| best of each block | 0.5721 | nan | 13588128 |
