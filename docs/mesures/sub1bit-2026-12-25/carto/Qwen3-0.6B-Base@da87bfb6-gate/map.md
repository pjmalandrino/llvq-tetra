# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.0 b/w asked. KL on 20 windows of 2048 tokens of the validation split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 20 | 0.0128 (0.0055), 0.980 | 0.0157 (0.0135), 0.934 | product | 18.2% over heads | 3.9 | product |

Winners, coded: product 1. Winners, float: product 1. Margins over 2 standard errors: 1 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0128 | 0.0055 | 6163104 |
| heads | 0.0157 | 0.0135 | 5877916 |
| best of each block | 0.0128 | 0.0055 | 6163104 |
