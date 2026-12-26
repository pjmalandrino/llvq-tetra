# Container map of Qwen/Qwen3-1.7B-Base

Revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1. Untrained splices, one group at a time, 1.0 b/w asked. KL on 2 windows of 512 tokens of the train split, 8 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 20 | 0.1086 (0.0745), 0.982 | 0.0933 (0.0698), 0.977 | 0.0823 (0.0621), 0.978 | neurons | 11.8% over mixed | 20.9 | neurons |

Winners, coded: neurons 1. Winners, float: neurons 1. Margins over 2 standard errors: 1 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.1086 | 0.0745 | 37082208 |
| mixed | 0.0933 | 0.0698 | 36889416 |
| neurons | 0.0823 | 0.0621 | 36926336 |
| best of each block | 0.0823 | 0.0621 | 36926336 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 20 | 0.0214 (0.0110), 0.996 | 0.0181 (0.0147), 0.932 | heads | 15.3% over product | 0.6 | product |

Winners, coded: heads 1. Winners, float: product 1. Margins over 2 standard errors: 0 of 1.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0214 | 0.0110 | 12526464 |
| heads | 0.0181 | 0.0147 | 11724956 |
| best of each block | 0.0181 | 0.0147 | 11724956 |
