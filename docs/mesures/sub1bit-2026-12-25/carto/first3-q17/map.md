# Container map of Qwen/Qwen3-1.7B-Base

Revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.0389, 0.982 | 0.0295, 0.977 | 0.0343, 0.978 | mixed | 14.2% over neurons | 0.9 |  |
| 1 | 0.0335, 0.982 | 0.0166, 0.977 | 0.0232, 0.978 | mixed | 28.6% over neurons | 1.7 |  |
| 2 | 0.2705, 0.982 | 0.0980, 0.977 | 1.0304, 0.978 | mixed | 63.8% over product | 27.9 |  |

Winners, coded: mixed 3. Winners, float: not run. Margins over 2 standard errors: 1 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.3429 | nan | 111246624 |
| mixed | 0.1441 | nan | 110668248 |
| neurons | 1.0879 | nan | 110779008 |
| best of each block | 0.1441 | nan | 110668248 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.2530, 0.996 | 0.0762, 0.932 | heads | 69.9% over product | 2.4 |  |
| 1 | 0.0050, 0.996 | 0.0831, 0.932 | product | 94.0% over heads | 1.4 |  |
| 2 | 0.0058, 0.996 | 0.0087, 0.932 | product | 33.1% over heads | 6.7 |  |

Winners, coded: product 2, heads 1. Winners, float: not run. Margins over 2 standard errors: 2 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.2638 | nan | 37579392 |
| heads | 0.1680 | nan | 35174868 |
| best of each block | 0.0870 | nan | 36777884 |
