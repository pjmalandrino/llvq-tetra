# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.0873, 0.989 | 0.1961, 0.978 | 0.2787, 0.982 | product | 55.5% over mixed | 1.1 |  |
| 1 | 0.0604, 0.989 | 0.0363, 0.978 | 0.0355, 0.982 | neurons | 2.1% over mixed | 0.7 |  |
| 2 | 0.9499, 0.989 | 0.2399, 0.978 | 0.2590, 0.982 | mixed | 7.4% over neurons | 4.6 |  |

Winners, coded: product 1, neurons 1, mixed 1. Winners, float: not run. Margins over 2 standard errors: 1 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.0976 | nan | 28013280 |
| mixed | 0.4722 | nan | 27687648 |
| neurons | 0.5732 | nan | 27815520 |
| best of each block | 0.3627 | nan | 27838816 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.4985, 0.980 | 1.1759, 0.930 | product | 57.6% over heads | 3.1 |  |
| 1 | 0.0114, 0.980 | 0.2319, 0.934 | product | 95.1% over heads | 1.4 |  |
| 2 | 0.0112, 0.980 | 0.0263, 0.934 | product | 57.6% over heads | 6.5 |  |

Winners, coded: product 3. Winners, float: not run. Margins over 2 standard errors: 2 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.5211 | nan | 18489312 |
| heads | 1.4341 | nan | 17605072 |
| best of each block | 0.5211 | nan | 18489312 |
