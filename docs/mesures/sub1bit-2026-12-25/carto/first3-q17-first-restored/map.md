# Container map of Qwen/Qwen3-1.7B-Base

Revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.0378, 0.982 | 0.0257, 0.977 | 0.0228, 0.978 | neurons | 11.5% over mixed | 4.8 |  |
| 1 | 0.0324, 0.982 | 0.0156, 0.977 | 0.0136, 0.978 | neurons | 13.1% over mixed | 4.1 |  |
| 2 | 0.0619, 0.982 | 0.0507, 0.977 | 0.0456, 0.978 | neurons | 10.1% over mixed | 4.2 |  |

Winners, coded: neurons 3. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.1321 | nan | 111246624 |
| mixed | 0.0921 | nan | 110668248 |
| neurons | 0.0819 | nan | 110779008 |
| best of each block | 0.0819 | nan | 110779008 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.1499, 0.996 | 0.0730, 0.932 | heads | 51.3% over product | 4.5 |  |
| 1 | 0.0049, 0.996 | 0.0062, 0.932 | product | 20.0% over heads | 2.7 |  |
| 2 | 0.0058, 0.996 | 0.0084, 0.932 | product | 31.5% over heads | 6.1 |  |

Winners, coded: product 2, heads 1. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.1606 | nan | 37579392 |
| heads | 0.0876 | nan | 35174868 |
| best of each block | 0.0837 | nan | 36777884 |
