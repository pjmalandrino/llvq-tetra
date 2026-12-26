# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.0738, 0.989 | 0.0494, 0.978 | 0.0420, 0.982 | neurons | 14.9% over mixed | 3.3 |  |
| 1 | 0.0594, 0.989 | 0.0355, 0.978 | 0.0321, 0.982 | neurons | 9.5% over mixed | 3.6 |  |
| 2 | 0.0826, 0.989 | 0.0616, 0.978 | 0.0557, 0.982 | neurons | 9.5% over mixed | 5.1 |  |

Winners, coded: neurons 3. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.2158 | nan | 28013280 |
| mixed | 0.1464 | nan | 27687648 |
| neurons | 0.1299 | nan | 27815520 |
| best of each block | 0.1299 | nan | 27815520 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.3176, 0.980 | 0.1150, 0.930 | heads | 63.8% over product | 11.6 |  |
| 1 | 0.0102, 0.980 | 0.0091, 0.934 | heads | 11.4% over product | 2.2 |  |
| 2 | 0.0109, 0.980 | 0.0224, 0.934 | product | 51.2% over heads | 5.3 |  |

Winners, coded: heads 2, product 1. Winners, float: not run. Margins over 2 standard errors: 3 of 3.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.3387 | nan | 18489312 |
| heads | 0.1464 | nan | 17605072 |
| best of each block | 0.1350 | nan | 17890260 |
