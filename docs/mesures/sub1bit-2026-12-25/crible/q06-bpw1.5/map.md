# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 1.5 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0485, 1.507 | 0.0260, 1.504 | neurons | 46.4% over product | 7.4 |  |
| 1 | 0.0413, 1.507 | 0.0180, 1.504 | neurons | 56.5% over product | 7.8 |  |
| 2 | 0.5919, 1.507 | 0.1532, 1.504 | neurons | 74.1% over product | 20.6 |  |
| 3 | 0.0534, 1.507 | 0.0239, 1.504 | neurons | 55.2% over product | 9.8 |  |
| 4 | 0.0383, 1.507 | 0.0156, 1.504 | neurons | 59.2% over product | 23.6 |  |
| 5 | 0.0284, 1.507 | 0.0137, 1.504 | neurons | 51.6% over product | 17.9 |  |
| 6 | 0.0243, 1.507 | 0.0110, 1.504 | neurons | 54.7% over product | 20.7 |  |
| 7 | 0.0205, 1.507 | 0.0100, 1.504 | neurons | 51.1% over product | 26.0 |  |
| 8 | 0.0185, 1.507 | 0.0092, 1.504 | neurons | 50.2% over product | 17.4 |  |
| 9 | 0.0167, 1.507 | 0.0081, 1.504 | neurons | 51.6% over product | 23.3 |  |
| 10 | 0.0164, 1.507 | 0.0074, 1.504 | neurons | 55.2% over product | 23.2 |  |
| 11 | 0.0137, 1.507 | 0.0074, 1.504 | neurons | 46.0% over product | 25.3 |  |
| 12 | 0.0131, 1.507 | 0.0068, 1.504 | neurons | 48.2% over product | 36.4 |  |
| 13 | 0.0115, 1.507 | 0.0064, 1.504 | neurons | 44.1% over product | 37.2 |  |
| 14 | 0.0118, 1.507 | 0.0065, 1.504 | neurons | 45.3% over product | 28.1 |  |
| 15 | 0.0125, 1.507 | 0.0063, 1.504 | neurons | 49.3% over product | 30.5 |  |
| 16 | 0.0199, 1.507 | 0.0079, 1.504 | neurons | 60.1% over product | 34.3 |  |
| 17 | 0.0157, 1.507 | 0.0069, 1.504 | neurons | 56.1% over product | 33.8 |  |
| 18 | 0.0187, 1.507 | 0.0079, 1.504 | neurons | 57.6% over product | 38.4 |  |
| 19 | 0.0262, 1.507 | 0.0104, 1.504 | neurons | 60.4% over product | 17.9 |  |
| 20 | 0.0286, 1.507 | 0.0106, 1.504 | neurons | 63.1% over product | 10.2 |  |
| 21 | 0.0354, 1.507 | 0.0130, 1.504 | neurons | 63.3% over product | 7.5 |  |
| 22 | 0.0422, 1.507 | 0.0158, 1.504 | neurons | 62.7% over product | 6.0 |  |
| 23 | 0.0477, 1.507 | 0.0212, 1.504 | neurons | 55.5% over product | 5.3 |  |
| 24 | 0.0542, 1.507 | 0.0247, 1.504 | neurons | 54.4% over product | 4.6 |  |
| 25 | 0.0603, 1.507 | 0.0262, 1.504 | neurons | 56.5% over product | 4.3 |  |
| 26 | 0.0988, 1.507 | 0.0507, 1.504 | neurons | 48.7% over product | 6.4 |  |
| 27 | 0.1231, 1.507 | 0.0549, 1.504 | neurons | 55.4% over product | 12.6 |  |

Winners, coded: neurons 28. Winners, float: not run. Margins over 2 standard errors: 28 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.5319 | nan | 398174336 |
| neurons | 0.5798 | nan | 397546240 |
| best of each block | 0.5798 | nan | 397546240 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 0.3017, 1.499 | product |  |  |  |
| 1 | 0.0073, 1.499 | product |  |  |  |
| 2 | 0.0078, 1.499 | product |  |  |  |
| 3 | 0.0087, 1.499 | product |  |  |  |
| 4 | 0.0115, 1.499 | product |  |  |  |
| 5 | 0.0097, 1.499 | product |  |  |  |
| 6 | 0.0080, 1.499 | product |  |  |  |
| 7 | 0.0081, 1.499 | product |  |  |  |
| 8 | 0.0064, 1.499 | product |  |  |  |
| 9 | 0.0093, 1.499 | product |  |  |  |
| 10 | 0.0083, 1.499 | product |  |  |  |
| 11 | 0.0102, 1.499 | product |  |  |  |
| 12 | 0.0069, 1.499 | product |  |  |  |
| 13 | 0.0067, 1.499 | product |  |  |  |
| 14 | 0.0073, 1.499 | product |  |  |  |
| 15 | 0.0085, 1.499 | product |  |  |  |
| 16 | 0.0084, 1.499 | product |  |  |  |
| 17 | 0.0106, 1.499 | product |  |  |  |
| 18 | 0.0086, 1.499 | product |  |  |  |
| 19 | 0.0094, 1.499 | product |  |  |  |
| 20 | 0.0096, 1.499 | product |  |  |  |
| 21 | 0.0110, 1.499 | product |  |  |  |
| 22 | 0.0118, 1.499 | product |  |  |  |
| 23 | 0.0084, 1.499 | product |  |  |  |
| 24 | 0.0084, 1.499 | product |  |  |  |
| 25 | 0.0104, 1.499 | product |  |  |  |
| 26 | 0.0173, 1.499 | product |  |  |  |
| 27 | 0.0169, 1.499 | product |  |  |  |

Winners, coded: product 28. Winners, float: not run. Margins over 2 standard errors: 0 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.5572 | nan | 264055680 |
| best of each block | 0.5572 | nan | 264055680 |
