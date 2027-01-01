# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 2.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0343, 1.967 | 0.0125, 1.963 | neurons | 63.6% over product | 7.8 |  |
| 1 | 0.0288, 1.967 | 0.0108, 1.963 | neurons | 62.6% over product | 7.7 |  |
| 2 | 0.4784, 1.967 | 0.0933, 1.963 | neurons | 80.5% over product | 15.9 |  |
| 3 | 0.0352, 1.967 | 0.0147, 1.963 | neurons | 58.2% over product | 8.2 |  |
| 4 | 0.0247, 1.967 | 0.0102, 1.963 | neurons | 58.8% over product | 14.3 |  |
| 5 | 0.0197, 1.967 | 0.0083, 1.963 | neurons | 58.0% over product | 14.0 |  |
| 6 | 0.0166, 1.967 | 0.0068, 1.963 | neurons | 59.0% over product | 18.3 |  |
| 7 | 0.0147, 1.967 | 0.0062, 1.963 | neurons | 57.9% over product | 19.8 |  |
| 8 | 0.0135, 1.967 | 0.0057, 1.963 | neurons | 57.7% over product | 15.4 |  |
| 9 | 0.0119, 1.967 | 0.0052, 1.963 | neurons | 56.1% over product | 20.0 |  |
| 10 | 0.0120, 1.967 | 0.0049, 1.963 | neurons | 58.7% over product | 20.9 |  |
| 11 | 0.0100, 1.967 | 0.0044, 1.963 | neurons | 55.7% over product | 22.9 |  |
| 12 | 0.0095, 1.967 | 0.0043, 1.963 | neurons | 55.0% over product | 27.8 |  |
| 13 | 0.0084, 1.967 | 0.0039, 1.963 | neurons | 53.4% over product | 33.8 |  |
| 14 | 0.0086, 1.967 | 0.0039, 1.963 | neurons | 54.7% over product | 37.0 |  |
| 15 | 0.0090, 1.967 | 0.0041, 1.963 | neurons | 54.9% over product | 26.1 |  |
| 16 | 0.0138, 1.967 | 0.0052, 1.963 | neurons | 62.7% over product | 25.1 |  |
| 17 | 0.0113, 1.967 | 0.0045, 1.963 | neurons | 60.2% over product | 32.9 |  |
| 18 | 0.0134, 1.967 | 0.0053, 1.963 | neurons | 60.8% over product | 25.9 |  |
| 19 | 0.0182, 1.967 | 0.0069, 1.963 | neurons | 62.1% over product | 14.6 |  |
| 20 | 0.0200, 1.967 | 0.0077, 1.963 | neurons | 61.8% over product | 10.7 |  |
| 21 | 0.0248, 1.967 | 0.0092, 1.963 | neurons | 63.0% over product | 7.6 |  |
| 22 | 0.0301, 1.967 | 0.0113, 1.963 | neurons | 62.6% over product | 5.6 |  |
| 23 | 0.0342, 1.967 | 0.0145, 1.963 | neurons | 57.6% over product | 6.3 |  |
| 24 | 0.0382, 1.967 | 0.0165, 1.963 | neurons | 56.7% over product | 5.0 |  |
| 25 | 0.0420, 1.967 | 0.0175, 1.963 | neurons | 58.5% over product | 5.3 |  |
| 26 | 0.0687, 1.967 | 0.0243, 1.963 | neurons | 64.6% over product | 8.9 |  |
| 27 | 0.0754, 1.967 | 0.0224, 1.963 | neurons | 70.3% over product | 15.6 |  |

Winners, coded: neurons 28. Winners, float: not run. Margins over 2 standard errors: 28 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.1254 | nan | 519700608 |
| neurons | 0.3443 | nan | 518761600 |
| best of each block | 0.3443 | nan | 518761600 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 0.0961, 2.018 | product |  |  |  |
| 1 | 0.0051, 2.018 | product |  |  |  |
| 2 | 0.0058, 2.018 | product |  |  |  |
| 3 | 0.0057, 2.018 | product |  |  |  |
| 4 | 0.0087, 2.018 | product |  |  |  |
| 5 | 0.0070, 2.018 | product |  |  |  |
| 6 | 0.0058, 2.018 | product |  |  |  |
| 7 | 0.0060, 2.018 | product |  |  |  |
| 8 | 0.0050, 2.018 | product |  |  |  |
| 9 | 0.0072, 2.018 | product |  |  |  |
| 10 | 0.0063, 2.018 | product |  |  |  |
| 11 | 0.0078, 2.018 | product |  |  |  |
| 12 | 0.0053, 2.018 | product |  |  |  |
| 13 | 0.0051, 2.018 | product |  |  |  |
| 14 | 0.0056, 2.018 | product |  |  |  |
| 15 | 0.0061, 2.018 | product |  |  |  |
| 16 | 0.0060, 2.018 | product |  |  |  |
| 17 | 0.0081, 2.018 | product |  |  |  |
| 18 | 0.0064, 2.018 | product |  |  |  |
| 19 | 0.0070, 2.018 | product |  |  |  |
| 20 | 0.0069, 2.018 | product |  |  |  |
| 21 | 0.0079, 2.018 | product |  |  |  |
| 22 | 0.0088, 2.018 | product |  |  |  |
| 23 | 0.0063, 2.018 | product |  |  |  |
| 24 | 0.0062, 2.018 | product |  |  |  |
| 25 | 0.0079, 2.018 | product |  |  |  |
| 26 | 0.0131, 2.018 | product |  |  |  |
| 27 | 0.0127, 2.018 | product |  |  |  |

Winners, coded: product 28. Winners, float: not run. Margins over 2 standard errors: 0 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.2856 | nan | 355544448 |
| best of each block | 0.2856 | nan | 355544448 |
