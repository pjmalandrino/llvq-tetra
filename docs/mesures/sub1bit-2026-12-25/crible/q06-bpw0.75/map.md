# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 0.75 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.2314, 0.760 | 0.5339, 0.745 | product | 56.7% over neurons | 1.4 |  |
| 1 | 0.0694, 0.760 | 0.0566, 0.745 | neurons | 18.5% over product | 1.3 |  |
| 2 | 1.3709, 0.760 | 0.3681, 0.745 | neurons | 73.1% over product | 24.2 |  |
| 3 | 0.0971, 0.760 | 0.0587, 0.745 | neurons | 39.5% over product | 8.3 |  |
| 4 | 0.0804, 0.760 | 0.0396, 0.745 | neurons | 50.7% over product | 13.7 |  |
| 5 | 0.0554, 0.760 | 0.0328, 0.745 | neurons | 40.7% over product | 12.6 |  |
| 6 | 0.0477, 0.760 | 0.0263, 0.745 | neurons | 44.9% over product | 18.8 |  |
| 7 | 0.0382, 0.760 | 0.0246, 0.745 | neurons | 35.5% over product | 18.4 |  |
| 8 | 0.0347, 0.760 | 0.0220, 0.745 | neurons | 36.6% over product | 10.0 |  |
| 9 | 0.0300, 0.760 | 0.0187, 0.745 | neurons | 37.7% over product | 22.8 |  |
| 10 | 0.0301, 0.760 | 0.0178, 0.745 | neurons | 40.9% over product | 18.7 |  |
| 11 | 0.0242, 0.760 | 0.0165, 0.745 | neurons | 31.9% over product | 24.8 |  |
| 12 | 0.0230, 0.760 | 0.0162, 0.745 | neurons | 29.4% over product | 16.3 |  |
| 13 | 0.0202, 0.760 | 0.0151, 0.745 | neurons | 25.3% over product | 18.2 |  |
| 14 | 0.0211, 0.760 | 0.0154, 0.745 | neurons | 27.0% over product | 23.4 |  |
| 15 | 0.0224, 0.760 | 0.0154, 0.745 | neurons | 31.1% over product | 23.4 |  |
| 16 | 0.0425, 0.760 | 0.0210, 0.745 | neurons | 50.6% over product | 14.9 |  |
| 17 | 0.0297, 0.760 | 0.0182, 0.745 | neurons | 38.9% over product | 24.1 |  |
| 18 | 0.0365, 0.760 | 0.0212, 0.745 | neurons | 42.0% over product | 17.5 |  |
| 19 | 0.0542, 0.760 | 0.0308, 0.745 | neurons | 43.1% over product | 11.5 |  |
| 20 | 0.0608, 0.760 | 0.0313, 0.745 | neurons | 48.6% over product | 8.5 |  |
| 21 | 0.0711, 0.760 | 0.0354, 0.745 | neurons | 50.3% over product | 6.8 |  |
| 22 | 0.0839, 0.760 | 0.0407, 0.745 | neurons | 51.5% over product | 6.5 |  |
| 23 | 0.0884, 0.760 | 0.0494, 0.745 | neurons | 44.1% over product | 5.7 |  |
| 24 | 0.0907, 0.760 | 0.0529, 0.745 | neurons | 41.7% over product | 6.0 |  |
| 25 | 0.0987, 0.760 | 0.0598, 0.745 | neurons | 39.4% over product | 6.0 |  |
| 26 | 0.1537, 0.760 | 0.0960, 0.745 | neurons | 37.6% over product | 7.6 |  |
| 27 | 0.2179, 0.760 | 0.1288, 0.745 | neurons | 40.9% over product | 16.0 |  |

Winners, coded: neurons 27, product 1. Winners, float: not run. Margins over 2 standard errors: 26 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 3.2243 | nan | 200694144 |
| neurons | 1.8634 | nan | 196913920 |
| best of each block | 1.5608 | nan | 197048928 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 1.0248, 0.720 | product |  |  |  |
| 1 | 0.0141, 0.720 | product |  |  |  |
| 2 | 0.0145, 0.720 | product |  |  |  |
| 3 | 0.0143, 0.720 | product |  |  |  |
| 4 | 0.0201, 0.720 | product |  |  |  |
| 5 | 0.0192, 0.720 | product |  |  |  |
| 6 | 0.0158, 0.720 | product |  |  |  |
| 7 | 0.0147, 0.720 | product |  |  |  |
| 8 | 0.0113, 0.720 | product |  |  |  |
| 9 | 0.0154, 0.720 | product |  |  |  |
| 10 | 0.0143, 0.720 | product |  |  |  |
| 11 | 0.0182, 0.720 | product |  |  |  |
| 12 | 0.0120, 0.720 | product |  |  |  |
| 13 | 0.0116, 0.720 | product |  |  |  |
| 14 | 0.0128, 0.720 | product |  |  |  |
| 15 | 0.0157, 0.720 | product |  |  |  |
| 16 | 0.0149, 0.720 | product |  |  |  |
| 17 | 0.0197, 0.720 | product |  |  |  |
| 18 | 0.0168, 0.720 | product |  |  |  |
| 19 | 0.0178, 0.720 | product |  |  |  |
| 20 | 0.0186, 0.720 | product |  |  |  |
| 21 | 0.0205, 0.720 | product |  |  |  |
| 22 | 0.0213, 0.720 | product |  |  |  |
| 23 | 0.0148, 0.720 | product |  |  |  |
| 24 | 0.0158, 0.720 | product |  |  |  |
| 25 | 0.0195, 0.720 | product |  |  |  |
| 26 | 0.0290, 0.720 | product |  |  |  |
| 27 | 0.0250, 0.720 | product |  |  |  |

Winners, coded: product 28. Winners, float: not run. Margins over 2 standard errors: 0 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.4825 | nan | 126822528 |
| best of each block | 1.4825 | nan | 126822528 |
