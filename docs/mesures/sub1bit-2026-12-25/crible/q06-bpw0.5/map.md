# Container map of Qwen/Qwen3-0.6B-Base

Revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd. Untrained splices, one group at a time, 0.5 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.5820, 0.472 | 0.9652, 0.460 | product | 39.7% over neurons | 1.7 |  |
| 1 | 0.0867, 0.472 | 0.1439, 0.460 | product | 39.7% over neurons | 0.8 |  |
| 2 | 1.6232, 0.472 | 0.5708, 0.460 | neurons | 64.8% over product | 26.8 |  |
| 3 | 0.1177, 0.472 | 0.0821, 0.460 | neurons | 30.2% over product | 7.4 |  |
| 4 | 0.1099, 0.472 | 0.0619, 0.460 | neurons | 43.7% over product | 13.9 |  |
| 5 | 0.0721, 0.472 | 0.0484, 0.460 | neurons | 32.9% over product | 13.7 |  |
| 6 | 0.0615, 0.472 | 0.0397, 0.460 | neurons | 35.4% over product | 18.2 |  |
| 7 | 0.0489, 0.472 | 0.0345, 0.460 | neurons | 29.4% over product | 16.1 |  |
| 8 | 0.0455, 0.472 | 0.0337, 0.460 | neurons | 26.1% over product | 13.1 |  |
| 9 | 0.0382, 0.472 | 0.0271, 0.460 | neurons | 29.0% over product | 17.4 |  |
| 10 | 0.0388, 0.472 | 0.0261, 0.460 | neurons | 32.7% over product | 16.6 |  |
| 11 | 0.0306, 0.472 | 0.0232, 0.460 | neurons | 24.0% over product | 26.0 |  |
| 12 | 0.0298, 0.472 | 0.0226, 0.460 | neurons | 24.2% over product | 14.8 |  |
| 13 | 0.0254, 0.472 | 0.0207, 0.460 | neurons | 18.7% over product | 19.3 |  |
| 14 | 0.0269, 0.472 | 0.0208, 0.460 | neurons | 22.7% over product | 21.4 |  |
| 15 | 0.0288, 0.472 | 0.0217, 0.460 | neurons | 24.7% over product | 23.2 |  |
| 16 | 0.0625, 0.472 | 0.0304, 0.460 | neurons | 51.4% over product | 13.8 |  |
| 17 | 0.0395, 0.472 | 0.0277, 0.460 | neurons | 29.9% over product | 23.5 |  |
| 18 | 0.0498, 0.472 | 0.0320, 0.460 | neurons | 35.7% over product | 16.2 |  |
| 19 | 0.0788, 0.472 | 0.0466, 0.460 | neurons | 40.8% over product | 7.3 |  |
| 20 | 0.0894, 0.472 | 0.0498, 0.460 | neurons | 44.3% over product | 7.1 |  |
| 21 | 0.0976, 0.472 | 0.0568, 0.460 | neurons | 41.8% over product | 10.1 |  |
| 22 | 0.1131, 0.472 | 0.0621, 0.460 | neurons | 45.1% over product | 6.3 |  |
| 23 | 0.1084, 0.472 | 0.0699, 0.460 | neurons | 35.5% over product | 8.2 |  |
| 24 | 0.1083, 0.472 | 0.0722, 0.460 | neurons | 33.3% over product | 6.0 |  |
| 25 | 0.1151, 0.472 | 0.0808, 0.460 | neurons | 29.8% over product | 6.7 |  |
| 26 | 0.1845, 0.472 | 0.1302, 0.460 | neurons | 29.4% over product | 12.2 |  |
| 27 | 0.2580, 0.472 | 0.1734, 0.460 | neurons | 32.8% over product | 16.1 |  |

Winners, coded: neurons 26, product 2. Winners, float: not run. Margins over 2 standard errors: 26 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 4.2709 | nan | 124740224 |
| neurons | 2.9743 | nan | 121676800 |
| best of each block | 2.5340 | nan | 121895616 |

## attn

| block | product | winner | margin | se | float winner |
|---|---|---|---|---|---|
| 0 | 1.9549, 0.460 | product |  |  |  |
| 1 | 0.1163, 0.460 | product |  |  |  |
| 2 | 0.0218, 0.460 | product |  |  |  |
| 3 | 0.0193, 0.460 | product |  |  |  |
| 4 | 0.0249, 0.460 | product |  |  |  |
| 5 | 0.0256, 0.460 | product |  |  |  |
| 6 | 0.0221, 0.460 | product |  |  |  |
| 7 | 0.0186, 0.460 | product |  |  |  |
| 8 | 0.0145, 0.460 | product |  |  |  |
| 9 | 0.0194, 0.460 | product |  |  |  |
| 10 | 0.0188, 0.460 | product |  |  |  |
| 11 | 0.0249, 0.460 | product |  |  |  |
| 12 | 0.0152, 0.460 | product |  |  |  |
| 13 | 0.0150, 0.460 | product |  |  |  |
| 14 | 0.0167, 0.460 | product |  |  |  |
| 15 | 0.0215, 0.460 | product |  |  |  |
| 16 | 0.0197, 0.460 | product |  |  |  |
| 17 | 0.0273, 0.460 | product |  |  |  |
| 18 | 0.0225, 0.460 | product |  |  |  |
| 19 | 0.0246, 0.460 | product |  |  |  |
| 20 | 0.0262, 0.460 | product |  |  |  |
| 21 | 0.0291, 0.460 | product |  |  |  |
| 22 | 0.0274, 0.460 | product |  |  |  |
| 23 | 0.0189, 0.460 | product |  |  |  |
| 24 | 0.0207, 0.460 | product |  |  |  |
| 25 | 0.0249, 0.460 | product |  |  |  |
| 26 | 0.0354, 0.460 | product |  |  |  |
| 27 | 0.0284, 0.460 | product |  |  |  |

Winners, coded: product 28. Winners, float: not run. Margins over 2 standard errors: 0 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 2.6546 | nan | 81078144 |
| best of each block | 2.6546 | nan | 81078144 |
