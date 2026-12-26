# Container map of PleIAs/Pleias-350m-Preview

Revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.2975, 0.980 | 0.1270, 0.965 | 0.1032, 0.970 | neurons | 18.7% over mixed | 5.5 |  |
| 1 | 0.0298, 0.980 | 0.0225, 0.965 | 0.0198, 0.970 | neurons | 11.9% over mixed | 8.6 |  |
| 2 | 0.0354, 0.980 | 0.0250, 0.965 | 0.0229, 0.970 | neurons | 8.6% over mixed | 4.0 |  |
| 3 | 0.0490, 0.980 | 0.0394, 0.965 | 0.0365, 0.970 | neurons | 7.3% over mixed | 3.2 |  |
| 4 | 0.0432, 0.980 | 0.0307, 0.965 | 0.0278, 0.970 | neurons | 9.4% over mixed | 6.9 |  |

Winners, coded: neurons 5. Winners, float: not run. Margins over 2 standard errors: 5 of 5.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.4549 | nan | 38515680 |
| mixed | 0.2446 | nan | 37927520 |
| neurons | 0.2103 | nan | 38148800 |
| best of each block | 0.2103 | nan | 38148800 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0004, 0.955 | 0.0052, 0.937 | product | 91.4% over heads | 13.2 |  |
| 1 | 0.0048, 0.955 | 0.0086, 0.937 | product | 43.7% over heads | 8.1 |  |
| 2 | 0.0058, 0.955 | 0.0100, 0.937 | product | 41.7% over heads | 6.5 |  |
| 3 | 0.0086, 0.955 | 0.0087, 0.937 | product | 0.4% over heads | 0.1 |  |
| 4 | 0.0121, 0.955 | 0.0134, 0.937 | product | 10.0% over heads | 2.1 |  |

Winners, coded: product 5. Winners, float: not run. Margins over 2 standard errors: 4 of 5.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0318 | nan | 15022080 |
| heads | 0.0458 | nan | 14736140 |
| best of each block | 0.0318 | nan | 15022080 |
