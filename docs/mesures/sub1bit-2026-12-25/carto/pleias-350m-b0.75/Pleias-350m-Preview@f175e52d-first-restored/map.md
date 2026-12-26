# Container map of PleIAs/Pleias-350m-Preview

Revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6. Untrained splices, one group at a time, 0.75 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.4420, 0.738 | 0.2163, 0.726 | 0.1838, 0.723 | neurons | 15.0% over mixed | 12.7 |  |
| 1 | 0.0371, 0.738 | 0.0281, 0.726 | 0.0262, 0.723 | neurons | 6.7% over mixed | 3.1 |  |
| 2 | 0.0434, 0.738 | 0.0312, 0.726 | 0.0291, 0.723 | neurons | 6.6% over mixed | 4.3 |  |
| 3 | 0.0564, 0.738 | 0.0484, 0.726 | 0.0463, 0.723 | neurons | 4.3% over mixed | 2.7 |  |
| 4 | 0.0503, 0.738 | 0.0367, 0.726 | 0.0350, 0.723 | neurons | 4.8% over mixed | 2.6 |  |

Winners, coded: neurons 5. Winners, float: not run. Margins over 2 standard errors: 5 of 5.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.6292 | nan | 29009760 |
| mixed | 0.3607 | nan | 28555040 |
| neurons | 0.3204 | nan | 28445600 |
| best of each block | 0.3204 | nan | 28445600 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0006, 0.695 | 0.0070, 0.690 | product | 91.3% over heads | 17.1 |  |
| 1 | 0.0062, 0.695 | 0.0145, 0.690 | product | 57.4% over heads | 8.3 |  |
| 2 | 0.0075, 0.695 | 0.0168, 0.690 | product | 55.3% over heads | 13.6 |  |
| 3 | 0.0112, 0.695 | 0.0134, 0.690 | product | 16.8% over heads | 7.0 |  |
| 4 | 0.0148, 0.695 | 0.0218, 0.690 | product | 32.2% over heads | 7.2 |  |

Winners, coded: product 5. Winners, float: not run. Margins over 2 standard errors: 5 of 5.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0403 | nan | 10930240 |
| heads | 0.0737 | nan | 10844900 |
| best of each block | 0.0403 | nan | 10930240 |
