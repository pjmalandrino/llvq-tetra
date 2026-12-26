# Container map of PleIAs/Pleias-350m-Preview

Revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6. Untrained splices, one group at a time, 1.5 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts. Diagnostic: the first position leaves the spliced block with the original's output.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.1498, 1.463 | 0.0496, 1.448 | 0.0427, 1.445 | neurons | 13.9% over mixed | 6.9 |  |
| 1 | 0.0209, 1.463 | 0.0137, 1.448 | 0.0122, 1.445 | neurons | 10.9% over mixed | 5.4 |  |
| 2 | 0.0244, 1.463 | 0.0153, 1.448 | 0.0138, 1.445 | neurons | 9.8% over mixed | 4.4 |  |
| 3 | 0.0338, 1.463 | 0.0240, 1.448 | 0.0218, 1.445 | neurons | 8.9% over mixed | 4.5 |  |
| 4 | 0.0314, 1.463 | 0.0197, 1.448 | 0.0177, 1.445 | neurons | 10.0% over mixed | 5.5 |  |

Winners, coded: neurons 5. Winners, float: not run. Margins over 2 standard errors: 5 of 5.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.2603 | nan | 57527520 |
| mixed | 0.1222 | nan | 56922080 |
| neurons | 0.1082 | nan | 56808800 |
| best of each block | 0.1082 | nan | 56808800 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0003, 1.475 | 0.0020, 1.447 | product | 84.2% over heads | 12.9 |  |
| 1 | 0.0033, 1.475 | 0.0033, 1.447 | heads | 0.5% over product | 0.1 |  |
| 2 | 0.0038, 1.475 | 0.0042, 1.443 | product | 10.8% over heads | 3.1 |  |
| 3 | 0.0060, 1.475 | 0.0033, 1.447 | heads | 44.6% over product | 9.6 |  |
| 4 | 0.0080, 1.475 | 0.0079, 1.447 | heads | 1.5% over product | 0.3 |  |

Winners, coded: heads 3, product 2. Winners, float: not run. Margins over 2 standard errors: 3 of 5.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.0214 | nan | 23205760 |
| heads | 0.0208 | nan | 22750040 |
| best of each block | 0.0186 | nan | 22940932 |
