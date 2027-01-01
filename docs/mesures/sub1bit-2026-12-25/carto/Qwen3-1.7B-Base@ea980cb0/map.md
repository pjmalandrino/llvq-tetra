# Container map of Qwen/Qwen3-1.7B-Base

Revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.0387 (0.0216), 0.982 | 0.0301 (0.0219), 0.977 | 0.0325 (0.0213), 0.978 | mixed | 7.4% over neurons | 0.5 | neurons |
| 1 | 0.0330 (0.0201), 0.982 | 0.0170 (0.0125), 0.977 | 0.0230 (0.0152), 0.978 | mixed | 26.2% over neurons | 1.5 | mixed |
| 2 | 0.2676 (0.0516), 0.982 | 0.0910 (0.0437), 0.977 | 1.0326 (1.0212), 0.978 | mixed | 66.0% over product | 20.4 | mixed |
| 3 | 0.0706 (0.0441), 0.982 | 0.0514 (0.0415), 0.977 | 0.0433 (0.0338), 0.978 | neurons | 15.9% over mixed | 6.2 | neurons |
| 4 | 0.0588 (0.0366), 0.982 | 0.0333 (0.0261), 0.977 | 0.0278 (0.0210), 0.978 | neurons | 16.3% over mixed | 5.3 | neurons |
| 5 | 0.0373 (0.0252), 0.982 | 0.0267 (0.0217), 0.977 | 0.0246 (0.0195), 0.978 | neurons | 7.9% over mixed | 5.3 | neurons |
| 6 | 0.0373 (0.0246), 0.982 | 0.0218 (0.0163), 0.977 | 0.0194 (0.0138), 0.978 | neurons | 10.7% over mixed | 5.2 | neurons |
| 7 | 0.0310 (0.0215), 0.982 | 0.0198 (0.0155), 0.977 | 0.0169 (0.0128), 0.978 | neurons | 14.5% over mixed | 7.6 | neurons |
| 8 | 0.0304 (0.0204), 0.982 | 0.0217 (0.0171), 0.977 | 0.0185 (0.0143), 0.978 | neurons | 14.6% over mixed | 3.9 | neurons |
| 9 | 0.0256 (0.0171), 0.982 | 0.0171 (0.0127), 0.977 | 0.0156 (0.0112), 0.978 | neurons | 8.9% over mixed | 6.0 | neurons |
| 10 | 0.0255 (0.0166), 0.982 | 0.0160 (0.0118), 0.977 | 0.0146 (0.0105), 0.978 | neurons | 8.5% over mixed | 5.5 | neurons |
| 11 | 0.0195 (0.0128), 0.982 | 0.0137 (0.0101), 0.977 | 0.0126 (0.0093), 0.978 | neurons | 8.4% over mixed | 7.4 | neurons |
| 12 | 0.0180 (0.0118), 0.982 | 0.0129 (0.0094), 0.977 | 0.0119 (0.0086), 0.978 | neurons | 7.6% over mixed | 6.1 | neurons |
| 13 | 0.0160 (0.0104), 0.982 | 0.0118 (0.0087), 0.977 | 0.0110 (0.0082), 0.978 | neurons | 7.1% over mixed | 6.8 | neurons |
| 14 | 0.0163 (0.0107), 0.982 | 0.0121 (0.0091), 0.977 | 0.0114 (0.0087), 0.978 | neurons | 5.7% over mixed | 5.7 | neurons |
| 15 | 0.0168 (0.0110), 0.982 | 0.0122 (0.0090), 0.977 | 0.0116 (0.0086), 0.978 | neurons | 5.5% over mixed | 5.7 | neurons |
| 16 | 0.0267 (0.0170), 0.982 | 0.0153 (0.0110), 0.977 | 0.0147 (0.0108), 0.978 | neurons | 4.2% over mixed | 6.9 | neurons |
| 17 | 0.0214 (0.0137), 0.982 | 0.0144 (0.0106), 0.977 | 0.0131 (0.0097), 0.978 | neurons | 9.1% over mixed | 10.4 | neurons |
| 18 | 0.0245 (0.0160), 0.982 | 0.0163 (0.0121), 0.977 | 0.0143 (0.0106), 0.978 | neurons | 12.2% over mixed | 10.5 | neurons |
| 19 | 0.0347 (0.0215), 0.982 | 0.0231 (0.0173), 0.977 | 0.0204 (0.0152), 0.978 | neurons | 12.1% over mixed | 8.9 | neurons |
| 20 | 0.0437 (0.0277), 0.982 | 0.0257 (0.0186), 0.977 | 0.0219 (0.0154), 0.978 | neurons | 14.7% over mixed | 11.5 | neurons |
| 21 | 0.0542 (0.0352), 0.982 | 0.0321 (0.0234), 0.977 | 0.0256 (0.0170), 0.978 | neurons | 20.1% over mixed | 4.5 | neurons |
| 22 | 0.0595 (0.0393), 0.982 | 0.0355 (0.0263), 0.977 | 0.0302 (0.0214), 0.978 | neurons | 15.1% over mixed | 6.9 | neurons |
| 23 | 0.0631 (0.0422), 0.982 | 0.0354 (0.0257), 0.977 | 0.0303 (0.0208), 0.978 | neurons | 14.3% over mixed | 9.8 | neurons |
| 24 | 0.0709 (0.0486), 0.982 | 0.0447 (0.0330), 0.977 | 0.0373 (0.0260), 0.978 | neurons | 16.5% over mixed | 4.5 | neurons |
| 25 | 0.0803 (0.0562), 0.982 | 0.0526 (0.0389), 0.977 | 0.0461 (0.0323), 0.978 | neurons | 12.2% over mixed | 6.2 | neurons |
| 26 | 0.1335 (0.1044), 0.982 | 0.0970 (0.0808), 0.977 | 0.0859 (0.0698), 0.978 | neurons | 11.5% over mixed | 6.5 | neurons |
| 27 | 0.2231 (0.1797), 0.982 | 0.1601 (0.1411), 0.977 | 0.1394 (0.1232), 0.978 | neurons | 13.0% over mixed | 11.8 | neurons |

Winners, coded: neurons 25, mixed 3. Winners, float: neurons 26, mixed 2. Margins over 2 standard errors: 26 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.5777 | 0.9575 | 1038301824 |
| mixed | 0.9608 | 0.7258 | 1032903648 |
| neurons | 1.8065 | 1.6101 | 1033937408 |
| best of each block | 0.8565 | 0.6306 | 1033826648 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.2133 (0.0867), 0.996 | 0.0771 (0.0557), 0.932 | heads | 63.8% over product | 2.7 | heads |
| 1 | 0.0050 (0.0018), 0.996 | 0.1369 (0.1311), 0.932 | product | 96.3% over heads | 1.5 | product |
| 2 | 0.0060 (0.0021), 0.996 | 0.0088 (0.0074), 0.932 | product | 31.6% over heads | 7.3 | product |
| 3 | 0.0071 (0.0033), 0.996 | 0.0219 (0.0211), 0.932 | product | 67.5% over heads | 11.9 | product |
| 4 | 0.0073 (0.0039), 0.996 | 0.0095 (0.0082), 0.932 | product | 22.6% over heads | 5.6 | product |
| 5 | 0.0080 (0.0039), 0.996 | 0.0129 (0.0116), 0.932 | product | 37.8% over heads | 7.5 | product |
| 6 | 0.0085 (0.0038), 0.996 | 0.0088 (0.0075), 0.932 | product | 3.3% over heads | 0.7 | product |
| 7 | 0.0074 (0.0038), 0.996 | 0.0105 (0.0095), 0.932 | product | 29.3% over heads | 9.9 | product |
| 8 | 0.0054 (0.0026), 0.996 | 0.0089 (0.0079), 0.932 | product | 39.3% over heads | 7.2 | product |
| 9 | 0.0099 (0.0053), 0.996 | 0.0132 (0.0114), 0.932 | product | 24.9% over heads | 5.4 | product |
| 10 | 0.0079 (0.0042), 0.996 | 0.0134 (0.0120), 0.932 | product | 40.7% over heads | 11.7 | product |
| 11 | 0.0097 (0.0046), 0.996 | 0.0128 (0.0108), 0.932 | product | 24.6% over heads | 6.1 | product |
| 12 | 0.0077 (0.0036), 0.996 | 0.0115 (0.0103), 0.932 | product | 32.6% over heads | 10.4 | product |
| 13 | 0.0075 (0.0033), 0.996 | 0.0104 (0.0088), 0.932 | product | 28.4% over heads | 12.9 | product |
| 14 | 0.0073 (0.0035), 0.996 | 0.0120 (0.0106), 0.932 | product | 38.8% over heads | 7.0 | product |
| 15 | 0.0105 (0.0050), 0.996 | 0.0142 (0.0121), 0.932 | product | 26.0% over heads | 9.2 | product |
| 16 | 0.0092 (0.0042), 0.996 | 0.0139 (0.0120), 0.932 | product | 33.8% over heads | 8.6 | product |
| 17 | 0.0128 (0.0057), 0.996 | 0.0232 (0.0204), 0.932 | product | 45.0% over heads | 14.8 | product |
| 18 | 0.0090 (0.0041), 0.996 | 0.0118 (0.0105), 0.932 | product | 23.4% over heads | 8.7 | product |
| 19 | 0.0092 (0.0039), 0.996 | 0.0204 (0.0189), 0.932 | product | 55.0% over heads | 5.7 | product |
| 20 | 0.0100 (0.0044), 0.996 | 0.0116 (0.0098), 0.932 | product | 13.5% over heads | 3.3 | product |
| 21 | 0.0095 (0.0038), 0.996 | 0.0130 (0.0115), 0.932 | product | 26.4% over heads | 8.8 | product |
| 22 | 0.0093 (0.0041), 0.996 | 0.0114 (0.0102), 0.932 | product | 18.4% over heads | 4.9 | product |
| 23 | 0.0063 (0.0033), 0.996 | 0.0082 (0.0073), 0.932 | product | 22.7% over heads | 6.0 | product |
| 24 | 0.0085 (0.0049), 0.996 | 0.0122 (0.0113), 0.932 | product | 30.5% over heads | 8.3 | product |
| 25 | 0.0078 (0.0043), 0.996 | 0.0129 (0.0115), 0.932 | product | 39.7% over heads | 4.4 | product |
| 26 | 0.0115 (0.0061), 0.996 | 0.0156 (0.0144), 0.927 | product | 26.2% over heads | 5.4 | product |
| 27 | 0.0067 (0.0045), 0.996 | 0.0051 (0.0036), 0.932 | heads | 24.1% over product | 6.7 | heads |

Winners, coded: product 26, heads 2. Winners, float: product 26, heads 2. Margins over 2 standard errors: 26 of 28.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.4385 | 0.1947 | 350740992 |
| heads | 0.5419 | 0.4775 | 328239372 |
| best of each block | 0.3008 | 0.1628 | 349137976 |
