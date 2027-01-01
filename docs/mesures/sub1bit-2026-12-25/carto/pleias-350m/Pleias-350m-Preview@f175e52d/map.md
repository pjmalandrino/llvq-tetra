# Container map of PleIAs/Pleias-350m-Preview

Revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6. Untrained splices, one group at a time, 1.0 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.5368 (0.3905), 0.980 | 0.1809 (0.1091), 0.965 | 0.1038 (0.0646), 0.970 | neurons | 42.6% over mixed | 2.4 | neurons |
| 1 | 0.0304 (0.0218), 0.980 | 0.0227 (0.0176), 0.965 | 0.0200 (0.0152), 0.970 | neurons | 12.0% over mixed | 7.4 | neurons |
| 2 | 0.0367 (0.0270), 0.980 | 0.0251 (0.0190), 0.965 | 0.0229 (0.0168), 0.970 | neurons | 8.8% over mixed | 4.0 | neurons |
| 3 | 0.0493 (0.0344), 0.980 | 0.0395 (0.0313), 0.965 | 0.0367 (0.0283), 0.970 | neurons | 7.2% over mixed | 3.2 | neurons |
| 4 | 0.0441 (0.0316), 0.980 | 0.0308 (0.0233), 0.965 | 0.0280 (0.0206), 0.970 | neurons | 9.3% over mixed | 7.0 | neurons |
| 5 | 0.0494 (0.0355), 0.980 | 0.0367 (0.0287), 0.965 | 0.0334 (0.0248), 0.970 | neurons | 9.0% over mixed | 5.4 | neurons |
| 6 | 0.0460 (0.0323), 0.980 | 0.0352 (0.0273), 0.965 | 0.0323 (0.0245), 0.970 | neurons | 8.1% over mixed | 5.3 | neurons |
| 7 | 0.0469 (0.0318), 0.980 | 0.0344 (0.0249), 0.965 | 0.0317 (0.0226), 0.970 | neurons | 7.8% over mixed | 4.6 | neurons |
| 8 | 0.0447 (0.0293), 0.980 | 0.0292 (0.0214), 0.965 | 0.0267 (0.0193), 0.970 | neurons | 8.7% over mixed | 6.8 | neurons |
| 9 | 0.2101 (0.0883), 0.980 | 0.0791 (0.0230), 0.965 | 0.0709 (0.0218), 0.970 | neurons | 10.3% over mixed | 12.5 | neurons |
| 10 | 0.1266 (0.0462), 0.980 | 0.0328 (0.0215), 0.965 | 0.0307 (0.0205), 0.970 | neurons | 6.6% over mixed | 7.1 | neurons |
| 11 | 0.0404 (0.0253), 0.980 | 0.0265 (0.0193), 0.965 | 0.0252 (0.0184), 0.970 | neurons | 5.0% over mixed | 5.3 | neurons |
| 12 | 0.0338 (0.0220), 0.980 | 0.0251 (0.0186), 0.965 | 0.0235 (0.0176), 0.970 | neurons | 6.1% over mixed | 4.7 | neurons |
| 13 | 0.0340 (0.0218), 0.980 | 0.0234 (0.0171), 0.965 | 0.0219 (0.0159), 0.970 | neurons | 6.4% over mixed | 8.3 | neurons |
| 14 | 0.0349 (0.0231), 0.980 | 0.0241 (0.0180), 0.965 | 0.0227 (0.0168), 0.970 | neurons | 6.2% over mixed | 7.5 | neurons |
| 15 | 0.0443 (0.0311), 0.980 | 0.0275 (0.0199), 0.965 | 0.0257 (0.0186), 0.970 | neurons | 6.5% over mixed | 12.1 | neurons |
| 16 | 0.0383 (0.0250), 0.980 | 0.0274 (0.0204), 0.965 | 0.0249 (0.0182), 0.970 | neurons | 9.2% over mixed | 9.6 | neurons |
| 17 | 0.0411 (0.0266), 0.980 | 0.0270 (0.0198), 0.965 | 0.0246 (0.0175), 0.970 | neurons | 9.1% over mixed | 11.8 | neurons |
| 18 | 0.0379 (0.0251), 0.980 | 0.0253 (0.0185), 0.965 | 0.0228 (0.0160), 0.970 | neurons | 9.9% over mixed | 14.9 | neurons |
| 19 | 0.0363 (0.0244), 0.980 | 0.0240 (0.0173), 0.965 | 0.0213 (0.0146), 0.970 | neurons | 11.4% over mixed | 10.6 | neurons |
| 20 | 0.0362 (0.0244), 0.980 | 0.0234 (0.0168), 0.965 | 0.0209 (0.0147), 0.970 | neurons | 10.4% over mixed | 14.6 | neurons |
| 21 | 0.0364 (0.0248), 0.980 | 0.0242 (0.0182), 0.965 | 0.0221 (0.0158), 0.970 | neurons | 8.9% over mixed | 11.2 | neurons |
| 22 | 0.0394 (0.0273), 0.980 | 0.0256 (0.0189), 0.965 | 0.0230 (0.0162), 0.970 | neurons | 10.3% over mixed | 10.1 | neurons |
| 23 | 0.0473 (0.0331), 0.980 | 0.0308 (0.0233), 0.965 | 0.0273 (0.0202), 0.970 | neurons | 11.1% over mixed | 12.0 | neurons |
| 24 | 0.0687 (0.0475), 0.980 | 0.0428 (0.0343), 0.965 | 0.0383 (0.0291), 0.970 | neurons | 10.5% over mixed | 7.5 | neurons |
| 25 | 0.1052 (0.0700), 0.980 | 0.0616 (0.0455), 0.965 | 0.0564 (0.0395), 0.970 | neurons | 8.5% over mixed | 9.2 | neurons |

Winners, coded: neurons 26. Winners, float: neurons 26. Margins over 2 standard errors: 26 of 26.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.8952 | 1.2204 | 200281536 |
| mixed | 0.9854 | 0.6731 | 197223104 |
| neurons | 0.8378 | 0.5682 | 198373760 |
| best of each block | 0.8378 | 0.5682 | 198373760 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0005 (0.0001), 0.955 | 0.0054 (0.0044), 0.937 | product | 90.0% over heads | 12.9 | product |
| 1 | 0.0058 (0.0018), 0.955 | 0.0599 (0.0622), 0.937 | product | 90.3% over heads | 1.1 | product |
| 2 | 0.0059 (0.0024), 0.955 | 0.0101 (0.0088), 0.937 | product | 41.5% over heads | 6.5 | product |
| 3 | 0.0087 (0.0038), 0.955 | 0.0087 (0.0069), 0.937 | product | 0.6% over heads | 0.1 | product |
| 4 | 0.0121 (0.0055), 0.955 | 0.0134 (0.0110), 0.937 | product | 9.8% over heads | 2.1 | product |
| 5 | 0.0064 (0.0038), 0.955 | 0.0068 (0.0055), 0.937 | product | 5.2% over heads | 2.2 | product |
| 6 | 0.0060 (0.0036), 0.955 | 0.0067 (0.0057), 0.937 | product | 10.0% over heads | 3.1 | product |
| 7 | 0.0084 (0.0049), 0.955 | 0.0120 (0.0107), 0.937 | product | 29.6% over heads | 9.6 | product |
| 8 | 0.0089 (0.0044), 0.955 | 0.0106 (0.0086), 0.937 | product | 15.3% over heads | 3.8 | product |
| 9 | 0.0153 (0.0080), 0.955 | 0.0275 (0.0244), 0.937 | product | 44.3% over heads | 11.6 | product |
| 10 | 0.0155 (0.0077), 0.955 | 0.0279 (0.0247), 0.937 | product | 44.3% over heads | 11.8 | product |
| 11 | 0.0128 (0.0061), 0.955 | 0.0249 (0.0232), 0.937 | product | 48.7% over heads | 15.2 | product |
| 12 | 0.0189 (0.0056), 0.955 | 0.0227 (0.0183), 0.937 | product | 16.9% over heads | 7.0 | product |
| 13 | 0.0208 (0.0084), 0.955 | 0.0348 (0.0296), 0.937 | product | 40.4% over heads | 20.8 | product |
| 14 | 0.0143 (0.0053), 0.955 | 0.0169 (0.0139), 0.937 | product | 15.2% over heads | 8.8 | product |
| 15 | 0.0222 (0.0077), 0.955 | 0.0328 (0.0248), 0.937 | product | 32.5% over heads | 4.2 | product |
| 16 | 0.0174 (0.0081), 0.955 | 0.0222 (0.0185), 0.937 | product | 21.9% over heads | 17.8 | product |
| 17 | 0.0139 (0.0074), 0.955 | 0.0160 (0.0134), 0.937 | product | 13.3% over heads | 4.2 | product |
| 18 | 0.0120 (0.0047), 0.955 | 0.0175 (0.0147), 0.937 | product | 31.1% over heads | 7.1 | product |
| 19 | 0.0143 (0.0070), 0.955 | 0.0182 (0.0159), 0.937 | product | 21.3% over heads | 4.6 | product |
| 20 | 0.0096 (0.0046), 0.955 | 0.0138 (0.0125), 0.937 | product | 30.9% over heads | 3.7 | product |
| 21 | 0.0184 (0.0106), 0.955 | 0.0240 (0.0216), 0.937 | product | 23.1% over heads | 4.3 | product |
| 22 | 0.0128 (0.0078), 0.955 | 0.0147 (0.0131), 0.937 | product | 12.8% over heads | 2.5 | product |
| 23 | 0.0076 (0.0049), 0.955 | 0.0079 (0.0065), 0.937 | product | 3.4% over heads | 1.0 | product |
| 24 | 0.0114 (0.0069), 0.955 | 0.0154 (0.0136), 0.937 | product | 26.1% over heads | 8.4 | product |
| 25 | 0.0087 (0.0061), 0.955 | 0.0083 (0.0068), 0.937 | heads | 4.6% over product | 1.7 | product |

Winners, coded: product 25, heads 1. Winners, float: product 26. Margins over 2 standard errors: 22 of 26.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.3087 | 0.1471 | 78114816 |
| heads | 0.4792 | 0.4194 | 76627928 |
| best of each block | 0.3083 | 0.1477 | 78057628 |
