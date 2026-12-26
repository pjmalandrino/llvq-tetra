# Container map of PleIAs/Pleias-350m-Preview

Revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6. Untrained splices, one group at a time, 0.75 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.6520 (0.5881), 0.738 | 0.3399 (0.2067), 0.726 | 0.2204 (0.1617), 0.723 | neurons | 35.1% over mixed | 2.0 | neurons |
| 1 | 0.0380 (0.0302), 0.738 | 0.0286 (0.0242), 0.726 | 0.0266 (0.0219), 0.723 | neurons | 7.1% over mixed | 3.1 | neurons |
| 2 | 0.0446 (0.0359), 0.738 | 0.0313 (0.0259), 0.726 | 0.0293 (0.0236), 0.723 | neurons | 6.5% over mixed | 4.1 | neurons |
| 3 | 0.0570 (0.0467), 0.738 | 0.0485 (0.0424), 0.726 | 0.0464 (0.0394), 0.723 | neurons | 4.3% over mixed | 2.7 | neurons |
| 4 | 0.0515 (0.0414), 0.738 | 0.0370 (0.0311), 0.726 | 0.0351 (0.0281), 0.723 | neurons | 5.0% over mixed | 2.7 | neurons |
| 5 | 0.0578 (0.0483), 0.738 | 0.0438 (0.0370), 0.726 | 0.0410 (0.0339), 0.723 | neurons | 6.5% over mixed | 4.0 | neurons |
| 6 | 0.0534 (0.0430), 0.738 | 0.0431 (0.0362), 0.726 | 0.0403 (0.0338), 0.723 | neurons | 6.5% over mixed | 6.5 | neurons |
| 7 | 0.0553 (0.0433), 0.738 | 0.0426 (0.0358), 0.726 | 0.0394 (0.0320), 0.723 | neurons | 7.4% over mixed | 6.6 | neurons |
| 8 | 0.0562 (0.0420), 0.738 | 0.0380 (0.0306), 0.726 | 0.0352 (0.0282), 0.723 | neurons | 7.3% over mixed | 6.9 | neurons |
| 9 | 0.4578 (0.1611), 0.738 | 0.1071 (0.0335), 0.726 | 0.0853 (0.0330), 0.723 | neurons | 20.4% over mixed | 23.5 | neurons |
| 10 | 0.1318 (0.1179), 0.738 | 0.0432 (0.0313), 0.726 | 0.0384 (0.0302), 0.723 | neurons | 11.1% over mixed | 14.4 | neurons |
| 11 | 0.0488 (0.0361), 0.738 | 0.0345 (0.0278), 0.726 | 0.0323 (0.0261), 0.723 | neurons | 6.5% over mixed | 6.2 | neurons |
| 12 | 0.0413 (0.0308), 0.738 | 0.0321 (0.0264), 0.726 | 0.0309 (0.0256), 0.723 | neurons | 3.5% over mixed | 5.8 | neurons |
| 13 | 0.0409 (0.0307), 0.738 | 0.0308 (0.0252), 0.726 | 0.0289 (0.0236), 0.723 | neurons | 6.2% over mixed | 9.6 | neurons |
| 14 | 0.0425 (0.0325), 0.738 | 0.0310 (0.0253), 0.726 | 0.0295 (0.0243), 0.723 | neurons | 4.9% over mixed | 10.2 | neurons |
| 15 | 0.0550 (0.0437), 0.738 | 0.0359 (0.0285), 0.726 | 0.0339 (0.0272), 0.723 | neurons | 5.5% over mixed | 9.5 | neurons |
| 16 | 0.0470 (0.0355), 0.738 | 0.0357 (0.0296), 0.726 | 0.0331 (0.0273), 0.723 | neurons | 7.4% over mixed | 12.7 | neurons |
| 17 | 0.0507 (0.0378), 0.738 | 0.0360 (0.0292), 0.726 | 0.0331 (0.0267), 0.723 | neurons | 7.9% over mixed | 9.6 | neurons |
| 18 | 0.0462 (0.0351), 0.738 | 0.0332 (0.0270), 0.726 | 0.0303 (0.0240), 0.723 | neurons | 8.7% over mixed | 8.7 | neurons |
| 19 | 0.0443 (0.0337), 0.738 | 0.0307 (0.0247), 0.726 | 0.0282 (0.0221), 0.723 | neurons | 8.2% over mixed | 7.0 | neurons |
| 20 | 0.0427 (0.0332), 0.738 | 0.0293 (0.0234), 0.726 | 0.0270 (0.0210), 0.723 | neurons | 7.7% over mixed | 8.8 | neurons |
| 21 | 0.0427 (0.0333), 0.738 | 0.0304 (0.0248), 0.726 | 0.0278 (0.0223), 0.723 | neurons | 8.8% over mixed | 10.2 | neurons |
| 22 | 0.0458 (0.0359), 0.738 | 0.0318 (0.0258), 0.726 | 0.0294 (0.0231), 0.723 | neurons | 7.5% over mixed | 7.6 | neurons |
| 23 | 0.0552 (0.0443), 0.738 | 0.0370 (0.0306), 0.726 | 0.0342 (0.0277), 0.723 | neurons | 7.6% over mixed | 9.8 | neurons |
| 24 | 0.0866 (0.0662), 0.738 | 0.0530 (0.0451), 0.726 | 0.0494 (0.0411), 0.723 | neurons | 6.8% over mixed | 5.3 | neurons |
| 25 | 0.1220 (0.0920), 0.738 | 0.0777 (0.0609), 0.726 | 0.0691 (0.0522), 0.723 | neurons | 11.1% over mixed | 5.8 | neurons |

Winners, coded: neurons 26. Winners, float: neurons 26. Margins over 2 standard errors: 25 of 26.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 2.4671 | 1.8187 | 150850752 |
| mixed | 1.3621 | 0.9890 | 148486208 |
| neurons | 1.1544 | 0.8801 | 147917120 |
| best of each block | 1.1544 | 0.8801 | 147917120 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0007 (0.0001), 0.695 | 0.0076 (0.0061), 0.690 | product | 90.3% over heads | 14.8 | product |
| 1 | 0.0066 (0.0031), 0.695 | 0.0558 (0.0662), 0.690 | product | 88.2% over heads | 1.2 | product |
| 2 | 0.0077 (0.0037), 0.695 | 0.0173 (0.0166), 0.690 | product | 55.7% over heads | 13.1 | product |
| 3 | 0.0112 (0.0064), 0.695 | 0.0135 (0.0116), 0.690 | product | 17.1% over heads | 6.7 | product |
| 4 | 0.0149 (0.0093), 0.695 | 0.0219 (0.0194), 0.690 | product | 32.1% over heads | 7.2 | product |
| 5 | 0.0075 (0.0053), 0.695 | 0.0089 (0.0078), 0.690 | product | 15.8% over heads | 6.4 | product |
| 6 | 0.0073 (0.0051), 0.695 | 0.0087 (0.0078), 0.690 | product | 16.2% over heads | 5.6 | product |
| 7 | 0.0104 (0.0072), 0.695 | 0.0124 (0.0111), 0.690 | product | 16.2% over heads | 5.2 | product |
| 8 | 0.0114 (0.0073), 0.695 | 0.0127 (0.0110), 0.690 | product | 10.1% over heads | 2.7 | product |
| 9 | 0.0197 (0.0129), 0.695 | 0.0360 (0.0324), 0.690 | product | 45.1% over heads | 12.1 | product |
| 10 | 0.0206 (0.0125), 0.695 | 0.0378 (0.0349), 0.690 | product | 45.6% over heads | 14.9 | product |
| 11 | 0.0168 (0.0100), 0.695 | 0.0329 (0.0292), 0.690 | product | 49.0% over heads | 19.1 | product |
| 12 | 0.0260 (0.0093), 0.695 | 0.0364 (0.0329), 0.690 | product | 28.5% over heads | 10.8 | product |
| 13 | 0.0277 (0.0151), 0.695 | 0.0404 (0.0357), 0.690 | product | 31.6% over heads | 25.0 | product |
| 14 | 0.0180 (0.0087), 0.695 | 0.0303 (0.0278), 0.690 | product | 40.5% over heads | 14.9 | product |
| 15 | 0.0300 (0.0140), 0.695 | 0.0701 (0.0672), 0.690 | product | 57.1% over heads | 8.0 | product |
| 16 | 0.0223 (0.0133), 0.695 | 0.0282 (0.0254), 0.690 | product | 20.9% over heads | 14.9 | product |
| 17 | 0.0176 (0.0112), 0.695 | 0.0252 (0.0231), 0.690 | product | 30.1% over heads | 15.9 | product |
| 18 | 0.0170 (0.0090), 0.695 | 0.0266 (0.0247), 0.690 | product | 36.2% over heads | 9.6 | product |
| 19 | 0.0187 (0.0116), 0.695 | 0.0368 (0.0346), 0.690 | product | 49.2% over heads | 9.0 | product |
| 20 | 0.0125 (0.0076), 0.695 | 0.0202 (0.0185), 0.690 | product | 37.9% over heads | 6.1 | product |
| 21 | 0.0245 (0.0165), 0.695 | 0.0329 (0.0305), 0.690 | product | 25.5% over heads | 6.1 | product |
| 22 | 0.0162 (0.0118), 0.695 | 0.0162 (0.0146), 0.690 | heads | 0.0% over product | 0.0 | product |
| 23 | 0.0095 (0.0070), 0.695 | 0.0107 (0.0096), 0.690 | product | 10.7% over heads | 4.9 | product |
| 24 | 0.0142 (0.0101), 0.695 | 0.0197 (0.0185), 0.690 | product | 28.3% over heads | 16.9 | product |
| 25 | 0.0105 (0.0082), 0.695 | 0.0096 (0.0084), 0.690 | heads | 7.9% over product | 3.4 | product |

Winners, coded: product 24, heads 2. Winners, float: product 26. Margins over 2 standard errors: 24 of 26.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.3994 | 0.2364 | 56837248 |
| heads | 0.6687 | 0.6257 | 56393480 |
| best of each block | 0.3986 | 0.2394 | 56803112 |
