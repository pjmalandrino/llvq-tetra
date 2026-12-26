# Container map of PleIAs/Pleias-350m-Preview

Revision f175e52d0411f2c5273b5de549ddc98ce7f3f5d6. Untrained splices, one group at a time, 1.5 b/w asked. KL on 16 windows of 2048 tokens of the train split, 32 other windows for the second moments. All KL measured, bits exact by the coder's own accounts.

The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL coded (KL float), b/w.

## mlp

| block | product | mixed | neurons | winner | margin | se | float winner |
|---|---|---|---|---|---|---|---|
| 0 | 0.1787 (0.0756), 1.463 | 0.0499 (0.0235), 1.448 | 0.0431 (0.0187), 1.445 | neurons | 13.7% over mixed | 6.9 | neurons |
| 1 | 0.0213 (0.0101), 1.463 | 0.0138 (0.0079), 1.448 | 0.0123 (0.0070), 1.445 | neurons | 11.2% over mixed | 5.7 | neurons |
| 2 | 0.0253 (0.0125), 1.463 | 0.0153 (0.0090), 1.448 | 0.0139 (0.0076), 1.445 | neurons | 9.3% over mixed | 4.2 | neurons |
| 3 | 0.0340 (0.0164), 1.463 | 0.0241 (0.0144), 1.448 | 0.0219 (0.0126), 1.445 | neurons | 9.0% over mixed | 4.5 | neurons |
| 4 | 0.0318 (0.0163), 1.463 | 0.0198 (0.0112), 1.448 | 0.0178 (0.0091), 1.445 | neurons | 10.1% over mixed | 5.7 | neurons |
| 5 | 0.0330 (0.0168), 1.463 | 0.0233 (0.0133), 1.448 | 0.0203 (0.0109), 1.445 | neurons | 13.0% over mixed | 5.5 | neurons |
| 6 | 0.0328 (0.0156), 1.463 | 0.0229 (0.0130), 1.448 | 0.0204 (0.0109), 1.445 | neurons | 11.2% over mixed | 4.0 | neurons |
| 7 | 0.0327 (0.0147), 1.463 | 0.0216 (0.0112), 1.448 | 0.0190 (0.0090), 1.445 | neurons | 12.2% over mixed | 8.6 | neurons |
| 8 | 0.0308 (0.0140), 1.463 | 0.0175 (0.0093), 1.448 | 0.0160 (0.0082), 1.445 | neurons | 8.9% over mixed | 5.0 | neurons |
| 9 | 0.1869 (0.0384), 1.463 | 0.0493 (0.0094), 1.448 | 0.0501 (0.0086), 1.445 | mixed | 1.5% over neurons | 0.9 | neurons |
| 10 | 0.0983 (0.0188), 1.463 | 0.0215 (0.0088), 1.448 | 0.0181 (0.0084), 1.445 | neurons | 15.5% over mixed | 15.9 | neurons |
| 11 | 0.0286 (0.0121), 1.463 | 0.0163 (0.0082), 1.448 | 0.0150 (0.0076), 1.445 | neurons | 8.0% over mixed | 6.5 | neurons |
| 12 | 0.0243 (0.0106), 1.463 | 0.0150 (0.0076), 1.448 | 0.0139 (0.0071), 1.445 | neurons | 6.9% over mixed | 7.0 | neurons |
| 13 | 0.0237 (0.0103), 1.463 | 0.0140 (0.0069), 1.448 | 0.0128 (0.0063), 1.445 | neurons | 8.7% over mixed | 10.7 | neurons |
| 14 | 0.0246 (0.0108), 1.463 | 0.0148 (0.0077), 1.448 | 0.0138 (0.0072), 1.445 | neurons | 7.0% over mixed | 9.1 | neurons |
| 15 | 0.0298 (0.0142), 1.463 | 0.0163 (0.0079), 1.448 | 0.0151 (0.0072), 1.445 | neurons | 7.7% over mixed | 7.6 | neurons |
| 16 | 0.0264 (0.0114), 1.463 | 0.0157 (0.0079), 1.448 | 0.0142 (0.0070), 1.445 | neurons | 9.5% over mixed | 13.9 | neurons |
| 17 | 0.0289 (0.0126), 1.463 | 0.0157 (0.0077), 1.448 | 0.0141 (0.0066), 1.445 | neurons | 10.1% over mixed | 7.1 | neurons |
| 18 | 0.0262 (0.0117), 1.463 | 0.0148 (0.0074), 1.448 | 0.0137 (0.0063), 1.445 | neurons | 7.8% over mixed | 7.3 | neurons |
| 19 | 0.0260 (0.0116), 1.463 | 0.0145 (0.0070), 1.448 | 0.0129 (0.0059), 1.445 | neurons | 11.0% over mixed | 7.4 | neurons |
| 20 | 0.0258 (0.0120), 1.463 | 0.0147 (0.0074), 1.448 | 0.0130 (0.0060), 1.445 | neurons | 11.4% over mixed | 8.6 | neurons |
| 21 | 0.0264 (0.0124), 1.463 | 0.0156 (0.0086), 1.448 | 0.0137 (0.0065), 1.445 | neurons | 12.1% over mixed | 4.7 | neurons |
| 22 | 0.0282 (0.0138), 1.463 | 0.0160 (0.0083), 1.448 | 0.0143 (0.0067), 1.445 | neurons | 11.0% over mixed | 10.1 | neurons |
| 23 | 0.0331 (0.0166), 1.463 | 0.0202 (0.0118), 1.448 | 0.0182 (0.0099), 1.445 | neurons | 9.9% over mixed | 8.2 | neurons |
| 24 | 0.0459 (0.0219), 1.463 | 0.0217 (0.0110), 1.448 | 0.0200 (0.0090), 1.445 | neurons | 7.7% over mixed | 5.0 | neurons |
| 25 | 0.0749 (0.0359), 1.463 | 0.0415 (0.0206), 1.448 | 0.0359 (0.0191), 1.445 | neurons | 13.5% over mixed | 5.6 | neurons |

Winners, coded: neurons 25, mixed 1. Winners, float: neurons 26. Margins over 2 standard errors: 25 of 26.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 1.1785 | 0.4669 | 299143104 |
| mixed | 0.5460 | 0.2672 | 295994816 |
| neurons | 0.4934 | 0.2295 | 295405760 |
| best of each block | 0.4926 | 0.2302 | 295428416 |

## attn

| block | product | heads | winner | margin | se | float winner |
|---|---|---|---|---|---|---|
| 0 | 0.0004 (0.0001), 1.475 | 0.0022 (0.0013), 1.447 | product | 81.8% over heads | 11.9 | product |
| 1 | 0.0036 (0.0007), 1.475 | 0.0041 (0.0022), 1.447 | product | 11.7% over heads | 0.6 | product |
| 2 | 0.0038 (0.0010), 1.475 | 0.0044 (0.0030), 1.443 | product | 12.5% over heads | 3.3 | product |
| 3 | 0.0060 (0.0015), 1.475 | 0.0033 (0.0016), 1.447 | heads | 44.3% over product | 9.7 | product |
| 4 | 0.0080 (0.0021), 1.475 | 0.0079 (0.0055), 1.447 | heads | 1.5% over product | 0.3 | product |
| 5 | 0.0046 (0.0019), 1.475 | 0.0029 (0.0015), 1.447 | heads | 37.0% over product | 10.0 | heads |
| 6 | 0.0042 (0.0017), 1.475 | 0.0035 (0.0024), 1.447 | heads | 17.0% over product | 2.9 | product |
| 7 | 0.0059 (0.0022), 1.475 | 0.0060 (0.0044), 1.447 | product | 0.3% over heads | 0.1 | product |
| 8 | 0.0059 (0.0017), 1.475 | 0.0051 (0.0029), 1.447 | heads | 13.8% over product | 3.8 | product |
| 9 | 0.0098 (0.0031), 1.475 | 0.0097 (0.0064), 1.447 | heads | 1.1% over product | 0.3 | product |
| 10 | 0.0100 (0.0031), 1.475 | 0.0102 (0.0069), 1.447 | product | 1.8% over heads | 0.9 | product |
| 11 | 0.0084 (0.0024), 1.475 | 0.0114 (0.0087), 1.447 | product | 26.3% over heads | 14.4 | product |
| 12 | 0.0132 (0.0020), 1.475 | 0.0117 (0.0064), 1.447 | heads | 11.5% over product | 3.8 | product |
| 13 | 0.0135 (0.0028), 1.475 | 0.0158 (0.0102), 1.447 | product | 14.5% over heads | 8.0 | product |
| 14 | 0.0099 (0.0020), 1.475 | 0.0105 (0.0070), 1.447 | product | 5.9% over heads | 2.3 | product |
| 15 | 0.0143 (0.0025), 1.475 | 0.0144 (0.0077), 1.447 | product | 0.8% over heads | 0.2 | product |
| 16 | 0.0115 (0.0029), 1.475 | 0.0090 (0.0048), 1.447 | heads | 22.1% over product | 7.7 | product |
| 17 | 0.0095 (0.0030), 1.475 | 0.0056 (0.0028), 1.447 | heads | 40.6% over product | 18.9 | heads |
| 18 | 0.0082 (0.0016), 1.475 | 0.0089 (0.0060), 1.447 | product | 7.6% over heads | 1.7 | product |
| 19 | 0.0096 (0.0027), 1.475 | 0.0105 (0.0078), 1.447 | product | 8.5% over heads | 1.2 | product |
| 20 | 0.0062 (0.0018), 1.475 | 0.0034 (0.0014), 1.447 | heads | 45.3% over product | 14.2 | heads |
| 21 | 0.0122 (0.0038), 1.475 | 0.0149 (0.0112), 1.447 | product | 18.2% over heads | 3.0 | product |
| 22 | 0.0084 (0.0032), 1.475 | 0.0080 (0.0057), 1.447 | heads | 5.5% over product | 0.8 | product |
| 23 | 0.0054 (0.0023), 1.475 | 0.0039 (0.0023), 1.447 | heads | 27.6% over product | 6.6 | heads |
| 24 | 0.0080 (0.0031), 1.475 | 0.0085 (0.0063), 1.447 | product | 5.9% over heads | 2.4 | product |
| 25 | 0.0063 (0.0033), 1.475 | 0.0043 (0.0025), 1.447 | heads | 31.6% over product | 13.3 | heads |

Winners, coded: product 13, heads 13. Winners, float: product 21, heads 5. Margins over 2 standard errors: 17 of 26.

| total over complete blocks | sum of KL coded | sum of KL float | bits |
|---|---|---|---|
| product | 0.2071 | 0.0587 | 120669952 |
| heads | 0.2001 | 0.1289 | 118360436 |
| best of each block | 0.1863 | 0.0742 | 119522364 |
