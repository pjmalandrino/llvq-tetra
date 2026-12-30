original: perplexity 13.88, ARC accuracy 62.0

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref/allT | 207,552,512 | 0 | 1.1432 | 51.98 | 42.14 | 0.5370 | 24.0 | 224 / 1907 / 0 | 0.0 |  |  |
| ref/all4 | 321,609,728 | 196 | 0.3066 | 72.16 | 18.48 | 0.1839 | 49.7 | 224 / 1907 / 0 | 0.0 |  |  |
| ref/all4g | 321,609,728 | 196 | 0.2233 | 76.81 | 16.88 | 0.1852 | 50.3 | 224 / 1945 / 0 | 0.0 |  |  |

**free, low, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/low/r/S1 | 218,871,808 | 42 | 0.5926 | 64.42 | 24.41 | 0.4510 | 30.7 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/low/r/S2 | 218,918,912 | 39 | 0.5821 | 64.54 | 24.01 | 0.4672 | 24.7 | 224 / 1907 / 26 | 14.9 | -1.8 [-2.4, -1.1] | lower |
| free/low/r/S3 | 218,845,184 | 28 | 0.7133 | 60.38 | 27.47 | 0.6485 | 25.3 | 224 / 1907 / 71 | 21.5 | +20.4 [+18.9, +21.9] | degraded |
| 8 random, mean | 218,818,560 (first) | | 1.0242 (min 0.9102, max 1.1210) | 54.43 | 37.44 | 0.5501 (4 sets) | | 224 / 1907 / 0 | | +72.8 [+70.1, +75.7] | degraded |

**free, low, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/low/g/S1 | 218,871,808 | 38 | 0.6928 | 61.67 | 26.83 | 0.4069 | 28.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/low/g/S2 | 218,918,912 | 39 | 0.6802 | 62.19 | 26.34 | 0.3924 | 33.3 | 224 / 1945 / 26 | 14.9 | -1.8 [-2.7, -0.9] | lower |
| free/low/g/S3 | 218,939,392 | 28 | 0.7526 | 59.76 | 28.35 | 0.4727 | 22.3 | 224 / 1945 / 71 | 21.5 | +8.6 [+7.3, +10.0] | degraded |
| 8 random, mean | 218,818,560 (first) | | 1.0177 (min 0.9343, max 1.0800) | 54.86 | 37.19 | 0.5490 (4 sets) | | 224 / 1945 / 0 | | +46.9 [+44.6, +49.1] | degraded |

**free, mid, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/mid/r/S1 | 230,803,456 | 63 | 0.4973 | 66.96 | 22.30 | 0.5332 | 27.3 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/mid/r/S2 | 230,850,560 | 58 | 0.5162 | 65.80 | 22.50 | 0.5088 | 25.7 | 224 / 1907 / 26 | 14.9 | +3.8 [+2.5, +5.2] | undetermined |
| free/mid/r/S3 | 230,877,184 | 50 | 0.7216 | 60.00 | 27.65 | 1.1636 | 21.0 | 224 / 1907 / 71 | 21.5 | +45.1 [+42.9, +47.4] | degraded |
| free/mid/r/S5A | 230,850,560 | 48 | 0.5833 | 63.77 | 24.14 | 0.7265 | 20.7 | 224 / 1907 / 284 | 21.5 | +17.3 [+15.4, +19.3] | degraded |
| free/mid/r/S5mA | 230,877,184 | 48 | 0.5921 | 63.63 | 24.30 | 0.6970 | 20.7 | 224 / 1907 / 253 | 21.5 | +19.1 [+17.2, +21.0] | degraded |
| free/mid/r/S5B | 230,803,456 | 49 | 0.5880 | 63.79 | 24.26 | 0.6879 | 22.0 | 224 / 1907 / 294 | 21.5 | +18.2 [+16.3, +20.3] | degraded |
| free/mid/r/S5mB | 230,877,184 | 50 | 0.5860 | 64.00 | 24.08 | 0.6707 | 21.3 | 224 / 1907 / 253 | 21.5 | +17.8 [+15.9, +19.9] | degraded |
| hand/mid/r | 230,891,520 | 56 | 0.6879 | 61.55 | 26.60 | 0.4993 | 28.0 | 224 / 1907 / 0 | 0.0 | +38.3 [+36.0, +40.7] | degraded |
| 8 random, mean | 230,729,728 (first) | | 0.9381 (min 0.8170, max 1.1728) | 56.32 | 34.47 | 0.5356 (4 sets) | | 224 / 1907 / 0 | | +88.6 [+85.5, +92.0] | degraded |

**free, mid, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/mid/g/S1 | 230,823,936 | 54 | 0.6094 | 63.58 | 24.88 | 0.5268 | 25.0 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/mid/g/S2 | 230,877,184 | 58 | 0.5930 | 63.94 | 24.28 | 0.4213 | 33.7 | 224 / 1945 / 26 | 14.9 | -2.7 [-4.1, -1.2] | lower |
| free/mid/g/S3 | 230,877,184 | 52 | 0.6020 | 63.89 | 24.58 | 0.4381 | 30.0 | 224 / 1945 / 71 | 21.5 | -1.2 [-2.5, +0.1] | non-inferior |
| hand/mid/g | 230,891,520 | 56 | 0.7117 | 60.72 | 27.48 | 0.4466 | 31.7 | 224 / 1945 / 0 | 0.0 | +16.8 [+14.8, +18.7] | degraded |
| 8 random, mean | 230,729,728 (first) | | 0.9078 (min 0.8370, max 1.0100) | 57.01 | 33.39 | 0.5381 (4 sets) | | 224 / 1945 / 0 | | +49.0 [+46.5, +51.3] | degraded |

**free, high, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/high/r/S1 | 264,581,120 | 107 | 0.3384 | 71.64 | 19.12 | 0.5172 | 28.0 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/high/r/S2 | 264,581,120 | 111 | 0.3976 | 70.09 | 20.12 | 0.3284 | 34.7 | 224 / 1907 / 26 | 14.9 | +17.5 [+14.5, +20.6] | degraded |
| free/high/r/S3 | 264,554,496 | 98 | 0.5255 | 64.85 | 22.99 | 0.5749 | 29.3 | 224 / 1907 / 71 | 21.5 | +55.3 [+51.8, +58.7] | degraded |
| 8 random, mean | 264,413,184 (first) | | 0.6790 (min 0.5479, max 0.8818) | 62.23 | 26.67 | 0.4433 (4 sets) | | 224 / 1907 / 0 | | +100.7 [+96.6, +104.5] | degraded |

**free, high, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| free/high/g/S1 | 264,534,016 | 104 | 0.3878 | 69.95 | 20.06 | 0.4764 | 30.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| free/high/g/S2 | 264,581,120 | 110 | 0.4208 | 69.76 | 20.48 | 0.3347 | 40.3 | 224 / 1945 / 26 | 14.9 | +8.5 [+5.9, +11.3] | degraded |
| free/high/g/S3 | 264,554,496 | 100 | 0.4315 | 68.63 | 20.87 | 0.3599 | 30.7 | 224 / 1945 / 71 | 21.5 | +11.3 [+8.7, +14.0] | degraded |
| 8 random, mean | 264,413,184 (first) | | 0.6104 (min 0.5222, max 0.7397) | 64.13 | 24.69 | 0.4619 (4 sets) | | 224 / 1945 / 0 | | +57.4 [+54.6, +60.3] | degraded |

**prod, low, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/low/r/S1 | 220,962,816 | 37 | 0.7175 | 60.47 | 27.53 | 0.6125 | 22.0 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/low/r/S2 | 220,962,816 | 37 | 0.6950 | 61.02 | 27.00 | 0.5263 | 29.0 | 224 / 1907 / 26 | 14.9 | -3.1 [-3.8, -2.4] | lower |
| prod/low/r/S3 | 220,962,816 | 37 | 0.8437 | 57.38 | 31.29 | 0.6900 | 24.7 | 224 / 1907 / 71 | 21.5 | +17.6 [+16.6, +18.7] | degraded |
| 8 random, mean | 220,962,816 (first) | | 0.7511 (min 0.7326, max 0.7694) | 60.02 | 28.46 | 0.4754 (4 sets) | | 224 / 1907 / 0 | | +4.7 [+4.0, +5.4] | degraded |

**prod, low, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/low/g/S1 | 220,962,816 | 37 | 0.7442 | 59.89 | 28.29 | 0.4741 | 27.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/low/g/S2 | 220,962,816 | 37 | 0.7380 | 60.28 | 28.21 | 0.4678 | 31.3 | 224 / 1945 / 26 | 14.9 | -0.8 [-1.4, -0.3] | lower |
| prod/low/g/S3 | 220,962,816 | 37 | 0.7386 | 60.13 | 28.20 | 0.7205 | 27.0 | 224 / 1945 / 71 | 21.5 | -0.8 [-1.4, -0.1] | lower |
| 8 random, mean | 220,962,816 (first) | | 0.7663 (min 0.7560, max 0.7741) | 59.64 | 28.99 | 0.5312 (4 sets) | | 224 / 1945 / 0 | | +3.0 [+2.3, +3.7] | undetermined |

**prod, mid, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/mid/r/S1 | 230,696,960 | 47 | 0.6550 | 61.76 | 25.98 | 0.4656 | 31.3 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/mid/r/S2 | 230,817,792 | 51 | 0.6429 | 62.66 | 25.65 | 0.5462 | 33.0 | 224 / 1907 / 26 | 14.9 | -1.8 [-2.6, -1.0] | lower |
| prod/mid/r/S3 | 230,864,896 | 50 | 0.7735 | 59.06 | 29.25 | 0.6696 | 21.7 | 224 / 1907 / 71 | 21.5 | +18.1 [+16.9, +19.3] | degraded |
| prod/mid/r/S5A | 230,864,896 | 50 | 0.6425 | 62.63 | 25.72 | 0.5027 | 29.7 | 224 / 1907 / 284 | 21.5 | -1.9 [-2.7, -1.1] | lower |
| prod/mid/r/S5mA | 230,864,896 | 50 | 0.6411 | 62.23 | 25.68 | 0.5132 | 30.0 | 224 / 1907 / 253 | 21.5 | -2.1 [-2.8, -1.4] | lower |
| prod/mid/r/S5B | 230,864,896 | 50 | 0.6395 | 62.65 | 25.65 | 0.5872 | 27.0 | 224 / 1907 / 294 | 21.5 | -2.4 [-3.0, -1.7] | lower |
| prod/mid/r/S5mB | 230,864,896 | 50 | 0.6418 | 62.12 | 25.71 | 0.4099 | 32.7 | 224 / 1907 / 253 | 21.5 | -2.0 [-2.8, -1.2] | lower |
| hand/mid/r | 230,891,520 | 56 | 0.6879 | 61.55 | 26.60 | 0.4993 | 28.0 | 224 / 1907 / 0 | 0.0 | +5.0 [+3.8, +6.3] | degraded |
| 8 random, mean | 230,864,896 (first) | | 0.7269 (min 0.6708, max 0.8240) | 60.33 | 27.72 | 0.4435 (4 sets) | | 224 / 1907 / 0 | | +11.0 [+10.1, +11.9] | degraded |

**prod, mid, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/mid/g/S1 | 230,696,960 | 47 | 0.6700 | 61.13 | 26.53 | 0.6386 | 26.3 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/mid/g/S2 | 230,864,896 | 50 | 0.6691 | 62.21 | 26.35 | 0.5146 | 33.3 | 224 / 1945 / 26 | 14.9 | -0.1 [-1.0, +0.8] | non-inferior |
| prod/mid/g/S3 | 230,864,896 | 50 | 0.6714 | 61.74 | 26.51 | 0.6205 | 26.7 | 224 / 1945 / 71 | 21.5 | +0.2 [-0.6, +1.0] | non-inferior |
| hand/mid/g | 230,891,520 | 56 | 0.7117 | 60.72 | 27.48 | 0.4466 | 31.7 | 224 / 1945 / 0 | 0.0 | +6.2 [+4.8, +7.6] | degraded |
| 8 random, mean | 230,864,896 (first) | | 0.7017 (min 0.6853, max 0.7098) | 61.14 | 27.16 | 0.4736 (4 sets) | | 224 / 1945 / 0 | | +4.7 [+3.9, +5.6] | degraded |

**prod, high, writer r**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/high/r/S1 | 243,193,856 | 64 | 0.5929 | 63.43 | 24.30 | 0.4658 | 30.3 | 224 / 1907 / 1362 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/high/r/S2 | 243,314,688 | 68 | 0.5922 | 64.06 | 24.28 | 0.3312 | 38.7 | 224 / 1907 / 26 | 14.9 | -0.1 [-0.8, +0.6] | non-inferior |
| prod/high/r/S3 | 243,314,688 | 68 | 0.7170 | 60.42 | 27.75 | 0.4214 | 30.7 | 224 / 1907 / 71 | 21.5 | +20.9 [+19.5, +22.4] | degraded |
| 8 random, mean | 243,314,688 (first) | | 0.7199 (min 0.6047, max 0.7852) | 59.96 | 27.61 | 0.4702 (4 sets) | | 224 / 1907 / 0 | | +21.4 [+20.3, +22.6] | degraded |

**prod, high, writer g**

| allocation | bytes | int4 matrices | KL | top-1 % | perplexity | ARC KL | ARC acc. % | calibration / encoding / selection, s | peak GPU GB | KL against S1, % [95 %] | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod/high/g/S1 | 243,193,856 | 64 | 0.5973 | 64.09 | 24.54 | 0.5388 | 35.7 | 224 / 1945 / 1364 | 21.5 | +0.0 [+0.0, +0.0] |  |
| prod/high/g/S2 | 243,314,688 | 68 | 0.6068 | 63.86 | 24.69 | 0.5157 | 33.3 | 224 / 1945 / 26 | 14.9 | +1.6 [+0.8, +2.4] | non-inferior |
| prod/high/g/S3 | 243,314,688 | 68 | 0.6115 | 63.19 | 24.91 | 0.6992 | 33.0 | 224 / 1945 / 71 | 21.5 | +2.4 [+1.7, +3.1] | undetermined |
| 8 random, mean | 243,314,688 (first) | | 0.6249 (min 0.6120, max 0.6403) | 62.95 | 25.18 | 0.5900 (4 sets) | | 224 / 1945 / 0 | | +4.6 [+3.9, +5.3] | degraded |

**Costs, seconds, writer r**

| arm | calibration | encoding | selection | selection over S1 | total | total over S1 | one more budget |
|---|---|---|---|---|---|---|---|
| S1 | 224 | 1907 | 1362 | 1.000 | 3492 | 1.000 | 0.0 |
| S2 | 224 | 1907 | 26 | 0.019 | 2157 | 0.618 | 0.0 |
| S3 | 224 | 1907 | 71 | 0.052 | 2201 | 0.630 | 0.0 |
| S5A | 224 | 1907 | 284 | 0.209 | 2415 | 0.692 | 213.5 |
| S5B | 224 | 1907 | 294 | 0.216 | 2424 | 0.694 | 222.8 |
| S5mA | 224 | 1907 | 253 | 0.186 | 2383 | 0.683 | 182.1 |
| S5mB | 224 | 1907 | 253 | 0.186 | 2384 | 0.683 | 182.6 |

**Costs, seconds, writer g**

| arm | calibration | encoding | selection | selection over S1 | total | total over S1 | one more budget |
|---|---|---|---|---|---|---|---|
| S1 | 224 | 1945 | 1364 | 1.000 | 3532 | 1.000 | 0.0 |
| S2 | 224 | 1945 | 26 | 0.019 | 2195 | 0.621 | 0.0 |
| S3 | 224 | 1945 | 71 | 0.052 | 2239 | 0.634 | 0.0 |

One more model costs the total again: no cache transfers. S2 and S3 price both int4 writers in the one pass charged here.
encoding: Tetra 1905 s, int4 rounded 1.6 s, int4 GPTQ 39 s, 6 CPU threads; peak RSS 4.1 GB, Hessians 4.9 GB

**Lines, provisional**

- A1 {'free': ('+17.3 [+15.4, +19.3]', False), 'prod': ('-1.9 [-2.7, -1.1]', True)} cost ratio 0.209
- A1b rule A {'free': '-19.2 [-20.1, -18.2]', 'prod': '-16.9 [-17.8, -16.1]'}
- A1b rule B {'free': '-18.5 [-19.4, -17.6]', 'prod': '-17.3 [-18.2, -16.5]'}
- A2 {'free': ('-1.5 [-2.3, -0.7]', 'lower'), 'prod': ('+0.2 [-0.3, +0.8]', 'non-inferior')}
- A3 0.692
- A3b 0.209
- A4 writer r {'free/low': [('S2', '+1.8 [+1.1, +2.5]', 'non-inferior'), ('S3', '-16.9 [-18.0, -15.9]', 'lower')], 'free/mid': [('S2', '-3.7 [-4.9, -2.4]', 'lower'), ('S3', '-31.1 [-32.1, -30.0]', 'lower'), ('S5A', '-14.7 [-16.2, -13.4]', 'lower'), ('S5B', '-15.4 [-16.9, -14.0]', 'lower'), ('S5mA', '-16.0 [-17.4, -14.7]', 'lower'), ('S5mB', '-15.1 [-16.6, -13.7]', 'lower')], 'free/high': [('S2', '-14.9 [-17.1, -12.7]', 'lower'), ('S3', '-35.6 [-37.0, -34.1]', 'lower')], 'prod/low': [('S2', '+3.2 [+2.5, +3.9]', 'undetermined'), ('S3', '-15.0 [-15.7, -14.2]', 'lower')], 'prod/mid': [('S2', '+1.9 [+1.0, +2.7]', 'non-inferior'), ('S3', '-15.3 [-16.2, -14.5]', 'lower'), ('S5A', '+1.9 [+1.2, +2.8]', 'non-inferior'), ('S5B', '+2.4 [+1.7, +3.1]', 'undetermined'), ('S5mA', '+2.2 [+1.4, +2.9]', 'non-inferior'), ('S5mB', '+2.1 [+1.3, +2.9]', 'non-inferior')], 'prod/high': [('S2', '+0.1 [-0.6, +0.8]', 'non-inferior'), ('S3', '-17.3 [-18.3, -16.3]', 'lower')]}
- A4b writer r, cost 0.052 {'free/low': ('+20.4 [+18.9, +21.9]', 'degraded', False), 'free/mid': ('+45.1 [+42.9, +47.4]', 'degraded', False), 'free/high': ('+55.3 [+51.8, +58.7]', 'degraded', False), 'prod/low': ('+17.6 [+16.6, +18.7]', 'degraded', False), 'prod/mid': ('+18.1 [+16.9, +19.3]', 'degraded', False), 'prod/high': ('+20.9 [+19.5, +22.4]', 'degraded', False)}
- A5 writer r {'free/low': '-42.1 [-43.1, -41.2]', 'free/mid': '-47.0 [-47.9, -46.1]', 'free/high': '-50.2 [-51.1, -49.1]', 'prod/low': '-4.5 [-5.1, -3.8]', 'prod/mid': '-9.9 [-10.6, -9.2]', 'prod/high': '-17.7 [-18.4, -16.9]'}
- A7, A8 writer r {'free': ('-27.7 [-28.9, -26.5]', 'lower'), 'prod': ('-4.8 [-5.9, -3.7]', 'lower')}
- SECONDARY, against the transposed recipe, writer r {'free S2': ('-25.0 [-26.3, -23.6]', 'lower'), 'free S3': ('+4.9 [+3.5, +6.3]', 'degraded'), 'free S5A': ('-15.2 [-16.4, -14.0]', 'lower'), 'free S5B': ('-14.5 [-15.7, -13.3]', 'lower'), 'free S5mA': ('-13.9 [-15.2, -12.7]', 'lower'), 'free S5mB': ('-14.8 [-16.0, -13.6]', 'lower'), 'prod S2': ('-6.5 [-7.3, -5.8]', 'lower'), 'prod S3': ('+12.4 [+11.1, +13.8]', 'degraded'), 'prod S5A': ('-6.6 [-7.6, -5.6]', 'lower'), 'prod S5B': ('-7.0 [-8.0, -6.0]', 'lower'), 'prod S5mA': ('-6.8 [-7.8, -5.9]', 'lower'), 'prod S5mB': ('-6.7 [-7.6, -5.8]', 'lower')}
- A9 writer r -1.8 [-2.4, -1.1]
- A4 writer g {'free/low': [('S2', '+1.9 [+1.0, +2.7]', 'non-inferior'), ('S3', '-7.9 [-9.1, -6.8]', 'lower')], 'free/mid': [('S2', '+2.8 [+1.2, +4.3]', 'undetermined'), ('S3', '+1.2 [-0.1, +2.6]', 'non-inferior')], 'free/high': [('S2', '-7.8 [-10.2, -5.6]', 'lower'), ('S3', '-10.1 [-12.2, -8.0]', 'lower')], 'prod/low': [('S2', '+0.8 [+0.3, +1.4]', 'non-inferior'), ('S3', '+0.8 [+0.1, +1.5]', 'non-inferior')], 'prod/mid': [('S2', '+0.1 [-0.8, +1.0]', 'non-inferior'), ('S3', '-0.2 [-1.0, +0.6]', 'non-inferior')], 'prod/high': [('S2', '-1.6 [-2.4, -0.8]', 'lower'), ('S3', '-2.3 [-3.0, -1.7]', 'lower')]}
- A4b writer g, cost 0.052 {'free/low': ('+8.6 [+7.3, +10.0]', 'degraded', False), 'free/mid': ('-1.2 [-2.5, +0.1]', 'non-inferior', True), 'free/high': ('+11.3 [+8.7, +14.0]', 'degraded', False), 'prod/low': ('-0.8 [-1.4, -0.1]', 'lower', True), 'prod/mid': ('+0.2 [-0.6, +1.0]', 'non-inferior', True), 'prod/high': ('+2.4 [+1.7, +3.1]', 'undetermined', False)}
- A5 writer g {'free/low': '-31.9 [-32.9, -30.8]', 'free/mid': '-32.9 [-33.9, -31.7]', 'free/high': '-36.5 [-37.6, -35.3]', 'prod/low': '-2.9 [-3.5, -2.2]', 'prod/mid': '-4.5 [-5.3, -3.8]', 'prod/high': '-4.4 [-5.1, -3.8]'}
- A7, A8 writer g {'free': ('-14.4 [-15.8, -12.9]', 'lower'), 'prod': ('-5.9 [-7.0, -4.6]', 'lower')}
- SECONDARY, against the transposed recipe, writer g {'free S2': ('-16.7 [-17.9, -15.4]', 'lower'), 'free S3': ('-15.4 [-16.6, -14.2]', 'lower'), 'prod S2': ('-6.0 [-6.9, -5.0]', 'lower'), 'prod S3': ('-5.7 [-6.7, -4.6]', 'lower')}
- A9 writer g -1.8 [-2.7, -0.9]
- R1 {'free/mid/r/S1': {'A': 41, 'B': 18, 'both': 13, 'lam': 5.439951670947536e-09, 'infeasible': 0, 'alternatives': 196, 'upgraded': 63}, 'free/mid/r/S2': {'A': 33, 'B': 23, 'both': 21, 'lam': 4.0830449403074065e-08, 'infeasible': 0, 'alternatives': 196, 'upgraded': 58}, 'free/mid/r/S3': {'A': 29, 'B': 31, 'both': 29, 'lam': 5.248645511960204e-08, 'infeasible': 0, 'alternatives': 196, 'upgraded': 50}, 'prod/mid/r/S1': {'A': 1, 'B': 5, 'both': 1, 'lam': 3.1618902309089802e-09, 'infeasible': 0, 'alternatives': 56, 'upgraded': 47}, 'prod/mid/r/S2': {'A': 13, 'B': 11, 'both': 11, 'lam': 2.267720148472336e-08, 'infeasible': 0, 'alternatives': 56, 'upgraded': 51}, 'prod/mid/r/S3': {'A': 23, 'B': 24, 'both': 22, 'lam': 2.7184761362734992e-08, 'infeasible': 0, 'alternatives': 56, 'upgraded': 50}}
- W1 +3.5 [+2.4, +4.6] all int4 -27.2 [-29.1, -25.2]
- hybrids {'free/A/law': {'flagged': 29, 'evaluated': 24, 'changed': 20, 'check_gain': -0.16184538044035435, 'check_se': 0.0061843346100661735, 'accepted': True}, 'free/A/measured': {'flagged': 29, 'evaluated': 24, 'changed': 16, 'check_gain': -0.12729183956980705, 'check_se': 0.0043180986523531015, 'accepted': True}, 'free/B/law': {'flagged': 31, 'evaluated': 24, 'changed': 19, 'check_gain': -0.15963274892419577, 'check_se': 0.006122249761868539, 'accepted': True}, 'free/B/measured': {'flagged': 31, 'evaluated': 24, 'changed': 16, 'check_gain': -0.13361539971083403, 'check_se': 0.004557365639175778, 'accepted': True}, 'prod/A/law': {'flagged': 23, 'evaluated': 23, 'changed': 8, 'check_gain': -0.1937553146854043, 'check_se': 0.00690773077392531, 'accepted': True}, 'prod/A/measured': {'flagged': 23, 'evaluated': 23, 'changed': 16, 'check_gain': -0.1270036231726408, 'check_se': 0.004808517082830735, 'accepted': True}, 'prod/B/law': {'flagged': 24, 'evaluated': 24, 'changed': 10, 'check_gain': -0.19528866279870272, 'check_se': 0.007179500617429819, 'accepted': True}, 'prod/B/measured': {'flagged': 24, 'evaluated': 24, 'changed': 18, 'check_gain': -0.12505127862095833, 'check_se': 0.004824072235935588, 'accepted': True}}
