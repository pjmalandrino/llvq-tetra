# tableJ: joint KL (nat, measured) against each law (computed)
Errors in percent of the measured joint. T trained Qwen3-0.6B-Base, G twin at random initialisation (ceiling J .342 nat). Twin R (trained variances) has no assembled pass: saturated at every rate. 8 validation windows of 1,024, block 0's attention original, one coder seed. 1-bit joints were known before tonight (point 162); all others were frozen first. F on rtn2, rtn3 and the 1-bit arms, and the train-window column on rtn2, rtn3, are post hoc. F on the 1-bit arms was rerun after a loading bug (NOTES). v3 with the probe's own energy, post hoc, same draws as v3: rtn2 -2.5, rtn3 +15.2, rtn4 -5.8, gptqh8 -5.8, neurons -8.5 %. K, the kernel law, only on gptqh8: 2.106 (-11.5 %).

| network, arm | joint KL (measured) | S' | K0 | v1 | v3 | F lam-free | 32 train windows | S', v1, v3 spread over 5 % of the joint? | v3 within 10 %? | nearest law |
|---|---|---|---|---|---|---|---|---|---|---|
| T rtn2 | 11.0153 | 4.444 (-59.7 %) | 11.366 (+3.2 %) | 7.756 (-29.6 %) | 10.768 (-2.2 %) | 10.530 (-4.4 %) | 10.800 (-2.0 %) | yes (57 %) | yes | v3 |
| T rtn3 | 5.7627 | 1.410 (-75.5 %) | 4.643 (-19.4 %) | 5.059 (-12.2 %) | 6.327 (+9.8 %) | 6.945 (+20.5 %) | 5.974 (+3.7 %) | yes (85 %) | yes | v3 |
| T rtn4 | 0.9342 | 0.370 (-60.4 %) | 0.624 (-33.2 %) | 0.613 (-34.4 %) | 0.813 (-13.0 %) | 0.842 (-9.9 %) | 0.860 (-7.9 %) | yes (47 %) | no | F |
| T gptqh8 | 2.3787 | 1.120 (-52.9 %) | 2.383 (+0.2 %) | 2.321 (-2.4 %) | 2.111 (-11.2 %) | 2.155 (-9.4 %) | 2.590 (+8.9 %) | yes (50 %) | no | K0 |
| T neurons | 1.1693 | 1.066 (-8.8 %) | 3.658 (+212.8 %) | 1.220 (+4.3 %) | 1.070 (-8.5 %) | 1.113 (-4.8 %) |  | yes (13 %) | yes | v1 |
| T product | 1.9299 | 1.677 (-13.1 %) | 6.289 (+225.9 %) | 1.988 (+3.0 %) | 1.752 (-9.2 %) | 1.701 (-11.8 %) |  | yes (16 %) | yes | v1 |
| T mirror | 3.1188 | 1.066 (-65.8 %) | 1.938 (-37.9 %) | 1.744 (-44.1 %) | 2.915 (-6.5 %) | 2.396 (-23.2 %) |  | yes (59 %) | yes | v3 |
| T gaus | 1.8436 | 1.066 (-42.2 %) | 3.301 (+79.0 %) | 1.731 (-6.1 %) | 1.859 (+0.8 %) | 1.811 (-1.8 %) |  | yes (43 %) | yes | v3 |
| G rtn2 | 0.2206 | 0.335 (+51.8 %) | 0.434 (+96.9 %) | 0.233 (+5.8 %) | 0.231 (+4.8 %) | 0.223 (+1.1 %) | 0.220 (-0.4 %) | yes (47 %) | yes | F |
| G rtn3 | 0.0930 | 0.109 (+17.7 %) | 0.136 (+46.7 %) | 0.099 (+6.8 %) | 0.104 (+11.4 %) | 0.103 (+10.7 %) | 0.097 (+4.1 %) | yes (11 %) | no | v1 |
| G rtn4 | 0.0328 | 0.034 (+5.0 %) | 0.038 (+16.1 %) | 0.034 (+2.7 %) | 0.034 (+3.9 %) | 0.034 (+3.7 %) | 0.033 (-0.6 %) | no (2 %) | yes | v1 |
| G neurons | 0.2496 | 0.767 (+207.4 %) | 0.550 (+120.2 %) | 0.305 (+22.3 %) | 0.281 (+12.7 %) | 0.263 (+5.5 %) | 0.262 (+5.0 %) | yes (195 %) | no | F |
