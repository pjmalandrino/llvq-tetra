# PREDICT-KEY, frozen after the singles and before any assembled pass of calc/key.py
Question: the key of position 0 raises the single damage of attention. Does it also raise the COMPOSITION FACTOR? 0.6B, 4 held-out train windows, block 0's attention original. k = key of 0 exact at run time. gptqw8 = GPTQ 3 bits everywhere with position 0 weighted 1,024 times in the Hessians of k and v, no run-time help. rtn3 and rtn4 are known on other windows (factors 4.09, 2.52): not blind.
Predictor of PREDICT-COMPOSE.md, unchanged (computed):
```
fit on 30 arms: A 0.0560 B 1.7428 residual sd of ln 0.253; constant rival 1.627; constant for the coded-neuron arms 1.075, for ordinary rounding (rtn3, rtn4) 3.212
K rtn3                                         N 55 S 1.6877 sat 0.586 factor 2.938 [2.28, 3.78] joint 4.9582 | rival constant: joint 2.7455
K rtn3k                                        N 55 S 1.1000 sat 0.363 factor 1.993 [1.55, 2.57] joint 2.1918 | rival constant: joint 1.7894
K rtn4                                         N 55 S 0.4360 sat 0.320 factor 1.846 [1.43, 2.38] joint 0.8049 | rival constant: joint 0.7093
K rtn4k                                        N 55 S 0.3469 sat 0.127 factor 1.319 [1.02, 1.70] joint 0.4576 | rival constant: joint 0.5644
K gptqa8                                       N 55 S 1.4374 sat 0.677 factor 3.443 [2.67, 4.43] joint 4.9490 | rival constant: joint 2.3383
K gptqa8k                                      N 55 S 0.7326 sat 0.330 factor 1.880 [1.46, 2.42] joint 1.3771 | rival constant: joint 1.1917
K gptqw8                                       N 55 S 0.5229 sat 0.127 factor 1.319 [1.02, 1.70] joint 0.6899 | rival constant: joint 0.8507
```
Lines
 K1 the factor falls by at least 20 % from rtn3 to rtn3k, and from rtn4 to rtn4k.
 K2 GPTQ: the joint of gptqw8 is under a third of the joint of gptqa8.
 K3 predictor within 25 % on at least 5 of the 7 arms.
 K4 ordinary GPTQ everywhere assembles no better than its hybrid did (factor over 2.12).
 My own doubt: the factor of rtn4k may stay high, since rounding 4 bits had a large factor at a small delta.
