# PREDICT-lam: lam ranges, frozen before any lam or c of synth2 is read (only S', K0 and v1 of T rtn2 have been printed: 4.44, 11.37, 7.76)
lam_arm = least squares of 1/(1 + lam a_w) on the group-level c, all groups, own displacements x .25 to 4, rows with a_w in [.02, 2].
| arm | lam_arm expected |
|---|---|
| T rtn2 | 1.5 to 3.5 |
| T rtn3 | 2 to 4.5 |
| T rtn4 | 2 to 5 |
| T gptq2, gptq3 (if run) | 1.5 to 4.5 |
| T neurons, product (1-bit) | 2 to 4 |
| R, all quantizers | .4 to 1.2 |
| R neurons | .5 to 2 |
