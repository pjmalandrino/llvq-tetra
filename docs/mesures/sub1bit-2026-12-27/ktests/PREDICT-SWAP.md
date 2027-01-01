# PREDICT-SWAP: wgptq/LINES-CONTEXT.md part (a). Written after the evaluation gate, before any swapped number.

Forecast first: C1 more likely fails (.40 that it holds), C2 near even (.45), C3 likely (.65).

## Lines, verbatim (hash of LINES-CONTEXT.md checked)
 C1 D_all is at most -.045 nat (half of the arm-level gain of .089). My odds: .55. If it fails, the arm's gain came
    mostly from what each arm recomputes (dose, neurons, refit of down), not from the shape itself.
 C2 the sum of the 28 D_k is between 70 % and 130 % of D_all (the gain adds up block by block in context). My odds:
    .55. If D_all is over 130 % of the sum, the gain is made in the assembly.
 C3 D_k is negative on at least 19 blocks of 28. My odds: .65.

## Seen before writing
The gate only: the state GEO2ID_Q06_b1.0 (recon and stored first position) reads 1.25812 on my CPU pass, against 1.25807
in the recipe's GPU log. Gap .00005, accepted by a tolerance of .0001 written in swap.py before the reading. All D are
differences inside the CPU pass. Also known: everything in RESULTS-GEOM.md and b5.out.

## Pinned choices
1. Measure: the recipe's own held-out KL (global_tune.kl_grad, the 16 held-out windows of 512, the recipe's stored teacher).
   These windows are not among the 64 calibration windows.
2. H: second moment of the MLP input on the unswapped state, over the 64 calibration windows, position 0 out from block 2
   on; it was checked against the coder's own distortion to 2e-7 (b5.py). It is NOT recomputed when other blocks are
   swapped, also for D_all: matched on U's stream, not on the swapped one.
3. ROT form: recipe_geom2.transform("ROT"), same matrix Q, one scale a matrix, kept rows of gate and up only. Check in the
   script: at block 0 the scale must equal the ROT arm's own (same state there).
4. down, dose, neurons, attention, norms, stored first position: U's, untouched.
5. C2 uses the mean D_k; ratio = sum / D_all. If D_all is not negative, C2 is not decided. C3 counts D_k < 0 without
   regard to its error; a paired standard error over the 16 windows is printed beside.
6. Refit variant: NOT done. It needs the recipe's block solve on every state, new code and GPU time: not cheap.
7. Runs on the CPU, 4 threads, nice 15, beside run A.

## A limit of line C1, noted now
The ROT arm also rotates the error of DOWN. A gap between D_all and .089 therefore holds three things, not two: down's own
reshaping, what each arm recomputes, and the match being done on U's stream.

## Forecast (*estimated*)
D_all -.035 (80 %: -.075 to +.02); sum of D_k -.040; 20 blocks of 28 negative. Reason to expect less than the arm: U's down
was refitted to the hidden activations U's own errors produce; swapping the error removes that adaptation.
