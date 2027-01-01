# OUT: a price read at the output of a rehearsed build (S3.2, output sensitivity)

**Verdict (2027-01-01).** Ready to launch, no price exists yet: the 308 prices need the GPU. The instrument under the price passes its gate G on the CPU: a rehearsed build, without coder, HAND weights or validation token, ranks the seven tables already read on lot F at Spearman .93 (*measured*, 4 train windows). S3ROB comes first and the control X last, as on F. Group by group it is weaker: Spearman .71 with the true in-place value (S1 .63, S3's slope .63, HAND's own gradient .82), and blocks 0 to 2 are wrong, so they keep S3's price. It cannot separate tables closer than about .03 nat, and it does not rank top-1.

## The formula
Let x be a table of levels and N(x) the REHEARSED network (below). For group i and level m,

    OUT_i(m) = KL(p || N(x with i at m)) - KL(p || N(x)),   mean over the first 12 train price windows, every 4th position.

Derivation from agent 2's proposal g_i' u_i(m) + 1/2 Var_q[T_i u_i(m)]:
1. With logits z, the exact change of KL is -(p - q)'dz + KL(q || q'), q the base output. IDENTITY.
2. To second order KL(q || q') = 1/2 Var_q[dz], and dz = T_i u + curvature. So his price is the expansion of OUT, to order 2, without the curvature.
3. The Jacobian-vector product T_i u costs a forward pass through the blocks after i. The finite pass costs the same, and is exact. So OUT replaces the expansion.
4. It matters: on HAND the slope R is 2.17 times the true fall and R - GN/2 is within 14 % (M2, section 3, *measured* there); the fall is what OUT reads.
5. u_i(m) is taken with the builder's readjustment: the group's own writer (`o` or `down`) is solved again at level m on the damaged stream, and with `--follow 1` the next writer too.
6. At the last MLP this is agent 2's exact conditional test of the four candidates.

The rehearsed network, block after block, on 20 calibration windows (4 more choose ridge and dose), from the original weights:
- gate, up, v: the original plus Gaussian error, white in the metric of the input, with the relative energy the coder made on the stored cells. The same draw serves the four levels.
- neurons: the builder's output-energy order. Channels: each value head turned to its principal output channels, then the energy order. The four levels are nested.
- `o`, `down`: closed form against the original state, on the damaged stream, ridge and dose chosen as the builder does; then an error of the relative size logged when the cells were coded.
- q, k: the stored cells at the hand level. Another level multiplies the error by sqrt(s(m)/s(h)), s the S1 curve.
It uses no coder, no HAND weight and no validation token.

## Departures
1. From the brief: the trajectory is not Lost Response's prediction. LR's level is 33 % high even on the right codes, and its cells have writers solved on the clean stream (M2, sections 1, 2, 4). The rehearsal solves both by running the damaged network. So it IS an assembled model, but of surrogate weights. It needs about the price of a few hundred passes, not a build.
2. From the builder: no pre-coding of `o`/`down`; 20 fit windows and not 124; four ridges and not ten; orders and bases read on the clean stream; G of v from the norm of `o` alone; ridge and dose of a changed level are those of the base.
3. `--follow 1` at block 0's MLP keeps the base's one-token term in block 1.
4. Blocks 0 to 2 are NOT priced by OUT (`--blocks 3-27`): they take the S3 price scaled to OUT's range, by the rule written before check R2 was run.
5. It still reads S1's artefacts: the cells (sizes of errors, q and k) and the S1 curve for q+k. So the 101 minutes of S1 are not saved yet. The sizes vary little, and one block in four would probably give them: not tested.
6. Additivity: each option is read alone around a base. OUT2 reads them again around OUT1, 60 or so groups away from HAND.

## CPU checks (smokes: few windows, 2 threads; *measured* unless said)
1. Mechanics: `price` on blocks 26-27 and on block 0 with `--follow 1` (3 + 1 calibration windows, 1 price window) runs to the end. Those numbers are void: 6,144 fit positions for a writer of 1,464 to 2,280 inputs. CPU clock, 2 threads, load 7 to 10: 234 s and 175 s in all.
2. Gate G: 16 + 2 calibration windows, 4 price windows, dose 1 below block 24 and read on the tail from there; 354 to 425 s a table.
```
table          rehearsed KL (change)   F KL (change)   rehearsed top-1   F top-1
uniform      1.2854 (+0.0000)   0.9439 (+0.0000)   51.51   56.85
alloc_X      1.3450 (+0.0596)   1.0286 (+0.0847)   49.07   55.84
alloc_S2     1.1634 (-0.1220)   0.8538 (-0.0901)   51.46   58.72
S3_ROBUST    1.1423 (-0.1431)   0.8472 (-0.0967)   51.76   58.44
alloc_S3     1.1583 (-0.1272)   0.8775 (-0.0664)   50.63   57.96
S2vo         1.2359 (-0.0496)   0.9180 (-0.0259)   51.81   57.62
PAIRvo       1.2866 (+0.0012)   0.9227 (-0.0213)   50.98   56.99
Spearman KL 0.929, top-1 0.357; Pearson of KL changes 0.946; slope F change / rehearsed change 0.69
KL change against uniform, window by window:
  uniform      [0. 0. 0. 0.]
  alloc_X      [0.025 0.076 0.089 0.048]
  alloc_S2     [-0.111 -0.138 -0.122 -0.117]
  S3_ROBUST    [-0.134 -0.203 -0.092 -0.144]
  alloc_S3     [-0.151 -0.173 -0.075 -0.109]
  S2vo         [-0.087 -0.057 -0.04  -0.015]
  PAIRvo       [-0.053  0.015  0.01   0.033]
```
   G1 HOLDS (Spearman .93 over 7 tables, .75 wanted). G2 HOLDS (S2 is .005 above S3, inside the .01 allowed). G3 HOLDS (1.285 for HAND, real 1.124 on the same 4 windows; Lost Response gives 1.454 on HAND's codes).
   What it does not see: S3 and S2 are inverted (-.005 rehearsed, +.024 on F). So two tables closer than about .03 rehearsed are not told apart. Top-1 is not ranked at all (.36): the rehearsal gives no right to a top-1 forecast. No number was fitted on F, but seven tables are few.
3. Check R, each group restored alone in the rehearsed HAND-level network (12 + 2 calibration windows, 3 price windows), against TRUE of HAND's real codes:
```
RESTORE against TRUE: sums 0.858 and 0.628
  rehearsed  Spearman 0.709 [0.551, 0.830] groups drawn; q+k 0.63, v+o 0.41, MLP 0.51
  S1         Spearman 0.625 [0.465, 0.762] groups drawn; q+k -0.10, v+o 0.15, MLP 0.03
  L of S3    Spearman 0.633 [0.457, 0.776] groups drawn; q+k 0.74, v+o 0.12, MLP -0.04
  R of HAND  Spearman 0.817 [0.696, 0.905] groups drawn; q+k 0.84, v+o 0.62, MLP 0.71
  by block, MLP rehearsed [ 0.028  0.013 -0.036  0.017  0.038  0.02   0.012  0.033  0.025  0.018
  0.015  0.015  0.013  0.014  0.01   0.024  0.019  0.019  0.016  0.024
  0.024  0.011  0.019  0.016  0.017  0.018  0.038  0.046] 
  by block, MLP TRUE      [ 0.002  0.002  0.003 -0.     0.019  0.017  0.008  0.016  0.015  0.008
  0.012  0.016  0.017  0.009  0.01   0.02   0.022  0.015  0.017  0.01
  0.017  0.007  0.009  0.018  0.017  0.02   0.038  0.062] 
  by block, v+o rehearsed [ 0.068  0.013 -0.165  0.001  0.004  0.005  0.022  0.026  0.02   0.016
  0.016  0.012  0.01   0.009  0.006  0.007  0.009  0.005  0.009  0.018
  0.018  0.017  0.012  0.012  0.016  0.033  0.032  0.017] 
  by block, v+o TRUE      [ 0.017 -0.001 -0.003  0.001  0.012  0.004  0.011  0.015  0.013  0.012
  0.009  0.004  0.003  0.012  0.006  0.004  0.001 -0.002  0.005  0.007
  0.005 -0.003  0.005  0.006  0.003  0.01  -0.001  0.005]
```
   R1 .709: NOT HELD (.75) and NOT REFUTED (.65). R2 HOLDS (.858). R3 HOLDS (MLP .51, S1 .03). Above S1 and S3's L on the whole and far above both on MLP and v+o; under HAND's own gradient, which needs the assembled model.
4. Check R2, blocks 0 to 2 again after correcting the noise metric to the builder's rule on position 0 (*measured*, same windows):
```
groups: blocks 0, 1, 2 x (q+k, v+o, MLP)
before [ 0.036  0.068  0.028  0.006  0.013  0.013  0.001 -0.165 -0.036]
after  [ 0.036  0.069  0.029  0.007  0.013  0.014  0.002 -0.103 -0.04 ]
TRUE   [ 0.015  0.017  0.002  0.001 -0.001  0.002  0.007 -0.003  0.003]
base KL before [1.3   1.572 1.233] after [1.301 1.575 1.233]
```
   The correction explains part of the block 2 v+o anomaly only (-.165 to -.103, wanted above -.03, limit -.08): CAUSE WRONG or incomplete. The surrogate does not represent blocks 0 to 2; their OUT price is not used. Gate G and check R were run before this correction; they were not run again.
5. Solver: gives back the stored S1, S3 and S3ROB tables exactly (0 group of difference). On a SYNTHETIC price (S1 with random factors) both tables pass the builder's account. Uncovered groups are filled with the scaled S3 price and said so.
6. `auto`, the mode of the launcher, ran to the end on the CPU (619 s: 2 + 1 calibration windows, 1 price window, block 27 only, OUT2 included). The three tables pass the account. Its tables in `smoke/auto/tables/` are VOID, never build them.

## Commands for the main session
    cd ~/llvq-sub1bit-runs/autoquant/sub1/s32/out
    ./launch_price.sh                                    # GPU lock, writes run/; BUDGET=1e9 ./launch_price.sh forces OUT2
    grep -A30 "SEALED RULE" run/price.log                # main and second, tables, account
    ../../build/run_arm.sh S32OUT <absolute path of run/tables/MAIN.json>
To solve again from a price file: `~/llvq-sub1bit-runs/venv/bin/python -B solve_s32.py run/auto_P1.npz DIR`.

## GPU time (*estimated*, never run on MPS; +-40 %)
From the stored clocks (.5 to .6 s for a full pass of one 2,048 window in `prices/`): preparation 1 min, price P1 about 20 min, three rehearsals about 10 min: 31 min. P1 is saved before the rehearsals. OUT2 (26 min more) starts only if the clock is under 1,500 s by then, so it is probably skipped.
If time is short, `--follow 0` in the launcher saves about 7 min and loses the answer of the next writer.
Not covered by the time limit: blocks 0 to 2, 33 options of 308, by decision (HYPOTHESES-3.md). The other 275 are read.

## Risks
1. Resolution. S3ROB is already best among the seven. If the main candidate is under it by less than .03 rehearsed, the build is close to a coin flip. Say it before launching the arm.
2. Seven known tables are a small sample, and four of them differ by large moves. Gate G says the sign of large changes is right, not that an optimum is found. An optimiser on this price will also exploit its errors.
3. Surrogate codes. White Gaussian error is not the coder's error; the dose 1 used in the CPU gate is not the builder's rule below block 24 (the GPU run reads the tail everywhere).
4. 20 fit windows for 3,072 inputs: level too high (1.285 for 1.124), and high-level MLP options may be undervalued because their writer has more to fit. This bias pushes AGAINST neurons.
5. MPS was not exercised: the code was run on the CPU only. All double-precision algebra stays on the CPU by construction; a failure would show in the first two minutes.
6. Selection: the gate used lot F results of arms already read. The price itself does not.
