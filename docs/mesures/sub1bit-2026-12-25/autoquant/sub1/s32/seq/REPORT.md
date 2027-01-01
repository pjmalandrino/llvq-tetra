# Look-ahead readjustment: one closed-form second visit of a built arm

Agent report, 2027-01-01, 02:30. CPU only. Nothing read on F, C4, V20 or ARC. `HYPOTHESES.md` and `HYPOTHESES-2.md` were hashed
before the runs they announce (`HYPOTHESES.sha256`).

## Verdict
Ready to run on the GPU. On train windows never used by the step, visiting block 27 alone lowers the KL of S3ROB by 4.3 %, and
visiting blocks 22 to 24 alone lowers it by 5.3 % (*measured*, CPU). The 26-block pass has not been run anywhere.
It is not a better selector: it improves any arm, and it moves the same numbers as the training stage.

## What the builder does today
Read in `recipe_alloc.py`, `channels.py`, `metric.py` (`_refit`), `metric_ls.py` (`_solve`, `_compress`), `sink.py`.
1. Every statistic is read on the CODED stream: the input of block L is the output of the blocks already coded.
2. q, k, v are coded under a metric derived at the output of the block. No refit there.
3. `o`, kept columns only, is solved again before coding. Target: the ORIGINAL state after attention. Ridge chosen on 4 held-out windows.
4. `down`, same, with the original output of the block as target. So both solves do repair the inherited error, toward the clean
   state, in squared error divided by the token's energy. All output directions count the same.
5. The dose (0, 1/2, 1) of `down` is chosen by KL on the 4 held-out windows, through the ORIGINAL blocks that follow. It is the
   only place where the output is seen, and it sees a continuation that will not exist.
6. With `--steps 0` the scales stored at 16 bits beside the codes stay as the coder left them; the input scales of `o` are billed and equal 1.
At block 27 of S3ROB the solve lowers the local error (.1275 to .1223) and raises the KL (.875 to .915 at dose 1): its log.

## Mechanism
The first build is used as the prediction of what follows each block. Blocks 2 to 27 in order. At block L: blocks before L already
readjusted, blocks after L as built. Unknowns t: relative changes of the row scales of `o` and `down`, the input scales of `o`, and
the column scales of `down` (stored in the rows of `up`). About 5,000 numbers, every one already billed.
1. Loss: D(t) = mean over tokens of KL(original || assembled model).
2. For a token, d = dD/d(output of the writer), z = its input, W its matrix. Derivative along row i: d_i (Wz)_i. Along column j: (W'd)_j z_j.
3. g = the mean of these derivatives.
4. Curvature: the same derivatives, with d replaced by the gradient of log q(y), y drawn from the model's own prediction q.
   Their second moment Q is the Gauss-Newton matrix of D, up to products between tokens, which vanish on average.
5. D(t) is about D(0) + g't + t'Qt/2, so t = -(Q + a m I)^-1 g, m being the mean of the diagonal of Q.
6. a is the one of 8 values (30 to .01) with the lowest KL on 8 other train windows. The block stays as built if none lowers it.
7. Codes do not move, so no coding noise comes in and the bits are the arm's.
Why not a weighted version of the present solve: in an unrestricted least-squares solve a constant output metric cancels.

## CPU results, S3ROB, WikiText-2 TRAIN, one KL position in 4 (*measured*)
| run | step windows | held-out windows | KL before | KL after | change |
|---|---:|---:|---:|---:|---:|
| block 27 | 24 | 6 to choose | .80898 | .77176 | -4.6 % |
| | | 6 audit | .86011 | .82314 | **-4.3 %** |
| blocks 22-24, downstream as built | 10 | 4 to choose | .79586 | .75854 | -4.7 % |
| | | 4 audit | .80974 | .76671 | **-5.3 %** |
| blocks 22-24, downstream original (control) | 10 | 4 to choose | .79586 | .77804 | -2.2 % |
| | | 4 audit | .80974 | .77925 | **-3.8 %** |
- The look-ahead beats its control on 8 windows of 8, by .0125 nat on the audit windows: 29 % of the gain there. Three blocks, 10 step windows.
- The local squared error goes UP at every visited block (.1285 to .1455 at block 27) while the KL falls. Predicted.
- The gains overlap: audit -.033 at block 22, then -.007 and -.003. Do not multiply one block's gain by 26.
- The quadratic model over-promises: block 27 predicted -.045, read -.037; block 23 predicted -.033, read -.007.
Logs: `smoke27.log`, `smoke_real.log`, `smoke_original.log`.

## A first version failed, and why it matters
Version 1 (`probe/v1_codes.py`) moved the whole writers and coded them again. It kept nothing at block 27. Two causes, *measured* there on
3 held-out train windows: its factored curvature was wrong by about ten, and coding the same writer again with NO step costs
+.015 nat (`down`) and +.006 (`o`), as much as the best step gives (-.020 to -.033). A second pass over the codes is a bad idea here.

## Hypotheses so far
v1: P1 and P3 refuted. v2: Q1 (at least 3 %, centre 5 %) and Q2 held. Open, for the GPU: Q3 to Q6. My forecast for S3ROB on F: .74, range
.66 to .81. It was written before blocks 22 to 24 showed how much the gains overlap; I now lean to the upper half of that range.

## Commands for the main session
    cd ~/llvq-sub1bit-runs/autoquant/sub1/s32/seq
    ./run_readjust.sh S3ROB_LA_s0 ~/llvq-sub1bit-runs/autoquant/sub1/build/arms/S3ROB_s0                       # the arm
    ./run_readjust.sh S3ROB_LA0_s0 ~/llvq-sub1bit-runs/autoquant/sub1/build/arms/S3ROB_s0 --tail original      # the control
Each: about 36 min of pass and 2 min of reading (*estimated*). The pass times itself on the GPU at the start, sets its number of step
windows to fit `BUDGET` (36 by default), and prints the expected end. Floor: 32 windows, so a slow GPU can go over; read that
line. `BUDGET=20 ./run_readjust.sh ...` or `--blocks 14-27` for a shorter one. Results: `arms/NAME(.log)`, `eval/NAME.(npz|json)`.
Compare with `build/eval/S3ROB_s0.npz`, paired on the windows of F.

## Risks
1. It overlaps with the training stage, which moves the same scales with 2,048 steps. I expect little left after it (Q6). So this is a
   result for the untrained table of arms, or a start that may save training steps. Not tested.
2. Fairness: S3ROB readjusted against S2 as built compares two builders. To rank selectors, run the pass on both.
3. It aims at WikiText harder than the builder does. C4 is the reading that can go wrong.
4. Blocks 0 and 1 are left alone: their first position is not stored, and a few dozen windows hold too few first tokens.
5. Never run on MPS: memory (two models, a backward pass through up to 26 blocks at 2,048 tokens), speed, and the end-of-run perplexity
   line are untested. The launcher was only tried on its two refusals.
6. `recon/` of blocks 0 and 1 are symbolic links into the source arm. Keep that arm.
7. More data than the builder for the choices: 8 train windows outside its 128. They choose one damping a block.
8. Prior art not searched. Gauss-Newton on scales under an output KL is standard machinery; claim no method.

## Next, if the arm holds
1. The pass on tonight's S3.2 table and on S2. 2. A second pass on the output (same command, ARM_DIR = the first output).
3. Training from the readjusted arm with fewer steps. 4. The same Q and g, already computed, give the in-place value of a block's
writers, usable as a price only for an arm that is built.
