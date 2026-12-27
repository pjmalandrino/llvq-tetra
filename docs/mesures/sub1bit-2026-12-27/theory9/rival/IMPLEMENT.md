# IMPLEMENT: rival.py
Never run on a language model. Checked on CPU only: toy.py, toy.log. The bench adapter bench() was written from the source of bench2, lab and blib and has NOT been executed.

## Theirs
truth(net) measures eq. 10 to 17 on the assembled run: R, R_prop, Q, R_I, G, D and its overlaps, channel medians, plus c and e of the block. describe(rows) iterates (18). terms(G, Q) gives the terms of (19).
Net(..., restore=False) is the paper convention (every token). restore=True is the bench's: position 0 put back after each block and left out of all sums.

## Mine, not in the paper
**1. Gains without the assembled pass**, gains(net, mode). Their recursion cannot be fed from blocks taken alone, because G needs the damaged state.
- self (primary): the state is their own eq. 11 with I = 0, brought to the energy Rhat_l before each gain is read. It uses nothing but their P and C.
- iso: Gaussian displacement with the energy Rhat_l of each position. No direction assumed.
This is the only form in which their recursion can compete as a prediction. Call it "their recursion, fed one block at a time". Do not call it their method.

**2. From the scalar to a KL**, bridges(). A scalar has no direction, so a bridge must add one.
- eq19 (primary): the state error is a sum of the L outputs u_l of blocks coded alone, carried by the original network, each brought to the energy of its term in (19), with random signs, KL averaged over 16 draws. Reason: (19) is a sum of energies without overlaps, and random signs remove the overlaps in mean. Everything comes from single blocks.
- lin: sum of K_l times the energy ratio, the small-damage limit of eq19.
- dir: the direction of the I = 0 vector stream at the energy Rhat_L. It borrows the vector form, so it favours them.
- iso: Gaussian output error at the energy Rhat_L. Kept as the uninformed case.
floor_dir puts the TRUE direction at the predicted energy: it gives the KL error due to the energy alone. With the truth command, the same bridges are fed with the measured gains. This separates the bridge's error from the recursion's.

**3. The local laws on their target.** energy(net, bench_stream(S)) gives R_l of any local stream at block boundaries (stream3 of v3.py, stream(mode="K0") of lab.py). Average v3 over its draws in energy, not in state.

## Checks passed (toy.log: 8 random pre-norm blocks, three coders, three amplitudes, both conventions, 18 cells)
- With D put back the recursion closes to 4e-16. The unrolled sum equals the iteration to 1e-12. The 1 + e - 2c identity holds to 1e-9.
- drop_I equals the assembly when the block's error does not depend on its input.
- With frozen errors, bridge eq19 is within 3 % of the true KL at KL .0004 to .06. The toy says nothing about large KL, where eq19 is untested.

## Commands, later
rival.py q T rtn3 predict, freeze the hash of d/rv_pred_T_rtn3.npz, then rival.py q T rtn3 truth (it refuses without the prediction file). Hash and refusal on an unfrozen file are left to the caller.
Cost per arm in forward passes of the 8 windows, L = 28: about 14 passes for the blocks alone, about 8 for the rest of predict, about 4 for truth, plus some 45 output heads for the KLs. No time given: nothing was timed.
