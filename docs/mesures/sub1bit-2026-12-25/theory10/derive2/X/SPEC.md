# SPEC of experiment X: the value of a group in place, and its prices

Object: the .970 b/w container of the untrained hand recipe, `autoquant/sub1/build/gate/uniform28`, read by `../W/second.py` unchanged. Model Qwen3-0.6B-Base. Windows: the 16 of `../V/lot2.json`, train split, 1,024 tokens. Loss L: KL(original || network), mean over the same 256 positions as V and W, nat.

## The 84 groups

Order of AutoQuant (`prices/solve.py`): blocks 0 to 27, and in each q+k, v+o, MLP.

**Block 0's attention is IN.** The stored S1, R and L all price it (blocks 0 to 27, 84 rows). W left it original. So REAL, CUT and FS "all coded" here are not W's. W's three numbers are the same networks with (0, q+k) and (0, v+o) put back. The stage `run` computes them so and compares with `../W/second.npz`, 1e-5 nat, on every window.

## Networks

A network runs the 56 residual units in order. Unit 2l is the attention of block l, unit 2l + 1 its MLP. After every unit the first position is put back to its clean value, as in W. h* is the clean input of a unit, h the input in the network.

An attention has two halves. Write A[a, b] for the attention with q and k of a, v and o of b, where F is the original, Q the container, C the structure-only weights of W. For a set of groups put back, w is the coded variant (A[Q, Q], A[F, Q], A[Q, F] or, for an MLP, Q) and w' the same with C in place of Q.

| network | answer of a unit |
|---|---|
| REAL | w(h) |
| CUT | w(h*) + w'(h) - w'(h*) |
| FS | F(h) + w(h*) - F(h*) |
| OWN | w(h), with the container's own first position instead of the clean one: free through blocks 0 to 2, stored after |

A unit with nothing coded is the original, F(h), in every network.

## "Put back to the original", by kind

| kind | weights | first position, blocks 3 to 27 |
|---|---|---|
| q+k | original q and k | the original's own key, computed from its input. The stored key is not read |
| v+o | original v and o, in the original coordinates | the original's own value. The stored value is not read |
| MLP | original gate, up, down, all neurons | nothing is stored |

- The first position is clean in these networks, so the original's own key and value there are its clean ones.
- **Re-fitted pieces.** The container solved o and down again on the damaged stream. o leaves with v+o, down leaves with the MLP. Nothing else is solved again: when q+k is put back, o stays the one fitted for the coded q+k. The other groups keep the fit they had. TRUE is the value of a swap of weights, not of a new build.
- AutoQuant's own convention differs on the first position only: it keeps the stored key for q+k and reads a stored original value for v+o.

## The clean-stream error of a half

The error of a unit in FS is w(h*) - F(h*) with w its coded variant.

- Both halves coded: E = A[Q,Q](h*) - A[F,F](h*).
- q+k put back: the unit keeps E_vo = A[F,Q](h*) - A[F,F](h*).
- v+o put back: the unit keeps E_qk = A[Q,F](h*) - A[F,F](h*).

**The halves do not add.** E = E_qk + E_vo + X, X the cross term. Putting q+k back removes E_qk + X, putting v+o back removes E_vo + X. X is removed in both. The two FSW of an attention therefore count X twice, and so do the two TRUE and the two CUTW, by the same definition. SOLO of a half holds E_qk or E_vo alone, without X.

## Measures, per window and group g

| name | definition |
|---|---|
| TRUE | L(REAL) - L(REAL, g put back) |
| SOLO | L(only g coded), the 83 others original |
| GRAD | <dL/dy, y - y_g> at REAL. y is the answer of the unit of g, y_g the answer on the same input with g put back, the sum over all positions |
| CUTW | L(CUT) - L(CUT, g put back) |
| FSW | L(FS) - L(FS, g put back) |
| OWN | TRUE in the network OWN, a check of the first-position rule |

GRAD is AutoQuant's R (`prices/rl.py`) for this folder's loss and first position. `rl.py` runs on import, so it is written again. Two checks in the gate: central differences on two groups, and the same `pull()` run with AutoQuant's own conventions on two of its own windows against `R.npz`. Those windows, 0 and 1 of `prices/windows.json`, are in none of the lots N, G, V.

**An added reported line, GRAD - SOLO.** If L is quadratic in the errors with Hessian H, and e = sum of e_g, then GRAD_g = e_g'He, SOLO_g = e_g'He_g / 2 and TRUE_g = GRAD_g - SOLO_g exactly. It has no verdict. It costs what S1 and R cost together, no pass in place.

## Checks in the stage `run`, every window, 1e-5 nat, else nothing is written

W's program against this one for REAL, CUT, FS with block 0's attention put back; the same after putting back also block 9's attention, or block 20's MLP; all 84 put back gives 0; OWN against W's own forward of the container; W's program against `second.npz`; one group put back from the stored stream against the whole forward.

## Reader

Lines X0 to X4 as in LINES.md. Brackets: 4,000 resamplings of the 84 groups, windows fixed, paired between prices; beside them 4,000 of the 16 windows, groups fixed. Verdicts read the first. R1 = 1 - sum (TRUE - P)^2 / sum TRUE^2, no fitted scale.

## Output

`inplace.npz`: base (16, 4, 256), kl (16, 5, 84, 256) float32, grad (16, 84), chk. About 7 MB.
