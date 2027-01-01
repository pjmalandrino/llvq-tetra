# The fixed-source model: a path-free check of the coded groups' response (prepared 2026-12-31). NOT sealed, real stage NOT launched

Labels: *measured* on the real model, *computed* from arrays or on a toy, *estimated* never run.

## 1. Object
The same as `../L/SPEC.md`, section 1, by import of `../L/level.py`: Qwen3-0.6B-Base, .5 b/w container `../N/w/q_n0.5`, 55 coded groups (1 to 55), group 0 never coded, even = attention, odd = MLP, 16 WikiText-2 TRAIN windows of `../N/lot.json` (1,024 tokens, 256 scored positions, hash checked), one window at a time.
Loss = mean over the 256 positions of KL(p || q), p the original network.

Notation: h*_k is the CLEAN stream at the input of group k. F_k is the original group. E_k(h) = coded_k(h) - F_k(h). P0 resets the first position.

| model | recursion | coded weights read |
|---|---|---|
| REAL | h_{k+1} = P0[h_k + coded_k(h_k)] = P0[h_k + F_k(h_k) + E_k(h_k)] | the damaged stream |
| **FS** | h_{k+1} = P0[h_k + F_k(h_k) + E_k(h*_k)] | the clean stream only |
| FS_early | FS in groups 1 to 27 (blocks 0 to 13, 27 groups), REAL in 28 to 55 | both |
| FS_late | REAL in groups 1 to 27, FS in 28 to 55 (blocks 14 to 27, 28 groups) | both |
| FS_attn | FS in the 27 coded attention groups, REAL in the MLPs | both |
| FS_mlp | FS in the 28 MLP groups, REAL in the attentions | both |

FS is the original network with 55 constants added to its stream. The original groups still respond to the damage, at all orders. **What FS removes is E_k(h_k) - E_k(h*_k): the change of the coding ERROR when its input is damaged. It is not the whole response of a coded group.**

## 2. Exactness
- **Source.** E_k(h*_k) = raw(coded, k, H[k]) - raw(original, k, H[k]). `raw` is the function that `../L/` uses for its losses and its solo errors (`level.solo_losses`, `level.ray`). H[k] is the clean pass of the same window.
- **Norms inside a group.** Both branches read h*_k through the block's own RMSNorm, evaluated at h*_k. The same holds for q_norm and k_norm, for the rotary step and for the attention scores. The coded branch has its own scores. Nothing is linearised and no scale is taken from the damaged stream. The norms are never coded.
- **Last norm.** It belongs to no group. It is live in every variant.
- **First position.** After every group, coded or not, position 0 is set to the clean value, as in `../L/`. The value of E_k(h*_k) at position 0 is therefore erased, never used (gate check). The other positions of E_k(h*_k) were computed with the clean first position in the attention, which is also what the damaged stream holds there.
- **Rounding.** The group output is written as `../L/` writes it, o + 1 * (coded - o).

## 3. Exact facts, never a finding
- One group alone: its input is clean, so FS = REAL. Hence sum over i of L(e_i) is the same number for both models.
- Group 1 always reads the clean stream (group 0 is never coded), so its choice changes nothing in REAL.
- **gap_FS - gap_REAL = L_FS - L_REAL.** With gap_REAL already known to be positive (point 384), a held F1 nearly forces a held F2. F2 is a separate question only when F1 is not held.
- On its own diagonal the FS model has no direct term, since its sources are constants.
- **L_FS - L_REAL is not minus I_D of any path.** *Computed* on agent 2's two branches at b = .03: L_FS - L_REAL = +.0116, against I_D = -.0041 on the diagonal and -.0060 on the square. It is a third quantity, with no path in it. The -3.27 nat of point 384 must not be put beside it as a prediction or as a check of size.

## 4. What "path-free" covers
L_FS is one forward pass of one defined network. No gate moves. Two choices remain, and they are in the definition:
1. The error is taken at the CLEAN stream. Another reference point would give another network.
2. The splitting into groups. An MLP or an attention is one source. A source a block or a matrix would give another network.

## 5. Stages
| stage | content |
|---|---|
| gate | one FIT train window outside the lot; identities only; `gate.pass` holds the hash of the code and is written by a Mac GPU run only |
| run | 16 windows: REAL first, compared with `../L/solo.npz` within 1e-4 nat, and the run stops there if it is off; then the five variants; then three identities a window |
Output `fixed.npz`: KL, top-1 agreement and cross-entropy a position, the four checks a window. The log prints no loss.

## 6. Checks
1. *Toy, float64* (`toy_check.py`): on agent 2's z = g1 + b g2 - .05 g1 g2 the fixed z is 1 + b, so exactly the cross term is dropped. Also a random nonlinear network with a stored first position, against the definition written by hand; a planted bug (sources read on the damaged stream) gives back REAL and is caught.
2. *Tiny random Qwen3* (`dry_cpu.py`): gate, run, reader end to end. One source read on a stream moved by 2 % fails the gate.
3. *Gate, real weights*: REAL against `level.py` and against `curv.stream`; one group alone, groups 1, 5, 21, 36, 55; group 1; the first position; and **the full FS against an independent program**, `frozen.py` unmodified, mode F (constant jumps), with the jumps taken at the clean stream. Only differences are printed.
4. *Reader* (`read_fixed.py synth`): seven planted cases.
