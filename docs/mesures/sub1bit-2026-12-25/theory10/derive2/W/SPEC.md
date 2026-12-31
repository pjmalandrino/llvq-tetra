# SPEC of experiment W: the fixed-source and structure networks on the .970 b/w container of the hand recipe

Written 2026-12-31, before any loss of a new network on this container was computed. Code: `second.py`, reader: `read_second.py`.

## Object

- **Model**: Qwen3-0.6B-Base, 28 blocks, 56 residual groups. Group k even is the attention of block k/2, k odd the MLP of block (k-1)/2.
- **Container**: `autoquant/sub1/build/gate/uniform28`, .970 b/w, untrained. Every block: 1,464 neurons of 3,072, q of rank 336, k of rank 240, 480 value channels of 1,024. Read from `recon/`, `sink/` and `channels/`. `container.json` holds the sha256 of the 83 files used; every start checks them.
- **Group 0** (attention of block 0) is coded in the container and left ORIGINAL in every network, as at .5 b/w. Group 1 reads the clean stream.
- **First position.** From block 3 on, the container stores the key (before its norm) and the value of position 0. Both the coded groups and CUT use these stored vectors. In every network position 0 of the stream is put back to its clean value after each group, as in `../S/` and `../V/`. The container itself does this with one stored state, from the exit of block 2 on.
- **Windows**: the 16 of `../V/lot2.json` (train, first 1,024 tokens). None is among the 128 calibration chunks of the container; the code asserts it. Never the validation or the test split.
- **Scored**: 256 positions a window. L_X = mean KL(original || X), D_X = mean KL(REAL || X), nat.

## Networks

For the set c in {full, attn, mlp, early, late}, F the original group, Q the coded one, h* the clean stream, E_k = Q_k - F_k:

    h_{k+1} = fix[ h + F_k(h*) + E_k(h*) + R_k(h) - R_k(h*) ]   for k in the set,   h + F_k(h) otherwise

| network | response R of the coded groups |
|---|---|
| REAL | Q |
| FS | F |
| CUT | C, the original restricted to the coder's structure (below) |
| RECON | F + Q - C |
| NORESP | none, in ANY group: h = h* + running sum of E_i(h*_i), i in the set |

All five have the same clean-stream error. NORESP on `full` is the a = -1 network of `../T/`. On a partial set the original groups do not respond either: it is the bare sum of the sources.

J = (L_CUT - L_REAL) - (L_FS - L_RECON).

**Solo losses**, on `full` only: the plain coded forward with one group coded, for the 55 groups. The stream before that group is the clean one, so the pass starts there.

**Damage**: |h - h*| / |h*|, median over positions 1 to 1,023, at the input of every group, along REAL and FS, for the five sets.

## The pieces of CUT

| piece | definition | kind |
|---|---|---|
| gate, up, down | original weights; the 1,608 neurons the container dropped are at zero | **exact restriction** |
| v | mask T v_original: the 480 kept rows, T from `channels/` | **exact restriction** |
| o | o_original T^-1 mask: the 960 columns that read them | **exact restriction** |
| q | P P' q_original, P the orthonormal basis of the column span of the coded q (rank 336) | **route (a)** |
| k | the same with rank 240 | **route (a)** |
| key and value of position 0, blocks 3 to 27 | the vectors stored in the container | the container's own |
| norms | original (the container's are identical, asserted) | exact |

- v and o stay in the coordinates T, where the stored value lives. Their product is o T^-1 mask T v.
- **The value channels are not the output directions of `../S/`**: T was computed by the recipe from the original block and a metric measured on the damaged stream.
- **Route (a) is an approximation.** The recipe took the principal directions of q and k in a weighted metric, then coded the two factors. The span read here is that of the coded left factor, so it carries the quantizer's error. The projection is orthogonal in the plain output space, not in the recipe's metric. A rebuild would be needed for the unquantized directions.
- The container's o and down were solved again on the damaged stream. CUT uses the original ones. These re-fits are part of Q - C, hence of RECON.

## Checks

- **External reference.** The build logged, after each block, |student - teacher|^2 / |teacher|^2 on its 128 calibration windows of 2,048 train tokens. Position 0 is included, and BOTH streams run through the model that carries `sink.py`'s hooks: the teacher is the original weights with the stored first-position key and value from block 3 on, and the stored state at the exit of blocks 2 to 27. Stage `ref` forms the same 28 numbers with this loader and that teacher. The original v0 is formed again by `sink.constants` on the build's own draw, since the files hold it turned and cut. It is the only number the build logged on text other than the validation split. **No logged LOSS exists outside the validation split.** Two of the 128 chunks belong to the already read lots of `../N/` and `../G/`, none to lot2.
- **Loader** against the recipe's own `load_sink` and `load_recon`, at 28 block exits (stage `gate`).
- **Identities**, every window and set, 1e-5 nat: R = Q gives REAL; R = F gives FS; the plain coded forward and the fixed sources of `../F/fixed.py` give REAL and FS; R = 0 gives NORESP.
- Sizes read in the weights in use. Planted case: coded = CUT gives CUT = REAL, RECON = FS, J = 0.

A network that is not finite is stored as it is and does not stop the run.
