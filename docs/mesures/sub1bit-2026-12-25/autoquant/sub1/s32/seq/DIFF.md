# readjust.py against the builder

No copy of `recipe_alloc.py` was made: the pass runs AFTER the builder, on its `--out`, so a build is not paid again
(S3ROB took 2,275 s) and the same pass applies to any arm (S2, S3ROB, a table of tonight, the output of an earlier pass).

| | builder | this pass |
|---|---|---|
| codes of the 7 matrices, norms, kept channels and neurons, stored first position | written | bit-identical up to the scales below (checked at the end of every run) |
| row scales of `o` and `down`, input scales of `o`, row scales of `up` (carrying the column scales of `down`) | as coded (`--steps 0`) | one Gauss-Newton step a block |
| bits | the account of the arm | the same: each of those scales is a 16-bit line of the account (`row_scales`, and `scales` for the input of `o`) |
| recon/ files | 28 | blocks visited are new files; the others are symbolic links to the arm: do not delete the arm first |

Null test, CPU: `readjust.py --null` writes the 28 recon files of S3ROB back byte for byte (`null.txt`, `cmp`).
Imported unmodified from the worktree: `sandbox.py`, `sink.py`, `global_tune.py` (`kl_grad`).
