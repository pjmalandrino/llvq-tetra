# What the dry runs showed (2026-12-31). No stage was launched on real weights, the GPU was not used

**State.** Code ready for `build` and `gate`, both run by the main session. `LINES.md` and `SEAL.sha256` do not exist.

## 1. What was read
- The container's structure, in the builder's code and log (SPEC section 1). On the real files: names, shapes, and which rows are not zero. 28 MLPs of 28 keep exactly 696 neurons, the same in gate, up and down.
- No loss, no gain and no rank was computed on real weights. The ranks come from the code and the log; the gate checks them.

## 2. Checks
*Computed*, tiny random Qwen3 (28 blocks, 96 channels), CPU. The toy container is coded by the REAL builder and the real `matquant`; `dry_cpu.txt`.

| check | result |
|---|---|
| `build_float.py` on the toy: kept neurons; block 1 coded again | same neurons; 0 relative gap |
| CUT's four truncations against P P^T W by a direct SVD | worst 8e-8 relative |
| other calibration text | `build` fails, as wanted |
| gate: R = Q against REAL_c, R = F against FS_c | worst 1.8e-7 nat; 0 |
| gate: sums along REAL_c against `../G/gain.py` | 2.2e-9 relative |
| gate: a group forgotten; a kept neuron moved by 1 % | both caught |
| planted, coded = CUT | CUT = REAL_c in the five sets, worst window 1.8e-7 nat; RECON = FS_c; c = 0; share 1 |
| planted, cut = original | RECON = REAL_c, CUT = FS_c, 0 nat |
| planted, coded = 1.3 CUT | c = .3 to 5e-8; CUT_g = REAL_c to 9.4e-7 nat; CUT is not |
| coded = the builder's, not the cut | CUT is not REAL_c, worst set 2.2 nat |
| `../H/derived.npz` moved by .001 nat | `run` stops, writes nothing |
| reader | 13 planted cases, 11 edges, the split by hand: all right |
| launcher | refuses `gate` without `build.json`, `fit run` without a seal |

The toy's losses say nothing about the real model: random weights, random tokens.

## 3. Choices and departures
1. **`structure.py`, not `struct.py`**: the asked name hides Python's own module.
2. **A stage `build` before the gate**, about 250 s of lock, *estimated*. It holds REFIT, which the brief placed in `fit`. The gate needs the weights of the 28 blocks.
3. **CUT for the attention is the truncated SVD in the coder's own metric**, not in the plain Frobenius norm. It uses the builder's calibration second moments.
4. REFIT is solved given uncoded matrices; the coder solved `down` and `o` given coded ones.
5. The gate reads a second FIT window for the NAT direction, as in H.
6. The sums along the trajectories are stored as 4 x 4 inner products. The asked sums are exact combinations of them.
7. FS_c's stream sizes are read on the pass R = F, which is FS_c up to rounding.
8. The stream table averages over all groups of a quarter of depth, coded or not.

## 4. Commands
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S
nohup ./run_s.sh build gate > gate.out 2>&1 &
# read log/build.log and log/gate.log, edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md structure.py build_float.py build.json read_struct.py run_s.sh gate.pass $T/derive2/H/{derived.npz,fit.npz,derived.py} $T/derive2/G/{gain.py,fit_lot.json} $T/derive2/F/fixed.py $T/derive2/L/{level.py,jets.py,quad.py} $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_s.sh fit run > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_struct.py
```
Any edit of `structure.py`, `build_float.py`, `build.json` or an imported file voids `gate.pass`. `w/parts/` is covered by the hashes inside `build.json`.

## 5. Open risks
1. `build` must give back the container: the same 696 neurons in 28 blocks, and block 1 coded again within 5 %. If it does not, REFIT and the attention part of CUT are not those of this container, and it stops. CUT for the MLPs would survive: its indices are in the files.
2. The gate's rank test wants singular value r + 1 under 1 % of value r, on float32 products. Never tried on real weights.
3. The previous mask experiment makes the MLP half of S1 less than blind (LINES-DRAFT).
4. The disk has 19 GB free; `w/parts` takes about 1 GB.
5. `build` imports the builder from the worktree `sub1bit`. An edit of those files after `build` makes the later stages refuse.
