# What the gate and the dry runs showed (2026-12-31). The real stage was NOT run. No loss of a fixed-source variant was read on Qwen

**State.** Ready to seal. The gate passes on the Mac GPU with the real weights (10:38, `log/gate.log`), and `gate.pass` matches the present code. `LINES-DRAFT.md` is a draft: the main session writes `LINES.md` and `SEAL.sha256`.

## 1. Checks
| check | object | result |
|---|---|---|
| agent 2's two branches, b = .03 and .07 | float64, *computed* | fixed z - real z = +.05 to 4e-17: exactly the cross term is dropped |
| random nonlinear network, 8 groups, first position stored | float64, *computed* | FS against the definition by hand 4e-15; planted bug caught |
| tiny random Qwen3: gate, run, reader | CPU, *computed* | all pass; one source moved by 2 % is refused; a `solo.npz` moved by .01 nat stops the run |
| **one group alone, groups 1, 5, 21, 36, 55: FS = REAL** | real weights, GPU, 1 FIT window, *measured* | loss difference 0, state difference 0; 7e-9 nat against `level.py`'s solo route |
| **all 55 fixed against `frozen.py`, mode F, clean jumps** | same | final state difference 0; loss 6e-8 nat |
| REAL against `level.py` and `curv.stream` | same | 3e-8 nat; 8e-7 relative |
| group 1 fixed, 54 live = REAL; first position; nothing coded | same | 0; 0; 0 |
| reader | 7 planted cases | right verdict on each (`read_fixed_synth.txt`) |
| launcher | no seal; stale lock | refuses; stops and leaves the lock |

The gate window is the first window of the FIT lot (train); the code asserts that it is outside `N/lot.json`. REAL against `L/solo.npz` is NOT checked yet: it is the first act of the real stage, a window at a time.

## 2. The toy already says one thing about size
*Computed*, b = .03: L_REAL = .115533, L_FS = .127134, sum solo = .120227. The gap goes from -.0047 to +.0069. L_FS - L_REAL = +.0116, which is neither minus I_D of the diagonal (.0041) nor of the square (.0060).

## 3. Cost
GPU used: 28 s of lock (*measured*). Forward times, *measured*, one window: REAL .36 s, FS .17 s, partial variants .25 s, clean pass and sources .56 s.
**Real stage: about 80 s of lock, *estimated*** (about 20 s of loading, 3 to 4 s a window). Take 2 to 3 minutes as a margin.

## 4. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/F
# edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md fixed.py read_fixed.py run_f.sh $T/derive2/L/{level.py,jets.py,quad.py,solo.npz} $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_f.sh run > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_fixed.py
```
Any edit of fixed.py, level.py, jets.py, quad.py, frozen.py or curv.py voids `gate.pass`.

## 5. What I saw of the data
- `L/solo.npz`: the shapes, and column 0 of the solo losses, which is 0 by construction. The means and brackets of point 384 were read in FINDINGS.md.
- The gate window: differences between two routes and times. No loss.
- L_FS and the four partial variants: computed on the gate window inside the gate, not printed and not saved. Never computed on the lot.

## 6. Open risks
1. **F1 is expected to hold** from point 384. A held F1 is weak news as a sign; its size and F3 are the new content. F2 follows from F1 almost by itself.
2. FS may lose much more than REAL and push the stream far from the text's usual states. L_FS is still exact, but its size then depends on how the softmax saturates. Top-1 and cross-entropy are printed for that reason.
3. KL is heavy-tailed: one position held 67 % of a term on a FIT window (`../L/SPEC.md`, section 5). The reader prints the share of the 1 % extreme positions and the leave-one-window-out range.
4. The bracket excludes a true 0 in 8 % of Gaussian draws at 16 windows. If the difference spreads by .35 nat a window (*assumed*, near the spread of the real gap), a true difference of .2 nat is separated in 66 % of draws and one of .3 in 91 % (*computed*).
5. FS removes the change of the error only. The original groups' response stays.
6. The launcher has no time cap on the real stage. `FIXED_CAP=<seconds>` sets one.
