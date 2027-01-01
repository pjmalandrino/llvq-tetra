# What the gate and the dry runs showed (2026-12-31). Stages fit and run were NOT launched. No loss of a gain model or of LIN was read on Qwen

**State.** Ready to seal. The gate passes on the Mac GPU with the real weights (12:21, `log/gate.log`, first try), and `gate.pass` matches the present code. `LINES-DRAFT.md` is a draft: the main session writes `LINES.md` and `SEAL.sha256`.

## 1. Checks
| check | object | result |
|---|---|---|
| REAL and FS against `../F/fixed.py`'s own functions | real weights, GPU, 1 train window, *measured* | loss 0, final state 0 |
| all gains 0 = FS (54 gains; 54 x 1,024 gains) | same | 0; 0 nat |
| C = exact dE = REAL | same | 2.0e-7 nat; state 8.2e-7 relative |
| LIN: J_E dh against float64 central differences on the CPU | same, groups 21 (MLP) and 36 (attention) | 2.1e-6 and 4.3e-6 relative; step control 4e-9 and 6e-9 |
| planted gains on the original weights: the fit, then G_scalar | same | gains within 5.5e-8; loss 2.0e-7 nat from its REAL |
| fit on the gate window: gains finite; the seven new or fixed networks run to the end | same | yes, all outputs finite |
| five planted toys | float64, *computed* | all as wanted (`toy_check.txt`) |
| tiny random Qwen3: gate, fit, run, reader | CPU, *computed* | all pass; a tangent 1 % too large is refused; a moved `fixed.npz` stops the run |
| reader | ten planted cases, ten edges | right verdict on each (`read_gain_synth.txt`) |
| launcher | no seal | refuses `fit` and `fit run` |

Gate window: that of `../F/` (first window of the FIT lot of `interact`), outside the lot and outside the 8 fit windows. The check of REAL and FS against `../F/fixed.npz` on the lot is the first act of each window of `run`.

## 2. Choices and departures
1. **54 gains, not 55.** Group 1 reads the clean stream in every network (group 0 is never coded): dE = dF = 0. Its gain is 0 by rule, and it is left out of the permutation.
2. **LIN is not REAL on every toy where G_scalar is.** If coded = (1 + a) F + noise with F nonlinear, J_E dh = a J_F dh, which is not a dF. Both are exact only when F is linear (toy A). Toy B plants the nonlinear case: G_scalar exact, LIN off.
3. LIN uses the analytic forward mode of `../L/jets.py`, which runs on MPS. No finite difference is in the network. The library's RMSNorm casts to float32 inside, so the float64 check puts its formula back in the CPU copies.
4. The 8 fit windows also avoid `../P/lot.json` and the first 240 chunks of the seed 11 order (calibrations, benches), as `../P/draw.py` does.
5. `run_f.sh` has no perl alarm. It was taken from `../R/run_rest.sh`.
6. `dry_cpu.py` and `draw_fit.py` were added to the list of files asked for.

## 3. Cost
GPU used: 30 s of lock, one gate run (*measured*). One window, *measured*: clean pass and sources .71 s, REAL with the sums of the fit .63, a gain network .20, LIN 1.38.
Fit: about 35 s, *estimated*. Run: about 100 s, *estimated*. MPS memory 7.8 GB on one window, *measured*.

## 4. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/G
# edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md gain.py read_gain.py run_g.sh fit_lot.json gate.pass $T/derive2/F/{fixed.py,fixed.npz} $T/derive2/L/{level.py,jets.py,quad.py,solo.npz} $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_g.sh fit run > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_gain.py
```
Any edit of gain.py, fit_lot.json, fixed.py, level.py, jets.py, quad.py, frozen.py or curv.py voids `gate.pass`. The lock is released between fit and run, so another job may take the card there.

## 5. Open risks
1. **LIN may blow up.** Its correction grows with the stream's own drift. It was finite on the gate window. If one value of the lot is not finite, V0 fails and, by the rule asked for, nothing at all is read, G_scalar included. The log of `run` prints "finite" a window, without a loss.
2. The least-squares gains weigh channels and positions by their size. A few very large channels can set a_k while the rest of the stream does something else. The G_chan row and R2 show part of this.
3. On toy D, R2 is near .5 a group and G_scalar still ends almost as far from REAL as FS (.29 against .37 relative). A good R2 is not a good network.
4. The gains come from REAL's trajectory. G_scalar runs on its own stream, where the same gains may not fit.
5. The permutation is one draw. If the a_k are close to one another, S cannot separate, whatever the truth.
6. phi has a random denominator, but L_FS - L_REAL is far from 0 on the lot (4.34 at the low end), so the ratio is safe.

## 6. What I saw of the data
Point 387's numbers, given in the task. On the gate window: gaps, times and finite flags only. The losses of REAL and FS there were computed for the gaps, not printed. The gains, R2 and cosines of Qwen: none printed or saved.
