# What the CPU checks showed (2026-12-31). The GPU gate and the stage run were NOT launched. No loss and no hidden error of the family was read on Qwen

**State.** Code written and checked on the CPU. `gate.pass` does not exist: the main session runs the GPU gate, writes `LINES.md` and `SEAL.sha256`, then launches.

## 1. Checks
| check | object | result |
|---|---|---|
| zero maps: the loss is the same function of t for the six a | toy, float64, *computed* | relative spread 0 |
| linear maps: the damage against its closed recursion, 24 networks | same | 9.3e-15 relative |
| F_k(h) = -.05 h, then +.05 h: the response helps, then hurts, at every dose | same | right sign, R(t) / t constant |
| REAL and FS against G and F; two other networks against `../G/gain.py` | real weights, CPU, the gate window, *measured* | 0 |
| a = -1 against h* + t x running sum, four doses, four places | same | 1.2e-7 relative at worst |
| t = 0: loss and hidden error, six a | same | 0 |
| the 24 networks run to the end | same | all finite |
| gate, run, reader end to end | tiny random Qwen3, CPU | all pass, identity 2.0e-7 |
| planted faults: dose 1 % too large; gain -.99 for -1; dose applied to the response too; places one block late | same | the gate refuses each |
| `fixed.npz` moved by .001 nat on one window | same | the run stops and writes nothing |
| reader | thirteen planted cases, eight edges | right verdict on each (`read_dose_synth.txt`) |
| no seal | launcher, `dose.py run`, reader | each refuses |

The CPU gate is in `cpu_gate.txt`. It unlocks nothing: `gate.pass` is written on the GPU only.

## 2. Choices and departures
1. **Last state** = before the final norm, as asked. The checks named "final state" in F and G are after it.
2. The a = -1 identity leaves the first position out. Its norm is large in this model and would hide a gap.
3. REAL is stored with its hidden errors at the four places, as a reference.
4. The gate does not fail on a network that is not finite. It records it in `gate.pass`.
5. Added to the reader: the crossing dose on R over the value at a = -1. R in nat grows about as t^2, which pulls an interpolated crossing toward the smaller dose (planted: .112 for a true .173).
6. Added files: `cpu_gate.txt`.

## 3. Cost
GPU used: none. Gate: about 40 s of card, *estimated*. Run: about 130 s, *estimated*; the same way of counting gave 210 for H, which took 250.

## 4. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/T
./run_t.sh gate; tail -25 log/gate.log
# edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md dose.py read_dose.py run_t.sh gate.pass $T/derive2/G/{gain.py,fit_lot.json} $T/derive2/F/{fixed.py,fixed.npz} $T/derive2/L/{level.py,jets.py,quad.py} $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_t.sh run > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_dose.py
```
Any edit of dose.py, gain.py, fit_lot.json, fixed.py, level.py, jets.py, quad.py, frozen.py or curv.py voids `gate.pass`. The launcher waits for the lock if another job holds it.

## 5. Open risks
1. **T3 is partly known**: on the same windows the loss already falls from a = 0 to about -.4 (points of G and H). The open part is a = -1 to -.5, and a = +.25.
2. T1 compares the two ends. A valley in the middle can leave R(1) near 0 while the response matters. T3 shows it at t = 1; at the smaller doses only the lowest a by dose does, without a verdict.
3. At t = .03 the loss is small. In float32 the identities hold to 1e-7 relative and t = 0 gives 0 exactly, but no check gives the rounding error of a loss of that size itself.
4. A few very large channels can set the hidden error.
5. The gaps of 0 against G and F are expected: the operations are the same in the same order. They check the wiring, not the formula. The a = -1 identity and the linear toy check the formula.

## 6. What I saw of the data
The numbers of F, G and H on the lot, from their readers' prints. On the gate window: gaps, times, finite flags only.
