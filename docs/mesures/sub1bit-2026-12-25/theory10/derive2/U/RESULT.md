# What the CPU checks showed (2026-12-31). The GPU gate and the stage run were NOT launched. No loss, hidden error or cosine of a new network was read on Qwen

**State.** Code written and checked on the CPU. `gate.pass` does not exist: the main session runs the GPU gate, writes `LINES.md` and `SEAL.sha256`, then launches.

## 1. Checks
| check | object | result |
|---|---|---|
| norms of the five sources | toy, float64, *computed* | 4.4e-16 |
| blocks that multiply one subspace by .97 and another by 1.03, sources in the first | same | A under 1 at every dose; A_h .706, the closed form; every block has cosine -1 and growth .97 |
| the same, sources in the second | same | A above 1; A_h 1.803, the closed form; cosine +1 and growth 1.03 |
| COD against `../T/dose.py`, six networks | same | 0 |
| a = -1 against h* + t x running sum, five sources | same | 1.3e-15 |
| a position where the partner has the same prefix | toy and tiny model | counted, takes the ISO draw, norm kept |
| COD against `../T/dose.py`, six networks, loss at the worst position and stream | real weights, CPU, the gate window, *measured* | 0 |
| norms of the five sources | same | 2.4e-7 at worst |
| a = -1 identity, five sources, three doses, four places | same | 1.9e-7 at worst |
| the 30 networks run to the end | same | all finite |
| gate, run, reader end to end | tiny random Qwen3, CPU | all pass |
| planted faults: dose 1 % too large; gain -.99 for -1; ISO 1 % too long; OUT with the wrong sign; NAT from the next group; PERM from this window | same | the gate refuses each |
| `dose.npz` moved by .001 nat on one window | same | the run stops and writes nothing |
| reader | thirteen planted cases, seven edges | right verdict on each (`read_shape_synth.txt`) |
| no seal | launcher, `shape.py run`, reader | each refuses |

The CPU gate is in `cpu_gate.txt`. It unlocks nothing: `gate.pass` is written on the GPU only.

## 2. Choices and departures
1. COD is E_k itself, not rescaled, so that it is T's network to the bit. The other four are 0 at the first position, which the reset erases anyway.
2. The gate needs a second window for PERM and NAT: the next one of the same lot, the pair `../H/` used.
3. Added: cosine of each source with the coder's error; coherence of the 55 sources; V0 at the four places, not only the last.
4. ISO reuses the seed rule of H. For w = 0 to 7 the draws are those H used on its fit windows. No line of U rests on an independence between the two.
5. `gate.pass` is in the seal and is checked.

## 3. Cost
GPU used: none. Gate: about 40 s of card, *estimated*. Run: about 160 s, *estimated* (T: 101 s for 25 networks a window).

## 4. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/U
./run_u.sh gate; tail -45 log/gate.log
# edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md shape.py read_shape.py run_u.sh gate.pass $T/derive2/T/{dose.py,dose.npz} $T/derive2/G/{gain.py,fit_lot.json} $T/derive2/F/fixed.py $T/derive2/L/{level.py,jets.py,quad.py} $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_u.sh run > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_shape.py
```
Any edit of shape.py, dose.py, gain.py, fit_lot.json, fixed.py, level.py, jets.py, quad.py, frozen.py or curv.py voids `gate.pass`. The launcher waits for the lock if another job holds it.

## 5. Open risks
1. **U2, U2h and U3 have a known numerator** (T). They are lines on ISO alone, with thresholds near 3.7, 2.4 and 5.8.
2. Equal t is not equal damage. If ISO does much less damage than COD at a = -1, a lower A(ISO) can come in part from its size. The tables print L and H at a = -1 for each source, and A at three doses: compare at similar H too.
3. ISO is one draw a window and group. The 16 windows carry 16 independent draws, which is what the bracket sees.
4. The new code has not run on the card. The operations are those of T and H, but memory holds two windows and five sources at once (about 1.6 GB more than T, *estimated*).
5. The gaps of 0 against T check the wiring, not the formula. The two-subspace toy and the a = -1 identity check the formula.

## 6. What I saw of the data
The printed numbers of T and a part of H's, on the lot. On the gate window: gaps, times, finite flags. The losses printed in `dry_cpu.txt` are those of a random model on random tokens.
