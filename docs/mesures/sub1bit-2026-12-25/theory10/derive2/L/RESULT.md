# What the gate and the dry runs showed (2026-12-31). No real stage was run. No signed term was read on Qwen

**State.** The code is ready to seal. The gate passes on the REAL weights on CPU, not yet on the Mac GPU: my allowance ran out (294 s of 300). So `gate.pass` does not exist, and the first launch must be `run_l.sh gate`.

## 1. What was checked
| check | object | result |
|---|---|---|
| agent 2's two branches, b = .03 and .07 | exact, float64 | the table of the plan to 4e-7 (its rounding); I_D -.004089, level .115533, solo sum .120227 (*computed*) |
| agent 2's `Game`, 3 coders: G, D, K, D a site | float64 | 1e-16 against `Game.split` |
| random Qwen3, 28 layers, 55 gates | float64 | 20 checks pass: stencils of L, K_head and K_norm apart, variant T, projector, factor 2, solo paths, closure 5e-11 at 48 nodes |
| **G + D + K against the second difference of L, REAL weights** | CPU, float64, 1 FIT window | t = .3: 4e-5 to 1e-9 as the step goes from .01 to .0006. t = .7: .59 to 3e-4, last step at fourth order (*measured*, `f64.txt`) |
| full gate, REAL weights | CPU, float32, same window | PASS (`gate_cpu.txt`): K = FIXED and D = DIRECT of `frozen.py` to .004 and .009 of \|gap\|; K_norm .010; K_head 2e-4 |
| level closure, REAL weights | CPU, 1 FIT window | .025 of \|gap\| at 81 points, .036 at 65 (`replay.txt`) |
| solo closure, REAL weights | CPU, 10 groups | 2e-6 to 6e-4 nat (`rays_cpu.txt`) |
| all stages, resume, reader | random Qwen3, CPU | `dry_cpu.txt` |
| reader | 8 planted cases | right verdict on each; "factor 2 forgotten" and "level 3 % off" are refused by C0 (`read_level_synth.txt`) |
| launcher | fake lock | refuses without LINES.md, SEAL.sha256, gate.pass; waits; stops on a stale lock and leaves it |

## 2. What went wrong on the way, and what it taught
1. **First GPU gate: FAIL.** 12 Gauss nodes missed the closure by .96 of |gap|. The derivatives were right. L is rough along the diagonal: near t = .47 one scored position of 256 holds 67 % of G. The rule is now adaptive (SPEC.md, section 5).
2. **Second GPU gate: cut by my own time cap** before its table was printed. No verdict.
3. **Lab stencil at t = .7, step .02: K off by 14 |gap|** (`gate_cpu_t0.7.txt`). It is the stencil: the float64 run needs a step of .001 there. The gate now reads t = .3. The K against D split at a rough t is therefore checked on the toy only; their sum is checked at t = .7 on the real weights.

**A point to look at beyond this experiment (not tested).** The panels of points 368 to 372 use a stencil step of .2 with four gates moving. Their closures were good. A diagonal with 55 gates is another regime, and this says nothing against them. But a stencil at a fixed step must not be carried over to paths where many gates move.

## 3. Cost
GPU used by this preparation: 81 + 119 + 94 = 294 s (*measured*).

| stage | GPU s, *estimated* | basis |
|---|---:|---|
| gate | 110 | the capped run had done 3/4 of it in 72 s |
| solo | 220 | 12 s a window, *measured* on the GPU with one extra check inside |
| diag | 2,900 | 16 windows x 80 points x 2.2 s |
| step | 750 | 4 x 80 new points |
| **needed for C0, D1 to D3** | **about 4,000 (67 min)** | |
| axes (optional) | 3,200 | about 200 s a window: 5 to 17 points a group, 1.0 s a point from group 1, .5 from 28, .1 from 50 |
| axlite (instead of axes) | 1,950 | .6 of axes, ratio *measured* on CPU |
| axstep | 350 | 8 groups, 4 windows |

- **The 2.2 s a point is the weak link.** The channel pass takes 3.7 s on the GPU (*measured*). The fast pass was timed on CPU only (9.3 s against 17 s). If the gain does not carry over, diag, step and axes cost 1.7 times more. The gate prints the real times at its end: redo the table from them.
- Loading adds about 25 s a stage. Memory: 17.5 GB with the old pass at 4 windows; the fast pass at 1 window is not measured, about 10 GB *estimated*.
- axes is over the 40 minutes, so it is a separate optional stage. axlite is under it but gives up H3 and the independent solo closure.

## 4. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/L
./run_l.sh gate                       # read log/gate.log: PASS, and the times
# edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md jets.py quad.py level.py read_level.py run_l.sh $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_l.sh solo diag step > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_level.py
# optional: ./run_l.sh axes axstep     or     ./run_l.sh axlite axstep
```
Any edit of jets.py, quad.py or level.py voids `gate.pass`.

## 5. Open risks
1. **Closure.** One window closes to .025 of |gap|; a window with several narrow peaks may not. C0 bears on the mean of 16 and on the rms. If C0 fails for quadrature, raise NMAX and write it as a departure: the code is not in question.
2. **The gap may be small on some windows.** Shares are ratios of means, never means of ratios.
3. G and K hold large local amounts of opposite sign where a token flips. A mean over 16 x 256 positions can rest on a few of them. `diag.npz` keeps window means only, not positions.
4. The shares depend on the path (SPEC.md, section 3). D2 on the diagonal is not D2 on another path.
5. K_qk, K_att, K_act are not checked one by one on the real weights, only their sum.
6. `rough2.npz` holds the terms of one FIT window. I printed none of them. Do not open it before the seal.
7. The Python environment is in a scratch folder. `run_l.sh` falls back on `venv/bin/python` if it is gone; that path was not run here.
