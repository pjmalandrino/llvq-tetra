# RESULT of the preparation: gate and dry stages (2026-12-31). Stages old, new and step NOT run

## Gate on the real model (*measured*, `log/gate.log`, 113 s of lock, PASS)
| check | gap | limit |
|---|---|---|
| E, RR, PP on q17s against P's log | 4.5e-7 nat | 1e-5 |
| E and RR of q15s (node 0) and q11s (node 3), 4 pairs x 4 windows, against `P/one.npz` | 0 (bit for bit) | 1e-3 of rms |
| halving the step, worst of 7 columns, a window | .019 of rms E | .10 |
| backward against forward transport: real, predicted, map | 1.6e-3, 8e-5, 5.8e-3 | .02 |
| bilinear identity of the four versions | 2e-7 | 1e-3 |
| MM on q17h against the map's DIRECT of `frozen.py` (h = .2) | .030 of rms | .15 |

RR was compared on 2 panels, one node and one batch each. The full comparison, window by window on the 7 panels, runs inside stage `old` and stops it on a gap.

**The first gate FAILED** (109 s of lock, `log/gate-first-failed.log`): halving the step moved one column by .14 of rms E, limit .10. A scan of the step on q17s (57 s, `log/eta.log`) put it on MM alone, on one window, for the pairs whose source is group 9: .25 at eta .1, .11 at .05, .03 at .025. The six other columns moved by at most .021 at eta .1. MM is now read at eta .025. No limit was moved and no panel to be read had been run.

GPU used: 109 + 57 + 113 = 279 s of lock, model loading included.

One thing was seen on a real object: all 7 columns on one node and 4 FIT windows of the noise quadruplet q17s. Swap 1 is poor there. The draft lines say so. No PR, RP, PP, SS or MM of a panel to be read was computed.

## Dry checks (*dry*, `dry4.txt`, PASS)
- Planted errors of the form (I + M) W, where A is exact: the seven columns agree to 1e-5 of rms (MM 5e-4).
- One group spoiled: only the right columns move. Between j and k: PR, PP, SS, MM. After both k: RP, PP, SS, MM. At a downstream group: all six, and the four versions stay equal to 7e-6. The first source: SS, MM. Before all four: MM. My first version of the source case spoiled group 12, which the tangent of source 10 crosses: PR moved too, rightly. The expectation was wrong, not the code. The case now spoils group 10.
- k = 55: RP = RR bit for bit. MM against the map's forward stencil: 1.6e-3.
- Stages `old`, `new`, `step` run end to end. One number altered by 5 % in `one.npz` stops the run. Unsealed or changed files are refused, a sealed copy is accepted. The launcher refuses `old` without LINES.md.
- Reader (`read_s4_synth.txt`): 6 invented cases of 6 give the planted verdict (tangent loses, adjoint loses, both compensate, only the state loses, both lose alike, and a wrong map with a moving step, declared void). One draw a case.

## Power (*computed* on invented transport errors, `power.txt`)
Real DIRECT sizes and window noise of the 18 panels from `P/real.npz`; 60 repeats, 400 draws a bracket.
| transport error, rms over rms E: tangent, adjoint | D1 separated, right side | wrong side | D3 separated |
|---|---|---|---|
| .8, .1 | 1.00 | 0 | 0 |
| .8, .4 | .80 | 0 | 0 |
| .6, .3 | .60 | 0 | 0 |
| .4, .1 | .80 | 0 | 0 |
| .5, .5 | .05 | .02 | 0 |
| .6, .6, opposite signs | .13 | .02 | .98 |
| .8, .4, opposite signs | .90 | 0 | .03 |

So a factor of 2 between the two errors is seen 6 to 8 times out of 10. Compensation is seen only when the two errors have like sizes. D3 "killed" does not exclude a partial compensation: read the cosine.

## Cost (*estimated*, `cost.py`, `cost.txt`)
Basis: 11.3 s for one node and 4 windows with 7 columns on q17s (*measured*, mean of two), scaled by the group evaluations each quadruplet needs. The same rate underestimates the two-column calls (3.7 against 5.8 s, 2.9 against 4.0 s; the first includes a clean pass), so the upper figure adds 30 %.
| stage | GPU s |
|---|---|
| old | 1,400 to 1,800 |
| new | 4,500 to 5,900 |
| step | 570 to 750 |
| all | 6,500 to 8,500, plus about 40 s of loading a stage |

Peak memory 10.3 GB (*measured* in the gate). SS and MM are part of this cost; their share was not timed. If the lock is short, run `old` then `new`: `step` can follow, and the reader accepts its absence, but then the third void condition is not checked.

## Open risks
1. **B0 may fail.** The operator in place was never tested outside the 7 old panels. If RR is poor on the new ones, D1 to D4 have no base. q17s is a warning, on one node and 4 windows.
2. **R1 has no floor.** A predicted transport that is too large loses a lot. D1 may then speak about size, not direction. Slopes, and cosine and norm ratio of the vectors, are printed for that reason.
3. **Node state and q - p move together** in SS to MM. If D4 holds by that part, one more run is needed to split them.
4. Seven old panels: their direction can contradict the 18 by chance. The 6 panels with group 1 share that group: their bracket is too narrow.
5. The step at blocks 0 to 3 (point 373) was not tested on a real panel. Stage `step` covers q13s (group 5), n00 (1) and n08 (4). It halves eta once.
6. The new panels are compared with `real.npz` and `map.npz` only in the reader, after the run: this code has not been checked on a new panel.
7. The order SS then MM is one path. Another order would share the loss differently.

Files: SPEC.md, LINES-DRAFT.md, swap4.py, run_s4.sh, read_s4.py, dry4.py, cost.py, swap4.pass (hash of the swap4.py that passed), dry4.txt, read_s4_synth.txt, power.txt, cost.txt, log/, gpu_seconds.txt.
