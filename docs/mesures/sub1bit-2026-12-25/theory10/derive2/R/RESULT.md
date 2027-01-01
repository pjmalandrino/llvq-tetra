# RESULT of the preparation: gate and dry stages (2026-12-31). Stages old and new NOT run

## Gate on the real model (*measured*, `log/gate.log`, 91 s of lock, PASS, first attempt)
| check | gap | limit |
|---|---|---|
| E, E_up, E_rest of q15s (node 0), 4 pairs x 4 windows, against `P/one.npz` | 2.2e-5, 3.4e-5, 2.1e-5 of rms | 1e-3 |
| the same for q11s (node 3) | 8e-6, 3.6e-5, 1.0e-5 | 1e-3 |
| own + up + rest against E | 6e-6 | 1e-3 |
| gain network with every gain at 1 against the clean model | 0 (bit for bit) | 1e-5 |
| state with j and k off, by two codes | 0 (bit for bit) | .01 of \|a\| |

P went backward from the logits, this code goes forward to them. So the agreement checks the push of v, the two "off" states and the three pieces together, on 2 panels, one node and one batch each. Stage `old` repeats it everywhere and stops on a gap.
Beside, not a gate: DIRECT of n00 (group 1), node 1, 4 windows, pair form against the stencil of `P/real.npz`: -28.4, -10.8, -16.5, -4.3 against -29.0, -10.2, -17.0, -4.0 (1e-3 nat).
Peak memory 15.3 GB.

## Dry checks (`dry_rest.txt`, tiny random Qwen3, CPU, PASS)
- E, own, up, rest against `swap.py`'s backward pass on 3 quadruplets (one with k = 55, one with group 1): at most 6e-7 of rms.
- Planted coder that IS one gain a group: RG = R, bg = b, same KL, to 1e-6. One gain a type then misses R by .81 of rms.
- Mutants seen: j and k left on in the gain network (1.1 of rms), a crossed gated group pushed at gate 1 (.18).
- U, R, gamma against agent 2's `projection()`, surrogates against an explicit construction: 2e-16. Its counterexample gives gamma .497, U -.01, R +.01.
- Stages old and new run end to end. One altered E_rest in `one.npz` stops the run. An unsealed folder is refused, and `run_rest.sh old` refused without LINES.md.
- Reader (`read_rest_synth.txt`): 6 invented cases of 6 give the planted verdict, among them agent 2's counterexample in every pair (A1, A2, B1 killed) and small a in half of the pairs (void). One draw a case.

## Two facts that changed the draft (*computed* on `P/one.npz`, already read)
1. Of the 28 old pairs without q07s, 13 are beyond 2 window SE, and 12 of these are negative. The exceptions to "negative" are mostly noise.
2. With quadruplets and windows drawn together, a PERFECT predictor is separated from the constant in 3 % of cases on the plain count. So A1 is read on two brackets (SPEC 6). Even so, A1 holds 80 % of the time for a predictor wrong by .10 of rms, 28 % at .20, 3 % at .35. A2 and B1 have power up to .50.

## Cost (*estimated*, `cost_rest.py`)
Basis: 20.4 s (q15s) and 14.7 s (q11s) for one node and 4 windows (*measured*), scaled by the group runs of each quadruplet. Check: n00 predicted 23.8 s, measured 23.0 s with its set-up.
| stage | node-batches | GPU s |
|---|---|---|
| old | 128 | 2,150 |
| new | 384 | 6,300 |
Add about 25 s of loading a stage, and 30 % for a busy machine. `new` alone is enough for the lines; `old` checks the code on all old panels and gives the diagnosis. If only `new` runs, void condition 1 rests on the gate.

## What I saw of the data
- `P/one.npz`: E, own, up, rest of the 32 old pairs (known, point 370). The 55 scalars s of `maps-A.pt`.
- Gate: |a| / |b| of 8 old pairs, .024 to .118. DIRECT of n00 on 4 windows. No gamma, no overlap sign, no gain value was printed or saved, on any panel.
- No primary pair was computed. S4's output was not opened.

## Open risks
1. **A1 may be decided before it is read.** If U is negative and gamma positive in every pair, gamma U is the constant and A1 is killed by construction. That kills the forecast of the sign, not the overlap.
2. **a is small**: 2 to 12 % of b on 8 pairs. For gamma U to carry the size of R, |gamma| must be near 8, which the bound |gamma| <= |b| / |a| allows (8 to 40). It needs b and a strongly aligned.
3. **The gains were fitted on the clean stream.** s is -.02 to -.49. If the gain network is far from the real one in KL, RG can fail on size alone. The two KL, the slope and the cosine are printed for that.
4. B1's surrogates are weak nulls: they score near 0 by geometry. One gain a type and the constant are the useful comparisons, and they carry no verdict.
5. The small-a threshold (.01) is a convention. The two codes for the "off" state are bit-identical, so the gate gives no measure of rounding noise in a.
6. mu is one choice of metric. Tokens where mu is tiny can weigh a lot in <bg, bg>, since bg is not in mu. This touches the cosine of b and bg and the norms, not RG.
7. 72 pairs come from 18 quadruplets, and pairs of one quadruplet share groups. The 6 with group 1 share that group: their bracket is too narrow.
8. The step eta = .1 of J_E_k d_j is P's. It was not halved here.

Files: SPEC.md, LINES-DRAFT.md, rest.py, run_rest.sh, read_rest.py, dry_rest.py, power_a1.py, cost_rest.py, rest.pass (hash of the rest.py that passed), and the outputs dry_rest.txt, read_rest_synth.txt, power.txt, power_a1.txt, cost_rest.txt, log/gate.log, gpu_seconds.txt.
