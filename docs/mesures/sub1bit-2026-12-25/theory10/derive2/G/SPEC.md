# A gain on the original block's response: does it turn the fixed-source network into the real one? (prepared 2026-12-31). NOT sealed, stages fit and run NOT launched

Labels: *measured* on the real model, *computed* on a toy or from arrays, *estimated* never run.

## 1. Object
As `../F/SPEC.md`, section 1: Qwen3-0.6B-Base, .5 b/w container `../N/w/q_n0.5`, 55 coded groups (1 to 55; even = attention, odd = MLP), group 0 never coded, first position restored after every group, 16 WikiText-2 TRAIN windows of `../N/lot.json`, 256 scored positions a window. Loss = mean KL(original || network), nat.

h*_k: clean stream at the input of group k. F_k: original group. Q_k: coded group. E_k = Q_k - F_k. h: the network's OWN stream.
- dF_k = F_k(h_k) - F_k(h*_k).
- dE_k = E_k(h_k) - E_k(h*_k).

## 2. Networks
All of them: h_{k+1} = P0[ h_k + F_k(h_k) + E_k(h*_k) + C_k ].

| network | C_k | fitted numbers |
|---|---|---|
| REAL | dE_k | 0 |
| FS | 0 | 0 |
| G_one | a dF_k | 1 |
| G_kind | a_att dF_k or a_mlp dF_k | 2 |
| **G_scalar** | a_k dF_k | 54 |
| G_chan | diag(a_k) dF_k | 54 x 1,024 |
| **LIN** | J_{E_k}(h*_k) (h_k - h*_k) | 0 |
| G_scalar_shuf | a_{s(k)} dF_k, s a permutation inside each kind | the 54 of G_scalar |

- **54, not 55.** Group 1 always reads the clean stream, because group 0 is never coded. There dE = dF = 0 in every network, so its gain has no effect and no value. It is set to 0 and left out of the fit, of the means and of the permutation.
- dF_k and h_k - h*_k are taken on the network's own stream, never on REAL's.
- J_{E_k} = J_{Q_k} - J_{F_k}, analytic forward mode of `../L/jets.py` (`qwen_fwd`), through the stream norm, q and k norms, softmax and SiLU. No step. LIN is linear in h - h* in the ERROR only: F_k stays live at all orders.
- Permutation: one draw, seed 20261231, 27 attentions among themselves, 27 MLPs (groups 3 to 55) among themselves.

## 3. The fit
- Along the REAL trajectory: h is the real coded network's stream. Least squares, no intercept: a_k = <dE_k, dF_k> / <dF_k, dF_k>, summed over windows, positions 1 to 1,023 and channels. A channel at a time for G_chan. Pooled over a kind for G_kind and over all groups for G_one (so large groups weigh more).
- **Windows**: `fit_lot.json`, 8 train chunks, first 1,024 tokens. Rule (`draw_fit.py`): the end of the default_rng(11) order, outside its first 240, the default_rng(0) sets, every train list of every `lots.json` and `lot.json` (this contains all of `excluded_from` of `../N/lot.json`, and `../P/lot.json`), and the lot. The first 8 that remain. Nothing was computed on them.
- `fit.npz`: the gains, the permutation, R2 and cos(dE, dF) a group, and the sums they come from, a window.
- R2 = 1 - |dE - a dF|^2 / |dE|^2, not centred. `run` computes the same with the fitted gains on the lot (out of sample). It decides nothing.
- The lot is not used to fit. No validation or test text is read by any stage.

## 4. Identities
1. All gains 0 is FS. C_k = exact dE_k is REAL. Checked on every window.
2. REAL and FS are those of `../F/fixed.npz`, window by window. `run` stops and writes nothing if one is 1e-5 nat off.
3. If Q_k = (1 + a_k) F_k + constant, then dE_k = a_k dF_k and G_scalar IS REAL, for any F_k. LIN is REAL only if E_k is affine along the damage. A pure gain on a bending F_k makes G_scalar exact and LIN wrong (toy B).
4. D_REAL = KL(REAL || REAL) = 0.

## 5. What `run` stores
`gain.npz`, a network, a window, a position: KL(original || X), top-1 agreement with the original, cross-entropy, KL(REAL || X), top-1 agreement with REAL. Also four check columns, the sums a group on the lot, R2, cosines, and the sha256 of `../F/fixed.npz` and `fit.npz`. The log prints no loss.

## 6. Stages and cost
| stage | content | seconds of lock |
|---|---|---|
| gate | one train window (that of `../F/`, outside the lot and the 8 fit windows): identities only | 30, *measured* |
| fit | 8 fit windows, REAL only | about 35, *estimated* |
| run | 16 lot windows, 8 networks and 2 checks | about 100, *estimated* (4.8 s a window, 20 s of loading) |

## 7. Checks
1. *Toy, float64* (`toy_check.py`): five planted cases, two where G_scalar must be REAL, two where LIN must be, three where G_scalar must fail, one where all must fail.
2. *Tiny random Qwen3* (`dry_cpu.py`): gate, fit, run, reader, end to end. A coded tangent 1 % too large fails the gate; a moved `fixed.npz` stops the run.
3. *Gate, real weights*: REAL and FS against `../F/fixed.py`; the identities of section 4; LIN against float64 central differences on the CPU for groups 21 and 36, with a step control; planted gains on the original weights, which the fit must return and G_scalar must turn into its REAL.
4. *Reader* (`read_gain.py synth`): ten planted cases and the ten edges of the thresholds.
