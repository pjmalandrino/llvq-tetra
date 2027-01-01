# Does the original network's response to damage help or hurt, by the size of the damage? (prepared 2026-12-31). NOT sealed, stage run NOT launched

Labels: *measured* on the real model, *computed* on a toy or from arrays, *estimated* never run.

## 1. Object
As `../G/SPEC.md`, section 1: Qwen3-0.6B-Base, .5 b/w container `../N/w/q_n0.5`, 55 coded groups (1 to 55; even = attention, odd = MLP), group 0 never coded, first position restored after every group, 16 WikiText-2 TRAIN windows of `../N/lot.json`, 1,024 tokens, 256 scored positions a window. Loss = mean KL(original || network), nat.

h*_k: clean stream at the input of group k. F_k: original group. Q_k: coded group. E_k = Q_k - F_k. h: the network's own stream.

## 2. The family
On the ORIGINAL network, P0 being the reset of the first position:

h_{k+1} = P0[ h_k + F_k(h_k) + t E_k(h*_k) + a (F_k(h_k) - F_k(h*_k)) ]

- t, dose of the clean-stream errors: .03, .1, .3, 1.
- a, common gain on the original response: -1, -.75, -.5, -.25, 0, +.25.
- 24 networks, and REAL (every group coded, full size) as a reference.
- With x = h - h*: x_{k+1} = x_k + (1 + a) [F_k(h*_k + x_k) - F_k(h*_k)] + t E_k(h*_k). So 1 + a is the share of the original response that is kept.
- R(t) = value at a = 0 minus value at a = -1. R above 0: the full response hurts. R under 0: it helps.
- Group 1 reads the clean stream in every network: its response term is 0.

## 3. Where the states are read
- **Last state**: the stream after group 55, first position restored, BEFORE the final norm and the head. It is the tensor F and G hand to `net.head`. Their own checks named "final state" are taken one step later, after the final norm.
- **Three depths**: the stream after blocks 6, 13 and 20, blocks counted from 0 as in F and H. These are the inputs of groups 14, 28 and 42.
- **Relative hidden error**: |h - h*| / |h*| over the 1,024 channels, a value a position, at the 1,023 positions after the first.
- **Loss, top-1, cross-entropy**: at the 256 scored positions, by `fixed.metrics`.

## 4. Identities
1. t = 1, a = 0 is FS. FS and REAL are those of `../F/fixed.npz`, window by window. `run` stops and writes nothing at 1e-5 nat.
2. a = -1: h = h* + t x (running sum of P0 E_k(h*_k)), exactly. `run` compares the last state to that sum, formed in float64 on the CPU, first position left out. The gap is stored a dose and a window; the reader refuses at 1e-5.
3. t = 0: h = h* and loss 0 for every a.
4. From 2: at a = -1 the relative hidden error is proportional to t, at every depth.
5. Zero maps F_k: the loss is the same function of t for every a. Linear F_k: the damage has a closed recursion and is proportional to t, so R changes sign with t only through a bend of the F_k. The loss has one more bend, the final norm and softmax.

## 5. What `run` stores
`dose.npz`, a window and a network: KL, top-1 and cross-entropy at 256 positions; relative hidden error at 4 places x 1,023 positions; the check columns; the sha256 of `../F/fixed.npz`, of `../N/lot.json` and of the code. A network that is not finite is stored as it is and does not stop the run. The log prints no loss and no hidden error, but it counts the networks that are not finite.

## 6. Stages and cost
| stage | content | seconds of card |
|---|---|---|
| gate | the gate window of `../G/`, outside the lot: identities, finite or not | about 40, *estimated*, killed at 280 |
| run | 16 lot windows, 25 networks | about 130, *estimated* (.2 s a network, *measured* in G; 6.5 s a window; 20 s of loading) |

## 7. Checks
1. *Toys and a tiny random Qwen3* (`dry_cpu.py`).
2. *Gate on the real weights*. The forward of the family is written in `dose.py` and compared with those of `../G/gain.py` and `../F/fixed.py`.
3. *Reader* (`read_dose.py synth`): thirteen planted cases and eight edges.
