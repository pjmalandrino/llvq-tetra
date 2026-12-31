# Swap 2 in four combinations: where the end-to-end map loses the DIRECT term (prepared 2026-12-31, NOT sealed, real stages NOT run)

Labels: *measured* = read on the real model (gate, noise quadruplets and E, RR of two old panels only); *dry* = a tiny random Qwen3 on CPU; *computed* = from arrays on disk; *estimated* = never run.

## 1. Question
With the operator A_k J_F_k put in place of J_E_k and everything else real, DIRECT is reproduced on the 7 old panels (R1 .92, point 370, *measured*). The end-to-end map does not reproduce it on 18 new quadruplets (R1 .39, point 372, *measured*). This experiment walks from the first object to the second and says at which step the score falls.

## 2. Common part
Model, gates, nodes, scored positions and context are those of `P/swap.py`: output gate, .5 b/w container, 2 x 2 Gauss nodes, position 0 reset, 256 positions a window, 3 groups restored and 48 coded.
For a bare pair (j upstream, k downstream, on different axes) at a node:
- e_j: the source, the coded error of group j. d: the source carried from the output of j to the input of k (upstream tangent, central difference, eta .1 on the source).
- r_k: the cotangent of <q - p, z> / 256 at the output of k (downstream adjoint, one backward pass). Position 0 is dropped.
- J_F_k, J_E_k: Jacobians of the original group and of its coded error, by the same central difference.

## 3. The versions
Every column except E has A_k J_F_k at the downstream group. A is `interact/maps-A.pt`, the map's own operator, not refitted.
| column | node state | source e_j | tangent transport | adjoint transport | q - p | downstream response |
|---|---|---|---|---|---|---|
| E, the target | real | real | real | real | real | J_E d |
| RR (= swap 1) | real | real | real | real | real | A J_F d |
| PR | real | real | **predicted** | real | real | A J_F d |
| RP | real | real | real | **predicted** | real | A J_F d |
| PP (= P's swap 2) | real | real | **predicted** | **predicted** | real | A J_F d |
| SS | real | **map** | predicted | predicted | real | A J_F d |
| MM (= the map) | **map** | **map** | predicted | predicted | **map** | A J_F d |

First letter = tangent, second = adjoint. **What "predicted" covers.** In a transport, each coded group on the way answers a stream h by E(h*) + [F(h) - F(h*)] A instead of E(h). Its Jacobian is J_F + g A J_F in place of J_F + g J_E. h* is the node's own stream. This covers the 48 context groups and the other gated groups on the way. Restored groups, the original part of each group and the final RMSNorm are untouched. It is the map's own rule (`frozen.py`, kind `map`): the derivative of e_clean + [F(h) - F(H)] A at h is J_F(h) A. Only the point where J_F is taken differs, and that is the state, moved at step MM.
- **Source of the map**: e_clean + [F_j(h_j) - F_j(H_j)] A_j, H the clean stream, e_clean the coded error there.
- **State of the map**: all coded groups answer with that rule from group 1 on. J_F, the final norm, q and the sources are then read on the map's stream.

The four combinations are at the same real state with the same local approximation, as agent 2 asked. SS and MM are added so that a score that survives PP can still be located: PP to SS is the source, SS to MM the node state together with q - p. State and q - p are not separated from each other.

## 4. What is exact and what is approximated
- Exact: the adjoints (backward passes), the signed sum over pairs, the bilinearity in (tangent, adjoint).
- Finite step: tangents at eta .1; MM at eta .025. On one window of the noise quadruplet q17s the map's tangent moved by .25 of rms E between eta .1 and its extrapolated value; the six other columns moved by at most .021 (*measured*, `log/eta.log`). MM was therefore given a quarter of the step before any panel to be read was run. The gate's limit was not changed.
- E is the pair form of DIRECT. P's `real.npz` holds the stencil form at h = .2. They differ by the step only (points 370 and 373).

## 5. Identities that must close
| identity | where | limit |
|---|---|---|
| E and RR equal `P/one.npz` pair by pair, node by node, window by window | gate on 2 panels, then **every node and batch of stage `old`, which stops on a gap** | 1e-3 of rms |
| E, RR and PP equal DIRECT, swap 1 and swap 2 of `P/log/swap-gate.log` (q17s) | gate | 1e-5 nat |
| backward and forward transports are one operator: <r at j, e_j> = <r at the final stream, carried e_j>, for the real, predicted and map transports | gate | .02 of rms |
| PP - PR - RP + RR = <r_P - r_R, A J_F (d_P - d_R)> | gate | 1e-3 of rms |
| MM equals the map's DIRECT: q17h (`cut24.py` REF) in the gate, the 24 new quadruplets (`P/map.npz`) in the reader | gate, reader | .15 of rms; R1 .95 |
| E equals `P/real.npz` on the 24 new quadruplets, up to the step | reader | R1 .95 |
| k = 55 has nothing downstream: RP = RR | dry | bit for bit |

## 6. True by construction, never a finding
- RP = RR for a pair with k = 55 (n01, n06, n19). PR = RR when no coded group lies between j and k.
- Deep pairs have a short adjoint, shallow ones a long tangent or adjoint. So D1 depends on where the drawn quadruplets sit, and is a statement about these panels' geometry, not about a unit of transport.
- MM reproduces the map. Its R1 on the 18 is already known (.39) and is not a result here.
- RR, PR, RP and PP share the node, the source and the windows. Their differences are paired.
- R1 against E mixes the operator's error at k (RR is about 30 % short, point 370) with the transports' errors. A transport that is too large can raise R1 by filling that gap. The reader therefore also prints R1 of each version against RR, where only the transports differ.
- "Better together than alone" is about two errors of opposite signs. The reader prints the cosine of PR - RR and RP - RR and how far the two add up to PP - RR.

## 7. Panels, windows, stages
| stage | panels | windows | use |
|---|---|---|---|
| gate | q17s, q17h (noise quadruplets); q15s, q11s: E and RR only | 4 FIT; the first 4 of `N/lot.json` | identities |
| old | q13s q15s q08s q14s q03s q11s q12s | 16, `N/lot.json` | diagnosis; panels seen many times |
| new | the 24 of `P/quads.json` | 16, `P/lot.json` | confirmation: the 18 without group 1 decide, the 6 with group 1 (block 0) apart |
| step | q13s q14s n00 n08 n16 n20, fixed here before any measure | the first 8 of each lot | eta .05 (MM .0125) against .1 (.025) |

All windows are WikiText-2 train, first 1,024 tokens, hashes checked. q07s is not run. The old panels were selected on |C|. The new ones were not.

## 8. Reader (`read_s4.py`)
Panel value = signed sum over 4 pairs, mean over 4 nodes and the windows. R1 with no fitted scale, slope of real on version, equal signs. 4,000 draws of panels and windows together, 2.5 and 97.5 %, differences paired inside a draw. Beside, without a verdict: bare pairs, norm ratio and cosine of the two tangents and of the two adjoints, the step.

## 9. Launch, after the seal
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S4
cp LINES-DRAFT.md LINES.md     # then edit and seal
P=/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P
shasum -a 256 LINES.md swap4.py read_s4.py run_s4.sh $P/one.npz $P/real.npz $P/map.npz > SEAL.sha256
nohup ./run_s4.sh old new step > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_s4.py all
```
`swap4.pass` holds the hash of `swap4.py` that passed the gate. Any change to that file needs the gate again (113 s of lock, *measured*). A stage resumes from its last batch of 4 windows. The container is read in place at `N/w/q_n0.5`: do not remove `N/w` before the end. P's own seal is checked too.
