# Does the original network amplify an injected error because of its shape? (prepared 2026-12-31). NOT sealed, stage run NOT launched

Labels: *measured* on the real model, *computed* on a toy or from arrays, *estimated* never run.

## 1. Object
As `../T/SPEC.md`: Qwen3-0.6B-Base, .5 b/w container `../N/w/q_n0.5`, 55 coded groups (1 to 55; even = attention, odd = MLP), group 0 never coded, first position restored after every group, 16 WikiText-2 TRAIN windows of `../N/lot.json`, 1,024 tokens, 256 scored positions a window. Loss = mean KL(original || network), nat.

h*_k: clean stream at the input of group k. F_k: original group. E_k(h*_k): error of the coded group on the clean stream.

## 2. The networks
On the ORIGINAL network, P0 being the reset of the first position:

h_{k+1} = P0[ h_k + F_k(h_k) + t s_k + a (F_k(h_k) - F_k(h*_k)) ]

At every group and position but the first, |s_k| = |E_k(h*_k)|. Only the direction changes.

| source | direction of s_k | what it stands for |
|---|---|---|
| COD | E_k(h*_k), untouched | the network of `../T/` |
| ISO | a Gaussian draw a window, group and position; generator seed 20261231 + 1000 w + k, as in `../H/` | noise with no shape |
| PERM | the coder's error of the same group and position on the next lot window (cyclic) | a real coding error, from another text |
| NAT | clean stream of the next window at the input of group k, minus h*_k | the text's own variation |
| OUT | -F_k(h*_k) | a pure shrinkage of the group's output |

- Doses t: .03, .3, 1. Gains a: -1 (no response), 0 (whole response). 30 networks a window.
- A = L(a = 0) / L(a = -1). A_h: the same ratio on the relative hidden error at the last state. R = L(a = 0) - L(a = -1). A above 1: the response of the network makes this damage worse.
- If the partner window has the same prefix up to a position, PERM or NAT has no direction there (norm under 1e-4 of its reference). The ISO draw is used and the position is counted.

## 3. What is read
- Loss, top-1, cross-entropy, relative hidden error after blocks 6, 13, 20 and at the last state (before the final norm): as in T.
- At a = 0, groups 2 to 55, with d = h_k - h*_k and r = F_k(h_k) - F_k(h*_k): cos(d, r) and |d + r| / |d|, median over positions, a window. Group 1 reads the clean stream (d = 0) and is left out. The new source t s_k is not in this ratio.
- Of each source: cosines with h*_k, with F_k(h*_k) and with E_k(h*_k), median over positions.
- Coherence: |sum of the 55 sources| / sqrt(sum of their squared norms). 1 = no relation between groups. It says how large the damage is at a = -1 for the same injected energy.

## 4. Identities
1. COD at (t, a) is the network of `../T/dose.npz`. `run` checks the six before any new network of the window, and stops and writes nothing at 1e-5 nat.
2. a = -1: h = h* + t x running sum of P0 s_k, for every source, at the four places (1e-5 relative, sum in float64, first position left out).
3. |s_k| = |E_k(h*_k)| at every group and position but the first (1e-5 relative, float64).

## 5. What `run` stores
`shape.npz`: all of section 3 a window; the check columns; the counts of replaced positions; the sha256 of `../T/dose.npz`, `../N/lot.json` and the code. A network that is not finite is stored as it is. The log prints gaps and counts, no loss, hidden error or cosine.

## 6. Stages and cost
| stage | content | seconds of card |
|---|---|---|
| gate | the gate window of `../G/`, partner = the next window of the same lot (the pair of `../H/`), both outside the lot | about 40, *estimated*, killed at 280 |
| run | 16 lot windows, 30 networks | about 160, *estimated* (.19 s a network, *measured* in T's gate; sources, cosines and float64 sums counted at 3 s a window; 20 s of loading) |
