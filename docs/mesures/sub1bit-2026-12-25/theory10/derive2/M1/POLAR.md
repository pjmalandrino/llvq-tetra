# The polarised form of UP, and rho on the toys (agent M1, 2026-12-30, 23:08)

Post hoc on saved toy arrays (`gain_tensor.npy`, `square.npy`), no new forward. Script `polar.py`, output `polar.txt`. Everything is pooled over tokens, metric M = R' G R. Written before any real-model file of tonight existed. *Toy* = measured on toys, *estimated* = a transfer, never run.

**Verdict.** The rewriting is exact for a scalar contraction. The guess is right for untrained nets, and half right for training: damping appears in the trained ORIGINAL net, but it is not steady over training and is hardly seen along the coders' own errors, except when attention is downstream. The risk to the sign is attention, not the MLPs.

## 1. Check of the algebra
**Confirmed** (identity): UP = -a g_j ( |Jx|^2 + <x, Jx> ) = -(a g_j / 2) ( |x + Jx|^2 - |x|^2 + |Jx|^2 ). For a > 0, UP < 0 iff rho = -<x, Jx> / |Jx|^2 < 1. UP > 0 iff Jx lies inside the ball of centre -x/2 and radius |x|/2. Two necessary conditions follow: |Jx| < |x|, and cos(x, -Jx) > |Jx| / |x|.

Precisions:
- The gate g_j (1/2 at the centre) was missing. It does not move the sign.
- x is the transported ERROR of j. J is the Jacobian of the ORIGINAL group k, taken at the coded node. M uses the transports after k only.
- k's own error is out of the first slot. Keeping it adds + g_j g_k |J_E x|^2, which I count in OWN.
- Norms and products are sums over tokens. The ball is in the pooled space, not token by token.
- It is the sign of UP, linearised. On coders the linearised sign agrees with the finite UP in 97 to 100 % of pairs (contracting kinds). It is not the sign of the whole pair, which also holds OWN and REST.

**Operator case, one correction.** The sign needs two numbers, not one: UP < 0 iff **FE + XE < 0**, with FE = <J_F x, J_E x>, XE = <x, J_E x>.
- a_eff = -FE / FF is the contraction on the relevant direction. It sets the square, and it replaces "76 to 92 % of the energy of A", which says nothing on that direction.
- rho_E = -XE / FE plays the role of rho, and only when FE < 0. If FE > 0 the rule reverses. It equals rho when J_E is a scalar times J_F.
- XX and XF describe the original group. They do not enter the sign for an operator. The three-energy form holds for the scalar case only.

## 2. rho on the toys
**Original net, x = transported output of block i** (280 pairs a row, 10 nets).

| | median rho | 10 to 90 % | above 1 | below 0 | cos(x, Jx), median | size of Jx over x, median |
|---|---|---|---|---|---|---|
| init | .00 | -.08 to .07 | 0 | .46 | -.003 | .60 |
| 100 steps | -.01 | -.25 to .28 | 0 | .53 | +.007 | .42 |
| trained | **+.14** | .03 to .96 | .08 | .05 | -.085 | .72 |

- **Init: yes**, near zero, hence 100 % negative. The cause of the zero MEAN is the sign symmetry of random weights, at any width. Width should only narrow the spread; I have one width.
- **Training: yes at the end, no trend at 100 steps.** The median does not move; only the spread grows, although the loss has fallen from about 4.4 to 3.4. Three points do not make a growth curve. I claim "present after training", not "grows with training".
- The effect is a small negative cosine. It becomes a large rho only where Jx is small.

**By kind, trained**: this is where it lives.

| up, down | median rho | above 1 | size of Jx over x | cosine |
|---|---|---|---|---|
| attention, attention | .86 | .25 | .16 | -.14 |
| MLP, attention | .65 | .12 | .13 | -.08 |
| attention, MLP | .07 | 0 | .91 | -.07 |
| MLP, MLP | .09 | 0 | .75 | -.06 |

**By distance, trained**: medians .10, .36, .11, .34, .14, .39, .14 for 1 to 7. The alternation is the kind of the pair (even distance = same kind). No trend with distance itself.

**On real coders in trained nets, x = transported error** (320 pairs a kind; sign, low rank, mask, projector):
- rho_E median .00 to .02, above 1 in 3 to 5 %, below 0 in 45 to 52 %. The damping of the original net does NOT show in the median here.
- Attention downstream: median .47 to .58, above 1 in 7 to 12 %. MLP downstream: -.04 to -.06, never above 1.
- a_eff is .35 to .38 in the median, 10 to 90 % range .30 to .43. The contraction on the relevant direction is uniform here. It is close to the error's energy share (.36), as expected for truncations: not a discovery.
- Noise: a_eff .00, rho_E without meaning.

## 3. Would strong damping weaken or flip the sign?
As algebra, yes: rho above 1 flips UP. The toy supports it only for attention downstream, where the flips are found; it gives no support for a general drift toward 1 with training. The variable to watch is |Jx| / |x|. The square protects the sign in proportion to it: when a group answers weakly, a cosine of -.1 is enough to flip. A deep network, with 56 groups that each move the stream a little, may sit in that regime for MLPs too, unlike the toy (.75 to .91). **This weakens my earlier confidence in the 26 of 32 line.**

**Number for the 32 pairs** (17 with an MLP downstream, 15 with attention). Straight transfer of the toy's rates (1.00 and .88) gives about 30 negative UP, *estimated*. I do not trust it beyond the ordering, because |Jx| / |x| of the real model is unknown to me. What I do predict:
- the failures concentrate on attention downstream;
- a failure has rho_E above 1 or FE at or above 0, by the algebra. That is an identity and not evidence, up to the linearisation;
- if UP is negative in 20 or fewer pairs WITH FE < 0 in nearly all, the contraction is there and damping beats the square. The structural claim "the square gives the sign" is then false on the real model, not rescued. The line stays a kill.

**For `P/energy.py`**: XE and FE decide the sign, FE / FF gives a_eff, XF / FF gives rho. Report MLP and attention downstream apart, with sqrt(FF / XX) beside. Use the metric with G centred under q at the node, k's error out of the transport, x with the position-0 reset, sums over tokens before any ratio.
