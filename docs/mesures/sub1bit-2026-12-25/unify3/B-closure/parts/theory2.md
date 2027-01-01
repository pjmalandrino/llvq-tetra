## 2. Two zeroth orders, one closure, and why K0 is three times too high

### 2.1 The gain of the angular gap (IDENTITY from 1.3, then THEOREM)

From (T), with the cross terms left aside, a group with class numbers (kappa, Y) in a stream of amplitude deficit a
(a' = a for the statement) multiplies the angular gap by
    ghat_T = [ (1 - a)^2 + 2 (1 - a)(1 - kappa) chi + Y rho ] / [ (1 - a)^2 (1 + eta) ]
           = [ 1 + 2 chi (1 - kappa)/(1 - a) + rho Y/(1 - a)^2 ] / (1 + eta),            Y = (1 - kappa)^2 + |n|^2/|G|^2.
The clean block has gam_T = (1 + 2 chi + rho)/(1 + eta). So:
THEOREM (matching; elementary, OURS). The coded group amplifies the angular gap MORE than the original block iff
    2 chi [ (1 - kappa)/(1 - a) - 1 ] + rho [ Y/(1 - a)^2 - 1 ] > 0.
What counts is not the lost response kappa but the response kept RELATIVE to the amplitude the stream has kept:
(1 - kappa)/(1 - a) on the restoring part, Y/(1 - a)^2 on the energy. Three cases.
 (i) kappa = a, Y = (1 - a)^2: a group thinned as its stream. ghat_T = gam_T exactly. The thinned network is the
     original network in the angular variable. This is the zeroth order under 1 bit.
 (ii) a = 0, kappa = 0, Y = 1 + D: an unbiased additive coder on a faithful stream. ghat_T = gam_T + D rho/(1 + eta):
     "clean error plus a correction", the zeroth order at 3 to 4 bits; the correction D rho is cancelled in part by
     the memory term (2.2).
 (iii) kappa = 0, Y = 1, a > 0: the ORIGINAL group reading a thinned stream. ghat_T - gam_T = [ 2 chi a/(1 - a) +
     rho (2 a - a^2)/(1 - a)^2 ]/(1 + eta) > 0 as soon as rho (2 - a)/(1 - a) > -2 chi, true on every block read (rho .14
     to .58, chi -.21 to +.08). This is the K0 recursion of any coder with a coherent loss: clean errors -q g thin the
     stream, the original groups answer in full, and the answer is over-weighted by 1/(1 - a)^2 block after block.
     K0 of a coherent-loss class is an UNSTABLE recursion. It is also the case of ONE group restored to the original
     inside a thinned model.

### 2.2 What the pair (kappa, Y) cannot do (IDENTITY; answer to "is the class enough")

Y counts |n|^2, the energy of the unexplained response. The stream's energy needs |eps + n|^2 = r2 |eps|^2, and
|eps + n|^2 = |eps|^2 + |n|^2 + 2 <eps, n>. The memory c of the journal is 1 + <eps, n>/|eps|^2: the pair (kappa, Y) closes
the energy only with c, or equivalently with r2. In grouping B of 1.5 the dropped piece is Xh = PC + CI.
*Measured* on disk (5.1): at GPTQ 3 bits the coded transport has 4 to 8 % more energy a block and Xh is -.3 to -.6
of the clean error's energy; dropping Xh while keeping Y would raise the level by e^(.06 x 8), about 60 %. The
inputs of an energy closure are therefore (q, kappa, r2) or (q, kappa, Y, c), not (kappa, Y); and r2 and c are
not properties of the group (6.3).

### 2.3 One closure that contains both zeroth orders, and its verdict

The system (A), (T) of 1.3 with the cross terms dropped is that closure. Inputs a group and option: q, kappa, Y
(or r2), psi; of the original: omega, eta, phi_p (clean stream), rho, chi (one reference stream). Limits: (i) and (ii)
of 2.1. It is exact as an identity and it is NOT a predictor: run with every coefficient read on the instrumented
anchor it returns T = .20 for .36 on the anchor itself and errs by 60 % on twelve allocations where the anchored
plain sum errs by 15 (6.5). The reason is in the table of 1.6: under 1 bit the term it drops (C2) is as large as
the source it keeps, and the readout is not a function of its state alone.
