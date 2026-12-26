# resp: can a probe read transport and response? (theory7b, second task, 2026-12-26)
Bench (blib.py): CPU, 8 validation windows of 1,024, positions 1::4, first position restored, block 0's attention ORIGINAL. Coded splices read from theory7a/w (read only). S' = sum of singles without A0. No joint of Pleias from any other agent was read before the freeze.

## 1. The identity
Groups g_i, compressed g^_i, original stream h_i, fresh error f_i = g^_i(h_i) - g_i(h_i), inherited error d_i, d_1 = 0. Exact (algebra; theory7a's identity R, theory4b's ledger):
  d_{i+1} = d_i + [g^_i(h_i + d_i) - g^_i(h_i)] + f_i.
So the assembly carries the SAME sources f_i as the map, through the compressed network. Let K1 = KL of this recursion (the raw joint), K0 = KL of the same recursion with g_i in the bracket (sources carried by the ORIGINAL network).
  K1 = S' x (K0 / S') x (K1 / K0)           exact: singles x TRANSPORT x RESPONSE.
TRANSPORT K0/S': original network only, plus the directions of the sources. At second order K0/S' = 1 + sum_{i != j} <J_i f_i, J_j f_j> / sum |J_i f_i|^2 (J_i: original network from i to the output, Fisher metric): with one source alone it is 1, so it holds only the coherence of the sources and, at full size, the curvature.
  The price k of theory4b is |J_i f_i|^2/2 per unit of relative energy: it is already inside each s_i. "Moved errors compound 1.84 to 2.50" (theory6) is another reading of an assembly, with response, of incoherent errors.
RESPONSE K1/K0: per group, local form chi_j(d) = |d + g^_j(h+d) - g^_j(h)|^2 / |d + g_j(h+d) - g_j(h)|^2, relative to the stream; under 1 the group damps what it inherits.
What the local, per-group reading drops: (i) the cross terms between carried error and fresh source, (ii) the dependence of chi_j on the direction of d, itself changed by the earlier compressed groups, (iii) curvature. Keeping them all is running the assembly.
Cost remark (theorem, trivial, and it matters): with the splices in hand K1 costs ONE forward pass and K0 one pass. S' costs about G/2 passes. So a formula "S' times something probed" can never be cheaper than the raw joint it predicts. A probe can only be useful before the splices exist, or for what comes after the raw joint (repair, training).

## 2. Seven kinds of MLP error, two models (measured: s1_*, pb_*, jt_*.log; computed: fit.py, score.py)
Attention: coded products in all arms. rdel = random half deleted, NO refit (this is what the first task's "random deletion" was), rdelr = the same with `down` re-solved by least squares on the original stream, gaus = weight noise, gausr = weight noise then the same refit, mirror = neurons reversed.
All kinds but product are matched to the neurons' single KL, group by group (within 1 %).
| | joint / S' : Q06, PLE | K0/S' transport | K1/K0 response | c1 | rho = |f^|^2/|f|^2 | MLP Jacobian gain, typical d |
|---|---|---|---|---|---|---|
| neurons | 1.097, 1.398 | 3.43, 4.94 | .320, .283 | .07, .06 | .88, .84 | .78, .65 |
| products | 1.151, 1.297 | 3.75, 4.62 | .307, .281 | .03, .02 | .72, .73 | .54, .41 |
| gausr | 1.217, 1.454 | 3.84, 4.64 | .317, .314 | .08, .15 | .88, .92 | .79, .78 |
| rdelr | 1.355, 1.627 | 4.16, 5.38 | .326, .303 | -.03, .00 | .81, .81 | .71, .61 |
| rdel | 1.491, 2.035 | 7.30, 10.45 | .204, .195 | -.37, -.41 | .56, .52 | .56, .46 |
| gaus | 1.730, 1.875 | 3.10, 3.35 | .559, .559 | .43, .45 | 1.26, 1.27 | 1.23, 1.15 |
| mirror | 2.925, 4.139 | 1.82, 1.75 | 1.61, 2.37 | .62, .67 | 1.53, 1.66 | 1.96, 2.03 |
- Both factors differ between kinds. Between the two real containers and the refitted arms the response is almost the same (.28 to .33) and the transport makes the difference. Raw deletion and raw noise are bad for OPPOSITE reasons: deletion is damped most (.20) but its sources are the most coherent (7 to 10 S');
  noise has the least coherent sources (3.1 to 3.4) but is damped least (.56).
- CONTRACTION. As given (c1, energy or Jacobian gain order the kinds): REFUTED on both models, Spearman .39 and .25 (c1), .39 and .36 (rho), .57 and .54 (Jacobian gain). Raw deletion contracts the most and is among the worst.
  What is left of it: the best kinds are those whose error is orthogonal to their output, c1 near 0, that is a projection, neither a shrink nor an expansion. |c1| orders the seven at .82 (Q06, found after the fact) and .75 (Pleias, frozen line, held at the edge).
  It does not order the four kinds with |c1| under .15 among themselves.
- A refit at EQUAL map lowers the joint: noise -30 and -22 %, deletion -9 and -20 %. So a refit is worth more than its single-group damage shows.
- Energy contraction is a theorem for a least-squares projection (E|f^|^2 = E|f|^2 - E|e|^2); damping of an inherited difference is not, and the coherence of the sources is untouched by it. That is where the argument breaks.

## 3. The probe
One pass of the ORIGINAL network carrying the map's sources (K0), and on the same pass, group by group, what the compressed group makes of the inherited error against the original group (x = sum ln |U|^2/|V|^2).
Formula fitted on the seven Q06 kinds: K1 = K0 exp(-0.829 + 0.279 x), misses -14 to +7 % on Q06 (left out: -17 to +9 %).
| Pleias, nats | frozen | rival (Q06 ratio) | measured | probe, rival |
|---|---|---|---|---|
| neurons (not blind) | 1.801 | 1.289 | 1.643 | +9.6, -21.5 % |
| products (not blind) | 2.523 | 2.163 | 2.438 | +3.5, -11.3 % |
| rdel | 3.046 | 1.753 | 2.393 | +27.3, -26.7 % |
| gaus | 2.374 | 2.034 | 2.204 | +7.7, -7.7 % |
| rdelr | 1.951 | 1.590 | 1.909 | +2.2, -16.7 % |
| gausr | 2.205 | 1.431 | 1.710 | +28.9, -16.3 % |
| line | verdict |
|---|---|
| R2a brief set | REFUTED on the order (rdel and products swapped); one of four outside 10 % |
| R2a blind set | REFUTED: rdelr and gausr swapped, two of four outside 10 % |
| R2b | 16.5 against 16.9 %: held to the letter, a TIE; the probe is not worth its name on blind arms |
| C1, R1 (Q06) | REFUTED |  
| C2 (Q06: 10 % for both) | noise 30 %, deletion 9.1 %: REFUTED by a hair |
| C3 (Q06) | HELD |
| R2c | .25, .36: fails, as expected |
| R2d | .75: HELD, on the edge |
| R2e, R2f (Pleias) | HELD (rdel 10.45 is the largest, gaus 3.35 the smallest; -22 and -20 %) |
Cost. The probe composes no compressed network, but it needs every splice, like S'. With the splices in hand the assembly itself is one pass. So the probe does not save anything on the raw joint: this closes "a cheap probe instead of the assembly".
The only probe that uses fewer splices, one block in four compressed, orders the kinds at .89 on Q06 and .32 on Pleias: no.

## 4. Lead 3 (which step makes the products' constant smaller): settled by theory7a, not rerun
theory7a/NOTES.md sections 4 and 6, one bench, before and after one refit: kappa 1.10 and 1.15 raw (Q06 neurons, products), 1.10 and .97 after; Pleias 1.40 and 1.30 raw, 1.22 and .98 after. The refit makes the gap on Q06 and widens it on Pleias.

## 5. Third model, SmolLM2-360M (numbers_s.txt hashed before the joints; score_s.log, stats_s.log)
After Pleias K1/K0 looked like a constant of the kind of error. Line R3: K1 = K0 r_kind. S' = 1.764 for all kinds.
| nats | K0 r_kind (line) | rival A: joint/S' of the two models | rival B: two-factor fit | measured |
|---|---|---|---|---|
| neurons (not blind) | 1.947 | 2.185 | 2.182 | 1.936 |
| rdel | 2.578 | 3.074 | 2.799 | 3.598 |
| gaus | 3.311 | 3.177 | 4.532 | 4.153 |
| rdelr | 3.349 | 2.620 | 1.309 | 2.486 |
| gausr | 2.122 | 2.346 | 3.091 | 2.380 |
| mean error on the four blind | 23.5 % | 11.2 % | 27.1 % | |
| order of the four | wrong | right | wrong | gausr, rdelr, rdel, gaus |
R3 REFUTED: order wrong, four of four outside 10 %, and twice the error of the plain rival. The response factor is not a constant of the kind (rdel .20 .20 .28, gaus .56 .56 .70, rdelr .33 .30 .23). The agreement of two models was luck.
Rival A has the right order and two of four outside 10 %: it would fail the same 10 % line.
What holds on the three models: (i) at equal single damage a least-squares refit lowers the joint, noise -30, -22, -43 %, deletion -9, -20, -31 %; (ii) coded neurons are the cheapest matched kind on all three; (iii) raw noise, raw deletion and the mirror are the three worst on all three; (iv) the mirror is the worst on all three.

## 6. Verdict
The identity K1 = S' (K0/S') (K1/K0) is exact and explains; it does not predict. Neither factor is a constant of the kind or readable group by group well enough. There is no cheap probe of the raw joint, for a reason of cost (S' and K0 need every splice, and then the joint is one pass) and, tested, for a reason of precision.
To know whether a quantization will be good: rank containers by single damage AND ask that each group's error be a least-squares residual (refit); then assemble once and read.
Limits: one seed a kind, 8 windows, 1.0 b/w only, attention identical in all arms, matched arms rescaled in output (rdel by about 0.65, refitted arms by 0.6 to 1.5 or more, so they are no longer exact projections). The split of the Jacobian along kept and deleted directions and the Fisher-metric versions of c1, c2 were not run.
