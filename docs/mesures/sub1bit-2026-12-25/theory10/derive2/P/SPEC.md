# The two-way cut on new quadruplets, and swap 1 (prepared 2026-12-30). NOT sealed, NOT launched

Labels: *dry* = measured on a tiny random Qwen3 with random tokens, CPU. *computed* = from arrays on disk, post hoc. *estimated* = never run. No real weights were loaded and no window was scored.

**Summary.**
1. `cut24.py` measures GN, FIXED, DIRECT and C on 24 quadruplets never drawn before and 16 train windows never named before, real model and map model. Primary set: the 18 quadruplets without group 1. The 6 with group 1 are read apart.
2. `swap.py` replaces J_E by A J_F at the downstream group only, on the 8 panels and the windows of N. The comparison that can hurt most is not the random operator. It is the scalar cut: one number a group instead of a 1,024 x 1,024 matrix. It costs no extra pass.
3. *Estimated* GPU lock: 5,500 s for experiment 1, 900 s for swap 1, 1,000 s for the optional swap 2.

## 1. Experiment 1: definitions
Everything is `frozen.py`'s, imported unchanged: output gate, .5 b/w container, 2 x 2 Gauss nodes, step h = .2, position 0 reset, 256 scored positions a window.
- FULL: 5 points a node. T: 4 points a node. The F pass is dropped, with the three-way cut.
- FIXED = <q - p, Z_T>, DIRECT = <q - p, Z - Z_T>, NL = FIXED + DIRECT, q at the node of the model being read.
- C = KL(1,1) - KL(1,0) - KL(0,1) + KL(0,0), from four corner passes on the same windows. Closure = GN + NL - C.
- Kinds: `real`, and `map` (E = e_clean + [F(h) - F(H)] A, A from `interact/maps-A.pt`, fitted on the FIT lot, train).
- `step` repeats the real cut at h = .1 on n00, n08, n16, n20, one a stratum.

**Context.** Coded at .5 b/w: 3 groups restored, 48 coded, as the "small" context of the old panels. The other rates and the half context of the draft are not run.

**Quadruplets** (`quads.json`, `draw.py quads`, seed 20261231). The full rule is in the file.
| stratum | shallowest gated group | four MLPs | two attentions + two MLPs, shallowest = attention | same, shallowest = MLP |
|---|---|---|---|---|
| S0 | 1 | 3 | 0 (impossible) | 3 |
| S1 | 2 to 8 | 2 | 2 | 2 |
| S2 | 9 to 24 | 2 | 2 | 2 |
| S3 | 25 to 55 | 2 | 2 | 2 |
- None shares 3 groups or more with an old quadruplet, noise ones included, nor with another new one.
- a and d have the same type, b and c too: the four allocations restore equal bytes (asserted).
- No KL, contrast or window was read by the draw. The file was drawn twice: the first version put all four h = .1 panels in the four-MLP cell. The quadruplets are the same in both.

**Windows** (`lot.json`, `draw.py lot`). 16 train chunks, first 1,024 tokens, from the end of the rng(11) order. Excluded: every `lots.json` and `lot.json` of theory* and autoquant, N's included, the first 240 of that order, and the rng(0) calibration sets. Scripts that drew windows without a file were not all scanned.

## 2. Experiment 2: definitions
Agent B's swap 1 (B/RESULT.md section 4). At a node of the real gated model, for each of the four pairs (j upstream, k downstream, on different axes):
- d = T_{j+1->k} P0 E_j(h_j), by two passes from h_{j+1} +- .1 P0 E_j(h_j), all gates at the node.
- r_k = cotangent of <q - p, z> / 256 at the output of group k, by one group-wise backward pass. Position 0 is dropped.
- y = sum over tokens of r_k' J_E_k d. s = sum over tokens of r_k' A_k J_F_k d. J_E d and J_F d are central differences of coded_k - orig_k and orig_k at h_k +- .1 d.
- DIRECT = y(a,b) - y(a,c) - y(d,b) + y(d,c). Swap 1 = the same with s. The node, q - p, r, d and the transports are the same numbers in both.

**A.** A_k = (G'G + .01 tr(G'G)/1024 I)^-1 G'E, on the ORIGINAL stream, 16 FIT windows (train, `interact/lots.json`), tokens 1 on. It is the map model's own A, read from `interact/maps-A.pt`, not refitted. The FIT windows are not in N/lot.json (checked by N's exclusion rule).

**Every competitor is read on the same r and d, with no extra pass.**
| column | response put in place of J_E d | what it asks |
|---|---|---|
| A | A J_F d | swap 1 |
| SC | s_k J_F d, s_k = tr(G'E)/tr(G'G) | does one number a group do as well? |
| An | A of the next group of the same type | does it have to be this group's operator? |
| AS (8 seeds) | A J_F d turned by 90 degrees | random operator of matched norm: same singular values, same norm at every token |
| ES (8 seeds) | J_E d turned by 90 degrees | N's rotated response. Seeds 0 and 1 are N's matrices |
| GS (8 seeds) | Gaussian operator on J_F d, norm set to that of A J_F d a pair and window | random on the input side too |

**Panels and windows**: the 8 of N (q07s apart; q13s, q15s, q08s, q14s, q03s, q11s, q12s) and `N/lot.json`.
**Swap 2 (stage `two`, optional)**: every coded group answers E(h*) + [F(h) - F(h*)] A in d and in r too. Node and q - p stay real.

## 3. True by construction, never a finding
- NL = FIXED + DIRECT. So R1(DIRECT, NL) = 1 - sum FIXED^2 / sum NL^2, and R1(DIRECT) > R1(FIXED) is the same statement as rms DIRECT > rms FIXED. P1 is a SIZE statement on the means, not a prediction. If the two parts were uncorrelated, .5 would be the point of equal size.
- DIRECT and NL share their window noise, so R1 in P1 is high for that reason too.
- With A = 0 the map has no DIRECT. The signs of the four pairs. GN + NL near C (quadrature error only).
- y and s share r and d. Their windows' noise is common, so the bracket of swap 1 is narrower than that of two independent runs.
- Swap 1 = DIRECT exactly when the coded error is a remix of the group's output rows. That is not the .5 b/w container (B, P1 and P4).
- A predictor equal to zero scores R1 = 0. A random response of matched norm is expected at or under 0. In width 1,024 a turned response is nearly orthogonal to r at every token, so the nulls will read near 0 by geometry alone (same remark as N/NOTE-BEFORE-RUN.md). So "better than random" is a low bar, and it is not the primary line.

## 4. What the old panels say, and where the thresholds come from (*computed*, post hoc)
Seven old small-context panels without q07 (`frozen/s1.npz`, `s2.npz`, validation windows). Same reader and brackets as here.
| | value | bracket, quadruplets and windows |
|---|---|---|
| R1 of DIRECT on NL; of FIXED on NL | .98; .02 | [.88, .99]; [-.42, .30] |
| R1 of map DIRECT on real DIRECT | .55 | [.07, .77] |
| R1 of map GN + DIRECT on C; of map GN alone | .58; .11 | [.14, .79]; [-.19, .33] |
| Spearman, depth against size ratio (12 panels; 10 without q07) | .82; .84 | not computed |
| q07 alone (2 panels): rms GN / rms NL; R1 of DIRECT on NL | 11.3; -17.7 | nothing can be said on 2 panels |

These panels were kept for a large |C|. The new ones are not selected. The 20 panels left out had an rms NL of 2.7e-3 for a window SE of 2.5e-3 (8 windows, `curv/ra20-A.npz`). So about half of the new panels may be noise.

**Power** (*computed*, resampling the 7 old panels as 18, with 55 or 70 % of them shrunk to .1 or .3 of their mean). Chance that the line holds if the old picture is true: P1 above .99; P2's R1 .97 to .98; P2's sign share .69 to .74; P3's R1 .82 to .88, and above GN alone .94 to .97. The sign half of P2 is the weak one: it can fail with the picture intact. No threshold was fitted on the new data.

## 5. Lines to seal (ready to paste)
> **EXPERIMENT 1.** 24 new quadruplets (P/quads.json), 16 train windows (P/lot.json), .5 b/w, 3 groups restored. PRIMARY set: the 18 quadruplets without group 1. The 6 of S0 and all 24 are given beside. No screening on C. The point value decides; brackets resample quadruplets and windows together; "separated" means that the bracket excludes the threshold. No fitted scale.
> - **P1.** R1 of real DIRECT alone on real NL > .5. KILLED if it is at or under 0, or at or under the R1 of FIXED alone (that is rms FIXED at least rms DIRECT): "the direct part carries NL" was a property of panels selected on |C|. Between: unresolved. P1 is a statement of size.
> - **P2, CENTRAL.** R1 of the map's DIRECT on the real DIRECT > 0 AND the same sign on at least 2/3 of the panels. KILLED if R1 is at or under 0. R1 above 0 with fewer signs: mixed.
> - **P3.** R1 of map GN + map DIRECT on the real contrast C at least .3, and above the R1 of map GN alone. KILLED if R1 is at or under 0, or if adding the map's DIRECT does not improve on its GN alone.
> - **P5, stratum S0.** On the 6 quadruplets with group 1: debiased rms GN above debiased rms NL, AND R1 of DIRECT on NL under .5. Holds: block 0 is another regime. KILLED if both fail: q07 was one quadruplet, not a rule. One of the two: mixed.
> - **P6.** Over the 24, Spearman of the depth of the shallowest gated group with the size ratio (rms a position, DIRECT over FIXED, nodes averaged) > .5. KILLED under .2. Beside: the 18 without group 1. If only the 24 pass, the line is about block 0, not about depth, and is written so.
> - **Reported either way**: every panel; the slopes; the map's own C; coherence of both parts; closure; h = .1 against .2; the panels whose |C| is beyond 2 window SE.
>
> **EXPERIMENT 2.** The 8 panels and 16 windows of N, q07s apart. Everything real; J_E of the downstream group replaced by A J_F.
> - **SW1, PRIMARY.** Swap 1 against real DIRECT over 7 panels: R1 at least .8, slope of real on swap in [.8, 1.25], same sign on at least 6 of 7. KILLED if R1 is under .5, or if one of the 24 random responses of matched norm does as well. Between: partial. Reason for .5: the end-to-end map, wrong in five other places as well, already scored .55 on these panels (other windows).
> - **SW2.** R1 of swap 1 minus the best median R1 of the three nulls (or 0) is above 0, bracket excluding 0. It is needed for any sentence with "the operator carries". It is not evidence on its own.
> - **SW3.** R1 of swap 1 minus R1 of the scalar cut s_k J_F is above 0, bracket excluding 0. KILLED at or under 0; between: not separated. Unless it holds, the text says "the response is a loss of gain, one number a group", and never "the matrix carries the mechanism".
> - **SW4 (only if stage two runs).** Swap 2 judged by SW1's three conditions. SW1 good and swap 2 bad: the operator fails by accumulation in the transports. Both good: the map's deficit is its node state, sources or readout.
> - **Reported either way**: q07s, every null seed's median, the next group's A, MLP and attention downstream apart, rms ratio and cosine of the vectors.

## 6. Cost
| stage | window-forwards | GPU s, *estimated* |
|---|---|---|
| cut24 gate | 352 | 65, plus loading |
| cut24 real | 15,360 | 2,500 |
| cut24 map | 15,360 | 2,500 |
| cut24 step | 2,304 | 400 |
| swap gate | about 200, 4 windows, 1 node | 60 to 120 |
| swap one | 512 node forwards, 512 partial backwards, about 2,270 forward equivalents in all | 840; about 2,400 with the adjoint split (section 8 bis) |
| swap two, optional | same, plus stored states | 1,020 |
Rate (`cost.py`): .0195 s + .00341 s a group run, a window-pass, fitted on `frozen/log/s1.log` (largest residual 10 s on 46 s a panel). A backward through a group is counted as 3 forwards, and 1.5 covers the operators' products: both are guesses, no backward pass was timed on this model here. Add 30 to 60 s of loading a stage. Experiment 1 passes the draft's 2,300 s because that figure covered the real model only.
Cut it if the lock is short: drop `step` first. `map` cannot be dropped (P2, P3).

## 7. Checks done (*dry*, `dry_cut.txt`, `dry_swap.txt`, `dry_exact.txt`, `dry_main.txt`, `read_p_synth.txt`)
- GN, NL, FIXED equal `frozen.split_panel` at every position, gap 0, real and map.
- Closure on a window: at most 3.6e-5 nat against 6.6e-3 on q13s, 2.1e-4 on q07s. b and c exchanged at the corners: closure becomes about 2 C. Caught.
- DIRECT by pairs against `frozen.py`'s stencil, and swap 1 by pairs against an independent forward-only version: .005 and .022 of rms DIRECT.
- Planted truth, errors in the last matrix only, (I + M) W: swap 1 and swap 2 equal DIRECT to 1.5e-5. The fitted A does not on the same model.
- ES0 and ES1 equal N's `dose.py` rotated response to about 2e-6 nat, so the two experiments can be compared column by column.
- Planted bugs seen: A transposed, pair signs dropped, the source's position 0 not reset (.12 of rms DIRECT).
- `main()` of both scripts runs end to end under a mock seal, all stages. Without LINES.md, or with a changed lot, the scripts refuse. `run_p.sh` refuses too, waits on a lock written "PID name date", releases it, and stops on a stale one (tested on a fake lock).
- The reader returns the planted verdict on 5 invented cases for the cut and 4 for the swap.

**On the real model, before any panel**: `cut24 gate` must reproduce NL and DIRECT of q17h printed in `frozen/log/gates3.log` (real and map) and C of q17h in `interact/noise-A.npz`, within 1e-5 nat, on FIT windows. This checks the container, the maps and the code together. `swap gate` runs on q17s, FIT windows: halving eta, pairs against forwards, within .10 of rms DIRECT.

## 8. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/P
# 1. write LINES.md, then the seal (relative names for this folder, absolute paths outside)
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md pcommon.py draw.py cut24.py swap.py read_p.py run_p.sh lot.json quads.json $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py $T/interact/interact.py $T/interact/panels.json $T/interact/lots.json $T/interact/maps-A.pt > SEAL.sha256
# 2. experiment 1, then 2, one after the other
nohup sh -c './run_p.sh cut24.py gate real map step; ./run_p.sh swap.py gate one' > main.out 2>&1 &
# 3. read
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_p.py cut
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_p.py swap
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_p.py split    # secondary, section 8 bis
# optional: ./run_p.sh swap.py two
```
`run_p.sh` untars the .5 b/w container (1.8 GB) into `P/w` before it takes the lock. Remove `P/w` at the end. A stage resumes from its last batch of 4 windows if it is started again.

## 8 bis. Adjoint split, added after the first seal (2026-12-30, 22:38 to 22:50, before any run of P)
Asked by the main session after M1/RESULT.md. Only `swap.py` and `read_p.py` change among the sealed files. No sealed line, threshold or verdict changes. The 28 older columns are bit-identical on the toy (`dry_same.txt`, two panels), and `read_cut` and `read_swap` are the same code.

**Definition.** For a pair (j upstream, k downstream), q - p = own + up + rest, with own = q - q(k off), up = q(k off) - q(k and j off), rest = q(k and j off) - p. "Off" = the real model with that gate at 0, every other gate at the node: the group answers as the original. Each piece goes back through the SAME node transports as r_k (as in `M1/pairs_toy.py`), then meets the same J_E d and the same A J_F d.
- New columns, at the end of `COL`: E_own, E_up, E_rest, A_own, A_up, A_rest. A pair, node and window, BARE: before the gate signs +, -, -, +. The older column E is bare too.
- Stage `one` and `gate` only. Stage `two` leaves the six columns at 0.

**True by construction.** own + up + rest = E. The split depends on the order: k is removed first. The gate below checks the backward passes, not the definition of "off".

**Gates.**
- At every node and batch, |own + up + rest - E| at every pair and window must stay under 2 % of the rms of E over that node's 4 pairs and 4 windows, and the same for A. Otherwise the run stops. Reason: such a gap moves no sign that is not already inside the noise. The toy gives 2e-7. The three pieces go back separately: rest is not obtained by subtraction.
- The closure is blind to a wrong "off" state. So `gate` also compares the state with two groups off to `frozen.py`'s `Panel.run` with two gates at 0.

**Planted cases** (`dry_split.txt`; every coded group is (1 + b) times its original, |b| = .05).
- Contraction: the square part of UP is negative in 4 of 4 pairs and in all 16 pair-windows. Expansion everywhere: positive in all 16. Group 54 alone expands: it flips in the two pairs where 54 is downstream, and nowhere else.
- Square + align, pushed forward by independent passes, gives E_up within 4 to 6 % rms. This checks E_up itself.
- **E_up as a whole is not negative in every pair under an exact contraction**: +2.8, -.5, -16.9, -.7 (1e-6). Align reverses the pair (5, 54). This is M1's P2: only the square has a fixed sign. The square is NOT saved on the real model.
- One sign of E_up flipped: the run stops. j never switched off: the closure misses it, the state check gives a relative gap of 1.

**Secondary readings** (`read_p.py split`, M1's predictions, written before any result; not sealed lines).
- Total: at least 21 of the 32 bare pairs negative and signed mean over rms at most -.30: as predicted. 16 or fewer, or a mean at or above 0: killed. Else unresolved.
- Up: at least 26 of 32 negative: as predicted. 20 or fewer: dead. Else unresolved.
- Beside: the same without q07s (28 pairs), own, rest, A's columns, the scalar cut; MLP against attention downstream (17 and 15 pairs); share of the total carried by each piece. Every count has a bracket that resamples quadruplets and windows.
- Limit: 32 pairs from 8 quadruplets sharing groups. The bracket on a count is that of 8 clusters.

**Extra cost, *estimated*** (`cost.py`): 3,520 partial forwards and 5,568 partial backwards, about 5,400 full-forward equivalents: 1,240 s, plus about 320 s of logits (8 states a node; 2 T flop/s is a guess). **Stage `one` goes from 840 to about 2,400 s.** The gate goes to 150 to 300 s. This is more than M1's note suggests, because up and rest differ for each of the 4 pairs. Taking rest by subtraction would save about 350 s and make the closure empty: not done.

**Stage order**: unchanged. P now holds the lock for about 8,000 s in all. If the night is short, run `swap.py gate one` before `cut24.py map step`: the two experiments share nothing.

**After a restart in the middle of `one`**, the "largest closure gap" saved covers the last session only. The stop rule covers them all.

## 9. Risks, and what I could not check
1. **Experiment 1, first risk: noise.** Without screening, the pooled R1 will rest on a few panels, and signs on empty panels are coin tosses. P2 may read "mixed" for that reason alone.
2. **Experiment 2, first risk: SW1 is easy if the response is mostly a loss of gain.** Then the scalar cut does as well and the matrix proves nothing. SW3 is there for that.
3. **Swap 1 uses 7 panels already seen**, chosen on |C|. New windows do not make them new quadruplets. It is a test of mechanism, not of generalisation.
4. **Backward on MPS** through the fused attention was not tested, nor its memory or speed. If it fails, `swap gate` stops in about a minute and nothing is lost.
5. S0 has 6 quadruplets, all sharing group 1. Their bracket understates the dependence between them.
6. In P6 the strata are built on the predictor. The Spearman is that of a balanced design, not of a random draw.
7. h = .2 leaves an error of order h^2 on DIRECT: 1.5 % on one noise panel. `step` reads it on 4 panels.
8. One model, one container, one language corpus. Nothing here is about other rates.
9. Agent B's hidden-side operator (neurons to output) is not coded. It needs the container's neuron mask.

Files, all in `theory10/derive2/P/`: pcommon.py, draw.py, cut24.py, swap.py, read_p.py, run_p.sh, lot.json, quads.json, cost.py, cost.txt, dry.py, dry_*.txt, read_p_synth.txt.
