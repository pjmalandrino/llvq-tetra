# What the gate and the dry runs showed (2026-12-31). Stages fit and run were NOT launched

**State.** Ready to seal. The gate passed on the Mac GPU with the real weights, first try (12:34, `log/gate.log`), and `gate.pass` matches the present code. The main session writes `LINES.md` and `SEAL.sha256`.

## 1. Checks
| check | object | result |
|---|---|---|
| (i) `full` REAL, FS, TRAJ against `../G/gain.py`'s functions | real weights, GPU, 1 train window, *measured* | 0 nat; final states 0 |
| (ii) gains 0 = FS_c, five sets | same | 0 nat |
| (ii) exact dE = REAL_c, five sets | same | worst 3.2e-7 nat |
| (ii) REAL_c and FS_c against the modes of `../F/fixed.py`, four partial sets | same | 0 nat |
| (ii) 55 groups against REAL; no group coded | same | 0; loss 0 |
| (iii) planted gains on the original weights: SHR and six probes | same | worst error 5.5e-8, group 1 included |
| (iii) planted gains: seven networks x five sets against their REAL | same | worst 2.3e-7 nat |
| (iv) ten networks x five sets, outputs finite | same | yes |
| three toys | float64, *computed* | all as wanted (`toy_check.txt`) |
| tiny random Qwen3: gate, fit, run, reader | CPU, *computed* | pass; both planted faults caught |
| reader | twelve planted cases, eight edges | right verdict on each |
| launcher | no seal | refuses `fit run` |

Check (iii) is exact by construction: with coded = (1 + a_k) F_k, dE is a_k dF. It proves the wiring, the sums and the sets. It says nothing about the real coder.

## 2. What the toys say
- **A. Coded = (1 + a_k) F_k + fixed noise, F nonlinear.** SHR and the probes return a_k and every network is REAL on the five sets, on the fit input and on another one. For SHR this needs the noise to be orthogonal to F_k at the clean point, and the toy makes it so.
- **B. The same noise, not made orthogonal.** The probes stay exact. SHR is off by exactly <noise, F> / <F, F>, up to .40 on a group, and its network is not REAL (.038 relative, FS .18).
- **C. Other weights.** No network is REAL. The gains depend on the direction and on the size of the probe. On `full` they end only slightly closer than FS (.087 to .094 against .098 relative), though closer in the 10 cases tried.

## 3. Choices and departures
1. The gate reads a second window for the NAT direction: the next one of the same FIT lot. Both are outside the lot and the fit windows, by assertion. The gate window is that of G.
2. The brief's toy (fixed noise, SHR returns a_k) is true only with orthogonal noise. Toys A and B show both cases.
3. A note was added to the reader for a set where FS already PREDICTS. It changes no verdict.
4. "DOES NOT COMPOSE" covers every count below 5 of 5; the reader prints the count and the five verdicts.
5. The gate computes the real coder's gains to run check (iv). They are neither printed nor saved.
6. `dry_cpu.py` was added to the list of files asked for.

## 4. Cost
GPU used: 52 s of lock, one gate run (*measured*). One window, *measured*: SHR and six probes 3.6 s, the 50 networks 8.3 s. MPS memory 7.8 GB.
Fit: about 60 s, *estimated*. Run: about 210 s, *estimated*.

## 5. Launch
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/H
# edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md derived.py read_derived.py run_h.sh gate.pass $T/derive2/G/{gain.py,fit.npz,gain.npz,fit_lot.json} $T/derive2/F/{fixed.py,fixed.npz} $T/derive2/L/{level.py,jets.py,quad.py,solo.npz} $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_h.sh fit run > main.out 2>&1 &
/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python -B read_derived.py
```
Any edit of derived.py or of a file it imports voids `gate.pass`. The lock is released between fit and run.

## 6. Open risks
1. If one network gives a value that is not finite on the lot, V0 fails and nothing is read. The main session may want a rule for that in LINES.md, as it did for LIN in G.
2. The sums weigh channels and positions by their size, as in G.
3. NAT_1 adds a perturbation as large as the stream itself. The damage by group, read after the seal, says which size is relevant. Choosing the probe by it afterwards would be a choice made after the fact.
4. If L_REAL_c is small on a set, rel is a harsh measure there: .15 of a small loss is a small amount of nat.

## 7. What I saw of the data
Point 391's numbers, given in the brief, and what `../G/` RESULT and LINES contain. On the gate windows: gaps, times and finite flags only. No fit window and no lot window was opened.
