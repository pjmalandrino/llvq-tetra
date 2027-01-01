# Sub-1-bit and error propagation: working files of 2026-12-26 evening and 2026-12-27

Exploratory work on one Mac, plus one preregistered run on rented cards (`final-run/`). **No exploratory figure here
may be cited elsewhere before a preregistered rerun.** The WikiText-2 test split was read once, by the preregistered
final run only (journal point 202); nothing else in this directory read it.

The journal is `../sub1bit-2026-12-25/FINDINGS.md`, now 202 numbered points; points 152 to 202 are the ones this
directory supports. Later points correct earlier ones. Every prediction file was hashed before the result it bears
on (`*/PREDICT*.sha256`, `wgptq/LINES.sha256`); no third party timestamped them, except the prereg of the final run
(`proofs/preregistration-sub1bit-nine-2026-12-27.md`, OpenTimestamps).

## Where to start

| read | what it is | journal |
|---|---|---|
| `rapport-agent2-2026-12-27.md` | one-page state at 11:15, in French, a working note kept as sent | |
| `BILAN-NUIT.md` | the running log of the night and the day, in French, one entry a result | |
| `duel/RESULTS.md`, `duel/INCLUSION.md` | the memory law against simpler accountings on 25 unseen arms, three families | 172, 173, 175 |
| `duel/GATE-RESULT.md` | the failed reproduction of arXiv 2608.08188's figure | 171 |
| `shuffle/RESULTS.md` | the token shuffle, blind on a second family | 176, 178 |
| `grad/STATEMENT.md`, `grad/BLIND.md` | a law for the slope of the contraction, then its death on a second family | 180, 182 |
| `threshold/RESULTS.md` | odd and even parts of the energy change, the crossover by coder type, the cross-coder table | 181, 185, 186, 191 |
| `ktests/RESULTS.md` | K0 (float-twin oracle) and K1 (value channels) | 183, 184 |
| `ktests/RESULTS-GEOM.md`, `RESULTS-SWAP.md`, `RESULTS-DAMP.md` | reshaping the coding error at matched distortion, the swap in context, damping | 187 to 190, 199 |
| `rot/RESULTS.md`, `RESULTS-E.md`, `RESULTS-F.md` | rotating the residual on the output side; what the residual offsets | 192, 195, 197, 200 |
| `schur/RESULTS.md`, `lit-schur/NOTE.md` | a refit-aware code selector: prior art and a negative diagnostic | 193, 198 |
| `lit-gptq/NOTE.md` | prior art of token-weighted GPTQ and of inherited-error compensation | 174 |
| `CH48_s0*.log`, `CR48_s0*.log` | the stacked run (20.28 on validation at .970 b/w) and its base (22.11) | 169, 194 |
| `final/` | readiness, cost, prereg draft and launch steps of the final run | 196 |
| `final-run/` | the preregistered run: both seeds' logs and accounts, the reload on validation, the single test read (21.86 and 21.68 at .970 b/w) | 201, 202 |
| `wgptq/` | every frozen line of the day, with addenda and deviations | |
| `v4/` | the frozen law v4, a note on what its file misquotes, and its kernel form | 170, 177 |
| `unify/`, `design2/`, `synth2/`, `theory9/` | the theory agents' files of 2026-12-26 | 152 to 170 |

## What is not here

Weights, per-window arrays and caches stay in `~/llvq-sub1bit-runs` (not in git). Files over 1.5 MB were left out.
Paths inside the files are relative to that directory. `docs/data/jobs.csv` holds the paid jobs of 2026-12-25 and 2026-12-27; their raw output is in
`docs/mesures/sub1bit-cuda-2026-12-25.txt` and `docs/mesures/sub1bit-nine-2026-12-27.txt`.

sha256 of every file copied here: `SHA256SUMS`.
The 15 csv files written with CRLF line ends are stored with LF by git, so their sha256 here is that of the original file, not of the checked-out one.
