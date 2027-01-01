# Confirmation on new windows, two other structures of the same size, and the interaction before and after the head (prepared 2026-12-31). NOT sealed, no stage launched

Labels: *measured* on the real model, *computed* on a toy or read from files, *estimated* never run. Extends `../S/` (point 401). The coded groups, the stand-ins CUT and RECON, and the form of every network are those of `../S/SPEC.md`, by the same functions.

## 1. The new lot
`draw_lot2.py`, run once on token ids. Rule: the train split's 2,048-token chunks, in the order `default_rng(11).permutation` read from its END; skip its first 240, the `default_rng(0)` sets of `../P/draw.py`, every train list of every `lots.json`, `lot.json` and `fit_lot.json` under `theory*/` and `autoquant/`; keep the first 16 left, positions 0 to 1,023.
- **Added to the rule of `../G/draw_fit.py`**: the 128 calibration chunks of the .970 b/w build (`autoquant/.../uniform28/result.json`), so that this lot can serve on that container. One chunk of `../N/lot.json` and one of `../G/fit_lot.json` are among those 128.
- `lot2.json`: chunks 215, 1133, 438, 662, 305, 321, 1119, 1029, 28, 625, 494, 903, 413, 994, 4, 44. sha256 of the tokens `83f6de4c...8293`. 662 chunks were free before the draw.
- "Never used" means: absent from those files. Older trained recipes of the project calibrated on train chunks that no lot file lists.

## 2. The stand-ins
Same clean-stream error E_k(h*_k) in every network. No quantization, no re-fit. Original weights only. CUT, CUT_perm and CUT_next hold no fitted number; the two scaled ones hold one a group.

**MLP.** 696 neurons, original gate, up and down on them, zero elsewhere.
| name | neurons |
|---|---|
| CUT | the coder's |
| **CUT_perm** | 696 of 3,072 without replacement, `default_rng([20261231, block, 0])`, sorted. The coder's neurons are not excluded: 158 in common expected |
| **CUT_next** | ranks 697 to 1,392 of the coder's own score, abs(down_i)^2 x mean of (activation_i / abs(stream))^2 |

**Attention.** Y_t = back(P P^T X_t), with P orthonormal columns in the OUTPUT space of matrix t: the projection acts on the left, as the coder's.
- X_t is the matrix in the coder's own coordinates: q and k with its row weights; v turned by the 128 x 128 gauge of each k/v head; o with that gauge undone on its input. `back` returns to the original coordinates.
- Ranks q / k / v / o = 168 / 120 / 120 / 168.

| name | P |
|---|---|
| CUT | left singular vectors 1 to r of X_t Hd_t^(1/2), Hd_t the coder's damped input metric |
| **CUT_perm** | orthonormal basis of n x r Gaussian numbers, `default_rng([20261231, block, 1 + t])`: a uniform random subspace of R^n, n = 2,048 / 1,024 / 1,024 / 1,024 |
| **CUT_next** | vectors r + 1 to 2r of the SAME decomposition |

- **The metric only chooses the subspace.** The projection itself is orthogonal in the output coordinates, for the three. So the metric does not enter CUT_perm.
- For o the metric is the one of CUT: second moment of o's input given CUT's q, k, v. It is not computed again for the two others.
- **A random subspace holds little.** Expected share of the energy r / n: .08 for q, .12 for k and v, .16 for o. CUT_next holds less than CUT by construction. The two alternatives have the coder's size in parameters, NOT in answer. Stage `fit` measures the size of the answer.
- For q, R^n is twice as wide as the image of the matrix. A random subspace inside the image would hold twice more. It is not run.

**Where the score and the decomposition come from.** `../S/w/parts/` holds CUT only. Stage `build` runs the builder's float pass once more, by `../S/build_float.py`'s class, on the builder's 32 calibration windows. The score is computed by the builder's formula; its first 696 neurons must be the coder's in 28 blocks. CUT must come back to 1e-6. **The CUT used in the networks is read from `../S/w/parts/`**, by `../S/structure.py`'s own code, after a check of the hashes.

**Matched size: CUT_perm_s and CUT_next_s** (added at the main session's request, before any stage).
- dR_k = c_k x dCUT_perm_k, or c_k x dCUT_next_k. c_k = |dCUT_k| / |dCUT_perm_k|, or over |dCUT_next_k|.
- Norms over positions and channels, summed over the 8 windows of stage `fit`, under NAT_0.5: the group alone, clean stream plus the probe, first position left out. Group 1: c = 1.
- One factor for the whole answer of a group. It is applied to R_k(h) - R_k(h*_k) only. The clean-stream error stays that of the coded group.
- **c_k is a fitted number, block-local.** It reads no lot window, no network and no loss. The match holds on average under this probe, not at each position, and not under the real damage.
- Both sets of c, and the same ratios under ISO_0.5, are in `fit.npz`. Only the first is used.

## 3. Networks (stage `run`, 16 windows of `lot2.json`, five sets)
REAL, FS, CUT, RECON, CUT_perm, CUT_next, CUT_perm_s, CUT_next_s. `answer`, `standin`, `recon` of `../S/structure.py`; REAL and FS of `../H/derived.py`.
Four identities on every window and set, 1e-5 nat: R = Q against REAL; R = F against FS; the plain coded forward of `../F/fixed.py` against REAL; its fixed sources against FS. `run` stops at the first miss and writes nothing.

J = (L_CUT - L_REAL) - (L_FS - L_RECON).

## 4. Part C (set `full`)
z = logits, f E^T with f the normed last state at the 256 scored positions. z_add = z_CUT + z_RECON - z_FS.
J = [L_CUT + L_RECON - L_FS - L_add] + [L_add - L_REAL]. First term: what the softmax and the KL make of logits that add. Second term: what the logits themselves do not add.
- **"Before the head" includes the last RMS norm.** The logits are linear in the normed state, not in the residual stream. A defect of additivity made by that norm counts in the second term.
- Stored at each position: L_add, KL(REAL || add), the defect |z_add - z_REAL| / |z_FS - z_REAL|, each difference centred over the vocabulary, and the two norms apart.
- **Memory.** Four normed states are kept, 256 x 1,024 numbers each (4 MB). Logits are formed for 64 positions at a time, about ten arrays of 64 x 151,936 float32, under .5 GB, then dropped. No logit is written.

## 5. Block-local sums (stage `fit`, 8 windows of `../G/fit_lot.json`)
As `../S/`: values at the clean point, changes under ISO_0.5 and NAT_0.5, same seeds, first position left out. 5 x 5 inner products of F, Q, CUT, CUT_perm, CUT_next. From them: |dR| / |dF|, the one-number gain, the cosines of dR with dF and with dQ. `fit` stops if the gains of Q or CUT are more than 1e-3 off `../S/fit.npz`. `run` reads the c_k in `fit.npz`, and nothing else from it.

## 6. Stages
| stage | content | seconds of lock, *estimated* |
|---|---|---|
| `build` | the builder's float pass, 32 calibration windows; writes `w/parts/` (1.4 GB) and `build.json` | 280 (cap 900) |
| `gate` | gate window of `../G/`, and the next one for the NAT direction | 85 (cap 280) |
| `fit` | 8 windows | 60 |
| `run` | 16 windows, 40 networks, 20 checks, part C | 340 |

Basis, *measured* in `../S/`: 212, 64, 54, 239 s. Memory: S used 10.4 GB with four models; five here, about 12.5 GB, *estimated*.
With c = 1 the gate requires the two scaled networks to equal the unscaled ones, 1e-6 nat on `full`. The c of its own window drive the 40 networks and are neither printed nor saved. The gate prints and saves gaps, sizes, times, and "finite or not" for each network. It never prints a loss, a distance or J.

## 7. Files written
`confirm.npz`: by window, set, network and position, KL to the original, top-1, cross-entropy, KL(REAL || X), top-1 with REAL; part C; the four identities; sizes read on the weights in use; the seed, the kept neurons and the c_k; share of the coder's score held by each structure; hashes of code, build and lot. `fit.npz`: section 5 and the c_k. The random bases are not stored: seed and rule give them back.
