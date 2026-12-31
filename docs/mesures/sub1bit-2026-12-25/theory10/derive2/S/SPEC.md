# Is the lost answer of a coded block the answer of what the coder removed? (prepared 2026-12-31). NOT sealed, no stage launched

Labels: *measured* on the real model, *computed* on a toy or read from files, *estimated* never run.

## 1. What a coded group is in this container
Container `../N/w/q_n0.5`, written on 2026-12-28 by `../../mask/build_sub1.py q 0.5 neurons` (`../../mask/main.sh`, `con q 0.5`; log `../../mask/log/build_q_n0.5.log`). That script subclasses `Map` of `ops/sub1bit/carto.py` (worktree `sub1bit`) and saves the weights in place of reading a KL. `e1/keep.sh` only copied the result; no code of `e1/` built it. Below, `carto`, `sandbox`, `neurons`, `metric`, `factor_duel` are files of `ops/sub1bit/`.

**Common to all groups.** One group at a time, inside the ORIGINAL model, on the original stream (`carto:483-493`). Calibration: 32 WikiText-2 TRAIN windows of 2,048 tokens, the first 32 of `default_rng(0).permutation` (`carto:425-426`). Target of every solve: the group's original output, each token weighted by 1 / |stream after the group|^2. No training of any kind. Budget: the bits of rank-r products at .5 b/w (`carto:264-287`).

**MLP: 696 whole neurons of 3,072. The other 2,376 are gone.**
1. *Choice.* Score of neuron i = |down_i|^2 x mean of (activation_i / |stream|)^2, positions 1 onward; the 696 largest (`carto:583-587`, count `carto:286`).
2. *Before the quantizer.* Rows of `gate` and `up`: the original's (`neurons:c_lrn`, branch `else`, rank 0). Columns of `down`: **re-fitted** in closed form on the 32 windows, ridge towards the original of .01 of the mean diagonal (`carto:499-512`, called at `601`). The inputs of that solve are the activations of the ALREADY CODED gate and up.
3. *Quantizer.* `matquant --arm tetra`, 48-bit words of 24 weights, plus one f16 scale a row (`neurons:c_lrn`, `code(KEEP, ...)`).
4. *Read on the files* (indices only): 28 blocks of 28 have exactly 696 rows of `gate`, 696 rows of `up` and 696 columns of `down` that are not zero, the same indices in the three.

**Attention: all 16 heads and all channels stay. Each matrix becomes a product of low rank.** Ranks q / k / v / o = 168 / 120 / 120 / 168 (build log, `sandbox:budget_rank`), for shapes 2,048 x 1,024, 1,024 x 1,024, 1,024 x 1,024, 1,024 x 2,048. The log line "heads [..]" describes the `heads` container, which was NOT built (`build_sub1.py`, `attn`).
1. *Subspace.* The r leading left singular vectors P_r of W Hd^(1/2), then P_r P_r^T W: the best rank-r approximation of W under the metric Hd (`factor_duel:Mat.spectrum`, `balanced`; `sandbox:c_lr_mq`). Hd = derived input metric + .01 of its mean diagonal (`metric:231-284`). q and k carry row weights and v a 128 x 128 gauge a k/v head, undone on o (`carto:616-625`).
2. *Quantizer.* The right factor is coded first (`tetrak10`, 44 bits for 24 weights), the left factor re-fitted on the coded right one, coded, then rescaled a row at a time (`sandbox:c_lr_mq`).
3. *Order and re-fit.* q, k, v come from the original weights with no re-fit. **o is re-fitted** in closed form as `down`, given the coded q, k, v, and then cut to rank 168 (`carto:648-655`).

**Left out.** The attention of block 0 is group 0: coded in the container, never used here. `curv.load_anchor` rescales v and o by one number a head; the function does not change.

**Certain and uncertain.** Rules, counts, settings and the `matquant` hash are read in the code, `run.json` and the log. The builder's files have not changed since 25 December, by git and by date; the sha256 of `matquant` today is that of `run.json`. Not known until the stage `build` runs: that this machine gives back the same weights. That stage codes block 1 again and compares.

## 2. The stand-ins
| name | MLP | attention |
|---|---|---|
| **CUT** | original gate, up and down, restricted to the 696 kept neurons | q, k, v and **the original o**, each cut to the coder's rank **in the coder's own metric**: P_r P_r^T W |
| **REFIT** | the same, with `down` re-fitted | the same q, k, v, with o re-fitted and then cut |

No quantization in either.
- **Choice made for the attention.** "The original restricted to the coder's structure" has no unique meaning there. I take the truncated SVD at the coder's rank in the coder's metric, not in the plain Frobenius norm: this is the cut the coder makes before its quantizer. The metric for o is the second moment of its input given the cut q, k, v. A plain truncated SVD would be another stand-in. It is not run.
- **REFIT exists.** It is the builder's own "float" kind (`carto:326-333`, the coder replaced by the identity). `build_float.py` calls the builder's code for it and changes no line of it.
- **REFIT is not exactly the coder's intermediate state.** In the container, `down` and `o` were solved given CODED gate, up, q, k, v; here given uncoded ones.
- CUT and REFIT differ only in `down` and `o`.
- **RECON**, the complement: dR_k = dF_k - (dCUT_k - dQ_k). It loses only what is lost INSIDE the kept structure, by re-fit and quantization. Exactly: dF - dQ = (dF - dCUT) + (dCUT - dQ) = structure + reconstruction.
- **CUT_g**: dR_k = (1 + c_k) dCUT_k, c_k = <Q_k(h*) - CUT_k(h*), CUT_k(h*)> / <CUT_k(h*), CUT_k(h*)>, 8 fit windows, first position left out. c_1 = 0: group 1 reads a clean stream.

## 3. Networks (stage `run`, 16 windows of `../N/lot.json`, the five sets of `../H/`)
Coded groups: h_{k+1} = h + F_k(h*_k) + E_k(h*_k) + [R_k(h) - R_k(h*_k)]. Groups outside the set are original. The first position is restored after every group.

**Every network keeps the same clean-stream error E_k(h*_k) of the real coded group; only the answer to damage, R_k(h) - R_k(h*_k), changes from one network to the next.**

| network | R_k |
|---|---|
| REAL_c, FS_c | Q_k; F_k. The functions of `../H/derived.py` |
| CUT, REFIT, CUT_g | section 2 |
| RECON | F_k + Q_k - CUT_k |

`struct.npz`, by window, set and network: KL to the original, top-1, cross-entropy, KL(REAL_c || X), top-1 with REAL_c, at each position; check columns; sha256 of the inputs. Also, never logged:
- `road`: along each REAL_c trajectory, for each coded group, the 4 x 4 inner products of dF, dQ, dCUT, dREFIT under that trajectory's damage. All the sums of the split (three squares, the cross sum, three products with dF) are exact combinations of them, and the reader forms them.
- `size`: along REAL_c and FS_c, median over positions of |h - h*| / |h*| and |h| / |h*| at the input of every group. FS_c's is read on the pass R = F.

## 4. Stages and cost
| stage | content | seconds of lock, *estimated* |
|---|---|---|
| `build` | `build_float.py`: the builder's float pass on its own 32 windows, block 1 coded again. Writes `w/parts/` (1 GB) and `build.json`. **Added stage, before the gate** | 250 (cap 900) |
| `gate` | 1 FIT window (that of G and H), a second one for the NAT direction | 100 (cap 280) |
| `fit` | 8 windows of `../G/fit_lot.json`: clean point, ISO_0.5 and NAT_0.5 of H, same seeds | 70 |
| `run` | 16 lot windows; 30 networks, 10 checks, the sums along 5 trajectories | 300 |

Basis: H's gate gave .17 s a network and window; the build log gave 4.7 s a block outside the coding.
**Why `build` is apart.** The gate must check the weights of all 28 blocks and run every network to the end. The builder's pass alone would take most of its 280 s. `build` opens no lot window and no fit window (asserted), reads no loss, and prints residuals of construction only.

`fit.npz`: 4 x 4 inner products a window, probe and group; gains against F (as in H); share 1 - |dQ - dR|^2 / |dQ|^2; c. `fit` stops if the coded gains are more than 1e-3 off those of `../H/fit.npz`.

## 5. Identities
1. REAL_c and FS_c are those of `../H/derived.npz`: every window, five sets, 1e-5 nat. `run` stops at the first miss and writes nothing.
2. R = Q gives REAL_c and R = F gives FS_c, by the code of the new networks.
3. If the coded group IS the cut group: CUT = REAL_c, RECON = FS_c, c = 0. If the cut group is the original: CUT = FS_c, RECON = REAL_c.
4. Structure of CUT and REFIT: same kept neurons as the coded model, kept weights equal to the original's, zeros elsewhere; same ranks; truncations equal to P P^T W by a second route (blocks 1, 14, 27, in `build`).

## 6. File names
`structure.py`, not `struct.py`: a file of that name hides Python's own module `struct`, and numpy and torch then fail to import. The array is `struct.npz` as asked.
