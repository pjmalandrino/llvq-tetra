# What the CPU checks showed (2026-12-31). No stage was launched on real weights, the GPU was not used

**State.** Code ready for `build` and `gate`, both run by the main session. `LINES.md` and `SEAL.sha256` do not exist. No window of either lot went through a model. `draw_lot2.py` read token ids only.

## 1. Checks
*Computed*, CPU, `dry_cpu.txt` and `read_confirm_synth.txt`. The losses of the toys say nothing about the real model.

| check | result |
|---|---|
| float64 toy, coded = CUT, 8 toys x 5 sets | CUT = REAL, RECON = FS, J = 0, z_add = z_REAL: worst 8.3e-15 |
| the split of J against the losses of the networks, by slices | closes to 2.2e-15 nat at the worst position |
| toy coder that keeps the high-energy neurons | CUT_perm farther from REAL in 8 toys of 8, D ratio 6.7 to 24; the same on the loss |
| tiny random Qwen3 coded by the real builder, stage `build` | CUT comes back at 0; score and decomposition are the coder's (first neurons identical, projection within 9e-8) |
| `build` on another calibration text | fails, as wanted |
| gate on that model | passes; R = Q within 5e-8 nat, R = F at 0 |
| a group forgotten; a row of CUT_perm lost | both caught |
| fit, run, reader, end to end | V0 holds; identities within 2e-7 nat |
| the same with coded = CUT | CUT = REAL and J = 0 within 2.5e-7 nat (float32); A2 PREDICTS, A2c COMPOSES |
| `../S/fit.npz` moved; an identity off | `fit` stops; `run` stops; nothing is written |
| scaled stand-ins, planted: CUT_perm and CUT_next = CUT times .5 and .25 | c = 2 and 4 to 2e-16; the scaled ones equal CUT within 3.2e-7 nat in the five sets |
| scaled stand-ins with c = 1, gate | equal to the unscaled ones, 0 nat |
| reader | 23 planted cases, 10 edges, the planted half of J: all right |
| launcher | refuses `gate` without `build.json`, `run` without `fit.npz`, `fit` and `run` without a seal |

## 2. Choices and departures
1. **The lot rule excludes 128 more chunks** than `../G/draw_fit.py`: the calibration of the .970 b/w build. It costs nothing here and lets the lot serve there.
2. **CUT_perm's subspace is uniform in the output space R^n.** For q this space is twice as wide as the image of the matrix (SPEC section 2).
3. The networks read CUT from `../S/w/parts/`. The rebuilt CUT is only compared.
4. `run` needs `fit.npz`, for the c_k. If `fit` stops, nothing else is run.
5. In the gate, float32 checks on part C have 1e-4 nat at a position and 1e-5 on the closure. The planted J has 1e-5: it sums four losses.
6. Two identities more than asked in `run`: the modes of `../F/fixed.py`.
7. The reader also prints the cosines of each answer with the original's and with the coded one's.

8. **CUT_perm_s and CUT_next_s were added** on the main session's request, before any stage. SPEC section 2, lines B3 and B4.

## 3. Commands
```
cd /Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/V
nohup ./run_v.sh build gate > gate.out 2>&1 &
# read log/build.log and log/gate.log, edit LINES-DRAFT.md into LINES.md, then seal
T=/Users/pjmalandrino/llvq-sub1bit-runs/theory10
shasum -a 256 LINES.md SPEC.md confirm.py read_confirm.py run_v.sh draw_lot2.py lot2.json build.json gate.pass $T/derive2/S/{structure.py,build_float.py,build.json,fit.npz} $T/derive2/H/derived.py $T/derive2/G/{gain.py,fit_lot.json} $T/derive2/F/fixed.py $T/derive2/L/{level.py,jets.py,quad.py} $T/derive2/N/lot.json $T/frozen/frozen.py $T/curv/curv.py > SEAL.sha256
nohup ./run_v.sh fit run > main.out 2>&1 &
/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python -B read_confirm.py
```
An edit of `confirm.py` voids `gate.pass`. It voids `build.json` only if it touches the builder's part.

## 4. Open risks
1. `build` must give back the parts of `../S/` within 1e-6. S's own rebuild of block 1 was exact, so this is expected, not tested on 27 blocks.
2. **B1 and B2 mix direction and amplitude** (LINES-DRAFT). B3 and B4 match the amplitude, under NAT_0.5 only. A large c, or one that moves much under ISO_0.5, weakens them.
3. q_proj and k_proj are followed by a norm a head. A random subspace there changes the direction of the queries and not their length.
4. The disk has 18 GB free; `w/parts` takes 1.4 GB.

## 5. Scoping note, from reading code and files only: `../F/` and `../S/` on the .970 b/w container
**The object.** `autoquant/sub1/build/gate/uniform28`, untrained, built by `recipe_alloc.py --channels`. *Read on the files*: in every block 1,464 neurons of 3,072; q and k as products of rank 336 and 240; v and o reduced to 480 value channels of 1,024 (480 rows of v, 960 columns of o). The four norms I opened (blocks 0, 1, 5, 27) are the original's.

**Loader.** `recon/block_NN.safetensors` holds dense matrices under plain names. A `load_anchor` of about 15 lines copies the seven matrices into `L.cod`. Two things are new against the .5 container:
- **The stored first position.** From block 3 on, the recipe replaces the key and value of position 0 by stored vectors (`sink/sink_NN.npz`, `sink.py:install`). `../F/` and `../S/` already restore the state of position 0 after every group, but `raw` must also put these two vectors in, or the coded group is not the recipe's.
- The attention of block 0 is coded. It can stay out, as here.

**What CUT means there.**
- MLP: the same definition, 1,464 neurons, indices read in the files.
- v and o: a clean definition exists. Turn each value head by the stored `T` (`channels/channels_NN.npz`), keep the 480 rows, turn back: original v and o restricted to the coder's channels. No calibration pass.
- q and k: the coder's metric is not stored, and it was taken on the COMPRESSED prefix. Two routes. (a) Project the original on the column span of the coded matrix, read by an SVD: no pass, but the span carries the quantizer's error. (b) Run the recipe again to block 28 with a hook that saves its metric: exact, and as long as the build.
- CUT_next stays possible: 2 x 1,464 neurons fit in 3,072, 2 x 336 and 2 x 240 fit in 1,024; for the channels only 544 are left of 1,024, enough for 480.

**Validity.** The container was coded block after block on the damaged stream; E_k(h*_k) on the clean stream is still defined and the identities still hold. `../N/lot.json` and `../G/fit_lot.json` each share one chunk with its 128 calibration chunks. `lot2.json` shares none. No stored REAL or FS exists there: validity rests on identities, as in this run.

**Work, *estimated*.** `../F/`: the loader, the two stored vectors and their gate; about 1 minute of card. `../S/` with route (a): the CUT for channels and spans, a new gate; about 6 minutes of card. Route (b) adds about 37 minutes, the time between the first and last block files of the build.
