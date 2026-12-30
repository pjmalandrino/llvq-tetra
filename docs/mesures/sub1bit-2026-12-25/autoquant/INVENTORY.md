# INVENTORY: what exists for a per-matrix automatic allocation

**Superseded on lots, budgets and tests by `LINES.md` (2026-12-30).** Lots there: pilot = second halves of validation chunks 0 to 63; confirmation = second halves of chunks 64 to 127; no test split.


Read on 2026-12-30, 08:00 to 08:50. Nothing was run on a model. Product code and documents were read on `main`; the checkout sits on the older branch `debit-trims`.
Labels: *measured* (a log), *computed* (arithmetic on shapes or on logs), *estimated* (an extrapolation).
Path short names: `R` = `/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq`, `S` = `R/.claude/worktrees/sub1bit`, `L` = `/Users/pjmalandrino/llvq-sub1bit-runs`.

## 1. Verdict

- Python can already assign a format to each matrix, with the real Tetra encoder. The entry point is `S/ops/sub1bit/sandbox.py --spec-blocks`.
- The `.llvq` file can already hold any mix. Its kind tag is per record.
- The Rust encoder `smoke` cannot. Its int4 choice is per projection TYPE for the whole model.
- No per-matrix table of errors or damages exists for Tetra 2-bit or int4 on the 0.6B. No Hessian survives on disk.
- Four pieces are missing: an int4 g128 option in Python, a bench and byte accountant around them, the optimizer, and an allocation file in `smoke`.

## 2. Encoders that can be called per matrix

| option | entry point | granularity | served record exists | time per matrix, 0.6B | source |
|---|---|---|---|---|---|
| Tetra 48-bit word | `L/schur/matquant_pinned --arm tetra --in X.safetensors --out Y.safetensors` (weight + Hessian in, dense weights + bit sidecar out) | matrix | yes | 9.7 s at 4 threads, factorization included (*computed*: 67.6 s for the 7 matrices of block 0) | `L/P3.log` line 15 |
| Tetra, product path | `smoke ... tetra1 999 rot` | whole model, minus the types of `LLVQ_INT4_TYPES` | yes | 5.7 s at 12 threads, quantization phase only (*computed*: 794.3 s for 140 matrices) | `R` main, `docs/mesures/draft-0p6b-2026-11-07-brut/smoke.txt` |
| Tetra padded | `sandbox.py` compressor `mq:tetra:pad` | matrix | NO: the served reader has no padded record | as Tetra | `L/P3.log` |
| int4 g128, plain rounding (the served writer) | Rust `sealed::int4_record`, bin `int4swap`; Python twin `L/tetra4b/code/readq.py:91`, checked bit for bit on 16 of 16 records | matrix | yes | under a second (*estimated*; no log separates it) | journal 219 |
| int4 g128, GPTQ writer | `L/theory10/choice3q/gq.py`, `gptq(W, F, 4)` | matrix (function), whole model (driver) | not today: same rate and record shape, but its codes must be re-expressed as f16 scale and f16 bias | about .7 s (*computed* from the 3-bit run, 134 s for 189 matrices) | mtimes of `L/shuffle/w/q_g3i0` |
| GPTQ k bits, g128 | same file, any k | matrix | no reader for k other than 4 | as above | same |
| GPTQ 2 or 3 bits, g64 or g192 | `matquant --arm gptq2g192, gptq2g64, gptq3g64` | matrix | no | not found in a log | `S/llvq-llm/src/bin/matquant.rs` |
| f16 | `sandbox.py` compressor `fp` | matrix | NO: `CodeKind` holds Ball, Tetra and Int4G128 only | 0 | `llvq-artifact/src/format.rs:160` |
| Sub-1-bit containers (attention products, coded MLP neurons) | recipes behind `sandbox.py` `lr`, `lr2`, `tetrak0..10` | block group, not matrix | no | 1.2 s a matrix for the product coder (*computed*: 232.5 s for 196) | `A.log` |

Two consequences.
- Today's SERVABLE menu is exactly two options per matrix: Tetra or int4 g128. A third option (f16, 3 bits) is a format change with a kernel behind it.
- `matquant` is held bit-equal to the product block loop by `S/llvq-llm/tests/extq_equiv.rs`, when both receive the same Hessian. It writes dense weights, not `.llvq` codes. It is on branch `claude/brave-goldberg-req98w`, not on `main`.

**A lever found on the way.** The served int4 record is written by plain rounding, with no Hessian. On the 0.6B-Base bench, on one grid (groups of 128, asymmetric), the whole model at 4 bits reads a mean KL of .234 nat with rounding and .143 with GPTQ (*measured*: `L/origin/bias/RESULTS.md`; `L/unify3/F-threebits/gpu/table.csv`, arm `g4i0`). That is 39 % less (*computed*) at the same number of bits. Subtracting one mean vector a group instead gives .157, for .0021 b/w.

## 3. Served bytes

Authority: `llvq-bench --bin rtbits <sealed>`. It prints kernel b/weight, and whole-model b/param with the embedding table, the norms, the tails and the row scales.
The hand-made 0.6B file reads 2.6021 kernel b/weight and 3.0990 b/param with the int4 embedding, that is 230.9 MB (*measured* by `rtbits`; MB *computed*).

Per-matrix cost on the 0.6B, *computed* from the shapes (f16 tail, f16 row scale; script not kept):

| type, 28 of each | shape | Tetra bytes | b/w | int4 g128 bytes (4.25 b/w) | upgrade, whole type |
|---|---|---|---|---|---|
| q | 2048 x 1024 | 585,732 | 2.234 | 1,114,112 | 14.79 MB |
| k, v (each) | 1024 x 1024 | 292,868 | 2.234 | 557,056 | 7.40 MB |
| o | 1024 x 2048 | 540,676 | 2.063 | 1,114,112 | 16.06 MB |
| gate, up (each) | 3072 x 1024 | 878,596 | 2.234 | 1,671,168 | 22.19 MB |
| down | 1024 x 3072 | 788,484 | 2.005 | 1,671,168 | 24.72 MB |

- The embedding (int4 g64) and the norms are fixed at 87.6 MB, 38 % of the hand-made file.
- All Tetra: 206.9 MB, 2.777 b/param. All int4: 321.6 MB, 4.317 b/param. So the range an allocator can spend is 114.7 MB.
- v and o in int4 give 230.3 MB by this count, against 230.9 by `rtbits`. The gap is .573 MB: `rtbits` charges the 286,720 row scales at 32 bits (`rtbits.rs:392`), and my table charges 16.
- The tail (d_in mod 24 columns, kept f16) is why Tetra costs 2.234 on 1,024-column matrices.
- A built `rtbits` exists at `/Users/pjmalandrino/q8b-dclm-2026-09-21/bin/rtbits`. The accountant to build must reproduce `rtbits` to the byte on the hand-made file. This is a gate, not a detail.

## 4. What Rust can and cannot do per matrix

| capability | state | place on main |
|---|---|---|
| One artifact mixing Tetra and int4 record by record | YES | `llvq-artifact/src/format.rs` (v5, `CodeKind`) |
| Encode with a per-type mix | YES, `LLVQ_INT4_TYPES`, whole types | `calib.rs:1338-1360`, `artifact2.rs:288-305, 637-673` |
| Encode with a per-matrix mix | NO | the loop decides per matrix but compares only the short type name |
| Graft int4 after encoding, one type over one block window | YES, `int4swap in out "o_proj,down_proj@12-23"` | `sealed.rs:186-240` |
| Graft an arbitrary set of single matrices | YES by repeated passes `type@k-k`, one file per pass; not tested as such | same |
| Undo a graft, int4 back to Tetra | NO, the Tetra codes are gone | same |
| Downstream blocks calibrated on the chosen mix | only with `smoke`; a graft leaves the Tetra neighbours encoded against another prefix | `calib.rs` |
| Score a mix without building the file | YES, `LLVQ_RESTORE_Q4` / `LLVQ_RESTORE_F16`, same grammar | `mmlu`, `ppl` |
| Serve any mix on the fused 4E kernel | NO: v must be int4; o is int4 or Tetra; down is Tetra or int4 per layer; q, k, gate and up in int4 were not found in the loader | `persist4e_cuda.rs:888-918` |
| Serve any mix on the ordinary fused path | per record kind, so expected yes; not verified | `fused_cuda.rs`, `fused_metal.rs` |

**The fused kernel restricts which allocations keep the published speed.** An allocation that leaves a v_proj in Tetra, or puts a gate in int4, is served by the slower path until a kernel is written. No optimizer sees this unless it is a constraint.

## 5. What `sandbox.py` does

- It codes the model block by block, in stages {q, k, v}, {o}, {gate, up}, {down}, with Hessians read on the already coded prefix.
- `--spec "*=mq:tetra,o=fp"` sets a default; `--spec-blocks "0-2:*=mq:tetra:pad;27:o=fp"` overrides it by block and type. That is per-matrix allocation.
- It logs each matrix's error in the Hessian metric, and saves and reloads the coded weights (`--save-recon`, `--load-recon`).
- It has no int4 option, no KL on the lab's lots and no `.llvq` writer.
- Its `--eval-split` defaults to `test`. AutoQuant must never call it without `--eval-split validation`.
- `smoke` also scores WikiText-2 TEST at the end of a run (`docs/mesures/dclm-8b-2026-09-21-brut/run.log`, line `eval`). Its evaluation must be disabled or redirected before any AutoQuant use; whether `n_eval` 0 is accepted was not checked.

The KL bench is `L/theory10/choice2/choice2.py`: 55 groups (block 0's attention left original), windows of 1,024, one position in four, position 0 restored. Its unit is a GROUP. A per-matrix unit needs an adaptation.

## 6. Artifacts

**On disk and reusable**

| object | path | use |
|---|---|---|
| 0.6B instruct, hand-made sealed file | `/Users/pjmalandrino/q06b-tetra-2026-11-07/` | target only, never an optimizer input |
| 0.6B-Base, 0.6B, 1.7B-Base checkpoints | Hugging Face cache | yes |
| Token ids and teacher caches, 0.6B-Base; ids of 1.7B-Base | `L/cache/` | yes; 1,229 train and 128 validation chunks of 2,048 (*computed*); every first half of the validation chunks is already read |
| 0.6B-Base GPTQ 3 bits, independent, 28 blocks | `L/shuffle/w/q_g3i0` | a rival option at 3 bits |
| 0.6B-Base containers at 1.0 and .5 b/w | `L/theory7a/w/Q06`, `L/theory10/e1/keep/q_n0.5.tar.gz` | later, sub-1-bit levers |
| 1.7B-Base containers at 1.0 b/w | `L/Z0G_Q17_b1.0`, `L/Z0G_Q17_b1.0_g512k` | later |
| 4B artifact with Tetra + v int4, no training | `/Users/pjmalandrino/q4b-dclm-2026-09-18.llvq` | validation stage |
| Sealed 4B, 8B, 14B | `/Users/pjmalandrino/scelles-2026-10-04/`, `/Users/pjmalandrino/q8b-14b-sealed-2026-09-23/` | target only |
| dclm-edu, C4, WikiText-2, ARC, GSM8K | Hugging Face cache | yes |

**Deleted or never made**
- Every Hessian of the 0.6B (`L/cleanup-deleted-20261229.txt`).
- About 100 reconstruction folders of the 0.6B (`L/CLEANUP-2026-12-25.txt`).
- Tetra 2-bit or int4 weights of the 0.6B-Base, matrix by matrix: not found.
- Any Tetra 2-bit or int4 coding of the 1.7B: not found.
- Checkpoints of Qwen3-1.7B instruct, 4B, 8B and 14B are not in the cache. The 4B stage needs a download of about 8 GB (*estimated*), so a yes from the operator.
- Free disk: 42 GB (*measured*). One dense f16 option set of the 0.6B takes .88 GB (*computed*).

## 7. What must be built

These are my own working times (*estimated*), runs included. None is a matter of several days.

| piece | content | time |
|---|---|---|
| Python, option cache | one Hessian pass; every matrix coded under every option; hashes; sidecar bits | about 1 h, of which 32 min is the Tetra encode |
| Python, accountant | byte-equal to `rtbits` on the hand-made file | under 15 min |
| Python, per-matrix bench | KL, top-1, perplexity, bytes, clock, peak memory, on declared lots | about 30 min with its gates |
| Python, optimizer | opaque ids, knapsack, the arms of `DESIGN.md`, the blindness tests | about 30 min |
| Rust, allocation file in `smoke` | `LLVQ_ALLOC=<json>`: matrix name to format, refused beside `LLVQ_INT4_TYPES`; the branch of `calib.rs`; the checks of `artifact2.rs`; the resume test; mutants | about 1 h 30, mostly the release suite |
| Rust, GPTQ int4 writer | only if that lever wins on the 0.6B | about 1 h 30 |
| Fused 4E kernel for other mixes | not needed for quality; a separate speed project | not estimated |

The Rust pieces are not needed for the 0.6B mission. They are needed before the 4B stage, or for any sealed file.
