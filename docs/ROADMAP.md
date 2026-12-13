# Roadmap

What comes next, with its gate and its cost. State as of 2026-11-07. Where things stand is in [`ETAT.md`](ETAT.md),
the rules in [`METHODE.md`](METHODE.md). The quality leads of September are listed in
[`ROADMAP-QUALITY.md`](ROADMAP-QUALITY.md).

Rule 1 applies to every item: no run starts or stops, and no structural decision is taken, without an explicit go,
with the cost announced before and the running total after.

## 1. Starting point

The three sealed files are served by 4E v9 on CUDA at 221.5, 142.5 and 86.3 tok/s, the 4B with the chain prefill
since 2026-11-15, and the 4B by MLX on the Mac
([`ETAT.md`](ETAT.md) §2). They score 4.76, 4.21 and 2.46 MMLU points below 4-bit AWQ for 45 to 52 % of its bits per
parameter.

An A/B that recalibrates is read against the draw's noise, 5.2 % of perplexity and 2.92 pp of MMLU. An A/B on one file
is read against 0.43 pp and 0.12 %.

## 2. Next, in order

### 2.1 Throughput: speculative decoding and batching

At the bit, the 4B tops out near 235 to 258 tok/s at the door (*estimated*, [`plan-300.md`](plan-300.md) §6b). Past
that, two levers change what a launch does rather than how fast it does it.

- **Speculative decoding: the verify gate is met, the memory is the price.** A tree pass verifies 16 rows for 1.73
  tokens of 4E, an extra row under 0.02 of a token (*measured*,
  [verify-tree-n11](mesures/verify-tree-n11-2026-11-10.txt)); the gate was 0.2. With the DFlash drafter the loop
  decodes GSM8K-200 at x2.30 and chat at x1.09 of 4E, for 5.41 GB against 2.01 (*measured*,
  [spec-loop-sp8](mesures/spec-loop-sp8-2026-11-11.txt), [spec-mem-m3](mesures/spec-mem-m3-2026-11-11.txt)).
  Operator, 2026-11-11: set aside as a fast profile, built when wanted; the default stays at 2.73 b/param.
- **Batching.** Decode several sequences per pass: the bytes are read once for all of them. vLLM's AWQ 4B reaches
  5,129 tok/s in aggregate at batch 32 on the L40S (*measured*, branch `claude/batching-eca5f1`, job 6aef873c).
  Our batched decode and its continuous batching in `llvq serve` are on main since 2026-11-09, licensed and not served by default. **Gate**: each sequence returns
  its batch-1 tokens, or a stated tolerance; aggregate tok/s against AWQ at the same batch.

### 2.2 Score the served object

**Gate**: the census through the kernel lands within the paired bar of the dense reconstruction, or the paper's
tables move. **Cost**: about $20 by the mixed route, $70 for the full census at three sizes (*estimated*).

Every MMLU we report is read on the dense reconstruction with f16 tables. The one census through the kernel, on an
older 4B object, read 55.66 against 55.52 dense, McNemar p = 0.25 (*measured*,
[f1e-census](mesures/f1e-census-2026-09-11.txt)). `ppl` does not read `LLVQ_CONFIG` yet, so code comes first.

### 2.3 A full GSM8K census under 4E

**Gate**: paired against the expanded census, as the grouped census was. **Cost**: about $2 at 4B (the grouped census
cost $2.02), more at 8B and 14B.

### 2.4 `down_proj` instead of `o_proj` in int4, at 4B and 14B

**Gate**: the paired gain against the shipped file clears 0.43 pp. **Cost**: about $2 a size, no encoding.

At 8B, `down_proj` of layers 10 to 26 scored 0.77 points better [0.26, 1.28] than `o_proj` plus `down_proj`, with
fewer bytes (*measured*, [sealed-8b-27](mesures/sealed-8b-27-2026-09-24.txt)). At 4B all of `down_proj` would go over
b_max, at 3.2286 b/param (*measured*, [q5-alloc-int4](mesures/q5-alloc-int4-2026-09-16.txt)), so the split needs
choosing.

### 2.5 A second calibration draw per size

**Gate**: the three levels move by less than 2.92 pp. **Cost**: one encode and one row-scale training a size; the 14B
took $15.35 and $9.78 (*measured*, `docs/data/jobs.csv`). The 4B and 8B encode on the Mac at $0.

### 2.6 A consumer GPU

**Gate**: written before the run. On the A100 the served files lost to vLLM's FP16 (*measured*,
[a100](mesures/a100-2026-10-06.txt)). A consumer card is GDDR like the L40S, with less compute. **Cost**: under the
A100 run's $3.04 (*estimated*).

### 2.7 An int8 KV cache, for memory

**Gate**: its own prereg, because it moves the logits: the near-tie texts, GSM8K-200 and the prefill path, on the
form that frees the f16 cache, written on 2026-11-15 as a NOT SERVED config (prereg draft
`proofs/preregistration-kv8-memory-2026-11-15-DRAFT.md`). **Cost**: about $1.66 (*estimated*).

An int8 cache holds the ±0.12 % tolerance at 8,192 on the 4B and takes the cache from 1.21 to 0.64 GB there; int4
keys fail the tolerance (*measured* and *computed*,
[kv-ladder](mesures/recherche-debit-kv-ladder-2026-11-14.txt)). It is a memory lead only. Read by 4E it decodes
x1.011 of v9 at 8,192 and x0.967 at 5 tokens (*measured*,
[recherche-debit-kv8-local](mesures/recherche-debit-kv8-local-2026-11-15.txt)), so the estimate of
[`plan-300.md`](plan-300.md) §7, a smaller cache reaching 300 tok/s at that context, does not hold.

### 2.8 Metal speed

The MLX door serves the 4B; its own speed is not measured yet, and the door holds q and k words twice (about 0.12 GB).
The Rust Metal path decodes 52.1 tok/s under a form `served.rs` accepts; its 65.5 tok/s arm uses the grouped form,
which Metal refuses. The MLX prototype decodes 93.9 (*measured*, [metal-nuit](mesures/metal-nuit-2026-11-06.txt)). The steps are in [`plan-metal-debit.md`](plan-metal-debit.md) §4.
**Cost**: $0, local.

### 2.9 `transformers` upstream

**Gate**: the maintainers accept or refuse the method in tree. **Cost**: $0. `llvq-tetra` 0.1.0 is on PyPI. The issue
and the PR go together, from a fork; the drafts are in `upstream/transformers-llvq-tetra/`
([`plan-transformers.md`](plan-transformers.md)).

### 2.10 Inkling 2 Mini throughput on CUDA, after the speculative server

The speculative server decodes the plain server's answers x1.210 to x2.644 faster on an L40S, on the wide rows
kernels with the greedy pick on the card, over the int8 attention, on by default on CUDA on this branch (*measured*,
[inkling-rows](mesures/inkling-rows-2026-12-13.txt); [`ETAT.md`](ETAT.md) §2, and §5 where keeping the int8 default
is open). The leads below remain, each off by default until its gate passes. The costs are *estimated* from the
jobs of 2026-12-13, about 29 minutes billed for $0.87 on an L40S, and from the leads' study (`docs/archive/runtime-optimisation-2026-12-12.md`).

- **The fused commit.** A verify pass commits its kept rows in 192 small launches, about 0.6 ms a pass (*estimated*,
  prereg of [inkling-rows](mesures/inkling-rows-2026-12-13.txt)); one kernel would do it. **Gate**: the commit check
  bit identical at every row count, then a server A/B with no kind under x0.99 and two at x1.01 or more. **Cost**: a
  day of code, one L40S job under $1.
- **The pack kernels of the rows pass.** `attn-dense-pack-rows` and `attn-dense-pack-gate-rows` take 0.67 to 0.68 ms
  of a 1- or 2-row pass in the kernel census of the same journal (*measured* under per-kernel events). **Gate** and
  **cost**: as the fused commit, in the same job.
- **A stopping rule on another signal than a threshold.** The auto rule stops drafting at a draft under 0.8
  calibrated probability; pricing a plain step better did not pay served (D12), and DFlash2 lost to the same rule
  (D9). **Gate**: a replay by `ops/inkling/spec_sim.py` on a trace with the drafter's probabilities that moves two
  kinds by x1.02 or more, then a server A/B of two servers an arm. **Cost**: $0 for the replay, one L40S job under $1.
- **16-row passes for edits.** A pass holds at most 8 rows today, so a copy of the prompt verifies at most 7 drafts
  however long the copied run is. **Gate**: the rows kernels at 16 rows bit identical to the one-row reference, then the edit served x1.05 or
  more with no other kind under x0.99. **Cost**: one to two days of code, one L40S job under $1.
- **The server's excess a pass.** The code gap between the server and `inkrun` is mostly another text, because
  `inkrun` read the BF16 embedding (CERVEAU D17); the rest is at most 1.36 ms a pass of the server's own, not
  attributed. **Gate**: one `inkrun` run in the served form (`card_inkrun_served`) whose plain tokens equal the
  plain server's, then the server's ratio against that run's names the excess a pass. **Cost**: about $0.30 on one
  card (*estimated*, [N10 journal](mesures/inkling-n10-server-vs-inkrun-2026-12-13.txt)).
- **The prefix cache on CUDA** (lead 5 of the study). Off on CUDA, where it has not run. **Gate**: cold, saved and
  loaded reads give the same answer, as on the Mac, and the first token after a long static block falls; then the
  default on CUDA is the operator's word. **Cost**: half a day of code, one L4 job of about $0.15 (*estimated*).
- **The drafter's O(context) copies** (lead 9). Two copies of the drafter's cache a pass, 25.4 MB at 2,000 positions.
  **Gate**: the drafter's own bits equal the old path's, the tokens equal, and the auto loop x1.01 or more at a long
  prompt. **Cost**: one day of code, one L4 job of about $0.15 (*estimated*).
- **Speculative sampling, what remains.** Sampled answers go through the loop since the job of
  [inkling-sampling](mesures/inkling-sampling-2026-12-13.txt): x1.044 to x2.006 over one step a token with the head,
  but x0.67 to x0.94 of the greedy server, from fewer tokens a pass and a pass 0.7 ms dearer plus 1.68 ms a head
  draft (*computed*, same journal).
  - Acceptance on the device. Done in part by job 6b1f0229 ([inkling-headq](mesures/inkling-headq-2026-12-13.txt)):
    the head's q on the card x1.067 to x1.144 (proposed, the operator decides), the rows' p on the card x0.994 to
    x1.034 (off). Next: no row of logits back to the host, the residual and the final draw on the card, behind a lever
    off by default, with its L4 job prepared and not launched (`ops/jobs/inkling-sampled2.sh`). **Gate**: its prereg;
    the timed phases bound what is left at 1.6 to 1.7 ms a pass over greedy, about x1.07 to x1.09 at most
    (*estimated*, D22). **Cost**: one L4 job of about $0.60 (*estimated*).
  - `top_k` and the repetition and presence penalties, applied to p and q alike. **Gate**: the engine's
    distribution tests at each setting. **Cost**: a day of code, $0.
  - A stopping rule fitted for sampling: TUNED was calibrated on greedy text, and the sampled head keeps 0.58 to 0.80
    of its drafts on reasoning, code and chat. **Gate**: as the stopping-rule lead above, on sampled traces.
  - More prompts and seeds, which the drafter decision of `ETAT.md` §5 needs: only code at T 0.7 separates DFlash2
    from the head. **Cost**: one L40S job under $1 (*estimated*).

### 2.11 Windows

Stage 1 is done: the code builds for Windows on paper, and nothing has run there. The CUDA gate is a cfg,
`llvq_cuda`, instead of `target_os = "linux"`; the system calls live in `llvq-platform`; the workspace, the CUDA half
included, type-checks for `x86_64-pc-windows-msvc` with zero clippy warnings; CI gained a `windows-latest` job and a
Windows type-check, neither run yet. The server refuses weights the card cannot hold before Windows spills them to
system memory, and opts out of power throttling ([`windows.md`](windows.md),
[journal](mesures/windows-stage1-2026-12-13.txt)).

| stage | content | gate | needs a Windows PC |
|---|---|---|---|
| 0 | WSL2 with the Linux archive ([`windows.md`](windows.md) §2) | `install.sh` passes, the 4B gives the Linux tokens | yes |
| 1 | `llvq_cuda` cfg, `llvq-platform`, CI, the Windows behaviours | type-checks for Windows, Linux and Mac unchanged; done 2026-12-13, the CI jobs' first run pending | no |
| 2 | native CUDA build, DLLs beside the exe, `oracle`, bit identity against Linux | the checklist of [`windows.md`](windows.md) §5, steps 2 to 7 | yes, sm_89 |
| 3 | speed against Linux on the same card, WDDM launch cost, spill, throttling | a prereg; steps 8 to 11 | yes |
| 4 | the zip, `install.ps1`, scoop and winget, signing | step 12 on a clean VM | yes |

**Cost**: $0 on the operator's own PC; under $20 of rented GPU time otherwise (*estimated*, study §6). Stage 3 may
show that WDDM launches need CUDA Graphs, which hard rule 3 keeps out of the core: that is an operator decision.

## 3. Debt

- `[workspace.lints.rust] unsafe_code = "forbid"` on the five core crates. `#![forbid]` in a `lib.rs` does not cover
  integration tests.
- No host compilation of the `.cuh` files by `clang++` in CI.
- Two timestamps no longer attest their file (2026-08-10 and 08-11, rewritten by `01fdbe6`), and
  `f5-graines-4b-2026-08-19.v1-l4x4.md.ots` has no `.md`. Nothing repairs this.
- Nine preregistrations have no `.ots`: 2026-08-13, `p2`, `p3` and `p4` of 08-14, `e1v-cuda` of 08-15, `awq-vllm` and
  `fusedrun14b` of 08-17, `variance-calibration` of 08-26 and `gain-mr-4b` of 09-16.
- `llvq-cuda/kernels/llvq_tetra48.cuh` line 85 says `n2 ≤ 432`; the bound is 416. Fixing it moves the served unit's
  digest, so it waits for the next kernel change.
- The HF bucket has never been inventoried (69 files, 46.7 GB on 2026-08-17).
- [`ETAT.md`](ETAT.md) is maintained by hand.
- No tag points at the deposited commit `e21a8bb`; `v0.0.1` points at its child `16c9c8b`.

## 4. On hold

- **MoE.** Qwen3-30B-A3B chosen, gpt-oss ruled out. A policy for experts below full rank is missing (*measured*,
  [moe-routing](mesures/moe-routing-gptoss20b-2026-08-12.txt)). About $1.4 to open, $69 to serve (*estimated*).
- **Olala v1.0 mini 7A1B.** OVH's 6.8 B MoE was read at $0 on 2026-11-25 and 11-26. A recipe at 2.61 b/param,
  2.21 GB, is *computed* and no file is encoded ([`plan-olala-mini.md`](plan-olala-mini.md)). Its first lot, the
  quality gate at $0, waits for the operator.
- **The 32B.** About $62 and 11.4 h on `rtx-pro-6000x2` to encode (*estimated*). The `rot_apply` wall is lifted
  (*measured*, [lot1](mesures/lot1-4b-2026-11-04.txt)). A gate on the 14B-to-32B gap comes first.
- **Inkling 2 Mini.** The window arm of its sliding layers, `--attn-window narrow` on the Mac, is built and off; serving
  it is owed a reading on CUDA and on the CPU, and the operator's word ([`ETAT.md`](ETAT.md) §5). The prefix cache is off
  on CUDA, where it has not run (`ETAT.md` §2). In the throughput plan, D8, D9, the D5 ring and P3 to P6 are not
  started, and the items with a price are listed and not scheduled
  ([`plan-debit-inkling2-mini.md`](plan-debit-inkling2-mini.md) §0 and §8). Not done on the published file: a run on a
  16 GB card, the vision tower and the multi-token-prediction head, a comparison with other 2-bit files through this
  engine ([Hub card](hub/inkling2-mini-tetra.md)).
- **Prefill by GEMM.** The 4B's first token at 8,192 takes 6.74 s under the served chain prefill (*measured*,
  [chain-prefill-served](mesures/chain-prefill-served-2026-11-15.txt)); the 8B and the 14B still prefill eagerly. Batched prefill moves the logits, so it needs
  the T8 band.

## 5. Decisions awaited

| decision | default if silent |
|---|---|
| a spend cap for the next campaign | no paid job |
| the served census, $20 or $70 | neither |
| the v9 config on the Hub's moving repository | not published |
| the Rust Metal door's grouped and kernel forms | refused |
| serving Inkling's window arm | off |
| the upstream `transformers` issue and PR | not posted |
| the next venue for paper 2 | preprint only |
| a harder reasoning test, about $3 to $5 at 4B | not done |
| `ots upgrade` after each new stamp | stamps sit un-upgraded |
| publishing the speculative server's form (wide rows, pick on the card) on `main` and the Hub | served on its branch only |
| the drafter of sampled answers: the head, DFlash2, or one per request by temperature | the head |
