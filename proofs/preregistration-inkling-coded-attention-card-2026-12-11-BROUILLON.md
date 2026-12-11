# Prereg: Inkling 2 Mini's coded attention read on the card, LLVQ_XXS and LLVQ_XS on an L4 (2026-12-11)

Status: DRAFT, not timestamped. Not to be run before the operator's go, a job script, and a timestamp.
Cost: about $0.45 *estimated*, hard cap 60 minutes ($0.80). Arithmetic: `l4x1` at $0.80/h (`FLAVORS` of
`ops/run.py`); 20 processes (4 arms, 5 rounds) of about 60 s each (a load of about 46 s on 2026-12-06, the prompt,
128 tokens at 36 to 60 tok/s), two pulls of about 90 s, the oracle and the card test, start-up: 30 to 35 minutes. Wave budget left: to be read from `docs/data/jobs.csv`
at the go.
Measured code: the commit of branch `worktree-agent-ac1dd22ea571e105a` that the job prints.

A timestamped prereg is no longer edited. A deviation is written in `<name>-ECARTS.md`.

## Question

Does reading the attention records on the card (`--attn-codes card`, `inkling::attn_coded`) make LLVQ_XXS and
LLVQ_XS decode faster on an L4 than today's path, which decodes the records to BF16 at load, and at what cost in
tokens, logits and card memory?
Today the three small sizes decode at the same 36 tok/s and hold the same 7,756 MiB (*measured*,
`docs/mesures/inkling-range-card-2026-12-06.txt`), because all three read attention in BF16. The answer decides
whether the coded path is proposed to the operator as the served path of those two sizes.

## Setup

One job on `l4x1`. Image `Pier-Jean/llvq-runner-cuda` rebuilt from the measured commit. The two sizes are pulled
by name (`llvq pull inkling2:mini-xxs`, `inkling2:mini-xs`), and `inkrun` reads the store's files: the checkpoint,
the expert layers, the int4 tables, and the record directory the runtime passes as `LoadOptions::attention`.

Four arms, one variable each (`--attn-codes`), everything else equal:

```
inkrun --config <cfg> --checkpoint <ckpt> --layers <layers> --tokens <tokens.json> --device cuda \
  --head int4 --head-table <unembed.q4g64.llvqraw> --glue fused --attn fused+scores \
  --attention <records dir> --attn-codes bf16|card --n 128 --logits-out <file> --out <report.json>
```

| arm | size | `--attn-codes` |
|---|---|---|
| XXS-old | LLVQ_XXS | `bf16` (today's path) |
| XXS-new | LLVQ_XXS | `card` |
| XS-old | LLVQ_XS | `bf16` |
| XS-new | LLVQ_XS | `card` |

Five rounds; in each round the four arms run in an order drawn from a seed the job prints. A round is one process
per arm: load, the prompt of `tokens.json`, 128 greedy tokens. The job script is to be written at the go; it reuses
the input checks of `ops/jobs/inkling-cuda-attn.sh`.

## Controls

1. `oracle Qwen/Qwen3-0.6B 64 cuda` prints MATCH before the first arm.
2. Each `-new` arm prints the load line `attention: ... matrices decoded from records ... read as card`, and the
   NVRTC line of the coded unit (`NVRTC coded attn unit: ... sha256 ...`) with the same sha256 in every round.
3. The test binary of `llvq-llm/tests/inkling_attn_coded_cuda.rs` passes on the same card before the arms: the
   int4 runs bit for bit, the lattice runs within 1e-3 of the largest output, the widening bit for bit. The image
   does not carry test binaries today: the job script builds it, or the image adds it to both lists of
   `ops/Dockerfile.cuda` and to `UPLOAD_ALLOW` of `ops/run.py` (the two traps of CLAUDE.md).
4. Every `-old` arm reproduces, token for token, its own tokens in every round, and the `-old` tok/s of LLVQ_XXS is
   within 33 to 40 (the 36.19 of 2026-12-06, on a shared instance).

If one fails, no number gets published.

## What gets published, and what does not get compared

Published, per arm: tok/s of the 128 tokens, median and range formed round by round; card memory from
`report.json` (`after_dense`, `after_resident`) and nvidia-smi after the load; the attention bytes the load reports
(`attention_matrix_bytes`); the prompt time. Per size, new against old: whether the 128 tokens are identical, the
first position where they differ, and the largest absolute logit difference over the positions before it.

Not compared: tok/s across sizes as a statement on the sizes' quality; anything against another card; the prompt
time as a TTFT of the runtime (the runtime does not carry this path).

## Decision rule

Gain G = median tok/s of `-new` over median tok/s of `-old`, per size; I = the tokens identical over 128.

| result for a size | reading |
|---|---|
| G >= 1.10 and I | the coded path is proposed to the operator for that size; quality is unchanged by construction for int4 and class B for lattice |
| G >= 1.10 and not I | the gain is real, the lattice drift reaches a token; a quality run (KL on the harness of 2026-11-22) is proposed before any serving decision |
| 0.97 <= G < 1.10 | no gain worth a path; the coded path stays NOT SERVED and the card memory is the only gain reported |
| G < 0.97 | the coded kernels are slower than BF16 on this card; the reason is looked for in `--kernel-times on` before any other run |
| otherwise | not settled, operator decision |

Three test values: G = 1.25 and I falls in row 1; G = 1.05 in row 3; G = 0.9 in row 4.

## Signed prediction

Bytes a token reads, *computed* from the shapes (40 sliding visits, 8 full; Tetra48 at 6 bytes a block of 24 plus
its row scales and rotation tables, int4 g128 at 4.25 bits):

| | attention read a token | attention on the card, 24 layers | token total at a short context |
|---|---|---|---|
| today (all three sizes) | 2.587 GB | 1.292 GB | 3.6 GB |
| LLVQ_XS, `card` | 1.795 GB | 0.896 GB | about 2.8 GB |
| LLVQ_XXS, `card` | 0.569 GB | 0.283 GB | about 1.6 GB |

Predictions:

- G for LLVQ_XXS: 1.25 to 1.8, median 1.45. G for LLVQ_XS: 1.05 to 1.35, median 1.15. Rationale: 36 tok/s at
  3.6 GB a token is 130 GB/s, under half of the L4's 300 GB/s, so a step is partly bound by launches and latency,
  not bytes; the fraction of time that scales with bytes is taken as one half to two thirds. Known flaw: the Tetra
  rows decode in the kernel (`tetra48_dot`) and rotate the input in shared memory first; if that block is compute
  bound on an L4, the lattice runs can be slower than their bytes say, which would hit LLVQ_XS hardest.
- Card memory after the load, new against old: lower by 0.35 to 0.45 GB for LLVQ_XS and 0.9 to 1.1 GB for
  LLVQ_XXS (the 0.396 and 1.009 GB of the table above, plus or minus the allocator).
- I for LLVQ_XXS and LLVQ_XS: identical over 128 tokens with probability 0.6 each. The int4 matrices are bit for bit;
  `wq_du` and `wk_dv` drift by about 4.5e-5 of `Σ|w x|` (*measured* on the host on synthetic records,
  `tests/inkling_attn_coded_host.rs`), and a near tie in the routing can turn that into another token.
- Largest absolute logit difference before the first differing token: 1e-3 to 5e-2.
- Prompt time, new against old: longer by 0 to 25 %. A prompt widens the lattice matrices from a host BF16 copy, about
  18.9 MB a visit for each several-row call, over PCIe.
