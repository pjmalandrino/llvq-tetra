# Prereg: the seven sizes of Inkling 2 Mini pulled by name and served on one card (2026-12-06)

## Object

`ops/jobs/inkling-range-card.sh`, one job on an L4 (Ada, sm_89, the generation of the RTX 4060 Ti; 24 GB where
that card has 16; 8 vCPU, 30 GB of host memory). Image `hf.co/spaces/Pier-Jean/llvq-runner-cuda`, rebuilt from the
branch `mesures/inkling-courbe-2026-12-05` at the commit the job prints. The `llvq` of that image is version 0.1.4
in the sources; no release carries it yet.

The seven names are entries of `llvq-runtime/library.json` at commit `39ff9a81`, all in
`Pier-Jean/Inkling-2-Mini-LLVQ-Tetra`. Each pins an index by its sha256:

| name | size | index sha256 |
|---|---|---|
| `inkling2:mini-xxs` | LLVQ_XXS, 7.14 GB | `619a8f1ff0152c871c2f9716edbc3d68033d4bce15205145db4d73ce9fe41ef1` |
| `inkling2:mini-xs` | LLVQ_XS, 7.75 GB | `3304bf62b86d7be3bdd75df5f8ab1dfdec0e43a2919e0de863f5884dfbc8be18` |
| `inkling2:mini` | LLVQ_S, 8.15 GB | `1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3` |
| `inkling2:mini-m` | LLVQ_M, 9.02 GB | `e9bb68135cb6eabd7f90ab1e6616acc46f59ef627d27475894874b2522b27dd7` |
| `inkling2:mini-l` | LLVQ_L, 11.47 GB | `30d2af5104daed61a20f4ebb4323e773113fc9e6ff27387f2e7d109b67abd976` |
| `inkling2:mini-xl` | LLVQ_XL, 13.66 GB | `f4913f75fa23b686d6de982dc320c81912d6361720081a0591444d4ed4d5d1c5` |
| `inkling2:mini-xxl` | LLVQ_XXL, 16.88 GB | `616f7552a68fcc245c9d1d885d72ba0a64f83804ba3cd62392372a810ea2d69c` |

Only LLVQ_S has run on an NVIDIA card. LLVQ_XXS and LLVQ_XS decode coded attention matrices at load. LLVQ_M to
LLVQ_XXL read some expert layers as 4-bit integers or in the native form through a reference path that decodes on
the host, one expert at a time; that path was compiled for CUDA and never run on it.

## What is done, per size, in the order of the table

1. `llvq pull inkling2:<name>`, with no token needed.
2. `llvq serve` started for this size alone, then an empty `/api/chat` that loads the model.
3. One `/api/chat`, not streamed, temperature 0, at most 256 new tokens: "What is the capital of France? Answer
   with one word."
4. For LLVQ_XXS, LLVQ_XS, LLVQ_S and LLVQ_M only, one more, at most 400 new tokens: "A train leaves at 9:40 and
   arrives at 13:05. How long is the trip? Answer in one short sentence."
5. The server is stopped and the model deleted from the job's disk.

Before the first size: `oracle Qwen/Qwen3-0.6B 64 cuda` must print MATCH.

## Criterion

A size PASSES when its pull exits 0, its load answers HTTP 200 with `done_reason` `load`, `/api/ps` gives the model
as `ready` on `cuda`, and the answer of step 3 is HTTP 200, `done_reason` `stop`, with "paris" in its content.
Anything else is a FAIL of that size and names the step. One size failing does not stop the next.

Read and reported, with no gate: the seconds of the pull and of the load, nvidia-smi after the load and after the
answers, the peak resident memory of the server (`VmHWM`), the tokens per second of step 3 (`eval_count` over
`eval_duration`), and whether the answer of step 4 gives 3 hours and 25 minutes.

A size that fails is said on the Hub card and in the release notes not to run on an NVIDIA card. A fix followed
by a rerun is a retry with its own output directory, and this file is not edited.

## What this run does not say

It is not a quality score: one or two answers a size. It does not time a long prompt, and its rates come from one
generation of a few dozen tokens on a shared instance.

## Signed predictions

- LLVQ_S passes: 0.9. LLVQ_XXS and LLVQ_XS both pass: 0.8.
- The four sizes from LLVQ_M to LLVQ_XXL all pass: 0.45. The likeliest failure is a device or dtype mismatch in
  the native or int4 path on CUDA (0.3), then the host or the card running out of memory on LLVQ_XL or LLVQ_XXL
  (0.1), then a timeout of step 3 at 30 minutes (0.1).
- nvidia-smi after the load: 7.5 to 8.1 GiB as nvidia-smi prints MiB for LLVQ_XXS, LLVQ_XS and LLVQ_S (7,786 MiB
  for LLVQ_S on 2026-11-24). Lower for the four others, since the layers handed back stay on the host: 6.5 to 7.8
  for LLVQ_M, 3.5 to 6.5 for LLVQ_L, 2.5 to 5.5 for LLVQ_XL, 3.5 to 7.5 for LLVQ_XXL, whose two tables are BF16.
- Tokens per second of step 3: 20 to 45 for the three small sizes; 0.5 to 4 for LLVQ_M; 0.15 to 1 for LLVQ_L;
  0.08 to 0.6 for LLVQ_XL and for LLVQ_XXL. On the M3 Max the four gave 5.6, 1.3, 0.7 and 0.6.
- The pulls: 50 to 120 s for the three small sizes, up to 5 minutes for LLVQ_XXL.

## Cost

35 to 70 minutes of an L4 at $0.80 an hour, $0.47 to $0.93, *estimated*; the 90-minute timeout caps it at $1.20.
Card spend on this model before it: $8.88 of $25, the sum of the 40 Inkling card rows of `docs/data/jobs.csv`,
*computed*.
