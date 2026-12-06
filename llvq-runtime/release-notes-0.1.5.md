# v0.1.5: Inkling 2 Mini in three sizes

The notes of the release, as published on 2026-12-06.

Inkling 2 Mini, a 26.4-billion-parameter mixture of experts, in three sizes from 7.14 to 8.15 GB. LLVQ_S is the
default and the size we evaluated. This release serves the three sizes it runs at full speed, and nothing else.

```bash
curl -fsSL https://github.com/pjmalandrino/llvq-tetra/releases/latest/download/install.sh | sh
llvq run inkling2:mini        # LLVQ_S, 8.15 GB, the default
llvq run inkling2:mini-xs     # LLVQ_XS, 7.75 GB
llvq run inkling2:mini-xxs    # LLVQ_XXS, 7.14 GB, the smallest
```

## The three sizes

| name | size | download | bits per parameter | top-1 agreement with the native model |
|---|---|---|---|---|
| `inkling2:mini` | LLVQ_S, the default | 8.15 GB | 2.50 | 88.66 % |
| `inkling2:mini-xs` | LLVQ_XS | 7.75 GB | 2.38 | 88.17 % |
| `inkling2:mini-xxs` | LLVQ_XXS | 7.14 GB | 2.19 | 86.93 % |

- The agreement is how often a size picks the same next token as the native model. It is *measured* on 2026-12-05
  in a reference forward pass on WikiText-2 test, 16,376 positions, not through this runtime. It is not a task
  score.
- Bits per parameter are a download's bytes over the 26.07 billion parameters of the text model, tables included.
- LLVQ_S is the file of the earlier releases, unchanged. LLVQ_XS and LLVQ_XXS also code attention matrices that
  LLVQ_S keeps in 16 bits. The runtime decodes them once at load, so only the download is smaller.
- The three run alike. On an NVIDIA L4 each decodes at 36 tok/s after a short prompt and holds 7,756 MiB of card
  memory after the load (*measured* 2026-12-06, one run a size, a build of this runtime).
- Each size is pulled into its own directory, so the layers two sizes share are downloaded once per size pulled.

The [model card](https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra) has the figures measured on LLVQ_S,
memory on long prompts, speed on other cards and GSM8K, and the comparison with other 2-bit files of the same
model. Those were not measured on LLVQ_XXS or LLVQ_XS.

## Coming soon: LLVQ_M to LLVQ_XXL

Four larger sizes exist as files in the same repository, from 9.02 to 16.88 GB, with a measured agreement of
89.64 to 98.28 %. They keep some layers of experts as 4-bit integers or in the native form, and no kernel of this
runtime reads those two forms yet. Decoded on the host instead, they answer at 0.45 to 3.7 tok/s on an L4, where
LLVQ_S reads 36 (*measured* 2026-12-06).

That is not usable, so this release does not offer them: `llvq pull inkling2:mini-m` answers that the size is
coming soon and downloads nothing. They come back when a kernel reads those layers.

## Since v0.1.4

- `inkling2:mini-m`, `mini-l`, `mini-xl` and `mini-xxl` are refused by name as coming soon. v0.1.4 pulled them and
  ran them slowly. A copy already pulled with v0.1.4 stays in the store and is still served.
- Nothing else in the runtime changed. What v0.1.4 brought since v0.1.3 is in
  [its notes](https://github.com/pjmalandrino/llvq-tetra/releases/tag/v0.1.4): Inkling 2 Mini served on Apple
  Silicon, a prefix cache on disk, the grouped attention for Qwen3 on Metal.

## What was checked

*Measured* on 2026-12-06, on the archives of this release, one run each:

- **NVIDIA, on LLVQ_S, the default.** Installed by `install.sh` on an L4, on a machine with no CUDA toolkit and no
  compiler. LLVQ_S was pulled with no token in 21 s and `llvq run` answered. The server passed its 13 checks:
  chat, stream, tool calls on both APIs, and an 8,791-token prompt, whose first token came after 82.2 s and after
  0.09 s when sent again. The card held 7,786 MiB after the load and 11,146 MiB after that prompt.
- **NVIDIA, on LLVQ_XXS.** The same installation and the same checks: 12 of 13. It was pulled in 16 s, the first
  token of the long prompt came after 80.2 s, and the card held 11,338 MiB after it. The check it missed is a
  follow-up question after the long prompt, capped at 256 new tokens: LLVQ_XXS reasoned to the right answer and
  reached the cap before writing it. LLVQ_S answers that question in 76 tokens.
- **The names coming soon.** `llvq pull inkling2:mini-m` was refused at once and nothing was downloaded.
- **CPU, Linux x86_64.** Installed on 8 virtual cores of an AMD EPYC 7R13. It served Inkling 2 Mini LLVQ_S, Qwen3
  4B and Qwen3 8B, and each answered.
- **Apple Silicon.** The archive starts and refuses the names coming soon. It has not served a model: the archive
  of v0.1.4, which differs by those four names, served LLVQ_S, LLVQ_XS and LLVQ_M on an M3 Max.

## Limits

- LLVQ_XXS is the smallest size and the least close to the native model: 86.93 % agreement against 88.66 % for
  LLVQ_S, and the follow-up above. It has no GSM8K score. LLVQ_S costs 1 GB more and is closer to the native
  model.
- Only LLVQ_S was scored through this runtime, on any backend. On a CPU, only LLVQ_S ran.
- The Linux arm64 and macOS Intel archives build and start; they have not served a model.
- On a CPU, Inkling 2 Mini is slow: LLVQ_S decoded at 4.24 tok/s on 8 virtual cores of an EPYC 7R13 (*measured*
  2026-11-25).
- No Windows build.

## Archives

| system | archive |
|---|---|
| Linux x86_64, NVIDIA | `llvq-0.1.5-linux-x86_64-cuda.tar.gz` |
| Linux x86_64, no NVIDIA card | `llvq-0.1.5-linux-x86_64-cpu.tar.gz` |
| Linux arm64 | `llvq-0.1.5-linux-arm64-cpu.tar.gz` |
| macOS, Apple Silicon | `llvq-0.1.5-macos-arm64-metal.tar.gz` |
| macOS, Intel | `llvq-0.1.5-macos-x86_64-cpu.tar.gz` |

The binaries were built by the workflow `llvq archives` from commit `d0a023a9a5c2`.
