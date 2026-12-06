# v0.1.4: Inkling 2 Mini in three sizes, and the Mac catches up

The notes of the release, as published on 2026-12-06.

Inkling 2 Mini now comes in three sizes, 7.14, 7.75 and 8.15 GB, in one Hub repository. Four larger sizes, 9 to
17 GB, are coming soon.

```bash
curl -fsSL https://github.com/pjmalandrino/llvq-tetra/releases/latest/download/install.sh | sh
llvq run inkling2:mini        # LLVQ_S, 8.15 GB, the default, unchanged
llvq run inkling2:mini-xs     # 7.75 GB
llvq run inkling2:mini-xxs    # 7.14 GB
```

## The sizes of Inkling 2 Mini

| name | size | download | top-1 agreement with the native model | state |
|---|---|---|---|---|
| `inkling2:mini-xxs` | LLVQ_XXS | 7.14 GB | 86.93 % | available, runs as LLVQ_S |
| `inkling2:mini-xs` | LLVQ_XS | 7.75 GB | 88.17 % | available, runs as LLVQ_S |
| `inkling2:mini` | LLVQ_S | 8.15 GB | 88.66 % | available, the default, unchanged |
| `inkling2:mini-m` | LLVQ_M | 9.02 GB | 89.64 % | coming soon |
| `inkling2:mini-l` | LLVQ_L | 11.47 GB | 92.34 % | coming soon |
| `inkling2:mini-xl` | LLVQ_XL | 13.66 GB | 94.42 % | coming soon |
| `inkling2:mini-xxl` | LLVQ_XXL | 16.88 GB | 98.28 % | coming soon |

The agreement is *measured* on 2026-12-05 in a reference forward pass on WikiText-2 test, 16,376 positions, not
through this runtime. It is not a task score.

- **LLVQ_XS and LLVQ_XXS** code attention matrices that LLVQ_S keeps in 16 bits. The runtime decodes them once at
  load, so only the download is smaller: the memory once loaded is that of LLVQ_S.
- **LLVQ_M to LLVQ_XXL are coming soon.** They hand some expert layers back as 4-bit integers or in the native
  form, and no kernel reads those two forms yet: the runtime decodes them on the host, one expert at a time. This
  release can already pull them by name and each answers, but at 0.45 to 3.7 tok/s on an NVIDIA L4, where LLVQ_S
  reads 36 (*measured* 2026-12-06, one short prompt each). They are not ready to use, and they become available
  when a kernel reads those layers.
- Each size is pulled into its own directory, so the layers two sizes share are downloaded once per size pulled.

## Since v0.1.3

- **Inkling 2 Mini on Apple Silicon is served by the runtime.** 30.1 tok/s after a 32-token prompt on an M3 Max
  with 64 GB, *measured* 2026-11-26. The Apple Silicon archive of v0.1.3 had not served a model.
- **A prefix cache on disk**, on by default on Metal and on the CPU for Inkling 2 Mini. A new session over a static
  block of 8,704 tokens gets its first token after 3.9 s instead of 155 to 202 s (Metal, *measured* 2026-11-26).
  On a CPU, a restarted server answers a 2,316-token prompt after 20.3 s against 141.0 s cold.
- **A prompt already held is answered with no read**: 0.16 s to the first token against 2.69 s for an 8,791-token
  prompt sent again (Metal, *measured*).
- **Qwen3 4B, 8B and 14B on Metal use the grouped attention.** The 4B's first token after a 4,096-token prompt
  falls from 67.9 to 35.2 s (*measured* 2026-11-26). The tokens are the same.
- **A client that stops reading no longer holds the engine.** It gets `LLVQ_SEND_TIMEOUT`, 60 s by default, then
  is treated as gone.
- A Tetra file loads faster on the host; nothing a kernel computes changed.

## What was checked

*Measured* on 2026-12-06, on the archives of this release:

- **NVIDIA.** Installed by `install.sh` on an L4, on a machine with no CUDA toolkit and no compiler. LLVQ_S was
  pulled with no token in 23 s and answered; the server passed its 13 checks, tool calls and an 8,791-token prompt
  included. The card held 7,786 MiB after the load and 11,210 MiB after the long prompt.
- **CPU, Linux x86_64.** Installed on 8 virtual cores of an AMD EPYC 7R13. It served Inkling 2 Mini LLVQ_S, Qwen3
  4B and Qwen3 8B, and each answered.
- **Apple Silicon.** On an M3 Max it pulled and served LLVQ_S, LLVQ_XS and LLVQ_M, and each answered.

## Limits

- The Linux arm64 and macOS Intel archives build and start; they have not served a model.
- On NVIDIA, the six sizes other than LLVQ_S were served by a build of this code from our own image, before two
  refusals were added at load, not by this archive. On a CPU, only LLVQ_S ran.
- Only LLVQ_S was scored through this runtime, on any backend.
- LLVQ_M, LLVQ_L, LLVQ_XL and LLVQ_XXL decode their 4-bit and native layers on the host and are slow: 3.7, 0.9, 0.5
  and 0.45 tok/s on an L4 with 8 vCPU, 5.6, 1.3, 0.7 and 0.6 on an M3 Max (*measured*, one short prompt each).
- A CPU archive refuses LLVQ_XXL, which carries no 4-bit tables.
- No Windows build.

## Archives

| system | archive |
|---|---|
| Linux x86_64, NVIDIA | `llvq-0.1.4-linux-x86_64-cuda.tar.gz` |
| Linux x86_64, no NVIDIA card | `llvq-0.1.4-linux-x86_64-cpu.tar.gz` |
| Linux arm64 | `llvq-0.1.4-linux-arm64-cpu.tar.gz` |
| macOS, Apple Silicon | `llvq-0.1.4-macos-arm64-metal.tar.gz` |
| macOS, Intel | `llvq-0.1.4-macos-x86_64-cpu.tar.gz` |

The binaries were built by the workflow `llvq archives` from commit `a86f2ddadbc5`.
