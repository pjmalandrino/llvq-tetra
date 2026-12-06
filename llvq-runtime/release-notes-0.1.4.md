# v0.1.4: Inkling 2 Mini in seven sizes, and the Mac catches up

Draft of the release notes. Not published. The lines marked TO CHECK wait for the runs named in the last section.

Inkling 2 Mini now comes in seven sizes, from 7 to 17 GB, all in one Hub repository.

```bash
curl -fsSL https://github.com/pjmalandrino/llvq-tetra/releases/latest/download/install.sh | sh
llvq run inkling2:mini        # LLVQ_S, 8.15 GB, the default, unchanged
llvq run inkling2:mini-xs     # 7.75 GB
llvq run inkling2:mini-xxs    # 7.14 GB
```

## The sizes of Inkling 2 Mini

| name | size | download | top-1 agreement with the native model | how it runs |
|---|---|---|---|---|
| `inkling2:mini-xxs` | LLVQ_XXS | 7.14 GB | 86.93 % | as LLVQ_S |
| `inkling2:mini-xs` | LLVQ_XS | 7.75 GB | 88.17 % | as LLVQ_S |
| `inkling2:mini` | LLVQ_S | 8.15 GB | 88.66 % | the served path, unchanged |
| `inkling2:mini-m` | LLVQ_M | 9.02 GB | 89.64 % | reference path, slow |
| `inkling2:mini-l` | LLVQ_L | 11.47 GB | 92.34 % | reference path, slow |
| `inkling2:mini-xl` | LLVQ_XL | 13.66 GB | 94.42 % | reference path, slow |
| `inkling2:mini-xxl` | LLVQ_XXL | 16.88 GB | 98.28 % | reference path, slow |

The agreement is *measured* on 2026-12-05 in a reference forward pass on WikiText-2 test, 16,376 positions, not
through this runtime. It is not a task score.

- **LLVQ_XS and LLVQ_XXS** code attention matrices that LLVQ_S keeps in 16 bits. The runtime decodes them once at
  load, so only the download is smaller: the memory once loaded is that of LLVQ_S.
- **LLVQ_M to LLVQ_XXL** hand some expert layers back as 4-bit integers or in the native form. No kernel reads
  those two forms yet: the runtime decodes them on the host, one expert at a time. On an Apple M3 Max, one prompt,
  after the first token, *measured* 2026-12-06: LLVQ_M 5.6 tok/s, LLVQ_L 1.3, LLVQ_XL 0.7, LLVQ_XXL 0.6. They are
  published so the range exists as files; they are not yet a way to get a faster or a practical model.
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

## Limits

- TO CHECK. Which archives of this release served a model, and on what machine. Checked so far: an Apple Silicon
  archive built on an M3 Max from the sources, not by the workflow, pulled LLVQ_S, LLVQ_M and LLVQ_XXL from the Hub
  with no token and answered one prompt with each (2026-12-06). LLVQ_S gave the 215 tokens the build of the day
  before gave.
- Only LLVQ_S was scored through this runtime, on any backend. The six other sizes loaded and answered on Metal
  and on an NVIDIA L4 (2026-12-06, the `llvq` of our image, not an archive of this release); none of them ran on a
  CPU.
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

TO CHECK. The binaries were built by the workflow `llvq archives` from commit `<commit>`.

## What is left before this is a release

1. The branch is pushed and merged into `main`; the workflow `llvq archives` builds the five archives.
2. The Apple Silicon archive the workflow built is installed on a Mac and serves LLVQ_S, LLVQ_XS and LLVQ_M pulled
   from the Hub. Done on 2026-12-06 with an archive built on the Mac, for LLVQ_S, LLVQ_M and LLVQ_XXL.
3. The NVIDIA archive is installed on an L4 as a stranger would (`ops/jobs/inkling-install-card.sh`, about $0.20,
   *estimated*) and the CPU archive on a CPU instance (`ops/jobs/llvq-cpu-install.sh`, about $0.01).
4. The release is created with its tag, and the Hub card's sentence on "the next release" names v0.1.4.

The full suite ran on the Mac on 2026-12-06 (`cargo test --release --no-fail-fast -- --include-ignored`): 1,758
tests passed and 5 failed.

- `inkling_expert_files`: the refusal of an int4 layer named a different expert from one run to the next. Fixed,
  and the case passed 60 runs of 60.
- `inkling_coded_attention`: wanted `LLVQ_INKLING_SLIM`. Given the slim checkpoint, it passes.
- `perfbench` `digests_match_the_scorecard`: red on `main` too. Apple's `cos` is one ulp off glibc's on some
  inputs of the rotation's random draw. The test pins one value a system; fixed.
- `capture_before_cpu` refused a golden that exists. It now checks it bit for bit; fixed.
- `inkling_cpu_prefix_real` wants the real model on a CPU (`INKLING_DIR`). Not run.

A review of the branch on 2026-12-06 found no blocker. Two refusals were added after it: a coded attention record
of an unknown layer or a wrong shape, and a stray tensor in a native layer file. The published files pass both, and
a build of the corrected code served LLVQ_XXS and LLVQ_M pulled from the Hub on an M3 Max.
