# v0.1.6: Inkling 2 Mini answers faster on NVIDIA, with the same answers

The notes of the release, as published on 2026-12-14.

On an NVIDIA card, `llvq serve` now decodes Inkling 2 Mini LLVQ_S several tokens a step, by a speculative loop. A
greedy answer (temperature 0) is the same answer the plain loop gives. An answer at a temperature above 0 follows
the same distribution as the plain sampler's. The loop needs a small draft head, so `inkling2:mini` now downloads
8.78 GB instead of 8.15, of which 0.64 GB is that head.

**Only LLVQ_S gets the loop in this release.** LLVQ_XS and LLVQ_XXS keep the plain loop: their file lists do not
include the draft head, and the loop was measured on LLVQ_S only. On a Mac and on a CPU nothing uses the head.

```bash
curl -fsSL https://github.com/pjmalandrino/llvq-tetra/releases/latest/download/install.sh | sh
llvq run inkling2:mini        # LLVQ_S, 8.78 GB, the default; the speculative loop on an NVIDIA card
llvq run inkling2:mini-xs     # LLVQ_XS, 7.75 GB, the plain loop
llvq run inkling2:mini-xxs    # LLVQ_XXS, 7.14 GB, the smallest, the plain loop
```

**Already pulled LLVQ_S with an earlier release?** Your copy is still served, on the plain loop: the server's log
says the loop is off because the files name no draft head. To get the loop, remove it and pull again:

```bash
llvq rm inkling2:mini && llvq pull inkling2:mini
```

The new file list is pulled into a new directory, so all 8.78 GB download again; nothing is reused from the old
copy. `llvq pull` without `llvq rm` also works, but leaves the old 8.15 GB on disk.

## How fast, *measured*

Decode speed in tok/s on reasoning / code / chat / an edit, batch 1, two held-out prompts a kind, 200 new tokens.
The TypeScript edit runs uncapped at temperature 0 and capped at 600 tokens at temperature 1.0.

| | greedy, T 0 | plain loop, same job | sampled, T 1.0 | plain sampler, same job | peak memory |
|---|---|---|---|---|---|
| NVIDIA L4, 24 GB | 64.31 / 56.46 / 45.85 / 85.03 | 40.19 / 40.47 / 40.47 / 36.05 | 51.67 / 48.23 / 43.71 / 60.22 | 38.94 / 39.08 / 39.07 / 36.45 | 9.61 GiB |
| NVIDIA L40S | 150.04 / 106.38 / 99.87 / 200.08 | 77.55 / 77.97 / 77.94 / not run | 100.34 / 91.79 / 82.34 / 106.02 | 75.88 / 76.17 / 75.94 / 71.84 | 9.92 GiB |

- L4: exactly what this release serves by default (job 6b1f72b3, 2026-12-14), midpoint of 2 rounds; every greedy
  answer equal to the plain server's
  ([inkling-l4-arrival](https://github.com/pjmalandrino/llvq-tetra/blob/main/docs/mesures/inkling-l4-arrival-2026-12-14.txt)).
  The L4 is the rentable card closest to a 16 GB consumer card.
- L40S, temperature 0: job 6b1ef82b, median of 3 rounds, measured before two of today's defaults, the experts lead
  and the quad attention; no L40S figure exists with them
  ([inkling-pass](https://github.com/pjmalandrino/llvq-tetra/blob/main/docs/mesures/inkling-pass-2026-12-13.txt)).
- L40S, temperature 1.0: job 6b1f0229, median of 3 rounds, measured before the fused commit, the experts lead and
  the quad attention became defaults; peak 9.89 GiB
  ([inkling-headq](https://github.com/pjmalandrino/llvq-tetra/blob/main/docs/mesures/inkling-headq-2026-12-13.txt)).
- The two cards are not to be divided by one another. The draft head and the loop's buffers cost about 0.8 GiB of
  peak card memory on the L4 (9.61 GiB against 8.82 for the plain server).
- A `seed` reproduces a sampled answer on one machine. Across machines it is not claimed.

## What else changes on an NVIDIA card

On CUDA, LLVQ_S, with or without `--speculative off`, now reads the attention weights in int8 (groups of 64) instead
of BF16, and reads them four weight rows at a time. Every Inkling 2 Mini load on CUDA decodes each routed expert once
for all the tokens that use it.

- **The int8 attention is not bit for bit with BF16.** Against BF16 on an L40S, 26 of 30 answers differ, the KL is
  0.000780 and the top-1 token agrees 297 times of 300; on a Mac its WikiText-2 perplexity reads +0.0121 %. It is
  served under the project's tolerance for attention forms that are not bit for bit, a paired WikiText-2 perplexity
  within ±0.12 %
  ([inkling-serve-q8](https://github.com/pjmalandrino/llvq-tetra/blob/main/docs/mesures/inkling-serve-q8-2026-12-13.txt)).
  So answers on CUDA are not bit for bit those of v0.1.5. It also holds 0.6 GB less on the card.
- LLVQ_XS and LLVQ_XXS keep the BF16 attention of v0.1.5: they code attention matrices, and the int8 attention was
  measured on LLVQ_S only. `--attn-q8 on` reads theirs in int8, a combination nobody has measured. Their one new
  default is the experts lead, which keeps every bit; no card job has compared their answers with v0.1.5's.
- The experts lead and the quad attention give the same bits as the kernels before them.

To get v0.1.5's path back on CUDA:

```bash
llvq serve --speculative off --attn-q8 off --experts-lead off --attn-quad off
```

Each switch also works alone. `--speculative off` alone keeps the plain loop with the int8 attention. The L4's
"plain loop" column above is that, with the experts lead and the quad attention off.

## On a Mac and on a CPU

- **Apple Silicon.** No speculative loop: on Metal a verify pass costs more than it saves. The server decodes with
  the one-row speedups of 2026-12-11, which keep every bit: 33.80 / 34.79 / 35.20 / 28.92 tok/s greedy on an M3 Max,
  in a peak of 14.20 GB for the process, *measured* through `llvq serve --local`
  ([inkling-mac-serve](https://github.com/pjmalandrino/llvq-tetra/blob/main/docs/mesures/inkling-mac-serve-2026-12-13.txt)).
  The attention stays BF16. No figure of v0.1.5 was taken the same way, so no ratio is given.
- **CPU.** Unchanged: the plain loop, BF16 attention.

## What was checked

The released archives were installed as a stranger would, on 2026-12-14, in images that carry none of our tools.

- **NVIDIA L4** (job 6b1fe051, archive `linux-x86_64-cuda`, `inkling2:mini` pulled from the Hub): the server loads the draft head and runs the speculative loop with no fallback line; 6 of 6 greedy answers, thinking and content, equal those of a server started with `--speculative off`; load, chat, streaming, tool calls, a prompt of 8,791 tokens and the version string pass. 16 correctness checks of 17 pass. The one that fails is a fault of the check, not of the server: it asked for exactly one "speculative: on" line in the log, and the log holds two because the test loads the model under two names; both lines say on. The prereg is left as stamped and the deviation is written beside it.
- Read during that test, one round, **not a benchmark**: reasoning 66.14 tok/s against 44.76 with `--speculative off`, code 58.75 against 45.13, chat 47.01 against 37.84.
- **CPU** (job 6b1fe051…5bea, archive `linux-x86_64-cpu`): installs, reports 0.1.6, pulls `inkling2:mini` (8.78 GB) and answers on the plain loop; Qwen3 4B and 8B pull and answer.

## Limits

- The speculative loop runs on CUDA only, and only for LLVQ_S.
- Verify passes of up to 16 rows exist behind `--rows-max 16`. They are not served: their measurement ran without
  the experts lead and the quad attention, which have no 16-row kernels yet, and the server refuses the three
  together.
- LLVQ_M to LLVQ_XXL are still coming soon, refused by name.
- No Windows archive. The workspace builds on Windows and passes CI there (the CPU binary, on a runner with no
  GPU); a Windows user builds from source. The CUDA build on Windows has not run.
- Only LLVQ_S was scored through this runtime. Nothing here is a new quality score.

## Archives

| system | archive |
|---|---|
| Linux x86_64, NVIDIA | `llvq-0.1.6-linux-x86_64-cuda.tar.gz` |
| Linux x86_64, no NVIDIA card | `llvq-0.1.6-linux-x86_64-cpu.tar.gz` |
| Linux arm64 | `llvq-0.1.6-linux-arm64-cpu.tar.gz` |
| macOS, Apple Silicon | `llvq-0.1.6-macos-arm64-metal.tar.gz` |
| macOS, Intel | `llvq-0.1.6-macos-x86_64-cpu.tar.gz` |

The binaries were built by the workflow `llvq archives` from commit `fe02ad240ce40abe263ef17593d570adac97b628`.
