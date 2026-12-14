---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: quantized
language:
  - en
library_name: llvq
pipeline_tag: text-generation
inference: false
thumbnail: https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra-S/resolve/main/brand/social-card-1200x630.png
tags:
  - inkling
  - inkling-2
  - inkling-2-mini
  - thinking-machines
  - mixture-of-experts
  - moe
  - quantization
  - quantized
  - 2-bit
  - low-bit
  - tool-calling
  - openai-compatible
  - ollama-compatible
  - rust
  - cuda
  - leech-lattice
  - vector-quantization
  - llvq
  - tetra
---

<img src="https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra-S/resolve/main/brand/social-card-1200x630.png" alt="tetra: Leech-lattice quantized LLMs" width="600">

# Inkling 2 Mini LLVQ_S, 2-bit quantized in 8 GB: a 26.4B mixture of experts (LLVQ Tetra)

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), 26.4 billion parameters, with its 3,072
experts stored as Leech-lattice codes, 48 bits for a block of 24 weights. The weights stay compressed on the card:
one CUDA kernel decodes and multiplies them, and nothing is ever written out in full.

A 2-bit quantization of Thinking Machines' Inkling 2 Mini, 2.47 bits per parameter, 8.78 GB to download with the
0.64 GB draft head of its speculative loop. It is served by one command with an OpenAI-compatible API and tool calls.
On an NVIDIA L4, release v0.1.6 decodes it greedy at 45.85 to 85.03 tokens per second by a speculative loop whose
answers are the plain loop's, against 36.05 to 40.47 for the plain loop of the same job.

This repository is **LLVQ_S**, 8.78 GB with its draft head, the default and the size we evaluated: the files at the root, and what
every figure of this card measures unless a row says otherwise. The model comes in a range named by file size, and
two smaller downloads have their own repository:
[LLVQ_XS](https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra-XS), 7.75 GB, and
[LLVQ_XXS](https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra-XXS), 7.14 GB. They are the same model, a
little further from the native one. Their files are here too, in `LLVQ_XS/` and `LLVQ_XXS/`, where the released
runtimes read them. Four larger sizes, **LLVQ_M** to **LLVQ_XXL**, 9 to 17 GB, are **coming soon**: their files are
in this repository, and the engine does not run them at a usable speed yet. The range is
[listed below](#the-range-from-llvq_xxs-to-llvq_xxl).

This repository was named `Pier-Jean/Inkling-2-Mini-LLVQ-Tetra` until 2026-12-07. The old name redirects here, and
the released runtimes pull through it.

The Hub's badge on this page reads 0.7B params in F32 and BF16. It counts `model.safetensors` alone, the 683 million
parameters outside the experts, kept in 16 bits. The rest of the 26.4 billion are in `layers/` and `tables/`, formats
the Hub does not read.

**This is a preview.** It is text only: the vision tower is not in this repository. The files are the ones our
engine reads today, laid out as separate files. Every figure below is ours, measured on the date given, on one
card, batch 1. Nothing was trained: the codes come from a Hessian-weighted search over calibration text.

## Run it

Linux with an NVIDIA card of the RTX 40 generation or newer, driver 550 or newer. Nothing to compile and no CUDA
toolkit to install:

```bash
curl -fsSL https://github.com/pjmalandrino/llvq-tetra/releases/latest/download/install.sh | sh
llvq run inkling2:mini
```

Tested on 2026-12-14 with release v0.1.6 as a stranger would get it: on an NVIDIA L4, in a machine with no CUDA
toolkit and no compiler, the install command, an anonymous pull of 8.78 GB and `llvq run` answered. The server ran
the speculative loop with the draft head, and its 6 greedy answers equal those of `--speculative off`. Load, chat,
streaming, tool calls and a prompt of 8,791 tokens passed. One check failed by its own fault: it wanted one
"speculative: on" line, and the test loads the model under two names, so the log holds two, both on.

From release v0.1.6, on an NVIDIA card, `llvq serve` decodes LLVQ_S by a speculative loop
([below](#speculative-decoding-from-release-v016)); LLVQ_XS and LLVQ_XXS keep the plain loop. A copy of LLVQ_S
pulled with an earlier release has no draft head and is served on the plain loop: `llvq rm inkling2:mini` and pull
it again, 8.78 GB.

`llvq run inkling2:mini` is LLVQ_S, the default. `inkling2:mini-xs` is LLVQ_XS and `inkling2:mini-xxs` is
LLVQ_XXS, the smallest. The two smaller names need release v0.1.4 or later of the runtime; release v0.1.3 and the
ones before it do not know them and do not read their files. The sizes above LLVQ_S are coming soon, and the runtime refuses their
names from release v0.1.5.

Other models of the same method, Qwen3 4B, 8B and 14B, are in the
[LLVQ Tetra - Qwen](https://huggingface.co/collections/Pier-Jean/llvq-tetra-qwen) collection.

`llvq serve` exposes the same model on an OpenAI-compatible route and an Ollama-compatible one, with tool calls.
The model writes a reasoning block before it answers, including at the lowest reasoning effort, so give it room:
an answer capped at a few dozen tokens can be all reasoning.

## Size

| | bytes | bits per parameter |
|---|---|---|
| LLVQ_S, this repository | 8.15 GB | 2.47, *computed* |
| the draft head of the speculative loop, `mtp.safetensors` and its config | 0.64 GB | not a part of the model |
| what `llvq pull inkling2:mini` downloads from release v0.1.6 | 8.78 GB | |
| the native model, text and vision | 19.53 GB | 5.92, *computed* |

The first upload of this repository was 10.0 GB: its checkpoint carried a 16-bit copy of the input and output
tables, 1.85 GB, that the engine never reads. It was removed on 2026-11-24, and the engine was run on the result.
Release v0.1.0 of the runtime still pulls the first upload, by its pinned revision; later releases pull this one.
Bits per parameter count the whole text model, tables included.

## Memory and speed

*Measured* 2026-11-23 and 2026-11-24, one card, batch 1, the fused stack, the plain loop of release v0.1.5 with
the attention in 16 bits.

| | NVIDIA L40S | NVIDIA L4 |
|---|---|---|
| decode after a 32-token prompt | 72.2 tok/s | 36.9 tok/s |
| decode after a 9,000-token prompt | 62.1 tok/s | 31.2 tok/s |
| card memory after load | 8.39 GB | 8.13 GB |
| peak card memory reading a 9,000-token prompt | 12.0 GB | 11.5 GB |
| time to read a 9,000-token prompt | 23.9 s | 77.1 s |
| first token after a 32-token prompt | 0.76 s | not measured |

On an Apple M-series Mac through Metal: 27.7 tok/s after a short prompt, *measured* 2026-11-23.

A follow-up turn of a conversation reuses what the cache holds: 20 new tokens after 8,791 cached ones are read in
0.36 s on the L40S. The first read of a long prompt is the slow part, and it is what we are working on.

The numbers of the two cards are not to be divided by one another, and neither is comparable to a figure another
engine reports on another card.

## Speculative decoding, from release v0.1.6

On an NVIDIA card `llvq serve` decodes LLVQ_S several tokens a step: drafts from the model's own draft head and from
copies of the context, verified in one pass of up to 8 rows. A greedy answer is the plain loop's answer, and an answer
at a temperature above 0 follows the plain sampler's distribution. The draft head is `mtp.safetensors`, 635,801,416
bytes, the block drafter of [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
licence apache-2.0, kept in 16 bits, with its shape in `mtp-config.json`. Both sit at the root of this repository
since revision `a51a4a90`, and the index LLVQ_S pins lists them. LLVQ_XS and LLVQ_XXS do not list them: the loop was
measured on LLVQ_S only.

Decode speed in tok/s on reasoning / code / chat / an edit, batch 1, two held-out prompts a kind, 200 new tokens, the
edit uncapped at temperature 0 and capped at 600 tokens at 1.0, *measured*:

| | greedy, T 0 | plain loop, same job | sampled, T 1.0 | plain sampler, same job | peak memory |
|---|---|---|---|---|---|
| NVIDIA L4, 24 GB | 64.31 / 56.46 / 45.85 / 85.03 | 40.19 / 40.47 / 40.47 / 36.05 | 51.67 / 48.23 / 43.71 / 60.22 | 38.94 / 39.08 / 39.07 / 36.45 | 9.61 GiB |
| NVIDIA L40S | 150.04 / 106.38 / 99.87 / 200.08 | 77.55 / 77.97 / 77.94 / not run | 100.34 / 91.79 / 82.34 / 106.02 | 75.88 / 76.17 / 75.94 / 71.84 | 9.92 GiB |

- L4: what release v0.1.6 serves by default, 2026-12-14, midpoint of 2 rounds, every greedy answer equal to the plain
  server's.
- L40S: median of 3 rounds, measured before two of the release's defaults (the experts lead and the quad attention)
  at temperature 0, and before three of them (the fused commit too) at 1.0. No L40S figure exists with them.
- The two cards are not to be divided by one another. A seed reproduces a sampled answer on one machine.
- On CUDA LLVQ_S, the plain loop included, reads the attention in int8 from release v0.1.6. It is not bit for bit
  with 16 bits: against it 26 of 30 answers differ on an L40S, KL 0.000780, and it is served under a paired
  perplexity tolerance of ±0.12 %. LLVQ_XS and LLVQ_XXS code attention matrices and keep the attention in 16 bits
  unless `--attn-q8 on` is named. `llvq serve --speculative off --attn-q8 off --experts-lead off --attn-quad off` gives
  back the path of release v0.1.5.
- Not served on a Mac or on a CPU. Releases before v0.1.6 pin earlier revisions of this repository and never read
  the head.

## Quality

*Measured* in our own harness.

| | result |
|---|---|
| KL divergence against the native model, WikiText-2 test, 8 windows of 2,048 tokens | 0.0880 nats |
| top-1 agreement with the native model, same 8 windows, 16,376 positions, 2026-12-05 | 88.66 % |
| GSM8K, first 200 problems, dense reference path | 191 of 200 |
| GSM8K, same 200 problems, through the fused kernel stack | 186 of 200 |

The two GSM8K rows are not separated: paired, p = 0.18. We have not run the native model through the same GSM8K
harness, so these counts say nothing yet about the loss against it. The KL does.

The fused stack is not bit for bit with the dense path: it reads the output table in 4 bits and a long prompt in
pieces of 512 tokens. Each was scored on perplexity against the path it replaces: +0.413 % for the 4-bit table,
and -0.042 % [-0.127, +0.044] for the pieces, on texts up to 4,096 tokens. No text longer than that was scored.

## The range, from LLVQ_XXS to LLVQ_XXL

The sizes of this model, named by file size: three available today and four coming soon, all in this
repository. LLVQ_XS and LLVQ_XXS also have a repository of their own, linked in the table. Top-1 agreement is how often a size picks
the same next token as the native model. *Measured* 2026-12-05 on WikiText-2 test, 8 windows of 2,048 tokens,
16,376 positions, in the reference forward pass described in the next section. The sizes are the downloads,
*measured*.

| size | file | bits per parameter | top-1 agreement | the 24 layers of experts | state |
|---|---|---|---|---|---|
| [LLVQ_XXS](https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra-XXS) | 7.14 GB | 2.19 | 86.93 % | lattice codes; the six attention matrices coded too | available: `llvq run inkling2:mini-xxs` |
| [LLVQ_XS](https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra-XS) | 7.75 GB | 2.38 | 88.17 % | lattice codes; two attention matrices coded too | available: `llvq run inkling2:mini-xs` |
| **LLVQ_S** | 8.15 GB, and 0.64 GB of draft head | 2.50 | 88.66 % | lattice codes; attention in 16 bits | **available, the default**: `llvq run inkling2:mini` |
| LLVQ_M | 9.02 GB | 2.77 | 89.64 % | 21 as lattice codes, 2 in 4 bits, 1 native | coming soon |
| LLVQ_L | 11.47 GB | 3.52 | 92.34 % | 13 as lattice codes, 4 in 4 bits, 7 native | coming soon |
| LLVQ_XL | 13.66 GB | 4.19 | 94.42 % | 6 as lattice codes, 4 in 4 bits, 14 native | coming soon |
| LLVQ_XXL | 16.88 GB | 5.18 | 98.28 % | 4 in 4 bits, 20 native; tables in 16 bits | coming soon |
| the native model, text only | 18.89 GB | 5.80 | 100 % | native | |

How to read it:

- Bits per parameter are a file's bytes over the 26.07 billion parameters of the text model, tables included.
- LLVQ_XXS and LLVQ_XS are LLVQ_S with attention matrices coded. Their agreement above was read in the reference
  forward pass, not through the engine: the engine decodes those matrices once at load and rounds them to 16 bits.
  A development build pulled both from this repository on 2026-12-06 and loaded them on an Apple M-series Mac,
  where each answered one question. Neither ran on a CPU.
- Release v0.1.5, installed on an NVIDIA L4, served LLVQ_XXS through the 13 checks LLVQ_S passes, and it passed
  12 (*measured* 2026-12-06, one run). The one it missed is a follow-up question after an 8,791-token prompt,
  capped at 256 new tokens: LLVQ_XXS reasoned to the right answer and reached the cap before writing it, where
  LLVQ_S answers in 76 tokens. It read that prompt in 80.2 s against 82.2 s for LLVQ_S, and the card held 11,338
  MiB after it against 11,146.
- They take the card memory of LLVQ_S: only the download is smaller. On an NVIDIA L4 the three hold 7,756 MiB
  after the load and decode at 36 tok/s after a short prompt, *measured* 2026-12-06 in a development build.
- An anonymous pull from this repository took 246 s for LLVQ_XS and 114 s for LLVQ_XXS on one home connection,
  *measured* 2026-12-06, each file checked by size and SHA-256.
- **LLVQ_M to LLVQ_XXL are coming soon.** They mix layers of experts in three forms: lattice codes at 2 bits,
  4-bit integers, and the native form. Their files are in this repository since 2026-12-06, and the agreement
  above is measured on those weights: the 4-bit layers decode bit for bit to the weights scored, on 4,076,863,488
  values, and the native layers are the native checkpoint's bytes (*measured*).
- What they lack is speed. The engine has no kernel for the 4-bit and native layers yet: it decodes them on the
  host, one expert at a time. Release v0.1.4 pulled them by name, `inkling2:mini-m` to `mini-xxl`, and each
  answered the question it was asked, but slowly; from release v0.1.5 the runtime refuses those names and says
  they are coming soon. After a short prompt, *measured* 2026-12-06: LLVQ_M 3.7
  tok/s, LLVQ_L 0.9, LLVQ_XL 0.5 and LLVQ_XXL 0.45 on an NVIDIA L4 with 8 vCPU, where LLVQ_S reads 36; and 5.6,
  1.3, 0.7 and 0.6 on an Apple M3 Max. They are not ready to use, and they become available when a kernel reads
  those layers. None was scored through the engine or run on a CPU, and a CPU build refuses LLVQ_XXL, which has
  no 4-bit tables.
- Against unsloth's GGUF files scored the same way: up to 8.5 GB our sizes are ahead or level, at 9 GB LLVQ_M is
  0.35 point behind UD-Q2_K_XL and not separated from it, from 11 to 16 GB their files lead by 1.5 to 2.1 points,
  and LLVQ_XXL is level with UD-Q4_K_XL, 98.19 % at 17.63 GB.
- There is no 3-bit form and no 1-bit form in this range yet.

## The 2-bit sizes, against other 2-bit files

<img src="https://huggingface.co/Pier-Jean/Inkling-2-Mini-LLVQ-Tetra-S/resolve/main/figures/inkling2-mini-2bit-sizes.png" alt="Top-1 agreement with the native model against file size, for the 2-bit files of Inkling 2 Mini: LLVQ Tetra and unsloth's GGUF files" width="720">

How often a file picks the same next token as the native model, against its size, for every file under 2.9 bits
per parameter: our sizes and the files of
[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF). *Measured* 2026-12-05 on
WikiText-2 test, the same 8 windows of 2,048 tokens for every file, 16,376 positions.

| file | size | top-1 agreement with the native model |
|---|---|---|
| LLVQ_XXS, this repository | 7.13 GB | 86.93 % |
| LLVQ_XS, this repository | 7.75 GB | 88.17 % |
| unsloth UD-IQ1_S | 7.76 GB | 86.90 % |
| unsloth UD-IQ1_M | 8.02 GB | 87.90 % |
| **LLVQ_S, this repository, the default** | 8.14 GB | 88.66 % |
| unsloth UD-IQ2_XXS | 8.49 GB | 88.58 % |
| LLVQ_M, this repository | 9.02 GB | 89.64 % |
| unsloth UD-Q2_K_XL | 9.14 GB | 89.99 % |

How to read it:

- Every file went through one reference forward pass in float32, with its weights put in place. None went through
  this engine, and unsloth's files did not go through llama.cpp. The figure compares weights, not engines or speeds.
- The figure was drawn when only LLVQ_S was a published file: its hollow points are configurations of ours, scored
  the same way, whose sizes were *computed*. LLVQ_XXS and LLVQ_XS are files since 2026-12-06, and their downloads
  weigh 7.14 and 7.75 GB; LLVQ_S reads 8.14 GB here for its two sealed files and 8.15 GB as a download. LLVQ_M is
  a file since the same day, 9.02 GB.
- This is agreement with the native model on one text, not a task score.
- The figure's top scale divides a file's bytes by the 26.07 billion parameters of the text model, so LLVQ_S reads
  2.50 there. The size table at the top reads 2.47 over the same parameters: it counts the 8.06 GB of the kernel's
  accounting, where the files on disk weigh 8.14 GB.
- Above this class our larger configurations are behind: from 11 to 16 GB unsloth's files lead by 1.5 to 2.1
  points.

## What is not done

- No size but LLVQ_S was scored through the engine. Every speed, memory and GSM8K figure of the tables above is
  LLVQ_S's.
- LLVQ_M and the sizes above it are not available yet. They run through a reference path, 0.6 to 5.6 tok/s on a
  Mac and 0.45 to 3.7 on an NVIDIA L4: a kernel for 4-bit experts and one for the native form are not written.
- Nothing here was run on a 16 GB consumer card. The peak figures above say it should fit; no run says it does.
- The vision tower and the multi-token-prediction head are absent.
- No other 2-bit file of this model was run through this engine: the comparison above reads weights in a
  reference forward pass.

## Files

`llvq-files.json` is the index the engine reads for LLVQ_S: it names every file below with its size and SHA-256.

- `config.json`, `model.safetensors`, `tokenizer.json`: the text model outside the experts.
- `tables/`: the input and output tables in 4 bits, groups of 64.
- `layers/L00.tar` to `layers/L23.tar`: the lattice codes of the 128 experts of each layer.

`LLVQ_S/llvq-files.json` is that same index, byte for byte, under the size's name. The files of LLVQ_S stay at the
root, where the released runtimes read them.

`LLVQ_XS/` and `LLVQ_XXS/` each hold what their size changes, and share everything else with LLVQ_S, so no file is
stored twice:

- `llvq-files.json`: the index of that size. It lists the shared files above and the two below.
- `model.safetensors`: the text model outside the experts, without the attention matrices the size codes.
- `attention.tar`: those matrices as records, lattice codes for two of them and 4-bit integers for the four others
  that LLVQ_XXS also codes.

The four larger sizes, coming soon, share two more directories at the root, and each has its index in `LLVQ_M/`,
`LLVQ_L/`, `LLVQ_XL/` or `LLVQ_XXL/`:

- `native/L00.safetensors` to `native/L19.safetensors`: the experts of a layer as the native model stores them,
  byte for byte.
- `int4/L20.tar` to `int4/L23.tar`: the experts of the last four layers as 4-bit integers in groups of 128.
- `LLVQ_XXL/model.safetensors`: the text model outside the experts with the input and output tables in 16 bits,
  which LLVQ_XXL reads in place of `tables/`.

An index lists the lattice, native and 4-bit layers its size takes, each layer in exactly one form.

## Licence

Apache 2.0, as the native model. Use of these weights is also bound by Thinking Machines'
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/), which covers any modified
version of the model: read it before you use or serve this file.

The code that made and serves the file is at [pjmalandrino/llvq-tetra](https://github.com/pjmalandrino/llvq-tetra). The method
is LLVQ, vector quantization on the Leech lattice ([arXiv:2603.11021](https://arxiv.org/abs/2603.11021)). The
Tetra format and its fused kernel are described in *Tetra: Serving Leech-Lattice Quantized LLMs at 2.7 Bits per
Parameter* ([arXiv:2609.35465](https://arxiv.org/abs/2609.35465)). That paper measures Qwen3; the mixture-of-experts
support and every Inkling figure on this card came after it.
