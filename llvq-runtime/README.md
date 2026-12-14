# llvq

`llvq` pulls, runs and serves the sealed LLVQ files with Ollama's commands and API. It also
speaks OpenAI's chat format, streams, and describes itself in an OpenAPI 3.1 document. The
plan, its gates and its open decisions are in [`docs/plan-runtime.md`](../docs/plan-runtime.md).

## Install

One command installs `llvq` with the CUDA libraries it needs, from the
[latest release](https://github.com/pjmalandrino/llvq-tetra/releases/latest). Nothing else is built or installed:

```bash
curl -fsSL https://github.com/pjmalandrino/llvq-tetra/releases/latest/download/install.sh | sh
llvq run inkling2:mini       # LLVQ_S, 8.78 GB with its draft head, the default; also inkling2:mini-xs and inkling2:mini-xxs
```

`install.sh` reads the system and refuses, with the reason, what the archive cannot run on:

| system | archive | the machine must already have |
|---|---|---|
| Linux x86_64 | `llvq-<version>-linux-x86_64-cuda.tar.gz`, the binary and its CUDA 12.4 libraries (cuBLAS, cuBLASLt, cuRAND, NVRTC, cudart) | an NVIDIA driver 550 or newer; a card of compute capability 8.9 or newer (RTX 40xx and 50xx, L4, L40S, H100); glibc 2.35 and libssl3 (Ubuntu 22.04, Debian 12 or later) |
| macOS arm64 | `llvq-<version>-macos-arm64-metal.tar.gz`, the binary alone | Apple Silicon |
| Linux x86_64, no NVIDIA card | `llvq-<version>-linux-x86_64-cpu.tar.gz`, the binary alone | glibc 2.35 and libssl3; AVX2 and FMA for the SIMD path, a scalar path otherwise |
| Linux arm64 | `llvq-<version>-linux-arm64-cpu.tar.gz`, the binary alone | glibc 2.35 and libssl3 |
| macOS x86_64 | `llvq-<version>-macos-x86_64-cpu.tar.gz`, the binary alone | an Intel Mac |

The CPU archives serve the Qwen3 models and Inkling 2 Mini. Inkling's experts stay in their lattice codes and its
two tables in int4; its attention stays in BF16. It decodes at 4.24 tok/s in 11.7 GB on 8 vCPU of an EPYC 7R13
(*measured*, one run, `docs/mesures/inkling-cpu-2026-11-25.txt`). On Linux
x86_64 `install.sh` takes the CPU archive when no usable NVIDIA card answers; `LLVQ_FLAVOR` names one instead.
`LLVQ_CPU_WEIGHTS=nibbles` on the server decodes the Tetra codes once at load: the same tokens, 1.29 to 1.45 times
the rate on the 4B for 0.8 GB more (*measured*, 8 vCPU of an EPYC 7R13, `docs/mesures/llvq-cpu-x86-2026-11-25.txt`).

The CUDA toolkit is not needed to run, and an installed one does not interfere: the binary finds its own libraries
first (an rpath of `$ORIGIN/lib`). A toolkit 13.x beside it is fine, and so is a driver newer than 550. The install
goes to `~/.local/lib/llvq` with a link in `~/.local/bin`, or `/usr/local` as root, or `LLVQ_PREFIX`. Models go to
`~/.llvq` (`LLVQ_HOME`). The archives are built by `.github/workflows/llvq-archives.yml`, run by hand; the Linux
one by `ops/release/build-linux-cuda.sh` in `nvidia/cuda:12.4.1-devel-ubuntu22.04`, which anyone with Docker can
run the same way:

```bash
docker run --rm -v "$PWD":/src -w /src nvidia/cuda:12.4.1-devel-ubuntu22.04 bash ops/release/build-linux-cuda.sh
```

## Build from source

- **Rust through rustup, not the distribution's cargo.** `rust-toolchain.toml` pins the compiler, and only the
  rustup proxies read that file. Ubuntu's packaged cargo ignores it, and is too old for `Cargo.lock` (version 4
  needs cargo 1.78 or newer): it fails with "lock file version 4 requires `-Znext-lockfile-bump`".
- **On Linux, a CUDA toolkit with `nvcc`, version 12.0 to 12.6, 12.8 or 12.9.** The build needs it: candle compiles
  its CUDA kernels with `nvcc` at build time, and cudarc reads the toolkit version from `nvcc --version` to choose
  its bindings and the libraries it links. The toolkit the card jobs build with is 12.4. **A 13.x toolkit does not
  build today**: cudarc 0.19.8, the version in `Cargo.lock`, knows 13.0 to 13.3 and stops on any other version
  ("Unsupported cuda toolkit version: 13.5"), and candle 0.9.2 has never been built against CUDA 13 here. Install
  a 12.x toolkit beside it (`/usr/local/cuda-12.4`, first in `PATH`), or build in the Docker image above.
- **`CUDA_COMPUTE_CAP`** when the build machine has no GPU (`89` for Ada). With a GPU, candle reads it from
  `nvidia-smi`. The binary then runs on that capability and newer. Our own kernels are compiled at run time by NVRTC,
  not at build time.
- **To run**, the NVIDIA driver (550 or newer for a 12.4 build) and the toolkit's libraries on the loader path.

```bash
cargo build --release -p llvq-runtime --features metal   # macOS; --features cuda on Linux; neither: the CPU path (Tetra codes read on the CPU)
llvq pull qwen3:4b                                       # 1.42 GB from the Hub, checked against its pinned sha256
llvq run qwen3:4b                                        # starts a server if none answers
llvq run qwen3:4b "Name three primary colours."
llvq ls; llvq ps; llvq show qwen3:4b; llvq stop qwen3:4b; llvq rm qwen3:4b
```

| model | file | b/param | Metal config | CUDA config |
|---|---|---|---|---|
| `qwen3:4b`, also `qwen3:latest` | `qwen3-4b-sealed.bin`, 1.42 GB | 2.7320 | grouped, kernels `lutd+h+pq` | 4E v9 after the chain prefill (`LLVQ_PROFILE=eager`: the eager prefill), greedy only |
| `qwen3:8b` | `qwen3-8b-sealed-B.bin`, 2.82 GB | 2.6953 | grouped, kernels `lutd+h+pq` | 4E v9 (greedy only) |
| `qwen3:14b` | `qwen3-14b-sealed.bin`, 5.09 GB | 2.7305 | grouped, kernels `lutd+h+pq` | 4E v9 (greedy only) |

`inkling2:mini` (also `inkling2`, `inklingmini-2-tetra`, and `inkling2:mini-s` after its size in the range, LLVQ_S)
is a set of files, not one sealed file. The library
pins an index, `llvq-files.json`, which pins every file by size and sha256 (`ops/inkling/files_index.py` writes it):
the text-only checkpoint, the tokenizer, the two int4 tables, and one tar archive per layer of lattice codes. The
pull fetches four files at once (`LLVQ_PULL_JOBS`, `1` for one after another), checks each one, unpacks them under
`~/.llvq/models/` and writes the local file below, so `llvq run inkling2:mini` serves it as `llvq serve --local`
does.

`inkling2:mini-xs` and `inkling2:mini-xxs` are the two sizes below it, LLVQ_XS and LLVQ_XXS, in the same Hub
repository. Each pins the index of its own directory (`LLVQ_XS/llvq-files.json`): that index lists the files the
size shares with `inkling2:mini` at the root of the repository, and the two it owns, a checkpoint without the
attention matrices it codes and `attention.tar`. A pull writes each size into its own directory of the store, so
the layers shared on the Hub are downloaded once per size pulled.

`inkling2:mini-m`, `inkling2:mini-l`, `inkling2:mini-xl` and `inkling2:mini-xxl` are the four sizes above it,
LLVQ_M to LLVQ_XXL, pinned the same way (`LLVQ_M/llvq-files.json`). They are coming soon. From 0.1.5 the runtime
refuses these four names by name: `llvq pull` and `llvq run` do not fetch them, and the chat page does not offer
them. Their files are on the Hub, and a local copy still loads with `llvq serve --local <file.json>`. They give some
layers' experts as native or int4 files instead of lattice codes, and LLVQ_XXL has no lattice layer and no int4
tables. Those layers run on a reference path: each expert is decoded on the host when the routing asks for it, so
these sizes are slow. One short prompt each, on 2026-12-06, with release 0.1.4, which still pulled them by name
(*measured*):

| size | NVIDIA L4, 8 vCPU | Apple M3 Max |
|---|---|---|
| `inkling2:mini-m` | 3.7 tok/s | 5.6 tok/s |
| `inkling2:mini-l` | 0.9 tok/s | 1.3 tok/s |
| `inkling2:mini-xl` | 0.5 tok/s | 0.7 tok/s |
| `inkling2:mini-xxl` | 0.45 tok/s | 0.6 tok/s |

A CPU build refuses LLVQ_XXL: the CPU stack reads the int4 tables, and that size has none.

The library is `library.json`: each model pins a Hub commit, a size and a sha256. The served
configs are compiled in from `configs/`. The server listens on `127.0.0.1:11435`, one port above
Ollama's, so both can run on one machine.

## Chat in the browser

`llvq serve` serves a chat page at `http://127.0.0.1:11435/`. It is one HTML file compiled into the
binary, with nothing fetched from another host. It streams through `/api/chat`, stops an answer on
the engine side, shows the model's reasoning apart when `think` is on, and offers to pull a model of
the library when the store is empty.

## Routes

Ollama: `/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, `/api/pull`,
`/api/delete`, `/api/copy`, `/api/version`, streamed as NDJSON. OpenAI: `/v1/chat/completions`,
`/v1/completions`, `/v1/models`, streamed as server-sent events ending in `data: [DONE]`. The
document is at `/openapi.json` and committed as `openapi.json`. Embeddings, `create`, `push`,
blobs and `/v1/responses` answer `501` with the reason.

Tool calls are served on `/v1/chat/completions` and `/api/chat` for the qwen3 and inkling2
families, each in its own template's format (`src/tools.rs`): `tools` of type `function`, `role: tool` results,
assistant messages that carry `tool_calls`, and answers with `tool_calls` and, on the OpenAI route,
`finish_reason: tool_calls`. A call is streamed whole in one chunk, with its `index`, once its
closing marker has arrived. `tool_choice` `auto` and `none` are served; `none` does not show the
tools to the model and reads nothing for calls. `tool_choice` `required` or a named function, and
`parallel_tool_calls: false`, are refused: the decode is not constrained.

## Inkling 2 Mini from local files

Inkling 2 Mini is a library entry since its files were published, and `llvq pull` fetches them. A copy on disk
can still be served without a pull: a small JSON file names its parts, and `llvq serve --local` registers it
in the store under its name, family `inkling2` (`src/inkling.rs`). Relative paths are read from the file's own
directory.

```json
{
  "name": "inkling2-mini:local",
  "family": "inkling2",
  "config": "textonly/config.json",
  "checkpoint": "textonly/model.safetensors",
  "layers": "layers",
  "tokenizer": "native/tokenizer.json",
  "tables": "tables",
  "context": 32768
}
```

`stack` is `fused` (the stack `inkgsm --stack fused` measures) or `candle`, the slower reference path. Left
out, it is `fused` when `tables` names the int4 tables, and the file is refused when it does not. A
`"stack": "fused"` with no `tables` takes the embedding and the output head in BF16 from the checkpoint. A CPU
build serves its own stack whatever `stack` says, and needs `tables`. `require_layers` defaults to every layer.
On CUDA the experts read a prompt's rows in one launch a step.

A larger size gives a layer's experts in one of three directories: `layers` (lattice codes, `Lxx/`), `native`
(`Lxx.safetensors`, the layer's expert tensors as the native checkpoint stores them) or `int4` (`Lxx/`, int4
g128 records). `layers` may be left out when `native` and `int4` give every layer. A layer given in two of
them, or in none while the checkpoint does not hold its experts, is refused by name at load.

A smaller file set stores some attention matrices as records, lattice codes or int4 g128, instead of 16-bit
tensors. Its local file names their directory in `"attention"`, a flat directory of `*.llvqrec` files as
`bin/inkwh` writes them, and its checkpoint holds none of those matrices (`ops/inkling/slim_checkpoint.py`
writes it). The load decodes each record once and rounds it to BF16, so the matrices take the same memory on
the device as native ones: the download is smaller, the card memory is not. Only `wq_du`, `wk_dv`, `wv_dv`,
`wo_ud`, `gate_attn` and `wr_du` have a record form, and a matrix given both as a record and in the checkpoint
is refused by name.

The load takes minutes, so keep the model loaded:

```bash
cargo build --release -p llvq-runtime --features metal          # --features cuda on a Linux card
LLVQ_KEEP_ALIVE=-1 target/release/llvq serve --local <data>/inkling.json
LLVQ_HOST=0.0.0.0:11435 LLVQ_KEEP_ALIVE=-1 target/release/llvq serve --local <data>/inkling.json   # a card reached by a tunnel
```

The prompt is the checkpoint's template (`llvq_llm::inkchat`). The reasoning effort is the
request's `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` or a
number in [0, 0.99]); absent, it is `none`, as our GSM8K runs. The reasoning streams in the
`reasoning` field. Calls come back as `tool_calls`, each whole in one chunk, with
`finish_reason: tool_calls`; the arguments a client sends back must be a JSON object. The answer is
greedy unless the request names a temperature. A conversation is read again only from the first
turn that changed: the cache keeps a mark at each turn and rolls back to it. Raw prompts are
refused.

The prefix cache keeps on disk the model's cache after a long static block, the system prompt and
the tools, so a new conversation or a restarted server does not read it again. It is saved once,
at the last 512-token boundary of that block, and loaded by any prompt that starts with the same
tokens; the logits are those of a read from the start, bit for bit. On a 64 GB M3 Max the first
token of a new session over an 8,704-token block comes after 3.9 s [3.62, 4.57] instead of 155 to
202 s (*measured*, `docs/mesures/inkling-mac-prefix-2026-11-26.txt`). On that Mac's CPU a restarted
server gives the first token of a 2,316-token prompt after 20.33 s instead of 140.99 s (*measured*,
`docs/mesures/inkling-cpu-prefix-held-2026-11-26.txt`).

A request whose whole prompt is held is answered from the logits kept at the end of its first read,
with no read: on Metal the same 8,791-token prompt sent again gets its first token after 0.159 s
instead of 2.687 s (same journal).

- `llvq serve --prefix-cache on|off`: on by default on Metal and on the CPU, off on CUDA, where
  it has not run. `--prefix-cache-max SIZE` caps the directory, 4G by default, and the least
  recently used files go first.
- The files are in `<LLVQ_HOME>/prefix/`, mode 0600, 1.41 GB for 8,704 tokens. Each holds the
  tokens of the block it saves, so a system prompt is on disk in that form: turn the cache off
  where that is not wanted.
- A file is loaded only by the build, the model files and the settings that wrote it, and only
  when its sha256 holds. Anything else is refused by name in the server's log and the prompt is
  read in full. A block under 1,024 tokens is not saved.
- A system prompt that changes inside its first tokens, a date for instance, loads nothing and
  writes a new file.

The speculative loop decodes greedy answers of Inkling 2 several tokens a pass on CUDA. It is on by default since
2026-12-13 when the local file names the drafter's weights in `"mtp"` and its `config.json` in `"mtp_config"`, under
the fused stack. `"drafter": "dflash2"` with `"dflash2"` and `"dflash2_config"` drafts with DFlash2 instead, a
second drafter measured and not the default ([inkling-dflash2-card](../docs/mesures/inkling-dflash2-card-2026-12-13.txt)); a load that cannot run it (no drafter, the `candle` stack, a file set with no `tables`) decodes one
token a step and says why in the server's log. `llvq serve --speculative off` gets the plain loop back;
`--speculative on` refuses by name a build other than CUDA, the `candle` stack, a file set with no `tables`, or a
missing drafter. The answers are the plain loop's either way. Each pass verifies drafts of the block
drafter and copies of the prompt behind the copy gate (`copy-gate+head`), with the auto rule and on the rows kernels
the load's line names (every figure below: `TUNED`, `5,0.8,0,0,8,0,0,0`, the wide kernels, the greedy picks on the card,
the int8 attention). The tokens are those of one step a token, and each pass's tokens stream as soon as it is
verified. On one L40S it decodes an edit at 193.9 tok/s against 73.4 without it, reasoning at 144.2 against 78.6, code at 102.6 against 78.9 and chat at 95.4 against 78.9, with the same answers, for a peak of 9.86 GiB
against 9.25 (*measured*, arm s2 of [inkling-rows](../docs/mesures/inkling-rows-2026-12-13.txt)). The int8 attention
against BF16 under this loop was last read on the shared rows kernels: x0.986 [0.984, 0.987] on the edit, x1.051 /
x1.080 / x1.103 on reasoning / code / chat ([inkling-serve-q8](../docs/mesures/inkling-serve-q8-2026-12-13.txt)); its
default is an open decision ([`ETAT.md`](../docs/ETAT.md) §5). After a prefix load its
context starts at the loaded point, so its drafts are weaker until the turn ends; the tokens do not change.

A temperature above zero goes through the same loop by speculative sampling, on CUDA, whenever the speculative loop
is on, on the same rows kernels and under the sampled form of the same auto rule. The drafter draws each draft from its own distribution at the request's temperature, the target keeps a draft
with probability min(1, p/q), and the first refused draft is replaced by a draw from what is left of p. The answers
then follow the plain sampler's distribution `p` exactly, at every temperature and `top_p` the server takes, and the
plain loop's own draw follows `p` up to the f32 rounding of its running sum, so the two agree to that rounding. With one
`seed`, the two paths give the same distribution but not the same tokens. A copy of the prompt counts as a draft of
probability one. The nucleus applies to p only. The arithmetic of the draws runs on the host, as the plain sampler's
does. Neither sorts the whole row: the sampler sorts only the weights large enough to move its running sum, and draws
the same token for a seed as the full sort did (0.49 ms a token at T = 1.0 on an M3 Max, against 3.07, *measured*,
[inkling-sampler-host](../docs/mesures/inkling-sampler-host-2026-12-13.txt)). `llvq serve --speculative-sampling off` samples one token a step again, the speculative loop kept for greedy
answers; `--speculative-sampling on` with `--speculative off` is refused. Each answer logs its tokens a pass and the
mean ln p of its tokens. On one L40S with the head at T 1.0 it decodes reasoning at 107.8 tok/s against 76.0 for one
step a token, code at 84.9 against 76.5, chat at 81.5 against 76.3 and an edit (600 tokens) at 134.1 against 72.0;
at T 0.7 with top_p 0.9, 109.7 / 88.2 / 80.1 / 145.5 against 76.7 / 77.2 / 76.9 / 72.5. Its peak is 9.73 GiB
against 9.07. The local file's `"drafter": "dflash2"` reads 111.3 / 96.1 / 82.6 / 130.4 at T 1.0 and 120.6 / 94.3 /
86.9 / 147.5 at T 0.7, for 0.47 GiB more (*measured*, 3 rounds,
[inkling-sampling](../docs/mesures/inkling-sampling-2026-12-13.txt)). A sampled answer is slower than a greedy one
through the same loop: fewer tokens a pass, and a pass that does its draws on the host.

The Inkling 2 options of `llvq serve`, their values and their defaults, are one value in the code
(`InkOptions`, `llvq-llm/src/inkling/options.rs`), and each load prints its resolved form on a line that starts
with `options:`. A test compares this table with that file.

| option | values | default |
|---|---|---|
| `--speculative` | `on`, `off` | `on` where the load can (CUDA, fused stack, a drafter named), else the plain loop, named in the log |
| `--spec-draft` | `none`, `copy-gate` | `none`: the head and the copies on CUDA; `copy-gate` with `--speculative on` is the copy-only loop, Metal under the fused stack only |
| `--speculative-sampling` | `on`, `off` | `on`, where the speculative loop is on |
| `--spec-rows` | `wide`, `shared` | `wide` (`SpecRows::SERVED`) |
| `--device-pick` | `on`, `off` | `on` (`DEVICE_PICK_SERVED`) |
| `--spec-rule` | `tuned`, `steady` | `tuned` (`SpecRule::SERVED`) |
| `--attn-q8` | `on`, `off` | `on` on CUDA under the fused stack for a file whose attention is BF16 (LLVQ_S), `off` (BF16) for a file that codes its attention (LLVQ_XS, LLVQ_XXS) and on every other load |
| `--p1` | `none`, `five` | `none` |
| `--attn-window` | `full`, `narrow` | `full`; hidden, `narrow` on Metal under the fused stack only |
| `--fused-commit` | `on`, `off` | `on` (`PassLevers::SERVED`) |
| `--fold-packs` | `on`, `off` | `off` (`PassLevers::SERVED`) |
| `--sampled-phases` | `on`, `off` | `off`; `on` logs the host time of each phase of the sampled passes, an answer a line |
| `--sampled-head-q` | `host`, `card`, `check` | `host`; `card` draws the head's q on the card (the same distribution, another draft a seed) |
| `--sampled-row-p` | `host`, `card`, `check` | `host`; `card` decides the acceptance tests from the card's sums of the rows at top_p 1 (the same tokens a seed) |
| `--sampled-draw` | `host`, `card`, `check` | `host`; `card` decides each pass and draws its token on the card at top_p 1, no row read back (the same distribution, another answer a seed) |
| `--sampled-costs` | `card`, `v2,...,v8,draft` | `card`: the target's table (L40S, 2026-12-13); the sampled auto rule's prices in plain steps, never measured, so a seed gives the same tokens |
| `--rows-max` | `8`, `16` | `8` (`PassLevers::SERVED`) |
| `--glue-sums` | `chain` | `chain` (`GLUE_SUMS_SERVED`); `tree` is `inkrun`'s measurement mode (class B, D26), refused here |
| `--attn-quad` | `on`, `off` | `on` (`ATTN_QUAD_SERVED`) where the int8 attention is read; off beside `--rows-max 16` or `--fold-packs on` |
| `--experts-lead` | `on`, `off` | `on` (`EXPERTS_LEAD_SERVED`), off beside `--rows-max 16` or `--spec-rows shared` |

Three options choose how the speculative loop runs, on CUDA only, and are refused by name with `--speculative off`,
on another build, or on a load that falls back to the plain loop (no drafter, the `candle` stack). Each keeps the tokens of one step a token; they change time only. Their defaults are
`ServedSpec::SERVED` (`llvq-llm/src/inkling/levers.rs`), and the load's line names the form that runs.

- `llvq serve --spec-rows wide|shared`: the rows kernels that verify a pass, the wide ones (the default), or the wide
  ones with each expert of the pass's rows read once for every row naming it (`shared`), x0.92 to x0.95 of `wide`
  served.
- `llvq serve --device-pick on|off`: each greedy pick of the loop taken on the card, one index a row read back
  instead of a row of 200,058 logits (`on`, the default), or on the host (`off`). An answer at a temperature above
  zero reads its rows on the host whatever this says: the sampled path never runs under the device pick.
- `llvq serve --spec-rule tuned|steady`: the auto rule, `TUNED` (the default), or `STEADY`, the same with a plain step
  priced in steady state (the step after the prompt, slower than the rest, is not priced). `STEADY` read x0.986 to
  x1.012 of `TUNED` served, so it is not the default. A sampled answer under `STEADY` takes the same pricing only:
  whether a plain step is priced reads the pass's position, never a drawn token, so it cannot bias the distribution.
- `llvq serve --rows-max 8|16`: the most rows one verify pass holds. `8` (the default) is the bound every figure
  ran; `16` lets a pass of 9 to 16 rows run the 16-row kernels, so a long copy from the context (an edit) is verified
  in half the passes. Each row is the one-row step's, so the tokens do not change. Greedy answers only; with
  `--spec-rows shared` it is refused, since the shared kernels hold 8 rows. Not yet measured on a card.

Four options time, move and price the work of speculative sampling, on CUDA only, each at its default when unnamed and refused by name
with `--speculative off`, with `--speculative-sampling off`, on another build, or on a load that falls back to the
plain loop (`llvq-llm/src/decode/card.rs`, `phases.rs`, `auto.rs`). The first three are off until measured; the
fourth's default is the served pricing.

- `llvq serve --sampled-phases on|off`: the host time of each phase of every sampled pass (the drafter's forward, its
  `q`, the read of the rows, the acceptance tests, the residual draw), logged a line an answer
  (`sampled phases: ...`). Host timers around the existing code: the tokens do not change.
- `llvq serve --sampled-head-q host|card|check`: the head's `q` drawn on the card (`card`), 40 bytes read back a draft
  instead of a row of 200,058 logits and the host's softmax. The card's `q` is integer weights of the softcapped
  softmax, exact; a draft is drawn from it and tested against it, so the answers keep the plain sampler's distribution,
  but a seed gives another draft than the host's `q`. `check` also reads the weights back and replays the draw on the
  host, and refuses a difference.
- `llvq serve --sampled-row-p host|card|check`: each acceptance test decided from the card's sums of the drafted rows
  where their bounds decide it, the row read otherwise (`card`), at `top_p` 1 or more only; under a nucleus every row
  is read on the host. The tokens are those of `host` for a seed; the `ln p` of a draft so accepted is estimated from
  the bounds. `check` reads every row and refuses a decision of the bounds the host does not make.

- `llvq serve --sampled-costs card|v2,...,v8,draft`: the prices the auto rule reads when it decides a sampled
  pass's draft count, in plain steps: a rows pass of 2 to 8 rows and one draft. Sampled decoding reads no clock, so
  a request with a seed gives the same answer on every run and every card; `card` (the default) is the table
  measured on the L40S on 2026-12-13 (`llvq-llm/src/decode/auto.rs`, `INKLING_SAMPLED_COSTS`). On another card the
  table may choose more or fewer drafts than that card's own costs would; the distribution is the same either way.
  Greedy answers keep their measured prices.

On Metal, `llvq serve --speculative on --spec-draft copy-gate` runs the copy-only loop: drafts copied from the
context behind the copy gate (open after 64 matched tokens, closed after 3 empty copies), verified by the Metal rows
kernels, with no drafter loaded. Greedy answers only, each token the plain loop's; a sampled answer decodes one token
a step. Off by default, and refused by name on another build, on the `candle` stack, without `--speculative on`, or
with `--speculative off`. `--speculative on` alone stays refused on Metal: the head's rows step is CUDA's. Its
measurement is `docs/mesures/inkling-mac-copy-2026-12-14.txt`.

Three more options choose how Inkling 2 computes on CUDA, under the fused stack. Each works with and without
`--speculative on`, and each is refused by name on a load that cannot run it (a Metal or CPU build, the `candle`
stack), never ignored.

- `llvq serve --attn-q8 on|off`: the attention weights in int8 g64 (`on`, the BF16 rows dropped at load, 0.604 GB
  less on the device) or in BF16 (`off`). Default on CUDA under the fused stack: int8, since the operator's go of
  2026-12-13, for a file whose attention is the checkpoint's BF16 (LLVQ_S), the one it was measured on; a file that
  codes attention matrices (LLVQ_XS, LLVQ_XXS) reads BF16 unless `--attn-q8 on` is named, since 0.1.6; every other
  load reads BF16. The int8 read is not bit for bit with BF16 (class B), and the figures
  published before that date are BF16's; it is served under the tolerance of `docs/ETAT.md` §4. Its
  KL from BF16 is 0.000897 on the card ([inkling-attn-q8-cuda](../docs/mesures/inkling-attn-q8-cuda-2026-12-11.txt))
  and its perplexity reads +0.0121 % on the Mac
  ([inkling-attn-int8-mac](../docs/mesures/inkling-attn-int8-mac-2026-12-11.txt)). On Metal the int8 read exists only
  as `inkrun`'s measurement switch, so the server refuses it there.
- `llvq serve --p1 none|five`: the five phase 1 levers of the decode step (`gate1`, `msghoist`, `top8`, `bf16w`,
  `rotreg`), the set `inkrun --p1 five` measured. Each is meant to keep every bit, and `five` wrote the logits of
  `none` byte for byte on the card. Default: `none`.
- `llvq serve --glue-sums chain`: the order of the float sums of the fused glue, `chain`, the served kernels. The
  tree order (`kernels/ink_glue_tree.cu`, class B) was dropped on the L4 (D26,
  `docs/mesures/inkling-liaison-2026-12-13.txt`); it is `inkrun --glue-sums tree`'s measurement mode, and the server
  refuses it by name since 2026-12-14.
- `llvq serve --attn-quad on|off`: the int8 attention read four weight rows a warp, for the one-row step and every
  rows pass (`llvq-llm/kernels/ink_attn_quad.cu`). The same bits as today's int8 kernels, proved on the host
  (`llvq-cuda/tests/ink_attn_quad_matches_q8.rs`) and on the L4 (`docs/mesures/inkling-attn-mma-2026-12-13.txt`).
  Served by default on CUDA since 2026-12-14 (`ATTN_QUAD_SERVED`): its own job read the plain step x1.022, under its
  bar of x1.03, and the served whole of `docs/mesures/inkling-l4-arrival-2026-12-14.txt` ran it. `--attn-quad off`
  gives today's kernels back. Asked `on`, it is refused with `--attn-q8 off`, `--fold-packs on` and `--rows-max 16`;
  not named, it stays off there. The bench (`inkrun`) keeps it off unless asked. The prefix cache's key does not
  name it.
- `llvq serve --experts-lead on|off`: each routed expert decoded once for the slots naming it: the one-row step's
  experts on the wide kernels, a wide verify pass of two to eight rows on the lead kernels
  (`llvq-llm/kernels/moe_lead.cu`). The same bits, proved on the host against today's kernels
  (`llvq-cuda/tests/ink_rows_matches_served.rs`, command `L`). Served by default on CUDA since 2026-12-14
  (`EXPERTS_LEAD_SERVED`): on the L4 the one-row step reads x1.060 to x1.067 and the speculative server x1.009 to
  x1.072, every answer and logit equal (`docs/mesures/inkling-l4-arrival-2026-12-14.txt`). `--experts-lead off` gives
  the old kernels back. Asked `on`, it is refused beside `--spec-rows shared`, which reads each expert once already,
  and beside `--rows-max 16`; not named, it stays off there. The bench (`inkrun`) keeps it off unless asked. The prefix
  cache's key does not name it: the state it writes is the same.

The prefix cache's key names all three: a state saved under one attention form, one set of levers or one order of the
glue's sums is never loaded under another.

opencode, with the configuration shape its version 1.18.20 reads (`opencode.json`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "llvq": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llvq local",
      "options": { "baseURL": "http://127.0.0.1:11435/v1", "apiKey": "local" },
      "models": {
        "inkling2-mini:local": {
          "name": "Inkling 2 Mini, Tetra",
          "tool_call": true,
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    }
  },
  "model": "llvq/inkling2-mini:local",
  "small_model": "llvq/inkling2-mini:local"
}
```

`limit.context` must be the `context` of the local file: opencode assumes 200,000 for a model it
does not know. The engine holds one conversation, so a request from another conversation (a title
that `small_model` asks for, say) makes the next turn of the first read its whole history again.

## Limits

By default the engine decodes one sequence at a time, so requests to one model queue. Under
`LLVQ_BATCH=<n>[:<positions>]` on CUDA, `llvq serve` batches continuously through each model's
`*-4e-v9-batch.json` config: a lone request decodes on 4E, and up to n step together through the
batched GEMM, greedy only, with no conversation cache. `LLVQ_BATCH` is refused on Metal and the CPU.
A client that stays connected and stops reading (`llvq run ... | less` left unscrolled) gets 60 s
(`LLVQ_SEND_TIMEOUT`, in `keep_alive`'s forms, negative for never) once its socket and its
64-event channel are full. Past that it is treated as gone: its answer stops, and when it reads
again its stream ends with an error line. Until then it loses nothing. Under `LLVQ_BATCH` the
other requests decode meanwhile; outside it they queue behind it, as behind any answer.
On CUDA the three models run 4E, which decodes greedily: a temperature above 0 is refused there.
The 4B's chain prefill compiles two tree modules on a card's first start, then loads them from
`LLVQ_MODULE_CACHE` (unset: `$XDG_CACHE_HOME/llvq/modules`, else `~/.cache/llvq/modules`). A chat history is read again
only from the first message that changed since the last request. Rates in a response are the
runtime's own, never a measurement. A call block the model writes that is not a JSON object with a
`name` comes back as content, markers included, with a warning in the unstreamed response. A tool
result is placed by its position after the calls, as Qwen3's template places it; its
`tool_call_id` is checked to name a call of the assistant message before it.
