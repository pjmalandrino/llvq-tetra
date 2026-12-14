# A Windows build of `llvq`: what ties the code to Linux and macOS, what Windows costs, and a staged plan

Read-only study, 2026-12-12, worktree `inkling-nuit-refacto` (branch `debit/inkling-nuit-refacto-2026-12-12`, files under
`llvq-llm/src/inkling/` were moving while read, so line numbers there may be off by a few). No build, no model load,
nothing changed. Every claim about Windows, CUDA or a crate carries a link; a claim marked *(memory, unverified)* has none.

## 0. Answer in five lines

- The code is not tied to Linux by system calls. It is tied by one habit: `target_os = "linux"` is used as a synonym for
  "CUDA backend". 328 code lines say `linux` (284 in `llvq-llm`, 38 in `llvq-cuda`, 6 in `llvq-runtime`), plus two Cargo
  target tables and one build script. True OS calls are few: 16 sites in library code.
- NVRTC, cudart, cuBLAS and cuRAND are redistributable on Windows under Attachment A of the CUDA EULA; the driver
  (`nvcuda.dll`) is not and must already be on the user's PC. No toolkit, no compiler on the user's machine.
- The weight to ship is cuBLAS, not NVRTC: candle forces `dynamic-linking` of cuBLAS, cuBLASLt and cuRAND, so the
  exe will not start without them. Estimated archive size: several hundred MB.
- Three Windows performance risks matter: WDDM launch submission on a decode made of many small launches, the driver's
  silent spill to system memory when VRAM is short, and the CPU path's threads demoted by Windows QoS on hybrid CPUs.
- Recommendation: WSL2 first (zero code, days), native second; the native port is about 2.5 weeks of work and
  needs a Windows PC with an Ada card for stages 2 and 3.

## 1. What ties the code to Linux or macOS today

### 1.1 Counts

Method: `grep -rn` over `llvq-*/{src,tests,examples}` for `target_os`, `cfg(unix)`, `cfg(windows)`, `target_family`,
comment lines removed. 468 code lines in all (483 with doc comments).

| crate | `cfg` lines (code) | lib / bin / tests | say `linux` | say `macos` | true OS-API sites (lib code) |
|---|---|---|---|---|---|
| `llvq-llm` | 403 | 234 / 137 / 32 | 284 | 123 | 7 (HOME x5, `os::unix::fs::FileExt` x1, mmap through candle) |
| `llvq-cuda` | 38 | 8 / 30 / 0 | 38 | 0 | 1 (`modcache` HOME/XDG) |
| `llvq-runtime` | 15 | 15 / 0 / 0 | 6 | 3 | 8 (store x3, prefix x4, background spawn x1) |
| `llvq-metal` | 11 | 3 / 1 / 7 | 0 | 11 | 0 (Apple by design) |
| `llvq-bench` | 1 | 0 / 1 / 0 | 0 | 1 | 0 |
| `llvq-artifact` | 0 | | | | 0 |
| `llvq-core`, `-search`, `-quant` | 0 | | | | 0 |

Shape of the `linux` lines (whole workspace): 220 `#[cfg(all(target_os = "linux", feature = "cuda"))]`,
29 `not(all(linux, cuda))`, 26 `cfg_attr(not(all(linux, cuda)), allow(dead_code))`, 28 plain `cfg(target_os = "linux")`
(all in `llvq-cuda`), 10 `not(target_os = "linux")`, 6 `any(test, all(linux, cuda))`, the rest mixed. In other words
about 320 of the 328 are a backend gate spelled as an OS gate. Heaviest files: `llvq-llm/src/inkling/glue.rs` (54),
`inkling/attn_dense.rs` (48), `inkling/mod.rs` (28), `bin/specrun.rs` (22), `inkling/attn_scores.rs` (21),
`bin/vtreebench.rs` (19), `bin/inkrun.rs` (19), `bin/fusedrun/common.rs` (18), `served_decode.rs` (13), `served.rs` (10),
`llvq-cuda/src/lib.rs` (9). Full list: 85 files (raw grep kept at
`/private/tmp/claude-501/s/606012945781/scratchpad/cfg.txt`).

Outside `.rs` files:

- `llvq-cuda/Cargo.toml:63` puts `cudarc` under `[target.'cfg(target_os = "linux")'.dependencies]`, on purpose: cudarc's
  build script panics on macOS (the comment at :34-61 reads `cudarc-0.19.8/build.rs` line by line).
- `llvq-llm/Cargo.toml:30` puts `llvq-cuda` (optional, feature `cuda`) under the same Linux table; :44 and :78 are the
  macOS tables (Metal crates, and `llvq-cuda` for the portable `spec_loop` and the Mac-side unit tests).
- `llvq-llm/build.rs:16` emits `cfg(ink_glue)` only for `macos+metal` or `linux+cuda`; 64 sites use `ink_glue`.
- `llvq-runtime/build.rs:19` shells out to `git` and falls back to `unknown`: portable.
- `llvq-metal/Cargo.toml:26`: Apple only, nothing to do.

Consequence: on `x86_64-pc-windows-msvc` with `--features cuda` today, `cudarc` is not even a dependency, every CUDA
module compiles out, and `llvq-runtime/src/library.rs:331` falls to the "no GPU backend" arm. The CPU build compiles
as is, modulo the OS-API sites below.

### 1.2 The true OS sites, one by one

| site | what | on Windows |
|---|---|---|
| `llvq-runtime/src/store.rs:120` | `default_home`: `HOME`, else `USERPROFILE`, joined with `.llvq` | works (`%USERPROFILE%\.llvq`); `%LOCALAPPDATA%\llvq` is the better default, see 5.5 |
| `llvq-runtime/src/store.rs:209-215` | `BlobId` reads `dev, ino, ctime` under `cfg(unix)`, zeros otherwise | compiles; blob identity degrades to (len, mtime). Windows has a file index through `GetFileInformationByHandle` (needs unsafe or a crate) |
| `llvq-runtime/src/store.rs:233, :320` | `File::try_lock` / `lock` (std, stable since Rust 1.89) | portable (LockFileEx underneath, *(memory, unverified)*) |
| `llvq-runtime/src/store.rs:303, :533, :704`; `prefix.rs:468` | write to a temp name, then `std::fs::rename` over the target | works (MoveFileEx with replace), but fails with "access denied" if another process holds the target open without `FILE_SHARE_DELETE` *(memory, unverified)*; a reader of a manifest during a write can make a pull fail transiently |
| `llvq-runtime/src/store.rs:666-704` | `import` copies, never hard-links (comment at :669-672) | no hard link anywhere in the store, so the NTFS question does not arise. `std::fs::copy` on ReFS Dev Drive block-clones on Windows 11 24H2 ([Dev Drive](https://learn.microsoft.com/en-us/windows/dev-drive/)) |
| `llvq-runtime/src/prefix.rs:544-564` | `create_private` with mode 0600, `make_dir` with 0700 under `cfg(unix)`; plain otherwise | compiles; the prefix cache files get the default ACL of `%LOCALAPPDATA%`, which is already per-user |
| `llvq-runtime/src/prefix.rs:637` | test asserts the 0600 bits under `cfg(unix)` | test only |
| `llvq-runtime/src/main.rs:348` | `ensure_server` spawns `llvq serve` in the background with `Command::new(current_exe)` | runs, but the child shares the console; closing the terminal kills it. Needs `CREATE_NO_WINDOW` or `DETACHED_PROCESS` through `std::os::windows::process::CommandExt::creation_flags` *(memory, unverified)* |
| `llvq-runtime/src/api.rs:1287` | `tokio::signal::ctrl_c` | portable |
| `llvq-cuda/src/modcache.rs:196` | cubin cache directory from `XDG_CACHE_HOME` or `HOME`, else an error | on Windows `HOME` is usually unset, so the default is an error; must become `%LOCALAPPDATA%\llvq\modules` |
| `llvq-llm/src/loader.rs:167, :475, :631`; `dflash.rs:146`; `inkling/expert_codes.rs:140` | `HOME` for `~/` expansion and the HF cache | measurement and test paths; the served runtime goes through the store. Should use one helper |
| `llvq-llm/src/inkling/resident.rs:37` | `std::os::unix::fs::FileExt::read_exact_at` (:923) | Metal-only module (`inkling/mod.rs:40`); a CUDA twin would need `std::os::windows::fs::FileExt::seek_read`, whose semantics differ (it moves the file pointer) |
| `llvq-llm/src/inkling/loader.rs:118`, `sealed.rs:606`, `loader.rs:323`, `dflash.rs:277` | mmap through `candle_core::safetensors::MmapedSafetensors` (memmap2 0.9.11 in `Cargo.lock`) | memmap2 supports Windows (CreateFileMapping) *(memory, unverified)*. The Inkling GPU load maps its checkpoint (`llvq-runtime/src/inkling.rs:478-497` into `inkling/loader.rs:112-118`); the Qwen sealed files are read with buffered reads (`llvq-llm/src/sealed.rs:511`), not mapped. A mapped file cannot be deleted while mapped on Windows *(memory, unverified)*: `llvq rm` of a served model must answer that |
| `llvq-runtime/src/banner.rs:28`, `main.rs:34` | colour only when stdout is a terminal (`IsTerminal`) | fine in Windows Terminal; old conhost needs VT processing enabled *(memory, unverified)* |

Absent from the code: `libc`, raw `mmap`, `std::os::unix` outside the two places above, signals other than Ctrl-C,
symlink creation, permission bits outside `prefix.rs`, `/tmp` outside tests (`corpus.rs:796`, `api.rs:1317`), library
names. The code never names `libnvrtc.so`, `libcuda.so` or a DLL: cudarc does (2.1).

Shell-outs (`Command::new`): 3 in `llvq-runtime` (build script `git`, the background server, a test `tar`), 31 in
`llvq-llm` and 28 in `llvq-cuda`, nearly all in bins and tests (`git` in `tetra_diag.rs:401`, `clang++` host-compile
tests in `llvq-cuda/tests`). None is on the served path.

## 2. cudarc, NVRTC and what the user's PC must hold

### 2.1 The pinned cudarc

`Cargo.lock` holds cudarc 0.17.8 and 0.19.8; the CUDA build uses 0.19.8 (candle-core 0.9.2 asks `version = "0.19.0"`).

- Windows is handled by its build script: link search paths include `C:/Program Files/NVIDIA GPU Computing Toolkit`,
  `C:/CUDA` and `lib/x64` (`cudarc-0.19.8/build.rs:334-392`). The dynamic-loading names are generated from
  `DLL_PREFIX`/`DLL_SUFFIX` and include `{lib}64_{major}.dll`, `{lib}64_{major}{minor}_0.dll` etc.
  (`cudarc-0.19.8/src/lib.rs:204-243`), which covers `nvrtc64_120_0.dll` and `cublas64_12.dll`. The README lists CUDA
  11.4 to 13.4 and does not mention Windows ([cudarc README](https://github.com/chelsea0x3b/cudarc)).
- Linking mode is not ours to choose. candle-core 0.9.2 declares cudarc with
  `["std","cublas","cublaslt","curand","driver","nvrtc","f16","f8","cuda-version-from-build-system","dynamic-linking"]`
  (`candle-core-0.9.2/Cargo.toml:159-172`), and cudarc panics when `dynamic-loading` and `dynamic-linking` meet
  (`build.rs:81-93`). So on Windows the exe imports `nvcuda.dll`, `nvrtc64_*.dll`, `cublas64_12.dll`,
  `cublasLt64_12.dll`, `curand64_10.dll` at load time (`build.rs:186-213`) and does not start if one is missing.
- candle-kernels 0.9.2 also links `cudart` dynamically and builds `libmoe` with `nvcc` (`candle-kernels-0.9.2/build.rs:46-52`),
  with an MSVC branch (`-D_USE_MATH_DEFINES`, no `-fPIC`). So the Windows build machine needs MSVC plus the CUDA toolkit;
  it cannot be cross-compiled from a Mac or Linux (5.1).
- `cuda-version-from-build-system` runs `nvcc --version` at build time (`build.rs:139-165`); `CUDARC_CUDA_VERSION=12040`
  removes the probe.

### 2.2 What must be present on the user's machine

| file | from | redistributable | size |
|---|---|---|---|
| `nvcuda.dll` (driver API) | the GeForce driver, already installed | no, not in Attachment A ([CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html)) | n/a |
| `nvrtc64_120_0.dll` + `nvrtc-builtins64_124.dll` (12.4) | toolkit `bin\` ([NVRTC guide](https://docs.nvidia.com/cuda/nvrtc/index.html), installation layout) | yes, Attachment A | the 12.9 NVRTC Windows wheel is 76.4 MB compressed ([PyPI](https://pypi.org/project/nvidia-cuda-nvrtc-cu12/#files)) |
| `cublas64_12.dll`, `cublasLt64_12.dll` | toolkit | yes | the largest part; one NVIDIA forum report gives about 531 MB for `cublasLt64_11.dll` ([forum](https://forums.developer.nvidia.com/t/windows-dll-sizes/235015)); the 12.x figure is unverified |
| `curand64_10.dll`, `cudart64_12.dll` | toolkit | yes | small to medium *(memory, unverified)* |

The licence terms that matter: the components ship in object form inside an application that adds material
functionality, only that application may use them, and they cannot be sold as a standalone SDK
([CUDA EULA §1.1.2, §2.2, Attachment A](https://docs.nvidia.com/cuda/eula/index.html)). The Linux archive already does
the same thing and says so (`ops/release/build-linux-cuda.sh:63-99`: it copies `libcudart`, `libcublas`, `libcublasLt`,
`libcurand`, `libnvrtc` and `libnvrtc-builtins` into `lib/`). On Windows the DLLs go next to `llvq.exe`: the
application directory is searched first ([DLL search order](https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order), *(memory, unverified)* on the exact order with `SetDefaultDllDirectories`).

NVRTC rules from the guide: each NVRTC works only with the builtins of the same toolkit; a newer NVRTC may emit PTX an
older driver rejects ([NVRTC guide §10.1-10.2](https://docs.nvidia.com/cuda/nvrtc/index.html)). The driver floor for
CUDA 12.4 Update 1 is 551.78 on Windows (550.54.15 on Linux)
([CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)). The installer must check it,
as `install.sh` does with `LLVQ_MIN_DRIVER` (`llvq-runtime/install.sh:33, :78-113`).

### 2.3 If NVRTC were not shipped

Not needed for the licence, and NVRTC is not the heavy part. For the record, here is what precompiling would cost:

- About 26 runtime compile sites in library code (`Cuda::on_stream` in `fused_cuda/runtime.rs:252, :553, :823`,
  `fused_cuda/moe.rs:126, :688`, `head.rs:59`, `moe_rows.rs:79`, `batch_cuda.rs:226-232`, `persist4e_cuda/decode.rs:269`,
  `install.rs:158-284`, `tree.rs:205-207`, eleven in `inkling/`). Each builds a text from defines (layout, tile, arms),
  so the set of units is a product of `LLVQ_NVRTC_ARCH` (`llvq-cuda/src/gpu.rs:33-49`, default `compute_89`), the tile
  (`LLVQ_TILE_BLOCKS`), the layout and the model shapes.
- There is already a compiled-module cache: `llvq-cuda/src/modcache.rs` stores the driver's cubin keyed by text SHA-256,
  arch, NVRTC version, driver version and sm (`modcache.rs:46-60`), used today only by the tree verify modules
  (`persist4e_cuda/tree.rs:207`; `gpu.rs:350-399`). Its key needs NVRTC loaded (`gpu.rs:196-204`), and a driver update
  invalidates every entry, so it cannot be the shipping format as is.
- The clean alternative, if ever wanted: at release time, compile the served set with NVRTC to cubin for `sm_89` and
  `sm_120` (and PTX for forward compatibility), key it by text SHA-256 and sm only, embed it, and keep NVRTC as the
  fallback on a miss. Cost: one list of served units per config, a few MB of cubin. What breaks: any unlisted
  `LLVQ_TILE_BLOCKS` or new card must fall back to NVRTC, so NVRTC stays in the archive anyway. Verdict: not worth it
  for Windows. Worth doing for start-up time on every OS: the cache comment measures a first start of the chain prefill
  at about 8.5 min on an L40S (`gpu.rs:385-389`), and extending `on_stream_cached` to every compile site is the cheaper
  fix.

What would shrink the archive is cuBLAS: patching candle to `fallback-dynamic-loading` so cuBLAS loads lazily, then
measuring whether the served decode calls it at all. Unknown today; the measurement is "start the served config with
`cublas*.dll` absent".

## 3. Performance on Windows that differs from Linux

| item | source | could move tok/s? | measurement |
|---|---|---|---|
| **WDDM submission and launch batching.** Under WDDM the OS schedules submissions, so the CUDA driver batches launches; latency-bound workloads hit a ceiling. With hardware-accelerated GPU scheduling (HAGS) CUDA uses "the same submission strategy followed on native Linux" | [NVIDIA blog, WSL2 performance](https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements); forum reports of about 5 µs per launch on Linux against about 25 µs average and 40-50 µs spikes under WDDM ([forum](https://forums.developer.nvidia.com/t/very-slow-kernel-launches/37345), anecdotal) | **yes, the first risk.** The project's own record: 48 % of the decode time per token was outside matmuls on Linux (memory note `overhead-dispatch-domine-le-decode`). At 25 µs against 5 µs per launch, a decode with a few hundred launches per token loses milliseconds per token. Size unknown | `nullkbench` (exists in `llvq-cuda`) with HAGS on and off; served tok/s on the same card under Linux and Windows. TCC, which removes WDDM, is not available on GeForce cards |
| **Silent spill to system memory.** Since driver 536.40, when VRAM runs out the driver can place allocations in shared system memory instead of failing; the per-app control is "CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" in the NVIDIA Control Panel | [Cognex guide](https://docs.cognex.com/deep-learning_400/web/EN/deep-learning/Content/Topics/optimization/gpu-disable-shared.htm), [NVIDIA forum](https://forums.developer.nvidia.com/t/cudamalloc-with-sysmem-fallback/347791); no official NVIDIA page fetched (the support article answered 403) | **yes, the second risk**, as a cliff rather than a slope: a run that would fail on Linux runs on Windows over PCIe. The 11-12 GB Inkling peak fits 16 GB, but the desktop compositor and browsers also hold VRAM under WDDM *(memory, unverified)* | after load and after the first 9,000-token prefill, read `cuMemGetInfo` (already used at `llvq-llm/src/batch.rs:294`) and refuse to serve if free memory is below a margin; ship a profile note telling the user to set "Prefer No Sysmem Fallback" for `llvq.exe`. Programmatic control through NVAPI profiles exists *(memory, unverified)* |
| **CPU path QoS on hybrid CPUs.** Windows lowers the QoS of minimized or occluded windows; Low and Utility QoS select efficient cores on battery; Eco always does. A process can opt out with `SetProcessInformation(ProcessPowerThrottling)` | [Quality of Service, Microsoft](https://learn.microsoft.com/en-us/windows/win32/procthread/quality-of-service) | **yes, the third risk**, for `inkcpu`/CPU serving: `llvq serve` started in the background by `main.rs:348` owns no window, so its QoS comes from heuristics | CPU tok/s with the console focused, minimized, and the server detached, on a laptop on battery and on AC |
| Defender real-time scan of a 9-10 GB file on first open | Dev Drive puts Defender in performance mode (asynchronous scan) on trusted volumes ([Dev Drive](https://learn.microsoft.com/en-us/windows/dev-drive/)) | load time only, not tok/s | first and second load time of the Inkling checkpoint on C: and on a Dev Drive |
| mmap through `CreateFileMapping` | memmap2 *(memory, unverified)* | the Inkling GPU path reads BF16 embedding rows from the mapping; page faults behave differently *(unknown)* | first-token time on a cold and a warm file |
| Pinned host memory | WSL2 lists pinned memory as limited ([CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)); for native WDDM no source found | no pinned host allocation found in the served code on a second grep; low | none until a pinned path is served |
| Timer resolution | not sourced | the decode does not sleep; `Instant` is QueryPerformanceCounter *(memory, unverified)*. The only sleep is the 100 ms poll at `main.rs:359`. Negligible | none |
| Large pages | `VirtualAlloc(MEM_LARGE_PAGES)` needs `SeLockMemoryPrivilege` *(memory, unverified)* | Linux does not use them either: no parity loss | none |
| Console output | not sourced | one write per streamed token, against tens of ms per token: negligible *(estimated)* | none |

## 4. WSL2 as an alternative or a first step

- **Runs unchanged?** Very likely. The Linux CUDA archive needs glibc 2.35 and libssl3 (`ops/release/build-linux-cuda.sh:9`):
  Ubuntu 22.04 or 24.04 under WSL2 has both. GPU access needs only the Windows driver; inside WSL one must **not**
  install a Linux driver, and the toolkit is not needed either since the archive carries its libraries
  ([CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)). Requirements: Windows 11, or Windows 10
  21H2+, GeForce/RTX in WDDM mode (same source). `install.sh` probes `nvidia-smi`; under WSL it lives in `/usr/lib/wsl/lib`,
  added to `PATH` by default ([wsl.conf `[gpu] appendLibPath`](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)),
  but "NVML does not support all the queries yet" (WSL guide), so the `compute_cap` query at `install.sh:83` must be
  checked on a real PC.
- **Overhead, per NVIDIA:** Blender within 1 % of native Linux; short-kernel worst case (GenomeWorks) "equal to or more
  than 90%" of native; launch latency "comparable to native Windows", with extra launch-plus-sync overhead from VMBUS
  calls; HAGS strongly recommended ([NVIDIA blog](https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements)).
  Our decode is short-kernel bound, so expect the worst-case end; the size is unknown until measured.
- **Traps:** the VM gets 50 % of host RAM and 25 % swap by default ([.wslconfig](https://learn.microsoft.com/en-us/windows/wsl/wsl-config));
  models must live in the Linux filesystem, not `/mnt/c` ([WSL filesystems](https://learn.microsoft.com/en-us/windows/wsl/filesystems));
  `localhostForwarding` is on by default, so a Windows browser reaches `127.0.0.1:11435`.

| | WSL2 | native |
|---|---|---|
| install friction | `wsl --install`, a reboot, a distro, then `curl … install.sh \| sh`: a developer's path, not a consumer's | unzip, or `winget install`; driver only |
| speed | same launch model as Windows with HAGS, plus VMBUS (NVIDIA: ≥ 90 % to ~100 % of Linux) | WDDM with HAGS; no VMBUS |
| VRAM | the same WDDM sysmem fallback applies (same driver) | same |
| maintenance | zero code, one doc page | a Windows CI job, a release job on a Windows runner with CUDA, a GPU test machine, signing |

## 5. Build, test and distribution

### 5.1 Building

- Rust: `x86_64-pc-windows-msvc` is Tier 1 with host tools, Windows 10+
  ([platform support](https://doc.rust-lang.org/rustc/platform-support.html)).
- From the Mac, `cargo-xwin` cross-compiles to MSVC with clang and a downloaded CRT/SDK, under Microsoft's licence
  ([cargo-xwin](https://github.com/rust-cross/cargo-xwin)). It can cover the CPU build and type-checking. It cannot cover
  `--features cuda`: candle-kernels runs `nvcc` in its build script, and there is no Windows nvcc on a Mac. C build
  scripts in the graph (`onig_sys` through `tokenizers`, `zstd-sys` through `parquet`) should build with clang-cl
  *(unverified)*. `native-tls` uses SChannel on Windows, so no OpenSSL to ship *(memory, unverified)*.
- The repository's Mac-side trick carries over: `CUDARC_CUDA_VERSION=12040 cargo clippy --target x86_64-pc-windows-msvc
  -p llvq-cuda --all-targets` type-checks the CUDA crate once its Cargo gate admits Windows (`cargo check` does not link).
  `llvq-llm --features cuda` can only be checked on a machine with nvcc.
- On GitHub Actions: `windows-latest` is Windows Server 2025 with Visual Studio 2022 17.14, Rust 1.100.1, LLVM 20, no
  CUDA toolkit ([runner image](https://github.com/actions/runner-images/blob/main/images/windows/Windows2025-Readme.md));
  the D: drive moves to ReFS from 2026-11-30 (same page). The CUDA toolkit must be installed by the job (a few GB, minutes).
  No GPU: the runner can test the CPU path, the server, the store, the prefix cache, and the Mac-side unit tests of
  `llvq-cuda` (host compile, `modcache`).

### 5.2 GPU tests on Windows

- GitHub's Windows GPU larger runner: $0.14/min, never free ([runner pricing](https://docs.github.com/en/billing/reference/actions-runner-pricing));
  its GPU model was not confirmed. If it is a T4 (sm_75, *(memory, unverified)*), it cannot run the served kernels: they
  use `cp.async` and `mma.sync.m16n8k16` (`llvq-cuda/kernels/pers_4et.cu:249, :280-291`), which need sm_80.
- AWS G6 (L4, Ada sm_89) on Windows: the Tesla driver runs in TCC mode, the gaming and GRID drivers in WDDM mode
  ([AWS NVIDIA drivers](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/install-nvidia-driver.html)). Only the gaming
  driver reproduces the user's WDDM. g6.xlarge is about $0.80/h on Linux in us-east-1
  ([doit](https://www.doit.com/compute/spot/us-east-1/g6.xlarge)); the Windows licence adds to it (amount unverified).
- TensorDock: consumer RTX 4090 (Ada, sm_89, WDDM) KVM VMs, Windows possible, about $0.25-0.40/h
  ([TensorDock](https://tensordock.com/gpu-4090), [gpuperhour](https://gpuperhour.com/providers/tensordock/rtx-4090)),
  stock varies.
- The owner's own PC with an RTX 4060 Ti 16 GB is the only exact match (card, VRAM, compositor, Defender) and costs nothing.

### 5.3 Packaging

- A zip: `llvq.exe`, the CUDA DLLs of 2.2, `licenses\` (the NVIDIA notice, as the Linux script writes at
  `build-linux-cuda.sh:98`). A CPU zip: the exe alone.
- An `install.ps1` twin of `install.sh`: reads the driver version and compute capability through `nvidia-smi`, refuses
  driver < 551.78 or sm < 8.9, picks CUDA or CPU, checks the SHA-256, unpacks to `%LOCALAPPDATA%\Programs\llvq`, adds it
  to the user `PATH`.
- scoop (a JSON manifest in a bucket repository) and winget (a manifest PR to `microsoft/winget-pkgs`) both point to the
  zip *(memory, unverified on their size limits for a multi-hundred-MB zip)*. MSI: not needed for a CLI.
- Signing: Azure Artifact Signing (ex Trusted Signing) Basic is $9.99/month, does not give instant SmartScreen trust, and
  is open to individuals in the USA and Canada only ([Microsoft code signing options](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/code-signing-options),
  [pricing](https://azure.microsoft.com/en-us/pricing/details/trusted-signing/)). For an individual in France this means
  an OV certificate from a CA, or shipping unsigned through winget/scoop, where SmartScreen does not prompt for a CLI
  installed by a package manager *(memory, unverified)*.
- Service or tray: none at first. `llvq run` already starts `llvq serve` in the background (`main.rs:337-362`); on
  Windows it needs the detach flags of 1.2. A Windows service is a later option.
- Default store: `%LOCALAPPDATA%\llvq` (not roaming, per-user). Ollama uses `%USERPROFILE%\.ollama` *(memory, unverified)*;
  either works, the point is to decide once in the platform layer. `LLVQ_HOME` keeps overriding.
- Long paths: the longest store path is `<home>\models\sha256-<64 hex>\<file>`, about 120 characters plus the home:
  under 260. Rust's std adds the `\\?\` prefix to long absolute paths *(memory, unverified)*.

## 6. Staged plan

| stage | content | gate | days | needs a Windows PC with an NVIDIA card | cost | risk |
|---|---|---|---|---|---|---|
| 0 | WSL2 page: `wsl --install`, Ubuntu 24.04, `.wslconfig` memory, models in ext4, HAGS on, "Prefer No Sysmem Fallback", then `install.sh` | `install.sh` passes its GPU check, `llvq run` of the 4B gives the same tokens as Linux (the token gate), tok/s recorded beside Linux | 1 | yes, for the gate (owner's PC) | 0 $ | `nvidia-smi --query-gpu=compute_cap` under WSL NVML; the speed loss |
| 1 | `cfg` cleanup (one `llvq_cuda` cfg from `build.rs`, 7 below); `llvq-cuda` and `llvq-llm` Cargo gates admit Windows; the platform module; a `windows-latest` CI job: CPU features, `cargo test -p llvq-runtime`, `llvq-cuda` lib tests, clippy of `llvq-cuda` for the Windows target | green CI on Windows; the Linux and Mac jobs unchanged; mutate one platform function and see a Windows test fail | 4 | no | CI minutes; Windows minutes are free on public repositories *(memory, unverified)* | the C build scripts under MSVC; a Linux-only assumption in a test |
| 2 | native CUDA: CUDA 12.4 toolkit + VS 2022 on the build machine; `--features cuda` builds; DLLs beside the exe; `oracle` first, then the bit-identity tests and the token gate of the 4B, 8B, 14B and Inkling against the Linux dumps | `oracle` passes; tokens equal to the Linux run on the same config; Inkling peak below 16 GB with the 9,000-token prompt, read by `cuMemGetInfo` | 4 | yes (sm_89: the owner's 4060 Ti, or a 4090/L4-gaming VM) | 0 $ on the owner's PC; ~5-10 $ on a rented VM *(estimated)* | candle-kernels under MSVC; NVRTC header resolution on Windows; bit identity holds only if PTX and driver match the Linux run (same arch, same NVRTC version) |
| 3 | throughput: the served configs on Windows against Linux on the same card class; the items of §3 one by one: HAGS on/off, sysmem fallback on/off near the VRAM edge, Defender (C: against Dev Drive) for load time, the CPU path focused/minimized/detached | a prereg before the first measurement; medians with ranges; Linux reference on the same card (the 4060 Ti under Linux, or WSL2 as the stand-in) | 3 | yes; the comparison needs Linux on the same card (dual boot, or WSL2) | 0 $ on the owner's PC | WDDM launch cost may force CUDA Graphs, which hard rule 3 forbids in the core: an operator decision |
| 4 | packaging: zip on a Windows runner, `install.ps1`, scoop bucket, winget manifest, NVIDIA notices; signing decided | a clean Windows VM with the driver only: `install.ps1`, `llvq run`, the token gate | 3 | the final check, yes | signing 0 to a few hundred € a year *(estimated)* | archive size; SmartScreen; a stale driver on the user's PC |

Total: about 15 working days for stages 1 to 4, plus 1 for stage 0. Rented GPU time, if the owner's PC is not used:
below 20 $ *(estimated)*.

Cannot be verified from a Mac: anything CUDA on Windows (the build with nvcc and MSVC, DLL resolution, NVRTC on Windows,
bit identity, the token gate), WDDM launch cost, sysmem fallback behaviour, the WSL2 install path and its NVML queries,
Defender on a large file, QoS on a hybrid CPU, the installer, SmartScreen. From the Mac one can do the `cfg` cleanup, the
platform layer, `cargo xwin check` of the CPU build, and the clippy of `llvq-cuda` for the Windows target.

## 7. What "clean" means here

Two separate cleanups. The first is the larger one and is not about Windows at all.

1. **Name the backend, not the OS.** `llvq-llm/build.rs` already emits `ink_glue` from target and features. Have it
   emit one more cfg, `llvq_cuda`, when `feature = "cuda"` and the target is Linux or Windows, and replace
   `all(target_os = "linux", feature = "cuda")` with `llvq_cuda` everywhere. Same for `llvq-cuda`, whose 28 plain
   `cfg(target_os = "linux")` become `cfg(llvq_cuda)` from its own build script, and the two Cargo target tables become
   `cfg(any(target_os = "linux", target_os = "windows"))`. Mechanical, about 320 lines, no logic change; the Linux build
   is bit-identical by construction since the cfg is true exactly where it was. After it, no line of model or decode code
   names an OS.
2. **One platform module for what the OS really decides.** A small crate `llvq-platform` (unsafe allowed, at the OS
   boundary only, since `llvq-runtime` forbids unsafe: `llvq-runtime/Cargo.toml` `[lints.rust] unsafe_code = "forbid"`),
   one file per OS behind one interface:

   ```text
   llvq-platform/src/lib.rs        pub fn data_dir(), cache_dir(), home_expand()
                                   pub fn create_private(), make_private_dir()
                                   pub fn file_identity()          (dev+inode+ctime | volume serial+file index)
                                   pub fn spawn_detached()          (setsid-free Command | CREATE_NO_WINDOW|DETACHED_PROCESS)
                                   pub fn read_at()                 (pread | seek_read)
                                   pub fn high_qos_for_this_process()   (no-op | SetProcessInformation)
                                   pub fn enable_console_colors()   (no-op | VT processing)
                                   pub fn cuda_library_note()       (driver hint text, DLL names for errors)
   llvq-platform/src/unix.rs
   llvq-platform/src/windows.rs
   ```

   Sites this removes from model, store and runtime code: `store.rs` 120 and 209-215, `prefix.rs` 544-564 (4 `cfg`),
   `main.rs:348`, `modcache.rs:196`, `loader.rs` 167/475/631, `dflash.rs:146`, `expert_codes.rs:140`,
   `inkling/resident.rs:37`: 16 sites, 7 of them `cfg` blocks. Signals need nothing (`tokio::signal::ctrl_c` is
   portable); mmap stays in candle/memmap2; library discovery stays in cudarc, with the platform module only naming
   the DLLs in its error text.

Net: from 328 OS-named `cfg` lines plus 16 OS-API sites spread over about 90 files, to zero OS names outside
`llvq-platform`, two build scripts and three Cargo tables.
