# llvq on Windows

The only Windows machine that has run llvq is a CI runner (`windows-latest`, no GPU): it builds the CPU binary, runs
`llvq --version` and the library tests of three crates (§1). Everything else on this page is UNVERIFIED, the CUDA
build, the speed and the installer included: it is written from the documentation it cites and from type-checks run
on a Mac, and the checklist of §5 is how each one becomes a fact. No speed is given for Windows, because none has been
measured. The study behind this page, with its sources, is
[`archive/windows-port-2026-12-12.md`](archive/windows-port-2026-12-12.md).

## 1. What exists today

Stage 1 of the port (2026-12-13) made the code ready for a Windows build. CI builds the CPU binary; the CUDA build
waits for a Windows PC.

- The CUDA backend is a cfg, `llvq_cuda`, set by `llvq-cuda/build.rs`, `llvq-llm/build.rs` and
  `llvq-runtime/build.rs` on Linux and Windows. No model or decode code names an operating system.
  `python3 ops/check_os_gates.py` fails on any system gate outside `llvq-platform` that its list does not explain.
- `llvq-platform` holds the system calls: the store under `%LOCALAPPDATA%\llvq`, the compiled-module cache under
  `%LOCALAPPDATA%\llvq\modules`, a blob's identity from its volume and file index, a background server detached
  from its console, ANSI colour switched on for the console, the server kept out of power throttling, notes on a
  store root that is relative, on a network share or past `MAX_PATH`, and a guard against the silent spill of VRAM
  to system memory (§4).
- `ops/check-windows-types.sh` type-checks the whole workspace for `x86_64-pc-windows-msvc`, the CUDA half included,
  with stand-in C and CUDA compilers. It passes with clippy's zero warnings
  ([journal](mesures/windows-stage1-2026-12-13.txt)). It links nothing and runs nothing.
- CI has two Windows jobs. `windows-types` runs the type-check above on Linux. `windows` builds the CPU binary on
  `windows-latest` with MSVC, runs `llvq --version`, then `cargo test -p llvq-platform -p llvq-runtime -p llvq-llm
  --lib`. Its first run (2026-12-13, [journal](mesures/windows-ci-first-run-2026-12-13.txt)) built and ran the binary,
  passed the Win32 tests of `llvq-platform` (`the_constants_match_windows_sys`, `this_process_can_opt_out`, the
  positioned reads through `seek_read`), and failed 11 tests on four causes, fixed since and not yet rerun on Windows.
- The checkout is LF on every OS (`.gitattributes`). A CRLF checkout, which `core.autocrlf=true` (Git for Windows'
  default) makes without it, would hash the kernel texts `include_str!` embeds differently from Linux and compile
  other bytes. `no_embedded_text_carries_a_carriage_return` refuses such a checkout by file name.
- A model directory is told from a Hub repo id by the shape of the string, Windows shapes included on every OS:
  `C:\…`, `C:/…`, `\\server\share\…`, `\\?\…`, `.\…`, `~\…`.

There is no Windows archive, no CUDA build for Windows, and no `install.ps1` that has run. The two routes below are
what to try, in this order.

## 2. Route 1: WSL2, the Linux archive unchanged

WSL2 runs the Linux CUDA archive on the Windows driver, with no code change. NVIDIA reports WSL2 within 1 % of native
Linux on long kernels and at 90 % or more on short ones ([NVIDIA blog](https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements));
llvq's decode is made of short kernels, so expect the low end until it is measured.

What the PC needs: Windows 11, or Windows 10 21H2 or later; a GeForce or RTX card of compute capability 8.9 or newer
(RTX 40xx, RTX 50xx); the NVIDIA Windows driver 551.78 or newer. Do **not** install a Linux NVIDIA driver inside WSL:
the Windows driver serves WSL ([CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)). The CUDA
toolkit is not needed; the archive carries its CUDA libraries.

In PowerShell, as administrator:

```powershell
wsl --install -d Ubuntu-24.04        # then reboot, and create the Linux user when Ubuntu starts
wsl --update
```

Give the VM enough memory for the model and its peak: by default it gets half of the host's RAM
([`.wslconfig`](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)). In `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=24GB
```

Then `wsl --shutdown` and start Ubuntu again. In Windows: Settings, System, Display, Graphics, "Hardware-accelerated
GPU scheduling" on, then reboot. In the NVIDIA Control Panel, Manage 3D settings, Global Settings, "CUDA - Sysmem
Fallback Policy": "Prefer No Sysmem Fallback" (§4).

Inside Ubuntu:

```bash
nvidia-smi                                                   # the Windows driver, seen from WSL
nvidia-smi --query-gpu=driver_version,compute_cap,name --format=csv,noheader   # install.sh reads this line
curl -fsSL https://github.com/pjmalandrino/llvq-tetra/releases/latest/download/install.sh | sh
llvq run <model>                                             # a model of llvq-runtime/README.md
```

Keep the store in the Linux file system (the default, `~/.llvq`), never under `/mnt/c`: files across the 9P bridge
load several times slower ([WSL file systems](https://learn.microsoft.com/en-us/windows/wsl/filesystems)). A browser
on Windows reaches the server at `http://127.0.0.1:11435`, since WSL forwards localhost by default.

One risk is known: the WSL guide says NVML does not support every query yet, and `install.sh` asks NVML for the
compute capability. If that line comes back empty, `LLVQ_SKIP_GPU_CHECK=1` installs the CUDA flavor without the check.

## 3. Route 2: a native build

### 3.1 What the build machine needs

- Visual Studio 2022 Build Tools with the "Desktop development with C++" workload (MSVC, the Windows SDK).
- The CUDA toolkit 12.4 for Windows: `candle-kernels` runs `nvcc` in its build script, and cudarc links the CUDA
  import libraries. It cannot be cross-compiled from a Mac or from Linux.
- Rust 1.95.0 (`rust-toolchain.toml`), target `x86_64-pc-windows-msvc`.

```powershell
$env:CUDA_COMPUTE_CAP = "89"
$env:CUDARC_CUDA_VERSION = "12040"
cargo build --release -p llvq-runtime --features cuda --bin llvq   # the CUDA build
cargo build --release -p llvq-runtime --bin llvq                   # the CPU build
```

### 3.2 What the user's PC needs

The NVIDIA driver, 551.78 or newer (the floor of CUDA 12.4 Update 1 on Windows,
[release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)). Nothing else: no toolkit, no
compiler. The binary loads these DLLs at start, because candle links cuBLAS, cuBLASLt and cuRAND dynamically, and
does not start if one is missing:

| file | from | shipped in the archive |
|---|---|---|
| `nvcuda.dll` | the NVIDIA driver | no: not redistributable, and the driver must match the card |
| `nvrtc64_120_0.dll`, `nvrtc-builtins64_124.dll` | the toolkit's `bin\` | yes, Attachment A of the CUDA EULA |
| `cublas64_12.dll`, `cublasLt64_12.dll` | the toolkit | yes, Attachment A |
| `curand64_10.dll`, `cudart64_12.dll` | the toolkit | yes, Attachment A |

The terms of [Attachment A](https://docs.nvidia.com/cuda/eula/index.html): the files ship inside an application that
adds material function, only that application uses them, and the NVIDIA notice goes with them, in `licenses\`, as the
Linux archive does (`ops/release/build-linux-cuda.sh`). The DLLs sit beside `llvq.exe`, the first directory Windows
searches. NVRTC must come with its own builtins from the same toolkit. The driver is never shipped.

### 3.3 Installing

`ops/windows/install.ps1` is the twin of `llvq-runtime/install.sh` for an archive that does not exist yet. It reads
the driver and the compute capability through `nvidia-smi`, refuses a driver older than 551.78 or a card older than
compute capability 8.9 for the CUDA flavor and falls back to the CPU flavor, checks the archive's SHA-256, unpacks it
to `%LOCALAPPDATA%\Programs\llvq`, and adds that directory to the user's `PATH`. With no release to download it is
run on a local zip:

```powershell
powershell -ExecutionPolicy Bypass -File ops\windows\install.ps1 -Url C:\path\llvq-0.1.5-windows-x86_64-cuda.zip -Sha256 <hex>
```

## 4. Windows behaviours llvq handles

**Silent spill to system memory.** Since driver 536.40 Windows may place what the card cannot hold in shared system
memory, so a model that would fail on Linux runs over PCIe, many times slower, with no error. Before it loads a
Qwen3 file, the server reads the card's free memory (`cuMemGetInfo`) and refuses weights larger than it; after any
load it prints a line when less than 1.5 GiB (*estimated*) plus a 5 % margin is left. `LLVQ_SYSMEM_CHECK` = `refuse`
(default), `warn` or `off`. The surer fix is the control panel setting "CUDA - Sysmem Fallback Policy: Prefer No
Sysmem Fallback" for `llvq.exe`, which makes the driver fail instead of spill; with it set, `warn` is enough.

**Power throttling.** Windows slows a process with no foreground window (EcoQoS): on battery, and on hybrid CPUs,
it moves the process to the efficient cores. The server `llvq run` starts in the background has no window. `llvq serve` opts out
through `SetProcessInformation(ProcessPowerThrottling)` and prints a line if Windows refuses.

**The background server.** `llvq run` starts `llvq serve` with `DETACHED_PROCESS` and a process group of its own, so
closing the terminal does not end it and a Ctrl-C there does not reach it.

**The store.** `%LOCALAPPDATA%\llvq`, not roaming, unless `LLVQ_HOME` names another place. The server names a
relative root, a network share (mapped files and locks over SMB), and a root whose paths pass `MAX_PATH`; Rust's std
opens long paths in their `\\?\` form, another program may not. A model file mapped by a running server cannot be
deleted on Windows: stop the model before `llvq rm`.

## 5. The day a Windows PC is available

In this order; each step names what it proves. Record every output in a journal under `docs/mesures/`, and a
prereg comes before step 8, the first measurement.

1. **WSL2 route** (§2), on the PC's own card: `install.sh` passes its GPU check, and `llvq run` of the 4B gives the
   tokens of the Linux run on the same prompt. Stage 0 of the plan.
2. **Native CPU build**: `cargo build --release -p llvq-runtime --bin llvq`, then `cargo test -p llvq-platform -p
   llvq-runtime -p llvq-llm --lib`. The CI job `windows` runs the debug form of both on every pull request (§1); on
   the PC, the release build and the integration tests (`cargo test -p llvq-runtime`) are what is new.
3. **Native CUDA build** (§3.1): proves candle-kernels under MSVC, cudarc's Windows library names, and the link
   against `cuda.lib`, `nvrtc.lib`, `cublas.lib`.
4. **DLLs**: copy the DLLs of §3.2 beside `llvq.exe`, rename one away, check that the error names it; on a PC whose
   `PATH` holds no toolkit, `llvq.exe --version` starts.
5. **`oracle` first** (hard rule 10): `cargo run --release -p llvq-llm --features cuda --bin oracle`, every backend
   it lists agreeing.
6. **Bit identity against Linux**: the served 4B, 8B, 14B and Inkling configs, `LLVQ_CONFIG=configs/... mmlu` and the
   token gate of the speculative path, compared with the Linux dumps of the same config, same NVRTC version and same
   arch (`compute_89`). A difference here is a finding, not a tolerance.
7. **Store and server**: `llvq pull`, `llvq run` from a terminal that is then closed (the server lives on), `llvq rm`
   of a loaded model (record what Windows answers: a mapped file cannot be deleted), a store under `\\server\share` and one under a 200-character path (the
   notes appear), `NO_COLOR` and an old `conhost` (no raw escape codes).
8. **Speed** (prereg first): `llvq-cuda`'s `planesbench` and the served tok/s of the 4B on the same card under WSL2
   and native, medians with ranges round by round (METHODE.md §2). Never divided against a Linux card.
9. **WDDM launch overhead**: `nullkbench` with hardware-accelerated GPU scheduling on and off; the per-launch cost is
   what decides whether Windows needs CUDA Graphs, which hard rule 3 keeps out of the core: an operator decision.
10. **Sysmem fallback**: with the control panel policy at "Driver Default", load the 14B beside a program holding
   VRAM until the refusal of §4 fires; at `LLVQ_SYSMEM_CHECK=warn`, read the tok/s of the spilled run; with "Prefer No
   Sysmem Fallback", check that the driver fails instead. Confirms that `cuMemGetInfo` counts dedicated memory only.
11. **Background priority**: CPU tok/s of `llvq serve` with the console focused, minimized, and detached by `llvq
   run`, on a laptop on battery and on AC, with the opt-out of §4 and without it (`this_process_can_opt_out` already
   says whether Windows accepts it).
12. **`install.ps1`** on a clean Windows VM that holds the driver only.
