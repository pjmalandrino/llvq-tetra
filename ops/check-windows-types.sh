#!/usr/bin/env bash
# Type-check the Windows build (x86_64-pc-windows-msvc) on a Mac or a Linux box, with nothing linked and nothing run.
#
#   ops/check-windows-types.sh check  -p llvq-platform --all-targets
#   ops/check-windows-types.sh clippy -p llvq-runtime --all-targets                  # the CPU build: server and store
#   ops/check-windows-types.sh clippy -p llvq-cuda --all-targets                     # the CUDA crate, cudarc included
#   ops/check-windows-types.sh clippy -p llvq-llm --features cuda --all-targets      # the CUDA half of the model
#
# Pass clippy's own flags with CLIPPY_FLAGS="-D warnings", not after `--`: this script appends --target and
# --target-dir to the cargo command line, and after `--` they would reach clippy-driver.
#
# What it proves: rustc's types and clippy's lints for Windows, cfg by cfg, on the code this repository owns. What it
# does not prove: anything a Windows machine executes or links, and the C and CUDA side of the build. `cargo check`
# runs build scripts but links no binary, so the build scripts only need to succeed: ring, onig_sys and zstd-sys
# want a C compiler with the MSVC headers, candle-kernels wants nvcc and a CUDA root, cudarc wants a CUDA version.
# This script hands them stand-ins in a directory of its own, as ops/check-linux-cuda.sh does for Linux: a C compiler
# that writes empty objects (and runs the host clang to preprocess or probe), an archiver that writes empty archives,
# an nvcc that answers --version and --list-gpu-code and writes empty files, and CUDARC_CUDA_VERSION=12040. A real
# Windows build (docs/windows.md, the checklist) is the only check of those.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=${LLVQ_WINDOWS_CHECK_DIR:-${TMPDIR:-/tmp}/llvq-windows-check}
T=x86_64-pc-windows-msvc
rustup target list --installed | grep -qx "$T" || { echo "refused: rustup target add $T" >&2; exit 1; }
mkdir -p "$W/bin" "$W/cuda/include"
: > "$W/cuda/include/cuda.h"
cat > "$W/bin/fakecc" <<'EOS'
#!/bin/bash
comp=0; for a in "$@"; do [ "$a" = "-c" ] && comp=1; done
if [ $comp = 0 ]; then exec clang "$@"; fi
out=""; prev=""
for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; case "$a" in -o?*) out="${a#-o}";; -Fo*) out="${a#-Fo}";; esac; prev="$a"; done
[ -n "$out" ] && : > "$out"
exit 0
EOS
cat > "$W/bin/fakear" <<'EOS'
#!/bin/bash
for a in "$@"; do case "$a" in /OUT:*|-out:*) : > "${a#*:}";; *.a|*.lib) : > "$a";; esac; done
exit 0
EOS
cat > "$W/bin/nvcc" <<'EOS'
#!/bin/bash
for a in "$@"; do [ "$a" = "--list-gpu-code" ] && { printf 'sm_80\nsm_86\nsm_89\nsm_90\n'; exit 0; }; done
for a in "$@"; do [ "$a" = "--version" ] && { echo "Cuda compilation tools, release 12.4, V12.4.131"; exit 0; }; done
out=""; prev=""
for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; [ "$prev" = "--output-file" ] && out="$a"; prev="$a"; done
[ -n "$out" ] && : > "$out"
exit 0
EOS
chmod +x "$W/bin/"*
export PATH="$W/bin:$PATH" CC_x86_64_pc_windows_msvc="$W/bin/fakecc" CXX_x86_64_pc_windows_msvc="$W/bin/fakecc" \
  AR_x86_64_pc_windows_msvc="$W/bin/fakear" CUDA_COMPUTE_CAP=89 CUDARC_CUDA_VERSION=12040 CUDA_PATH="$W/cuda"
cd "$REPO"
# bindgen_cuda include_str!s one PTX per kernel file, which the stand-in nvcc does not always write: an empty one for
# each name it lists, in every candle-kernels output directory, before the build that reads them.
run() {
  if [ -n "${CLIPPY_FLAGS:-}" ]; then
    nice -n 10 cargo "$@" --target "$T" --target-dir "$W/target" -- ${CLIPPY_FLAGS}
  else
    nice -n 10 cargo "$@" --target "$T" --target-dir "$W/target"
  fi
}
if ! run "$@" 2>"$W/first.err"; then
  if grep -q "candle-kernels.*\.ptx\`: No such file" "$W/first.err" || grep -q "couldn't read .*candle-kernels" "$W/first.err"; then
    for d in "$W"/target/$T/*/build/candle-kernels-*/out; do
      for n in affine binary cast conv fill indexing quantized reduce sort ternary unary; do [ -f "$d/$n.ptx" ] || : > "$d/$n.ptx"; done
    done
    run "$@"
  else
    cat "$W/first.err" >&2; exit 1
  fi
else
  cat "$W/first.err" >&2
fi
