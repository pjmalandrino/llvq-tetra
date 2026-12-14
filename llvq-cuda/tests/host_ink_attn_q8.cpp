// Runs the int8 attention kernels of Inkling 2 Mini (`llvq-llm/kernels/ink_attn_q8.cu`,
// after `ink_attn.cu` as NVRTC sees them) on the CPU through host_grid.h: real
// 32-lane warps and real shuffles, one CTA at a time. A harness, not a
// reference: `tests/ink_attn_q8_matches_dense.rs` builds the inputs, decodes
// the weights with `llvq_artifact::RawTensor::to_f32` (the Mac reading's
// decoder) and checks the outputs. Built with -ffp-contract=off, so the text
// runs as written; what NVRTC contracts is not modelled (the kernel spells
// every rounding with an intrinsic).
//
// stdin : one command, a u8 tag then its arguments, little-endian
//   'P' u32 h, rows, q_rows, k_rows; f32 xq[h], xk[h], xv[h]; u8 codes[rows*h]; u32 pairs[rows*h/64]
//   'O' u32 din, rows; f32 av[din], gate[din]; u8 codes[rows*din]; u32 pairs[rows*din/64]
//   'W' u32 cols, rows, off, n; u8 codes[rows*cols]; u32 pairs[rows*cols/64]
// stdout: u64 count of output words still holding the poison, then the output (f32).

#include "host_grid.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#undef __shared__
#define __shared__ static
#define MV_TG 256u
#define FIN_TG 128u
#define Q8_MAX_DIN 4096u
namespace ia {
#include "../../llvq-llm/kernels/ink_attn.cu"
#include "../../llvq-llm/kernels/ink_attn_q8.cu"
}  // namespace ia
#undef __shared__
#define __shared__
using ia::u32;

static const unsigned POISON = 0x7fc0dead;

template <class T>
static std::vector<T> rd(size_t n) {
    std::vector<T> v(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) {
        std::fprintf(stderr, "short read\n");
        std::exit(2);
    }
    return v;
}

template <class T>
static T rd1() {
    return rd<T>(1)[0];
}

// The codes in a buffer of 16-byte words, as the device allocation is aligned.
static std::vector<uint4> codes16(size_t bytes) {
    std::vector<uint4> v((bytes + 15) / 16);
    if (bytes && std::fread(v.data(), 1, bytes, stdin) != bytes) {
        std::fprintf(stderr, "short read\n");
        std::exit(2);
    }
    return v;
}

static void emit(const std::vector<float>& out) {
    unsigned long long left = 0;
    for (float f : out) {
        unsigned b;
        std::memcpy(&b, &f, 4);
        left += b == POISON;
    }
    std::fwrite(&left, 8, 1, stdout);
    std::fwrite(out.data(), 4, out.size(), stdout);
}

static std::vector<float> poisoned(size_t n) {
    std::vector<float> v(n);
    for (auto& f : v) std::memcpy(&f, &POISON, 4);
    return v;
}

int main() {
    const unsigned char tag = rd1<unsigned char>();
    if (tag == 'P') {
        const u32 h = rd1<u32>(), rows = rd1<u32>(), q_rows = rd1<u32>(), k_rows = rd1<u32>();
        auto xq = rd<float>(h), xk = rd<float>(h), xv = rd<float>(h);
        auto codes = codes16((size_t)rows * h);
        auto pairs = rd<u32>((size_t)rows * h / 64);
        auto out = poisoned(rows);
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_products_q8(xq.data(), xk.data(), xv.data(), reinterpret_cast<const u32*>(codes.data()), pairs.data(),
                               out.data(), h, rows, q_rows, k_rows);
        });
        emit(out);
    } else if (tag == 'O') {
        const u32 din = rd1<u32>(), rows = rd1<u32>();
        auto av = rd<float>(din), gate = rd<float>(din);
        auto codes = codes16((size_t)rows * din);
        auto pairs = rd<u32>((size_t)rows * din / 64);
        auto out = poisoned(rows);
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_out_q8(av.data(), gate.data(), reinterpret_cast<const u32*>(codes.data()), pairs.data(), out.data(), din,
                          rows);
        });
        emit(out);
    } else if (tag == 'W') {
        const u32 cols = rd1<u32>(), rows = rd1<u32>(), off = rd1<u32>(), n = rd1<u32>();
        auto codes = codes16((size_t)rows * cols);
        auto pairs = rd<u32>((size_t)rows * cols / 64);
        auto out = poisoned(n);
        hostgrid::launch_seq((n + 255) / 256, 256, [&] {
            ia::ad_widen_q8(reinterpret_cast<const unsigned char*>(codes.data()), pairs.data(), out.data(), off, n, cols);
        });
        emit(out);
    } else {
        std::fprintf(stderr, "unknown command %c\n", tag);
        return 2;
    }
    return 0;
}
