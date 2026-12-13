// Runs the four-rows-a-warp int8 attention kernels of Inkling 2 Mini
// (`llvq-llm/kernels/ink_attn_quad.cu`, after `ink_attn.cu`, `ink_attn_q8.cu`
// and `ink_attn_rows_q8.cu` as NVRTC sees them) and, on the same inputs,
// today's kernels, on the CPU through host_grid.h: real 32-lane warps and real
// shuffles, one CTA at a time. A harness, not a reference:
// `tests/ink_attn_quad_matches_q8.rs` builds the inputs and compares the two
// outputs byte for byte. Built with -ffp-contract=off.
//
// stdin : one command, a u8 tag then its arguments, little-endian
//   'P' u32 h, rows, q_rows, k_rows, xoff; f32 xq[xoff + h], xk[xoff + h],
//       xv[xoff + h]; u8 codes[rows*h]; u32 pairs[rows*h/64]. The inputs are
//       read from element xoff of their buffers (xoff 1: off 16 bytes).
//       `ad_products_q8q` against `ad_products_q8`.
//   'O' u32 din, rows; f32 av[din], gate[din]; u8 codes[rows*din];
//       u32 pairs[rows*din/64]. `ad_out_q8q` against `ad_out_q8`.
//   'p' u32 h, rows, q_rows, k_rows, t, x_stride, xk_off, xv_off;
//       f32 x[t * x_stride]; codes; pairs. The rows packed by `ad_pack_rows`,
//       then `ad_products_rows_q8q` against `ad_products_rows_q8w`.
//   'o' u32 din, rows, t, av_stride, g_stride; f32 av[t * av_stride],
//       gate[t * g_stride]; codes; pairs. The gate pack, then
//       `ad_out_rows_q8q` against `ad_out_rows_q8w`.
// stdout: u64 count of the quad output's words still holding the poison, u64
//         the same for today's output, then the quad output (f32), then
//         today's (f32), each t * rows words (t = 1 for 'P' and 'O').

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
#include "../../llvq-llm/kernels/ink_attn_rows_q8.cu"
#include "../../llvq-llm/kernels/ink_attn_rows.cu"
#include "../../llvq-llm/kernels/ink_attn_quad.cu"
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

// Floats in a buffer of 16-byte words, as a device allocation is aligned.
static std::vector<float4> floats16(size_t n) {
    std::vector<float4> v((n + 3) / 4 + 1);
    if (n && std::fread(v.data(), 4, n, stdin) != n) {
        std::fprintf(stderr, "short read\n");
        std::exit(2);
    }
    return v;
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

static unsigned long long poisoned_words(const std::vector<float>& out) {
    unsigned long long left = 0;
    for (float f : out) {
        unsigned b;
        std::memcpy(&b, &f, 4);
        left += b == POISON;
    }
    return left;
}

static void emit(const std::vector<float>& quad, const std::vector<float>& today) {
    const unsigned long long a = poisoned_words(quad), b = poisoned_words(today);
    std::fwrite(&a, 8, 1, stdout);
    std::fwrite(&b, 8, 1, stdout);
    std::fwrite(quad.data(), 4, quad.size(), stdout);
    std::fwrite(today.data(), 4, today.size(), stdout);
}

static std::vector<float> poisoned(size_t n) {
    std::vector<float> v(n);
    for (auto& f : v) std::memcpy(&f, &POISON, 4);
    return v;
}

static u32 quad_blocks(u32 rows) {
    const u32 per = QUAD_TG / 32u * QUAD_R;
    return (rows + per - 1u) / per;
}

int main() {
    const unsigned char tag = rd1<unsigned char>();
    if (tag == 'P') {
        const u32 h = rd1<u32>(), rows = rd1<u32>(), q_rows = rd1<u32>(), k_rows = rd1<u32>(), xoff = rd1<u32>();
        auto xq = floats16(xoff + h), xk = floats16(xoff + h), xv = floats16(xoff + h);
        const float* q = reinterpret_cast<const float*>(xq.data()) + xoff;
        const float* k = reinterpret_cast<const float*>(xk.data()) + xoff;
        const float* v = reinterpret_cast<const float*>(xv.data()) + xoff;
        auto codes = codes16((size_t)rows * h);
        auto pairs = rd<u32>((size_t)rows * h / 64);
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto quad = poisoned(rows), today = poisoned(rows);
        hostgrid::launch_seq(quad_blocks(rows), QUAD_TG, [&] {
            ia::ad_products_q8q(q, k, v, c, pairs.data(), quad.data(), h, rows, q_rows, k_rows);
        });
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_products_q8(q, k, v, c, pairs.data(), today.data(), h, rows, q_rows, k_rows);
        });
        emit(quad, today);
    } else if (tag == 'O') {
        const u32 din = rd1<u32>(), rows = rd1<u32>();
        auto av = rd<float>(din), gate = rd<float>(din);
        auto codes = codes16((size_t)rows * din);
        auto pairs = rd<u32>((size_t)rows * din / 64);
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto quad = poisoned(rows), today = poisoned(rows);
        hostgrid::launch_seq(quad_blocks(rows), QUAD_TG, [&] {
            ia::ad_out_q8q(av.data(), gate.data(), c, pairs.data(), quad.data(), din, rows);
        });
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_out_q8(av.data(), gate.data(), c, pairs.data(), today.data(), din, rows);
        });
        emit(quad, today);
    } else if (tag == 'p') {
        const u32 h = rd1<u32>(), rows = rd1<u32>(), q_rows = rd1<u32>(), k_rows = rd1<u32>();
        const u32 t = rd1<u32>(), x_stride = rd1<u32>(), xk_off = rd1<u32>(), xv_off = rd1<u32>();
        auto x = rd<float>((size_t)t * x_stride);
        auto codes = codes16((size_t)rows * h);
        auto pairs = rd<u32>((size_t)rows * h / 64);
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto xw = poisoned((size_t)t * x_stride);
        hostgrid::launch_seq((t * x_stride + 255) / 256, 256, [&] {
            ia::ad_pack_rows(x.data(), x.data(), xw.data(), x_stride, t, x_stride, 0u, 0u);
        });
        auto quad = poisoned((size_t)t * rows), today = poisoned((size_t)t * rows);
        hostgrid::launch_seq(quad_blocks(rows), QUAD_TG, [&] {
            ia::ad_products_rows_q8q(xw.data(), c, pairs.data(), quad.data(), h, rows, q_rows, k_rows, t, x_stride, xk_off,
                                     xv_off);
        });
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_products_rows_q8w(xw.data(), c, pairs.data(), today.data(), h, rows, q_rows, k_rows, t, x_stride, xk_off,
                                     xv_off);
        });
        emit(quad, today);
    } else if (tag == 'o') {
        const u32 din = rd1<u32>(), rows = rd1<u32>(), t = rd1<u32>(), av_stride = rd1<u32>(), g_stride = rd1<u32>();
        auto av = rd<float>((size_t)t * av_stride);
        auto gate = rd<float>((size_t)t * g_stride);
        auto codes = codes16((size_t)rows * din);
        auto pairs = rd<u32>((size_t)rows * din / 64);
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto xg = poisoned((size_t)t * din);
        hostgrid::launch_seq((t * din + 255) / 256, 256, [&] {
            ia::ad_pack_rows(av.data(), gate.data(), xg.data(), din, t, av_stride, g_stride, 1u);
        });
        auto quad = poisoned((size_t)t * rows), today = poisoned((size_t)t * rows);
        hostgrid::launch_seq(quad_blocks(rows), QUAD_TG, [&] {
            ia::ad_out_rows_q8q(xg.data(), c, pairs.data(), quad.data(), din, rows, t);
        });
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_out_rows_q8w(xg.data(), c, pairs.data(), today.data(), din, rows, t);
        });
        emit(quad, today);
    } else {
        std::fprintf(stderr, "unknown command %c\n", tag);
        return 2;
    }
    return 0;
}
