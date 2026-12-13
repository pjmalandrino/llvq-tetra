// Runs the int8 attention rows kernels of Inkling 2 Mini
// (`llvq-llm/kernels/ink_attn_rows_q8.cu`, after `ink_attn.cu` and
// `ink_attn_q8.cu` as NVRTC sees them) and, on the same inputs, T launches of
// the one-row `ad_products_q8` or `ad_out_q8`, on the CPU through host_grid.h:
// real 32-lane warps and real shuffles, one CTA at a time. A harness, not a
// reference: `tests/ink_rows_q8_matches_q8.rs` builds the inputs and compares
// the two outputs byte for byte. Built with -ffp-contract=off.
//
// stdin : one command, a u8 tag then its arguments, little-endian
//   'P' u32 h, rows, q_rows, k_rows, t, x_stride, xk_off, xv_off;
//       f32 x[t * x_stride]; u8 codes[rows*h]; u32 pairs[rows*h/64]
//   'O' u32 din, rows, t, av_stride, g_stride;
//       f32 av[t * av_stride], gate[t * g_stride]; u8 codes[rows*din]; u32 pairs[rows*din/64]
//   'p', 'o' the same arguments; the rows side is the wide form: the rows
//       packed by `ad_pack_rows` (`ink_attn_rows.cu`), then
//       `ad_products_rows_q8w` or `ad_out_rows_q8w`
//   'd', 'e' the same as 'p', 'o' through the dequantize-once forms
//       `ad_products_rows_q8d` and `ad_out_rows_q8d`
//   'f', 'g' the arguments of 'O'; the gate pack folded (lead D,
//       `ink_attn_rows_fold.cu`): `ad_out_rows_q8wg` or `ad_out_rows_q8dg`
//       on the rows side, the pack then `ad_out_rows_q8w` or `ad_out_rows_q8d`
//       on the other, in place of the one-row kernel
//   'b' the BF16 twin: u32 din, rows, t, av_stride, g_stride; f32 av, gate;
//       u32 w[rows * din / 2]; `ad_out_rows_wg` against the pack then
//       `ad_out_rows_w`
//   'x' the arguments of 'P'; `ad_products_rows_q8w` on the unpacked rows
//       (the x pack skipped, lead D) against the pack then the same kernel
// stdout: u64 count of the rows output's words still holding the poison,
//         u64 the same for the one-row outputs, then the rows output (f32,
//         t * rows), then the one-row outputs (f32, t * rows).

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
#include "../../llvq-llm/kernels/ink_attn_rows_fold.cu"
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

static unsigned long long poisoned_words(const std::vector<float>& out) {
    unsigned long long left = 0;
    for (float f : out) {
        unsigned b;
        std::memcpy(&b, &f, 4);
        left += b == POISON;
    }
    return left;
}

static void emit(const std::vector<float>& rows, const std::vector<float>& one) {
    const unsigned long long a = poisoned_words(rows), b = poisoned_words(one);
    std::fwrite(&a, 8, 1, stdout);
    std::fwrite(&b, 8, 1, stdout);
    std::fwrite(rows.data(), 4, rows.size(), stdout);
    std::fwrite(one.data(), 4, one.size(), stdout);
}

static std::vector<float> poisoned(size_t n) {
    std::vector<float> v(n);
    for (auto& f : v) std::memcpy(&f, &POISON, 4);
    return v;
}

int main() {
    const unsigned char tag = rd1<unsigned char>();
    if (tag == 'f' || tag == 'g' || tag == 'b') {
        const u32 din = rd1<u32>(), rows = rd1<u32>(), t = rd1<u32>(), av_stride = rd1<u32>(), g_stride = rd1<u32>();
        auto av = rd<float>((size_t)t * av_stride);
        auto gate = rd<float>((size_t)t * g_stride);
        std::vector<uint4> codes;
        std::vector<u32> pairs;
        if (tag == 'b') {
            codes = codes16((size_t)rows * din * 2);
        } else {
            codes = codes16((size_t)rows * din);
            pairs = rd<u32>((size_t)rows * din / 64);
        }
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto folded = poisoned((size_t)t * rows);
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            if (tag == 'b') {
                ia::ad_out_rows_wg(av.data(), gate.data(), c, folded.data(), din, rows, t, av_stride, g_stride);
            } else if (tag == 'g') {
                ia::ad_out_rows_q8dg(av.data(), gate.data(), c, pairs.data(), folded.data(), din, rows, t, av_stride, g_stride);
            } else {
                ia::ad_out_rows_q8wg(av.data(), gate.data(), c, pairs.data(), folded.data(), din, rows, t, av_stride, g_stride);
            }
        });
        auto xg = poisoned((size_t)t * din);
        hostgrid::launch_seq((t * din + 255) / 256, 256, [&] {
            ia::ad_pack_rows(av.data(), gate.data(), xg.data(), din, t, av_stride, g_stride, 1u);
        });
        auto packed = poisoned((size_t)t * rows);
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            if (tag == 'b') {
                ia::ad_out_rows_w(xg.data(), c, packed.data(), din, rows, t);
            } else if (tag == 'g') {
                ia::ad_out_rows_q8d(xg.data(), c, pairs.data(), packed.data(), din, rows, t);
            } else {
                ia::ad_out_rows_q8w(xg.data(), c, pairs.data(), packed.data(), din, rows, t);
            }
        });
        emit(folded, packed);
        return 0;
    }
    if (tag == 'x') {
        const u32 h = rd1<u32>(), rows = rd1<u32>(), q_rows = rd1<u32>(), k_rows = rd1<u32>();
        const u32 t = rd1<u32>(), x_stride = rd1<u32>(), xk_off = rd1<u32>(), xv_off = rd1<u32>();
        auto x = rd<float>((size_t)t * x_stride);
        auto codes = codes16((size_t)rows * h);
        auto pairs = rd<u32>((size_t)rows * h / 64);
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto direct = poisoned((size_t)t * rows);
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_products_rows_q8w(x.data(), c, pairs.data(), direct.data(), h, rows, q_rows, k_rows, t, x_stride, xk_off, xv_off);
        });
        auto xw = poisoned((size_t)t * x_stride);
        hostgrid::launch_seq((t * x_stride + 255) / 256, 256, [&] {
            ia::ad_pack_rows(x.data(), x.data(), xw.data(), x_stride, t, x_stride, 0u, 0u);
        });
        auto packed = poisoned((size_t)t * rows);
        hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
            ia::ad_products_rows_q8w(xw.data(), c, pairs.data(), packed.data(), h, rows, q_rows, k_rows, t, x_stride, xk_off, xv_off);
        });
        emit(direct, packed);
        return 0;
    }
    const bool once = tag == 'd' || tag == 'e';
    const bool wide = tag == 'p' || tag == 'o' || once;
    if (tag == 'P' || tag == 'p' || tag == 'd') {
        const u32 h = rd1<u32>(), rows = rd1<u32>(), q_rows = rd1<u32>(), k_rows = rd1<u32>();
        const u32 t = rd1<u32>(), x_stride = rd1<u32>(), xk_off = rd1<u32>(), xv_off = rd1<u32>();
        auto x = rd<float>((size_t)t * x_stride);
        auto codes = codes16((size_t)rows * h);
        auto pairs = rd<u32>((size_t)rows * h / 64);
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto rows_out = poisoned((size_t)t * rows);
        if (wide) {
            auto xw = poisoned((size_t)t * x_stride);
            hostgrid::launch_seq((t * x_stride + 255) / 256, 256, [&] {
                ia::ad_pack_rows(x.data(), x.data(), xw.data(), x_stride, t, x_stride, 0u, 0u);
            });
            hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
                if (once) {
                    ia::ad_products_rows_q8d(xw.data(), c, pairs.data(), rows_out.data(), h, rows, q_rows, k_rows, t,
                                             x_stride, xk_off, xv_off);
                } else {
                    ia::ad_products_rows_q8w(xw.data(), c, pairs.data(), rows_out.data(), h, rows, q_rows, k_rows, t,
                                             x_stride, xk_off, xv_off);
                }
            });
        } else {
            hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
                ia::ad_products_rows_q8(x.data(), c, pairs.data(), rows_out.data(), h, rows, q_rows, k_rows, t, x_stride,
                                        xk_off, xv_off);
            });
        }
        auto one = poisoned((size_t)t * rows);
        for (u32 i = 0; i < t; i++) {
            const float* xq = x.data() + (size_t)i * x_stride;
            hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
                ia::ad_products_q8(xq, xq + xk_off, xq + xv_off, c, pairs.data(), one.data() + (size_t)i * rows, h, rows,
                                   q_rows, k_rows);
            });
        }
        emit(rows_out, one);
    } else if (tag == 'O' || tag == 'o' || tag == 'e') {
        const u32 din = rd1<u32>(), rows = rd1<u32>(), t = rd1<u32>(), av_stride = rd1<u32>(), g_stride = rd1<u32>();
        auto av = rd<float>((size_t)t * av_stride);
        auto gate = rd<float>((size_t)t * g_stride);
        auto codes = codes16((size_t)rows * din);
        auto pairs = rd<u32>((size_t)rows * din / 64);
        const u32* c = reinterpret_cast<const u32*>(codes.data());
        auto rows_out = poisoned((size_t)t * rows);
        if (wide) {
            auto xg = poisoned((size_t)t * din);
            hostgrid::launch_seq((t * din + 255) / 256, 256, [&] {
                ia::ad_pack_rows(av.data(), gate.data(), xg.data(), din, t, av_stride, g_stride, 1u);
            });
            hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
                if (once) {
                    ia::ad_out_rows_q8d(xg.data(), c, pairs.data(), rows_out.data(), din, rows, t);
                } else {
                    ia::ad_out_rows_q8w(xg.data(), c, pairs.data(), rows_out.data(), din, rows, t);
                }
            });
        } else {
            hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
                ia::ad_out_rows_q8(av.data(), gate.data(), c, pairs.data(), rows_out.data(), din, rows, t, av_stride,
                                   g_stride);
            });
        }
        auto one = poisoned((size_t)t * rows);
        for (u32 i = 0; i < t; i++) {
            hostgrid::launch_seq((rows + 7) / 8, MV_TG, [&] {
                ia::ad_out_q8(av.data() + (size_t)i * av_stride, gate.data() + (size_t)i * g_stride, c, pairs.data(),
                              one.data() + (size_t)i * rows, din, rows);
            });
        }
        emit(rows_out, one);
    } else {
        std::fprintf(stderr, "unknown command %c\n", tag);
        return 2;
    }
    return 0;
}
