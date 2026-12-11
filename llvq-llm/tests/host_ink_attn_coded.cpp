// Drives the device functions of ink_attn_coded.cu on the CPU.
//
// Reads a fixture on stdin, writes results on stdout, both little-endian
// binary. The Rust side (tests/inkling_attn_coded_host.rs) builds the
// fixture and holds every expectation; this file is a harness, not a
// reference (the pattern of host_tv_q4_h.cpp).
//
// The kernels need a real warp, so they are compiled and not executed. What
// is executed is everything a lane computes before the warp sum: the int4
// word decoded to BF16 bits, the lane partial sums of the three run forms in
// both launches, the f32 rotation of a Tetra run's input (at one thread, where
// the barriers are vacuous and the arithmetic is the same), and the widening
// of an int4 record. The warp sum is the same `wsum` for every form, so two
// forms whose lane partials agree bit for bit give the same row.
//
// Modes (first u32 of the fixture):
//   1 int4 against BF16
//     in : u32 d_out, u32 d_in, u32[d_out*d_in/8] words, u16[d_out*gpr] scales,
//          u16[d_out*gpr] biases, u16[d_out*d_in] bf16, f32[d_in] x, f32[d_in] gate
//     out: f32[d_out*32] int4 lanes, f32[d_out*32] bf16 lanes (ad_products),
//          the same two for ad_out (x * gate), f32[d_out*d_in] adc_widen_q4,
//          u32[d_out*d_in/8*4] adc_q4_word
//   2 BF16 rounding
//     in : u32 n, u32[n] f32 bits;  out: u32[n] adc_bf16_bits
//   3 Tetra48
//     in : u32 n, u32 d_out, u32 stride, u32 m, u32 k, u32 inv bits,
//          u32[ceil(n/32)] signbits, f32[32*32] small, u32[4096] rows,
//          u32[32] prefixes, u16[1024] branches, u32[32] suffixes, f32[32] invnorm,
//          u32[d_out*stride+1] words, f32[2] gscale, f32[n] x, f32[n] gate
//     out: f32[n] rotated x, f32[n] rotated x*gate, f32[d_out*32] lanes on the
//          first, f32[d_out*32] lanes on the second

#include "../../llvq-cuda/tests/host_shim.h"
#include "../../llvq-cuda/kernels/llvq_slot.cuh"
#define TILE_BLOCKS 128u
#include "../../llvq-cuda/kernels/matvec.cu"
#include "../../llvq-cuda/kernels/llvq_rot.cuh"
#include "../../llvq-cuda/kernels/llvq_f1rank.cuh"
#include "../../llvq-cuda/kernels/llvq_f1rank_v3.cuh"
#include "../../llvq-cuda/kernels/llvq_tetra48.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Under -ffp-contract=off these are one rounding each, as the intrinsics.
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fadd_rn(float a, float b) { return a + b; }

#include "../kernels/tv_q4_h.cu"
#define MV_TG 256u
#define FIN_TG 128u
#include "../kernels/ink_attn.cu"
#include "../kernels/ink_attn_coded.cu"

// What the compiled-only kernels reference.
float xs[1 << 15];
float adc_xr[2 * 4096];
Dim3 blockIdx{0, 0, 0};
Dim3 threadIdx{0, 0, 0};
Dim3 blockDim{1, 1, 1};
Dim3 gridDim{1, 1, 1};

template <typename T>
static std::vector<T> rd(std::size_t n, const char* what)
{
    std::vector<T> v(n);
    if (n && std::fread(v.data(), sizeof(T), n, stdin) != n) {
        std::fprintf(stderr, "truncated fixture: %s\n", what);
        std::exit(2);
    }
    return v;
}

template <typename T>
static void wr(const std::vector<T>& v)
{
    if (!v.empty()) { std::fwrite(v.data(), sizeof(T), v.size(), stdout); }
}

static int mode_int4()
{
    auto hdr = rd<unsigned>(2, "header");
    const unsigned d_out = hdr[0], d_in = hdr[1], n8 = d_in / 8u, gpr = d_in / 128u;
    auto words = rd<unsigned>((std::size_t)d_out * n8, "words");
    auto scales = rd<unsigned short>((std::size_t)d_out * gpr, "scales");
    auto biases = rd<unsigned short>((std::size_t)d_out * gpr, "biases");
    auto bf = rd<unsigned short>((std::size_t)d_out * d_in, "bf16");
    auto x = rd<float>(d_in, "x");
    auto gate = rd<float>(d_in, "gate");
    // The BF16 rows as the device buffer holds them: u16 pairs read as u32 words.
    std::vector<unsigned> bfw((std::size_t)d_out * d_in / 2u);
    std::memcpy(bfw.data(), bf.data(), bfw.size() * 4u);
    std::vector<float> q_in, b_in, q_out, b_out;
    for (unsigned r = 0; r < d_out; ++r) {
        for (unsigned lane = 0; lane < 32u; ++lane) {
            q_in.push_back(adc_lane_q4<false>(words.data(), scales.data(), biases.data(), r, x.data(), nullptr, n8, lane));
            b_in.push_back(adc_lane_bf16<false>(bfw.data(), r, x.data(), nullptr, n8, lane));
            q_out.push_back(adc_lane_q4<true>(words.data(), scales.data(), biases.data(), r, x.data(), gate.data(), n8, lane));
            b_out.push_back(adc_lane_bf16<true>(bfw.data(), r, x.data(), gate.data(), n8, lane));
        }
    }
    const unsigned n = d_out * d_in;
    std::vector<float> widen(n);
    blockDim.x = 1u;
    threadIdx.x = 0u;
    for (unsigned i = 0; i < n; ++i) {
        blockIdx.x = i;
        adc_widen_q4(words.data(), scales.data(), biases.data(), widen.data(), d_in, n);
    }
    std::vector<unsigned> bits;
    for (unsigned r = 0; r < d_out; ++r) {
        for (unsigned i = 0; i < n8; ++i) {
            const unsigned g = r * gpr + (i >> 4);
            uint4 w = adc_q4_word(words[(std::size_t)r * n8 + i], scales[g], biases[g]);
            bits.push_back(w.x);
            bits.push_back(w.y);
            bits.push_back(w.z);
            bits.push_back(w.w);
        }
    }
    wr(q_in);
    wr(b_in);
    wr(q_out);
    wr(b_out);
    wr(widen);
    wr(bits);
    return 0;
}

static int mode_round()
{
    auto n = rd<unsigned>(1, "n")[0];
    auto v = rd<unsigned>(n, "values");
    std::vector<unsigned> out(n);
    for (unsigned i = 0; i < n; ++i) { out[i] = adc_bf16_bits(__uint_as_float(v[i])); }
    wr(out);
    return 0;
}

static int mode_tetra()
{
    auto hdr = rd<unsigned>(6, "header");
    const unsigned n = hdr[0], d_out = hdr[1], stride = hdr[2];
    auto signbits = rd<unsigned>((n + 31u) / 32u, "signbits");
    auto small = rd<float>(LLVQ_ROT_KMAX * LLVQ_ROT_KMAX, "small");
    auto rows = rd<unsigned>(4096, "rows");
    auto prefixes = rd<unsigned>(32, "prefixes");
    auto branches = rd<unsigned short>(1024, "branches");
    auto suffixes = rd<unsigned>(32, "suffixes");
    auto invnorm = rd<float>(32, "invnorm");
    auto words = rd<unsigned>((std::size_t)d_out * stride + 1u, "words");
    auto gscale = rd<float>(2, "gscale");
    auto x = rd<float>(n, "x");
    auto gate = rd<float>(n, "gate");
    AdcSeg sg{};
    sg.kind = ADC_TETRA;
    sg.stride = stride;
    sg.m = hdr[3];
    sg.k = hdr[4];
    sg.inv_bits = hdr[5];
    sg.w = words.data();
    sg.gscale = gscale.data();
    sg.signbits = signbits.data();
    sg.small = small.data();
    const F1rTables tab = {rows.data(), reinterpret_cast<const unsigned char*>(prefixes.data()), branches.data(),
                           reinterpret_cast<const unsigned char*>(suffixes.data())};
    std::vector<float> s(n), xr(n), xg(n);
    adc_rotate<false>(x.data(), nullptr, sg, s.data(), xr.data(), n, 0u, 1u);
    adc_rotate<true>(x.data(), gate.data(), sg, s.data(), xg.data(), n, 0u, 1u);
    std::vector<float> l_in, l_out;
    for (unsigned r = 0; r < d_out; ++r) {
        for (unsigned lane = 0; lane < 32u; ++lane) {
            l_in.push_back(adc_lane_tetra(sg.w, stride, r, xr.data(), n / LLVQ_DIM, tab, sg.gscale, invnorm.data(), lane));
            l_out.push_back(adc_lane_tetra(sg.w, stride, r, xg.data(), n / LLVQ_DIM, tab, sg.gscale, invnorm.data(), lane));
        }
    }
    wr(xr);
    wr(xg);
    wr(l_in);
    wr(l_out);
    return 0;
}

int main()
{
    const unsigned mode = rd<unsigned>(1, "mode")[0];
    switch (mode) {
    case 1u: return mode_int4();
    case 2u: return mode_round();
    case 3u: return mode_tetra();
    default: std::fprintf(stderr, "unknown mode %u\n", mode); return 2;
    }
}
