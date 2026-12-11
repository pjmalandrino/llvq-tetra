// ink_attn_coded: the two products of `ink_attn.cu` (`ad_products`,
// `ad_out`) reading the attention matrices as the file set stores them, so
// the card holds and reads the codes instead of their BF16 decode.
//
// A launch reads its rows as runs, one run a matrix (`AdcSeg`), each in one of
// three forms:
//
//   - BF16 (`ADC_BF16`): the loop of `ad_products` / `ad_out`, unchanged.
//   - int4 g128 (`ADC_INT4`): each 32-bit word of the record holds the eight
//     weights a BF16 row holds in one 128-bit word. The word is decoded by
//     `q4_deq` (`tv_q4_h.cu`, the arithmetic of `Int4Matrix::to_f32`), each
//     value rounded to BF16 as the loader rounds it (`half::bf16::from_f32`,
//     `adc_bf16_bits`), and the eight BF16 values go through the same `dot8`
//     as the BF16 loop. Same weights, same products, same order: the output
//     is meant to be the BF16 path's bit for bit.
//   - Tetra48 (`ADC_TETRA`): a lattice record transcoded at load to the served
//     Tetra48 stream, read through `tetra48_dot` (`llvq_tetra48.cuh`, the
//     decode of the resident experts and the Qwen3 kernels). The record is in
//     the rotated basis, so the block first rotates its input with the
//     record's rotation (`llvq_rot.cuh`, phases 2 and 3) into shared memory.
//     This is NOT the BF16 path's arithmetic: the loader un-rotates the
//     reconstruction in f64 and rounds every weight to BF16; this run keeps the
//     reconstruction in f32 and rotates the activation instead. Class B.
//
// The host owes every launch: runs in ascending `row0`, each a multiple of
// NSG rows long (so a block reads one run and every thread of a block reaches
// the rotation's barriers); widths multiples of 128 (int4 groups and the
// 128-bit BF16 loads); a Tetra run with no tail and a rotation of width `n`
// with `k <= LLVQ_ROT_KMAX`; dynamic shared memory of `2 n` floats when a run
// is Tetra48 (`n` is `h` for `adc_products`, `din` for `adc_out`).
//
// Composition (NVRTC has no filesystem, the host concatenates): llvq_slot.cuh,
// matvec.cu, llvq_rot.cuh, llvq_f1rank.cuh, llvq_f1rank_v3.cuh,
// llvq_tetra48.cuh, tv_q4_h.cu, ink_attn.cu, then this file.

#define ADC_BF16 0u
#define ADC_INT4 1u
#define ADC_TETRA 2u

// One run of rows, as the host packs it: every field one 64-bit word, so the
// host writes a `u64` a field and no padding rule enters.
struct AdcSeg {
    unsigned long long row0;      // first row of the run, in the launch's numbering
    unsigned long long kind;      // ADC_BF16, ADC_INT4 or ADC_TETRA
    unsigned long long input;     // adc_products: 0 query, 1 key, 2 value input
    unsigned long long stride;    // Tetra48: words a row
    unsigned long long m;         // Tetra48 rotation: power-of-two factor
    unsigned long long k;         // Tetra48 rotation: odd factor
    unsigned long long inv_bits;  // Tetra48 rotation: 1/sqrt(m), as its f32 bits
    const u32* w;                 // BF16 pairs, int4 nibble words or Tetra48 words
    const unsigned short* scales; // int4: f16 scale a group
    const unsigned short* biases; // int4: f16 bias a group
    const float* rscale;          // Tetra48: row scales
    const float* gscale;          // Tetra48: the two gain centroids
    const u32* signbits;          // Tetra48 rotation: sign bits
    const float* small;           // Tetra48 rotation: Q_odd, padded to KMAX x KMAX
};

// `half::bf16::from_f32` (half 2.x, `bfloat/convert.rs`, `f32_to_bf16`), line
// for line: a NaN keeps its high half with the quiet bit set; otherwise round
// to nearest, ties to even, by the same two tests. The loader rounds every
// decoded weight with that function, so this must give its bits.
__device__ __forceinline__ u32 adc_bf16_bits(float v)
{
    const u32 x = __float_as_uint(v);
    if ((x & 0x7fffffffu) > 0x7f800000u) {
        return ((x >> 16) | 0x0040u) & 0xffffu;
    }
    const u32 round_bit = 0x00008000u;
    if ((x & round_bit) != 0u && (x & (3u * round_bit - 1u)) != 0u) {
        return (x >> 16) + 1u;
    }
    return x >> 16;
}

// One int4 word (eight nibbles, the low one first, at columns 8i..8i+7) as
// the 128-bit word of BF16 bits a BF16 row would hold there: element 2t in
// the low half of word t, as `bf_lo` reads it.
__device__ __forceinline__ uint4 adc_q4_word(u32 p, u32 sb, u32 bb)
{
    u32 b[8];
#pragma unroll
    for (u32 t = 0; t < 8u; ++t) {
        b[t] = adc_bf16_bits(q4_deq((p >> (4u * t)) & 0xfu, sb, bb));
    }
    uint4 w;
    w.x = b[0] | (b[1] << 16);
    w.y = b[2] | (b[3] << 16);
    w.z = b[4] | (b[5] << 16);
    w.w = b[6] | (b[7] << 16);
    return w;
}

// The eight activations of word i: the input itself (`ad_products`), or the
// attention output times the gate, formed as `ad_out` forms it.
template <bool GATED>
__device__ __forceinline__ const float* adc_x8(const float* x, const float* gate, u32 i, float* buf)
{
    if (GATED) {
        for (u32 t = 0; t < 8u; t++) { buf[t] = x[8u * i + t] * gate[8u * i + t]; }
        return buf;
    }
    return x + 8u * i;
}

// A lane's partial sum of row `rr` of a BF16 run: the loop of `ad_products`
// (GATED false) or of `ad_out` (GATED true).
template <bool GATED>
__device__ __forceinline__ float adc_lane_bf16(const u32* w, u32 rr, const float* x, const float* gate, u32 n8,
                                               u32 lane)
{
    const uint4* wr = reinterpret_cast<const uint4*>(w + (unsigned long long)rr * n8 * 4u);
    float acc = 0.0f;
    float buf[8];
    for (u32 i = lane; i < n8; i += 32u) {
        acc = dot8(wr[i], adc_x8<GATED>(x, gate, i, buf), acc);
    }
    return acc;
}

// The same partial sum over an int4 run: one record word where the BF16 loop
// reads one 128-bit word, decoded to the BF16 bits that word would hold, then
// the same `dot8`. The eight columns of a word share a group (128 % 8 == 0).
template <bool GATED>
__device__ __forceinline__ float adc_lane_q4(const u32* w, const unsigned short* scales,
                                             const unsigned short* biases, u32 rr, const float* x,
                                             const float* gate, u32 n8, u32 lane)
{
    const u32* wr = w + (unsigned long long)rr * n8;
    const u32 gpr = n8 / 16u;
    float acc = 0.0f;
    float buf[8];
    for (u32 i = lane; i < n8; i += 32u) {
        const u32 g = rr * gpr + (i >> 4);
        acc = dot8(adc_q4_word(wr[i], scales[g], biases[g]), adc_x8<GATED>(x, gate, i, buf), acc);
    }
    return acc;
}

// A lane's partial sum of row `rr` of a Tetra48 run against the rotated
// input `xr`: the block loop of `moe_tetra_gu` with the whole input staged.
__device__ __forceinline__ float adc_lane_tetra(const u32* w, u32 stride, u32 rr, const float* xr, u32 nblocks,
                                                const F1rTables& tab, const float* gscale, const float* invnorm,
                                                u32 lane)
{
    const u32* wrow = w + (unsigned long long)rr * stride;
    float acc = 0.0f;
    for (u32 j = lane; j < nblocks; j += 32u) {
        u32 lo, hi16;
        f1r_load(wrow, j, lo, hi16);
        acc += tetra48_dot(lo, hi16, tab, xr + j * LLVQ_DIM, gscale, invnorm);
    }
    return acc;
}

// Phase 1 of the rotation of `llvq_rot.cuh` on an f32 input: `rot_load`
// widens a binary16 input, this one takes the f32 the BF16 path reads, so the
// activation is not narrowed on the way in.
template <bool GATED>
__device__ __forceinline__ void adc_rot_load(const float* x, const float* gate, const u32* signbits, float* s, u32 n,
                                             u32 tid, u32 nthreads)
{
    for (u32 i = tid; i < n; i += nthreads) {
        const float v = GATED ? x[i] * gate[i] : x[i];
        s[i] = ((signbits[i >> 5] >> (i & 31u)) & 1u) ? -v : v;
    }
}

// The rotation of a run's input, whole block: `s` holds the signed input and
// the Walsh-Hadamard stages, `xr` receives the rotated vector. Every thread of
// the block must call it (barriers).
template <bool GATED>
__device__ __forceinline__ void adc_rotate(const float* x, const float* gate, const AdcSeg& sg, float* s, float* xr,
                                           u32 n, u32 tid, u32 nthreads)
{
    const u32 m = (u32)sg.m;
    const u32 k = (u32)sg.k;
    const float inv = __uint_as_float((u32)sg.inv_bits);
    adc_rot_load<GATED>(x, gate, sg.signbits, s, n, tid, nthreads);
    __syncthreads();
    for (u32 len = 1u; len < m; len <<= 1) {
        rot_wht_step(s, n, len, tid, nthreads);
        __syncthreads();
    }
    if (k == 1u) {
        rot_scale_out(s, xr, n, inv, tid, nthreads);
    } else {
        rot_mix(s, sg.small, xr, m, k, inv, tid, nthreads);
    }
    __syncthreads();
}

// The run of row r0, the first row of a block: runs are in ascending row0.
__device__ __forceinline__ u32 adc_find(const AdcSeg* segs, u32 nseg, u32 r0)
{
    u32 si = 0u;
    while (si + 1u < nseg && (u32)segs[si + 1u].row0 <= r0) { ++si; }
    return si;
}

// One warp a row of the run the block falls in. GATED false: `ad_products`,
// the input by the run's `input`. GATED true: `ad_out`, `x0 * gate`.
template <bool GATED>
__device__ __forceinline__ void adc_body(const float* x0, const float* x1, const float* x2, const float* gate,
                                         const AdcSeg* segs, const F1rTables& tab, const float* invnorm, float* out,
                                         u32 n, u32 rows, u32 nseg)
{
    extern __shared__ float adc_xr[];
    const u32 r0 = blockIdx.x * NSG;
    const AdcSeg& sg = segs[adc_find(segs, nseg, r0)];
    const u32 in = (u32)sg.input;
    const float* x = GATED ? x0 : (in == 0u ? x0 : (in == 1u ? x1 : x2));
    const u32 lane = threadIdx.x & 31u;
    const u32 r = r0 + (threadIdx.x >> 5);
    const u32 rr = r - (u32)sg.row0;
    const u32 n8 = n / 8u;
    float acc;
    if (sg.kind == ADC_TETRA) {
        adc_rotate<GATED>(x, gate, sg, adc_xr, adc_xr + n, n, threadIdx.x, blockDim.x);
        acc = adc_lane_tetra(sg.w, (u32)sg.stride, rr, adc_xr + n, n / LLVQ_DIM, tab, sg.gscale, invnorm, lane);
    } else if (sg.kind == ADC_INT4) {
        acc = adc_lane_q4<GATED>(sg.w, sg.scales, sg.biases, rr, x, gate, n8, lane);
    } else {
        acc = adc_lane_bf16<GATED>(sg.w, rr, x, gate, n8, lane);
    }
    acc = wsum(acc);
    if (lane == 0u && r < rows) { out[r] = sg.kind == ADC_TETRA ? acc * sg.rscale[rr] : acc; }
}

// `ad_products` over coded runs: out[r] = x(r) . w[r].
extern "C" __global__ void adc_products(
    const float* xq, const float* xk, const float* xv,
    const AdcSeg* segs,
    const u32* t_rows, const unsigned char* t_pre, const unsigned short* t_br, const unsigned char* t_suf,
    const float* invnorm,
    float* out,
    u32 h, u32 rows, u32 nseg)
{
    const F1rTables tab = { t_rows, t_pre, t_br, t_suf };
    adc_body<false>(xq, xk, xv, nullptr, segs, tab, invnorm, out, h, rows, nseg);
}

// `ad_out` over coded runs: out[r] = (a * gate) . wo[r].
extern "C" __global__ void adc_out(
    const float* av,
    const float* gate,
    const AdcSeg* segs,
    const u32* t_rows, const unsigned char* t_pre, const unsigned short* t_br, const unsigned char* t_suf,
    const float* invnorm,
    float* out,
    u32 din, u32 rows, u32 nseg)
{
    const F1rTables tab = { t_rows, t_pre, t_br, t_suf };
    adc_body<true>(av, av, av, gate, segs, tab, invnorm, out, din, rows, nseg);
}

// An int4 record widened for a several-row call: element i is the BF16 value
// the loader holds for it, widened to f32 (what `ad_widen` gives of the BF16
// buffer). The nibble of element i sits at the global flat index i.
extern "C" __global__ void adc_widen_q4(
    const u32* w,
    const unsigned short* scales,
    const unsigned short* biases,
    float* out,
    u32 d_in, u32 n)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const u32 g = (i / d_in) * (d_in / 128u) + (i % d_in) / 128u;
    const float v = q4_deq((w[i >> 3] >> (4u * (i & 7u))) & 0xfu, scales[g], biases[g]);
    out[i] = __uint_as_float(adc_bf16_bits(v) << 16);
}
