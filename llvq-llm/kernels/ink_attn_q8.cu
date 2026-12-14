// ink_attn_q8: the attention rows of Inkling 2 Mini read as int8 g64, the
// twins of `ad_products`, `ad_out` and `ad_widen` (`ink_attn.cu`), lever L1 of
// `docs/mesures/inkling-150-etude-2026-12-11.txt`. Appended after
// `ink_attn.cu` in a unit of its own (`attn_dense.rs`, compiled on first use),
// so the served unit's text does not change.
//
// The format (`inkling/attn_q8.rs`, `pack`): one byte a weight, row-major, a
// row starting on a 16-byte boundary (its length is a multiple of 64); one
// word a group of 64 along the row, the f16 scale in the low half and the f16
// bias in the high half. 8.5 bits a weight against 16.
//
// The arithmetic. Each weight is formed as the Mac reading formed it
// (`RawTensor::to_f32`: f16(s) * q + f16(b)), then multiplied by its
// activation and added, in f32:
//   - the code becomes a float with no conversion instruction: the byte is
//     put under the exponent of 2^23 by one byte permute, and 2^23 is taken
//     off, an exact subtraction;
//   - `fma(s, q, b)` is the reader's two roundings: s has 11 significant bits
//     and q 8, so s * q is exact in f32 and only the add rounds
//     (`attn_q8.rs`, `scale_times_code_is_exact_for_every_binary16_scale`);
//   - then `fma(w, x, acc)`.
// So every weight the kernel multiplies is the value the Mac reading
// multiplied, bit for bit; only the order of the sum differs from candle's
// GEMM. No integer dot (dp4a): it would need the activation in int8, a
// second quantization the Mac reading never measured.
//
// The order, which `tests/ink_attn_q8_matches_dense.rs` replays: lane l of a
// row's warp takes the 16-weight chunks l, l + 32, l + 64, ... in that order,
// the 16 weights of a chunk in index order, one fma chain; then the lanes are
// added by the butterfly of `wsum`. Two chunks are loaded before either is
// used, so a warp has 1 KB of weights in flight; the order is unchanged.

#define Q8_TWO23 8388608.0f

__device__ __forceinline__ float q8_h2f(u32 h)
{
#ifdef LLVQ_HOST_BUILD
    u32 sign = (h & 0x8000u) << 16;
    u32 exp = (h >> 10) & 0x1fu;
    u32 man = h & 0x3ffu;
    u32 bits;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            u32 e = 127u - 15u + 1u;
            while ((man & 0x400u) == 0u) {
                man <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (man << 13);
    }
    return __uint_as_float(bits);
#else
    float r;
    unsigned short s = (unsigned short)h;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(s));
    return r;
#endif
}

// Byte k of `w` as a float, exactly: 0x4B0000qq is 2^23 + q.
__device__ __forceinline__ float q8_code(u32 w, u32 k)
{
    return __fsub_rn(__uint_as_float(__byte_perm(w, 0x4B000000u, 0x7540u | k)), Q8_TWO23);
}

// Four weights of one word against four activations, in index order.
__device__ __forceinline__ float q8_dot4(u32 w, float s, float b, const float* x, float acc)
{
    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 0u), b), x[0], acc);
    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 1u), b), x[1], acc);
    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 2u), b), x[2], acc);
    acc = __fmaf_rn(__fmaf_rn(s, q8_code(w, 3u), b), x[3], acc);
    return acc;
}

// Sixteen weights (one 128-bit load, inside one group) against x[0..16).
__device__ __forceinline__ float q8_dot16(uint4 w, u32 pair, const float* x, float acc)
{
    const float s = q8_h2f(pair & 0xffffu);
    const float b = q8_h2f(pair >> 16);
    acc = q8_dot4(w.x, s, b, x, acc);
    acc = q8_dot4(w.y, s, b, x + 4, acc);
    acc = q8_dot4(w.z, s, b, x + 8, acc);
    acc = q8_dot4(w.w, s, b, x + 12, acc);
    return acc;
}

// The row dot of one warp: chunks lane, lane + 32, ... of a row of n16
// chunks, two loaded ahead. `x` is the activation, 16 * n16 floats.
__device__ __forceinline__ float q8_row(const uint4* wr, const u32* pr, const float* x, u32 n16, u32 lane)
{
    float acc = 0.0f;
    u32 i = lane;
    for (; i + 32u < n16; i += 64u) {
        const uint4 w0 = wr[i];
        const uint4 w1 = wr[i + 32u];
        const u32 p0 = pr[i >> 2];
        const u32 p1 = pr[(i + 32u) >> 2];
        acc = q8_dot16(w0, p0, x + 16u * i, acc);
        acc = q8_dot16(w1, p1, x + 16u * (i + 32u), acc);
    }
    if (i < n16) {
        acc = q8_dot16(wr[i], pr[i >> 2], x + 16u * i, acc);
    }
    return wsum(acc);
}

// `ad_products` on int8 rows: out[r] = x(r) . w[r], one warp a row. Rows
// below q_rows read the query input, the next k_rows the key input, the rest
// the value input. h is a multiple of 64.
extern "C" __global__ void ad_products_q8(
    const float* xq, const float* xk, const float* xv,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const float* x = r < q_rows ? xq : (r < q_rows + k_rows ? xk : xv);
    const u32 n16 = h / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (h / 4u));
    const u32* pr = pairs + (unsigned long long)r * (h / 64u);
    const float acc = q8_row(wr, pr, x, n16, lane);
    if (lane == 0u) { out[r] = acc; }
}

// `ad_out` on int8 rows: out[r] = (a * gate) . wo[r], one warp a row. The
// gate product is formed first, one rounding, as candle forms `a * gate`
// before its matmul. The activation is staged in shared memory once a block.
extern "C" __global__ void ad_out_q8(
    const float* av,
    const float* gate,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows)
{
    __shared__ float XG[Q8_MAX_DIN];
    for (u32 c = threadIdx.x; c < din; c += blockDim.x) { XG[c] = __fmul_rn(av[c], gate[c]); }
    __syncthreads();
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 n16 = din / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (din / 4u));
    const u32* pr = pairs + (unsigned long long)r * (din / 64u);
    const float acc = q8_row(wr, pr, XG, n16, lane);
    if (lane == 0u) { out[r] = acc; }
}

// `ad_widen` on int8 rows: elements [off, off + n) of a matrix of `cols`
// columns decoded to f32, the values the kernels above multiply. What a
// prompt of several rows reads, so the prompt and the decode see one matrix.
extern "C" __global__ void ad_widen_q8(
    const unsigned char* codes,
    const u32* pairs,
    float* out,
    u32 off, u32 n, u32 cols)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const unsigned long long e = (unsigned long long)off + i;
    const unsigned long long row = e / cols;
    const u32 col = (u32)(e % cols);
    const u32 p = pairs[row * (cols / 64u) + col / 64u];
    const float q = (float)codes[e];
    out[i] = __fmaf_rn(q8_h2f(p & 0xffffu), q, q8_h2f(p >> 16));
}
