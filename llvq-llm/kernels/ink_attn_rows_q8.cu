// ink_attn_rows_q8: the int8 g64 attention rows of Inkling 2 Mini read once
// for T decoded rows, the several-row twins of `ad_products_q8` and
// `ad_out_q8` (`ink_attn_q8.cu`), so the verification rows of `--spec` read
// the int8 values the one-row `--attn-q8 on` step reads. Appended after
// `ink_attn.cu` and `ink_attn_q8.cu` in a unit of its own
// (`attn_dense_rows.rs`, compiled on first use): no served unit changes.
//
// The claim, replayed byte for byte by `llvq-cuda/tests/ink_rows_q8_matches_q8.rs`:
// row t's output equals the one-row kernel's on row t's input. Each weight is
// formed by the same `q8_dot4` (fma(s, q, b), then fma into the row sum); lane
// l of a weight row's warp takes the 16-weight chunks l, l + 32, ... in
// ascending order, one fma chain a row, as `q8_row` does (its two-ahead loads
// do not change that order); then the same `wsum`. For the output projection
// the gated input `a * gate` is formed by the same `__fmul_rn`, chunk by chunk
// instead of staged in shared memory, so no width limit.

#define Q8_ROWS_MAX 8u

// Launch 1 for T rows on int8 rows: out[t * rows + r] = x_t(r) . w[r]. Row
// t's inputs start at x + t * x_stride: the query at 0, the key at xk_off,
// the value at xv_off (0, 0 when the visit has one input).
extern "C" __global__ void ad_products_rows_q8(
    const float* x,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows,
    u32 nrows, u32 x_stride, u32 xk_off, u32 xv_off)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 xo = r < q_rows ? 0u : (r < q_rows + k_rows ? xk_off : xv_off);
    const u32 n16 = h / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (h / 4u));
    const u32* pr = pairs + (unsigned long long)r * (h / 64u);
    float acc[Q8_ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        const uint4 w = wr[i];
        const u32 p = pr[i >> 2];
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) { acc[t] = q8_dot16(w, p, x + (unsigned long long)t * x_stride + xo + 16u * i, acc[t]); }
        }
    }
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
        if (t < nrows) {
            const float a = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = a; }
        }
    }
}

// stage_out for T rows on int8 rows: out[t * rows + r] = (a_t * gate_t) . wo[r].
// Row t's attention output at av + t * av_stride, its gate at gate + t * g_stride.
extern "C" __global__ void ad_out_rows_q8(
    const float* av,
    const float* gate,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows,
    u32 nrows, u32 av_stride, u32 g_stride)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 n16 = din / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (din / 4u));
    const u32* pr = pairs + (unsigned long long)r * (din / 64u);
    float acc[Q8_ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        const uint4 wv = wr[i];
        const u32 pv = pr[i >> 2];
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                const float* a = av + (unsigned long long)t * av_stride + 16u * i;
                const float* g = gate + (unsigned long long)t * g_stride + 16u * i;
                float xg[16];
                for (u32 u = 0; u < 16u; u++) { xg[u] = __fmul_rn(a[u], g[u]); }
                acc[t] = q8_dot16(wv, pv, xg, acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
        if (t < nrows) {
            const float s = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = s; }
        }
    }
}

// ---------------------------------------------------------------------------
// The wide forms (2026-12-12), for `ink_attn_rows.cu`'s reason: a lane reads
// sixteen consecutive activations a row and a chunk, lanes 64 bytes apart, so
// sixteen four-byte loads touch 32 sectors each. Here the rows come packed by
// `ad_pack_rows` (16-byte aligned, the gate product formed there by the same
// `__fmul_rn`) and a chunk is four 16-byte loads a row. Same chunks, lanes,
// `q8_dot16` and `wsum`: the one-row kernel's bits.

// Sixteen activations of a packed row, four 16-byte loads.
__device__ __forceinline__ void x16_load(const float* p, float x[16])
{
#pragma unroll
    for (u32 i = 0; i < 4u; i++) {
        const float4 v = reinterpret_cast<const float4*>(p)[i];
        x[4u * i] = v.x;
        x[4u * i + 1u] = v.y;
        x[4u * i + 2u] = v.z;
        x[4u * i + 3u] = v.w;
    }
}

// `ad_products_rows_q8` on a packed x.
extern "C" __global__ void ad_products_rows_q8w(
    const float* x,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows,
    u32 nrows, u32 x_stride, u32 xk_off, u32 xv_off)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 xo = r < q_rows ? 0u : (r >= q_rows + k_rows ? xv_off : xk_off);
    const u32 n16 = h / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (h / 4u));
    const u32* pr = pairs + (unsigned long long)r * (h / 64u);
    float acc[Q8_ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        const uint4 w = wr[i];
        const u32 pw = pr[i >> 2];
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                float xv16[16];
                x16_load(x + (unsigned long long)t * x_stride + xo + 16u * i, xv16);
                acc[t] = q8_dot16(w, pw, xv16, acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
        if (t < nrows) {
            const float sw = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = sw; }
        }
    }
}

// `ad_out_rows_q8` on the packed gated rows xg [nrows, din].
extern "C" __global__ void ad_out_rows_q8w(
    const float* xg,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows, u32 nrows)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 n16 = din / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)(din / 4u) * r);
    const u32* pr = pairs + (unsigned long long)r * (din / 64u);
    float acc[Q8_ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        const uint4 wv = wr[i];
        const u32 pv = pr[i >> 2];
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                float x[16];
                x16_load(xg + (unsigned long long)t * din + 16u * i, x);
                acc[t] = q8_dot16(wv, pv, x, acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
        if (t < nrows) {
            const float s = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = s; }
        }
    }
}

// ---------------------------------------------------------------------------
// The dequantize-once forms (2026-12-12). The wide forms above call
// `q8_dot16` once a row, so each chunk's sixteen weights are dequantized T
// times (`__byte_perm`, `__fsub_rn`, `fma(s, q, b)`): on the L4 the products
// went from 6.26 ms a pass at four rows to 12.51 at eight
// (docs/mesures/inkling-nuit-cuda-2026-12-12.txt, section 8). Here a chunk's
// weights are formed once into registers by the same three operations, then
// each row runs the same sixteen fmas in index order into its own chain. The
// weight a row multiplies is the same float, the fma the same, the order the
// same: the one-row kernel's bits. Same packed rows, chunks, lanes and `wsum`.

// The sixteen weights of a chunk, each fma(s, q, b) as `q8_dot4` forms it.
__device__ __forceinline__ void q8_deq16(uint4 w, u32 pair, float wq[16])
{
    const float s = q8_h2f(pair & 0xffffu);
    const float b = q8_h2f(pair >> 16);
#pragma unroll
    for (u32 k = 0; k < 4u; k++) {
        wq[k] = __fmaf_rn(s, q8_code(w.x, k), b);
        wq[4u + k] = __fmaf_rn(s, q8_code(w.y, k), b);
        wq[8u + k] = __fmaf_rn(s, q8_code(w.z, k), b);
        wq[12u + k] = __fmaf_rn(s, q8_code(w.w, k), b);
    }
}

// One row's chain over a chunk: acc = fma(w_k, x_k, acc), k = 0..15.
__device__ __forceinline__ float q8_fma16(const float wq[16], const float xs[16], float acc)
{
#pragma unroll
    for (u32 k = 0; k < 16u; k++) {
        acc = __fmaf_rn(wq[k], xs[k], acc);
    }
    return acc;
}

// `ad_products_rows_q8w`, each chunk dequantized once for the rows.
extern "C" __global__ void ad_products_rows_q8d(
    const float* x,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows,
    u32 nrows, u32 x_stride, u32 xk_off, u32 xv_off)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 xo = r < q_rows ? 0u : (r - q_rows < k_rows ? xk_off : xv_off);
    const u32 n16 = h / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (h >> 2));
    const u32* pr = pairs + (unsigned long long)r * (h >> 6);
    float acc[Q8_ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        float wq[16];
        q8_deq16(wr[i], pr[i / 4u], wq);
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                float xs[16];
                x16_load(x + xo + (unsigned long long)t * x_stride + 16u * i, xs);
                acc[t] = q8_fma16(wq, xs, acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
        if (t < nrows) {
            const float sd = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = sd; }
        }
    }
}

// `ad_out_rows_q8w`, each chunk dequantized once for the rows.
extern "C" __global__ void ad_out_rows_q8d(
    const float* xg,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows, u32 nrows)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 n16 = din / 16u;
    const uint4* wr = reinterpret_cast<const uint4*>(codes + (unsigned long long)r * (din >> 2));
    const u32* pr = pairs + (unsigned long long)r * (din >> 6);
    float acc[Q8_ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n16; i += 32u) {
        float wq[16];
        q8_deq16(wr[i], pr[i / 4u], wq);
#pragma unroll
        for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
            if (t < nrows) {
                float xs[16];
                x16_load(xg + 16u * i + (unsigned long long)t * din, xs);
                acc[t] = q8_fma16(wq, xs, acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < Q8_ROWS_MAX; t++) {
        if (t < nrows) {
            const float so = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = so; }
        }
    }
}
