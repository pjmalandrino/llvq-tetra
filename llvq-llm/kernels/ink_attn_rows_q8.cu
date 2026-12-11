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
