// ink_attn_rows_fold: the output projections of the wide attention rows with
// the gate pack folded in (lead D, 2026-12-13). The wide forms run
// `ad_pack_rows` (mul 1) first, which writes xg[t * din + j] =
// __fmul_rn(a[t * a_stride + j], gate[t * g_stride + j]) to a fresh buffer,
// then `ad_out_rows_w`, `ad_out_rows_q8w` or `ad_out_rows_q8d` read xg by
// 16-byte loads. The kernels here read a and gate by the same 16-byte loads
// and form each product by the same `__fmul_rn` before the same dot: the
// values the dot sees are the packed values, in the same order, so each row's
// output is the packed form's, bit for bit, with one launch and one buffer
// fewer. They want a, gate, a_stride and g_stride on 16 bytes (four floats);
// the caller falls back to the pack otherwise.
//
// Appended after `ink_attn.cu`, `ink_attn_q8.cu`, `ink_attn_rows_q8.cu` and
// `ink_attn_rows.cu` in a unit of its own (`attn_dense_rows.rs`): no served
// unit changes. Replayed byte for byte against the pack and the served
// kernels by `llvq-cuda/tests/ink_rows_q8_matches_q8.rs` (commands `F`).

// Eight gated activations of row t: two 16-byte loads of each input.
__device__ __forceinline__ void xg8_load(const float* a, const float* g, float x[8])
{
    float av[8], gv[8];
    x8_load(a, av);
    x8_load(g, gv);
#pragma unroll
    for (u32 k = 0; k < 8u; k++) { x[k] = __fmul_rn(av[k], gv[k]); }
}

// Sixteen gated activations of row t: four 16-byte loads of each input.
__device__ __forceinline__ void xg16_load(const float* a, const float* g, float x[16])
{
    float av[16], gv[16];
    x16_load(a, av);
    x16_load(g, gv);
#pragma unroll
    for (u32 k = 0; k < 16u; k++) { x[k] = __fmul_rn(av[k], gv[k]); }
}

// `ad_out_rows_w` on a and gate: row t's input at a + t * a_stride, its gate
// at gate + t * g_stride.
extern "C" __global__ void ad_out_rows_wg(
    const float* a,
    const float* gate,
    const u32* w,
    float* out,
    u32 din, u32 rows, u32 nrows, u32 a_stride, u32 g_stride)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 n8 = din / 8u;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (unsigned long long)r * n8 * 4u);
    float acc[ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n8; i += 32u) {
        const uint4 wv = wr[i];
#pragma unroll
        for (u32 t = 0; t < ROWS_MAX; t++) {
            if (t < nrows) {
                float x[8];
                xg8_load(a + (unsigned long long)t * a_stride + 8u * i, gate + (unsigned long long)t * g_stride + 8u * i, x);
                acc[t] = dot8(wv, x, acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) {
        if (t < nrows) {
            float s = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = s; }
        }
    }
}

// `ad_out_rows_q8w` on a and gate.
extern "C" __global__ void ad_out_rows_q8wg(
    const float* a,
    const float* gate,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows, u32 nrows, u32 a_stride, u32 g_stride)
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
                xg16_load(a + (unsigned long long)t * a_stride + 16u * i, gate + (unsigned long long)t * g_stride + 16u * i, x);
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

// `ad_out_rows_q8d` on a and gate.
extern "C" __global__ void ad_out_rows_q8dg(
    const float* a,
    const float* gate,
    const u32* codes,
    const u32* pairs,
    float* out,
    u32 din, u32 rows, u32 nrows, u32 a_stride, u32 g_stride)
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
                xg16_load(a + 16u * i + (unsigned long long)t * a_stride, gate + 16u * i + (unsigned long long)t * g_stride, xs);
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
