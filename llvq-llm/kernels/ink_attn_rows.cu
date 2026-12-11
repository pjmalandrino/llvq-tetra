// ink_attn_rows: the dense attention launches of T decoded rows of one
// Inkling 2 Mini visit, appended to `ink_attn.cu` (whose helpers it calls),
// for stage fT of the draft route on CUDA.
//
// ad_products_rows and ad_out_rows read each BF16 weight row once for the T
// rows: one warp a weight row holds T sums, and row t's sum takes the served
// kernel's products in the served order, so each row's value is the one-row
// launch's, bit for bit. ad_finish_rows is ad_finish with row t's pointers
// and its own log scale; its key and value convolutions read the ring
// without writing it, the rows before t taken from the call's own products
// (the history of `ink_glue_rows.cu`). ad_kv_commit then writes a ring as n
// accepted rows leave it.

#define ROWS_MAX 8u

// Input s of the convolution history: the ring in logical order, then the
// products' column `off + ch` of rows 0, 1, ...
__device__ __forceinline__ float kv_hist(const float* ring, const float* P, u32 p_stride, u32 off, u32 s, u32 ch, u32 C,
                                         u32 k1, u32 pos)
{
    return s < k1 ? ring[((pos + s) % k1) * C + ch] : P[(unsigned long long)(s - k1) * p_stride + off + ch];
}

// conv_static of row t, the ring unwritten.
__device__ __forceinline__ float conv_static_hist(const float* ring, const u16* wt, u32 wo, const float* P, u32 p_stride,
                                                  u32 off, u32 t, u32 c, u32 C, u32 k, u32 pos, float scale)
{
    const u32 k1 = k - 1u;
    float acc = 0.0f;
    for (u32 j = 0; j < k1; j++) {
        float v = kv_hist(ring, P, p_stride, off, t + j, c, C, k1, pos);
        acc = acc + v * bfv(wt, wo + c * k + j);
    }
    float x = P[(unsigned long long)t * p_stride + off + c];
    acc = acc + x * bfv(wt, wo + c * k + k1);
    float o = acc + x;
    return o * scale;
}

// conv_dyn of row t, the ring unwritten: lag l is S[t + k1 - l].
__device__ __forceinline__ float conv_dyn_hist(const float* ring, const u16* wt, u32 so, const float* dw, const float* P,
                                               u32 p_stride, u32 off, u32 t, u32 c, u32 C, u32 k, u32 pos, float scale)
{
    const u32 k1 = k - 1u;
    float x = P[(unsigned long long)t * p_stride + off + c];
    float acc = 0.0f;
    for (u32 lag = 0; lag < k; lag++) {
        float src = lag == 0u ? x : kv_hist(ring, P, p_stride, off, t + k1 - lag, c, C, k1, pos);
        float wv = dw[lag] + bfv(wt, so + lag * C + c);
        acc = acc + src * wv;
    }
    float o = acc + x;
    return o * scale;
}

// Launch 1 for T rows: out[t * rows + r] = x_t(r) . w[r]. Row t's inputs
// start at x + t * x_stride: the query at 0, the key at xk_off, the value
// at xv_off (0, 0 when the visit has one input).
extern "C" __global__ void ad_products_rows(
    const float* x,
    const u32* w,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows,
    u32 nrows, u32 x_stride, u32 xk_off, u32 xv_off)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 xo = r < q_rows ? 0u : (r < q_rows + k_rows ? xk_off : xv_off);
    const u32 n8 = h / 8u;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (unsigned long long)r * n8 * 4u);
    float acc[ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n8; i += 32u) {
        const uint4 wv = wr[i];
#pragma unroll
        for (u32 t = 0; t < ROWS_MAX; t++) {
            if (t < nrows) { acc[t] = dot8(wv, x + (unsigned long long)t * x_stride + xo + 8u * i, acc[t]); }
        }
    }
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) {
        if (t < nrows) {
            float a = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = a; }
        }
    }
}

// Launch 2 for T rows, grid (nh + 2 nkv) * T: ad_finish on row t's products
// (P + t * p_stride) into row t's output (out + t * out_stride), its log
// scale taus[t]; the key and value rings read, never written.
extern "C" __global__ void ad_finish_rows(
    const float* P,
    const u16* small,
    const float* ring_k,
    const float* ring_v,
    float* out_all,
    u32 nh, u32 nkv, u32 hd, u32 dr, u32 ext, u32 taps, u32 dyn, u32 has_tau, u32 pos_k, u32 pos_v,
    u32 off_r, u32 off_s, u32 off_g, u32 off_k, u32 off_pk, u32 off_v, u32 off_pv,
    u32 so_rs, u32 so_rp, u32 so_kc, u32 so_vc,
    u32 oo_k, u32 oo_v, u32 oo_rel, u32 oo_s, u32 oo_g,
    float qk_thr, float rel_thr, float clip_eps, float eps, float inv_hd, float conv_scale,
    u32 p_stride, u32 out_stride,
    float tau0, float tau1, float tau2, float tau3, float tau4, float tau5, float tau6, float tau7)
{
    __shared__ float X[MAX_HD];
    __shared__ float SQ[MAX_HD];
    __shared__ float R[MAX_DREL];
    __shared__ float RS[MAX_DREL];
    __shared__ float FAC[2];
    const u32 gx = nh + 2u * nkv;
    const u32 t = blockIdx.x / gx;
    const u32 g = blockIdx.x % gx;
    const u32 tid = threadIdx.x;
    const float taus[ROWS_MAX] = { tau0, tau1, tau2, tau3, tau4, tau5, tau6, tau7 };
    const float* Pt = P + (unsigned long long)t * p_stride;
    float* out = out_all + (unsigned long long)t * out_stride;
    if (g < nh) {
        const float tau = taus[t];
        const u32 h = g;
        for (u32 c = tid; c < hd; c += FIN_TG) {
            float v = Pt[h * hd + c] * bfv(small, h * hd + c);
            X[c] = v;
            SQ[c] = v * v;
        }
        for (u32 j = tid; j < dr; j += FIN_TG) {
            float v = Pt[off_r + h * dr + j] * bfv(small, so_rs + h * dr + j);
            R[j] = v;
            RS[j] = v * v;
        }
        __syncthreads();
        if (tid == 0u) {
            FAC[0] = clip_factor(SQ, hd, qk_thr, clip_eps);
            FAC[1] = clip_factor(RS, dr, rel_thr, clip_eps);
        }
        __syncthreads();
        for (u32 c = tid; c < hd; c += FIN_TG) {
            float q = X[c] * FAC[0];
            if (has_tau != 0u) { q = q * tau; }
            out[h * hd + c] = q;
        }
        for (u32 j = tid; j < dr; j += FIN_TG) {
            float r = R[j] * FAC[1];
            if (has_tau != 0u) { r = r * tau; }
            R[j] = r;
        }
        __syncthreads();
        for (u32 e = tid; e < ext; e += FIN_TG) {
            float acc = 0.0f;
            for (u32 j = 0; j < dr; j++) {
                acc = acc + R[j] * bfv(small, so_rp + j * ext + e);
            }
            out[oo_rel + h * ext + e] = acc;
        }
        if (tid == 0u) { out[oo_s + h] = Pt[off_s + h]; }
        for (u32 c = tid; c < hd; c += FIN_TG) {
            float v = Pt[off_g + h * hd + c];
            float z = expf(-v) + 1.0f;
            out[oo_g + h * hd + c] = 1.0f / z;
        }
        return;
    }
    const bool is_k = g < nh + nkv;
    const u32 hh = is_k ? g - nh : g - nh - nkv;
    const u32 C = nkv * hd;
    const float* ring = is_k ? ring_k : ring_v;
    const u32 pos = is_k ? pos_k : pos_v;
    const u32 off = is_k ? off_k : off_v;
    const u32 offp = is_k ? off_pk : off_pv;
    const u32 so = is_k ? so_kc : so_vc;
    for (u32 c = tid; c < hd; c += FIN_TG) {
        const u32 ch = hh * hd + c;
        float y = dyn != 0u
            ? conv_dyn_hist(ring, small, so, Pt + offp + hh * taps, P, p_stride, off, t, ch, C, taps, pos, conv_scale)
            : conv_static_hist(ring, small, so, P, p_stride, off, t, ch, C, taps, pos, conv_scale);
        X[c] = y;
        SQ[c] = y * y;
    }
    __syncthreads();
    if (tid == 0u) {
        if (is_k) {
            FAC[0] = clip_factor(SQ, hd, qk_thr, clip_eps);
        } else {
            float ms = cpu_sum(SQ, hd) * inv_hd + eps;
            FAC[0] = 1.0f / sqrtf(ms);
        }
    }
    __syncthreads();
    const u32 oo = is_k ? oo_k : oo_v;
    for (u32 c = tid; c < hd; c += FIN_TG) { out[oo + hh * hd + c] = X[c] * FAC[0]; }
}

// stage_out for T rows: out[t * rows + r] = (a_t * gate_t) . wo[r]. Row t's
// attention output at av + t * av_stride, its gate at gate + t * g_stride.
extern "C" __global__ void ad_out_rows(
    const float* av,
    const float* gate,
    const u32* w,
    float* out,
    u32 din, u32 rows,
    u32 nrows, u32 av_stride, u32 g_stride)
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
                const float* a = av + (unsigned long long)t * av_stride;
                const float* gt = gate + (unsigned long long)t * g_stride;
                float x[8];
                for (u32 u = 0; u < 8u; u++) { x[u] = a[8u * i + u] * gt[8u * i + u]; }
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

// A key or value ring as n accepted rows leave it, oldest row at 0: one
// thread a channel reads its taps - 1 values, then writes them.
extern "C" __global__ void ad_kv_commit(
    float* ring,
    const float* P,
    u32 C, u32 taps, u32 pos, u32 n, u32 p_stride, u32 off)
{
    const u32 ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) { return; }
    const u32 k1 = taps - 1u;
    float v[ROWS_MAX];
    for (u32 j = 0; j < k1; j++) { v[j] = kv_hist(ring, P, p_stride, off, n + j, ch, C, k1, pos); }
    for (u32 j = 0; j < k1; j++) { ring[j * C + ch] = v[j]; }
}

// ---------------------------------------------------------------------------
// The wide forms (2026-12-12). On the L4 the four-row products cost 1.43 and
// the four-row output projection 2.58 times one row's (job
// 6b1c83a5cc12545d65635ba8), with one weight read for all rows. A lane takes
// eight consecutive activations a row and a chunk, and lanes sit 32 bytes
// apart, so each four-byte load of the kernels above touches 32 sectors of L1
// for 128 useful bytes: 8 loads a row and a chunk for the products, 16 for
// the output projection, whose gate is a second array. At four rows that
// sector traffic, not DRAM, sets the time (*computed*: 230 us against 240
// measured for the products, 160 against 168 for the output).
//
// Here each row's activation (for the output, `a * gate`, formed by the same
// rounded product) is first packed into a contiguous, 16-byte-aligned buffer
// by `ad_pack_rows`; the matvecs then read a chunk as two 16-byte loads a row.
// Same chunks, same lanes, same `dot8` on the same values in the same order,
// same `wsum`: each row's output is the one-row kernel's, bit for bit.

// out[t * n + i] = a[t * a_stride + i] (mul 0) or __fmul_rn(a[...],
// b[t * b_stride + i]) (mul 1), for t < nrows, i < n. One thread a value.
extern "C" __global__ void ad_pack_rows(
    const float* a,
    const float* b,
    float* out,
    u32 n, u32 nrows, u32 a_stride, u32 b_stride, u32 mul)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * nrows) { return; }
    const u32 t = i / n;
    const u32 c = i - t * n;
    const float v = a[(unsigned long long)t * a_stride + c];
    out[i] = mul ? __fmul_rn(v, b[(unsigned long long)t * b_stride + c]) : v;
}

// Eight activations of a packed row, two 16-byte loads.
__device__ __forceinline__ void x8_load(const float* p, float x[8])
{
    const float4 u = reinterpret_cast<const float4*>(p)[0];
    const float4 v = reinterpret_cast<const float4*>(p)[1];
    x[0] = u.x; x[1] = u.y; x[2] = u.z; x[3] = u.w;
    x[4] = v.x; x[5] = v.y; x[6] = v.z; x[7] = v.w;
}

// `ad_products_rows` on a packed x: row t's inputs at x + t * x_stride, which
// with xk_off and xv_off is a multiple of 4.
extern "C" __global__ void ad_products_rows_w(
    const float* x,
    const u32* w,
    float* out,
    u32 h, u32 rows, u32 q_rows, u32 k_rows,
    u32 nrows, u32 x_stride, u32 xk_off, u32 xv_off)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 r = blockIdx.x * NSG + (threadIdx.x >> 5);
    if (r >= rows) { return; }
    const u32 xo = r < q_rows ? 0u : (r < q_rows + k_rows ? xk_off : xv_off);
    const u32 n8 = h / 8u;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (unsigned long long)r * n8 * 4u);
    float acc[ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 i = lane; i < n8; i += 32u) {
        const uint4 wv = wr[i];
#pragma unroll
        for (u32 t = 0; t < ROWS_MAX; t++) {
            if (t < nrows) {
                float xv8[8];
                x8_load(x + (unsigned long long)t * x_stride + xo + 8u * i, xv8);
                acc[t] = dot8(wv, xv8, acc[t]);
            }
        }
    }
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) {
        if (t < nrows) {
            float a = wsum(acc[t]);
            if (lane == 0u) { out[(unsigned long long)t * rows + r] = a; }
        }
    }
}

// `ad_out_rows` on the packed gated rows xg [nrows, din] (`ad_pack_rows`, mul 1).
extern "C" __global__ void ad_out_rows_w(
    const float* xg,
    const u32* w,
    float* out,
    u32 din, u32 rows, u32 nrows)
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
                x8_load(xg + (unsigned long long)t * din + 8u * i, x);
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
