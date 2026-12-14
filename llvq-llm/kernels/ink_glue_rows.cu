// ink_glue_rows: the glue of T decoded rows of one Inkling 2 Mini layer visit
// in the launches of one row (stage fT of the draft route on CUDA,
// `proofs/preregistration-inkling-spec-ft-2026-12-11.md`).
//
// NVRTC sees this file after a copy of `ink_glue.cu` in which the kernels
// glue_pre, glue_msg, glue_gate_down, glue_gate_apply, glue_gate_norm and
// glue_top8 became device functions `NAME_body(bx_, ...)`
// (`llvq_cuda::bodies::kernel_bodies`). Each wrapper below takes row t =
// blockIdx.x / gx and block bx = blockIdx.x % gx, offsets the row's pointers
// and runs the served body: the same operations in the same order on the
// row's values, so each row's output is the one-row launch's, bit for bit.
//
// Two kernels cannot reuse a body: the convolutions of `glue_post_attn` and
// `glue_post_mlp` read and rewrite the ring one row at a time. Their rows
// forms read the ring without writing it, and take the inputs of the rows
// before row t from the call's own inputs: the history of row t is the ring in
// logical order followed by inputs 0..t-1 (`conv_hist`). `glue_ring_commit`
// then writes the ring as n accepted rows leave it, with its oldest row at 0.
// The router holds T sums a warp, each added in the served lane order.
//
// The rows a call holds: at most ROWS_MAX.

#define ROWS_MAX 8u

// Tap j (oldest first) of row t's convolution: S[t + j], where S is the ring
// in logical order (k1 rows from `pos`) and then the inputs xs[0..].
__device__ __forceinline__ float hist_at(const float* ring, const float* xs, u32 s, u32 c, u32 h, u32 k1, u32 pos)
{
    return s < k1 ? ring[((pos + s) % k1) * h + c] : xs[(s - k1) * h + c];
}

// conv_ring of row t without the write: the served operations in the served order.
__device__ __forceinline__ float conv_hist(const float* ring, const float* w, const float* xs, u32 t, u32 c, u32 h, u32 k,
                                           u32 pos, float scale)
{
    u32 k1 = k - 1u;
    float acc = 0.0f;
    for (u32 j = 0; j < k1; j++) {
        float v = hist_at(ring, xs, t + j, c, h, k1, pos);
        acc = __fadd_rn(acc, __fmul_rn(v, w[c * k + j]));
    }
    float x = xs[t * h + c];
    acc = __fadd_rn(acc, __fmul_rn(x, w[c * k + k1]));
    float o = __fadd_rn(acc, x);
    return __fmul_rn(o, scale);
}

// The message queries of T rows: grid nq * T. partial, states: [T, h]; out [T, nq, h].
extern "C" __global__ void glue_msg_rows(
    const float* partial,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 has_msg, u32 n_norms, u32 rank,
    float eps, float bar_eps, float inv_h, float bar_scale)
{
    const u32 t = blockIdx.x / nq;
    const u32 bx = blockIdx.x % nq;
    const unsigned long long o = (unsigned long long)t * h;
    glue_msg_body(bx, partial + o, s0 + o, s1 + o, s2 + o, s3 + o, s4 + o, s5 + o, queries,
                  out + (unsigned long long)t * nq * h, h, n_states, nq, has_msg, n_norms, rank, eps, bar_eps, inv_h,
                  bar_scale);
}

// glue_pre of T rows: grid nout * T. hin, states: [T, h]. msg0..2: row 0's
// three messages, row t's at + t * msg_stride. out: row t at t * out_stride.
extern "C" __global__ void glue_pre_rows(
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    const float* norm0, const float* norm1, const float* norm2,
    const float* msg0, const float* msg1, const float* msg2,
    const float* down0, const float* forget0, const float* gain0,
    const float* down1, const float* forget1, const float* gain1,
    const float* down2, const float* forget2, const float* gain2,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 has_msg, u32 n_norms, u32 rank,
    float eps, float bar_eps, float inv_h, float bar_scale,
    u32 nout, u32 msg_stride, u32 out_stride)
{
    const u32 t = blockIdx.x / nout;
    const u32 bx = blockIdx.x % nout;
    const unsigned long long o = (unsigned long long)t * h;
    const unsigned long long m = (unsigned long long)t * msg_stride;
    glue_pre_body(bx, hin + o, s0 + o, s1 + o, s2 + o, s3 + o, s4 + o, s5 + o, queries, norm0, norm1, norm2,
                  msg0 + m, msg1 + m, msg2 + m, down0, forget0, gain0, down1, forget1, gain1, down2, forget2, gain2,
                  out + (unsigned long long)t * out_stride, h, n_states, nq, has_msg, n_norms, rank, eps, bar_eps,
                  inv_h, bar_scale);
}

// The three launches of the message gates, n gates a row, T rows. xa: row t
// at t * xa_stride (its n rows, then their factors, as stage A wrote them);
// messages: row t's at + t * msg_stride.
extern "C" __global__ void glue_gate_down_rows(
    const float* xa,
    const float* msg0, const float* msg1, const float* msg2,
    const float* down0, const float* down1, const float* down2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per,
    u32 xa_stride, u32 msg_stride)
{
    const u32 gx = n * rank;
    const u32 t = blockIdx.x / gx;
    const u32 bx = blockIdx.x % gx;
    const unsigned long long m = (unsigned long long)t * msg_stride;
    glue_gate_down_body(bx, xa + (unsigned long long)t * xa_stride, msg0 + m, msg1 + m, msg2 + m, down0, down1,
                        down2, out + (unsigned long long)t * gx, h, rank, n, n_norms, eps, inv_h, per);
}

extern "C" __global__ void glue_gate_apply_rows(
    const float* xa,
    const float* g,
    const float* msg0, const float* msg1, const float* msg2,
    const float* forget0, const float* forget1, const float* forget2,
    const float* gain0, const float* gain1, const float* gain2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per,
    u32 xa_stride, u32 msg_stride)
{
    const u32 gx = n * ((h + per - 1u) / per);
    const u32 t = blockIdx.x / gx;
    const u32 bx = blockIdx.x % gx;
    const unsigned long long m = (unsigned long long)t * msg_stride;
    glue_gate_apply_body(bx, xa + (unsigned long long)t * xa_stride, g + (unsigned long long)t * n * rank, msg0 + m,
                         msg1 + m, msg2 + m, forget0, forget1, forget2, gain0, gain1, gain2,
                         out + (unsigned long long)t * n * h, h, rank, n, n_norms, eps, inv_h, per);
}

extern "C" __global__ void glue_gate_norm_rows(
    const float* x,
    const float* norm0, const float* norm1, const float* norm2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per)
{
    const u32 t = blockIdx.x / n;
    const u32 bx = blockIdx.x % n;
    const unsigned long long o = (unsigned long long)t * n * h;
    glue_gate_norm_body(bx, x + o, norm0, norm1, norm2, out + o, h, rank, n, n_norms, eps, inv_h, per);
}

// glue_post_attn of T rows, one block a row: the ring is read, never
// written. attn, hin, states: [T, h]; msg: row t's at + t * msg_stride; out:
// row t at t * out_stride.
extern "C" __global__ void glue_post_attn_rows(
    const float* attn,
    const float* ring,
    const float* conv_w,
    const float* hin_all,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* mlp_q,
    const float* msg_all,
    const float* down, const float* forget, const float* gain,
    const float* norm_w,
    const float* router_w,
    float* out_all,
    u32 h, u32 n_states, u32 boundary, u32 has_msg, u32 rank, u32 experts, u32 k, u32 pos,
    float eps, float bar_eps, float inv_h, float bar_scale, float conv_scale,
    u32 msg_stride, u32 out_stride)
{
    __shared__ float X[MAX_H];
    __shared__ float scr[32];
    const u32 t = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    const unsigned long long o = (unsigned long long)t * h;
    const float* hin = hin_all + o;
    const float* msg = msg_all + (unsigned long long)t * msg_stride;
    float* out = out_all + (unsigned long long)t * out_stride;
    for (u32 c = tid; c < h; c += GLUE_TG) {
        float v = conv_hist(ring, conv_w, attn, t, c, h, k, pos, conv_scale);
        out[c] = boundary != 0u ? v : __fadd_rn(hin[c], v);
    }
    __syncthreads();
    const float* src[MAX_STATES + 2];
    const float* st[MAX_STATES] = { s0 + o, s1 + o, s2 + o, s3 + o, s4 + o, s5 + o };
    u32 n = 0;
    for (u32 i = 0; i < n_states; i++) { src[n++] = st[i]; }
    if (boundary != 0u) { src[n++] = hin; }
    src[n++] = out;
    bar_one(mlp_q, src, n, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);
    if (has_msg != 0u) {
        float ix = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
        float im = inv_rms(msg, h, inv_h, eps, scr, tid, lane, sg);
        for (u32 c = tid; c < h; c += GLUE_TG) { out[h + c] = X[c]; }
        if (tid == 0u) {
            out[2u * h] = ix;
            out[2u * h + 1u] = im;
        }
        return;
    }
    float inv = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
    for (u32 c = tid; c < h; c += GLUE_TG) {
        float v = X[c] * inv;
        out[h + c] = v * norm_w[c];
    }
}

// The router's scores of T rows, one warp an expert, T sums a warp, each in
// the served order. xn: row t at t * xn_stride. out: [T, experts].
extern "C" __global__ void glue_router_rows(
    const float* xn,
    const float* router_w,
    float* out,
    u32 h, u32 experts, u32 rows, u32 xn_stride)
{
    const u32 e = blockIdx.x;
    const u32 lane = threadIdx.x;
    const float* row = router_w + e * h;
    float acc[ROWS_MAX];
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) { acc[t] = 0.0f; }
    for (u32 c = lane; c < h; c += 32u) {
        const float w = row[c];
#pragma unroll
        for (u32 t = 0; t < ROWS_MAX; t++) {
            if (t < rows) { acc[t] = acc[t] + w * xn[(unsigned long long)t * xn_stride + c]; }
        }
    }
#pragma unroll
    for (u32 t = 0; t < ROWS_MAX; t++) {
        if (t < rows) {
            float a = wsum(acc[t]);
            if (lane == 0u) {
                float z = expf(-a) + 1.0f;
                out[t * experts + e] = 1.0f / z;
            }
        }
    }
}

// glue_top8 of T rows, one block a row. scores: [T, e]; out: row t at t * (e + 2k + 1).
extern "C" __global__ void glue_top8_rows(
    const float* scores,
    const float* bias,
    float* out,
    u32 e, u32 k, float scale)
{
    const u32 t = blockIdx.x;
    glue_top8_body(0u, scores + (unsigned long long)t * e, bias, out + (unsigned long long)t * (e + 2u * k + 1u), e, k,
                   scale);
}

// The routing of T rows as the MoE launches read it, one thread a slot
// (t, j), j < k. out: the flat routing [ids T*k | weights T*k] (slot t*k + j,
// each row's ids ascending), then each row's own [ids k | weights k].
extern "C" __global__ void glue_sel_rows(
    const float* top,
    u32* out,
    u32 e, u32 k, u32 rows)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 nk = rows * k;
    if (i >= nk) { return; }
    const u32 t = i / k;
    const u32 j = i % k;
    const float* tp = top + (unsigned long long)t * (e + 2u * k + 1u);
    const u32 id = (u32)tp[e + k + 1u + j];
    const u32 w = __float_as_uint(tp[e + j]);
    out[i] = id;
    out[nk + i] = w;
    out[2u * nk + t * 2u * k + j] = id;
    out[2u * nk + t * 2u * k + k + j] = w;
}

// glue_post_mlp of T rows, one thread a (row, channel): the ring is read,
// never written. m: [T, h]; residual: row t at t * res_stride; out: [T, h].
extern "C" __global__ void glue_post_mlp_rows(
    const float* m,
    const float* ring,
    const float* conv_w,
    const float* residual,
    float* out,
    u32 h, u32 k, u32 pos, float conv_scale, u32 rows, u32 res_stride)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * h) { return; }
    const u32 t = i / h;
    const u32 c = i % h;
    float v = conv_hist(ring, conv_w, m, t, c, h, k, pos, conv_scale);
    out[i] = __fadd_rn(residual[(unsigned long long)t * res_stride + c], v);
}

// The ring as `n` accepted rows of `xs` leave it, oldest row at 0: logical
// row j is S[n + j]. One thread a channel reads its k - 1 values, then writes them.
extern "C" __global__ void glue_ring_commit(
    float* ring,
    const float* xs,
    u32 h, u32 k, u32 pos, u32 n)
{
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= h) { return; }
    const u32 k1 = k - 1u;
    float v[ROWS_MAX];
    for (u32 j = 0; j < k1; j++) { v[j] = hist_at(ring, xs, n + j, c, h, k1, pos); }
    for (u32 j = 0; j < k1; j++) { ring[j * h + c] = v[j]; }
}

// The wide form of glue_router_rows (2026-12-12): one warp a (row, expert)
// pair, e * T warps, where glue_router_rows has one warp an expert walk the T
// rows (on the L4 its four-row launch cost 3.3 times the one-row one, a chain
// of h / 32 loads a row in series). Each sum is glue_router's: the lane's
// columns ascending, then wsum; the same sigmoid. Grid: experts * rows warps.
extern "C" __global__ void glue_router_rows_w(
    const float* xn,
    const float* router_w,
    float* out,
    u32 h, u32 experts, u32 rows, u32 xn_stride)
{
    const u32 e = blockIdx.x % experts;
    const u32 t = blockIdx.x / experts;
    const u32 lane = threadIdx.x;
    if (t >= rows) { return; }
    const float* wrow = router_w + e * h;
    const float* x = xn + (unsigned long long)t * xn_stride;
    float acc = 0.0f;
    for (u32 c = lane; c < h; c += 32u) { acc = acc + wrow[c] * x[c]; }
    acc = wsum(acc);
    if (lane == 0u) {
        const float z = expf(-acc) + 1.0f;
        out[(unsigned long long)t * experts + e] = 1.0f / z;
    }
}
