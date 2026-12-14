// ink_glue_tree: the glue kernels of an Inkling 2 Mini layer visit with their
// sums as fixed trees over a block of LT threads (lever `--glue-sums tree`,
// `Levers::glue_tree`, `docs/plan-noyau-liaison-2026-12-13.md`). Off by
// default; the served kernels of `ink_glue.cu` stay as they are.
//
// NVRTC sees this file after `ink_glue.cu` (its `u32`, `MAX_*`, `conv_ring`)
// in a unit of its own (`units::glue_tree`). Each kernel takes the parameters
// of the served kernel it stands for, in the same order; the rows forms take
// those of `ink_glue_rows.cu`. Only the grid and the block change: LT threads
// a block. The one-row form of a family and its rows form call ONE body with
// the row's pointers, so a row of a rows launch is the one-row launch's value
// bit for bit, whatever the compiler does with that body.
//
// CLASS B. The served kernels add in a lane or block order that leaves NVRTC
// free to contract `a + b * c` into an fma. These kernels change that order,
// so their values are not the served bits. Their own order is the contract
// below, written with explicit `__fmaf_rn`, `__fmul_rn`, `__fadd_rn`,
// `__fdiv_rn` and `__fsqrt_rn` so that no contraction is left to the
// compiler; it is deterministic (a fixed tree, no atomics, no order that
// depends on the data), and `llvq-cuda/tests/ink_liaison_matches_twin.rs`
// replays it against a scalar twin.
//
// The reduction contract, for one sum S of terms t(c) over c in [0, n):
//   1. Thread p of the block (p < LT) holds a = 0, then a = fma(x(c), y(c), a)
//      for c = p, p + LT, p + 2 LT, ... ascending (one fused multiply-add a
//      term; a term that is a product of three is fma(x, __fmul_rn(y, z), a)).
//   2. Warp w (threads 32w .. 32w + 31) adds its 32 values by the butterfly
//      v = v + shfl_xor(v, o) for o = 16, 8, 4, 2, 1: lane l at step o adds
//      its partner l ^ o, and every lane ends with the same value.
//   3. The LT / 32 warp sums sit in slots 0 .. LT/32 - 1 of 32 slots, the
//      other slots 0.0f, and the butterfly of step 2 adds the 32 slots.
// A gate's rank sums (`gt_gate_apply`) run the same steps within eight lanes:
// sub-lane s of a channel takes the terms r = 32 i + 4 s + q, i ascending then
// q = 0 .. 3, then the butterfly with o = 4, 2, 1.

#define LT 256u
#define LT_W (LT / 32u)
#define GT_SRC (MAX_STATES + 2u)
// The values one block attention batches: GT_SRC sums of squares, GT_SRC dots, one message sum of squares.
#define GT_NV (2u * GT_SRC + 1u)

__device__ __forceinline__ float gt_wsum(float v)
{
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Steps 2 and 3 of the contract for the values v[i], i < GT_NV, with on[i]
// uniform over the block: two barriers for all of them. scr: GT_NV * LT_W floats.
__device__ __forceinline__ void gt_block_sums(float* v, const bool* on, float* scr, u32 lane, u32 wp)
{
#pragma unroll
    for (u32 i = 0; i < GT_NV; i++) {
        if (on[i]) {
            float s = gt_wsum(v[i]);
            if (lane == 0u) { scr[i * LT_W + wp] = s; }
        }
    }
    __syncthreads();
#pragma unroll
    for (u32 i = 0; i < GT_NV; i++) {
        if (on[i]) {
            float t = lane < LT_W ? scr[i * LT_W + lane] : 0.0f;
            v[i] = gt_wsum(t);
        }
    }
    __syncthreads();
}

// One value: steps 2 and 3. scr: LT_W floats.
__device__ __forceinline__ float gt_block_sum1(float v, float* scr, u32 lane, u32 wp)
{
    float s = gt_wsum(v);
    if (lane == 0u) { scr[wp] = s; }
    __syncthreads();
    float t = lane < LT_W ? scr[lane] : 0.0f;
    t = gt_wsum(t);
    __syncthreads();
    return t;
}

// 1 / sqrt(ss * inv_n + eps), each operation rounded once.
__device__ __forceinline__ float gt_inv_rms(float ss, float inv_n, float eps)
{
    float ms = __fadd_rn(__fmul_rn(ss, inv_n), eps);
    return __fdiv_rn(1.0f, __fsqrt_rn(ms));
}

// ---- the router: sigmoid(router_w[e] . xn), one block an expert ---------------

__device__ __forceinline__ void gt_router_body(u32 e, const float* xn, const float* router_w, float* out, u32 h, float* scr)
{
    const u32 tid = threadIdx.x;
    const float* row = router_w + (unsigned long long)e * h;
    float acc = 0.0f;
    for (u32 c = tid; c < h; c += LT) { acc = __fmaf_rn(row[c], xn[c], acc); }
    acc = gt_block_sum1(acc, scr, tid & 31u, tid >> 5);
    if (tid == 0u) {
        float z = __fadd_rn(expf(-acc), 1.0f);
        out[e] = __fdiv_rn(1.0f, z);
    }
}

// glue_router: grid `experts` blocks.
extern "C" __global__ void gt_router(
    const float* xn,
    const float* router_w,
    float* out,
    u32 h, u32 experts)
{
    __shared__ float scr[LT_W];
    gt_router_body(blockIdx.x, xn, router_w, out, h, scr);
}

// glue_router_rows(_w) of T rows: grid experts * rows blocks, block b is
// expert b % experts of row b / experts. xn: row t at t * xn_stride.
extern "C" __global__ void gt_router_rows(
    const float* xn,
    const float* router_w,
    float* out,
    u32 h, u32 experts, u32 rows, u32 xn_stride)
{
    __shared__ float scr[LT_W];
    const u32 e = blockIdx.x % experts;
    const u32 t = blockIdx.x / experts;
    if (t >= rows) { return; }
    gt_router_body(e, xn + (unsigned long long)t * xn_stride, router_w, out + (unsigned long long)t * experts, h, scr);
}

// ---- the message gates ---------------------------------------------------------

// Step 1 of a gate: g[s] = down[r] . [X * ix, m * im] for s = j * rank + r,
// the X half first, then the message half, one accumulator a thread.
__device__ __forceinline__ void gt_gate_down_body(
    u32 s, const float* xa,
    const float* msg0, const float* msg1, const float* msg2,
    const float* down0, const float* down1, const float* down2,
    float* out, u32 h, u32 rank, u32 n, float* scr)
{
    const u32 tid = threadIdx.x;
    const u32 j = s / rank;
    const u32 r = s % rank;
    const float* X = xa + (unsigned long long)j * h;
    const float* m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    const float* dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
    const float ix = xa[n * h + 2u * j];
    const float im = xa[n * h + 2u * j + 1u];
    const float* row = dw + (unsigned long long)r * 2u * h;
    float acc = 0.0f;
    for (u32 c = tid; c < h; c += LT) { acc = __fmaf_rn(row[c], __fmul_rn(X[c], ix), acc); }
    for (u32 c = tid; c < h; c += LT) { acc = __fmaf_rn(row[h + c], __fmul_rn(m[c], im), acc); }
    acc = gt_block_sum1(acc, scr, tid & 31u, tid >> 5);
    if (tid == 0u) { out[s] = acc; }
}

// glue_gate_down: grid n * rank blocks.
extern "C" __global__ void gt_gate_down(
    const float* xa,
    const float* msg0, const float* msg1, const float* msg2,
    const float* down0, const float* down1, const float* down2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per)
{
    __shared__ float scr[LT_W];
    gt_gate_down_body(blockIdx.x, xa, msg0, msg1, msg2, down0, down1, down2, out, h, rank, n, scr);
}

// glue_gate_down_rows: grid T * n * rank blocks.
extern "C" __global__ void gt_gate_down_rows(
    const float* xa,
    const float* msg0, const float* msg1, const float* msg2,
    const float* down0, const float* down1, const float* down2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per,
    u32 xa_stride, u32 msg_stride)
{
    __shared__ float scr[LT_W];
    const u32 gx = n * rank;
    const u32 t = blockIdx.x / gx;
    const u32 bx = blockIdx.x % gx;
    const unsigned long long m = (unsigned long long)t * msg_stride;
    gt_gate_down_body(bx, xa + (unsigned long long)t * xa_stride, msg0 + m, msg1 + m, msg2 + m, down0, down1, down2,
                      out + (unsigned long long)t * gx, h, rank, n, scr);
}

// Step 2: (1 - tanh(F g)) * X + tanh(G g) * m, eight lanes a channel, 32
// channels a block. Block s: gate j = s / groups, channels from (s % groups) * 32.
// Wants rank % 32 == 0 (the host keeps the served kernel otherwise).
__device__ __forceinline__ void gt_gate_apply_body(
    u32 s, const float* xa, const float* g,
    const float* msg0, const float* msg1, const float* msg2,
    const float* forget0, const float* forget1, const float* forget2,
    const float* gain0, const float* gain1, const float* gain2,
    float* out, u32 h, u32 rank)
{
    const u32 tid = threadIdx.x;
    const u32 sub = tid & 7u;
    const u32 groups = (h + 31u) / 32u;
    const u32 j = s / groups;
    const u32 c = (s % groups) * 32u + (tid >> 3);
    const float* m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    const float* fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
    const float* gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
    const float* G = g + (unsigned long long)j * rank;
    float af = 0.0f;
    float ag = 0.0f;
    if (c < h) {
        const float* fr = fw + (unsigned long long)c * rank;
        const float* gr = gw + (unsigned long long)c * rank;
        for (u32 b = 0; b < rank; b += 32u) {
            const u32 r0 = b + 4u * sub;
#pragma unroll
            for (u32 q = 0; q < 4u; q++) {
                const float gv = G[r0 + q];
                af = __fmaf_rn(fr[r0 + q], gv, af);
                ag = __fmaf_rn(gr[r0 + q], gv, ag);
            }
        }
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        af = __fadd_rn(af, __shfl_xor_sync(0xffffffffu, af, o));
        ag = __fadd_rn(ag, __shfl_xor_sync(0xffffffffu, ag, o));
    }
    if (sub == 0u && c < h) {
        const float f = tanhf(af);
        const float gg = tanhf(ag);
        const float keep = __fsub_rn(1.0f, f);
        const float p = __fmul_rn(keep, xa[(unsigned long long)j * h + c]);
        const float q = __fmul_rn(gg, m[c]);
        out[(unsigned long long)j * h + c] = __fadd_rn(p, q);
    }
}

// glue_gate_apply: grid n * ceil(h / 32) blocks.
extern "C" __global__ void gt_gate_apply(
    const float* xa,
    const float* g,
    const float* msg0, const float* msg1, const float* msg2,
    const float* forget0, const float* forget1, const float* forget2,
    const float* gain0, const float* gain1, const float* gain2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per)
{
    gt_gate_apply_body(blockIdx.x, xa, g, msg0, msg1, msg2, forget0, forget1, forget2, gain0, gain1, gain2, out, h, rank);
}

// glue_gate_apply_rows: grid T * n * ceil(h / 32) blocks.
extern "C" __global__ void gt_gate_apply_rows(
    const float* xa,
    const float* g,
    const float* msg0, const float* msg1, const float* msg2,
    const float* forget0, const float* forget1, const float* forget2,
    const float* gain0, const float* gain1, const float* gain2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per,
    u32 xa_stride, u32 msg_stride)
{
    const u32 gx = n * ((h + 31u) / 32u);
    const u32 t = blockIdx.x / gx;
    const u32 bx = blockIdx.x % gx;
    const unsigned long long m = (unsigned long long)t * msg_stride;
    gt_gate_apply_body(bx, xa + (unsigned long long)t * xa_stride, g + (unsigned long long)t * n * rank, msg0 + m,
                       msg1 + m, msg2 + m, forget0, forget1, forget2, gain0, gain1, gain2,
                       out + (unsigned long long)t * n * h, h, rank);
}

// ---- the block residual attention and the norms ----------------------------------

// What the block residual of one query leaves: X in shared memory, and the
// factors the caller asked for. src: the n sources (n <= GT_SRC), as eight
// pointers of which the first n are read.
//
// bar: whether there is a block attention (else X = src[0], a copy).
// msg: a message whose 1 / rms the caller wants (im), or null.
// norm: whether the caller wants 1 / rms(X) (ix).
//
// The order, beyond the contract's sums. Pass 1 sums, for every source i,
// src_i . src_i and q . src_i (and m . m), each by the contract, all in one
// batch. Then, in f32 and one rounding an operation:
//   inv_i = 1 / sqrt(ss_i / h + bar_eps), w_i = (dot_i * inv_i) * scale,
//   w_i = exp(w_i - max w) / z, z the sum of the exponentials in i order,
//   a_i = w_i * inv_i.
// Pass 2: X[c] = fma(a_{n-1}, src_{n-1}[c], ... fma(a_0, src_0[c], 0)), then
// the sum of X[c]^2 by the contract.
struct GtSrc {
    const float* p[GT_SRC];
};

__device__ __forceinline__ void gt_bar(const float* q, GtSrc src, u32 n, bool bar, const float* msg, bool norm, u32 h,
                                       float inv_h, float bar_eps, float eps, float scale, float* X, float* scr,
                                       float* ix, float* im)
{
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 wp = tid >> 5;
    float a[GT_SRC];
    if (bar) {
        float v[GT_NV];
        bool on[GT_NV];
#pragma unroll
        for (u32 i = 0; i < GT_NV; i++) {
            v[i] = 0.0f;
            on[i] = i < GT_SRC ? i < n : (i < 2u * GT_SRC ? i - GT_SRC < n : msg != 0);
        }
        for (u32 c = tid; c < h; c += LT) {
            const float qc = q[c];
#pragma unroll
            for (u32 i = 0; i < GT_SRC; i++) {
                if (i < n) {
                    const float x = src.p[i][c];
                    v[i] = __fmaf_rn(x, x, v[i]);
                    v[GT_SRC + i] = __fmaf_rn(qc, x, v[GT_SRC + i]);
                }
            }
            if (msg != 0) {
                const float y = msg[c];
                v[2u * GT_SRC] = __fmaf_rn(y, y, v[2u * GT_SRC]);
            }
        }
        gt_block_sums(v, on, scr, lane, wp);
        float w[GT_SRC];
        float mx = 0.0f;
#pragma unroll
        for (u32 i = 0; i < GT_SRC; i++) {
            a[i] = 0.0f;
            w[i] = 0.0f;
            if (i < n) {
                a[i] = gt_inv_rms(v[i], inv_h, bar_eps);
                w[i] = __fmul_rn(__fmul_rn(v[GT_SRC + i], a[i]), scale);
                mx = i == 0u ? w[i] : fmaxf(mx, w[i]);
            }
        }
        float z = 0.0f;
#pragma unroll
        for (u32 i = 0; i < GT_SRC; i++) {
            if (i < n) {
                w[i] = expf(__fsub_rn(w[i], mx));
                z = __fadd_rn(z, w[i]);
            }
        }
#pragma unroll
        for (u32 i = 0; i < GT_SRC; i++) {
            if (i < n) { a[i] = __fmul_rn(__fdiv_rn(w[i], z), a[i]); }
        }
        if (msg != 0) { *im = gt_inv_rms(v[2u * GT_SRC], inv_h, eps); }
    } else if (msg != 0) {
        float y2 = 0.0f;
        for (u32 c = tid; c < h; c += LT) { const float y = msg[c]; y2 = __fmaf_rn(y, y, y2); }
        *im = gt_inv_rms(gt_block_sum1(y2, scr, lane, wp), inv_h, eps);
    }
    float xx = 0.0f;
    for (u32 c = tid; c < h; c += LT) {
        float x;
        if (bar) {
            x = 0.0f;
#pragma unroll
            for (u32 i = 0; i < GT_SRC; i++) {
                if (i < n) { x = __fmaf_rn(a[i], src.p[i][c], x); }
            }
        } else {
            x = src.p[0][c];
        }
        X[c] = x;
        xx = __fmaf_rn(x, x, xx);
    }
    if (norm) { *ix = gt_inv_rms(gt_block_sum1(xx, scr, lane, wp), inv_h, eps); }
    __syncthreads();
}

// glue_pre's body for output j: the block residual of query j (or of query 0,
// or none), then either the normed row, or (has_msg) the row before its gate
// and (1 / rms(row), 1 / rms(message)).
__device__ __forceinline__ void gt_pre_body(
    u32 j,
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    const float* norm0, const float* norm1, const float* norm2,
    const float* msg0, const float* msg1, const float* msg2,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 has_msg, u32 n_norms,
    float eps, float bar_eps, float inv_h, float bar_scale, float* X, float* scr)
{
    const u32 tid = threadIdx.x;
    GtSrc src;
    const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    u32 n;
    if (nq == 0u) {
        src.p[0] = hin;
#pragma unroll
        for (u32 i = 1; i < GT_SRC; i++) { src.p[i] = hin; }
        n = 1u;
    } else {
#pragma unroll
        for (u32 i = 0; i < GT_SRC; i++) {
            src.p[i] = i < MAX_STATES && i < n_states ? st[i < MAX_STATES ? i : 0] : hin;
        }
        n = n_states + 1u;
    }
    const u32 qi = nq == 3u ? j : 0u;
    const float* m = has_msg != 0u ? (j == 0u ? msg0 : (j == 1u ? msg1 : msg2)) : 0;
    float ix = 0.0f;
    float im = 0.0f;
    gt_bar(queries + (unsigned long long)qi * h, src, n, nq != 0u, m, true, h, inv_h, bar_eps, eps, bar_scale, X, scr,
           &ix, &im);
    if (has_msg != 0u) {
        for (u32 c = tid; c < h; c += LT) { out[(unsigned long long)j * h + c] = X[c]; }
        if (tid == 0u) {
            out[3u * h + 2u * j] = ix;
            out[3u * h + 2u * j + 1u] = im;
        }
        return;
    }
    const u32 ni = n_norms == 3u ? j : 0u;
    const float* w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
    for (u32 c = tid; c < h; c += LT) { out[(unsigned long long)j * h + c] = __fmul_rn(__fmul_rn(X[c], ix), w[c]); }
}

// glue_pre: grid nout blocks.
extern "C" __global__ void gt_pre(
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
    float eps, float bar_eps, float inv_h, float bar_scale)
{
    __shared__ float X[MAX_H];
    __shared__ float scr[GT_NV * LT_W];
    gt_pre_body(blockIdx.x, hin, s0, s1, s2, s3, s4, s5, queries, norm0, norm1, norm2, msg0, msg1, msg2, out, h,
                n_states, nq, has_msg, n_norms, eps, bar_eps, inv_h, bar_scale, X, scr);
}

// glue_pre_rows: grid nout * T blocks, the arguments of `ink_glue_rows.cu`.
extern "C" __global__ void gt_pre_rows(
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
    __shared__ float X[MAX_H];
    __shared__ float scr[GT_NV * LT_W];
    const u32 t = blockIdx.x / nout;
    const u32 bx = blockIdx.x % nout;
    const unsigned long long o = (unsigned long long)t * h;
    const unsigned long long m = (unsigned long long)t * msg_stride;
    gt_pre_body(bx, hin + o, s0 + o, s1 + o, s2 + o, s3 + o, s4 + o, s5 + o, queries, norm0, norm1, norm2, msg0 + m,
                msg1 + m, msg2 + m, out + (unsigned long long)t * out_stride, h, n_states, nq, has_msg, n_norms, eps,
                bar_eps, inv_h, bar_scale, X, scr);
}

// glue_msg's body: query j's block residual over the states and `partial`.
__device__ __forceinline__ void gt_msg_body(
    u32 j, const float* partial,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries, float* out, u32 h, u32 n_states, float bar_eps, float inv_h, float bar_scale, float* X,
    float* scr)
{
    const u32 tid = threadIdx.x;
    GtSrc src;
    const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
#pragma unroll
    for (u32 i = 0; i < GT_SRC; i++) { src.p[i] = i < MAX_STATES && i < n_states ? st[i < MAX_STATES ? i : 0] : partial; }
    float ix = 0.0f;
    float im = 0.0f;
    gt_bar(queries + (unsigned long long)j * h, src, n_states + 1u, true, 0, false, h, inv_h, bar_eps, 0.0f, bar_scale,
           X, scr, &ix, &im);
    for (u32 c = tid; c < h; c += LT) { out[(unsigned long long)j * h + c] = X[c]; }
}

// glue_msg: grid nq blocks.
extern "C" __global__ void gt_msg(
    const float* partial,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 has_msg, u32 n_norms, u32 rank,
    float eps, float bar_eps, float inv_h, float bar_scale)
{
    __shared__ float X[MAX_H];
    __shared__ float scr[GT_NV * LT_W];
    gt_msg_body(blockIdx.x, partial, s0, s1, s2, s3, s4, s5, queries, out, h, n_states, bar_eps, inv_h, bar_scale, X,
                scr);
}

// glue_msg_rows: grid nq * T blocks.
extern "C" __global__ void gt_msg_rows(
    const float* partial,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 has_msg, u32 n_norms, u32 rank,
    float eps, float bar_eps, float inv_h, float bar_scale)
{
    __shared__ float X[MAX_H];
    __shared__ float scr[GT_NV * LT_W];
    const u32 t = blockIdx.x / nq;
    const u32 bx = blockIdx.x % nq;
    const unsigned long long o = (unsigned long long)t * h;
    gt_msg_body(bx, partial + o, s0 + o, s1 + o, s2 + o, s3 + o, s4 + o, s5 + o, queries,
                out + (unsigned long long)t * nq * h, h, n_states, bar_eps, inv_h, bar_scale, X, scr);
}

// glue_post_attn after its convolution: `out[0, h)` holds the residual. The
// block residual of the MLP query over the states, the input at a block
// boundary, and the residual; then the normed MLP input, or (has_msg) the row
// before its gate and (1 / rms(row), 1 / rms(message)).
__device__ __forceinline__ void gt_post_body(
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* mlp_q, const float* msg, const float* norm_w, float* out,
    u32 h, u32 n_states, u32 boundary, u32 has_msg, float eps, float bar_eps, float inv_h, float bar_scale, float* X,
    float* scr)
{
    const u32 tid = threadIdx.x;
    GtSrc src;
    const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    const u32 nb = n_states + (boundary != 0u ? 1u : 0u);
#pragma unroll
    for (u32 i = 0; i < GT_SRC; i++) {
        const float* p = out;
        if (i < MAX_STATES && i < n_states) {
            p = st[i < MAX_STATES ? i : 0];
        } else if (boundary != 0u && i == n_states) {
            p = hin;
        }
        src.p[i] = p;
    }
    float ix = 0.0f;
    float im = 0.0f;
    gt_bar(mlp_q, src, nb + 1u, true, has_msg != 0u ? msg : 0, true, h, inv_h, bar_eps, eps, bar_scale, X, scr, &ix,
           &im);
    if (has_msg != 0u) {
        for (u32 c = tid; c < h; c += LT) { out[h + c] = X[c]; }
        if (tid == 0u) {
            out[2u * h] = ix;
            out[2u * h + 1u] = im;
        }
        return;
    }
    for (u32 c = tid; c < h; c += LT) { out[h + c] = __fmul_rn(__fmul_rn(X[c], ix), norm_w[c]); }
}

// glue_post_attn: one block; the convolution is the served `conv_ring`.
extern "C" __global__ void gt_post_attn(
    const float* attn,
    float* ring,
    const float* conv_w,
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* mlp_q,
    const float* msg,
    const float* down, const float* forget, const float* gain,
    const float* norm_w,
    const float* router_w,
    float* out,
    u32 h, u32 n_states, u32 boundary, u32 has_msg, u32 rank, u32 experts, u32 k, u32 pos,
    float eps, float bar_eps, float inv_h, float bar_scale, float conv_scale)
{
    __shared__ float X[MAX_H];
    __shared__ float scr[GT_NV * LT_W];
    for (u32 c = threadIdx.x; c < h; c += LT) {
        float v = conv_ring(ring, conv_w, attn[c], c, h, k, pos, conv_scale);
        out[c] = boundary != 0u ? v : __fadd_rn(hin[c], v);
    }
    __syncthreads();
    gt_post_body(hin, s0, s1, s2, s3, s4, s5, mlp_q, msg, norm_w, out, h, n_states, boundary, has_msg, eps, bar_eps,
                 inv_h, bar_scale, X, scr);
}

// The served `conv_hist` of `ink_glue_rows.cu`, the same operations in the same order.
__device__ __forceinline__ float gt_conv_hist(const float* ring, const float* w, const float* xs, u32 t, u32 c, u32 h,
                                              u32 k, u32 pos, float scale)
{
    u32 k1 = k - 1u;
    float acc = 0.0f;
    for (u32 j = 0; j < k1; j++) {
        const u32 s = t + j;
        float v = s < k1 ? ring[((pos + s) % k1) * h + c] : xs[(s - k1) * h + c];
        acc = __fadd_rn(acc, __fmul_rn(v, w[c * k + j]));
    }
    float x = xs[t * h + c];
    acc = __fadd_rn(acc, __fmul_rn(x, w[c * k + k1]));
    float o = __fadd_rn(acc, x);
    return __fmul_rn(o, scale);
}

// glue_post_attn_rows: one block a row; the ring is read, never written.
extern "C" __global__ void gt_post_attn_rows(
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
    __shared__ float scr[GT_NV * LT_W];
    const u32 t = blockIdx.x;
    const unsigned long long o = (unsigned long long)t * h;
    const float* hin = hin_all + o;
    float* out = out_all + (unsigned long long)t * out_stride;
    for (u32 c = threadIdx.x; c < h; c += LT) {
        float v = gt_conv_hist(ring, conv_w, attn, t, c, h, k, pos, conv_scale);
        out[c] = boundary != 0u ? v : __fadd_rn(hin[c], v);
    }
    __syncthreads();
    gt_post_body(hin, s0 + o, s1 + o, s2 + o, s3 + o, s4 + o, s5 + o, mlp_q, msg_all + (unsigned long long)t * msg_stride,
                 norm_w, out, h, n_states, boundary, has_msg, eps, bar_eps, inv_h, bar_scale, X, scr);
}
