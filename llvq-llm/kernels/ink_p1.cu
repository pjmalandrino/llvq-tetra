// ink_p1: the glue levers of phase 1 of the Inkling 2 Mini CUDA decode step
// (`proofs/preregistration-inkling-phase1-2026-12-11.md`). Each kernel here
// computes the outputs of a served kernel of `ink_glue.cu` with the same
// operations on the same values in the same order, so every output bit is the
// served bit; only where the work runs, or what else the launch does, moves.
//
//   - `p1_pre`, `p1_post_attn`, `p1_msg`: `glue_pre`, `glue_post_attn` and
//     `glue_msg`, with two switches in `flags`.
//       bit 0 (lever `bar`): the block residual attention as `bar_one_b`,
//         the n sums of squares then the n dots each run as n accumulators
//         in one pass over the channels, and their n trees in one batch:
//         every value still has its own per-thread order and its own
//         `tg_sum` tree, but the block waits 4 times instead of 4n + 2.
//       bit 1 (lever `prefetch`): blocks past the working ones ask L2 for
//         up to four byte ranges (`prefetch.global.L2`) and return. No
//         register written, no value read: no bit depends on them.
//   - `p1_top8` (lever `top8`): `glue_top8` with thread 0's two serial loops
//     over the experts replaced by a warp ballot that lists the selected ids
//     in ascending order; thread 0 then adds and divides the same k values
//     in the same order.
//   - `p1_gate_down_bf`, `p1_gate_apply_bf`, `p1_router_bf` (lever `bf16w`):
//     `glue_gate_down`, `glue_gate_apply` and `glue_router` reading the
//     router and message-gate weights as the BF16 words the file stores,
//     widened in the register. Widening BF16 to f32 is exact, so each
//     product sees the value the f32 copy held.
//
// NVRTC has no filesystem: the host appends this file after `ink_glue.cu`
// (whose helpers it calls) in a unit of its own; the served unit does not
// change.

#ifndef P1_PF_HOOK
#define P1_PF_HOOK(a) asm volatile("prefetch.global.L2 [%0];" ::"l"(a))
#endif

#define P1_SRC (MAX_STATES + 2u)

// Ask L2 for the 128-byte lines of up to four ranges, as block b of nb
// prefetch blocks. A range of zero bytes is skipped.
__device__ __forceinline__ void p1_prefetch(const void* p0, unsigned long long b0, const void* p1, unsigned long long b1,
                                            const void* p2, unsigned long long b2, const void* p3, unsigned long long b3,
                                            u32 b, u32 nb)
{
    const void* p[4] = { p0, p1, p2, p3 };
    const unsigned long long n[4] = { b0, b1, b2, b3 };
    const unsigned long long step = 128ull * (unsigned long long)nb * (unsigned long long)blockDim.x;
#pragma unroll
    for (u32 r = 0; r < 4u; r++) {
        if (n[r] == 0ull) { continue; }
        const unsigned long long a0 = (unsigned long long)p[r] & ~127ull, a1 = (unsigned long long)p[r] + n[r];
        for (unsigned long long a = a0 + 128ull * ((unsigned long long)b * blockDim.x + threadIdx.x); a < a1; a += step) {
            P1_PF_HOOK(a);
        }
    }
}

// bar_one with its sums batched: the same values as bar_one, bit for bit.
__device__ __forceinline__ void bar_one_b(const float* q, const float* const* src, u32 n, u32 h, float inv_h,
                                          float eps, float scale, float* X, float* scr, u32 tid, u32 lane, u32 sg)
{
    float a[P1_SRC];
    float inv[P1_SRC];
    float w[P1_SRC];
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) { a[i] = 0.0f; inv[i] = 0.0f; w[i] = 0.0f; }
    for (u32 c = tid; c < h; c += GLUE_TG) {
#pragma unroll
        for (u32 i = 0; i < P1_SRC; i++) {
            if (i < n) { float v = src[i][c]; a[i] = a[i] + v * v; }
        }
    }
    // n trees of tg_sum, the first level of all, one barrier, the second level of all.
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) {
        if (i < n) { float s = wsum(a[i]); if (lane == 0u) { scr[i * 32u + sg] = s; } }
    }
    __syncthreads();
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) {
        if (i < n) {
            float t = lane < NSG ? scr[i * 32u + lane] : 0.0f;
            t = wsum(t);
            float ms = t * inv_h;
            ms = ms + eps;
            inv[i] = 1.0f / sqrtf(ms);
        }
    }
    __syncthreads();
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) { a[i] = 0.0f; }
    for (u32 c = tid; c < h; c += GLUE_TG) {
        float qc = q[c];
#pragma unroll
        for (u32 i = 0; i < P1_SRC; i++) {
            if (i < n) { float s = src[i][c] * inv[i]; a[i] = a[i] + qc * s; }
        }
    }
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) {
        if (i < n) { float s = wsum(a[i]); if (lane == 0u) { scr[i * 32u + sg] = s; } }
    }
    __syncthreads();
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) {
        if (i < n) {
            float t = lane < NSG ? scr[i * 32u + lane] : 0.0f;
            t = wsum(t);
            w[i] = t * scale;
        }
    }
    __syncthreads();
    float m = w[0];
#pragma unroll
    for (u32 i = 1; i < P1_SRC; i++) { if (i < n) { m = fmaxf(m, w[i]); } }
    float z = 0.0f;
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) { if (i < n) { w[i] = expf(w[i] - m); z = z + w[i]; } }
#pragma unroll
    for (u32 i = 0; i < P1_SRC; i++) { if (i < n) { w[i] = w[i] / z; } }
    for (u32 c = tid; c < h; c += GLUE_TG) {
        float acc = 0.0f;
#pragma unroll
        for (u32 i = 0; i < P1_SRC; i++) {
            if (i < n) { float s = src[i][c] * inv[i]; acc = acc + w[i] * s; }
        }
        X[c] = acc;
    }
    __syncthreads();
}

__device__ __forceinline__ void p1_bar(u32 flags, const float* q, const float* const* src, u32 n, u32 h, float inv_h,
                                       float eps, float scale, float* X, float* scr, u32 tid, u32 lane, u32 sg)
{
    if ((flags & 1u) != 0u) {
        bar_one_b(q, src, n, h, inv_h, eps, scale, X, scr, tid, lane, sg);
    } else {
        bar_one(q, src, n, h, inv_h, eps, scale, X, scr, tid, lane, sg);
    }
}

// `glue_pre`: its buffers, the four prefetch ranges (pointers, then bytes),
// its words, then the switches. `nwork` blocks do the work (the served
// grid); the rest prefetch. The 64-bit byte counts sit among the pointers so
// the host passes every word after them as one 32-bit parameter each.
extern "C" __global__ void p1_pre(
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    const float* norm0, const float* norm1, const float* norm2,
    const float* msg0, const float* msg1, const float* msg2,
    const float* down0, const float* forget0, const float* gain0,
    const float* down1, const float* forget1, const float* gain1,
    const float* down2, const float* forget2, const float* gain2,
    float* out,
    const void* pf0, const void* pf1, const void* pf2, const void* pf3,
    unsigned long long pfb0, unsigned long long pfb1, unsigned long long pfb2, unsigned long long pfb3,
    u32 h, u32 n_states, u32 nq, u32 has_msg, u32 n_norms, u32 rank,
    float eps, float bar_eps, float inv_h, float bar_scale,
    u32 flags, u32 nwork)
{
    if (blockIdx.x >= nwork) {
        p1_prefetch(pf0, pfb0, pf1, pfb1, pf2, pfb2, pf3, pfb3, blockIdx.x - nwork, gridDim.x - nwork);
        return;
    }
    __shared__ float X[MAX_H];
    __shared__ float scr[32u * P1_SRC];
    const u32 j = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    if (nq == 0u) {
        for (u32 c = tid; c < h; c += GLUE_TG) { X[c] = hin[c]; }
        __syncthreads();
    } else {
        const float* src[MAX_STATES + 2];
        const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
        for (u32 i = 0; i < n_states; i++) { src[i] = st[i]; }
        src[n_states] = hin;
        u32 qi = nq == 3u ? j : 0u;
        p1_bar(flags, queries + qi * h, src, n_states + 1u, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);
    }
    if (has_msg != 0u) {
        const float* m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
        float ix = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
        float im = inv_rms(m, h, inv_h, eps, scr, tid, lane, sg);
        for (u32 c = tid; c < h; c += GLUE_TG) { out[j * h + c] = X[c]; }
        if (tid == 0u) {
            out[3u * h + 2u * j] = ix;
            out[3u * h + 2u * j + 1u] = im;
        }
        return;
    }
    u32 ni = n_norms == 3u ? j : 0u;
    const float* w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
    float inv = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
    for (u32 c = tid; c < h; c += GLUE_TG) { float v = X[c] * inv; out[j * h + c] = v * w[c]; }
}

// `glue_msg` with the `bar` switch (bit 0 of `flags`).
extern "C" __global__ void p1_msg(
    const float* partial,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 has_msg, u32 n_norms, u32 rank,
    float eps, float bar_eps, float inv_h, float bar_scale,
    u32 flags)
{
    __shared__ float X[MAX_H];
    __shared__ float scr[32u * P1_SRC];
    const u32 j = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    const float* src[MAX_STATES + 2];
    const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    for (u32 i = 0; i < n_states; i++) { src[i] = st[i]; }
    src[n_states] = partial;
    p1_bar(flags, queries + j * h, src, n_states + 1u, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);
    for (u32 c = tid; c < h; c += GLUE_TG) { out[j * h + c] = X[c]; }
}

// `glue_post_attn` laid out as `p1_pre`. Block 0 does the work; the rest prefetch.
extern "C" __global__ void p1_post_attn(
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
    const void* pf0, const void* pf1, const void* pf2, const void* pf3,
    unsigned long long pfb0, unsigned long long pfb1, unsigned long long pfb2, unsigned long long pfb3,
    u32 h, u32 n_states, u32 boundary, u32 has_msg, u32 rank, u32 experts, u32 k, u32 pos,
    float eps, float bar_eps, float inv_h, float bar_scale, float conv_scale,
    u32 flags)
{
    if (blockIdx.x >= 1u) {
        p1_prefetch(pf0, pfb0, pf1, pfb1, pf2, pfb2, pf3, pfb3, blockIdx.x - 1u, gridDim.x - 1u);
        return;
    }
    __shared__ float X[MAX_H];
    __shared__ float scr[32u * P1_SRC];
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    for (u32 c = tid; c < h; c += GLUE_TG) {
        float v = conv_ring(ring, conv_w, attn[c], c, h, k, pos, conv_scale);
        out[c] = boundary != 0u ? v : __fadd_rn(hin[c], v);
    }
    __syncthreads();
    const float* src[MAX_STATES + 2];
    const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    u32 n = 0;
    for (u32 i = 0; i < n_states; i++) { src[n++] = st[i]; }
    if (boundary != 0u) { src[n++] = hin; }
    src[n++] = out;
    p1_bar(flags, mlp_q, src, n, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);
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

// `glue_top8`, the selection listed by a warp ballot. Same output layout.
extern "C" __global__ void p1_top8(
    const float* scores,
    const float* bias,
    float* out,
    u32 e, u32 k, float scale)
{
    __shared__ float SEL[MAX_EXPERTS];
    __shared__ int KEY[MAX_EXPERTS];
    __shared__ u32 RANK[MAX_EXPERTS];
    __shared__ u32 IDX[MAX_EXPERTS];
    __shared__ float LN[2];
    const u32 tid = threadIdx.x;
    for (u32 i = tid; i < e; i += GLUE_TG) {
        float v = __fadd_rn(scores[i], bias[i]);
        SEL[i] = v;
        KEY[i] = total_key(v);
        out[i] = v;
    }
    __syncthreads();
    for (u32 i = tid; i < e; i += GLUE_TG) {
        int ki = KEY[i];
        u32 r = 0;
        for (u32 j = 0; j < e; j++) {
            int kj = KEY[j];
            r += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;
        }
        RANK[i] = r;
    }
    __syncthreads();
    if (tid < 32u) {
        // The ids of rank below k, ascending, at IDX[0..k): the order of the served loop.
        u32 cnt = 0;
        for (u32 base = 0; base < e; base += 32u) {
            u32 i = base + tid;
            u32 r = i < e ? RANK[i] : 0xffffffffu;
            u32 mask = __ballot_sync(0xffffffffu, r < k ? 1 : 0);
            if (r < k) { IDX[cnt + __popc(mask & ((1u << tid) - 1u))] = i; }
            if (r == k - 1u) { LN[0] = SEL[i]; }
            if (r == k) { LN[1] = SEL[i]; }
            cnt += __popc(mask);
        }
        __syncwarp();
        if (tid == 0u) {
            float sum = -0.0f;
            for (u32 n = 0; n < k; n++) { sum = __fadd_rn(sum, scores[IDX[n]]); }
            sum = __fadd_rn(sum, 1e-20f);
            for (u32 n = 0; n < k; n++) {
                u32 i = IDX[n];
                float w = __fdiv_rn(scores[i], sum);
                out[e + n] = __fmul_rn(w, scale);
                out[e + k + 1u + n] = (float)i;
            }
            out[e + k] = LN[0] - LN[1];
        }
    }
}

// The exact widening of a BF16 word.
__device__ __forceinline__ float p1_bf(unsigned short v) { return __uint_as_float((u32)v << 16); }

// `glue_gate_down` on BF16 `down` weights.
extern "C" __global__ void p1_gate_down_bf(
    const float* xa,
    const float* msg0, const float* msg1, const float* msg2,
    const unsigned short* down0, const unsigned short* down1, const unsigned short* down2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per)
{
    const u32 s = blockIdx.x;
    const u32 lane = threadIdx.x;
    const u32 j = s / rank;
    const u32 r = s % rank;
    const float* X = xa + j * h;
    const float* m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    const unsigned short* dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
    const float ix = xa[n * h + 2u * j];
    const float im = xa[n * h + 2u * j + 1u];
    const unsigned short* row = dw + r * 2u * h;
    float acc = 0.0f;
    for (u32 c = lane; c < h; c += 32u) { float v = X[c] * ix; acc = acc + p1_bf(row[c]) * v; }
    for (u32 c = lane; c < h; c += 32u) { float v = m[c] * im; acc = acc + p1_bf(row[h + c]) * v; }
    acc = wsum(acc);
    if (lane == 0u) { out[s] = acc; }
}

// `glue_gate_apply` on BF16 `forget` and `gain` weights.
extern "C" __global__ void p1_gate_apply_bf(
    const float* xa,
    const float* g,
    const float* msg0, const float* msg1, const float* msg2,
    const unsigned short* forget0, const unsigned short* forget1, const unsigned short* forget2,
    const unsigned short* gain0, const unsigned short* gain1, const unsigned short* gain2,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per)
{
    const u32 s = blockIdx.x;
    const u32 lane = threadIdx.x;
    const u32 groups = (h + per - 1u) / per;
    const u32 j = s / groups;
    const u32 c0 = (s % groups) * per;
    const u32 c1 = c0 + per < h ? c0 + per : h;
    const float* m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    const unsigned short* fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
    const unsigned short* gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
    const float* G = g + j * rank;
    for (u32 c = c0; c < c1; c++) {
        float af = 0.0f;
        float ag = 0.0f;
        for (u32 r = lane; r < rank; r += 32u) {
            af = af + p1_bf(fw[c * rank + r]) * G[r];
            ag = ag + p1_bf(gw[c * rank + r]) * G[r];
        }
        af = wsum(af);
        ag = wsum(ag);
        if (lane == 0u) {
            float f = tanhf(af);
            float gg = tanhf(ag);
            float keep = 1.0f - f;
            float p = keep * xa[j * h + c];
            float q = gg * m[c];
            out[j * h + c] = p + q;
        }
    }
}

// `glue_router` on BF16 router weights.
extern "C" __global__ void p1_router_bf(
    const float* xn,
    const unsigned short* router_w,
    float* out,
    u32 h, u32 experts)
{
    const u32 e = blockIdx.x;
    const u32 lane = threadIdx.x;
    const unsigned short* row = router_w + e * h;
    float acc = 0.0f;
    for (u32 c = lane; c < h; c += 32u) { acc = acc + p1_bf(row[c]) * xn[c]; }
    acc = wsum(acc);
    if (lane == 0u) {
        float z = expf(-acc) + 1.0f;
        out[e] = 1.0f / z;
    }
}
