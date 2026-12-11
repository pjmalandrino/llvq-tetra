// ink_visit: stage A of `docs/mesures/inkling-visite-etude-2026-12-11.txt`
// (section 3), the glue folds of one decoded row of an Inkling 2 Mini layer
// visit on CUDA. Each kernel here does the work of two or three launches of
// `ink_glue.cu` and `ink_attn.cu`, with the same operations on the same values
// in the same order, so every output bit is the bit of the launches it
// replaces:
//
//   - `iv_msg_pre_a` (fold A6): `glue_msg` and the stage A of `glue_pre` for
//     a visit with messages, one launch, the role by block index. A message
//     block also writes 1 / rms(its message), with the tree `glue_pre` runs on
//     the message it reads, so the pre blocks no longer wait for it.
//   - `iv_gates` (fold A7): `glue_gate_down`, `glue_gate_apply` and
//     `glue_gate_norm` in one launch. Blocks of GLUE_TG threads, a gate's
//     blocks consecutive; each block recomputes its gate's projection (warp r
//     takes rows r, r + NSG, ..., each the body of one `glue_gate_down` warp),
//     then its warps take the channel groups of `glue_gate_apply` in the same
//     order, and the last block of a gate to finish runs `glue_gate_norm` on
//     the gated rows (a ticket).
//   - `iv_router_top8` (folds A8 and A1): `glue_router`, then `glue_top8` and
//     `glue_sel` behind a ticket in the last of the router's blocks. The top
//     eight run on that block's 32 threads: each expert's key and rank are
//     what any thread computes for it, and thread 0's sums are serial in any
//     block size.
//   - `iv_out_post_attn` (fold A9): `ad_out` with blocks of GLUE_TG threads,
//     one warp a row of `wo` as before, then `glue_post_attn` behind a ticket
//     in the last block.
//
// The ticket is the pattern of `llvq-cuda/kernels/attn_dec.cu:411`: every
// block fences its writes, thread 0 takes a number on a counter that is zero
// at rest, and the block that takes the last one resets it and runs the tail,
// reading what other blocks wrote through `__ldcg`.
//
// NVRTC has no filesystem: the host appends this file after `ink_glue.cu`
// (whose helpers it calls, GLUE_TG = 1024), in a unit of its own; the unit of
// the served glue does not change. Shared arrays go through IV_SHARED so the
// host replay (`llvq-cuda/tests/host_ink_visit.cpp`) can give each block its
// own.

#ifndef IV_SHARED
#define IV_SMEM_BEGIN
#define IV_SHARED(type, name, n) __shared__ type name[n]
// The host replay counts the tails a launch runs; nothing on the card.
#define IV_TAIL_HOOK
#endif

#define IV_MAX_RANK 256u

// True in the block that takes the last ticket of `total`, which resets the
// counter. Every thread of every block calls it.
__device__ __forceinline__ bool iv_ticket(u32* counter, u32 total, u32* flag)
{
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        u32 t = atomicAdd(counter, 1u);
        flag[0] = t == total - 1u ? 1u : 0u;
    }
    __syncthreads();
    if (flag[0] == 0u) { return false; }
    __threadfence();
    if (threadIdx.x == 0u) { counter[0] = 0u; }
    IV_TAIL_HOOK
    return true;
}

// inv_rms of `ink_glue.cu`, the vector read through L2: rows another block wrote.
__device__ __forceinline__ float iv_inv_rms_cg(const float* x, u32 n, float inv_n, float eps, float* scr, u32 tid,
                                               u32 lane, u32 sg)
{
    float acc = 0.0f;
    for (u32 c = tid; c < n; c += GLUE_TG) { float v = __ldcg(x + c); acc = acc + v * v; }
    float ss = tg_sum(acc, scr, lane, sg);
    float ms = ss * inv_n;
    ms = ms + eps;
    return 1.0f / sqrtf(ms);
}

// Blocks [0, nm): message j, the body of `glue_msg` over the previous pass's
// states and `partial`; block j < nout also writes 1 / rms(message j) where
// stage A of `glue_pre` puts it. Blocks [nm, nm + nout): stage A of
// `glue_pre`, X and 1 / rms(X). out: the messages [nm, h], then stage A's
// [nout * h + 2 * nout].
extern "C" __global__ void iv_msg_pre_a(
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    const float* partial,
    const float* p0, const float* p1, const float* p2, const float* p3, const float* p4, const float* p5,
    const float* mqueries,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 nout, u32 nm, u32 n_pstates,
    float eps, float bar_eps, float inv_h, float bar_scale)
{
    IV_SMEM_BEGIN
    IV_SHARED(float, X, MAX_H);
    IV_SHARED(float, scr, 32);
    const u32 b = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    float* outa = out + nm * h;
    if (b < nm) {
        const u32 j = b;
        const float* src[MAX_STATES + 2];
        const float* st[MAX_STATES] = { p0, p1, p2, p3, p4, p5 };
        for (u32 i = 0; i < n_pstates; i++) { src[i] = st[i]; }
        src[n_pstates] = partial;
        bar_one(mqueries + j * h, src, n_pstates + 1u, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);
        for (u32 c = tid; c < h; c += GLUE_TG) { out[j * h + c] = X[c]; }
        if (j < nout) {
            float im = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
            if (tid == 0u) { outa[nout * h + 2u * j + 1u] = im; }
        }
        return;
    }
    const u32 j = b - nm;
    if (nq == 0u) {
        for (u32 c = tid; c < h; c += GLUE_TG) { X[c] = hin[c]; }
        __syncthreads();
    } else {
        const float* src[MAX_STATES + 2];
        const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
        for (u32 i = 0; i < n_states; i++) { src[i] = st[i]; }
        src[n_states] = hin;
        u32 qi = nq == 3u ? j : 0u;
        bar_one(queries + qi * h, src, n_states + 1u, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);
    }
    float ix = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
    for (u32 c = tid; c < h; c += GLUE_TG) { outa[j * h + c] = X[c]; }
    if (tid == 0u) { outa[nout * h + 2u * j] = ix; }
}

// n message gates and the weighted norm after each: xa as stage A wrote it
// (rows [n, h], then (1 / rms(row), 1 / rms(message)) a gate). `bpg` blocks a
// gate, at least ceil(ceil(h / per) / NSG). out: the normed rows [n, h], then
// the gated rows before their norm [n, h]. `ticket`: n counters, zero at rest.
extern "C" __global__ void iv_gates(
    const float* xa,
    const float* msg0, const float* msg1, const float* msg2,
    const float* down0, const float* down1, const float* down2,
    const float* forget0, const float* forget1, const float* forget2,
    const float* gain0, const float* gain1, const float* gain2,
    const float* norm0, const float* norm1, const float* norm2,
    float* out,
    u32* ticket,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per, u32 bpg)
{
    IV_SMEM_BEGIN
    IV_SHARED(float, G, IV_MAX_RANK);
    IV_SHARED(float, scr, 32);
    IV_SHARED(u32, flag, 1);
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    const u32 j = blockIdx.x / bpg;
    const u32 lb = blockIdx.x % bpg;
    const float* X = xa + j * h;
    const float* m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    const float ix = xa[n * h + 2u * j];
    const float im = xa[n * h + 2u * j + 1u];
    // gate-down: row r of gate j, the body of one `glue_gate_down` warp
    const float* dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
    for (u32 r = sg; r < rank; r += NSG) {
        const float* row = dw + r * 2u * h;
        float acc = 0.0f;
        for (u32 c = lane; c < h; c += 32u) { float v = X[c] * ix; acc = acc + row[c] * v; }
        for (u32 c = lane; c < h; c += 32u) { float v = m[c] * im; acc = acc + row[h + c] * v; }
        acc = wsum(acc);
        if (lane == 0u) { G[r] = acc; }
    }
    __syncthreads();
    // gate-apply: channel group s of gate j, the body of one `glue_gate_apply` warp
    float* gated = out + n * h;
    const u32 groups = (h + per - 1u) / per;
    const u32 s = lb * NSG + sg;
    if (s < groups) {
        const u32 c0 = s * per;
        const u32 c1 = c0 + per < h ? c0 + per : h;
        const float* fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
        const float* gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
        for (u32 c = c0; c < c1; c++) {
            float af = 0.0f;
            float ag = 0.0f;
            for (u32 r = lane; r < rank; r += 32u) {
                af = af + fw[c * rank + r] * G[r];
                ag = ag + gw[c * rank + r] * G[r];
            }
            af = wsum(af);
            ag = wsum(ag);
            if (lane == 0u) {
                float f = tanhf(af);
                float gg = tanhf(ag);
                float keep = 1.0f - f;
                float p = keep * X[c];
                float q = gg * m[c];
                gated[j * h + c] = p + q;
            }
        }
    }
    if (!iv_ticket(ticket + j, bpg, flag)) { return; }
    // gate-norm of gate j, the body of `glue_gate_norm`
    const float* Y = gated + j * h;
    u32 ni = n_norms == 3u ? j : 0u;
    const float* w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
    float inv = iv_inv_rms_cg(Y, h, inv_h, eps, scr, tid, lane, sg);
    for (u32 c = tid; c < h; c += GLUE_TG) { float v = __ldcg(Y + c) * inv; out[j * h + c] = v * w[c]; }
}

// The router's scores, one warp an expert (`glue_router`), then in the last
// block the top k (`glue_top8`, on 32 threads) and the routing the MoE kernels
// read (`glue_sel`). Launched with `experts` blocks of 32 threads.
// out, u32: sel [2k] (ids ascending, then the bits of their weights), the
// scores' bits [E], then `glue_top8`'s output as bits [E + 2k + 1].
extern "C" __global__ void iv_router_top8(
    const float* xn,
    const float* router_w,
    const float* bias,
    u32* out,
    u32* ticket,
    u32 h, u32 experts, u32 k, float scale)
{
    IV_SMEM_BEGIN
    IV_SHARED(float, SEL, MAX_EXPERTS);
    IV_SHARED(int, KEY, MAX_EXPERTS);
    IV_SHARED(u32, RANK, MAX_EXPERTS);
    IV_SHARED(u32, flag, 1);
    const u32 e = experts;
    u32* sel = out;
    u32* scores = out + 2u * k;
    u32* top = scores + e;
    {
        const u32 ex = blockIdx.x;
        const u32 lane = threadIdx.x;
        const float* row = router_w + ex * h;
        float acc = 0.0f;
        for (u32 c = lane; c < h; c += 32u) { acc = acc + row[c] * xn[c]; }
        acc = wsum(acc);
        if (lane == 0u) {
            float z = expf(-acc) + 1.0f;
            scores[ex] = __float_as_uint(1.0f / z);
        }
    }
    if (!iv_ticket(ticket, e, flag)) { return; }
    const u32 tid = threadIdx.x;
    for (u32 i = tid; i < e; i += 32u) {
        float v = __fadd_rn(__uint_as_float(__ldcg(scores + i)), bias[i]);
        SEL[i] = v;
        KEY[i] = total_key(v);
        top[i] = __float_as_uint(v);
    }
    __syncthreads();
    for (u32 i = tid; i < e; i += 32u) {
        int ki = KEY[i];
        u32 r = 0;
        for (u32 j = 0; j < e; j++) {
            int kj = KEY[j];
            r += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;
        }
        RANK[i] = r;
    }
    __syncthreads();
    if (tid == 0u) {
        float sum = -0.0f;
        float last = 0.0f;
        float next = 0.0f;
        for (u32 i = 0; i < e; i++) {
            u32 r = RANK[i];
            if (r < k) { sum = __fadd_rn(sum, __uint_as_float(__ldcg(scores + i))); }
            if (r == k - 1u) { last = SEL[i]; }
            if (r == k) { next = SEL[i]; }
        }
        sum = __fadd_rn(sum, 1e-20f);
        u32 n = 0;
        for (u32 i = 0; i < e; i++) {
            if (RANK[i] < k) {
                float w = __fdiv_rn(__uint_as_float(__ldcg(scores + i)), sum);
                float ws = __fmul_rn(w, scale);
                float id = (float)i;
                top[e + n] = __float_as_uint(ws);
                top[e + k + 1u + n] = __float_as_uint(id);
                sel[n] = (u32)id;
                sel[k + n] = __float_as_uint(ws);
                n++;
            }
        }
        top[e + k] = __float_as_uint(last - next);
    }
}

// `ink_attn.cu`'s BF16 helpers and `dot8`, the same text under names of this unit.
__device__ __forceinline__ float iv_bf_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float iv_bf_hi(u32 w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float iv_dot8(uint4 w, const float* x, float acc)
{
    acc = acc + iv_bf_lo(w.x) * x[0];
    acc = acc + iv_bf_hi(w.x) * x[1];
    acc = acc + iv_bf_lo(w.y) * x[2];
    acc = acc + iv_bf_hi(w.y) * x[3];
    acc = acc + iv_bf_lo(w.z) * x[4];
    acc = acc + iv_bf_hi(w.z) * x[5];
    acc = acc + iv_bf_lo(w.w) * x[6];
    acc = acc + iv_bf_hi(w.w) * x[7];
    return acc;
}

// `ad_out` (out[r] = (av * gate) . wo[r], one warp a row, NSG rows a block),
// then in the last block `glue_post_attn` on that output. out: the attention
// output [rows], then `glue_post_attn`'s output ([2h], or [2h + 2] with a
// message). `rows` is h. `ticket`: one counter, zero at rest.
extern "C" __global__ void iv_out_post_attn(
    const float* av,
    const float* gate,
    const u32* wo,
    float* ring,
    const float* conv_w,
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* mlp_q,
    const float* msg,
    const float* norm_w,
    float* out,
    u32* ticket,
    u32 din, u32 rows, u32 h, u32 n_states, u32 boundary, u32 has_msg, u32 k, u32 pos,
    float eps, float bar_eps, float inv_h, float bar_scale, float conv_scale)
{
    IV_SMEM_BEGIN
    IV_SHARED(float, X, MAX_H);
    IV_SHARED(float, scr, 32);
    IV_SHARED(u32, flag, 1);
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    float* attn = out;
    {
        const u32 r = blockIdx.x * NSG + sg;
        if (r < rows) {
            const u32 n8 = din / 8u;
            const uint4* wr = reinterpret_cast<const uint4*>(wo + (unsigned long long)r * n8 * 4u);
            float acc = 0.0f;
            for (u32 i = lane; i < n8; i += 32u) {
                float x[8];
                for (u32 t = 0; t < 8u; t++) { x[t] = av[8u * i + t] * gate[8u * i + t]; }
                acc = iv_dot8(wr[i], x, acc);
            }
            acc = wsum(acc);
            if (lane == 0u) { attn[r] = acc; }
        }
    }
    if (!iv_ticket(ticket, gridDim.x, flag)) { return; }
    // `glue_post_attn`, its input read through L2
    float* po = out + rows;
    for (u32 c = tid; c < h; c += GLUE_TG) {
        float v = conv_ring(ring, conv_w, __ldcg(attn + c), c, h, k, pos, conv_scale);
        po[c] = boundary != 0u ? v : __fadd_rn(hin[c], v);
    }
    __syncthreads();
    const float* src[MAX_STATES + 2];
    const float* st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    u32 n = 0;
    for (u32 i = 0; i < n_states; i++) { src[n++] = st[i]; }
    if (boundary != 0u) { src[n++] = hin; }
    src[n++] = po;
    bar_one(mlp_q, src, n, h, inv_h, bar_eps, bar_scale, X, scr, tid, lane, sg);
    if (has_msg != 0u) {
        float ix = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
        float im = inv_rms(msg, h, inv_h, eps, scr, tid, lane, sg);
        for (u32 c = tid; c < h; c += GLUE_TG) { po[h + c] = X[c]; }
        if (tid == 0u) {
            po[2u * h] = ix;
            po[2u * h + 1u] = im;
        }
        return;
    }
    float inv = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
    for (u32 c = tid; c < h; c += GLUE_TG) {
        float v = X[c] * inv;
        po[h + c] = v * norm_w[c];
    }
}
