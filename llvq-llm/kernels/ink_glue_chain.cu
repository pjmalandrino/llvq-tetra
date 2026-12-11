// ink_glue_chain: stage 1 of `docs/plan-inkling-4e.md`, the glue of a decoded
// Inkling 2 Mini row in fewer launches, with the arithmetic of `ink_glue.cu`.
//
// NVRTC has no filesystem: the host compiles this file after `ink_glue.cu` in
// one unit, so the helpers (`wsum`, `tg_sum`, `inv_rms`, `bar_one`,
// `total_key`) are the same text the kernels of that file inline. The served
// fused glue compiles `ink_glue.cu` alone: this file changes none of its bits.
//
// Three kernels, each doing in one launch what two or three launches of
// `ink_glue.cu` do:
//   - `glue_pre_msg`: `glue_msg` and stage A of `glue_pre` (`has_msg == 2`).
//     Every block's work there reads only what the block computes itself, so
//     the merge needs no wait between blocks.
//   - `glue_gate_tail`: `glue_gate_apply`, then `glue_gate_norm` in the last
//     block to finish.
//   - `glue_route`: `glue_router`, then `glue_top8` and `glue_sel` in the last
//     block to finish.
// A tail waits on every block of its own launch through a ticket (one atomic
// add a block after a fence), never on a block that has not started, so no
// launch here needs its blocks resident at once: none is cooperative.
//
// Exactness: bit for bit with the launches they replace. Each output value is
// computed by the same expression, over the same operands, with the same lanes
// of a warp or threads of a block in the same order:
//   - a channel of the gate and an expert's score are one warp's sum over the
//     same lanes whatever the block holding the warp, so the warps are packed
//     NSG to a block where a norm follows (it needs GLUE_TG threads) and one to
//     a block where the top 8 follows (its ranks and serial sums do not depend
//     on the number of threads);
//   - a value one launch wrote to the device and the next read back is staged
//     in shared memory here (`__ldcg`, past the L1 of this SM): the same value.
// `tests/inkling_glue_chain.rs` runs this file and `ink_glue.cu` as host C++,
// every block on the host, and requires the same bits from both, with and
// without contracted multiply-adds; its mutants show the comparison reads them.
// What the host cannot show: NVRTC's own contraction choices (the same source
// expressions in both files, not proven the same instructions), and the fence
// and ticket on a card. Both are owed to the card run of the stage's prereg.

// The ticket of a launch whose last block runs a tail over what every block
// wrote: each block fences its writes and takes one; the block that takes the
// last fences again and returns true, and resets the ticket for the next
// launch on the stream. `flag` is a word of the kernel's shared memory.
__device__ __forceinline__ bool glue_last_block(u32* ticket, u32* flag)
{
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const u32 t = atomicAdd(ticket, 1u);
        *flag = t == gridDim.x - 1u ? 1u : 0u;
    }
    __syncthreads();
    const bool last = *flag != 0u;
    if (last) { __threadfence(); }
    return last;
}

// glue_msg, then stage A of glue_pre, for a loop visit with messages. Block
// j < 3 computes message j as glue_msg's block j does, then stage A of
// glue_pre's block j with that message held in shared memory, where glue_pre
// reads it back from the device; block 3 computes the MLP message only.
// out: stage A [3h + 6] (glue_pre's output), then the messages [4h]
// (glue_msg's, query, key, value, MLP).
extern "C" __global__ void glue_pre_msg(
    const float* hin,
    const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, const float* s5,
    const float* queries,
    const float* partial,
    const float* p0, const float* p1, const float* p2, const float* p3, const float* p4, const float* p5,
    const float* mqueries,
    float* out,
    u32 h, u32 n_states, u32 nq, u32 n_prev, float eps, float bar_eps, float inv_h, float bar_scale)
{
    __shared__ float X[MAX_H];
    __shared__ float M[MAX_H];
    __shared__ float scr[32];
    const u32 j = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    {
        const float* src[MAX_STATES + 2];
        const float* st[MAX_STATES] = { p0, p1, p2, p3, p4, p5 };
        for (u32 i = 0; i < n_prev; i++) { src[i] = st[i]; }
        src[n_prev] = partial;
        bar_one(mqueries + j * h, src, n_prev + 1u, h, inv_h, bar_eps, bar_scale, M, scr, tid, lane, sg);
    }
    float* msgs = out + 3u * h + 6u;
    for (u32 c = tid; c < h; c += GLUE_TG) { msgs[j * h + c] = M[c]; }
    if (j == 3u) { return; }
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
    float im = inv_rms(M, h, inv_h, eps, scr, tid, lane, sg);
    for (u32 c = tid; c < h; c += GLUE_TG) { out[j * h + c] = X[c]; }
    if (tid == 0u) {
        out[3u * h + 2u * j] = ix;
        out[3u * h + 2u * j + 1u] = im;
    }
}

// glue_gate_apply over every warp of the launch, NSG warps a block, then
// glue_gate_norm's blocks 0..n-1 in turn in the last block to finish. A warp
// takes `per` channels as glue_gate_apply's block does; the grid owes
// n * ceil(h / per) warps. out: the normed rows [n, h] (glue_gate_norm's
// output), then the gated rows before their norm [n, h] (glue_gate_apply's).
extern "C" __global__ void glue_gate_tail(
    const float* xa,
    const float* g,
    const float* msg0, const float* msg1, const float* msg2,
    const float* forget0, const float* forget1, const float* forget2,
    const float* gain0, const float* gain1, const float* gain2,
    const float* norm0, const float* norm1, const float* norm2,
    u32* ticket,
    float* out,
    u32 h, u32 rank, u32 n, u32 n_norms, float eps, float inv_h, u32 per)
{
    __shared__ float X[MAX_H];
    __shared__ float scr[32];
    __shared__ u32 flag;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 sg = tid >> 5;
    const u32 groups = (h + per - 1u) / per;
    const u32 s = blockIdx.x * NSG + sg;
    float* xg = out + n * h;
    if (s < n * groups) {
        const u32 j = s / groups;
        const u32 c0 = (s % groups) * per;
        const u32 c1 = c0 + per < h ? c0 + per : h;
        const float* m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
        const float* fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
        const float* gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
        const float* G = g + j * rank;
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
                float p = keep * xa[j * h + c];
                float q = gg * m[c];
                xg[j * h + c] = p + q;
            }
        }
    }
    if (!glue_last_block(ticket, &flag)) { return; }
    for (u32 j = 0; j < n; j++) {
        for (u32 c = tid; c < h; c += GLUE_TG) { X[c] = __ldcg(xg + j * h + c); }
        __syncthreads();
        u32 ni = n_norms == 3u ? j : 0u;
        const float* w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
        float inv = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
        for (u32 c = tid; c < h; c += GLUE_TG) { float v = X[c] * inv; out[j * h + c] = v * w[c]; }
        __syncthreads();
    }
    if (tid == 0u) { *ticket = 0u; }
}

// glue_router over every warp of the launch, then glue_top8 and glue_sel in
// the last block to finish, on the scores staged in shared memory. Launched
// one warp a block, e blocks. out, as 32-bit words: the routing as glue_sel
// writes it [2k] (the ids ascending, then their weights' bits), the scores'
// bits [e] (glue_router's output), then the bits of glue_top8's output
// [e + 2k + 1].
extern "C" __global__ void glue_route(
    const float* xn,
    const float* router_w,
    const float* bias,
    u32* ticket,
    u32* out,
    u32 h, u32 e, u32 k, float scale)
{
    __shared__ float SC[MAX_EXPERTS];
    __shared__ float SEL[MAX_EXPERTS];
    __shared__ int KEY[MAX_EXPERTS];
    __shared__ u32 RANK[MAX_EXPERTS];
    __shared__ u32 flag;
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 nt = blockDim.x;
    const u32 ex = blockIdx.x * (nt >> 5) + (tid >> 5);
    float* scores = (float*)(out + 2u * k);
    float* top = scores + e;
    if (ex < e) {
        const float* row = router_w + ex * h;
        float acc = 0.0f;
        for (u32 c = lane; c < h; c += 32u) { acc = acc + row[c] * xn[c]; }
        acc = wsum(acc);
        if (lane == 0u) {
            float z = expf(-acc) + 1.0f;
            scores[ex] = 1.0f / z;
        }
    }
    if (!glue_last_block(ticket, &flag)) { return; }
    for (u32 i = tid; i < e; i += nt) { SC[i] = __ldcg(scores + i); }
    __syncthreads();
    for (u32 i = tid; i < e; i += nt) {
        float v = __fadd_rn(SC[i], bias[i]);
        SEL[i] = v;
        KEY[i] = total_key(v);
        top[i] = v;
    }
    __syncthreads();
    for (u32 i = tid; i < e; i += nt) {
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
            if (r < k) { sum = __fadd_rn(sum, SC[i]); }
            if (r == k - 1u) { last = SEL[i]; }
            if (r == k) { next = SEL[i]; }
        }
        sum = __fadd_rn(sum, 1e-20f);
        u32 n = 0;
        for (u32 i = 0; i < e; i++) {
            if (RANK[i] < k) {
                float w = __fdiv_rn(SC[i], sum);
                float wv = __fmul_rn(w, scale);
                top[e + n] = wv;
                top[e + k + 1u + n] = (float)i;
                // glue_sel's words: (u32)(float)i is i below 2^24, and the weight's bits are wv's
                out[n] = i;
                out[k + n] = __float_as_uint(wv);
                n++;
            }
        }
        top[e + k] = last - next;
        *ticket = 0u;
    }
}
