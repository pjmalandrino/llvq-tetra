// Speculative sampling's draws on the card (`decode::card`, "draws on the card"; `inkling::headq_cuda`): its own
// NVRTC unit, behind the lever `Levers::sampled_draw`, off by default. Nothing of the served units, nor of the headq
// unit, moves when it is compiled. With it, no row of a rows pass's logits crosses to the host.
//
// The target's p as integer weights: P_y = rint(expf((l_y - m) / T) * 2^34), m the row's largest logit, p(y) = P_y /
// SP exactly, SP = sum of P (an integer below 2^53 for a vocabulary under 2^19, so its order does not matter).
//
// sd_pstats: one block a row of a rows pass, x the token drafted after the row (u32 max: none). out u64 [rows, 4]:
// flag (1: a NaN or +inf logit, or no finite logit), SP, P of x, 0. pout, when not null, receives every P of every row
// (the check arm's replay).
//
// sd_draw: one draw from one row, the residual of a rejection or p's own draw. For every token, in f64 with each
// operation rounded once (the same bits on the host): r_y = P_y / SP - Q_y, Q_y the rejected draft's q (W_y / SQ, the
// head's integer weights recomputed from its projection exactly as hq_draw computes them; 1 on a point draft's token
// and 0 elsewhere; 0 for p's own draw), R_y = rint(r_y * 2^52) when r_y > 0, else 0. The token is the first whose
// running sum of R in token order exceeds floor(u53 * sum R / 2^53), as hq_draw finds its draft. out u64 [6]: token,
// R of the token, sum R, flag (0 drawn; 1 a NaN; 2 SP is not the one given; 3 SQ is not the draft's; 4 no residual
// mass, the caller draws from p with the next value of the stream), P of the token, 0.

typedef unsigned int u32;
typedef unsigned long long u64;

#define SD_TG 1024u
#define SD_SCALE 17179869184.0f
#define SD_RSCALE 4503599627370496.0
#define SD_NONE 0xFFFFFFFFu

__device__ __forceinline__ float sd_cap(float l, float inv_cap, float cap)
{
    return __fmaf_rn(tanhf(__fmaf_rn(l, inv_cap, 0.0f)), cap, 0.0f);
}

__device__ __forceinline__ u64 sd_weight(float c, float m, float temp)
{
    const float w = expf(__fdiv_rn(__fsub_rn(c, m), temp));
    return __float2ull_rn(__fmul_rn(w, SD_SCALE));
}

// The block's largest float (NaN ignored, as fmaxf ignores it); every thread gets it.
__device__ float sd_block_max(float v, float* sh)
{
    for (u32 s = 16u; s > 0u; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
    const u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0u) sh[warp] = v;
    __syncthreads();
    v = sh[0];
    for (u32 w = 1u; w < (blockDim.x >> 5); ++w) v = fmaxf(v, sh[w]);
    return v;
}

// The block's OR of a flag; every thread gets it.
__device__ u32 sd_block_or(u32 v, u32* sh)
{
    v = __any_sync(0xFFFFFFFFu, v != 0u) ? 1u : 0u;
    const u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0u) sh[warp] = v;
    __syncthreads();
    u32 r = 0u;
    for (u32 w = 0u; w < (blockDim.x >> 5); ++w) r |= sh[w];
    return r;
}

// The block's sum of integers (exact, any order); every thread gets it.
__device__ u64 sd_block_sum(u64 v, u64* sh)
{
    __syncthreads();
    sh[threadIdx.x] = v;
    for (u32 s = blockDim.x >> 1; s > 0u; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    }
    __syncthreads();
    const u64 r = sh[0];
    __syncthreads();
    return r;
}

// The largest finite-or-minus-infinity logit of a row, and whether a NaN or +inf is in it; every thread gets both.
__device__ float sd_row_max(const float* row, u32 n, u32* bad_out, float* fsh, u32* ush)
{
    const float pinf = __uint_as_float(0x7F800000u);
    float m = __uint_as_float(0xFF800000u);
    u32 bad = 0u;
    for (u32 i = threadIdx.x; i < n; i += SD_TG) {
        const float v = row[i];
        if (v != v || v == pinf) bad = 1u;
        else m = fmaxf(m, v);
    }
    m = sd_block_max(m, fsh);
    *bad_out = sd_block_or(bad, ush);
    return m;
}

// One block of SD_TG threads a row of x [rows, cols] (f32); xs u32 [rows].
extern "C" __global__ void sd_pstats(const float* __restrict__ x, const u32* __restrict__ xs, u64* __restrict__ out,
                                     u64* __restrict__ pout, u32 cols, float temp)
{
    __shared__ float fsh[32];
    __shared__ u32 ush[32];
    __shared__ u64 ssh[SD_TG];
    const float* row = x + (size_t)blockIdx.x * cols;
    u64* o = out + (size_t)blockIdx.x * 4u;
    const u32 tok = xs[blockIdx.x];
    u32 bad;
    const float m = sd_row_max(row, cols, &bad, fsh, ush);
    if (bad != 0u || m == __uint_as_float(0xFF800000u)) {
        if (threadIdx.x == 0u) {
            o[0] = 1ull;
            o[1] = 0ull;
            o[2] = 0ull;
            o[3] = 0ull;
        }
        return;
    }
    u64 sum = 0ull;
    for (u32 i = threadIdx.x; i < cols; i += SD_TG) {
        const u64 w = sd_weight(row[i], m, temp);
        if (pout != 0) pout[(size_t)blockIdx.x * cols + i] = w;
        sum += w;
    }
    sum = sd_block_sum(sum, ssh);
    if (threadIdx.x == 0u) {
        o[0] = 0ull;
        o[1] = sum;
        o[2] = tok < cols ? sd_weight(row[tok], m, temp) : 0ull;
        o[3] = 0ull;
    }
}

// R_y of the residual: P / SP less q, rounded once an operation, scaled by 2^52 when positive.
__device__ __forceinline__ u64 sd_resid(u64 p, u64 sp, double q)
{
    const double r = __dsub_rn(__ddiv_rn((double)p, (double)sp), q);
    return r > 0.0 ? __double2ull_rn(__dmul_rn(r, SD_RSCALE)) : 0ull;
}

// One block of SD_TG threads. p: the row's logits (n f32). l: the rejected draft's head projection before its softcap
// (n f32), null for a point draft or p's own draw; xq the point draft's token (SD_NONE: none).
extern "C" __global__ void sd_draw(const float* __restrict__ p, const float* __restrict__ l, u64* __restrict__ out, u32 n,
                                   float temp, float inv_cap, float cap, float qtemp, u32 xq, u64 sp, u64 sq, u64 u53)
{
    __shared__ float fsh[32];
    __shared__ u32 ush[32];
    __shared__ u64 part[SD_TG];
    const u32 tid = threadIdx.x;
    u32 bad;
    const float m = sd_row_max(p, n, &bad, fsh, ush);
    float mq = 0.0f;
    u32 badq = 0u;
    if (l != 0) {
        float v = __uint_as_float(0xFF800000u);
        u32 b = 0u;
        for (u32 i = tid; i < n; i += SD_TG) {
            const float c = sd_cap(l[i], inv_cap, cap);
            if (c != c) b = 1u;
            v = fmaxf(v, c);
        }
        mq = sd_block_max(v, fsh);
        badq = sd_block_or(b, ush);
    }
    if (bad != 0u || badq != 0u || m == __uint_as_float(0xFF800000u)) {
        if (tid == 0u) {
            out[0] = 0xFFFFFFFFull;
            out[1] = 0ull;
            out[2] = 0ull;
            out[3] = 1ull;
            out[4] = 0ull;
            out[5] = 0ull;
        }
        return;
    }
    const u32 chunk = (n + SD_TG - 1u) / SD_TG;
    const u32 lo = tid * chunk;
    const u32 hi = min(n, lo + chunk);
    // The two totals again, then R: the totals checked against the ones given before any R is trusted.
    u64 psum = 0ull, qsum = 0ull;
    for (u32 i = lo; i < hi; ++i) {
        psum += sd_weight(p[i], m, temp);
        if (l != 0) qsum += sd_weight(sd_cap(l[i], inv_cap, cap), mq, qtemp);
    }
    psum = sd_block_sum(psum, part);
    qsum = sd_block_sum(qsum, part);
    if (psum != sp || (l != 0 && qsum != sq)) {
        if (tid == 0u) {
            out[0] = 0xFFFFFFFFull;
            out[1] = 0ull;
            out[2] = 0ull;
            out[3] = psum != sp ? 2ull : 3ull;
            out[4] = 0ull;
            out[5] = 0ull;
        }
        return;
    }
    const double dsq = (double)sq;
    u64 sum = 0ull;
    for (u32 i = lo; i < hi; ++i) {
        const double q = l != 0 ? __ddiv_rn((double)sd_weight(sd_cap(l[i], inv_cap, cap), mq, qtemp), dsq) : (i == xq ? 1.0 : 0.0);
        sum += sd_resid(sd_weight(p[i], m, temp), sp, q);
    }
    // Inclusive scan of the chunks' sums (Hillis-Steele): exact integers.
    part[tid] = sum;
    __syncthreads();
    for (u32 off = 1u; off < SD_TG; off <<= 1) {
        const u64 v = tid >= off ? part[tid] + part[tid - off] : part[tid];
        __syncthreads();
        part[tid] = v;
        __syncthreads();
    }
    const u64 total = part[SD_TG - 1u];
    const u64 excl = tid > 0u ? part[tid - 1u] : 0ull;
    __syncthreads();
    if (total == 0ull) {
        if (tid == 0u) {
            out[0] = 0xFFFFFFFFull;
            out[1] = 0ull;
            out[2] = 0ull;
            out[3] = 4ull;
            out[4] = 0ull;
            out[5] = 0ull;
        }
        return;
    }
    const u64 r = __umul64hi(u53 << 11, total);
    if (excl <= r && r < excl + sum) {
        u64 acc = excl;
        for (u32 i = lo; i < hi; ++i) {
            const double q = l != 0 ? __ddiv_rn((double)sd_weight(sd_cap(l[i], inv_cap, cap), mq, qtemp), dsq) : (i == xq ? 1.0 : 0.0);
            const u64 pw = sd_weight(p[i], m, temp);
            const u64 w = sd_resid(pw, sp, q);
            acc += w;
            if (acc > r) {
                out[0] = (u64)i;
                out[1] = w;
                out[4] = pw;
                break;
            }
        }
    }
    if (tid == 0u) {
        out[2] = total;
        out[3] = 0ull;
        out[5] = 0ull;
    }
}
