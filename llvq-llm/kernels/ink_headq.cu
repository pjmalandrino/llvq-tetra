// Speculative sampling on the card (`decode::card`, `inkling::headq_cuda`): its own NVRTC unit, behind the levers
// `Levers::sampled_head_q` and `Levers::sampled_row_p`, both off by default. Nothing of the served units moves when
// it is compiled.
//
// hq_draw: the head's q as integer weights and one draw from it. c = cap tanh(l / cap) as dr_pick computes it, m the
// largest c, W_y = rint(expf((c_y - m) / T) * 2^34) (`decode::card::fixed_weight`), the total and the largest W, and
// the first token whose running sum of W in token order exceeds R = floor(u53 * total / 2^53)
// (`decode::card::fixed_target`). The row is cut in HQ_TG contiguous chunks; the chunks' sums are scanned, and the
// thread whose range holds R scans its chunk (`decode::card::fixed_draw`, the host replay). Every sum is an integer
// below 2^53, so the order of the additions does not matter. out u64 [5]: token, W of the token, total, largest W,
// flag (1: a NaN in the row). wout, when not null, receives every W: the residual of a rejection reads it.
//
// hq_rowstats: one block a row of a rows pass's logits, x the token drafted after the row. v_y = expf((l_y - m) / T),
// then the sums `decode::card::RowStats` names (`decode::card::row_stats_twin`, the host replay), in f64, each a
// deterministic reduction. out f64 [rows, 11].

typedef unsigned int u32;
typedef unsigned long long u64;

#define HQ_TG 1024u
#define HQ_STATS 11u
#define HQ_SCALE 17179869184.0f

__device__ __forceinline__ float hq_cap(float l, float inv_cap, float cap)
{
    return __fmaf_rn(tanhf(__fmaf_rn(l, inv_cap, 0.0f)), cap, 0.0f);
}

__device__ __forceinline__ u64 hq_weight(float c, float m, float temp)
{
    const float w = expf(__fdiv_rn(__fsub_rn(c, m), temp));
    return __float2ull_rn(__fmul_rn(w, HQ_SCALE));
}

// The block's largest float (NaN ignored, as fmaxf ignores it); every thread gets it.
__device__ float hq_block_max(float v, float* sh)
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
__device__ u32 hq_block_or(u32 v, u32* sh)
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

// The block's sum of doubles in a fixed order (a tree over the threads); every thread gets it.
__device__ double hq_block_sum(double v, double* sh)
{
    __syncthreads();
    sh[threadIdx.x] = v;
    for (u32 s = blockDim.x >> 1; s > 0u; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) sh[threadIdx.x] = __dadd_rn(sh[threadIdx.x], sh[threadIdx.x + s]);
    }
    __syncthreads();
    return sh[0];
}

// One block of HQ_TG threads. l: the head's projection, n tokens read (padding past n not read).
extern "C" __global__ void hq_draw(const float* __restrict__ l, u64* __restrict__ out, u64* __restrict__ wout, u32 n,
                                   float inv_cap, float cap, float temp, u64 u53)
{
    __shared__ float fsh[32];
    __shared__ u32 ush[32];
    __shared__ u64 part[HQ_TG];
    const u32 tid = threadIdx.x;
    float m = __uint_as_float(0xFF800000u);
    u32 bad = 0u;
    for (u32 i = tid; i < n; i += HQ_TG) {
        const float c = hq_cap(l[i], inv_cap, cap);
        if (c != c) bad = 1u;
        m = fmaxf(m, c);
    }
    m = hq_block_max(m, fsh);
    bad = hq_block_or(bad, ush);
    if (bad != 0u) {
        if (tid == 0u) {
            out[0] = 0xFFFFFFFFull;
            out[1] = 0ull;
            out[2] = 0ull;
            out[3] = 0ull;
            out[4] = 1ull;
        }
        return;
    }
    const u32 chunk = (n + HQ_TG - 1u) / HQ_TG;
    const u32 lo = tid * chunk;
    const u32 hi = min(n, lo + chunk);
    u64 sum = 0ull, wmax = 0ull;
    for (u32 i = lo; i < hi; ++i) {
        const u64 w = hq_weight(hq_cap(l[i], inv_cap, cap), m, temp);
        if (wout != 0) wout[i] = w;
        sum += w;
        wmax = w > wmax ? w : wmax;
    }
    // Inclusive scan of the chunks' sums (Hillis-Steele): exact integers.
    part[tid] = sum;
    __syncthreads();
    for (u32 off = 1u; off < HQ_TG; off <<= 1) {
        const u64 v = tid >= off ? part[tid] + part[tid - off] : part[tid];
        __syncthreads();
        part[tid] = v;
        __syncthreads();
    }
    const u64 total = part[HQ_TG - 1u];
    const u64 excl = tid > 0u ? part[tid - 1u] : 0ull;
    __syncthreads();
    // The largest W, through the same shared array.
    part[tid] = wmax;
    for (u32 s = HQ_TG >> 1; s > 0u; s >>= 1) {
        __syncthreads();
        if (tid < s && part[tid + s] > part[tid]) part[tid] = part[tid + s];
    }
    __syncthreads();
    const u64 big = part[0];
    const u64 r = __umul64hi(u53 << 11, total);
    if (excl <= r && r < excl + sum) {
        u64 acc = excl;
        for (u32 i = lo; i < hi; ++i) {
            const u64 w = hq_weight(hq_cap(l[i], inv_cap, cap), m, temp);
            acc += w;
            if (acc > r) {
                out[0] = (u64)i;
                out[1] = w;
                break;
            }
        }
    }
    if (tid == 0u) {
        out[2] = total;
        out[3] = big;
        out[4] = 0ull;
    }
}

// One block of HQ_TG threads a row of x [rows, cols] (f32); xs u32 [rows], the token drafted after each row.
extern "C" __global__ void hq_rowstats(const float* __restrict__ x, const u32* __restrict__ xs, double* __restrict__ out,
                                       u32 cols, float temp)
{
    __shared__ float fsh[32];
    __shared__ u32 ush[32];
    __shared__ double dsh[HQ_TG];
    const u32 tid = threadIdx.x;
    const float* row = x + (size_t)blockIdx.x * cols;
    double* o = out + (size_t)blockIdx.x * HQ_STATS;
    const u32 tok = xs[blockIdx.x];
    const float ninf = __uint_as_float(0xFF800000u), pinf = __uint_as_float(0x7F800000u);
    float m = ninf;
    u32 bad = 0u;
    for (u32 i = tid; i < cols; i += HQ_TG) {
        const float v = row[i];
        if (v != v || v == pinf) bad = 1u;
        else m = fmaxf(m, v);
    }
    m = hq_block_max(m, fsh);
    bad = hq_block_or(bad, ush);
    if (bad != 0u || m == ninf) {
        if (tid == 0u) {
            for (u32 k = 0u; k < HQ_STATS; ++k) o[k] = 0.0;
            o[0] = 1.0;
            o[10] = (double)cols;
        }
        return;
    }
    double s = 0.0;
    for (u32 i = tid; i < cols; i += HQ_TG) s = __dadd_rn(s, (double)expf(__fdiv_rn(__fsub_rn(row[i], m), temp)));
    s = hq_block_sum(s, dsh);
    const float lx = tok < cols ? row[tok] : 0.0f;
    const double vx = tok < cols ? (double)expf(__fdiv_rn(__fsub_rn(lx, m), temp)) : 0.0;
    int e;
    frexp(__dmul_rn(s, 1.0 + 0.0009765625), &e);
    const double h = ldexp(1.0, e - 24);
    double bt = 0.0;
    for (u32 i = tid; i < cols; i += HQ_TG) {
        const double v = (double)expf(__fdiv_rn(__fsub_rn(row[i], m), temp));
        bt = __dadd_rn(bt, fmin(v, h));
    }
    bt = hq_block_sum(bt, dsh);
    const double k18 = 1.0 / 262144.0;
    const double tlo = __dsub_rn(__dmul_rn(s, 1.0 - k18), __dmul_rn(bt, 1.0 + k18));
    if (!(tlo > 0.0)) {
        if (tid == 0u) {
            o[0] = 2.0;
            o[1] = (double)m;
            o[2] = (double)lx;
            o[3] = s;
            o[4] = h;
            o[5] = bt;
            o[6] = tlo;
            o[7] = 0.0;
            o[8] = 0.0;
            o[9] = vx;
            o[10] = (double)cols;
        }
        return;
    }
    const double thr = __dmul_rn(vx, 1.0 - 1.0 / 131072.0);
    const double half = 1.0 / 16777216.0;
    double bacc = 0.0, g = 0.0;
    for (u32 i = tid; i < cols; i += HQ_TG) {
        const double v = (double)expf(__fdiv_rn(__fsub_rn(row[i], m), temp));
        bacc = __dadd_rn(bacc, fmin(__dmul_rn(__ddiv_rn(v, tlo), 1.0 + k18), half));
        if (v >= thr) g = __dadd_rn(g, v);
    }
    bacc = hq_block_sum(bacc, dsh);
    g = hq_block_sum(g, dsh);
    if (tid == 0u) {
        o[0] = 0.0;
        o[1] = (double)m;
        o[2] = (double)lx;
        o[3] = s;
        o[4] = h;
        o[5] = bt;
        o[6] = tlo;
        o[7] = bacc;
        o[8] = g;
        o[9] = vx;
        o[10] = (double)cols;
    }
}
