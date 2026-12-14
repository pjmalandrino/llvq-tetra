// ink_draft.cu: the block drafter of Inkling 2 Mini (`inkling::draft`, lever
// `fused` of `--draft-levers`) in fewer launches. The drafter runs as candle
// ops, about 250 launches for the three layers of a block and 32 a draft, and
// on a fast card their dispatch, not their bytes, is most of its time
// (`docs/mesures/inkling-draft-head-2026-12-12.txt`). Each kernel here
// replaces a chain of candle ops between two cuBLAS products, and computes
// what that chain computes, value for value:
//
// * every bf16 result is rounded where a candle op rounds it, with candle's
//   arithmetic: a bf16 add, subtract or multiply is the correctly rounded
//   result (`fma.rn.bf16` on sm_80 and later), which is `dr_bf` of the f32
//   operation on the two exact f32 values;
// * every f32 reduction runs in the order of candle's kernel: `fast_sum`,
//   `fast_max` and `fast_argmax` (`reduce.cu`) with candle's block of
//   `min(1024, n)` rounded up to a power of two, and `softmax` (one warp a row,
//   lanes strided, a butterfly);
// * candle's `affine` is `x * mul + add`, an fma for f32 once nvcc contracts
//   it; every affine the drafter runs has `add = 0` or `mul = 1`, where the fma
//   and the two rounded operations agree, so `__fmaf_rn` here is exact either
//   way. A bf16 affine is two rounded bf16 operations (no contraction across
//   the intrinsics).
//
// `tanhf`, `expf` and `sqrtf` are called where candle calls them (`tanhg`,
// `expg`, `sqrtg`, no fast math in either build). The host replay
// (`llvq-cuda/tests/ink_draft_matches_candle.rs`) runs these kernels and a
// transcription of the candle chains on the CPU and compares bytes; the card's
// check (`inkrun --draft-levers`, draft identity) compares the drafts and
// their probabilities with the candle path's.
//
// Layout: bf16 values travel as their 16 bits (`u16`); every pointer is the
// start of a contiguous row-major buffer. The host owes each kernel's block
// size (the comments name it) and grid.

typedef unsigned int u32;
typedef unsigned short u16;

#define DR_BLOCK_MAX 1024u
// -inf without <math.h>, which NVRTC does not include.
#define DR_NEG_INF __uint_as_float(0xff800000u)

__device__ __forceinline__ float dr_f(u16 b) { return __uint_as_float(((u32)b) << 16); }

// f32 to bf16, round to nearest even (`__float2bfloat16`); a NaN becomes 0x7fff.
__device__ __forceinline__ u16 dr_bf(float f)
{
    u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)0x7fffu;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}

// candle's `fast_sum` tree over the block's partial sums in `shr` (blockDim.x
// of them, a power of two): the value every thread reads back.
__device__ __forceinline__ float dr_tree_sum(float* shr, u32 tid, u32 nthreads)
{
    for (u32 s = nthreads / 2u; s > 0u; s >>= 1) {
        __syncthreads();
        if (tid < s) shr[tid] = __fadd_rn(shr[tid], shr[tid + s]);
    }
    __syncthreads();
    const float v = shr[0];
    __syncthreads();
    return v;
}

// The RMS norm of `rms` in `inkling::draft`, on rows of n bf16 values, after
// the residual add of the layer when `has_d`:
//   h' = h + d (bf16 add), y = bf16((f32(h') / sqrt(mean(f32(h')^2) + eps)) * w)
// with the mean candle's: `fast_sum` of the squares, then `affine(1/n, 0)`,
// then `affine(1, eps)`, `sqrt`, `broadcast_div`, `broadcast_mul`, the cast.
// One block a row, blockDim.x = min(1024, n) rounded up to a power of two.
// out: [2][rows][n], h' then y.
extern "C" __global__ void dr_add_rms(const u16* __restrict__ h, const u16* __restrict__ d,
                                      const float* __restrict__ w, u16* __restrict__ out,
                                      u32 n, u32 rows, u32 has_d, float inv_n, float eps)
{
    __shared__ float shr[DR_BLOCK_MAX];
    const u32 r = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const unsigned long long base = (unsigned long long)r * n;
    u16* ho = out + base;
    u16* yo = out + (unsigned long long)rows * n + base;
    float acc = 0.0f;
    for (u32 i = tid; i < n; i += nt) {
        const u16 hv = has_d ? dr_bf(__fadd_rn(dr_f(h[base + i]), dr_f(d[base + i]))) : h[base + i];
        ho[i] = hv;
        const float x = dr_f(hv);
        acc = __fadd_rn(acc, __fmul_rn(x, x));
    }
    shr[tid] = acc;
    const float sum = dr_tree_sum(shr, tid, nt);
    const float ms = __fmaf_rn(sum, inv_n, 0.0f);
    const float sd = sqrtf(__fmaf_rn(ms, 1.0f, eps));
    for (u32 i = tid; i < n; i += nt) yo[i] = dr_bf(__fmul_rn(__fdiv_rn(dr_f(ho[i]), sd), w[i]));
}

// The queries, keys and values of the block after the three products:
// q [t][nh*hd], k and v [t][kvh*hd] (bf16). Each query and key head of each
// row is RMS-normed over hd (`dr_add_rms`'s chain, weights qw or kw), then
// rotated by the half-split rope (`candle_nn::rotary_emb::rope`: x1*c - x2*s,
// x1*s + x2*c, each product and difference a bf16 operation) with the tables
// cs and sn [t][hd/2] (bf16) the caller computes once a block; v is moved.
// Every head leaves transposed, as `transpose(0, 1)` then the rope's
// contiguous copy leave it: out = q' [nh][t][hd] | k' [kvh][t][hd] | v' [kvh][t][hd].
// Grid (nh + 2 kvh) * t, one block a head and row, blockDim.x = hd (a power of
// two, at most 1024: candle's reduction block for a row of hd).
extern "C" __global__ void dr_qkv(const u16* __restrict__ q, const u16* __restrict__ k,
                                  const u16* __restrict__ v, const float* __restrict__ qw,
                                  const float* __restrict__ kw, const u16* __restrict__ cs,
                                  const u16* __restrict__ sn, u16* __restrict__ out,
                                  u32 nh, u32 kvh, u32 hd, u32 t, float inv_hd, float eps)
{
    __shared__ float shr[DR_BLOCK_MAX];
    __shared__ u16 ys[DR_BLOCK_MAX];
    const u32 c = blockIdx.x, tid = threadIdx.x;
    const u32 normed = (nh + kvh) * t;
    if (c >= normed) {
        const u32 c2 = c - normed, head = c2 / t, r = c2 - head * t;
        out[(unsigned long long)(nh + kvh) * t * hd + ((unsigned long long)head * t + r) * hd + tid] =
            v[(unsigned long long)r * kvh * hd + (unsigned long long)head * hd + tid];
        return;
    }
    const u32 slot = c / t, r = c - slot * t;
    const bool is_q = slot < nh;
    const u32 head = is_q ? slot : slot - nh;
    const u16* src = is_q ? q + (unsigned long long)r * nh * hd + (unsigned long long)head * hd
                          : k + (unsigned long long)r * kvh * hd + (unsigned long long)head * hd;
    const float* wn = is_q ? qw : kw;
    u16* dst = out + (is_q ? ((unsigned long long)head * t + r) * hd
                           : (unsigned long long)nh * t * hd + ((unsigned long long)head * t + r) * hd);
    const float x = dr_f(src[tid]);
    shr[tid] = __fadd_rn(0.0f, __fmul_rn(x, x));
    const float sum = dr_tree_sum(shr, tid, hd);
    const float ms = __fmaf_rn(sum, inv_hd, 0.0f);
    const float sd = sqrtf(__fmaf_rn(ms, 1.0f, eps));
    ys[tid] = dr_bf(__fmul_rn(__fdiv_rn(x, sd), wn[tid]));
    __syncthreads();
    const u32 half = hd / 2u;
    if (tid < half) {
        const float y1 = dr_f(ys[tid]), y2 = dr_f(ys[tid + half]);
        const float co = dr_f(cs[(unsigned long long)r * half + tid]), si = dr_f(sn[(unsigned long long)r * half + tid]);
        dst[tid] = dr_bf(__fsub_rn(dr_f(dr_bf(__fmul_rn(y1, co))), dr_f(dr_bf(__fmul_rn(y2, si)))));
        dst[tid + half] = dr_bf(__fadd_rn(dr_f(dr_bf(__fmul_rn(y1, si))), dr_f(dr_bf(__fmul_rn(y2, co)))));
    }
}

// The attention weights of the block from the scores s [rows][n] (bf16, the
// product of the queries and the keys): `s * hd^-0.5` (a bf16 affine: the
// product rounded, then + 0 rounded, `mul` the scale as candle casts it to
// bf16), `to_dtype(F32)`, `softmax_last_dim` (candle's kernel: one warp a
// row, max then exp(x - max) summed lane by lane, a butterfly, 1 / sum in
// double, each exp times it), `to_dtype(BF16)`. Grid rows, blockDim.x = 32.
extern "C" __global__ void dr_softmax(const u16* __restrict__ s, u16* __restrict__ out, u32 n, float mul)
{
    const u32 row = blockIdx.x, lane = threadIdx.x;
    const u16* sr = s + (unsigned long long)row * n;
    u16* orow = out + (unsigned long long)row * n;
    float mx = DR_NEG_INF;
    for (u32 col = lane; col < n; col += 32u) {
        const float x = dr_f(dr_bf(__fadd_rn(dr_f(dr_bf(__fmul_rn(dr_f(sr[col]), mul))), 0.0f)));
        mx = fmaxf(mx, x);
    }
    for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, m, 32));
    float tmp = 0.0f;
    for (u32 col = lane; col < n; col += 32u) {
        const float x = dr_f(dr_bf(__fadd_rn(dr_f(dr_bf(__fmul_rn(dr_f(sr[col]), mul))), 0.0f)));
        tmp = __fadd_rn(tmp, expf(__fsub_rn(x, mx)));
    }
    for (int m = 16; m > 0; m >>= 1) tmp = __fadd_rn(tmp, __shfl_xor_sync(0xffffffffu, tmp, m, 32));
    const float inv = (float)(1.0 / (double)tmp);
    for (u32 col = lane; col < n; col += 32u) {
        const float x = dr_f(dr_bf(__fadd_rn(dr_f(dr_bf(__fmul_rn(dr_f(sr[col]), mul))), 0.0f)));
        orow[col] = dr_bf(__fmul_rn(expf(__fsub_rn(x, mx)), inv));
    }
}

// The input row of the recurrent head, `cat([state, w1[prev], row, f_rnn], 1)`:
// state [r], w1 [vocab][r], row [hh], f_rnn [hh], all bf16; out [2r + 2hh].
// Grid ceil((2r + 2hh) / 256), blockDim.x = 256.
extern "C" __global__ void dr_rnn_in(const u16* __restrict__ state, const u16* __restrict__ w1,
                                     const u16* __restrict__ row, const u16* __restrict__ frnn,
                                     u16* __restrict__ out, u32 r, u32 hh, u32 prev)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2u * r + 2u * hh) return;
    u16 val;
    if (i < r) val = state[i];
    else if (i < 2u * r) val = w1[(unsigned long long)prev * r + (i - r)];
    else if (i < 2u * r + hh) val = row[i - 2u * r];
    else val = frnn[i - 2u * r - hh];
    out[i] = val;
}

// `broadcast_add` of a bf16 bias to a bf16 row: out = p + b (bf16 add).
// Grid ceil(n / 256), blockDim.x = 256.
extern "C" __global__ void dr_bias(const u16* __restrict__ p, const u16* __restrict__ b, u16* __restrict__ out, u32 n)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = dr_bf(__fadd_rn(dr_f(p[i]), dr_f(b[i])));
}

// The recurrent head's gates after the biased projection pb [3r] and its
// sigmoid g [r] (candle's op, run before): cc = tanh(pb[r..2r]),
// o = tanh(pb[2r..3r]) (bf16 tanh: tanhf of the f32 value, rounded), then
// state' = g * state + (1 - g) * cc, each operation a bf16 one, `1 - g` the
// affine (-1, 1). out [2][r]: state', then o. Grid ceil(r / 256), 256 threads.
extern "C" __global__ void dr_gate(const u16* __restrict__ pb, const u16* __restrict__ g,
                                   const u16* __restrict__ st, u16* __restrict__ out, u32 r)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= r) return;
    const float gi = dr_f(g[i]);
    const float cc = dr_f(dr_bf(tanhf(dr_f(pb[r + i]))));
    const u16 o = dr_bf(tanhf(dr_f(pb[2u * r + i])));
    const float gs = dr_f(dr_bf(__fmul_rn(gi, dr_f(st[i]))));
    const float omg = dr_f(dr_bf(__fadd_rn(dr_f(dr_bf(__fmul_rn(gi, -1.0f))), 1.0f)));
    const float omc = dr_f(dr_bf(__fmul_rn(omg, cc)));
    out[i] = dr_bf(__fadd_rn(gs, omc));
    out[r + i] = o;
}

// The head's input: x = f32(row + (delta + hob)), two bf16 adds then the cast.
// Grid ceil(n / 256), 256 threads. out f32 [n].
extern "C" __global__ void dr_out(const u16* __restrict__ delta, const u16* __restrict__ hob,
                                  const u16* __restrict__ row, float* __restrict__ out, u32 n)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float dl = dr_f(dr_bf(__fadd_rn(dr_f(delta[i]), dr_f(hob[i]))));
    out[i] = dr_f(dr_bf(__fadd_rn(dr_f(row[i]), dl)));
}

// The draft and its probability from the head's projection l [>= n] (f32,
// rows past n are the table's padding and are not read): the softcap
// c = affine(tanh(affine(l, 1/cap, 0)), cap, 0), then candle's `fast_max` of
// c, `fast_argmax` of c (first maximum in candle's order: a thread keeps the
// earliest of its strided elements on ties, the tree keeps the left one),
// and `fast_sum` of exp(c - max). One block of 1024 threads (candle's block
// for n >= 1024). c [n]: scratch, the softcapped row for the second pass.
// out f32 [2]: the argmax as a float, then the sum.
extern "C" __global__ void dr_pick(const float* __restrict__ l, float* __restrict__ c, float* __restrict__ out, u32 n,
                                   float inv_cap, float cap)
{
    __shared__ float smax[DR_BLOCK_MAX];
    __shared__ float sarg[DR_BLOCK_MAX];
    __shared__ u32 sidx[DR_BLOCK_MAX];
    const u32 tid = threadIdx.x, nt = blockDim.x;
    float mx = DR_NEG_INF, best = DR_NEG_INF;
    u32 bi = 0xffffffffu;
    bool unset = true;
    for (u32 i = tid; i < n; i += nt) {
        const float v = __fmaf_rn(tanhf(__fmaf_rn(l[i], inv_cap, 0.0f)), cap, 0.0f);
        c[i] = v;
        mx = fmaxf(mx, v);
        if (unset || v > best) {
            best = v;
            bi = i;
            unset = false;
        }
    }
    smax[tid] = mx;
    sarg[tid] = best;
    sidx[tid] = bi;
    for (u32 s = nt / 2u; s > 0u; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            smax[tid] = fmaxf(smax[tid], smax[tid + s]);
            if (sarg[tid + s] > sarg[tid]) {
                sarg[tid] = sarg[tid + s];
                sidx[tid] = sidx[tid + s];
            }
        }
    }
    __syncthreads();
    const float m = smax[0];
    const u32 arg = sidx[0];
    __syncthreads();
    float acc = 0.0f;
    for (u32 i = tid; i < n; i += nt) acc = __fadd_rn(acc, expf(__fsub_rn(c[i], m)));
    smax[tid] = acc;
    const float z = dr_tree_sum(smax, tid, nt);
    if (tid == 0u) {
        out[0] = (float)arg;
        out[1] = z;
    }
}
