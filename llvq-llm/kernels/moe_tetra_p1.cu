// moe_tetra_p1: the expert levers of phase 1 of the Inkling 2 Mini CUDA
// decode step (`proofs/preregistration-inkling-phase1-2026-12-11.md`). Each
// kernel computes the outputs of a served kernel of `moe_tetra.cu` with the
// same operations on the same values in the same order:
//
//   - `moe_rot_p1`: `moe_rot` with two switches.
//       `reg` (lever `rotreg`): the Walsh-Hadamard stages in registers, one
//         warp a group of m points, m / 32 values a lane, the stages within a
//         lane first, then by shuffle, no barrier until the mix. Each
//         butterfly adds and subtracts the same two operands as the served
//         stage, so every value is the served value; the mix is the served
//         `rot_mix` (or `rot_scale_out`) on the same shared array.
//       `pf_blocks` (lever `prefetch`): blocks past the `nsel` working ones
//         ask L2 for the code words of matrices `pf_mat_lo..pf_mat_hi` of
//         every routed expert, the rows the next launch streams.
//   - `moe_tetra_down_slot` (lever `downslot`): `moe_tetra_down` with one
//     warp a routed expert instead of one warp walking the experts in turn.
//     Warp kk computes slot kk's row with the served lane order, then lane 0
//     stores the weighted value; one thread a row adds the slots in
//     ascending order from +0, with `__fmul_rn` and `__fadd_rn` as served.
//
// NVRTC has no filesystem: the host appends this file after `moe_tetra.cu`
// in a unit of its own.

#ifndef P1_PF_HOOK
#define P1_PF_HOOK(a) asm volatile("prefetch.global.L2 [%0];" ::"l"(a))
#endif

// The WHT stages of one group of m = 32 * V points held by a warp, V a lane.
template <u32 V>
__device__ __forceinline__ void rot_wht_reg(float* v, u32 m, u32 lane)
{
    // Lane `lane` holds points lane * V + i.
#pragma unroll
    for (u32 len = 1u; len < V; len <<= 1) {
#pragma unroll
        for (u32 i = 0; i < V; i++) {
            if ((i & len) == 0u) {
                float a = v[i];
                float b = v[i + len];
                v[i] = a + b;
                v[i + len] = a - b;
            }
        }
    }
    for (u32 d = 1u; d * V < m; d <<= 1) {
#pragma unroll
        for (u32 i = 0; i < V; i++) {
            float p = __shfl_xor_sync(0xffffffffu, v[i], (int)d);
            // The lower lane holds a (point j), the upper b (point j + len).
            v[i] = (lane & d) == 0u ? v[i] + p : p - v[i];
        }
    }
}

template <u32 V>
__device__ __forceinline__ void rot_reg_body(const unsigned short* __restrict__ xin, const u32* __restrict__ signbits,
                                             float* s, u32 m, u32 x_off)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 g = threadIdx.x >> 5;
    float v[V];
#pragma unroll
    for (u32 i = 0; i < V; i++) {
        u32 p = g * m + lane * V + i;
        float x = rot_h2f(xin[x_off + p]);
        v[i] = ((signbits[p >> 5] >> (p & 31u)) & 1u) ? -x : x;
    }
    rot_wht_reg<V>(v, m, lane);
#pragma unroll
    for (u32 i = 0; i < V; i++) { s[g * m + lane * V + i] = v[i]; }
}

extern "C" __global__ void moe_rot_p1(const unsigned short* __restrict__ xin,
                                      const MoePtr* __restrict__ ptr,
                                      const u32* __restrict__ sel,
                                      float* __restrict__ xout,
                                      u32 n,
                                      u32 m,
                                      u32 k,
                                      float inv,
                                      u32 x_off,
                                      u32 row_stride,
                                      u32 which,
                                      u32 reg,
                                      u32 nsel,
                                      u32 pf_mat_lo,
                                      u32 pf_mat_hi,
                                      unsigned long long pf_bytes)
{
    extern __shared__ float s[];
    const u32 r = blockIdx.x;
    if (r >= nsel) {
        // Prefetch: the line range of every (slot, matrix), concatenated, spread over the prefetch blocks.
        const u32 nmat = pf_mat_hi - pf_mat_lo;
        // One line more than the bytes need: a range that does not start on a line spans one more.
        const unsigned long long lines = ((pf_bytes + 127ull) >> 7) + 1ull;
        const unsigned long long total = lines * (unsigned long long)(nsel * nmat);
        const unsigned long long step = (unsigned long long)(gridDim.x - nsel) * blockDim.x;
        for (unsigned long long t = (unsigned long long)(r - nsel) * blockDim.x + threadIdx.x; t < total; t += step) {
            const unsigned long long rg = t / lines;
            const u32 kk = (u32)(rg / nmat);
            const u32 mat = pf_mat_lo + (u32)(rg % nmat);
            const unsigned long long w = (unsigned long long)ptr[sel[kk]].words[mat];
            const unsigned long long a = (w & ~127ull) + ((t - rg * lines) << 7);
            if (a < w + pf_bytes) { P1_PF_HOOK(a); }
        }
        return;
    }
    u32 tid = threadIdx.x;
    u32 nthreads = blockDim.x;
    const MoePtr* o = ptr + sel[r];
    const u32* signbits = which == 0u ? o->sign_in : o->sign_down;
    const float* small = which == 0u ? o->small_in : o->small_down;

    if (reg != 0u) {
        // The host owes blockDim.x == 32 * k and m / 32 in {1, 2, 4, 8}.
        const u32 xo = x_off + r * row_stride;
        switch (m >> 5) {
            case 1u: rot_reg_body<1u>(xin, signbits, s, m, xo); break;
            case 2u: rot_reg_body<2u>(xin, signbits, s, m, xo); break;
            case 4u: rot_reg_body<4u>(xin, signbits, s, m, xo); break;
            default: rot_reg_body<8u>(xin, signbits, s, m, xo); break;
        }
        __syncthreads();
    } else {
        rot_load(xin, signbits, s, n, x_off + r * row_stride, tid, nthreads);
        __syncthreads();
        for (u32 len = 1u; len < m; len <<= 1) {
            rot_wht_step(s, n, len, tid, nthreads);
            __syncthreads();
        }
    }

    float* __restrict__ out = xout + (unsigned long long)r * (unsigned long long)n;
    if (k == 1u) {
        rot_scale_out(s, out, n, inv, tid, nthreads);
    } else {
        rot_mix(s, small, out, m, k, inv, tid, nthreads);
    }
}

// `moe_tetra_down`, one warp a routed expert: blockDim.x == 32 * nsel, each
// block `rpb` consecutive output rows. Shared: the nsel activations' code
// blocks (nsel * nblocks * LLVQ_DIM floats), then rpb * nsel weighted values.
extern "C" __global__ void moe_tetra_down_slot(const MoePtr* __restrict__ ptr,
                                               const u32* __restrict__ sel,
                                               u32 row_stride_u32,
                                               const u32* __restrict__ rows,
                                               const unsigned char* __restrict__ prefixes,
                                               const unsigned short* __restrict__ branches,
                                               const unsigned char* __restrict__ suffixes,
                                               const float* __restrict__ invnorm,
                                               const float* __restrict__ xall,
                                               float* __restrict__ y,
                                               u32 nblocks,
                                               u32 tail_w,
                                               u32 nsel,
                                               u32 d_out,
                                               u32 rpb)
{
    extern __shared__ float xs[];
    const u32 lane = threadIdx.x & 31u;
    const u32 kk = threadIdx.x >> 5;
    const u32 nb = nblocks * LLVQ_DIM;
    const u32 d_in = nb + tail_w;
    float* P = xs + nsel * nb;
    for (u32 i = threadIdx.x; i < nsel * nb; i += blockDim.x) {
        u32 s = i / nb;
        xs[i] = xall[(unsigned long long)s * d_in + (i - s * nb)];
    }
    __syncthreads();
    F1rTables tab = { rows, prefixes, branches, suffixes };
    const MoePtr* o = ptr + sel[kk];
    const float* gscale = o->gscale[2];
    const float* rscale = o->rscale[2];
    const unsigned short* tail = o->tail[2];
    const float* x = xall + (unsigned long long)kk * d_in;
    const float* xk = xs + kk * nb;
    const float w = __uint_as_float(sel[nsel + kk]);
    const u32 row0 = blockIdx.x * rpb;
    for (u32 rr = 0; rr < rpb; rr++) {
        const u32 row = row0 + rr;
        if (row >= d_out) { break; }
        const u32* wrow = o->words[2] + row * row_stride_u32;
        float acc = 0.0f;
        for (u32 j = lane; j < nblocks; j += 32u) {
            u32 lo, hi16;
            f1r_load(wrow, j, lo, hi16);
            acc += tetra48_dot(lo, hi16, tab, xk + j * LLVQ_DIM, gscale, invnorm);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float tv = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row, tail_w);
            float yv = rot_h2f(f2h(acc * rscale[row] + tv));
            P[rr * nsel + kk] = __fmul_rn(yv, w);
        }
    }
    __syncthreads();
    if (threadIdx.x < rpb) {
        const u32 row = row0 + threadIdx.x;
        if (row < d_out) {
            float out = 0.0f;
            for (u32 s = 0; s < nsel; s++) { out = __fadd_rn(out, P[threadIdx.x * nsel + s]); }
            y[row] = out;
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 2 of the decode step: the expert matrices with memory in flight
// (`inkling::p1` switches `down2` and `gu2`). The served kernels stage the
// activations tile by tile behind two `__syncthreads` and walk one row (and,
// for down, one expert) at a time. Each lane's sum still runs over its blocks
// j = lane, lane + 32, ... in ascending order, which is the served order for
// every tile that is a multiple of 32 blocks, so the values are the served
// ones bit for bit. The activations are read where they are (a few KB, hot in
// L1 and L2); no shared memory, so the grid fits in one wave.
// ---------------------------------------------------------------------------

// Routed experts `moe_tetra_down2` takes at most; the host keeps the served
// kernel above it.
#define DOWN2_MAX 8u

// `moe_tetra_down`, one warp an output row as served, the `nsel` experts' word
// loads of a block issued before their products, one accumulator an expert.
// Grid: d_out / 8 blocks of 256 threads; the host owes `nsel <= DOWN2_MAX`.
extern "C" __global__ void moe_tetra_down2(const MoePtr* __restrict__ ptr,
                                           const u32* __restrict__ sel,
                                           u32 row_stride_u32,
                                           const u32* __restrict__ rows,
                                           const unsigned char* __restrict__ prefixes,
                                           const unsigned short* __restrict__ branches,
                                           const unsigned char* __restrict__ suffixes,
                                           const float* __restrict__ invnorm,
                                           const float* __restrict__ xall,
                                           float* __restrict__ y,
                                           u32 nblocks,
                                           u32 tail_w,
                                           u32 nsel)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const u32 d_in = nblocks * LLVQ_DIM + tail_w;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    const u32* wrow[DOWN2_MAX];
    const float* gsc[DOWN2_MAX];
    float acc[DOWN2_MAX];
#pragma unroll
    for (u32 kk = 0; kk < DOWN2_MAX; ++kk) {
        wrow[kk] = 0;
        gsc[kk] = 0;
        acc[kk] = 0.0f;
        if (kk < nsel) {
            const MoePtr* o = ptr + sel[kk];
            wrow[kk] = o->words[2] + row * row_stride_u32;
            gsc[kk] = o->gscale[2];
        }
    }
    for (u32 j = lane; j < nblocks; j += 32u) {
        u32 lo[DOWN2_MAX], hi16[DOWN2_MAX];
#pragma unroll
        for (u32 kk = 0; kk < DOWN2_MAX; ++kk) {
            lo[kk] = 0u;
            hi16[kk] = 0u;
            if (kk < nsel) { f1r_load(wrow[kk], j, lo[kk], hi16[kk]); }
        }
#pragma unroll
        for (u32 kk = 0; kk < DOWN2_MAX; ++kk) {
            if (kk < nsel) {
                acc[kk] += tetra48_dot(lo[kk], hi16[kk], tab, xall + (unsigned long long)kk * d_in + j * LLVQ_DIM, gsc[kk], invnorm);
            }
        }
    }
    float out = 0.0f;
#pragma unroll
    for (u32 kk = 0; kk < DOWN2_MAX; ++kk) {
        if (kk < nsel) {
            const float a = warp_sum(acc[kk]);
            if (lane == 0) {
                const MoePtr* o = ptr + sel[kk];
                const float* x = xall + (unsigned long long)kk * d_in;
                float tv = tail_dot_h(o->tail[2], x + nblocks * LLVQ_DIM, row, tail_w);
                float yv = rot_h2f(f2h(a * o->rscale[2][row] + tv));
                float w = __uint_as_float(sel[nsel + kk]);
                out = __fadd_rn(out, __fmul_rn(yv, w));
            }
        }
    }
    if (lane == 0) {
        y[row] = out;
    }
}

// `moe_tetra_gu`, two consecutive output rows a warp (the same matrix and the
// same expert, since the host owes an even `d_out`), the two rows' word loads
// issued before their products. Warp w stores y[2w] and y[2w + 1].
// Grid: 2 * nsel * d_out / 16 blocks of 256 threads.
extern "C" __global__ void moe_tetra_gu2(const MoePtr* __restrict__ ptr,
                                         const u32* __restrict__ sel,
                                         u32 row_stride_u32,
                                         const u32* __restrict__ rows,
                                         const unsigned char* __restrict__ prefixes,
                                         const unsigned short* __restrict__ branches,
                                         const unsigned char* __restrict__ suffixes,
                                         const float* __restrict__ invnorm,
                                         const float* __restrict__ xall,
                                         float* __restrict__ y,
                                         u32 nblocks,
                                         u32 tail_w,
                                         u32 d_out,
                                         u32 nsel)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 g = 2u * ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const u32 per_mat = nsel * d_out;
    const u32 mat = g / per_mat;
    const u32 kk = (g - mat * per_mat) / d_out;
    const u32 row = g - mat * per_mat - kk * d_out;
    const MoePtr* o = ptr + sel[kk];
    const u32* w0 = o->words[mat] + row * row_stride_u32;
    const u32* w1 = w0 + row_stride_u32;
    const float* gscale = o->gscale[mat];
    const float* x = xall + (unsigned long long)kk * (nblocks * LLVQ_DIM + tail_w);
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc0 = 0.0f, acc1 = 0.0f;
    for (u32 j = lane; j < nblocks; j += 32u) {
        u32 lo0, hi0, lo1, hi1;
        f1r_load(w0, j, lo0, hi0);
        f1r_load(w1, j, lo1, hi1);
        acc0 += tetra48_dot(lo0, hi0, tab, x + j * LLVQ_DIM, gscale, invnorm);
        acc1 += tetra48_dot(lo1, hi1, tab, x + j * LLVQ_DIM, gscale, invnorm);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        const float* rscale = o->rscale[mat];
        const unsigned short* tail = o->tail[mat];
        float tv0 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row, tail_w);
        y[g] = rot_h2f(f2h(acc0 * rscale[row] + tv0));
        float tv1 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row + 1u, tail_w);
        y[g + 1u] = rot_h2f(f2h(acc1 * rscale[row + 1u] + tv1));
    }
}
