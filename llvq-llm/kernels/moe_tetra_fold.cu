// moe_tetra_fold: the MoE folds of stage A of
// `docs/mesures/inkling-visite-etude-2026-12-11.txt` (section 3), three
// kernels that each do the work of a `moe_tetra.cu` launch and its neighbour,
// with the same operations on the same values in the same order:
//
//   - `moe_rot_in_f32` (fold A2): `moe_rot` on the input row, read in f32 and
//     rounded to binary16 at the load (`f2h`, `cvt.rn.f16.f32`, the rounding
//     of candle's cast), then widened as `rot_load` widens it. The cast launch
//     before the rotation goes.
//   - `moe_tetra_gu_act` (fold A5): one warp a channel of a routed expert, its
//     gate row then its up row, each dot in `moe_tetra_gu`'s lane order (the
//     two accumulators share the staged tile and each sees its own terms in
//     the order it saw them), each rounded to binary16 and widened as
//     `moe_tetra_gu` stores it, then `moe_act` on the two. The output is
//     `moe_act`'s, binary16 [nsel, d_out].
//   - `moe_tetra_down_post` (fold A4): `moe_tetra_down`, then on lane 0 of row
//     c the body of `glue_post_mlp` for channel c: the post-MLP convolution on
//     its ring and the residual. `glue_post_mlp` reads channel c of the ring
//     and of the MoE output only, so the row's own lane holds all it needs.
//
// NVRTC has no filesystem: the host appends this file after `moe_tetra.cu`,
// in a unit of its own; the unit of the served experts does not change.

// `conv_ring` of `ink_glue.cu`, the same text under a name of this unit.
__device__ __forceinline__ float mf_conv_ring(float* ring, const float* w, float x, u32 c, u32 h, u32 k, u32 pos,
                                              float scale)
{
    u32 k1 = k - 1u;
    float acc = 0.0f;
    for (u32 t = 0; t < k1; t++) {
        float v = ring[((pos + t) % k1) * h + c];
        acc = __fadd_rn(acc, __fmul_rn(v, w[c * k + t]));
    }
    acc = __fadd_rn(acc, __fmul_rn(x, w[c * k + k1]));
    ring[pos * h + c] = x;
    float o = __fadd_rn(acc, x);
    return __fmul_rn(o, scale);
}

// `moe_rot` with `which` 0 and `row_stride` 0, the input in f32. The host owes
// it `grid.x == nsel` and `n * 4` bytes of shared memory.
extern "C" __global__ void moe_rot_in_f32(const float* __restrict__ xin,
                                          const MoePtr* __restrict__ ptr,
                                          const u32* __restrict__ sel,
                                          float* __restrict__ xout,
                                          u32 n,
                                          u32 m,
                                          u32 k,
                                          float inv,
                                          u32 x_off)
{
    extern __shared__ float s[];
    const u32 r = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 nthreads = blockDim.x;
    const MoePtr* o = ptr + sel[r];
    const u32* signbits = o->sign_in;
    const float* small = o->small_in;

    for (u32 i = tid; i < n; i += nthreads) {
        float v = rot_h2f(f2h(xin[x_off + i]));
        s[i] = ((signbits[i >> 5] >> (i & 31u)) & 1u) ? -v : v;
    }
    __syncthreads();

    for (u32 len = 1u; len < m; len <<= 1) {
        rot_wht_step(s, n, len, tid, nthreads);
        __syncthreads();
    }

    float* __restrict__ out = xout + (unsigned long long)r * (unsigned long long)n;
    if (k == 1u) {
        rot_scale_out(s, out, n, inv, tid, nthreads);
    } else {
        rot_mix(s, small, out, m, k, inv, tid, nthreads);
    }
}

// Warp g computes channel `row` of slot `kk`, g = kk * d_out + row: the gate
// row (mat 0) and the up row (mat 1), then the activation. d_out is a multiple
// of the rows of a block, so the warps of a block share one expert and one
// activation row. `act`: [nsel, d_out] binary16.
extern "C" __global__ void moe_tetra_gu_act(const MoePtr* __restrict__ ptr,
                                            const u32* __restrict__ sel,
                                            u32 row_stride_u32,
                                            const u32* __restrict__ rows,
                                            const unsigned char* __restrict__ prefixes,
                                            const unsigned short* __restrict__ branches,
                                            const unsigned char* __restrict__ suffixes,
                                            const float* __restrict__ invnorm,
                                            const float* __restrict__ xall,
                                            unsigned short* __restrict__ act,
                                            u32 nblocks,
                                            u32 tail_w,
                                            u32 d_out,
                                            u32 nsel,
                                            float inv_cap_g,
                                            float cap_g,
                                            float inv_cap_u,
                                            float cap_u)
{
    extern __shared__ float xs[];
    u32 lane = threadIdx.x & 31u;
    u32 g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    u32 kk = g / d_out;
    u32 row = g - kk * d_out;
    const MoePtr* o = ptr + sel[kk];
    const u32* wrow_g = o->words[0] + row * row_stride_u32;
    const u32* wrow_u = o->words[1] + row * row_stride_u32;
    const float* gscale_g = o->gscale[0];
    const float* gscale_u = o->gscale[1];
    const float* x = xall + (unsigned long long)kk * (nblocks * LLVQ_DIM + tail_w);
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    u32 ntiles = (nblocks + TILE_BLOCKS - 1u) / TILE_BLOCKS;
    for (u32 t = 0; t < ntiles; ++t) {
        u32 jlo = t * TILE_BLOCKS;
        u32 jhi = jlo + TILE_BLOCKS < nblocks ? jlo + TILE_BLOCKS : nblocks;
        u32 n   = (jhi - jlo) * LLVQ_DIM;
        __syncthreads();
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) xs[i] = x[jlo * LLVQ_DIM + i];
        __syncthreads();

        for (u32 j = jlo + lane; j < jhi; j += 32u) {
            u32 lo, hi16;
            f1r_load(wrow_g, j, lo, hi16);
            acc_g += tetra48_dot(lo, hi16, tab, xs + (j - jlo) * LLVQ_DIM, gscale_g, invnorm);
            f1r_load(wrow_u, j, lo, hi16);
            acc_u += tetra48_dot(lo, hi16, tab, xs + (j - jlo) * LLVQ_DIM, gscale_u, invnorm);
        }
    }

    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0) {
        float tv_g = tail_dot_h(o->tail[0], x + nblocks * LLVQ_DIM, row, tail_w);
        float gv = rot_h2f(f2h(acc_g * o->rscale[0][row] + tv_g));
        float tv_u = tail_dot_h(o->tail[1], x + nblocks * LLVQ_DIM, row, tail_w);
        float uv = rot_h2f(f2h(acc_u * o->rscale[1][row] + tv_u));
        // `moe_act`, on the two values `moe_tetra_gu` would have stored
        float sg = __fmul_rn(tanhf(__fmul_rn(gv, inv_cap_g)), cap_g);
        float sv = 1.0f / (1.0f + expf(-gv));
        float su = __fmul_rn(tanhf(__fmul_rn(uv, inv_cap_u)), cap_u);
        act[g] = f2h(__fmul_rn(__fmul_rn(sg, sv), su));
    }
}

// `moe_tetra_down`, then `glue_post_mlp` for channel `row` on lane 0: the
// post-MLP convolution on `ring` ([k - 1, h], oldest row at `pos`) and the
// residual. `y`: [h] f32, the layer's output.
extern "C" __global__ void moe_tetra_down_post(const MoePtr* __restrict__ ptr,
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
                                               float* ring,
                                               const float* __restrict__ conv_w,
                                               const float* __restrict__ residual,
                                               u32 h,
                                               u32 k,
                                               u32 pos,
                                               float conv_scale)
{
    extern __shared__ float xs[];
    u32 lane = threadIdx.x & 31u;
    u32 row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    u32 ntiles = (nblocks + TILE_BLOCKS - 1u) / TILE_BLOCKS;
    float out = 0.0f;

    for (u32 kk = 0; kk < nsel; ++kk) {
        const MoePtr* o = ptr + sel[kk];
        const u32* wrow = o->words[2] + row * row_stride_u32;
        const float* gscale = o->gscale[2];
        const float* rscale = o->rscale[2];
        const unsigned short* tail = o->tail[2];
        const float* x = xall + (unsigned long long)kk * (nblocks * LLVQ_DIM + tail_w);
        float acc = 0.0f;

        for (u32 t = 0; t < ntiles; ++t) {
            u32 jlo = t * TILE_BLOCKS;
            u32 jhi = jlo + TILE_BLOCKS < nblocks ? jlo + TILE_BLOCKS : nblocks;
            u32 n   = (jhi - jlo) * LLVQ_DIM;
            __syncthreads();
            for (u32 i = threadIdx.x; i < n; i += blockDim.x) xs[i] = x[jlo * LLVQ_DIM + i];
            __syncthreads();

            for (u32 j = jlo + lane; j < jhi; j += 32u) {
                u32 lo, hi16;
                f1r_load(wrow, j, lo, hi16);
                acc += tetra48_dot(lo, hi16, tab, xs + (j - jlo) * LLVQ_DIM, gscale, invnorm);
            }
        }

        acc = warp_sum(acc);
        if (lane == 0) {
            float tv = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row, tail_w);
            float yv = rot_h2f(f2h(acc * rscale[row] + tv));
            float w = __uint_as_float(sel[nsel + kk]);
            // +0 + p then the running sum, each a rounded f32 operation.
            out = __fadd_rn(out, __fmul_rn(yv, w));
        }
    }
    if (lane == 0) {
        float v = mf_conv_ring(ring, conv_w, out, row, h, k, pos, conv_scale);
        y[row] = __fadd_rn(residual[row], v);
    }
}
