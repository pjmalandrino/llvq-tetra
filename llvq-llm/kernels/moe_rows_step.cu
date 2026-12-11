// moe_rows_step: the routed experts of T decoded rows in the four launches of
// one row, for stage fT of the draft route on CUDA. NVRTC sees it after a
// copy of `moe_tetra.cu` whose `moe_rot` and `moe_tetra_down` became device
// functions `NAME_body(bx_, ...)` (`llvq_cuda::bodies::kernel_bodies`).
//
// The routing of T rows is flat: slot t * k + j is row t's j-th expert, each
// row's ids ascending. Gate and up (`moe_tetra_gu`), the activation and the
// down rotation run unchanged on the T * k slots: each slot's values are the
// one-row launch's. Two launches need the row:
//   - the input rotation reads row t's input for slots t * k ..: x_off
//     (t) * h, the served body with row_stride 0;
//   - down sums each row's k slots in ascending slot order: the served body
//     on row t's own routing [ids k | weights k], its k rotated rows, its
//     output row.
// An expert two rows share is read twice; the second read finds it in L2.

// One block a slot of the flat routing `sel` [ids T*k | weights T*k].
extern "C" __global__ void moe_rot_rows(const unsigned short* __restrict__ xin,
                                        const MoePtr* __restrict__ ptr,
                                        const u32* __restrict__ sel,
                                        float* __restrict__ xout,
                                        u32 n,
                                        u32 m,
                                        u32 k,
                                        float inv,
                                        u32 per_row,
                                        u32 in_stride,
                                        u32 which)
{
    const u32 r = blockIdx.x;
    moe_rot_body(r, xin, ptr, sel, xout, n, m, k, inv, (r / per_row) * in_stride, 0u, which);
}

// Grid (d_out / rows a block) * T. sel_rows: row t's routing at t * 2 * kk;
// xall: row t's kk rotated activations at t * kk * d_in; y: [T, d_out].
extern "C" __global__ void moe_tetra_down_rows(const MoePtr* __restrict__ ptr,
                                               const u32* __restrict__ sel_rows,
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
                                               u32 kk,
                                               u32 d_out)
{
    const u32 gx = d_out / (blockDim.x >> 5);
    const u32 t = blockIdx.x / gx;
    const u32 bx = blockIdx.x % gx;
    const unsigned long long d_in = (unsigned long long)nblocks * LLVQ_DIM + tail_w;
    moe_tetra_down_body(bx, ptr, sel_rows + (unsigned long long)t * 2u * kk, row_stride_u32, rows, prefixes, branches,
                        suffixes, invnorm, xall + (unsigned long long)t * kk * d_in, y + (unsigned long long)t * d_out,
                        nblocks, tail_w, kk);
}
