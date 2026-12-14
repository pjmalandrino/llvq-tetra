// moe_lead: the wide rows kernels with each expert decoded once for the slots
// naming it, the union found inside the kernel (lever `--experts-lead`,
// `docs/plan-noyau-experts-2026-12-14.md`). NVRTC sees it after the parts of
// the rows unit (`moe_rows_step.cu` last), in a unit of its own.
//
// The grid is `moe_slots_wide`'s: warp w owns output rows `row`, `row + 1` of
// matrix `mat0 + mi` of slot `kk`. Each warp reads the slots' expert ids, two
// a lane, and one ballot a half gives the mask of the slots naming its expert.
// A warp whose slot is not the lowest of that mask returns: the lowest slot
// leads. The leader takes the mask's slots G at a time in ascending order,
// loads and decodes each block of its two rows once for the G slots, and
// applies it to each slot's activation.
//
// Exactness. Each slot's sum is `moe_slots_wide`'s, operand for operand: its
// lane's blocks j = lane, lane + 32, ... ascending; each block's 24 fused
// products in `tetra48_dot`'s order; `(a * gscale) * invnorm` added as
// `tetra48_dot_reg` returns it; the warp sum, the tail and the binary16
// rounding. Only where the decoded values come from changes, as in
// `moe_shared_wide`. The output layout is `moe_slots_wide`'s, every slot
// written once by its leader, so `moe_union_combine` follows down unchanged.
//
// The host owes `nsel <= 64`, rows of `d_in % 4 == 0` floats starting on 16
// bytes, `d_out` even, and a grid of ceil(nmat * nsel * d_out / 16) blocks of
// 256 threads. Every return below is warp-uniform: the mask is a ballot.

// The lowest set bit of a nonzero mask.
__device__ __forceinline__ u32 lead_low(unsigned long long m)
{
    const u32 lo = (u32)m;
    return lo != 0u ? (u32)(__ffs((int)lo) - 1) : 32u + (u32)(__ffs((int)(u32)(m >> 32)) - 1);
}

template <u32 G>
__device__ __forceinline__ void moe_lead_body(const MoePtr* __restrict__ ptr,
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
                                              u32 nsel,
                                              u32 mat0,
                                              u32 nmat)
{
    const u32 lane = threadIdx.x & 31u;
    const u32 g = 2u * ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const u32 per_mat = nsel * d_out;
    if (g >= nmat * per_mat) { return; }
    const u32 mi = g / per_mat;
    const u32 kk = (g - mi * per_mat) / d_out;
    const u32 row = g - mi * per_mat - kk * d_out;
    const u32 e = sel[kk];
    const bool h0 = lane < nsel && sel[lane] == e;
    const bool h1 = lane + 32u < nsel && sel[lane + 32u] == e;
    unsigned long long left = (unsigned long long)__ballot_sync(0xffffffffu, h0)
                            | ((unsigned long long)__ballot_sync(0xffffffffu, h1) << 32);
    // Another slot leads this expert: its warp writes this slot's rows.
    if (lead_low(left) != kk) { return; }
    const u32 mat = mat0 + mi;
    const MoePtr* o = ptr + e;
    const u32* w0 = o->words[mat] + row * row_stride_u32;
    const u32* w1 = w0 + row_stride_u32;
    const float* gscale = o->gscale[mat];
    const unsigned long long din = (unsigned long long)nblocks * LLVQ_DIM + tail_w;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    while (left != 0ull) {
        // The next G slots of the mask, ascending; past the last, slot 0 of
        // the group again, never computed nor written.
        u32 slot[G];
        slot[0] = lead_low(left);
        left &= left - 1ull;
        u32 cnt = 1u;
#pragma unroll
        for (u32 p = 1u; p < G; ++p) {
            slot[p] = left != 0ull ? lead_low(left) : slot[0];
            cnt += left != 0ull ? 1u : 0u;
            left &= left - 1ull;
        }
        float acc0[G], acc1[G];
#pragma unroll
        for (u32 p = 0u; p < G; ++p) {
            acc0[p] = 0.0f;
            acc1[p] = 0.0f;
        }
        for (u32 j = lane; j < nblocks; j += 32u) {
            u32 lo0, hi0, lo1, hi1;
            f1r_load(w0, j, lo0, hi0);
            f1r_load(w1, j, lo1, hi1);
            u32 q0[6], q1[6];
            f1r_v3_quads(lo0, hi0, tab, q0);
            f1r_v3_quads(lo1, hi1, tab, q1);
            const float gs0 = gscale[(hi0 >> 15) & 1u];
            const float iv0 = invnorm[(tetra48_n2(q0) >> 4) & (TETRA48_SHELLS - 1u)];
            const float gs1 = gscale[(hi1 >> 15) & 1u];
            const float iv1 = invnorm[(tetra48_n2(q1) >> 4) & (TETRA48_SHELLS - 1u)];
#pragma unroll
            for (u32 p = 0u; p < G; ++p) {
                if (p < cnt) {
                    float xr[24];
                    x24_load(xall + (unsigned long long)slot[p] * din + (unsigned long long)j * LLVQ_DIM, xr);
                    float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                    for (u32 i = 0; i < 6u; ++i) {
#pragma unroll
                        for (u32 jj = 0; jj < 4u; ++jj) {
                            a0 = __fmaf_rn(f1r_v3_float(q0[i], jj), xr[TETRA48_ORDER[4u * i + jj]], a0);
                            a1 = __fmaf_rn(f1r_v3_float(q1[i], jj), xr[TETRA48_ORDER[4u * i + jj]], a1);
                        }
                    }
                    acc0[p] += a0 * gs0 * iv0;
                    acc1[p] += a1 * gs1 * iv1;
                }
            }
        }
#pragma unroll
        for (u32 p = 0u; p < G; ++p) {
            if (p < cnt) {
                acc0[p] = warp_sum(acc0[p]);
                acc1[p] = warp_sum(acc1[p]);
            }
        }
        if (lane == 0u) {
            const float* rscale = o->rscale[mat];
            const unsigned short* tail = o->tail[mat];
#pragma unroll
            for (u32 p = 0u; p < G; ++p) {
                if (p < cnt) {
                    const float* x = xall + (unsigned long long)slot[p] * din;
                    const unsigned long long yo = ((unsigned long long)mi * nsel + slot[p]) * d_out + row;
                    const float tv0 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row, tail_w);
                    y[yo] = rot_h2f(f2h(acc0[p] * rscale[row] + tv0));
                    const float tv1 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row + 1u, tail_w);
                    y[yo + 1u] = rot_h2f(f2h(acc1[p] * rscale[row + 1u] + tv1));
                }
            }
        }
    }
}

// The arguments of `moe_slots_wide`, `sel` the flat ids [nsel] (the weights
// unread). G = 2 for passes of two rows, 4 above: the host picks.
extern "C" __global__ void moe_lead_wide2(const MoePtr* __restrict__ ptr,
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
                                          u32 nsel,
                                          u32 mat0,
                                          u32 nmat)
{
    moe_lead_body<2u>(ptr, sel, row_stride_u32, rows, prefixes, branches, suffixes, invnorm, xall, y, nblocks, tail_w,
                      d_out, nsel, mat0, nmat);
}

extern "C" __global__ void moe_lead_wide4(const MoePtr* __restrict__ ptr,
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
                                          u32 nsel,
                                          u32 mat0,
                                          u32 nmat)
{
    moe_lead_body<4u>(ptr, sel, row_stride_u32, rows, prefixes, branches, suffixes, invnorm, xall, y, nblocks, tail_w,
                      d_out, nsel, mat0, nmat);
}
