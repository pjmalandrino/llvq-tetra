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

// ---------------------------------------------------------------------------
// The union of the experts of T rows (the lever after fT): each expert the T
// rows route to is read once, its words decoded once and applied to every
// slot that names it. Each slot's sum keeps the served order: one lane takes
// the served lane's blocks (j = lane, lane + 32, ... in tiles of TILE_BLOCKS,
// a multiple of 32), each block's 24 products in `tetra48_dot`'s order,
// `(a * gscale) * invnorm` added as `tetra48_dot_rows` adds it, the served
// warp sum, the served tail and rounding. Down writes each slot's rounded row;
// `moe_union_combine` then sums each row's k slots in ascending slot order
// from +0, as `moe_tetra_down` does. The activation is read from global
// memory where the served kernel stages it in shared memory: the same values,
// six 16-byte loads a block since 2026-12-12 (24 four-byte loads before).

// Block j of an activation row (24 floats) into registers, six 16-byte loads
// (the wide kernels' header below says why). The row starts on 16 bytes.
__device__ __forceinline__ void x24_load(const float* __restrict__ xb, float xr[24])
{
    const float4* __restrict__ p = reinterpret_cast<const float4*>(xb);
#pragma unroll
    for (u32 i = 0; i < 6u; ++i) {
        const float4 v = p[i];
        xr[4u * i] = v.x;
        xr[4u * i + 1u] = v.y;
        xr[4u * i + 2u] = v.z;
        xr[4u * i + 3u] = v.w;
    }
}

#define UNION_MAX_ROWS 8u
#define UNION_W (2u + UNION_MAX_ROWS)

// One thread. tab[0] = the union's size; entry u at 1 + u * UNION_W: the
// expert, the count of slots naming it, then those slots ascending. Experts
// in order of first appearance in the flat routing `ids` [nsel].
extern "C" __global__ void moe_union_build(const u32* __restrict__ ids, u32 nsel, u32* __restrict__ tab)
{
    if (blockIdx.x != 0u || threadIdx.x != 0u) { return; }
    u32 nu = 0u;
    for (u32 r = 0u; r < nsel; ++r) {
        const u32 e = ids[r];
        u32 u = 0u;
        while (u < nu && tab[1u + u * UNION_W] != e) { ++u; }
        u32* ent = tab + 1u + u * UNION_W;
        if (u == nu) {
            ent[0] = e;
            ent[1] = 0u;
            ++nu;
        }
        if (ent[1] < UNION_MAX_ROWS) {
            ent[2u + ent[1]] = r;
            ent[1] += 1u;
        }
    }
    tab[0] = nu;
}

// One warp an output row of one matrix of one union expert, for every slot
// naming it: the dot of each slot's activation row (`xall` + slot * d_in) with
// the decoded row, `acc[p] * rscale + tail` rounded through binary16, written
// at `y[(mat_base + slot) * d_out + row]`.
__device__ __forceinline__ void moe_union_row(const MoePtr* __restrict__ o,
                                              u32 mat,
                                              const u32* __restrict__ ent,
                                              u32 row,
                                              u32 row_stride_u32,
                                              const F1rTables& tab,
                                              const float* __restrict__ invnorm,
                                              const float* __restrict__ xall,
                                              float* __restrict__ y,
                                              u32 y_base,
                                              u32 nblocks,
                                              u32 tail_w,
                                              u32 d_out)
{
    const u32 lane = threadIdx.x & 31u;
    const u32* wrow = o->words[mat] + row * row_stride_u32;
    const float* gscale = o->gscale[mat];
    const float* rscale = o->rscale[mat];
    const unsigned short* tail = o->tail[mat];
    const u32 cnt = ent[1];
    const unsigned long long din = (unsigned long long)nblocks * LLVQ_DIM + tail_w;
    const float* xp[UNION_MAX_ROWS];
    float acc[UNION_MAX_ROWS];
#pragma unroll
    for (u32 p = 0u; p < UNION_MAX_ROWS; ++p) {
        xp[p] = xall + (unsigned long long)ent[2u + (p < cnt ? p : 0u)] * din;
        acc[p] = 0.0f;
    }
    const u32 ntiles = (nblocks + TILE_BLOCKS - 1u) / TILE_BLOCKS;
    for (u32 t = 0; t < ntiles; ++t) {
        const u32 jlo = t * TILE_BLOCKS;
        const u32 jhi = jlo + TILE_BLOCKS < nblocks ? jlo + TILE_BLOCKS : nblocks;
        for (u32 j = jlo + lane; j < jhi; j += 32u) {
            u32 lo, hi16;
            f1r_load(wrow, j, lo, hi16);
            u32 q[6];
            f1r_v3_quads(lo, hi16, tab, q);
            const u32 m = (tetra48_n2(q) >> 4) & (TETRA48_SHELLS - 1u);
            const u32 g = (hi16 >> 15) & 1u;
            const float gs = gscale[g];
            const float iv = invnorm[m];
#pragma unroll
            for (u32 p = 0u; p < UNION_MAX_ROWS; ++p) {
                if (p < cnt) {
                    float xb[24];
                    x24_load(xp[p] + (unsigned long long)j * LLVQ_DIM, xb);
                    float a = 0.0f;
#pragma unroll
                    for (u32 i = 0; i < 6u; ++i) {
#pragma unroll
                        for (u32 jj = 0; jj < 4u; ++jj) {
                            a = __fmaf_rn(f1r_v3_float(q[i], jj), xb[TETRA48_ORDER[4u * i + jj]], a);
                        }
                    }
                    acc[p] += a * gs * iv;
                }
            }
        }
    }
#pragma unroll
    for (u32 p = 0u; p < UNION_MAX_ROWS; ++p) {
        if (p < cnt) { acc[p] = warp_sum(acc[p]); }
    }
    if (lane == 0u) {
        for (u32 p = 0u; p < cnt; ++p) {
            const float tv = tail_dot_h(tail, xp[p] + (unsigned long long)nblocks * LLVQ_DIM, row, tail_w);
            y[((unsigned long long)y_base + ent[2u + p]) * d_out + row] = rot_h2f(f2h(acc[p] * rscale[row] + tv));
        }
    }
}

// Gate and up of the union: warp g = (mat, u, row) over 2 * nsel * d_out, as
// `moe_tetra_gu` over its slots; a warp past the union's size returns. `y`
// [2, nsel, d_out], the served flat layout: every slot written once.
extern "C" __global__ void moe_union_gu(const MoePtr* __restrict__ ptr,
                                        const u32* __restrict__ utab,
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
    const u32 g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const u32 per_mat = nsel * d_out;
    const u32 mat = g / per_mat;
    const u32 u = (g - mat * per_mat) / d_out;
    const u32 row = g - mat * per_mat - u * d_out;
    if (mat >= 2u || u >= utab[0]) { return; }
    const u32* ent = utab + 1u + u * UNION_W;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    moe_union_row(ptr + ent[0], mat, ent, row, row_stride_u32, tab, invnorm, xall, y, mat * nsel, nblocks, tail_w, d_out);
}

// Down of the union: warp g = (u, row) over nsel * d_out. `yd` [nsel, d_out]:
// each slot's rounded down row, before its routing weight.
extern "C" __global__ void moe_union_down(const MoePtr* __restrict__ ptr,
                                          const u32* __restrict__ utab,
                                          u32 row_stride_u32,
                                          const u32* __restrict__ rows,
                                          const unsigned char* __restrict__ prefixes,
                                          const unsigned short* __restrict__ branches,
                                          const unsigned char* __restrict__ suffixes,
                                          const float* __restrict__ invnorm,
                                          const float* __restrict__ xall,
                                          float* __restrict__ yd,
                                          u32 nblocks,
                                          u32 tail_w,
                                          u32 d_out,
                                          u32 nsel)
{
    const u32 g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const u32 u = g / d_out;
    const u32 row = g - u * d_out;
    if (u >= nsel || u >= utab[0]) { return; }
    const u32* ent = utab + 1u + u * UNION_W;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    moe_union_row(ptr + ent[0], 2u, ent, row, row_stride_u32, tab, invnorm, xall, yd, 0u, nblocks, tail_w, d_out);
}

// Each row's k slots, weighted and summed in ascending slot order from +0:
// `moe_tetra_down`'s two rounded operations. `sel_rows`: row t's [ids k |
// weights k] at t * 2k. One thread an output value.
extern "C" __global__ void moe_union_combine(const float* __restrict__ yd,
                                             const u32* __restrict__ sel_rows,
                                             float* __restrict__ y,
                                             u32 kk,
                                             u32 d_out,
                                             u32 nrows)
{
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows * d_out) { return; }
    const u32 t = i / d_out;
    const u32 row = i - t * d_out;
    const u32* s = sel_rows + 2ull * kk * t;
    float out = 0.0f;
    for (u32 j = 0u; j < kk; ++j) {
        const float w = __uint_as_float(s[kk + j]);
        out = __fadd_rn(out, __fmul_rn(yd[((unsigned long long)t * kk + j) * d_out + row], w));
    }
    y[i] = out;
}

// ---------------------------------------------------------------------------
// The wide rows kernels (2026-12-12). The census of the L4 (job
// 6b1c83a5cc12545d65635ba8) put gate-up and down of four rows at 3.8 and 3.5
// times one row's. The served kernels stage the activation tile by tile
// behind two barriers and walk the experts of a row one after the other, and
// a block's shared footprint is what their occupancy pays for. Here a warp
// owns two output rows of one matrix of one slot, as `moe_tetra_gu2` does,
// over every slot of the T rows in one launch; down writes each slot's rounded
// row and `moe_union_combine` adds each row's k slots in ascending slot order
// from +0, the served sum. No shared memory, no barrier, so the grid is sized
// to the slots and a block holds 8 warps whatever T is.
//
// The activation block j of a slot is read as six 16-byte loads into
// registers, not 24 four-byte loads: lanes 96 bytes apart made each four-byte
// load touch 32 sectors for 128 useful bytes, which is what bound the union
// kernels (the arm u1, one row and no expert shared, cost 0.29 decode steps
// more than f1). Each lane's sum still runs over its blocks j = lane,
// lane + 32, ... in ascending order, the served order for every tile that is a
// multiple of 32 blocks; each block's 24 products in `tetra48_dot`'s order;
// the same scales, warp sum, tail and rounding. The host owes rows of
// `d_in % 4 == 0` floats starting on 16 bytes, and `d_out` a multiple of 16.

// `tetra48_dot` on a block held in registers: the same quads, the same 24
// fused products in the same order, `acc * gscale[g] * invnorm[m]` as it
// returns it.
__device__ __forceinline__ float tetra48_dot_reg(u32 lo,
                                                 u32 hi16,
                                                 const F1rTables& t,
                                                 const float xr[24],
                                                 const float* __restrict__ gscale,
                                                 const float* __restrict__ invnorm)
{
    u32 q[6];
    f1r_v3_quads(lo, hi16, t, q);
    float acc = 0.0f;
#pragma unroll
    for (u32 i = 0; i < 6u; ++i) {
#pragma unroll
        for (u32 j = 0; j < 4u; ++j) {
            acc = __fmaf_rn(f1r_v3_float(q[i], j), xr[TETRA48_ORDER[4u * i + j]], acc);
        }
    }
    u32 m = (tetra48_n2(q) >> 4) & (TETRA48_SHELLS - 1u);
    u32 g = (hi16 >> 15) & 1u;
    return acc * gscale[g] * invnorm[m];
}

// Matrices `mat0 .. mat0 + nmat` of every slot of `sel` (ids [nsel], the
// weights unread): warp w computes rows `row`, `row + 1` of matrix
// `mat0 + mi` of slot `kk`, g = 2 w = (mi * nsel + kk) * d_out + row, and
// stores y[g], y[g + 1], each `tv_tetra48_h`'s binary16 widened. Gate and up
// (mat0 0, nmat 2) give the served flat layout [2, nsel, d_out]; down (mat0 2,
// nmat 1) gives [nsel, d_out], each slot's row before its routing weight.
// Grid: ceil(nmat * nsel * d_out / 16) blocks of 256 threads; d_out even.
extern "C" __global__ void moe_slots_wide(const MoePtr* __restrict__ ptr,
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
    // No barrier below: a warp past the last pair of rows may leave.
    if (g >= nmat * per_mat) { return; }
    const u32 mi = g / per_mat;
    const u32 kk = (g - mi * per_mat) / d_out;
    const u32 row = g - mi * per_mat - kk * d_out;
    const u32 mat = mat0 + mi;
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
        float xr[24];
        x24_load(x + j * LLVQ_DIM, xr);
        acc0 += tetra48_dot_reg(lo0, hi0, tab, xr, gscale, invnorm);
        acc1 += tetra48_dot_reg(lo1, hi1, tab, xr, gscale, invnorm);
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

// ---------------------------------------------------------------------------
// The wide kernels with each expert of the rows' union read once
// (2026-12-12). At four rows gate-up and down cost 3.0 and 2.8 times one
// row's on the L4 (job 6b1c92f5cc12545d656396e3): every slot reads and
// decodes its expert's words, and consecutive positions share experts. Here a
// warp owns two output rows of one matrix of one union entry
// (`moe_union_build`'s table): it loads and decodes each block of those two
// rows once and applies it to the activation of every slot naming the
// expert, up to UNION_MAX_ROWS. Each slot's sum is `moe_slots_wide`'s: its
// lane's blocks in ascending order, each block's 24 fused products in
// `tetra48_dot`'s order, `(a * gscale) * invnorm` added, the warp sum, the
// tail and the binary16 rounding; only where the decoded values come from
// changes. The output layout is `moe_slots_wide`'s, every slot written once,
// so `moe_union_combine` follows down unchanged.
// Grid: ceil(nmat * nsel * d_out / 16) blocks of 256 threads (the union is at
// most nsel entries; a warp past it returns); d_out even.
extern "C" __global__ void moe_shared_wide(const MoePtr* __restrict__ ptr,
                                           const u32* __restrict__ utab,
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
    const u32 u = (g - mi * per_mat) / d_out;
    const u32 row = g - mi * per_mat - u * d_out;
    // No barrier below: a warp past the union's last entry may leave.
    if (u >= utab[0]) { return; }
    const u32* ent = utab + 1u + u * UNION_W;
    const u32 cnt = ent[1];
    const u32 mat = mat0 + mi;
    const MoePtr* o = ptr + ent[0];
    const u32* w0 = o->words[mat] + row * row_stride_u32;
    const u32* w1 = o->words[mat] + (row + 1u) * row_stride_u32;
    const float* gscale = o->gscale[mat];
    const unsigned long long din = (unsigned long long)nblocks * LLVQ_DIM + tail_w;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    u32 slot[UNION_MAX_ROWS];
    float acc0[UNION_MAX_ROWS], acc1[UNION_MAX_ROWS];
#pragma unroll
    for (u32 p = 0u; p < UNION_MAX_ROWS; ++p) {
        slot[p] = ent[2u + (p < cnt ? p : 0u)];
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
        for (u32 p = 0u; p < UNION_MAX_ROWS; ++p) {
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
    for (u32 p = 0u; p < UNION_MAX_ROWS; ++p) {
        if (p < cnt) {
            acc0[p] = warp_sum(acc0[p]);
            acc1[p] = warp_sum(acc1[p]);
        }
    }
    if (lane == 0u) {
        const float* rscale = o->rscale[mat];
        const unsigned short* tail = o->tail[mat];
        for (u32 p = 0u; p < cnt; ++p) {
            const float* x = xall + (unsigned long long)slot[p] * din;
            const unsigned long long yo = ((unsigned long long)mi * nsel + slot[p]) * d_out + row;
            const float tv0 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row, tail_w);
            y[yo] = rot_h2f(f2h(acc0[p] * rscale[row] + tv0));
            const float tv1 = tail_dot_h(tail, x + nblocks * LLVQ_DIM, row + 1u, tail_w);
            y[yo + 1u] = rot_h2f(f2h(acc1[p] * rscale[row + 1u] + tv1));
        }
    }
}
