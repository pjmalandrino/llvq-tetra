//! Wave 2 of the Inkling 2 Mini throughput plan, item D3: the routed experts of a layer in one placement heap,
//! and one decoded token through them in four launches. One file because the slab's layout, its MSL offset
//! record and the launches that index it are one contract.

use std::sync::Arc;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::Buffer;

use super::launch::{GROUP, LANES};
use super::types::{HostProj, MetalRuntime, MetalTetraProj};
use super::{MetalRotation, SERVED_TETRA};

// ---------------------------------------------------------------------------
// Wave 2 of the Inkling 2 Mini throughput plan, item D3: the routed experts
// of one decoded token in four launches.
//
// The layout. Every record of a layer's experts (Tetra48 words, gain scales,
// row scales, tails, rotation sign bits and odd blocks) sits in ONE Metal
// placement heap, outside candle's pool. Two kinds of buffers alias it:
//   - one slab buffer over the whole heap, which the new kernels index with
//     the per-expert offsets of a small table (`MoeExpertOff` in the MSL);
//   - one buffer per record, at the record's offset, which is what a
//     `MetalTetraProj` or a `MetalRotation` holds, so the one-expert-at-a-time
//     path reads the same bytes through the served host ops, unchanged.
// One copy of the bytes, at a 256-byte alignment a record
// (`heapBufferSizeAndAlignWithLength`, measured on the M3 Max).
//
// The four launches, each reading the routed ids and weights from one small
// device buffer (`sel`: ids ascending, then the weights' f32 bits):
//   a. `moe_rot_metal`: the input rotation of the selected experts, one
//      threadgroup an expert, the body of `rot_apply_rows_metal`;
//   b. `moe_tetra_gu_metal`: gate and up of the selected experts, one
//      simdgroup a row, the body of the served `tv_tetra48_metal_lut`;
//   c. `moe_rot_metal` again, on the activation, into the basis of `down`;
//   d. `moe_tetra_down_metal`: down of each selected expert, the same body,
//      each row times its routing weight and summed in ascending expert
//      order in f32, from +0, with the two roundings of the separate
//      `mul` and `add` (the unit compiles under `fp contract(off)`).
// The activation between b and c stays the caller's (candle ops), so its
// bits are candle's.
//
// The new text is appended to a shipped unit and compiled as a library of its
// own (`source_of`), as wave 1 did, so no served pipeline changes source.
// ---------------------------------------------------------------------------

/// The per-expert offset record both new libraries read. 16 `u32`, offsets
/// from the slab base in 4-byte words, tails in 2-byte halves.
macro_rules! moe_off_msl {
    () => {
        r#"
// ---------------------------------------------------------------------------
// Plan item D3: where one expert's records sit in its layer's slab.
// ---------------------------------------------------------------------------
struct MoeExpertOff {
    uint words[3];
    uint rscale[3];
    uint gscale[3];
    uint tail[3];
    uint sign_in;
    uint small_in;
    uint sign_down;
    uint small_down;
};
"#
    };
}
pub(super) use moe_off_msl;

/// `rot_apply_rows_metal` with the sign bits and the odd block of each row
/// taken from the routed expert of that row.
macro_rules! moe_rot_msl {
    () => {
        r#"
// moe_rot_metal: one threadgroup a selected expert, the stages of
// rot_apply_rows_metal. `which` 0 reads the expert's input rotation, 1 its
// down rotation. `row_stride` 0 rotates the same input row for every expert.
kernel void moe_rot_metal(const device ushort*       xin        [[buffer(0)]],
                          const device uint*         slab       [[buffer(1)]],
                          const device float*        slabf      [[buffer(2)]],
                          const device MoeExpertOff* off        [[buffer(3)]],
                          const device uint*         sel        [[buffer(4)]],
                          device float*              xout       [[buffer(5)]],
                          device float*              scratch    [[buffer(6)]],
                          constant uint&             n          [[buffer(7)]],
                          constant uint&             m          [[buffer(8)]],
                          constant uint&             k          [[buffer(9)]],
                          constant float&            inv        [[buffer(10)]],
                          constant uint&             x_off      [[buffer(11)]],
                          constant uint&             row_stride [[buffer(12)]],
                          constant uint&             which      [[buffer(13)]],
                          uint tid      [[thread_position_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]],
                          uint r        [[threadgroup_position_in_grid]])
{
    MoeExpertOff o = off[sel[r]];
    const device uint* signbits = slab + (which == 0u ? o.sign_in : o.sign_down);
    const device float* small = slabf + (which == 0u ? o.small_in : o.small_down);
    device float* s = scratch + (ulong)r * (ulong)n;

    rot_load(xin, signbits, s, n, x_off + r * row_stride, tid, nthreads);
    threadgroup_barrier(mem_flags::mem_device);

    for (uint len = 1u; len < m; len <<= 1) {
        rot_wht_step(s, n, len, tid, nthreads);
        threadgroup_barrier(mem_flags::mem_device);
    }

    device float* out = xout + (ulong)r * (ulong)n;
    if (k == 1u) {
        rot_scale_out(s, out, n, inv, tid, nthreads);
    } else {
        rot_mix(s, small, out, m, k, inv, tid, nthreads);
    }
}

// Lever x_perm (night of 2026-12-11): position e of each 24-value block of the
// first `nperm` values written at MOE_PERM_INV[e], so the dot reads a block's
// values in TETRA48_ORDER with contiguous loads. The same floats, elsewhere.
constant uchar MOE_PERM_INV[24] = {
    0, 1, 2, 3, 4, 16, 8, 5, 17, 18, 6, 9, 7, 10, 11, 19, 12, 13, 14, 15, 20, 21, 22, 23,
};

inline uint moe_perm(uint i, uint nperm)
{
    return i < nperm ? (i / 24u) * 24u + MOE_PERM_INV[i % 24u] : i;
}

kernel void moe_rot_perm_metal(const device ushort*       xin        [[buffer(0)]],
                               const device uint*         slab       [[buffer(1)]],
                               const device float*        slabf      [[buffer(2)]],
                               const device MoeExpertOff* off        [[buffer(3)]],
                               const device uint*         sel        [[buffer(4)]],
                               device float*              xout       [[buffer(5)]],
                               device float*              scratch    [[buffer(6)]],
                               constant uint&             n          [[buffer(7)]],
                               constant uint&             m          [[buffer(8)]],
                               constant uint&             k          [[buffer(9)]],
                               constant float&            inv        [[buffer(10)]],
                               constant uint&             x_off      [[buffer(11)]],
                               constant uint&             row_stride [[buffer(12)]],
                               constant uint&             which      [[buffer(13)]],
                               constant uint&             nperm      [[buffer(14)]],
                               uint tid      [[thread_position_in_threadgroup]],
                               uint nthreads [[threads_per_threadgroup]],
                               uint r        [[threadgroup_position_in_grid]])
{
    MoeExpertOff o = off[sel[r]];
    const device uint* signbits = slab + (which == 0u ? o.sign_in : o.sign_down);
    const device float* small = slabf + (which == 0u ? o.small_in : o.small_down);
    device float* s = scratch + (ulong)r * (ulong)n;

    rot_load(xin, signbits, s, n, x_off + r * row_stride, tid, nthreads);
    threadgroup_barrier(mem_flags::mem_device);

    for (uint len = 1u; len < m; len <<= 1) {
        rot_wht_step(s, n, len, tid, nthreads);
        threadgroup_barrier(mem_flags::mem_device);
    }

    device float* out = xout + (ulong)r * (ulong)n;
    if (k == 1u) {
        for (uint i = tid; i < n; i += nthreads) out[moe_perm(i, nperm)] = s[i] * inv;
    } else {
        // rot_mix with the permuted write.
        for (uint j = tid; j < m; j += nthreads) {
            float col[LLVQ_ROT_KMAX];
#pragma clang loop unroll(full)
            for (uint t = 0u; t < LLVQ_ROT_KMAX; ++t) {
                uint src = (t < k ? t : 0u) * m + j;
                col[t] = t < k ? s[src] * inv : 0.0f;
            }
            for (uint g = 0u; g < k; ++g) {
                float acc = 0.0f;
#pragma clang loop unroll(full)
                for (uint t = 0u; t < LLVQ_ROT_KMAX; ++t)
                    acc = fma(small[g * LLVQ_ROT_KMAX + t], col[t], acc);
                out[moe_perm(g * m + j, nperm)] = acc;
            }
        }
    }
}
"#
    };
}

/// Gate and up, then down with the weighted sum: the body of the served
/// `tv_tetra48_metal_lut`, one output row a simdgroup, its pointers taken
/// from the routed expert.
macro_rules! moe_tetra_msl {
    () => {
        r#"
// moe_tetra_gu_metal: gate (mat 0) and up (mat 1) of every selected expert.
// Simdgroup g computes row `row` of matrix `mat` of selected expert `kk`,
// g = (mat * nsel + kk) * d_out + row, and stores it at y[g], so the output
// is [2, nsel, d_out]. d_out is a multiple of 8, so the 8 simdgroups of a
// threadgroup share one expert and one activation row, which is what the
// staging needs.
kernel void moe_tetra_gu_metal(const device uint*         slab           [[buffer(0)]],
                               const device float*        slabf          [[buffer(1)]],
                               const device half*         slabh          [[buffer(2)]],
                               const device MoeExpertOff* off            [[buffer(3)]],
                               const device uint*         sel            [[buffer(4)]],
                               const device uint*         rows           [[buffer(5)]],
                               const device uchar*        prefixes       [[buffer(6)]],
                               const device ushort*       branches       [[buffer(7)]],
                               const device uchar*        suffixes       [[buffer(8)]],
                               const device float*        invnorm        [[buffer(9)]],
                               const device float*        xall           [[buffer(10)]],
                               device float*              y              [[buffer(11)]],
                               constant uint&             row_stride_u32 [[buffer(12)]],
                               constant uint&             nblocks        [[buffer(13)]],
                               constant uint&             tail_w         [[buffer(14)]],
                               constant uint&             d_out          [[buffer(15)]],
                               constant uint&             nsel           [[buffer(16)]],
                               threadgroup float*         xs             [[threadgroup(0)]],
                               uint tid  [[thread_position_in_threadgroup]],
                               uint gid  [[thread_position_in_grid]],
                               uint tgs  [[threads_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]])
{
    uint g = gid >> 5;
    uint per_mat = nsel * d_out;
    uint mat = g / per_mat;
    uint kk = (g - mat * per_mat) / d_out;
    uint row = g - mat * per_mat - kk * d_out;
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);

    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc = 0.0f;

    uint ntiles = (nblocks + LLVQ_TILE_BLOCKS - 1u) / LLVQ_TILE_BLOCKS;
    for (uint t = 0u; t < ntiles; ++t) {
        uint jlo = t * LLVQ_TILE_BLOCKS;
        uint jhi = min(jlo + LLVQ_TILE_BLOCKS, nblocks);
        uint n = (jhi - jlo) * 24u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += tgs) {
            xs[i] = x[jlo * 24u + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = jlo + lane; j < jhi; j += 32u) {
            uint lo, hi16;
            f1r_load(wrow, j, lo, hi16);
            acc += tetra48_dot_lut(lo, hi16, tab, xs + (j - jlo) * 24u, gscale, invnorm);
        }
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        float tv = 0.0f;
        const device float* xt = x + nblocks * 24u;
        for (uint i = 0u; i < tail_w; ++i) {
            tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
        }
        y[g] = fma(acc, rscale[row], tv);
    }
}

/// `+0.0f + p` with the IEEE sign rule spelled in integers: under fast math
/// the compiler may assume no signed zeros and drop a written `0.0f + p`,
/// which would hand back -0 where the separate `add` returns +0.
inline float moe_zero_plus(float p)
{
    return as_type<uint>(p) == 0x80000000u ? 0.0f : p;
}

// moe_tetra_down_metal: down (mat 2) of every selected expert, in ascending
// slot order, each row times its routing weight (the f32 bits at
// sel[nsel + kk]) and added to the running row, from +0. One simdgroup an
// output row; `nsel` is uniform, so every barrier is reached by every thread.
kernel void moe_tetra_down_metal(const device uint*         slab           [[buffer(0)]],
                                 const device float*        slabf          [[buffer(1)]],
                                 const device half*         slabh          [[buffer(2)]],
                                 const device MoeExpertOff* off            [[buffer(3)]],
                                 const device uint*         sel            [[buffer(4)]],
                                 const device uint*         rows           [[buffer(5)]],
                                 const device uchar*        prefixes       [[buffer(6)]],
                                 const device ushort*       branches       [[buffer(7)]],
                                 const device uchar*        suffixes       [[buffer(8)]],
                                 const device float*        invnorm        [[buffer(9)]],
                                 const device float*        xall           [[buffer(10)]],
                                 device float*              y              [[buffer(11)]],
                                 constant uint&             row_stride_u32 [[buffer(12)]],
                                 constant uint&             nblocks        [[buffer(13)]],
                                 constant uint&             tail_w         [[buffer(14)]],
                                 constant uint&             d_out          [[buffer(15)]],
                                 constant uint&             nsel           [[buffer(16)]],
                                 threadgroup float*         xs             [[threadgroup(0)]],
                                 uint tid  [[thread_position_in_threadgroup]],
                                 uint gid  [[thread_position_in_grid]],
                                 uint tgs  [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]])
{
    uint row = gid >> 5;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    uint ntiles = (nblocks + LLVQ_TILE_BLOCKS - 1u) / LLVQ_TILE_BLOCKS;
    float out = 0.0f;

    for (uint kk = 0u; kk < nsel; ++kk) {
        MoeExpertOff o = off[sel[kk]];
        const device uint* words = slab + o.words[2];
        const device float* gscale = slabf + o.gscale[2];
        const device float* rscale = slabf + o.rscale[2];
        const device half* tail = slabh + o.tail[2];
        const device float* x = xall + kk * (nblocks * 24u + tail_w);
        const device uint* wrow = words + row * row_stride_u32;
        float acc = 0.0f;

        for (uint t = 0u; t < ntiles; ++t) {
            uint jlo = t * LLVQ_TILE_BLOCKS;
            uint jhi = min(jlo + LLVQ_TILE_BLOCKS, nblocks);
            uint n = (jhi - jlo) * 24u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < n; i += tgs) {
                xs[i] = x[jlo * 24u + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = jlo + lane; j < jhi; j += 32u) {
                uint lo, hi16;
                f1r_load(wrow, j, lo, hi16);
                acc += tetra48_dot_lut(lo, hi16, tab, xs + (j - jlo) * 24u, gscale, invnorm);
            }
        }

        acc = warp_sum(acc);
        if (lane == 0u) {
            float tv = 0.0f;
            const device float* xt = x + nblocks * 24u;
            for (uint i = 0u; i < tail_w; ++i) {
                tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
            }
            float yv = fma(acc, rscale[row], tv);
            float p = yv * as_type<float>(sel[nsel + kk]);
            out = kk == 0u ? moe_zero_plus(p) : out + p;
        }
    }
    if (lane == 0u) {
        y[row] = out;
    }
}

/// `tetra48_dot_lut` reading its 24 activations from device memory: the
/// served function's text but the pointer's address space (the twin of
/// `tetra48_dot_lut_dev` in `llvq_tetra48_rows.metal`).
inline float moe_dot_lut_dev(uint lo,
                             uint hi16,
                             F1rTables t,
                             const device float* xb,
                             const device float* gscale,
                             const device float* invnorm)
{
    F1rV3Block b = f1r_v3_fetch(lo, hi16, t);
    uint cs[3] = { b.c1, b.c2, b.c3 };
    uint rs[3] = { b.row1, b.row2, b.row3 };
    float acc = 0.0f;
    float n2 = 0.0f;
    for (uint sec = 0u; sec < 3u; ++sec) {
        uint c = cs[sec];
        uint row = rs[sec];
        for (uint j = 0u; j < 8u; ++j) {
            uint o = b.p + 2u * ((c >> j) & 1u);
            uint rho = (row >> (4u * j)) & 15u;
            float v = F1R_VAL[(o << 4) | rho];
            n2 = fma(v, v, n2);
            acc = fma(v, xb[TETRA48_ORDER[sec * 8u + j]], acc);
        }
    }
    uint m = (uint(n2) >> 4) & (TETRA48_SHELLS - 1u);
    uint g = (hi16 >> 15) & 1u;
    return acc * gscale[g] * invnorm[m];
}

// moe_tetra_gu_dev_metal: moe_tetra_gu_metal with the activation read from
// device memory (the same floats, through moe_dot_lut_dev), no tile and no
// barrier. Each simdgroup computes the same row with the same lanes in the
// same order: the tile is a multiple of 32 blocks, so lane j's blocks come
// in the same sequence with or without it, and the butterfly is the same.
kernel void moe_tetra_gu_dev_metal(const device uint*         slab           [[buffer(0)]],
                                   const device float*        slabf          [[buffer(1)]],
                                   const device half*         slabh          [[buffer(2)]],
                                   const device MoeExpertOff* off            [[buffer(3)]],
                                   const device uint*         sel            [[buffer(4)]],
                                   const device uint*         rows           [[buffer(5)]],
                                   const device uchar*        prefixes       [[buffer(6)]],
                                   const device ushort*       branches       [[buffer(7)]],
                                   const device uchar*        suffixes       [[buffer(8)]],
                                   const device float*        invnorm        [[buffer(9)]],
                                   const device float*        xall           [[buffer(10)]],
                                   device float*              y              [[buffer(11)]],
                                   constant uint&             row_stride_u32 [[buffer(12)]],
                                   constant uint&             nblocks        [[buffer(13)]],
                                   constant uint&             tail_w         [[buffer(14)]],
                                   constant uint&             d_out          [[buffer(15)]],
                                   constant uint&             nsel           [[buffer(16)]],
                                   uint gid  [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]])
{
    uint g = gid >> 5;
    uint per_mat = nsel * d_out;
    uint mat = g / per_mat;
    uint kk = (g - mat * per_mat) / d_out;
    uint row = g - mat * per_mat - kk * d_out;
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo, hi16;
        f1r_load(wrow, j, lo, hi16);
        acc += moe_dot_lut_dev(lo, hi16, tab, x + j * 24u, gscale, invnorm);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        float tv = 0.0f;
        const device float* xt = x + nblocks * 24u;
        for (uint i = 0u; i < tail_w; ++i) {
            tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
        }
        y[g] = fma(acc, rscale[row], tv);
    }
}

// moe_tetra_down_sg_metal: moe_tetra_down_metal with the selected experts
// side by side. One threadgroup an output row, `nsel` simdgroups, simdgroup
// kk the row of slot kk's expert: the same lane order and butterfly as the
// served body, the activation read from device memory (the same floats), no
// tile and no barrier in the loop. Each slot's weighted product goes to
// threadgroup memory; lane 0 of simdgroup 0 adds them in ascending slot
// order from +0, the served kernel's sum.
kernel void moe_tetra_down_sg_metal(const device uint*         slab           [[buffer(0)]],
                                    const device float*        slabf          [[buffer(1)]],
                                    const device half*         slabh          [[buffer(2)]],
                                    const device MoeExpertOff* off            [[buffer(3)]],
                                    const device uint*         sel            [[buffer(4)]],
                                    const device uint*         rows           [[buffer(5)]],
                                    const device uchar*        prefixes       [[buffer(6)]],
                                    const device ushort*       branches       [[buffer(7)]],
                                    const device uchar*        suffixes       [[buffer(8)]],
                                    const device float*        invnorm        [[buffer(9)]],
                                    const device float*        xall           [[buffer(10)]],
                                    device float*              y              [[buffer(11)]],
                                    constant uint&             row_stride_u32 [[buffer(12)]],
                                    constant uint&             nblocks        [[buffer(13)]],
                                    constant uint&             tail_w         [[buffer(14)]],
                                    constant uint&             d_out          [[buffer(15)]],
                                    constant uint&             nsel           [[buffer(16)]],
                                    uint row  [[threadgroup_position_in_grid]],
                                    uint kk   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[32];
    F1rTables tab = { rows, prefixes, branches, suffixes };
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[2];
    const device float* gscale = slabf + o.gscale[2];
    const device float* rscale = slabf + o.rscale[2];
    const device half* tail = slabh + o.tail[2];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    float acc = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo, hi16;
        f1r_load(wrow, j, lo, hi16);
        acc += moe_dot_lut_dev(lo, hi16, tab, x + j * 24u, gscale, invnorm);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        float tv = 0.0f;
        const device float* xt = x + nblocks * 24u;
        for (uint i = 0u; i < tail_w; ++i) {
            tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
        }
        float yv = fma(acc, rscale[row], tv);
        part[kk] = yv * as_type<float>(sel[nsel + kk]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk == 0u && lane == 0u) {
        float out = moe_zero_plus(part[0]);
        for (uint i = 1u; i < nsel; ++i) {
            out = out + part[i];
        }
        y[row] = out;
    }
}
// moe_tetra_down_sg_rows_metal: moe_tetra_down_sg_metal for several rows of one
// call, each with its own `kper` slots. Threadgroup tg is row tg / d_out of the
// call and output row tg % d_out; slot s = row * kper + kk of the routing buffer
// (all ids, then all weights); the body and the sum are the served kernel's.
kernel void moe_tetra_down_sg_rows_metal(const device uint*         slab           [[buffer(0)]],
                                         const device float*        slabf          [[buffer(1)]],
                                         const device half*         slabh          [[buffer(2)]],
                                         const device MoeExpertOff* off            [[buffer(3)]],
                                         const device uint*         sel            [[buffer(4)]],
                                         const device uint*         rows           [[buffer(5)]],
                                         const device uchar*        prefixes       [[buffer(6)]],
                                         const device ushort*       branches       [[buffer(7)]],
                                         const device uchar*        suffixes       [[buffer(8)]],
                                         const device float*        invnorm        [[buffer(9)]],
                                         const device float*        xall           [[buffer(10)]],
                                         device float*              y              [[buffer(11)]],
                                         constant uint&             row_stride_u32 [[buffer(12)]],
                                         constant uint&             nblocks        [[buffer(13)]],
                                         constant uint&             tail_w         [[buffer(14)]],
                                         constant uint&             d_out          [[buffer(15)]],
                                         constant uint&             nsel           [[buffer(16)]],
                                         constant uint&             kper           [[buffer(17)]],
                                         uint tg   [[threadgroup_position_in_grid]],
                                         uint kk   [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[32];
    const uint call_row = tg / d_out;
    const uint row = tg - call_row * d_out;
    const uint s = call_row * kper + kk;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    MoeExpertOff o = off[sel[s]];
    const device uint* words = slab + o.words[2];
    const device float* gscale = slabf + o.gscale[2];
    const device float* rscale = slabf + o.rscale[2];
    const device half* tail = slabh + o.tail[2];
    const device float* x = xall + s * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    float acc = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo, hi16;
        f1r_load(wrow, j, lo, hi16);
        acc += moe_dot_lut_dev(lo, hi16, tab, x + j * 24u, gscale, invnorm);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        float tv = 0.0f;
        const device float* xt = x + nblocks * 24u;
        for (uint i = 0u; i < tail_w; ++i) {
            tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
        }
        float yv = fma(acc, rscale[row], tv);
        part[kk] = yv * as_type<float>(sel[nsel + s]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk == 0u && lane == 0u) {
        float out = moe_zero_plus(part[0]);
        for (uint i = 1u; i < kper; ++i) {
            out = out + part[i];
        }
        y[call_row * d_out + row] = out;
    }
}

// Two output rows a simdgroup for the several-row call (the form of lever gu_r2 of the
// one-row night branch, debit/inkling-mac-nuit-2026-12-11): moe_tetra_gu_metal's grid
// halved, each lane keeping two rows' loads and decodes in flight, the activation read
// from device memory; each row's sum is the served one (lanes j = lane, lane + 32, ...).
kernel void moe_tetra_gu_rows2_metal(const device uint*         slab           [[buffer(0)]],
                                     const device float*        slabf          [[buffer(1)]],
                                     const device half*         slabh          [[buffer(2)]],
                                     const device MoeExpertOff* off            [[buffer(3)]],
                                     const device uint*         sel            [[buffer(4)]],
                                     const device uint*         rows           [[buffer(5)]],
                                     const device uchar*        prefixes       [[buffer(6)]],
                                     const device ushort*       branches       [[buffer(7)]],
                                     const device uchar*        suffixes       [[buffer(8)]],
                                     const device float*        invnorm        [[buffer(9)]],
                                     const device float*        xall           [[buffer(10)]],
                                     device float*              y              [[buffer(11)]],
                                     constant uint&             row_stride_u32 [[buffer(12)]],
                                     constant uint&             nblocks        [[buffer(13)]],
                                     constant uint&             tail_w         [[buffer(14)]],
                                     constant uint&             d_out          [[buffer(15)]],
                                     constant uint&             nsel           [[buffer(16)]],
                                     uint gid  [[thread_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]])
{
    uint g = (gid >> 5) * 2u;
    uint per_mat = nsel * d_out;
    uint mat = g / per_mat;
    uint kk = (g - mat * per_mat) / d_out;
    uint row = g - mat * per_mat - kk * d_out;
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc[2];
    for (uint t = 0u; t < 2u; ++t) acc[t] = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo[2], hi16[2];
        for (uint t = 0u; t < 2u; ++t) f1r_load(wrow + t * row_stride_u32, j, lo[t], hi16[t]);
        for (uint t = 0u; t < 2u; ++t) acc[t] += moe_dot_lut_dev(lo[t], hi16[t], tab, x + j * 24u, gscale, invnorm);
    }
    for (uint t = 0u; t < 2u; ++t) acc[t] = warp_sum(acc[t]);
    if (lane == 0u) {
        const device float* xt = x + nblocks * 24u;
        for (uint t = 0u; t < 2u; ++t) {
            float tv = 0.0f;
            for (uint i = 0u; i < tail_w; ++i) {
                tv = fma(float(tail[(row + t) * tail_w + i]), xt[i], tv);
            }
            y[g + t] = fma(acc[t], rscale[row + t], tv);
        }
    }
}

// moe_tetra_down_sg_rows_metal with two output rows a threadgroup (the form of lever
// down_r2): threadgroup tg is call row tg / (d_out / 2), output rows 2 (tg % (d_out / 2))
// and the next; each slot's two sums the served ones, each row's slot sum in the served order.
kernel void moe_tetra_down_sg2_rows_metal(const device uint*         slab           [[buffer(0)]],
                                          const device float*        slabf          [[buffer(1)]],
                                          const device half*         slabh          [[buffer(2)]],
                                          const device MoeExpertOff* off            [[buffer(3)]],
                                          const device uint*         sel            [[buffer(4)]],
                                          const device uint*         rows           [[buffer(5)]],
                                          const device uchar*        prefixes       [[buffer(6)]],
                                          const device ushort*       branches       [[buffer(7)]],
                                          const device uchar*        suffixes       [[buffer(8)]],
                                          const device float*        invnorm        [[buffer(9)]],
                                          const device float*        xall           [[buffer(10)]],
                                          device float*              y              [[buffer(11)]],
                                          constant uint&             row_stride_u32 [[buffer(12)]],
                                          constant uint&             nblocks        [[buffer(13)]],
                                          constant uint&             tail_w         [[buffer(14)]],
                                          constant uint&             d_out          [[buffer(15)]],
                                          constant uint&             nsel           [[buffer(16)]],
                                          constant uint&             kper           [[buffer(17)]],
                                          uint tg   [[threadgroup_position_in_grid]],
                                          uint kk   [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2][32];
    const uint half_out = d_out / 2u;
    const uint call_row = tg / half_out;
    const uint r0 = 2u * (tg - call_row * half_out);
    const uint s = call_row * kper + kk;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    MoeExpertOff o = off[sel[s]];
    const device uint* words = slab + o.words[2];
    const device float* gscale = slabf + o.gscale[2];
    const device float* rscale = slabf + o.rscale[2];
    const device half* tail = slabh + o.tail[2];
    const device float* x = xall + s * (nblocks * 24u + tail_w);
    const device uint* w0 = words + r0 * row_stride_u32;
    const device uint* w1 = w0 + row_stride_u32;
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo0, hi0, lo1, hi1;
        f1r_load(w0, j, lo0, hi0);
        f1r_load(w1, j, lo1, hi1);
        a0 += moe_dot_lut_dev(lo0, hi0, tab, x + j * 24u, gscale, invnorm);
        a1 += moe_dot_lut_dev(lo1, hi1, tab, x + j * 24u, gscale, invnorm);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        const device float* xt = x + nblocks * 24u;
        float wgt = as_type<float>(sel[nsel + s]);
        float t0 = 0.0f;
        float t1 = 0.0f;
        for (uint i = 0u; i < tail_w; ++i) {
            t0 = fma(float(tail[r0 * tail_w + i]), xt[i], t0);
            t1 = fma(float(tail[(r0 + 1u) * tail_w + i]), xt[i], t1);
        }
        part[0][kk] = fma(a0, rscale[r0], t0) * wgt;
        part[1][kk] = fma(a1, rscale[r0 + 1u], t1) * wgt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk == 0u && lane < 2u) {
        float out = moe_zero_plus(part[lane][0]);
        for (uint i = 1u; i < kper; ++i) {
            out = out + part[lane][i];
        }
        y[call_row * d_out + r0 + lane] = out;
    }
}

// Expert-shared several-row products. The slots of one call that name the
// same expert share one read of its words: the slot of lowest index is the
// leader and computes every slot of that expert, the others return at once.
// Each slot's value keeps the served arithmetic: the same lane order over the
// blocks (j = lane, lane + 32, ...: the served tile is a multiple of 32), the
// same fma chain a block over the same 24 values, the same scale products and
// the same butterfly. At most 8 call rows, so at most 8 slots an expert.
inline uint moe_leader(const device uint* sel, uint kk, uint nsel, thread uint* slots)
{
    uint e = sel[kk];
    for (uint i = 0u; i < kk; ++i) {
        if (sel[i] == e) {
            return 0u;
        }
    }
    uint nm = 0u;
    for (uint i = kk; i < nsel && nm < 8u; ++i) {
        if (sel[i] == e) {
            slots[nm++] = i;
        }
    }
    return nm;
}

// moe_dot_lut_dev for `nm` activation rows at once: the block is decoded once.
inline void moe_dot_lut_multi(uint lo,
                              uint hi16,
                              F1rTables t,
                              const device float* xall,
                              uint xstride,
                              uint xoff,
                              thread const uint* slots,
                              uint nm,
                              const device float* gscale,
                              const device float* invnorm,
                              thread float* acc)
{
    F1rV3Block b = f1r_v3_fetch(lo, hi16, t);
    uint cs[3] = { b.c1, b.c2, b.c3 };
    uint rs[3] = { b.row1, b.row2, b.row3 };
    float v[24];
    float n2 = 0.0f;
    for (uint sec = 0u; sec < 3u; ++sec) {
        uint c = cs[sec];
        uint row = rs[sec];
        for (uint j = 0u; j < 8u; ++j) {
            uint o = b.p + 2u * ((c >> j) & 1u);
            uint rho = (row >> (4u * j)) & 15u;
            float w = F1R_VAL[(o << 4) | rho];
            n2 = fma(w, w, n2);
            v[sec * 8u + j] = w;
        }
    }
    uint m = (uint(n2) >> 4) & (TETRA48_SHELLS - 1u);
    uint g = (hi16 >> 15) & 1u;
    for (uint q = 0u; q < nm; ++q) {
        const device float* xb = xall + slots[q] * xstride + xoff;
        float a = 0.0f;
        for (uint i = 0u; i < 24u; ++i) {
            a = fma(v[i], xb[TETRA48_ORDER[i]], a);
        }
        float d = a * gscale[g] * invnorm[m];
        acc[q] += d;
    }
}

// moe_tetra_gu_metal with experts shared across the slots of a call: the
// same grid and output, y[(mat * nsel + slot) * d_out + row].
kernel void moe_tetra_gu_shared_metal(const device uint*         slab           [[buffer(0)]],
                                      const device float*        slabf          [[buffer(1)]],
                                      const device half*         slabh          [[buffer(2)]],
                                      const device MoeExpertOff* off            [[buffer(3)]],
                                      const device uint*         sel            [[buffer(4)]],
                                      const device uint*         rows           [[buffer(5)]],
                                      const device uchar*        prefixes       [[buffer(6)]],
                                      const device ushort*       branches       [[buffer(7)]],
                                      const device uchar*        suffixes       [[buffer(8)]],
                                      const device float*        invnorm        [[buffer(9)]],
                                      const device float*        xall           [[buffer(10)]],
                                      device float*              y              [[buffer(11)]],
                                      constant uint&             row_stride_u32 [[buffer(12)]],
                                      constant uint&             nblocks        [[buffer(13)]],
                                      constant uint&             tail_w         [[buffer(14)]],
                                      constant uint&             d_out          [[buffer(15)]],
                                      constant uint&             nsel           [[buffer(16)]],
                                      constant uint&             mat0           [[buffer(17)]],
                                      uint gid  [[thread_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]])
{
    uint g = gid >> 5;
    uint per_mat = nsel * d_out;
    uint mi = g / per_mat;
    uint kk = (g - mi * per_mat) / d_out;
    uint row = g - mi * per_mat - kk * d_out;
    uint mat = mat0 + mi;
    uint slots[8];
    uint nm = moe_leader(sel, kk, nsel, slots);
    if (nm == 0u) {
        return;
    }
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const uint xstride = nblocks * 24u + tail_w;
    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo, hi16;
        f1r_load(wrow, j, lo, hi16);
        moe_dot_lut_multi(lo, hi16, tab, xall, xstride, j * 24u, slots, nm, gscale, invnorm, acc);
    }
    for (uint q = 0u; q < nm; ++q) {
        float a = warp_sum(acc[q]);
        if (lane == 0u) {
            const device float* xt = xall + slots[q] * xstride + nblocks * 24u;
            float tv = 0.0f;
            for (uint i = 0u; i < tail_w; ++i) {
                tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
            }
            y[(mi * nsel + slots[q]) * d_out + row] = fma(a, rscale[row], tv);
        }
    }
}

// moe_tetra_gu_shared_metal in registers, two output rows a simdgroup (the r2 form). An expert
// appears at most once in a call row's kper slots, so the slots sharing slot kk's expert are one a
// call row at most: q indexes the call rows from kk's own, every array has a fixed size and every
// loop over it a fixed bound, so nothing spills to device memory. The leader is the slot whose
// expert no earlier call row names. Each slot's sums are the served ones: the same lane order over
// the blocks, the same fma chain a block over the same 24 values, the same scale products, the
// same butterfly and tail. Grid: nmat * nsel * d_out / 2 simdgroups.
kernel void moe_tetra_gu_shared2_metal(const device uint*         slab           [[buffer(0)]],
                                       const device float*        slabf          [[buffer(1)]],
                                       const device half*         slabh          [[buffer(2)]],
                                       const device MoeExpertOff* off            [[buffer(3)]],
                                       const device uint*         sel            [[buffer(4)]],
                                       const device uint*         rows           [[buffer(5)]],
                                       const device uchar*        prefixes       [[buffer(6)]],
                                       const device ushort*       branches       [[buffer(7)]],
                                       const device uchar*        suffixes       [[buffer(8)]],
                                       const device float*        invnorm        [[buffer(9)]],
                                       const device float*        xall           [[buffer(10)]],
                                       device float*              y              [[buffer(11)]],
                                       constant uint&             row_stride_u32 [[buffer(12)]],
                                       constant uint&             nblocks        [[buffer(13)]],
                                       constant uint&             tail_w         [[buffer(14)]],
                                       constant uint&             d_out          [[buffer(15)]],
                                       constant uint&             nsel           [[buffer(16)]],
                                       constant uint&             mat0           [[buffer(17)]],
                                       constant uint&             kper           [[buffer(18)]],
                                       uint gid  [[thread_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]])
{
    const uint half_out = d_out / 2u;
    uint g = gid >> 5;
    uint per_mat = nsel * half_out;
    uint mi = g / per_mat;
    uint kk = (g - mi * per_mat) / half_out;
    uint row = 2u * (g - mi * per_mat - kk * half_out);
    uint mat = mat0 + mi;
    const uint e = sel[kk];
    const uint crow = kk / kper;
    const uint calls = nsel / kper;
    for (uint i = 0u; i < crow * kper; ++i) {
        if (sel[i] == e) {
            return;
        }
    }
    uint sl[8];
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        sl[q] = 0xffffffffu;
        const uint r = crow + q;
        if (r < calls) {
            for (uint i = 0u; i < kper; ++i) {
                if (sel[r * kper + i] == e) {
                    sl[q] = r * kper + i;
                }
            }
        }
    }
    MoeExpertOff o = off[e];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const uint xstride = nblocks * 24u + tail_w;
    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc[2][8];
    #pragma unroll
    for (uint t = 0u; t < 2u; ++t) {
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) acc[t][q] = 0.0f;
    }
    for (uint j = lane; j < nblocks; j += 32u) {
        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            uint lo, hi16;
            f1r_load(wrow + t * row_stride_u32, j, lo, hi16);
            F1rV3Block b = f1r_v3_fetch(lo, hi16, tab);
            uint cs[3] = { b.c1, b.c2, b.c3 };
            uint rs[3] = { b.row1, b.row2, b.row3 };
            float v[24];
            float n2 = 0.0f;
            #pragma unroll
            for (uint sec = 0u; sec < 3u; ++sec) {
                #pragma unroll
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint oo = b.p + 2u * ((cs[sec] >> jj) & 1u);
                    uint rho = (rs[sec] >> (4u * jj)) & 15u;
                    float w = F1R_VAL[(oo << 4) | rho];
                    n2 = fma(w, w, n2);
                    v[sec * 8u + jj] = w;
                }
            }
            const float sc = gscale[(hi16 >> 15) & 1u];
            const float inv = invnorm[(uint(n2) >> 4) & (TETRA48_SHELLS - 1u)];
            #pragma unroll
            for (uint q = 0u; q < 8u; ++q) {
                if (sl[q] != 0xffffffffu) {
                    const device float* xb = xall + sl[q] * xstride + j * 24u;
                    float a = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 24u; ++i) {
                        a = fma(v[i], xb[TETRA48_ORDER[i]], a);
                    }
                    acc[t][q] += a * sc * inv;
                }
            }
        }
    }
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        if (sl[q] != 0xffffffffu) {
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                float a = warp_sum(acc[t][q]);
                if (lane == 0u) {
                    const device float* xt = xall + sl[q] * xstride + nblocks * 24u;
                    float tv = 0.0f;
                    for (uint i = 0u; i < tail_w; ++i) {
                        tv = fma(float(tail[(row + t) * tail_w + i]), xt[i], tv);
                    }
                    y[(mi * nsel + sl[q]) * d_out + row + t] = fma(a, rscale[row + t], tv);
                }
            }
        }
    }
}

// The weighted sum of moe_tetra_down_sg_rows_metal over per-slot down rows
// p[slot * d_out + row]: each product rounded, then added in slot order from +0.
kernel void moe_down_rows_sum_metal(const device float* p       [[buffer(0)]],
                                    const device uint*  sel     [[buffer(1)]],
                                    device float*       y       [[buffer(2)]],
                                    constant uint&      d_out   [[buffer(3)]],
                                    constant uint&      nsel    [[buffer(4)]],
                                    constant uint&      kper    [[buffer(5)]],
                                    constant uint&      total   [[buffer(6)]],
                                    uint gid [[thread_position_in_grid]])
{
    if (gid >= total) {
        return;
    }
    uint call_row = gid / d_out;
    uint row = gid - call_row * d_out;
    uint s0 = call_row * kper;
    float part = p[s0 * d_out + row] * as_type<float>(sel[nsel + s0]);
    float out = moe_zero_plus(part);
    for (uint i = 1u; i < kper; ++i) {
        float q = p[(s0 + i) * d_out + row] * as_type<float>(sel[nsel + s0 + i]);
        out = out + q;
    }
    y[call_row * d_out + row] = out;
}

// Lever x_perm: the dot, gate/up and down of the served one-row call on an
// activation written by moe_rot_perm_metal, a block's values in the order the
// dot reads them. The served text with `xb[TETRA48_ORDER[t]]` read as `xb[t]`.
inline float moe_dot_lut_devp(uint lo,
                             uint hi16,
                             F1rTables t,
                             const device float* xb,
                             const device float* gscale,
                             const device float* invnorm)
{
    F1rV3Block b = f1r_v3_fetch(lo, hi16, t);
    uint cs[3] = { b.c1, b.c2, b.c3 };
    uint rs[3] = { b.row1, b.row2, b.row3 };
    float acc = 0.0f;
    float n2 = 0.0f;
    for (uint sec = 0u; sec < 3u; ++sec) {
        uint c = cs[sec];
        uint row = rs[sec];
        for (uint j = 0u; j < 8u; ++j) {
            uint o = b.p + 2u * ((c >> j) & 1u);
            uint rho = (row >> (4u * j)) & 15u;
            float v = F1R_VAL[(o << 4) | rho];
            n2 = fma(v, v, n2);
            acc = fma(v, xb[sec * 8u + j], acc);
        }
    }
    uint m = (uint(n2) >> 4) & (TETRA48_SHELLS - 1u);
    uint g = (hi16 >> 15) & 1u;
    return acc * gscale[g] * invnorm[m];
}

kernel void moe_tetra_gu_devp_metal(const device uint*         slab           [[buffer(0)]],
                                   const device float*        slabf          [[buffer(1)]],
                                   const device half*         slabh          [[buffer(2)]],
                                   const device MoeExpertOff* off            [[buffer(3)]],
                                   const device uint*         sel            [[buffer(4)]],
                                   const device uint*         rows           [[buffer(5)]],
                                   const device uchar*        prefixes       [[buffer(6)]],
                                   const device ushort*       branches       [[buffer(7)]],
                                   const device uchar*        suffixes       [[buffer(8)]],
                                   const device float*        invnorm        [[buffer(9)]],
                                   const device float*        xall           [[buffer(10)]],
                                   device float*              y              [[buffer(11)]],
                                   constant uint&             row_stride_u32 [[buffer(12)]],
                                   constant uint&             nblocks        [[buffer(13)]],
                                   constant uint&             tail_w         [[buffer(14)]],
                                   constant uint&             d_out          [[buffer(15)]],
                                   constant uint&             nsel           [[buffer(16)]],
                                   uint gid  [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]])
{
    uint g = gid >> 5;
    uint per_mat = nsel * d_out;
    uint mat = g / per_mat;
    uint kk = (g - mat * per_mat) / d_out;
    uint row = g - mat * per_mat - kk * d_out;
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo, hi16;
        f1r_load(wrow, j, lo, hi16);
        acc += moe_dot_lut_devp(lo, hi16, tab, x + j * 24u, gscale, invnorm);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        float tv = 0.0f;
        const device float* xt = x + nblocks * 24u;
        for (uint i = 0u; i < tail_w; ++i) {
            tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
        }
        y[g] = fma(acc, rscale[row], tv);
    }
}

kernel void moe_tetra_down_sgp_metal(const device uint*         slab           [[buffer(0)]],
                                    const device float*        slabf          [[buffer(1)]],
                                    const device half*         slabh          [[buffer(2)]],
                                    const device MoeExpertOff* off            [[buffer(3)]],
                                    const device uint*         sel            [[buffer(4)]],
                                    const device uint*         rows           [[buffer(5)]],
                                    const device uchar*        prefixes       [[buffer(6)]],
                                    const device ushort*       branches       [[buffer(7)]],
                                    const device uchar*        suffixes       [[buffer(8)]],
                                    const device float*        invnorm        [[buffer(9)]],
                                    const device float*        xall           [[buffer(10)]],
                                    device float*              y              [[buffer(11)]],
                                    constant uint&             row_stride_u32 [[buffer(12)]],
                                    constant uint&             nblocks        [[buffer(13)]],
                                    constant uint&             tail_w         [[buffer(14)]],
                                    constant uint&             d_out          [[buffer(15)]],
                                    constant uint&             nsel           [[buffer(16)]],
                                    uint row  [[threadgroup_position_in_grid]],
                                    uint kk   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[32];
    F1rTables tab = { rows, prefixes, branches, suffixes };
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[2];
    const device float* gscale = slabf + o.gscale[2];
    const device float* rscale = slabf + o.rscale[2];
    const device half* tail = slabh + o.tail[2];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    float acc = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo, hi16;
        f1r_load(wrow, j, lo, hi16);
        acc += moe_dot_lut_devp(lo, hi16, tab, x + j * 24u, gscale, invnorm);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        float tv = 0.0f;
        const device float* xt = x + nblocks * 24u;
        for (uint i = 0u; i < tail_w; ++i) {
            tv = fma(float(tail[row * tail_w + i]), xt[i], tv);
        }
        float yv = fma(acc, rscale[row], tv);
        part[kk] = yv * as_type<float>(sel[nsel + kk]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk == 0u && lane == 0u) {
        float out = moe_zero_plus(part[0]);
        for (uint i = 1u; i < nsel; ++i) {
            out = out + part[i];
        }
        y[row] = out;
    }
}

// Lever down_r2 (night of 2026-12-11): moe_tetra_down_sg_metal with two output rows a
// threadgroup. Simdgroup kk computes slot kk of both rows in one loop, each
// row with the served lanes, order and butterfly; the two rows' slot sums are
// added in ascending slot order from +0 as the served kernel adds them.
kernel void moe_tetra_down_sg2_metal(const device uint*         slab           [[buffer(0)]],
                                    const device float*        slabf          [[buffer(1)]],
                                    const device half*         slabh          [[buffer(2)]],
                                    const device MoeExpertOff* off            [[buffer(3)]],
                                    const device uint*         sel            [[buffer(4)]],
                                    const device uint*         rows           [[buffer(5)]],
                                    const device uchar*        prefixes       [[buffer(6)]],
                                    const device ushort*       branches       [[buffer(7)]],
                                    const device uchar*        suffixes       [[buffer(8)]],
                                    const device float*        invnorm        [[buffer(9)]],
                                    const device float*        xall           [[buffer(10)]],
                                    device float*              y              [[buffer(11)]],
                                    constant uint&             row_stride_u32 [[buffer(12)]],
                                    constant uint&             nblocks        [[buffer(13)]],
                                    constant uint&             tail_w         [[buffer(14)]],
                                    constant uint&             d_out          [[buffer(15)]],
                                    constant uint&             nsel           [[buffer(16)]],
                                    uint tgi  [[threadgroup_position_in_grid]],
                                    uint kk   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2][32];
    F1rTables tab = { rows, prefixes, branches, suffixes };
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[2];
    const device float* gscale = slabf + o.gscale[2];
    const device float* rscale = slabf + o.rscale[2];
    const device half* tail = slabh + o.tail[2];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const uint r0 = 2u * tgi;
    const device uint* w0 = words + r0 * row_stride_u32;
    const device uint* w1 = w0 + row_stride_u32;
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo0, hi0, lo1, hi1;
        f1r_load(w0, j, lo0, hi0);
        f1r_load(w1, j, lo1, hi1);
        a0 += moe_dot_lut_dev(lo0, hi0, tab, x + j * 24u, gscale, invnorm);
        a1 += moe_dot_lut_dev(lo1, hi1, tab, x + j * 24u, gscale, invnorm);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        const device float* xt = x + nblocks * 24u;
        float wgt = as_type<float>(sel[nsel + kk]);
        float t0 = 0.0f;
        float t1 = 0.0f;
        for (uint i = 0u; i < tail_w; ++i) {
            t0 = fma(float(tail[r0 * tail_w + i]), xt[i], t0);
            t1 = fma(float(tail[(r0 + 1u) * tail_w + i]), xt[i], t1);
        }
        part[0][kk] = fma(a0, rscale[r0], t0) * wgt;
        part[1][kk] = fma(a1, rscale[r0 + 1u], t1) * wgt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk == 0u && lane < 2u) {
        float out = moe_zero_plus(part[lane][0]);
        for (uint i = 1u; i < nsel; ++i) {
            out = out + part[lane][i];
        }
        y[r0 + lane] = out;
    }
}

// Lever down_r2 (night of 2026-12-11): moe_tetra_down_sgp_metal with two output rows a
// threadgroup. Simdgroup kk computes slot kk of both rows in one loop, each
// row with the served lanes, order and butterfly; the two rows' slot sums are
// added in ascending slot order from +0 as the served kernel adds them.
kernel void moe_tetra_down_sg2p_metal(const device uint*         slab           [[buffer(0)]],
                                    const device float*        slabf          [[buffer(1)]],
                                    const device half*         slabh          [[buffer(2)]],
                                    const device MoeExpertOff* off            [[buffer(3)]],
                                    const device uint*         sel            [[buffer(4)]],
                                    const device uint*         rows           [[buffer(5)]],
                                    const device uchar*        prefixes       [[buffer(6)]],
                                    const device ushort*       branches       [[buffer(7)]],
                                    const device uchar*        suffixes       [[buffer(8)]],
                                    const device float*        invnorm        [[buffer(9)]],
                                    const device float*        xall           [[buffer(10)]],
                                    device float*              y              [[buffer(11)]],
                                    constant uint&             row_stride_u32 [[buffer(12)]],
                                    constant uint&             nblocks        [[buffer(13)]],
                                    constant uint&             tail_w         [[buffer(14)]],
                                    constant uint&             d_out          [[buffer(15)]],
                                    constant uint&             nsel           [[buffer(16)]],
                                    uint tgi  [[threadgroup_position_in_grid]],
                                    uint kk   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2][32];
    F1rTables tab = { rows, prefixes, branches, suffixes };
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[2];
    const device float* gscale = slabf + o.gscale[2];
    const device float* rscale = slabf + o.rscale[2];
    const device half* tail = slabh + o.tail[2];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const uint r0 = 2u * tgi;
    const device uint* w0 = words + r0 * row_stride_u32;
    const device uint* w1 = w0 + row_stride_u32;
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo0, hi0, lo1, hi1;
        f1r_load(w0, j, lo0, hi0);
        f1r_load(w1, j, lo1, hi1);
        a0 += moe_dot_lut_devp(lo0, hi0, tab, x + j * 24u, gscale, invnorm);
        a1 += moe_dot_lut_devp(lo1, hi1, tab, x + j * 24u, gscale, invnorm);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        const device float* xt = x + nblocks * 24u;
        float wgt = as_type<float>(sel[nsel + kk]);
        float t0 = 0.0f;
        float t1 = 0.0f;
        for (uint i = 0u; i < tail_w; ++i) {
            t0 = fma(float(tail[r0 * tail_w + i]), xt[i], t0);
            t1 = fma(float(tail[(r0 + 1u) * tail_w + i]), xt[i], t1);
        }
        part[0][kk] = fma(a0, rscale[r0], t0) * wgt;
        part[1][kk] = fma(a1, rscale[r0 + 1u], t1) * wgt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk == 0u && lane < 2u) {
        float out = moe_zero_plus(part[lane][0]);
        for (uint i = 1u; i < nsel; ++i) {
            out = out + part[lane][i];
        }
        y[r0 + lane] = out;
    }
}

// Lever gu_r2 (night of 2026-12-11): moe_tetra_gu_dev_metal with 2 output rows
// a simdgroup (same matrix, same slot: d_out is a multiple of R). Each lane
// keeps 2 rows' loads and decodes in flight; each row's sum is the served one.
kernel void moe_tetra_gu_dev2_metal(const device uint*         slab           [[buffer(0)]],
                                   const device float*        slabf          [[buffer(1)]],
                                   const device half*         slabh          [[buffer(2)]],
                                   const device MoeExpertOff* off            [[buffer(3)]],
                                   const device uint*         sel            [[buffer(4)]],
                                   const device uint*         rows           [[buffer(5)]],
                                   const device uchar*        prefixes       [[buffer(6)]],
                                   const device ushort*       branches       [[buffer(7)]],
                                   const device uchar*        suffixes       [[buffer(8)]],
                                   const device float*        invnorm        [[buffer(9)]],
                                   const device float*        xall           [[buffer(10)]],
                                   device float*              y              [[buffer(11)]],
                                   constant uint&             row_stride_u32 [[buffer(12)]],
                                   constant uint&             nblocks        [[buffer(13)]],
                                   constant uint&             tail_w         [[buffer(14)]],
                                   constant uint&             d_out          [[buffer(15)]],
                                   constant uint&             nsel           [[buffer(16)]],
                                   uint gid  [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]])
{
    uint g = (gid >> 5) * 2u;
    uint per_mat = nsel * d_out;
    uint mat = g / per_mat;
    uint kk = (g - mat * per_mat) / d_out;
    uint row = g - mat * per_mat - kk * d_out;
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc[2];
    for (uint t = 0u; t < 2u; ++t) acc[t] = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo[2], hi16[2];
        for (uint t = 0u; t < 2u; ++t) f1r_load(wrow + t * row_stride_u32, j, lo[t], hi16[t]);
        for (uint t = 0u; t < 2u; ++t) acc[t] += moe_dot_lut_dev(lo[t], hi16[t], tab, x + j * 24u, gscale, invnorm);
    }
    for (uint t = 0u; t < 2u; ++t) acc[t] = warp_sum(acc[t]);
    if (lane == 0u) {
        const device float* xt = x + nblocks * 24u;
        for (uint t = 0u; t < 2u; ++t) {
            float tv = 0.0f;
            for (uint i = 0u; i < tail_w; ++i) {
                tv = fma(float(tail[(row + t) * tail_w + i]), xt[i], tv);
            }
            y[g + t] = fma(acc[t], rscale[row + t], tv);
        }
    }
}

// Lever gu_r4 (night of 2026-12-11): moe_tetra_gu_dev_metal with 4 output rows
// a simdgroup (same matrix, same slot: d_out is a multiple of R). Each lane
// keeps 4 rows' loads and decodes in flight; each row's sum is the served one.
kernel void moe_tetra_gu_dev4_metal(const device uint*         slab           [[buffer(0)]],
                                   const device float*        slabf          [[buffer(1)]],
                                   const device half*         slabh          [[buffer(2)]],
                                   const device MoeExpertOff* off            [[buffer(3)]],
                                   const device uint*         sel            [[buffer(4)]],
                                   const device uint*         rows           [[buffer(5)]],
                                   const device uchar*        prefixes       [[buffer(6)]],
                                   const device ushort*       branches       [[buffer(7)]],
                                   const device uchar*        suffixes       [[buffer(8)]],
                                   const device float*        invnorm        [[buffer(9)]],
                                   const device float*        xall           [[buffer(10)]],
                                   device float*              y              [[buffer(11)]],
                                   constant uint&             row_stride_u32 [[buffer(12)]],
                                   constant uint&             nblocks        [[buffer(13)]],
                                   constant uint&             tail_w         [[buffer(14)]],
                                   constant uint&             d_out          [[buffer(15)]],
                                   constant uint&             nsel           [[buffer(16)]],
                                   uint gid  [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]])
{
    uint g = (gid >> 5) * 4u;
    uint per_mat = nsel * d_out;
    uint mat = g / per_mat;
    uint kk = (g - mat * per_mat) / d_out;
    uint row = g - mat * per_mat - kk * d_out;
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[mat];
    const device float* gscale = slabf + o.gscale[mat];
    const device float* rscale = slabf + o.rscale[mat];
    const device half* tail = slabh + o.tail[mat];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const device uint* wrow = words + row * row_stride_u32;
    F1rTables tab = { rows, prefixes, branches, suffixes };
    float acc[4];
    for (uint t = 0u; t < 4u; ++t) acc[t] = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo[4], hi16[4];
        for (uint t = 0u; t < 4u; ++t) f1r_load(wrow + t * row_stride_u32, j, lo[t], hi16[t]);
        for (uint t = 0u; t < 4u; ++t) acc[t] += moe_dot_lut_dev(lo[t], hi16[t], tab, x + j * 24u, gscale, invnorm);
    }
    for (uint t = 0u; t < 4u; ++t) acc[t] = warp_sum(acc[t]);
    if (lane == 0u) {
        const device float* xt = x + nblocks * 24u;
        for (uint t = 0u; t < 4u; ++t) {
            float tv = 0.0f;
            for (uint i = 0u; i < tail_w; ++i) {
                tv = fma(float(tail[(row + t) * tail_w + i]), xt[i], tv);
            }
            y[g + t] = fma(acc[t], rscale[row + t], tv);
        }
    }
}

// Lever down_r4: moe_tetra_down_sg_metal with 4 output rows a threadgroup.
// Simdgroup kk computes slot kk of the 4 rows; each row's slot sum is the
// served one, and the slot sums are added in ascending slot order from +0.
kernel void moe_tetra_down_sg4_metal(const device uint*         slab           [[buffer(0)]],
                                    const device float*        slabf          [[buffer(1)]],
                                    const device half*         slabh          [[buffer(2)]],
                                    const device MoeExpertOff* off            [[buffer(3)]],
                                    const device uint*         sel            [[buffer(4)]],
                                    const device uint*         rows           [[buffer(5)]],
                                    const device uchar*        prefixes       [[buffer(6)]],
                                    const device ushort*       branches       [[buffer(7)]],
                                    const device uchar*        suffixes       [[buffer(8)]],
                                    const device float*        invnorm        [[buffer(9)]],
                                    const device float*        xall           [[buffer(10)]],
                                    device float*              y              [[buffer(11)]],
                                    constant uint&             row_stride_u32 [[buffer(12)]],
                                    constant uint&             nblocks        [[buffer(13)]],
                                    constant uint&             tail_w         [[buffer(14)]],
                                    constant uint&             d_out          [[buffer(15)]],
                                    constant uint&             nsel           [[buffer(16)]],
                                    uint tgi  [[threadgroup_position_in_grid]],
                                    uint kk   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[4][32];
    F1rTables tab = { rows, prefixes, branches, suffixes };
    MoeExpertOff o = off[sel[kk]];
    const device uint* words = slab + o.words[2];
    const device float* gscale = slabf + o.gscale[2];
    const device float* rscale = slabf + o.rscale[2];
    const device half* tail = slabh + o.tail[2];
    const device float* x = xall + kk * (nblocks * 24u + tail_w);
    const uint r0 = 4u * tgi;
    const device uint* w0 = words + r0 * row_stride_u32;
    float acc[4];
    for (uint t = 0u; t < 4u; ++t) acc[t] = 0.0f;
    for (uint j = lane; j < nblocks; j += 32u) {
        uint lo[4], hi16[4];
        for (uint t = 0u; t < 4u; ++t) f1r_load(w0 + t * row_stride_u32, j, lo[t], hi16[t]);
        for (uint t = 0u; t < 4u; ++t) acc[t] += moe_dot_lut_dev(lo[t], hi16[t], tab, x + j * 24u, gscale, invnorm);
    }
    for (uint t = 0u; t < 4u; ++t) acc[t] = warp_sum(acc[t]);
    if (lane == 0u) {
        const device float* xt = x + nblocks * 24u;
        float wgt = as_type<float>(sel[nsel + kk]);
        for (uint t = 0u; t < 4u; ++t) {
            float tv = 0.0f;
            for (uint i = 0u; i < tail_w; ++i) {
                tv = fma(float(tail[(r0 + t) * tail_w + i]), xt[i], tv);
            }
            part[t][kk] = fma(acc[t], rscale[r0 + t], tv) * wgt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kk == 0u && lane < 4u) {
        float out = moe_zero_plus(part[lane][0]);
        for (uint i = 1u; i < nsel; ++i) {
            out = out + part[lane][i];
        }
        y[r0 + lane] = out;
    }
}
"#
    };
}

use candle_core::CustomOp2;

pub(super) const SRC_MOE_ROT: &str = concat!(include_str!("../../kernels/llvq_rot.metal"), moe_off_msl!(), moe_rot_msl!());
pub(super) const SRC_MOE_TETRA: &str = concat!(include_str!("../../kernels/llvq_tetra48.metal"), moe_off_msl!(), moe_tetra_msl!());

/// Whether several-row MoE calls share each expert's read across the slots that name it
/// ([`set_moe_rows_shared`]). Off by default.
static MOE_ROWS_SHARED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Several-row MoE calls of at most 8 rows: each expert read once for every slot that names it
/// (`moe_tetra_gu_shared_metal`, and down through it then `moe_down_rows_sum_metal`).
pub fn set_moe_rows_shared(on: bool) {
    MOE_ROWS_SHARED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_moe_rows_shared`] is on.
pub fn moe_rows_shared() -> bool {
    MOE_ROWS_SHARED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether several-row MoE calls run two output rows a simdgroup ([`set_moe_rows_r2`]). Off by default.
static MOE_ROWS_R2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Several-row gate/up and down with two output rows a simdgroup (`moe_tetra_gu_rows2_metal`,
/// `moe_tetra_down_sg2_rows_metal`), each row's sums the served ones.
pub fn set_moe_rows_r2(on: bool) {
    MOE_ROWS_R2.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Words of one `MoeExpertOff`.
const MOE_OFF_WORDS: usize = 16;
/// Routed experts a call can name: the bound of the `sel` buffer.
pub const MOE_MAX_SELECTED: usize = 32;

/// Whether a new runtime runs the fused MoE call's `down` one simdgroup a
/// slot ([`MetalRuntime::set_moe_down_sg`]). On since 2026-11-26: every f32
/// of the one-expert path (`tests/inkling_decode_kernels.rs`), the logits of
/// 128 decode steps byte for byte, and a step 5.22 % shorter, median of 5
/// alternated rounds [4.07, 10.58] (`docs/mesures/inkling-mac-decode-2026-11-26.txt`).
pub const MOE_DOWN_SG_DEFAULT: bool = true;

/// One record of an expert, on the host, as the resident loader reads it.
pub struct MoeHostProj {
    pub name: String,
    pub d_out: usize,
    pub d_in: usize,
    pub nblocks: usize,
    pub row_stride_u32: usize,
    pub words: Vec<u32>,
    pub gscale: [f32; 2],
    pub rscale: Vec<f32>,
    pub tail: Vec<u16>,
}

/// One expert on the host: gate, up, down, and its two rotations.
pub struct MoeHostExpert {
    pub projs: [MoeHostProj; 3],
    pub rot_in: crate::fused::RotationTables,
    pub rot_down: crate::fused::RotationTables,
}

/// One expert of a slab, as the one-expert path reads it: aliases of the
/// slab's records.
pub struct MoeSlabExpert {
    pub gate: MetalTetraProj,
    pub up: MetalTetraProj,
    pub down: MetalTetraProj,
    pub rot_in: MetalRotation,
    pub rot_down: MetalRotation,
}

/// What the four launches need to know, the same for every expert of a
/// layer. `None` on a slab whose experts differ, which the fused path then
/// refuses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeShape {
    pub hidden: usize,
    pub inter: usize,
    pub(super) nb_in: usize,
    pub(super) nb_down: usize,
    pub(super) tail_in: usize,
    pub(super) tail_down: usize,
    pub(super) stride_in: usize,
    pub(super) stride_down: usize,
    pub(super) rot_in: (u32, u32, u32, u32, usize),
    pub(super) rot_down: (u32, u32, u32, u32, usize),
}

/// Owns a Metal object whose type this crate cannot name (`objc2` is not
/// one of its dependencies), so the object lives as long as its owner.
trait MoeHold: Send + Sync {}
struct MoeHeld<T>(#[allow(dead_code)] T);
// SAFETY: the field is private and never read, so the only thing another
// thread can do with a `MoeHeld` is drop it, which releases the object. The
// impl is generic, but the one construction (`upload_moe_layer`) holds the
// placement heap, a retained Objective-C object whose release is atomic and
// may run on any thread. A `MoeHeld` of a type whose drop is tied to a
// thread would make this unsound; nothing builds one.
unsafe impl<T> Send for MoeHeld<T> {}
// SAFETY: as for `Send`: a shared `&MoeHeld` gives access to nothing, since
// the field is private and unread.
unsafe impl<T> Sync for MoeHeld<T> {}
impl<T> MoeHold for MoeHeld<T> {}

/// A layer's experts in one placement heap, and the offset table.
pub struct MetalMoeSlab {
    // Held so the heap outlives every alias, whatever the drop order.
    _heap: Box<dyn MoeHold>,
    pub(super) slab: Arc<Buffer>,
    pub(super) offsets: Arc<Buffer>,
    experts: usize,
    shape: Option<MoeShape>,
    bytes: u64,
    records: usize,
}

impl MetalMoeSlab {
    /// Experts in the slab.
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Bytes of the heap: the records, each at a 256-byte alignment.
    pub fn device_bytes(&self) -> u64 {
        self.bytes
    }

    /// Records the heap holds (each one aliased by one buffer).
    pub fn records(&self) -> usize {
        self.records
    }

    /// The shape the fused launches read, if every expert has it.
    pub fn shape(&self) -> Option<MoeShape> {
        self.shape
    }
}

/// The checks of `upload_stream_unpooled`, in its order, for a record that
/// goes into a slab. Returns the tail width.
fn moe_check_proj(p: &MoeHostProj) -> Result<usize> {
    let name = &p.name;
    let rows_per_group = GROUP / LANES;
    if !p.d_out.is_multiple_of(rows_per_group) {
        candle_core::bail!("{name}: d_out {} is not a multiple of {rows_per_group}", p.d_out);
    }
    if p.nblocks * llvq_core::DIM > p.d_in {
        candle_core::bail!("{name}: {} blocks for d_in {}", p.nblocks, p.d_in);
    }
    let tail_w = p.d_in - p.nblocks * llvq_core::DIM;
    if p.rscale.len() != p.d_out {
        candle_core::bail!("{name}: {} row scales for {} rows", p.rscale.len(), p.d_out);
    }
    if p.tail.len() != p.d_out * tail_w {
        candle_core::bail!("{name}: {} tail values for {}x{tail_w}", p.tail.len(), p.d_out);
    }
    let want_stride = llvq_artifact::tetra48::stride_u32(p.nblocks);
    if p.row_stride_u32 != want_stride {
        candle_core::bail!("{name}: row stride {} for {} blocks, which wants {want_stride}", p.row_stride_u32, p.nblocks);
    }
    let want_words = p.d_out * p.row_stride_u32;
    if p.words.len() != want_words && p.words.len() != want_words + 1 {
        candle_core::bail!("{name}: {} stream words, which wants {want_words} or one more", p.words.len());
    }
    Ok(tail_w)
}

fn moe_rot_params(t: &crate::fused::RotationTables) -> (u32, u32, u32, u32, usize) {
    (t.n as u32, t.m as u32, t.k as u32, t.inv.to_bits(), (t.n as u32).next_power_of_two().clamp(32, 1024) as usize)
}

impl MetalRuntime {
    /// Whether the fused MoE launches reproduce what this runtime launches
    /// one expert at a time: the served matvec (`_lut`, f32 store) and the
    /// device-staged rotation. Any other tuning keeps the one-expert path.
    pub fn moe_fused_eligible(&self) -> bool {
        self.kernel == SERVED_TETRA && !self.half_io && !self.rot_tg
    }

    /// Run the fused MoE call's `down` one simdgroup a slot
    /// (`moe_tetra_down_sg_metal`, `true`) or one simdgroup a row looping
    /// over the slots (`moe_tetra_down_metal`). The same bits either way.
    pub fn set_moe_down_sg(&self, on: bool) {
        self.moe_down_sg.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether [`Self::set_moe_down_sg`] is on.
    pub fn moe_down_sg(&self) -> bool {
        self.moe_down_sg.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Upload a layer's experts into one placement heap outside candle's
    /// pool, and hand back the slab and, per expert, the aliases the
    /// one-expert path reads. Every record passes the checks of
    /// [`Self::upload_stream_unpooled`]; the bytes are the bytes it uploads.
    pub fn upload_moe_layer(&self, experts: &[MoeHostExpert]) -> Result<(MetalMoeSlab, Vec<MoeSlabExpert>)> {
        use objc2_metal::{MTLDevice as _, MTLHeap as _};
        if experts.is_empty() {
            candle_core::bail!("a slab of zero experts");
        }
        let opts = objc2_metal::MTLResourceOptions::StorageModeShared;
        let mtl = self.device.device().as_ref();
        // Byte views of every record, in slab order, with dummies where the
        // one-record path uploads one.
        let dummy_tail = [0u16];
        let dummy_small = [0f32];
        let mut items: Vec<&[u8]> = Vec::with_capacity(experts.len() * 16);
        let mut tails = Vec::with_capacity(experts.len() * 3);
        fn bytes<T>(v: &[T]) -> &[u8] {
            // SAFETY: called on `u32`, `u16` and `f32` slices only (the
            // records below), which have no padding, so every one of the
            // `size_of_val(v)` bytes is initialised; the result borrows `v`.
            unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), core::mem::size_of_val(v)) }
        }
        for e in experts {
            for p in &e.projs {
                tails.push(moe_check_proj(p)?);
            }
            for p in &e.projs {
                items.push(bytes(&p.words));
            }
            for p in &e.projs {
                items.push(bytes(&p.gscale));
            }
            for p in &e.projs {
                items.push(bytes(&p.rscale));
            }
            for p in &e.projs {
                items.push(bytes(if p.tail.is_empty() { &dummy_tail[..] } else { &p.tail[..] }));
            }
            for t in [&e.rot_in, &e.rot_down] {
                if t.signbits.is_empty() {
                    candle_core::bail!("a rotation of width {} with no sign bits", t.n);
                }
                items.push(bytes(&t.signbits));
                items.push(bytes(if t.small.is_empty() { &dummy_small[..] } else { &t.small[..] }));
            }
        }
        // Placement: each record at its heap alignment.
        let mut offs = Vec::with_capacity(items.len());
        let mut cursor = 0usize;
        for it in &items {
            let sa = mtl.heapBufferSizeAndAlignWithLength_options(it.len(), opts);
            let align = sa.align.max(4);
            cursor = cursor.div_ceil(align) * align;
            offs.push(cursor);
            cursor += sa.size.max(it.len());
        }
        let total = mtl.heapBufferSizeAndAlignWithLength_options(cursor, opts).size.max(cursor);
        if total / 4 > u32::MAX as usize {
            candle_core::bail!("a slab of {total} B: its word offsets pass u32");
        }
        let desc = objc2_metal::MTLHeapDescriptor::new();
        desc.setType(objc2_metal::MTLHeapType::Placement);
        desc.setStorageMode(objc2_metal::MTLStorageMode::Shared);
        desc.setHazardTrackingMode(objc2_metal::MTLHazardTrackingMode::Untracked);
        desc.setSize(total);
        let heap = mtl
            .newHeapWithDescriptor(&desc)
            .ok_or_else(|| candle_core::Error::msg(format!("Metal refused a placement heap of {total} B")))?;
        let alias = |off: usize, len: usize| -> Result<Arc<Buffer>> {
            // SAFETY: Metal asks that `off` be a multiple of the alignment
            // `heapBufferSizeAndAlign` gave for this length and that the
            // buffer fit the heap: `offs` places each record at its own
            // alignment and the heap is `total >= cursor` bytes, `alias(0,
            // total)` included. Lifetime: `_heap` in the returned slab holds
            // the heap, but the aliases also leave in the `MoeSlabExpert`s
            // returned beside it; that an alias outliving the slab is sound
            // assumes Metal keeps a heap alive while a buffer placed in it
            // lives, which this crate does not establish.
            let raw = unsafe { heap.newBufferWithLength_options_offset(len, opts, off) }
                .ok_or_else(|| candle_core::Error::msg(format!("a heap buffer of {len} B at {off}")))?;
            Ok(Arc::new(Buffer::new(raw)))
        };
        let slab = alias(0, total)?;
        let base = slab.contents();
        for (it, &off) in items.iter().zip(&offs) {
            // SAFETY: `base` is the CPU address of the whole shared-storage
            // heap (`slab` aliases it from 0 for `total` bytes); `off +
            // it.len() <= cursor <= total` by construction of `offs`; the
            // source is a host slice that cannot overlap device memory; no
            // command buffer has seen the heap yet, so nothing reads it.
            unsafe { std::ptr::copy_nonoverlapping(it.as_ptr(), base.add(off), it.len()) };
        }
        let keep_host = self.tables.host.is_some();
        let mut table = Vec::with_capacity(experts.len() * MOE_OFF_WORDS);
        let mut out = Vec::with_capacity(experts.len());
        let first_shape = |e: &MoeHostExpert, t: &[usize]| MoeShape {
            hidden: e.projs[0].d_in,
            inter: e.projs[0].d_out,
            nb_in: e.projs[0].nblocks,
            nb_down: e.projs[2].nblocks,
            tail_in: t[0],
            tail_down: t[2],
            stride_in: e.projs[0].row_stride_u32,
            stride_down: e.projs[2].row_stride_u32,
            rot_in: moe_rot_params(&e.rot_in),
            rot_down: moe_rot_params(&e.rot_down),
        };
        let mut shape = Some(first_shape(&experts[0], &tails[0..3]));
        for (ei, e) in experts.iter().enumerate() {
            let o = &offs[ei * 16..ei * 16 + 16];
            let it = &items[ei * 16..ei * 16 + 16];
            let t = &tails[ei * 3..ei * 3 + 3];
            let [g, u, d] = &e.projs;
            let gate_up_alike = g.d_out == u.d_out && g.d_in == u.d_in && g.nblocks == u.nblocks && t[0] == t[1];
            let fits = d.d_in == g.d_out && d.d_out == g.d_in && e.rot_in.n == g.d_in && e.rot_down.n == d.d_in;
            if !gate_up_alike || !fits || shape != Some(first_shape(e, t)) {
                shape = None;
            }
            for w in [o[0] / 4, o[1] / 4, o[2] / 4, o[6] / 4, o[7] / 4, o[8] / 4, o[3] / 4, o[4] / 4, o[5] / 4] {
                table.push(w as u32);
            }
            for &h in &o[9..12] {
                table.push((h / 2) as u32);
            }
            for w in [o[12] / 4, o[13] / 4, o[14] / 4, o[15] / 4] {
                table.push(w as u32);
            }
            let mut projs = Vec::with_capacity(3);
            for (m, p) in e.projs.iter().enumerate() {
                projs.push(MetalTetraProj {
                    name: p.name.clone(),
                    d_out: p.d_out,
                    d_in: p.d_in,
                    nblocks: p.nblocks,
                    tail_w: t[m],
                    row_stride_u32: p.row_stride_u32,
                    words: alias(o[m], it[m].len())?,
                    gscale: alias(o[3 + m], it[3 + m].len())?,
                    rscale: alias(o[6 + m], it[6 + m].len())?,
                    tail: alias(o[9 + m], it[9 + m].len())?,
                    host: keep_host.then(|| HostProj {
                        words: p.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                        gscale: p.gscale.to_vec(),
                        rscale: p.rscale.clone(),
                        tail: p.tail.clone(),
                    }),
                });
            }
            let rot = |t: &crate::fused::RotationTables, i: usize| -> Result<MetalRotation> {
                Ok(MetalRotation {
                    signbits: alias(o[i], it[i].len())?,
                    small: alias(o[i + 1], it[i + 1].len())?,
                    n: t.n as u32,
                    m: t.m as u32,
                    k: t.k as u32,
                    inv: t.inv,
                    threads: (t.n as u32).next_power_of_two().clamp(32, 1024) as usize,
                })
            };
            let rot_in = rot(&e.rot_in, 12)?;
            let rot_down = rot(&e.rot_down, 14)?;
            let down = projs.pop().expect("three");
            let up = projs.pop().expect("three");
            let gate = projs.pop().expect("three");
            out.push(MoeSlabExpert { gate, up, down, rot_in, rot_down });
        }
        let offsets = self.buffer_outside_pool(&table)?;
        Ok((
            MetalMoeSlab {
                _heap: Box::new(MoeHeld(heap)),
                slab,
                offsets,
                experts: experts.len(),
                shape,
                bytes: total as u64,
                records: items.len(),
            },
            out,
        ))
    }

    /// Launch a or c: rotate the selected experts' rows into the basis of
    /// their input rotation (`down == false`, `x` one f16 row `[1, hidden]`
    /// shared by every expert) or of their down rotation (`down == true`, `x`
    /// f16 `[nsel, inter]`, one row an expert). f32 `[nsel, n]`; row r is
    /// what `rotate` returns for slot r's expert alone.
    ///
    /// `sel` is the routing buffer: `nsel` expert ids, ascending and distinct,
    /// then their weights' f32 bits, as u32. The kernel does not bound the
    /// ids: the caller checks them against [`MetalMoeSlab::experts`].
    pub fn moe_rotate(&self, slab: &MetalMoeSlab, down: bool, x: &Tensor, sel: &Tensor) -> Result<Tensor> {
        x.apply_op2_no_bwd(sel, &MoeRotOp { rt: self, slab, down, kper: 0 })
    }

    /// Launch b: gate and up of the selected experts on their rotated rows
    /// `xr` f32 `[nsel, hidden]`. f32 `[2, nsel, inter]`, gate first; each row
    /// is what `matvec` returns for that expert alone.
    pub fn moe_gate_up(&self, slab: &MetalMoeSlab, xr: &Tensor, sel: &Tensor) -> Result<Tensor> {
        xr.apply_op2_no_bwd(sel, &MoeTetraOp { rt: self, slab, down: false, kper: 0 })
    }

    /// Launch d: down of the selected experts on their rotated rows `ar` f32
    /// `[nsel, inter]`, each times its weight, summed in ascending slot order
    /// from +0. f32 `[1, hidden]`.
    pub fn moe_down_sum(&self, slab: &MetalMoeSlab, ar: &Tensor, sel: &Tensor) -> Result<Tensor> {
        ar.apply_op2_no_bwd(sel, &MoeTetraOp { rt: self, slab, down: true, kper: 0 })
    }

    /// [`Self::moe_rotate`] for the slots of several rows of one call: `sel` holds every row's `kper` ids,
    /// then every row's weights; `x` is f16 `[nsel, n]`, one row a slot (a call row repeated over its slots
    /// for the input rotation). Each slot bit for bit what the one-row call gives it.
    pub fn moe_rotate_rows(&self, slab: &MetalMoeSlab, down: bool, x: &Tensor, sel: &Tensor, kper: usize) -> Result<Tensor> {
        x.apply_op2_no_bwd(sel, &MoeRotOp { rt: self, slab, down, kper })
    }

    /// [`Self::moe_gate_up`] for the slots of several rows (see [`Self::moe_rotate_rows`]).
    pub fn moe_gate_up_rows(&self, slab: &MetalMoeSlab, xr: &Tensor, sel: &Tensor, kper: usize) -> Result<Tensor> {
        xr.apply_op2_no_bwd(sel, &MoeTetraOp { rt: self, slab, down: false, kper })
    }

    /// [`Self::moe_down_sum`] for several rows of `kper` slots each: f32 `[nsel / kper, hidden]`, row `j` the
    /// sum of its own slots in the served order. Needs the one-simdgroup-a-slot down.
    pub fn moe_down_sum_rows(&self, slab: &MetalMoeSlab, ar: &Tensor, sel: &Tensor, kper: usize) -> Result<Tensor> {
        ar.apply_op2_no_bwd(sel, &MoeTetraOp { rt: self, slab, down: true, kper })
    }
}

/// [`moe_nsel`] with the bound of a several-row call: `kper` slots a row, up to 8 rows.
fn moe_nsel_rows(sel: &MetalStorage, l: &Layout, kper: usize) -> Result<(usize, usize)> {
    if kper == 0 {
        return moe_nsel(sel, l);
    }
    if sel.dtype() != DType::U32 {
        candle_core::bail!("moe rows: the routing buffer is u32, got {:?}", sel.dtype());
    }
    let (start, end) =
        l.contiguous_offsets().ok_or_else(|| candle_core::Error::msg("moe rows: a strided routing buffer"))?;
    let len = end - start;
    if len == 0 || !len.is_multiple_of(2 * kper) || len / 2 > 8 * MOE_MAX_SELECTED || kper > 32 {
        candle_core::bail!("moe rows: a routing buffer of {len} words for {kper} slots a row");
    }
    Ok((len / 2, start * 4))
}

/// The selected count, from the routing buffer `sel` (`2 * nsel` u32).
fn moe_nsel(sel: &MetalStorage, l: &Layout) -> Result<(usize, usize)> {
    if sel.dtype() != DType::U32 {
        candle_core::bail!("moe: the routing buffer is u32, got {:?}", sel.dtype());
    }
    let (start, end) =
        l.contiguous_offsets().ok_or_else(|| candle_core::Error::msg("moe: a strided routing buffer"))?;
    let len = end - start;
    if len == 0 || !len.is_multiple_of(2) || len / 2 > MOE_MAX_SELECTED {
        candle_core::bail!("moe: a routing buffer of {len} words, which wants 2 x 1..={MOE_MAX_SELECTED}");
    }
    Ok((len / 2, start * 4))
}

pub(super) fn moe_shape(slab: &MetalMoeSlab) -> Result<MoeShape> {
    slab.shape.ok_or_else(|| candle_core::Error::msg("moe: the experts of this slab differ in shape; no fused path"))
}

struct MoeRotOp<'a> {
    rt: &'a MetalRuntime,
    slab: &'a MetalMoeSlab,
    down: bool,
    /// Slots a call row; 0 for the one-row call.
    kper: usize,
}

impl CustomOp2 for MoeRotOp<'_> {
    fn name(&self) -> &'static str {
        "llvq-metal-moe-rot"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("moe rotation: Metal only; its reference is `rotate`, one expert at a time")
    }

    fn metal_fwd(&self, x: &MetalStorage, lx: &Layout, sel: &MetalStorage, ls: &Layout) -> Result<(MetalStorage, Shape)> {
        let s = moe_shape(self.slab)?;
        let (nsel, sel_off) = moe_nsel_rows(sel, ls, self.kper)?;
        if x.dtype() != DType::F16 {
            candle_core::bail!("moe rotation: the rotation reads f16, got {:?}", x.dtype());
        }
        let (start, end) = lx
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::msg("moe rotation: a strided activation"))?;
        let (n, m, k, inv, threads) = if self.down { s.rot_down } else { s.rot_in };
        let n = n as usize;
        let (rows_in, row_stride) = if self.down || self.kper > 0 { (nsel, n) } else { (1, 0) };
        if end - start != rows_in * n {
            candle_core::bail!("moe rotation: {} values for {rows_in} rows of {n}", end - start);
        }
        let dev = x.device().clone();
        let perm = crate::inkling::layers::phases::lever("x_perm");
        let pipe = self.rt.pipeline(if perm {
            "moe_rot_perm_metal"
        } else {
            "moe_rot_metal"
        })?;
        let out = dev.new_buffer(nsel * n, DType::F32, "llvq-moe-rot")?;
        let scratch = dev.new_buffer(nsel * n, DType::F32, "llvq-moe-rot-scratch")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pipe);
        use candle_metal_kernels::utils::set_param;
        set_param(&enc, 0, (x.buffer(), 0usize));
        set_param(&enc, 1, (&*self.slab.slab, 0usize));
        set_param(&enc, 2, (&*self.slab.slab, 0usize));
        set_param(&enc, 3, (&*self.slab.offsets, 0usize));
        set_param(&enc, 4, (sel.buffer(), sel_off));
        set_param(&enc, 5, (&*out, 0usize));
        set_param(&enc, 6, (&*scratch, 0usize));
        set_param(&enc, 7, n as u32);
        set_param(&enc, 8, m);
        set_param(&enc, 9, k);
        set_param(&enc, 10, f32::from_bits(inv));
        set_param(&enc, 11, start as u32);
        set_param(&enc, 12, row_stride as u32);
        set_param(&enc, 13, u32::from(self.down));
        if perm {
            let nb = if self.down { s.nb_down } else { s.nb_in };
            set_param(&enc, 14, (nb * llvq_core::DIM) as u32);
        }
        for b in [
            x.buffer(),
            &*self.slab.slab,
            &*self.slab.offsets,
            sel.buffer(),
        ] {
            enc.use_resource(b, objc2_metal::MTLResourceUsage::Read);
        }
        for b in [&*out, &*scratch] {
            enc.use_resource(b, objc2_metal::MTLResourceUsage::Write);
        }
        for _ in 0..crate::inkling::layers::phases::dups(if self.down { "moe-rot-down" } else { "moe-rot-in" }) {
            enc.dispatch_threads(
                objc2_metal::MTLSize { width: threads * nsel, height: 1, depth: 1 },
                objc2_metal::MTLSize { width: threads, height: 1, depth: 1 },
            );
        }
        Ok((MetalStorage::new(out, dev, nsel * n, DType::F32), Shape::from((nsel, n))))
    }
}

impl MoeTetraOp<'_> {
    /// The several-row products with experts shared across slots: gate and up as `moe_tetra_gu_metal`
    /// lays them out; down per slot, then each row's weighted sum in the served order.
    fn shared_fwd(
        &self,
        x: &MetalStorage,
        lx: &Layout,
        sel: &MetalStorage,
        sel_off: usize,
        nsel: usize,
        (d_out, nb, tw, stride): (usize, usize, usize, usize),
    ) -> Result<(MetalStorage, Shape)> {
        use candle_metal_kernels::utils::set_param;
        let dev = x.device().clone();
        // Under MOE_ROWS_R2 the register form with two output rows a simdgroup (moe_tetra_gu_shared2_metal).
        let r2 = MOE_ROWS_R2.load(std::sync::atomic::Ordering::Relaxed) && d_out.is_multiple_of(2) && self.kper > 0;
        let pipe = self.rt.pipeline(if r2 { "moe_tetra_gu_shared2_metal" } else { "moe_tetra_gu_shared_metal" })?;
        let nmat = if self.down { 1 } else { 2 };
        let p = dev.new_buffer(nmat * nsel * d_out, DType::F32, "llvq-moe-shared")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pipe);
        let t = &self.rt.tables;
        set_param(&enc, 0, (&*self.slab.slab, 0usize));
        set_param(&enc, 1, (&*self.slab.slab, 0usize));
        set_param(&enc, 2, (&*self.slab.slab, 0usize));
        set_param(&enc, 3, (&*self.slab.offsets, 0usize));
        set_param(&enc, 4, (sel.buffer(), sel_off));
        set_param(&enc, 5, (&*t.rows, 0usize));
        set_param(&enc, 6, (&*t.prefixes, 0usize));
        set_param(&enc, 7, (&*t.branches, 0usize));
        set_param(&enc, 8, (&*t.suffixes, 0usize));
        set_param(&enc, 9, (&*t.invnorm, 0usize));
        set_param(&enc, 10, (x.buffer(), lx.start_offset() * DType::F32.size_in_bytes()));
        set_param(&enc, 11, (&*p, 0usize));
        set_param(&enc, 12, stride as u32);
        set_param(&enc, 13, nb as u32);
        set_param(&enc, 14, tw as u32);
        set_param(&enc, 15, d_out as u32);
        set_param(&enc, 16, nsel as u32);
        set_param(&enc, 17, if self.down { 2u32 } else { 0u32 });
        if r2 {
            set_param(&enc, 18, self.kper as u32);
        }
        for b in [&*self.slab.slab, &*self.slab.offsets, sel.buffer(), &*t.rows, &*t.prefixes, &*t.branches, &*t.suffixes, &*t.invnorm, x.buffer()] {
            enc.use_resource(b, objc2_metal::MTLResourceUsage::Read);
        }
        enc.use_resource(&*p, objc2_metal::MTLResourceUsage::Write);
        enc.dispatch_threads(
            objc2_metal::MTLSize { width: nmat * nsel * (if r2 { d_out / 2 } else { d_out }) * LANES, height: 1, depth: 1 },
            objc2_metal::MTLSize { width: GROUP, height: 1, depth: 1 },
        );
        drop(enc);
        if !self.down {
            return Ok((MetalStorage::new(p, dev, 2 * nsel * d_out, DType::F32), Shape::from((2, nsel, d_out))));
        }
        let calls = nsel / self.kper;
        let total = calls * d_out;
        let out = dev.new_buffer(total, DType::F32, "llvq-moe-shared-sum")?;
        let pipe = self.rt.pipeline("moe_down_rows_sum_metal")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pipe);
        set_param(&enc, 0, (&*p, 0usize));
        set_param(&enc, 1, (sel.buffer(), sel_off));
        set_param(&enc, 2, (&*out, 0usize));
        set_param(&enc, 3, d_out as u32);
        set_param(&enc, 4, nsel as u32);
        set_param(&enc, 5, self.kper as u32);
        set_param(&enc, 6, total as u32);
        for b in [&*p, sel.buffer()] {
            enc.use_resource(b, objc2_metal::MTLResourceUsage::Read);
        }
        enc.use_resource(&*out, objc2_metal::MTLResourceUsage::Write);
        let w = 256usize;
        enc.dispatch_threads(
            objc2_metal::MTLSize { width: total.div_ceil(w) * w, height: 1, depth: 1 },
            objc2_metal::MTLSize { width: w, height: 1, depth: 1 },
        );
        Ok((MetalStorage::new(out, dev, total, DType::F32), Shape::from((calls, d_out))))
    }
}

struct MoeTetraOp<'a> {
    rt: &'a MetalRuntime,
    slab: &'a MetalMoeSlab,
    down: bool,
    /// Slots a call row; 0 for the one-row call.
    kper: usize,
}

impl CustomOp2 for MoeTetraOp<'_> {
    fn name(&self) -> &'static str {
        "llvq-metal-moe-tetra"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("moe products: Metal only; their reference is `matvec`, one expert at a time")
    }

    fn metal_fwd(&self, x: &MetalStorage, lx: &Layout, sel: &MetalStorage, ls: &Layout) -> Result<(MetalStorage, Shape)> {
        let s = moe_shape(self.slab)?;
        let (nsel, sel_off) = moe_nsel_rows(sel, ls, self.kper)?;
        if x.dtype() != DType::F32 {
            candle_core::bail!("moe products: f32 rows only, got {:?}", x.dtype());
        }
        if !lx.is_contiguous() {
            candle_core::bail!("moe products: the rows must be contiguous");
        }
        let (d_in, d_out, nb, tw, stride) = if self.down {
            (s.inter, s.hidden, s.nb_down, s.tail_down, s.stride_down)
        } else {
            (s.hidden, s.inter, s.nb_in, s.tail_in, s.stride_in)
        };
        if lx.dims() != [nsel, d_in] {
            candle_core::bail!("moe products: rows {:?} for [{nsel}, {d_in}]", lx.dims());
        }
        if !d_out.is_multiple_of(GROUP / LANES) {
            candle_core::bail!("moe products: d_out {d_out} is not a multiple of {} rows", GROUP / LANES);
        }
        let lever = crate::inkling::layers::phases::lever;
        // The night levers (x_perm, down_r4, down_r2, gu_r4, gu_r2) are one-row forms; the several-row call
        // keeps its own (moe_rows_shared, MOE_ROWS_R2).
        let one = self.kper == 0;
        let perm = one && lever("x_perm");
        let sg = self.down && (perm || self.rt.moe_down_sg());
        let rows_down = self.down && self.kper > 0;
        if rows_down && !sg {
            candle_core::bail!("moe rows: the several-row down needs the one-simdgroup-a-slot down");
        }
        let calls = if rows_down { nsel / self.kper } else { 1 };
        if self.kper > 0 && moe_rows_shared() && nsel / self.kper <= 8 {
            return self.shared_fwd(x, lx, sel, sel_off, nsel, (d_out, nb, tw, stride));
        }
        let r2 = self.kper > 0 && MOE_ROWS_R2.load(std::sync::atomic::Ordering::Relaxed) && d_out.is_multiple_of(2);
        let four = one && sg && !perm && d_out.is_multiple_of(4) && lever("down_r4");
        let two = one && !four && sg && d_out.is_multiple_of(2) && lever("down_r2");
        let gu_r = if !one || self.down || perm || !lever("gu_dev") {
            1
        } else if d_out.is_multiple_of(4) && lever("gu_r4") {
            4
        } else if d_out.is_multiple_of(2) && lever("gu_r2") {
            2
        } else {
            1
        };
        let (kname, out_len, shape) = if rows_down && r2 {
            ("moe_tetra_down_sg2_rows_metal", calls * d_out, Shape::from((calls, d_out)))
        } else if r2 && !self.down {
            ("moe_tetra_gu_rows2_metal", 2 * nsel * d_out, Shape::from((2, nsel, d_out)))
        } else if rows_down {
            ("moe_tetra_down_sg_rows_metal", calls * d_out, Shape::from((calls, d_out)))
        } else if four {
            ("moe_tetra_down_sg4_metal", d_out, Shape::from((1, d_out)))
        } else if gu_r == 4 {
            ("moe_tetra_gu_dev4_metal", 2 * nsel * d_out, Shape::from((2, nsel, d_out)))
        } else if gu_r == 2 {
            ("moe_tetra_gu_dev2_metal", 2 * nsel * d_out, Shape::from((2, nsel, d_out)))
        } else if two && perm {
            ("moe_tetra_down_sg2p_metal", d_out, Shape::from((1, d_out)))
        } else if two {
            ("moe_tetra_down_sg2_metal", d_out, Shape::from((1, d_out)))
        } else if sg && perm {
            ("moe_tetra_down_sgp_metal", d_out, Shape::from((1, d_out)))
        } else if sg {
            ("moe_tetra_down_sg_metal", d_out, Shape::from((1, d_out)))
        } else if self.down {
            ("moe_tetra_down_metal", d_out, Shape::from((1, d_out)))
        } else if perm {
            (
                "moe_tetra_gu_devp_metal",
                2 * nsel * d_out,
                Shape::from((2, nsel, d_out)),
            )
        } else if crate::inkling::layers::phases::lever("gu_dev") {
            ("moe_tetra_gu_dev_metal", 2 * nsel * d_out, Shape::from((2, nsel, d_out)))
        } else {
            ("moe_tetra_gu_metal", 2 * nsel * d_out, Shape::from((2, nsel, d_out)))
        };
        let dev = x.device().clone();
        let pipe = self.rt.pipeline(kname)?;
        let out = dev.new_buffer(out_len, DType::F32, "llvq-moe-tetra")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pipe);
        use candle_metal_kernels::utils::set_param;
        let t = &self.rt.tables;
        set_param(&enc, 0, (&*self.slab.slab, 0usize));
        set_param(&enc, 1, (&*self.slab.slab, 0usize));
        set_param(&enc, 2, (&*self.slab.slab, 0usize));
        set_param(&enc, 3, (&*self.slab.offsets, 0usize));
        set_param(&enc, 4, (sel.buffer(), sel_off));
        set_param(&enc, 5, (&*t.rows, 0usize));
        set_param(&enc, 6, (&*t.prefixes, 0usize));
        set_param(&enc, 7, (&*t.branches, 0usize));
        set_param(&enc, 8, (&*t.suffixes, 0usize));
        set_param(&enc, 9, (&*t.invnorm, 0usize));
        set_param(&enc, 10, (x.buffer(), lx.start_offset() * DType::F32.size_in_bytes()));
        set_param(&enc, 11, (&*out, 0usize));
        set_param(&enc, 12, stride as u32);
        set_param(&enc, 13, nb as u32);
        set_param(&enc, 14, tw as u32);
        set_param(&enc, 15, d_out as u32);
        set_param(&enc, 16, nsel as u32);
        if rows_down {
            set_param(&enc, 17, self.kper as u32);
        }
        if !sg && !r2 && gu_r == 1 && kname != "moe_tetra_gu_dev_metal" && kname != "moe_tetra_gu_devp_metal" {
            enc.set_threadgroup_memory_length(0, self.rt.tile * llvq_core::DIM * DType::F32.size_in_bytes());
        }
        for b in [&*self.slab.slab, &*self.slab.offsets, sel.buffer(), &*t.rows, &*t.prefixes, &*t.branches, &*t.suffixes, &*t.invnorm, x.buffer()] {
            enc.use_resource(b, objc2_metal::MTLResourceUsage::Read);
        }
        enc.use_resource(&*out, objc2_metal::MTLResourceUsage::Write);
        if r2 {
            if rows_down {
                let tg = self.kper * LANES;
                enc.dispatch_threads(
                    objc2_metal::MTLSize { width: calls * (d_out / 2) * tg, height: 1, depth: 1 },
                    objc2_metal::MTLSize { width: tg, height: 1, depth: 1 },
                );
            } else {
                enc.dispatch_threads(
                    objc2_metal::MTLSize { width: nsel * d_out * LANES, height: 1, depth: 1 },
                    objc2_metal::MTLSize { width: GROUP, height: 1, depth: 1 },
                );
            }
        } else if rows_down {
            let tg = self.kper * LANES;
            if tg > pipe.max_total_threads_per_threadgroup() {
                candle_core::bail!("moe_tetra_down_sg_rows_metal: {} slots want {tg} threads", self.kper);
            }
            enc.dispatch_threads(
                objc2_metal::MTLSize { width: calls * d_out * tg, height: 1, depth: 1 },
                objc2_metal::MTLSize { width: tg, height: 1, depth: 1 },
            );
        } else if sg {
            // One threadgroup an output row, one simdgroup a selected slot.
            let tg = nsel * LANES;
            if tg > pipe.max_total_threads_per_threadgroup() {
                candle_core::bail!("moe_tetra_down_sg_metal: {nsel} slots want {tg} threads, the pipeline allows {}",
                    pipe.max_total_threads_per_threadgroup());
            }
            for _ in 0..crate::inkling::layers::phases::dups(kname) {
                enc.dispatch_threads(
                    objc2_metal::MTLSize {
                        width: d_out
                            / if four {
                                4
                            } else if two {
                                2
                            } else {
                                1
                            }
                            * tg,
                        height: 1,
                        depth: 1,
                    },
                    objc2_metal::MTLSize {
                        width: tg,
                        height: 1,
                        depth: 1,
                    },
                );
            }
        } else {
            let rows = if self.down {
                d_out
            } else {
                2 * nsel * d_out / gu_r
            };
            for _ in 0..crate::inkling::layers::phases::dups(kname) {
                enc.dispatch_threads(
                    objc2_metal::MTLSize { width: rows * LANES, height: 1, depth: 1 },
                    objc2_metal::MTLSize { width: GROUP, height: 1, depth: 1 },
                );
            }
        }
        Ok((MetalStorage::new(out, dev, out_len, DType::F32), shape))
    }
}
