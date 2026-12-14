//! Fused glue kernels for one decoded row of an Inkling 2 Mini layer visit, on Metal.
//!
//! Plan item D7, the part that does not touch the attention cache. A visit
//! today runs its norms, message gates, block residual attention, short
//! convolutions and router as separate candle operations, one GPU launch each.
//! These kernels do the same work, in f32, in four launches:
//!
//!   - [`Glue::pre`]: block residual attention over the block states, the
//!     query, key and value message gates when the visit has messages, and the
//!     input norms, to the normed attention inputs. One launch, one
//!     threadgroup an output (1 or 3).
//!   - [`Glue::post_attn`]: the post-attention short convolution on its ring,
//!     the residual or the block boundary, the block residual attention for
//!     the MLP input, its message gate, the norm, and the router's sigmoid
//!     scores. One launch, one threadgroup.
//!   - [`Glue::top8`]: `score + bias`, the top k with the reference tie rule
//!     (higher value in `f32::total_cmp` order, then lower index), and the
//!     weights normalised as `layers::route` does. One launch.
//!   - [`Glue::post_mlp`]: the post-MLP short convolution on its ring and the
//!     residual. One launch.
//!
//! Exactness, per kernel (gated by `tests/inkling_glue.rs`):
//!   - `post_mlp`, and the residual `post_attn` writes, are the reference's
//!     operations in the reference's order: bit for bit against `short_conv`
//!     and the residual add of `inkling/layers/`, on the CPU and on Metal. The
//!     library is compiled with `fp contract(off)` for that: a fused
//!     multiply-add would round once where candle rounds twice.
//!   - `top8` is bit for bit against `route` on the same scores, ties and
//!     values one float apart included.
//!   - `pre` and the normed input and scores of `post_attn` are class B: their
//!     sums (the norms, the block attention, the gate and router products) run
//!     in a threadgroup tree, not in candle's GEMM order.
//!
//! Each convolution keeps its state in a [`ConvRing`]: `K - 1` rows on the
//! device that the kernel reads and rewrites in place, oldest row replaced,
//! so no step concatenates.
//!
//! `LayerWeights::forward_fused` (`inkling/layers/decoder.rs`) calls them for a one-row step
//! when `Inkling::set_glue` chose them; a slot then holds its two rings in a
//! [`FusedRings`]. The inputs are plain tensors, so a change of the layer
//! structs does not reach this file.
//!
//! Same candle traps as `crate::fused_metal` (its header): the compile panics
//! on a bad source, so it runs under `catch_unwind`; the ring buffers are
//! OWNED, so the allocator never hands them out as scratch; every output word
//! is written by the kernel, so no pooled buffer leaks a stale value.
#![cfg(ink_glue)]

use std::sync::RwLockReadGuard;

#[cfg(all(target_os = "macos", feature = "metal"))]
use candle_core::backend::BackendStorage;
#[cfg(all(target_os = "macos", feature = "metal"))]
use candle_core::MetalStorage;
use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Result, Shape, Storage, Tensor};
#[cfg(all(target_os = "macos", feature = "metal"))]
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
#[cfg(all(target_os = "macos", feature = "metal"))]
use objc2_metal::{MTLResourceUsage, MTLSize};

#[cfg(llvq_cuda)]
use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
#[cfg(llvq_cuda)]
use candle_core::CudaStorage;

/// A compiled kernel.
#[cfg(all(target_os = "macos", feature = "metal"))]
type Pipe = ComputePipeline;
#[cfg(llvq_cuda)]
type Pipe = CudaFunction;
/// A buffer this module owns on the device (a ring).
#[cfg(all(target_os = "macos", feature = "metal"))]
type Buf = std::sync::Arc<Buffer>;
#[cfg(llvq_cuda)]
type Buf = CudaSlice<f32>;

/// Block states a call may carry (the model holds at most 4).
pub const MAX_STATES: usize = 6;
/// Largest hidden width the kernels stage in threadgroup memory.
pub const MAX_H: usize = 4096;
/// Largest message-gate rank.
pub const MAX_RANK: usize = 256;
/// Largest expert count `top8` ranks.
pub const MAX_EXPERTS: usize = 1024;
/// Threads of the per-row kernels' threadgroup.
const TG: usize = super::units::GLUE_TG;
/// The epsilon of `block_attn_res`, fixed in `inkling/layers/mod.rs` whatever the config's.
const BAR_EPS: f64 = 1e-6;
/// Channels one simdgroup of `glue_gate_apply` handles: the grain of that
/// launch. The result does not depend on it.
const GATE_CHANNELS: usize = 16;
/// Threads a threadgroup of `post_mlp` and of the ring read.
const ELT_GROUP: usize = 256;
/// Threads a block of the tree glue (`LT` of `ink_glue_tree.cu`).
#[cfg(llvq_cuda)]
const TREE_TG: usize = 256;


// Stage fT of the draft route: the glue of T rows in the launches of one
// (`glue_rows.rs`), a child module so it reads the rings' private fields.
#[cfg(llvq_cuda)]
#[path = "glue_rows.rs"]
mod rows;
#[cfg(llvq_cuda)]
pub use rows::{PostRows, PostRowsOut, PreRows, ROWS_MAX};

#[cfg(all(target_os = "macos", feature = "metal"))]
const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#define NSG (GLUE_TG / 32u)
#define MAX_STATES 6u
#define MAX_H 4096u
#define MAX_RANK 256u
#define MAX_EXPERTS 1024u

struct PreArgs {
    uint h; uint n_states; uint nq; uint has_msg; uint n_norms; uint rank;
    float eps; float bar_eps; float inv_h; float bar_scale;
};

struct PostArgs {
    uint h; uint n_states; uint boundary; uint has_msg; uint rank; uint experts; uint k; uint pos;
    float eps; float bar_eps; float inv_h; float bar_scale; float conv_scale;
};

struct TopArgs { uint experts; uint k; float scale; };

struct ConvArgs { uint h; uint k; uint pos; float conv_scale; };

// The sum of v over the threadgroup, every thread gets it. Fixed tree.
static float tg_sum(float v, threadgroup float *scr, uint lane, uint sg) {
    float s = simd_sum(v);
    if (lane == 0) { scr[sg] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = lane < NSG ? scr[lane] : 0.0f;
    t = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// 1 / sqrt(mean(x^2) + eps), the factor of rms_unweighted.
template <typename P>
static float inv_rms(P x, uint n, float inv_n, float eps, threadgroup float *scr, uint tid, uint lane, uint sg) {
    float acc = 0.0f;
    for (uint c = tid; c < n; c += GLUE_TG) { float v = x[c]; acc = acc + v * v; }
    float ss = tg_sum(acc, scr, lane, sg);
    float ms = ss * inv_n;
    ms = ms + eps;
    return 1.0f / sqrt(ms);
}

#ifndef BAR_MERGED
#define BAR_MERGED 0
#endif
#if BAR_MERGED
#define SCR_N ((MAX_STATES + 2u) * NSG)
#else
#define SCR_N 32u
#endif

#if BAR_MERGED
// tg_sum of n values at once: each value goes through the same simd_sum,
// the same slot of its own row of scr and the same second simd_sum as
// tg_sum would give it, with two barriers for the n instead of two each.
static void tg_sum_n(thread float *v, uint n, threadgroup float *scr, uint lane, uint sg) {
    for (uint i = 0; i < n; i++) {
        float s = simd_sum(v[i]);
        if (lane == 0) { scr[i * NSG + sg] = s; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < n; i++) {
        float t = lane < NSG ? scr[i * NSG + lane] : 0.0f;
        v[i] = simd_sum(t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// inv_rms of two vectors in one pass and one reduction: each sum in
// inv_rms's own order.
template <typename P, typename Q>
static float2 inv_rms2(P x, Q y, uint n, float inv_n, float eps, threadgroup float *scr, uint tid, uint lane, uint sg) {
    float acc[2] = { 0.0f, 0.0f };
    for (uint c = tid; c < n; c += GLUE_TG) {
        float v = x[c];
        acc[0] = acc[0] + v * v;
        float u = y[c];
        acc[1] = acc[1] + u * u;
    }
    tg_sum_n(acc, 2u, scr, lane, sg);
    float r[2];
    for (uint i = 0; i < 2u; i++) {
        float ms = acc[i] * inv_n;
        ms = ms + eps;
        r[i] = 1.0f / sqrt(ms);
    }
    return float2(r[0], r[1]);
}
#endif

// Block residual attention for one query over n sources (block_attn_res):
// every source unweighted-normed, logits q.s * h^-0.5, softmax, weighted sum.
template <typename S>
static void bar_one(device const float *q, S src, uint n, uint h, float inv_h,
                    float eps, float scale, threadgroup float *X, threadgroup float *scr,
                    uint tid, uint lane, uint sg) {
    float inv[MAX_STATES + 2];
    float w[MAX_STATES + 2];
#if BAR_MERGED
    // Every source's sums in one pass and one reduction, each in its own
    // order: the bits of the loop below, with 4 barriers instead of 4n.
    for (uint i = 0; i < n; i++) { inv[i] = 0.0f; }
    for (uint c = tid; c < h; c += GLUE_TG) {
        for (uint i = 0; i < n; i++) { float v = src[i][c]; inv[i] = inv[i] + v * v; }
    }
    tg_sum_n(inv, n, scr, lane, sg);
    for (uint i = 0; i < n; i++) {
        float ms = inv[i] * inv_h;
        ms = ms + eps;
        inv[i] = 1.0f / sqrt(ms);
    }
    for (uint i = 0; i < n; i++) { w[i] = 0.0f; }
    for (uint c = tid; c < h; c += GLUE_TG) {
        float qc = q[c];
        for (uint i = 0; i < n; i++) { float s = src[i][c] * inv[i]; w[i] = w[i] + qc * s; }
    }
    tg_sum_n(w, n, scr, lane, sg);
    for (uint i = 0; i < n; i++) { w[i] = w[i] * scale; }
#else
    for (uint i = 0; i < n; i++) { inv[i] = inv_rms(src[i], h, inv_h, eps, scr, tid, lane, sg); }
    for (uint i = 0; i < n; i++) {
        float acc = 0.0f;
        for (uint c = tid; c < h; c += GLUE_TG) { float s = src[i][c] * inv[i]; acc = acc + q[c] * s; }
        w[i] = tg_sum(acc, scr, lane, sg) * scale;
    }
#endif
    float m = w[0];
    for (uint i = 1; i < n; i++) { m = max(m, w[i]); }
    float z = 0.0f;
    for (uint i = 0; i < n; i++) { w[i] = exp(w[i] - m); z = z + w[i]; }
    for (uint i = 0; i < n; i++) { w[i] = w[i] / z; }
    for (uint c = tid; c < h; c += GLUE_TG) {
        float acc = 0.0f;
        for (uint i = 0; i < n; i++) { float s = src[i][c] * inv[i]; acc = acc + w[i] * s; }
        X[c] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// MessageGate::forward in place on X: (1 - tanh(F g)) * X + tanh(G g) * m,
// g = down [rms(X), rms(m)].
static void gate_inplace(threadgroup float *X, device const float *m, device const float *down,
                         device const float *forget, device const float *gain, uint h, uint rank,
                         float inv_h, float eps, threadgroup float *G, threadgroup float *scr,
                         uint tid, uint lane, uint sg) {
#if BAR_MERGED
    float2 ixm = inv_rms2(X, m, h, inv_h, eps, scr, tid, lane, sg);
    float ix = ixm.x;
    float im = ixm.y;
#else
    float ix = inv_rms(X, h, inv_h, eps, scr, tid, lane, sg);
    float im = inv_rms(m, h, inv_h, eps, scr, tid, lane, sg);
#endif
    for (uint r = sg; r < rank; r += NSG) {
        device const float *row = down + r * 2u * h;
        float acc = 0.0f;
        for (uint c = lane; c < h; c += 32u) { float v = X[c] * ix; acc = acc + row[c] * v; }
        for (uint c = lane; c < h; c += 32u) { float v = m[c] * im; acc = acc + row[h + c] * v; }
        acc = simd_sum(acc);
        if (lane == 0) { G[r] = acc; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = sg; c < h; c += NSG) {
        float af = 0.0f;
        float ag = 0.0f;
        for (uint r = lane; r < rank; r += 32u) {
            af = af + forget[c * rank + r] * G[r];
            ag = ag + gain[c * rank + r] * G[r];
        }
        af = simd_sum(af);
        ag = simd_sum(ag);
        if (lane == 0) {
            float f = tanh(af);
            float g = tanh(ag);
            float keep = 1.0f - f;
            float a = keep * X[c];
            float b = g * m[c];
            X[c] = a + b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void glue_pre(
    device const float *hin [[buffer(0)]],
    device const float *s0 [[buffer(1)]], device const float *s1 [[buffer(2)]],
    device const float *s2 [[buffer(3)]], device const float *s3 [[buffer(4)]],
    device const float *s4 [[buffer(5)]], device const float *s5 [[buffer(6)]],
    device const float *queries [[buffer(7)]],
    device const float *norm0 [[buffer(8)]], device const float *norm1 [[buffer(9)]],
    device const float *norm2 [[buffer(10)]],
    device const float *msg0 [[buffer(11)]], device const float *msg1 [[buffer(12)]],
    device const float *msg2 [[buffer(13)]],
    device const float *down0 [[buffer(14)]], device const float *forget0 [[buffer(15)]],
    device const float *gain0 [[buffer(16)]],
    device const float *down1 [[buffer(17)]], device const float *forget1 [[buffer(18)]],
    device const float *gain1 [[buffer(19)]],
    device const float *down2 [[buffer(20)]], device const float *forget2 [[buffer(21)]],
    device const float *gain2 [[buffer(22)]],
    device float *out [[buffer(23)]],
    constant PreArgs &a [[buffer(24)]],
    uint j [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float X[MAX_H];
    threadgroup float G[MAX_RANK];
    threadgroup float scr[SCR_N];
    const uint h = a.h;
    if (a.nq == 0u) {
        for (uint c = tid; c < h; c += GLUE_TG) { X[c] = hin[c]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        device const float *src[MAX_STATES + 2];
        device const float *st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
        for (uint i = 0; i < a.n_states; i++) { src[i] = st[i]; }
        src[a.n_states] = hin;
        uint qi = a.nq == 3u ? j : 0u;
        bar_one(queries + qi * h, src, a.n_states + 1u, h, a.inv_h, a.bar_eps, a.bar_scale, X, scr, tid, lane, sg);
    }
    if (a.has_msg == 2u) {
        // The gate runs in launches of its own (glue_gate_down, glue_gate_apply,
        // glue_gate_norm): hand them X and the two factors gate_inplace starts with.
        device const float *m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
#if BAR_MERGED
        float2 ixm = inv_rms2(X, m, h, a.inv_h, a.eps, scr, tid, lane, sg);
        float ix = ixm.x;
        float im = ixm.y;
#else
        float ix = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
        float im = inv_rms(m, h, a.inv_h, a.eps, scr, tid, lane, sg);
#endif
        for (uint c = tid; c < h; c += GLUE_TG) { out[j * h + c] = X[c]; }
        if (tid == 0u) {
            out[3u * h + 2u * j] = ix;
            out[3u * h + 2u * j + 1u] = im;
        }
        return;
    }
    if (a.has_msg != 0u) {
        device const float *m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
        device const float *dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
        device const float *fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
        device const float *gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
        gate_inplace(X, m, dw, fw, gw, h, a.rank, a.inv_h, a.eps, G, scr, tid, lane, sg);
    }
    uint ni = a.n_norms == 3u ? j : 0u;
    device const float *w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
    float inv = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
    for (uint c = tid; c < h; c += GLUE_TG) { float v = X[c] * inv; out[j * h + c] = v * w[c]; }
}

// The message queries of a loop visit: block_attn_res of each query over the
// previous pass's block states and its hidden state. One threadgroup a query.
kernel void glue_msg(
    device const float *partial [[buffer(0)]],
    device const float *s0 [[buffer(1)]], device const float *s1 [[buffer(2)]],
    device const float *s2 [[buffer(3)]], device const float *s3 [[buffer(4)]],
    device const float *s4 [[buffer(5)]], device const float *s5 [[buffer(6)]],
    device const float *queries [[buffer(7)]],
    device float *out [[buffer(8)]],
    constant PreArgs &a [[buffer(9)]],
    uint j [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float X[MAX_H];
    threadgroup float scr[SCR_N];
    const uint h = a.h;
    device const float *src[MAX_STATES + 2];
    device const float *st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    for (uint i = 0; i < a.n_states; i++) { src[i] = st[i]; }
    src[a.n_states] = partial;
    bar_one(queries + j * h, src, a.n_states + 1u, h, a.inv_h, a.bar_eps, a.bar_scale, X, scr, tid, lane, sg);
    for (uint c = tid; c < h; c += GLUE_TG) { out[j * h + c] = X[c]; }
}

// One channel of short_conv on the ring: taps oldest first, then x; the
// residual and the output scale. The newest input replaces the oldest row.
static float conv_ring(device float *ring, device const float *w, float x, uint c, uint h, uint k, uint pos,
                       float scale) {
    uint k1 = k - 1u;
    float acc = 0.0f;
    for (uint t = 0; t < k1; t++) {
        float v = ring[((pos + t) % k1) * h + c];
        float p = v * w[c * k + t];
        acc = acc + p;
    }
    float p = x * w[c * k + k1];
    acc = acc + p;
    ring[pos * h + c] = x;
    float o = acc + x;
    return o * scale;
}

kernel void glue_post_attn(
    device const float *attn [[buffer(0)]],
    device float *ring [[buffer(1)]],
    device const float *conv_w [[buffer(2)]],
    device const float *hin [[buffer(3)]],
    device const float *s0 [[buffer(4)]], device const float *s1 [[buffer(5)]],
    device const float *s2 [[buffer(6)]], device const float *s3 [[buffer(7)]],
    device const float *s4 [[buffer(8)]], device const float *s5 [[buffer(9)]],
    device const float *mlp_q [[buffer(10)]],
    device const float *msg [[buffer(11)]],
    device const float *down [[buffer(12)]], device const float *forget [[buffer(13)]],
    device const float *gain [[buffer(14)]],
    device const float *norm_w [[buffer(15)]],
    device const float *router_w [[buffer(16)]],
    device float *out [[buffer(17)]],
    constant PostArgs &a [[buffer(18)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float X[MAX_H];
    threadgroup float G[MAX_RANK];
    threadgroup float scr[SCR_N];
    const uint h = a.h;
    for (uint c = tid; c < h; c += GLUE_TG) {
        float v = conv_ring(ring, conv_w, attn[c], c, h, a.k, a.pos, a.conv_scale);
        out[c] = a.boundary != 0u ? v : hin[c] + v;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device const float *src[MAX_STATES + 2];
    device const float *st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    uint n = 0;
    for (uint i = 0; i < a.n_states; i++) { src[n++] = st[i]; }
    if (a.boundary != 0u) { src[n++] = hin; }
    src[n++] = out;
    bar_one(mlp_q, src, n, h, a.inv_h, a.bar_eps, a.bar_scale, X, scr, tid, lane, sg);
    if (a.has_msg == 2u) {
        // The gate, the norm and the scores run in launches of their own.
#if BAR_MERGED
        float2 ixm = inv_rms2(X, msg, h, a.inv_h, a.eps, scr, tid, lane, sg);
        float ix = ixm.x;
        float im = ixm.y;
#else
        float ix = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
        float im = inv_rms(msg, h, a.inv_h, a.eps, scr, tid, lane, sg);
#endif
        for (uint c = tid; c < h; c += GLUE_TG) { out[h + c] = X[c]; }
        if (tid == 0u) {
            out[2u * h] = ix;
            out[2u * h + 1u] = im;
        }
        return;
    }
    if (a.has_msg != 0u) {
        gate_inplace(X, msg, down, forget, gain, h, a.rank, a.inv_h, a.eps, G, scr, tid, lane, sg);
    }
    float inv = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
    for (uint c = tid; c < h; c += GLUE_TG) {
        float v = X[c] * inv;
        v = v * norm_w[c];
        X[c] = v;
        out[h + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = sg; e < a.experts; e += NSG) {
        device const float *row = router_w + e * h;
        float acc = 0.0f;
        for (uint c = lane; c < h; c += 32u) { acc = acc + row[c] * X[c]; }
        acc = simd_sum(acc);
        if (lane == 0) {
            float z = exp(-acc) + 1.0f;
            out[2u * h + e] = 1.0f / z;
        }
    }
}

struct GateArgs { uint h; uint rank; uint n; uint n_norms; float eps; float inv_h; uint per; };

// MessageGate::forward spread over threadgroups, for n gates at once. The
// sums are gate_inplace's, lane for lane; one threadgroup read a gate's
// weights at a fraction of the device's bandwidth.
// xa: X [n, h], then (1 / rms(X), 1 / rms(m)) a gate, as stage A wrote them.
// Step 1: g = down [rms-normed X, rms-normed m], one simdgroup a row. out: [n, rank].
kernel void glue_gate_down(
    device const float *xa [[buffer(0)]],
    device const float *msg0 [[buffer(1)]], device const float *msg1 [[buffer(2)]],
    device const float *msg2 [[buffer(3)]],
    device const float *down0 [[buffer(4)]], device const float *down1 [[buffer(5)]],
    device const float *down2 [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant GateArgs &a [[buffer(8)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint j = s / a.rank;
    const uint r = s % a.rank;
    device const float *X = xa + j * h;
    device const float *m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    device const float *dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
    const float ix = xa[a.n * h + 2u * j];
    const float im = xa[a.n * h + 2u * j + 1u];
    device const float *row = dw + r * 2u * h;
    float acc = 0.0f;
    for (uint c = lane; c < h; c += 32u) { float v = X[c] * ix; acc = acc + row[c] * v; }
    for (uint c = lane; c < h; c += 32u) { float v = m[c] * im; acc = acc + row[h + c] * v; }
    acc = simd_sum(acc);
    if (lane == 0) { out[s] = acc; }
}

// Step 2: (1 - tanh(F g)) * X + tanh(G g) * m, a.per channels a simdgroup, each
// channel with the lanes of gate_inplace. out: [n, h].
kernel void glue_gate_apply(
    device const float *xa [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device const float *msg0 [[buffer(2)]], device const float *msg1 [[buffer(3)]],
    device const float *msg2 [[buffer(4)]],
    device const float *forget0 [[buffer(5)]], device const float *forget1 [[buffer(6)]],
    device const float *forget2 [[buffer(7)]],
    device const float *gain0 [[buffer(8)]], device const float *gain1 [[buffer(9)]],
    device const float *gain2 [[buffer(10)]],
    device float *out [[buffer(11)]],
    constant GateArgs &a [[buffer(12)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint rank = a.rank;
    const uint groups = (h + a.per - 1u) / a.per;
    const uint j = s / groups;
    const uint c0 = (s % groups) * a.per;
    device const float *m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    device const float *fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
    device const float *gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
    device const float *G = g + j * rank;
    for (uint c = c0; c < min(c0 + a.per, h); c++) {
        float af = 0.0f;
        float ag = 0.0f;
        for (uint r = lane; r < rank; r += 32u) {
            af = af + fw[c * rank + r] * G[r];
            ag = ag + gw[c * rank + r] * G[r];
        }
        af = simd_sum(af);
        ag = simd_sum(ag);
        if (lane == 0) {
            float f = tanh(af);
            float gg = tanh(ag);
            float keep = 1.0f - f;
            float p = keep * xa[j * h + c];
            float q = gg * m[c];
            out[j * h + c] = p + q;
        }
    }
}

// Step 3: the weighted RMS norm that ends glue_pre and the normed input of
// glue_post_attn, one threadgroup a gate. out: [n, h].
kernel void glue_gate_norm(
    device const float *x [[buffer(0)]],
    device const float *norm0 [[buffer(1)]], device const float *norm1 [[buffer(2)]],
    device const float *norm2 [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant GateArgs &a [[buffer(5)]],
    uint j [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scr[SCR_N];
    const uint h = a.h;
    device const float *X = x + j * h;
    uint ni = a.n_norms == 3u ? j : 0u;
    device const float *w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
    float inv = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
    for (uint c = tid; c < h; c += GLUE_TG) { float v = X[c] * inv; out[j * h + c] = v * w[c]; }
}

struct RouterArgs { uint h; uint experts; };

// The router's scores, sigmoid(router_w . xn), one simdgroup an expert: the
// sums of glue_post_attn's last loop, each in a threadgroup of its own.
kernel void glue_router(
    device const float *xn [[buffer(0)]],
    device const float *router_w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RouterArgs &a [[buffer(3)]],
    uint e [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    device const float *row = router_w + e * h;
    float acc = 0.0f;
    for (uint c = lane; c < h; c += 32u) { acc = acc + row[c] * xn[c]; }
    acc = simd_sum(acc);
    if (lane == 0) {
        float z = exp(-acc) + 1.0f;
        out[e] = 1.0f / z;
    }
}

// The total order of f32::total_cmp, as a signed key.
static int total_key(float v) {
    int k = as_type<int>(v);
    k ^= int(uint(k >> 31) >> 1);
    return k;
}

// out: sel [E] | weights [k] | margin | ids [k] as f32.
kernel void glue_top8(
    device const float *scores [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant TopArgs &a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float SEL[MAX_EXPERTS];
    threadgroup int KEY[MAX_EXPERTS];
    threadgroup uint RANK[MAX_EXPERTS];
    const uint e = a.experts;
    const uint k = a.k;
    for (uint i = tid; i < e; i += GLUE_TG) {
        float v = scores[i] + bias[i];
        SEL[i] = v;
        KEY[i] = total_key(v);
        out[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < e; i += GLUE_TG) {
        int ki = KEY[i];
        uint r = 0;
        for (uint j = 0; j < e; j++) {
            int kj = KEY[j];
            r += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;
        }
        RANK[i] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = -0.0f;
        float last = 0.0f;
        float next = 0.0f;
        for (uint i = 0; i < e; i++) {
            uint r = RANK[i];
            if (r < k) { sum = sum + scores[i]; }
            if (r == k - 1u) { last = SEL[i]; }
            if (r == k) { next = SEL[i]; }
        }
        sum = sum + 1e-20f;
        uint n = 0;
        for (uint i = 0; i < e; i++) {
            if (RANK[i] < k) {
                float w = precise::divide(scores[i], sum);
                out[e + n] = w * a.scale;
                out[e + k + 1u + n] = float(i);
                n++;
            }
        }
        out[e + k] = last - next;
    }
}

// The routed experts as the MoE kernels read them: the ids [k], ascending as
// glue_top8 wrote them, then the bits of their weights [k].
// Lever top8_par (night of 2026-12-11): glue_top8 without the one-thread
// tail. The scores are staged in threadgroup memory, the k selected experts
// placed by a parallel count, and the k weights divided by k threads. The sum
// is still one thread's, over the same values in the same ascending order.
kernel void glue_top8_par(
    device const float *scores [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant TopArgs &a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float SEL[MAX_EXPERTS];
    threadgroup float SCO[MAX_EXPERTS];
    threadgroup int KEY[MAX_EXPERTS];
    threadgroup uint RANK[MAX_EXPERTS];
    threadgroup uint IDX[MAX_EXPERTS];
    threadgroup float LN[2];
    threadgroup float SUM[1];
    const uint e = a.experts;
    const uint k = a.k;
    for (uint i = tid; i < e; i += GLUE_TG) {
        float s = scores[i];
        float v = s + bias[i];
        SCO[i] = s;
        SEL[i] = v;
        KEY[i] = total_key(v);
        out[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < e; i += GLUE_TG) {
        int ki = KEY[i];
        uint r = 0;
        for (uint j = 0; j < e; j++) {
            int kj = KEY[j];
            r += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;
        }
        RANK[i] = r;
        if (r == k - 1u) { LN[0] = SEL[i]; }
        if (r == k) { LN[1] = SEL[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < e; i += GLUE_TG) {
        if (RANK[i] < k) {
            uint n = 0;
            for (uint j = 0; j < i; j++) { n += RANK[j] < k ? 1u : 0u; }
            IDX[n] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = -0.0f;
        for (uint n = 0; n < k; n++) { sum = sum + SCO[IDX[n]]; }
        sum = sum + 1e-20f;
        SUM[0] = sum;
        out[e + k] = LN[0] - LN[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = tid; n < k; n += GLUE_TG) {
        uint i = IDX[n];
        float w = precise::divide(SCO[i], SUM[0]);
        out[e + n] = w * a.scale;
        out[e + k + 1u + n] = float(i);
    }
}
// Lever glue_unroll (night of 2026-12-11): glue_gate_down, glue_gate_apply
// and glue_router with their loads issued ahead. Each lane's sum is the
// served chain, term for term in the same order; only the loads move.
kernel void glue_gate_down_u(
    device const float *xa [[buffer(0)]],
    device const float *msg0 [[buffer(1)]], device const float *msg1 [[buffer(2)]],
    device const float *msg2 [[buffer(3)]],
    device const float *down0 [[buffer(4)]], device const float *down1 [[buffer(5)]],
    device const float *down2 [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant GateArgs &a [[buffer(8)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint j = s / a.rank;
    const uint r = s % a.rank;
    device const float *X = xa + j * h;
    device const float *m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    device const float *dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
    const float ix = xa[a.n * h + 2u * j];
    const float im = xa[a.n * h + 2u * j + 1u];
    device const float *row = dw + r * 2u * h;
    float acc = 0.0f;
    uint c = lane;
    for (; c + 96u < h; c += 128u) {
        float x0 = X[c], x1 = X[c + 32u], x2 = X[c + 64u], x3 = X[c + 96u];
        float w0 = row[c], w1 = row[c + 32u], w2 = row[c + 64u], w3 = row[c + 96u];
        float v;
        v = x0 * ix; acc = acc + w0 * v;
        v = x1 * ix; acc = acc + w1 * v;
        v = x2 * ix; acc = acc + w2 * v;
        v = x3 * ix; acc = acc + w3 * v;
    }
    for (; c < h; c += 32u) { float v = X[c] * ix; acc = acc + row[c] * v; }
    device const float *row2 = row + h;
    c = lane;
    for (; c + 96u < h; c += 128u) {
        float x0 = m[c], x1 = m[c + 32u], x2 = m[c + 64u], x3 = m[c + 96u];
        float w0 = row2[c], w1 = row2[c + 32u], w2 = row2[c + 64u], w3 = row2[c + 96u];
        float v;
        v = x0 * im; acc = acc + w0 * v;
        v = x1 * im; acc = acc + w1 * v;
        v = x2 * im; acc = acc + w2 * v;
        v = x3 * im; acc = acc + w3 * v;
    }
    for (; c < h; c += 32u) { float v = m[c] * im; acc = acc + row2[c] * v; }
    acc = simd_sum(acc);
    if (lane == 0) { out[s] = acc; }
}

kernel void glue_gate_apply_u(
    device const float *xa [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device const float *msg0 [[buffer(2)]], device const float *msg1 [[buffer(3)]],
    device const float *msg2 [[buffer(4)]],
    device const float *forget0 [[buffer(5)]], device const float *forget1 [[buffer(6)]],
    device const float *forget2 [[buffer(7)]],
    device const float *gain0 [[buffer(8)]], device const float *gain1 [[buffer(9)]],
    device const float *gain2 [[buffer(10)]],
    device float *out [[buffer(11)]],
    constant GateArgs &a [[buffer(12)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint rank = a.rank;
    const uint groups = (h + a.per - 1u) / a.per;
    const uint j = s / groups;
    const uint c0 = (s % groups) * a.per;
    const uint c1 = min(c0 + a.per, h);
    device const float *m = j == 0u ? msg0 : (j == 1u ? msg1 : msg2);
    device const float *fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
    device const float *gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
    device const float *G = g + j * rank;
    for (uint c = c0; c < c1; c += 4u) {
        float af[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float ag[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint r = lane; r < rank; r += 32u) {
            float gr = G[r];
            for (uint t = 0u; t < 4u; t++) {
                if (c + t < c1) {
                    af[t] = af[t] + fw[(c + t) * rank + r] * gr;
                    ag[t] = ag[t] + gw[(c + t) * rank + r] * gr;
                }
            }
        }
        for (uint t = 0u; t < 4u; t++) { af[t] = simd_sum(af[t]); ag[t] = simd_sum(ag[t]); }
        if (lane == 0) {
            for (uint t = 0u; t < 4u && c + t < c1; t++) {
                float f = tanh(af[t]);
                float gg = tanh(ag[t]);
                float keep = 1.0f - f;
                float p = keep * xa[j * h + c + t];
                float q = gg * m[c + t];
                out[j * h + c + t] = p + q;
            }
        }
    }
}

kernel void glue_router_u(
    device const float *xn [[buffer(0)]],
    device const float *router_w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RouterArgs &a [[buffer(3)]],
    uint e [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    device const float *row = router_w + e * h;
    float acc = 0.0f;
    uint c = lane;
    for (; c + 96u < h; c += 128u) {
        float w0 = row[c], w1 = row[c + 32u], w2 = row[c + 64u], w3 = row[c + 96u];
        float x0 = xn[c], x1 = xn[c + 32u], x2 = xn[c + 64u], x3 = xn[c + 96u];
        acc = acc + w0 * x0;
        acc = acc + w1 * x1;
        acc = acc + w2 * x2;
        acc = acc + w3 * x3;
    }
    for (; c < h; c += 32u) { acc = acc + row[c] * xn[c]; }
    acc = simd_sum(acc);
    if (lane == 0) {
        float z = exp(-acc) + 1.0f;
        out[e] = 1.0f / z;
    }
}

kernel void glue_sel(
    device const float *top [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant TopArgs &a [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    const uint e = a.experts;
    const uint k = a.k;
    if (i >= k) { return; }
    out[i] = uint(top[e + k + 1u + i]);
    out[k + i] = as_type<uint>(top[e + i]);
}

kernel void glue_post_mlp(
    device const float *m [[buffer(0)]],
    device float *ring [[buffer(1)]],
    device const float *conv_w [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ConvArgs &a [[buffer(5)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= a.h) { return; }
    float v = conv_ring(ring, conv_w, m[c], c, a.h, a.k, a.pos, a.conv_scale);
    out[c] = residual[c] + v;
}

// The ring in logical order, oldest row first: what SlotCache holds.
kernel void glue_ring_state(
    device const float *ring [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant ConvArgs &a [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    uint k1 = a.k - 1u;
    if (i >= k1 * a.h) { return; }
    uint t = i / a.h;
    uint c = i % a.h;
    out[i] = ring[((a.pos + t) % k1) * a.h + c];
}
// ---- Several rows of one call (additive): each row bit for bit the one-row kernel's, its inputs at
// row * stride in stacked buffers. RowsGlue: rows, per (groups or gates a row), hs (stride of h and the
// states), ms (stride of the messages), mo (first message read, in rows of h), xs, xo (stride and offset
// of a stacked input), os (stride of the output). ----
struct RowsGlue { uint n; uint per; uint hs; uint ms; uint mo; uint xs; uint xo; uint os; };

// conv_ring for row `row` of a call whose inputs are xs (row r at r * h), the ring left as it is: history
// entry L is the ring's (oldest first, from pos0) below k1, the call's row L - k1 above.
static float conv_ring_rows(device const float *ring, device const float *w, device const float *xs, float x, uint row,
                            uint c, uint h, uint k, uint pos0, float scale) {
    uint k1 = k - 1u;
    float acc = 0.0f;
    for (uint t = 0; t < k1; t++) {
        uint L = row + t;
        float v = L < k1 ? ring[((pos0 + L) % k1) * h + c] : xs[(ulong)(L - k1) * h + c];
        float p = v * w[c * k + t];
        acc = acc + p;
    }
    float p = x * w[c * k + k1];
    acc = acc + p;
    float o = acc + x;
    return o * scale;
}

struct CommitArgs { uint c; uint k; uint pos; uint keep; uint stride; uint off; };

// The first `keep` rows of a call's inputs pushed into a ring, oldest first.
kernel void glue_ring_commit(
    device const float *x [[buffer(0)]],
    device float *ring [[buffer(1)]],
    constant CommitArgs &a [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= a.c) { return; }
    const uint k1 = a.k - 1u;
    for (uint j = 0; j < a.keep; j++) {
        ring[((a.pos + j) % k1) * a.c + c] = x[(ulong)j * a.stride + a.off + c];
    }
}

kernel void glue_pre_rows(
    device const float *hin [[buffer(0)]],
    device const float *s0 [[buffer(1)]], device const float *s1 [[buffer(2)]],
    device const float *s2 [[buffer(3)]], device const float *s3 [[buffer(4)]],
    device const float *s4 [[buffer(5)]], device const float *s5 [[buffer(6)]],
    device const float *queries [[buffer(7)]],
    device const float *norm0 [[buffer(8)]], device const float *norm1 [[buffer(9)]],
    device const float *norm2 [[buffer(10)]],
    device const float *msgs [[buffer(11)]],
    device float *out [[buffer(12)]],
    constant PreArgs &a [[buffer(13)]],
    constant RowsGlue &rg [[buffer(14)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float X[MAX_H];
    threadgroup float scr[32];
    const uint h = a.h;
    const uint row = tg / rg.per;
    const uint j = tg % rg.per;
    device const float *hr = hin + (ulong)row * rg.hs;
    if (a.nq == 0u) {
        for (uint c = tid; c < h; c += GLUE_TG) { X[c] = hr[c]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        device const float *src[MAX_STATES + 2];
        device const float *st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
        for (uint i = 0; i < a.n_states; i++) { src[i] = st[i] + (ulong)row * rg.hs; }
        src[a.n_states] = hr;
        uint qi = a.nq == 3u ? j : 0u;
        bar_one(queries + qi * h, src, a.n_states + 1u, h, a.inv_h, a.bar_eps, a.bar_scale, X, scr, tid, lane, sg);
    }
    if (a.has_msg == 2u) {
        device const float *m = msgs + (ulong)row * rg.ms + (rg.mo + j) * h;
        device float *blk = out + (ulong)row * rg.os;
        float ix = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
        float im = inv_rms(m, h, a.inv_h, a.eps, scr, tid, lane, sg);
        for (uint c = tid; c < h; c += GLUE_TG) { blk[j * h + c] = X[c]; }
        if (tid == 0u) {
            blk[rg.per * h + 2u * j] = ix;
            blk[rg.per * h + 2u * j + 1u] = im;
        }
        return;
    }
    uint ni = a.n_norms == 3u ? j : 0u;
    device const float *w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
    float inv = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
    device float *blk = out + (ulong)row * rg.os;
    for (uint c = tid; c < h; c += GLUE_TG) { float v = X[c] * inv; blk[j * h + c] = v * w[c]; }
}

kernel void glue_msg_rows(
    device const float *partial [[buffer(0)]],
    device const float *s0 [[buffer(1)]], device const float *s1 [[buffer(2)]],
    device const float *s2 [[buffer(3)]], device const float *s3 [[buffer(4)]],
    device const float *s4 [[buffer(5)]], device const float *s5 [[buffer(6)]],
    device const float *queries [[buffer(7)]],
    device float *out [[buffer(8)]],
    constant PreArgs &a [[buffer(9)]],
    constant RowsGlue &rg [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float X[MAX_H];
    threadgroup float scr[32];
    const uint h = a.h;
    const uint row = tg / rg.per;
    const uint j = tg % rg.per;
    device const float *src[MAX_STATES + 2];
    device const float *st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
    for (uint i = 0; i < a.n_states; i++) { src[i] = st[i] + (ulong)row * rg.hs; }
    src[a.n_states] = partial + (ulong)row * rg.hs;
    bar_one(queries + j * h, src, a.n_states + 1u, h, a.inv_h, a.bar_eps, a.bar_scale, X, scr, tid, lane, sg);
    device float *blk = out + (ulong)row * rg.os;
    for (uint c = tid; c < h; c += GLUE_TG) { blk[j * h + c] = X[c]; }
}

kernel void glue_post_attn_rows(
    device const float *attn [[buffer(0)]],
    device const float *ring [[buffer(1)]],
    device const float *conv_w [[buffer(2)]],
    device const float *hin [[buffer(3)]],
    device const float *s0 [[buffer(4)]], device const float *s1 [[buffer(5)]],
    device const float *s2 [[buffer(6)]], device const float *s3 [[buffer(7)]],
    device const float *s4 [[buffer(8)]], device const float *s5 [[buffer(9)]],
    device const float *mlp_q [[buffer(10)]],
    device const float *msgs [[buffer(11)]],
    device const float *norm_w [[buffer(12)]],
    device float *out0 [[buffer(13)]],
    constant PostArgs &a [[buffer(14)]],
    constant RowsGlue &rg [[buffer(15)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // One threadgroup a row: a row reads the call's attention outputs and the ring, never another row's output,
    // so the rows run side by side, each with the one-row arithmetic.
    threadgroup float X[MAX_H];
    threadgroup float scr[32];
    const uint h = a.h;
    {
        device const float *at = attn + (ulong)row * h;
        device const float *hr = hin + (ulong)row * rg.hs;
        device float *out = out0 + (ulong)row * rg.os;
        for (uint c = tid; c < h; c += GLUE_TG) {
            float v = conv_ring_rows(ring, conv_w, attn, at[c], row, c, h, a.k, a.pos, a.conv_scale);
            out[c] = a.boundary != 0u ? v : hr[c] + v;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        device const float *src[MAX_STATES + 2];
        device const float *st[MAX_STATES] = { s0, s1, s2, s3, s4, s5 };
        uint n = 0;
        for (uint i = 0; i < a.n_states; i++) { src[n++] = st[i] + (ulong)row * rg.hs; }
        if (a.boundary != 0u) { src[n++] = hr; }
        src[n++] = out;
        bar_one(mlp_q, src, n, h, a.inv_h, a.bar_eps, a.bar_scale, X, scr, tid, lane, sg);
        if (a.has_msg == 2u) {
            device const float *msg = msgs + (ulong)row * rg.ms + rg.mo * h;
            float ix = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
            float im = inv_rms(msg, h, a.inv_h, a.eps, scr, tid, lane, sg);
            for (uint c = tid; c < h; c += GLUE_TG) { out[h + c] = X[c]; }
            if (tid == 0u) {
                out[2u * h] = ix;
                out[2u * h + 1u] = im;
            }
        } else {
            float inv = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
            for (uint c = tid; c < h; c += GLUE_TG) {
                float v = X[c] * inv;
                v = v * norm_w[c];
                X[c] = v;
                out[h + c] = v;
            }
        }
    }
}

kernel void glue_gate_down_rows(
    device const float *xa [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const float *down0 [[buffer(2)]], device const float *down1 [[buffer(3)]],
    device const float *down2 [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant GateArgs &a [[buffer(6)]],
    constant RowsGlue &rg [[buffer(7)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint gi = s / a.rank;
    const uint r = s % a.rank;
    const uint row = gi / rg.per;
    const uint j = gi % rg.per;
    device const float *blk = xa + (ulong)row * rg.xs + rg.xo;
    device const float *X = blk + j * h;
    device const float *m = msgs + (ulong)row * rg.ms + (rg.mo + j) * h;
    device const float *dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
    const float ix = blk[rg.per * h + 2u * j];
    const float im = blk[rg.per * h + 2u * j + 1u];
    device const float *wr = dw + r * 2u * h;
    float acc = 0.0f;
    for (uint c = lane; c < h; c += 32u) { float v = X[c] * ix; acc = acc + wr[c] * v; }
    for (uint c = lane; c < h; c += 32u) { float v = m[c] * im; acc = acc + wr[h + c] * v; }
    acc = simd_sum(acc);
    if (lane == 0) { out[s] = acc; }
}

kernel void glue_gate_apply_rows(
    device const float *xa [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device const float *msgs [[buffer(2)]],
    device const float *forget0 [[buffer(3)]], device const float *forget1 [[buffer(4)]],
    device const float *forget2 [[buffer(5)]],
    device const float *gain0 [[buffer(6)]], device const float *gain1 [[buffer(7)]],
    device const float *gain2 [[buffer(8)]],
    device float *out [[buffer(9)]],
    constant GateArgs &a [[buffer(10)]],
    constant RowsGlue &rg [[buffer(11)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint rank = a.rank;
    const uint groups = (h + a.per - 1u) / a.per;
    const uint gi = s / groups;
    const uint c0 = (s % groups) * a.per;
    const uint row = gi / rg.per;
    const uint j = gi % rg.per;
    device const float *X = xa + (ulong)row * rg.xs + rg.xo + j * h;
    device const float *m = msgs + (ulong)row * rg.ms + (rg.mo + j) * h;
    device const float *fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
    device const float *gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
    device const float *G = g + gi * rank;
    for (uint c = c0; c < min(c0 + a.per, h); c++) {
        float af = 0.0f;
        float ag = 0.0f;
        for (uint r = lane; r < rank; r += 32u) {
            af = af + fw[c * rank + r] * G[r];
            ag = ag + gw[c * rank + r] * G[r];
        }
        af = simd_sum(af);
        ag = simd_sum(ag);
        if (lane == 0) {
            float f = tanh(af);
            float gg = tanh(ag);
            float keep = 1.0f - f;
            float p = keep * X[c];
            float q = gg * m[c];
            out[gi * h + c] = p + q;
        }
    }
}

kernel void glue_gate_norm_rows(
    device const float *x [[buffer(0)]],
    device const float *norm0 [[buffer(1)]], device const float *norm1 [[buffer(2)]],
    device const float *norm2 [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant GateArgs &a [[buffer(5)]],
    constant RowsGlue &rg [[buffer(6)]],
    uint gi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scr[32];
    const uint h = a.h;
    const uint j = gi % rg.per;
    device const float *X = x + gi * h;
    uint ni = a.n_norms == 3u ? j : 0u;
    device const float *w = ni == 0u ? norm0 : (ni == 1u ? norm1 : norm2);
    float inv = inv_rms(X, h, a.inv_h, a.eps, scr, tid, lane, sg);
    for (uint c = tid; c < h; c += GLUE_TG) { float v = X[c] * inv; out[gi * h + c] = v * w[c]; }
}

kernel void glue_router_rows(
    device const float *xn [[buffer(0)]],
    device const float *router_w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RouterArgs &a [[buffer(3)]],
    constant RowsGlue &rg [[buffer(4)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint row = s / a.experts;
    const uint e = s % a.experts;
    device const float *x = xn + (ulong)row * rg.xs + rg.xo;
    device const float *wr = router_w + e * h;
    float acc = 0.0f;
    for (uint c = lane; c < h; c += 32u) { acc = acc + wr[c] * x[c]; }
    acc = simd_sum(acc);
    if (lane == 0) {
        float z = exp(-acc) + 1.0f;
        out[s] = 1.0f / z;
    }
}

// ---- The same sums with each weight read once for every row of the call (at most 8 rows). ----

// glue_gate_down_rows with s = j * rank + r: each call row keeps its own sum, the same chain.
kernel void glue_gate_down_wide(
    device const float *xa [[buffer(0)]],
    device const float *msgs [[buffer(1)]],
    device const float *down0 [[buffer(2)]], device const float *down1 [[buffer(3)]],
    device const float *down2 [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant GateArgs &a [[buffer(6)]],
    constant RowsGlue &rg [[buffer(7)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint j = s / a.rank;
    const uint r = s % a.rank;
    device const float *dw = j == 0u ? down0 : (j == 1u ? down1 : down2);
    device const float *wr = dw + r * 2u * h;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float ix[8];
    float im[8];
    for (uint row = 0u; row < 8u; row++) {
        if (row < rg.n) {
            device const float *blk = xa + (ulong)row * rg.xs + rg.xo;
            ix[row] = blk[rg.per * h + 2u * j];
            im[row] = blk[rg.per * h + 2u * j + 1u];
        }
    }
    for (uint c = lane; c < h; c += 32u) {
        const float w = wr[c];
        for (uint row = 0u; row < 8u; row++) {
            if (row < rg.n) {
                device const float *X = xa + (ulong)row * rg.xs + rg.xo + j * h;
                float v = X[c] * ix[row];
                acc[row] = acc[row] + w * v;
            }
        }
    }
    for (uint c = lane; c < h; c += 32u) {
        const float w = wr[h + c];
        for (uint row = 0u; row < 8u; row++) {
            if (row < rg.n) {
                device const float *m = msgs + (ulong)row * rg.ms + (rg.mo + j) * h;
                float v = m[c] * im[row];
                acc[row] = acc[row] + w * v;
            }
        }
    }
    for (uint row = 0u; row < 8u; row++) {
        if (row < rg.n) {
            const float t = simd_sum(acc[row]);
            if (lane == 0) { out[(row * rg.per + j) * a.rank + r] = t; }
        }
    }
}

// glue_gate_apply_rows with s = j * groups + channel group: the forget and gain weights read once.
kernel void glue_gate_apply_wide(
    device const float *xa [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device const float *msgs [[buffer(2)]],
    device const float *forget0 [[buffer(3)]], device const float *forget1 [[buffer(4)]],
    device const float *forget2 [[buffer(5)]],
    device const float *gain0 [[buffer(6)]], device const float *gain1 [[buffer(7)]],
    device const float *gain2 [[buffer(8)]],
    device float *out [[buffer(9)]],
    constant GateArgs &a [[buffer(10)]],
    constant RowsGlue &rg [[buffer(11)]],
    uint s [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    const uint rank = a.rank;
    const uint groups = (h + a.per - 1u) / a.per;
    const uint j = s / groups;
    const uint c0 = (s % groups) * a.per;
    device const float *fw = j == 0u ? forget0 : (j == 1u ? forget1 : forget2);
    device const float *gw = j == 0u ? gain0 : (j == 1u ? gain1 : gain2);
    for (uint c = c0; c < min(c0 + a.per, h); c++) {
        float af[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float ag[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint r = lane; r < rank; r += 32u) {
            const float f = fw[c * rank + r];
            const float q = gw[c * rank + r];
            for (uint row = 0u; row < 8u; row++) {
                if (row < rg.n) {
                    const float G = g[(row * rg.per + j) * rank + r];
                    af[row] = af[row] + f * G;
                    ag[row] = ag[row] + q * G;
                }
            }
        }
        for (uint row = 0u; row < 8u; row++) {
            if (row < rg.n) {
                const float sf = simd_sum(af[row]);
                const float sg2 = simd_sum(ag[row]);
                if (lane == 0) {
                    const uint gi = row * rg.per + j;
                    device const float *X = xa + (ulong)row * rg.xs + rg.xo + j * h;
                    device const float *m = msgs + (ulong)row * rg.ms + (rg.mo + j) * h;
                    float f = tanh(sf);
                    float gg = tanh(sg2);
                    float keep = 1.0f - f;
                    float p = keep * X[c];
                    float q = gg * m[c];
                    out[gi * h + c] = p + q;
                }
            }
        }
    }
}

// glue_router_rows with s = expert: the router row read once for every call row.
kernel void glue_router_wide(
    device const float *xn [[buffer(0)]],
    device const float *router_w [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant RouterArgs &a [[buffer(3)]],
    constant RowsGlue &rg [[buffer(4)]],
    uint e [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = a.h;
    device const float *wr = router_w + e * h;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint c = lane; c < h; c += 32u) {
        const float w = wr[c];
        for (uint row = 0u; row < 8u; row++) {
            if (row < rg.n) {
                device const float *x = xn + (ulong)row * rg.xs + rg.xo;
                acc[row] = acc[row] + w * x[c];
            }
        }
    }
    for (uint row = 0u; row < 8u; row++) {
        if (row < rg.n) {
            const float t = simd_sum(acc[row]);
            if (lane == 0) {
                float z = exp(-t) + 1.0f;
                out[row * a.experts + e] = 1.0f / z;
            }
        }
    }
}

kernel void glue_top8_rows(
    device const float *scores0 [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *out0 [[buffer(2)]],
    constant TopArgs &a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    // glue_top8_par a row (the served one-row form since 2026-12-11): the k selected experts placed by a parallel
    // count and their weights divided by k threads; the sum one thread's, over the same values in the same order.
    threadgroup float SEL[MAX_EXPERTS];
    threadgroup float SCO[MAX_EXPERTS];
    threadgroup int KEY[MAX_EXPERTS];
    threadgroup uint RANK[MAX_EXPERTS];
    threadgroup uint IDX[MAX_EXPERTS];
    threadgroup float LN[2];
    threadgroup float SUM[1];
    const uint e = a.experts;
    const uint k = a.k;
    device const float *scores = scores0 + (ulong)row * e;
    device float *out = out0 + (ulong)row * (e + 2u * k + 1u);
    for (uint i = tid; i < e; i += GLUE_TG) {
        float s = scores[i];
        float v = s + bias[i];
        SCO[i] = s;
        SEL[i] = v;
        KEY[i] = total_key(v);
        out[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < e; i += GLUE_TG) {
        int ki = KEY[i];
        uint r = 0;
        for (uint j = 0; j < e; j++) {
            int kj = KEY[j];
            r += (kj > ki || (kj == ki && j < i)) ? 1u : 0u;
        }
        RANK[i] = r;
        if (r == k - 1u) { LN[0] = SEL[i]; }
        if (r == k) { LN[1] = SEL[i]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < e; i += GLUE_TG) {
        if (RANK[i] < k) {
            uint n = 0;
            for (uint j = 0; j < i; j++) { n += RANK[j] < k ? 1u : 0u; }
            IDX[n] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = -0.0f;
        for (uint n = 0; n < k; n++) { sum = sum + SCO[IDX[n]]; }
        sum = sum + 1e-20f;
        SUM[0] = sum;
        out[e + k] = LN[0] - LN[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint n = tid; n < k; n += GLUE_TG) {
        uint i = IDX[n];
        float w = precise::divide(SCO[i], SUM[0]);
        out[e + n] = w * a.scale;
        out[e + k + 1u + n] = float(i);
    }
}

// Every row's ids, then every row's weight bits: the routing buffer of the several-row MoE.
kernel void glue_sel_rows(
    device const float *top [[buffer(0)]],
    device uint *out [[buffer(1)]],
    constant TopArgs &a [[buffer(2)]],
    constant RowsGlue &rg [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    const uint e = a.experts;
    const uint k = a.k;
    if (i >= rg.n * k) { return; }
    const uint row = i / k;
    const uint ii = i % k;
    device const float *t = top + (ulong)row * (e + 2u * k + 1u);
    out[i] = uint(t[e + k + 1u + ii]);
    out[rg.n * k + i] = as_type<uint>(t[e + ii]);
}

kernel void glue_post_mlp_rows(
    device const float *m [[buffer(0)]],
    device const float *ring [[buffer(1)]],
    device const float *conv_w [[buffer(2)]],
    device const float *residual [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ConvArgs &a [[buffer(5)]],
    constant RowsGlue &rg [[buffer(6)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= a.h) { return; }
    for (uint row = 0; row < rg.n; row++) {
        float v = conv_ring_rows(ring, conv_w, m, m[(ulong)row * a.h + c], row, c, a.h, a.k, a.pos, a.conv_scale);
        out[(ulong)row * a.h + c] = residual[(ulong)row * rg.xs + c] + v;
    }
}
"#;

/// A constant struct of the MSL as its 4-byte words, in field order: `u32`
/// fields as they are, `f32` fields by their bits.
#[derive(Default)]
struct Words(Vec<u32>);

impl Words {
    fn u(mut self, v: usize) -> Self {
        self.0.push(u32::try_from(v).expect("a kernel argument fits u32"));
        self
    }
    fn f(mut self, v: f32) -> Self {
        self.0.push(v.to_bits());
        self
    }
}

/// The scale of `short_conv`: `out / sqrt(K + 1)` is candle's `affine` with
/// `mul = 1 / sqrt(K + 1)` in f64, narrowed to f32 by the kernel.
pub fn conv_scale(k: usize) -> f32 {
    (1.0 / ((k + 1) as f64).sqrt()) as f32
}

/// The weights of one message gate (`layers::MessageGate`).
#[derive(Clone, Copy)]
pub struct GateW<'a> {
    /// `[rank, 2H]`.
    pub down: &'a Tensor,
    /// `[H, rank]`.
    pub forget: &'a Tensor,
    /// `[H, rank]`.
    pub gain: &'a Tensor,
}

/// What [`Glue::pre`] reads: the attention-input half of a visit.
pub struct PreInputs<'a> {
    /// The layer input `[1, H]`.
    pub h: &'a Tensor,
    /// The block states before this layer, each `[1, H]`.
    pub states: &'a [Tensor],
    /// The attention-input queries `[nq, H]`, 1 in a sliding layer and 3 in a
    /// full one; `None` in layer 0, whose input is `h` itself.
    pub queries: Option<&'a Tensor>,
    /// `norms_in`: 1 in a sliding layer, 3 in a full one.
    pub norms: &'a [Tensor],
    /// The query, key and value messages and their gates, in the loop passes after the first.
    pub gates: Option<([&'a Tensor; 3], [GateW<'a>; 3])>,
    pub sliding: bool,
    pub eps: f64,
}

/// What [`Glue::post_attn`] reads.
pub struct PostAttnInputs<'a> {
    /// The attention output `[1, H]`.
    pub attn_out: &'a Tensor,
    /// The layer input `[1, H]` (the block residual).
    pub h: &'a Tensor,
    /// The block states before this layer.
    pub states: &'a [Tensor],
    pub boundary: bool,
    /// `post_attention_convolution` `[H, K]`.
    pub conv_w: &'a Tensor,
    /// `mlp_input` `[1, H]`.
    pub mlp_query: &'a Tensor,
    /// The MLP message and its gate.
    pub gate: Option<(&'a Tensor, GateW<'a>)>,
    /// `post_attention_layernorm` `[H]`.
    pub norm: &'a Tensor,
    /// `router_w` `[E, H]`.
    pub router_w: &'a Tensor,
    pub eps: f64,
}

/// The outputs of [`Glue::post_attn`], views of one device buffer.
pub struct PostAttn {
    /// The residual after attention `[1, H]`: what `post_mlp` adds to.
    pub residual: Tensor,
    /// The normed MLP input `[1, H]`.
    pub xn: Tensor,
    /// `sigmoid(xn @ router_w.T)` `[E]`, before the bias.
    pub scores: Tensor,
}

/// The outputs of [`Glue::top8`], views of one device buffer.
pub struct Top8 {
    /// `score + bias` of every expert `[E]`: what the top k selected on.
    pub sel: Tensor,
    /// The weights of the chosen experts `[k]`, aligned with `ids`.
    pub weights: Tensor,
    /// The k-th minus the (k+1)-th largest `sel` `[1]`.
    pub margin: Tensor,
    /// The chosen experts ascending `[k]`, as f32 (exact below 2^24).
    pub ids: Tensor,
    /// The whole output `[E + 2k + 1]`, `sel | weights | margin | ids`: what
    /// one read back to the host takes.
    pub raw: Tensor,
}

/// What [`Top8::read`] brings back to the host.
pub struct TopRead {
    pub sel: Vec<f32>,
    pub weights: Vec<f32>,
    pub margin: f32,
    pub ids: Vec<u32>,
}

impl Top8 {
    /// Read the output back once and split it: `sel`, the weights, the
    /// margin and the expert ids, for `layers::Routing`.
    pub fn read(&self, k: usize) -> Result<TopRead> {
        let v = self.raw.to_vec1::<f32>()?;
        if v.len() < 2 * k + 2 {
            candle_core::bail!("top8 output of {} values for k = {k}", v.len());
        }
        let e = v.len() - 2 * k - 1;
        let ids = v[e + k + 1..].iter().map(|&x| x as u32).collect();
        Ok(TopRead { sel: v[..e].to_vec(), weights: v[e..e + k].to_vec(), margin: v[e + k], ids })
    }
}

/// The two convolution rings of one layer visit (post-attention and
/// post-MLP) while the fused glue steps it, with what reads them back.
pub struct FusedRings {
    pub attn: ConvRing,
    pub mlp: ConvRing,
    glue: std::sync::Arc<Glue>,
    /// A one-element f32 tensor on the device: the carrier of the read-back launch.
    like: Tensor,
}

impl std::fmt::Debug for FusedRings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FusedRings {{ attn: pos {}, mlp: pos {} }}", self.attn.pos, self.mlp.pos)
    }
}

impl FusedRings {
    /// The kernels these rings belong to.
    pub fn glue(&self) -> &std::sync::Arc<Glue> {
        &self.glue
    }

    /// Rings filled with the states `[k - 1, c]` oldest row first (`None`:
    /// zeros, the state of an empty slot).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        glue: std::sync::Arc<Glue>,
        device: &Device,
        c: usize,
        k_attn: usize,
        attn: Option<&Tensor>,
        k_mlp: usize,
        mlp: Option<&Tensor>,
    ) -> Result<Self> {
        Ok(Self {
            attn: ConvRing::new(device, k_attn, c, attn)?,
            mlp: ConvRing::new(device, k_mlp, c, mlp)?,
            glue,
            like: Tensor::zeros(1, DType::F32, device)?,
        })
    }

    /// The two states `[k - 1, c]`, oldest row first, as new device tensors.
    pub fn states(&self) -> Result<(Tensor, Tensor)> {
        Ok((self.attn.state(&self.glue, &self.like)?, self.mlp.state(&self.glue, &self.like)?))
    }
}

/// A convolution state as a ring of `K - 1` rows of `C` on the device.
pub struct ConvRing {
    buf: Buf,
    k: usize,
    c: usize,
    /// The physical row of the oldest input.
    pos: usize,
}

impl ConvRing {
    /// A ring for a kernel of `k` taps over `c` channels, from a state
    /// `[k - 1, c]` oldest row first (what `SlotCache` holds), or zeros.
    pub fn new(device: &Device, k: usize, c: usize, state: Option<&Tensor>) -> Result<Self> {
        if k < 2 {
            candle_core::bail!("ConvRing: kernel size {k} has no state");
        }
        let host = match state {
            Some(s) => {
                if s.dims() != [k - 1, c] {
                    candle_core::bail!("ConvRing: state {:?} for [{}, {c}]", s.dims(), k - 1);
                }
                s.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
            }
            None => vec![0f32; (k - 1) * c],
        };
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let buf = {
            let Device::Metal(dev) = device else { candle_core::bail!("ConvRing wants a Metal device") };
            dev.new_buffer_with_data(&host)?
        };
        #[cfg(llvq_cuda)]
        let buf = {
            let Device::Cuda(dev) = device else { candle_core::bail!("ConvRing wants a CUDA device") };
            dev.cuda_stream().clone_htod(&host).map_err(|e| candle_core::Error::msg(format!("ConvRing: upload: {e}")))?
        };
        Ok(Self { buf, k, c, pos: 0 })
    }

    /// The state `[k - 1, c]`, oldest row first.
    pub fn state(&self, glue: &Glue, like: &Tensor) -> Result<Tensor> {
        let args = Words::default().u(self.c).u(self.k).u(self.pos).f(0.0);
        let n = (self.k - 1) * self.c;
        let op = Launch {
            name: "glue-ring-state",
            pipe: &glue.ring_state,
            args: vec![Arg::Owned(&self.buf, false), Arg::Out, Arg::Bytes(args)],
            out_elems: n,
            out_shape: Shape::from((self.k - 1, self.c)),
            out_dtype: DType::F32,
            grid: Grid::Threads(n),
        };
        like.apply_op1_no_bwd(&op)
    }
}

/// The compiled kernels.
pub struct Glue {
    pre: Pipe,
    post_attn: Pipe,
    top8: Pipe,
    post_mlp: Pipe,
    ring_state: Pipe,
    sel: Pipe,
    msg: Pipe,
    router: Pipe,
    gate_down: Pipe,
    gate_apply: Pipe,
    gate_norm: Pipe,
    /// The several-row kernels, in [`ROW_NAMES`] order.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    rows: Vec<Pipe>,
    /// `glue_pre`, `glue_post_attn` and `glue_msg` compiled with `BAR_MERGED`: the block residual's sums of every
    /// source in one pass and one reduction, the same bits (lever `bar_merged`, night of 2026-12-11).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    merged: [Pipe; 3],
    /// `glue_top8_par` (lever `top8_par`).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    top8_par: Pipe,
    /// `glue_gate_down_u`, `glue_gate_apply_u`, `glue_router_u` (lever `glue_unroll`).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    unroll: [Pipe; 3],
    /// The module the functions live in.
    #[cfg(llvq_cuda)]
    _module: llvq_cuda::gpu::Cuda,
    /// The phase 1 unit, compiled on first use ([`Glue::p1_kernels`]).
    #[cfg(llvq_cuda)]
    p1: std::sync::OnceLock<P1Glue>,
    /// The rows unit of stage fT, compiled on first use ([`Glue::rows_kernels`]).
    #[cfg(llvq_cuda)]
    rows: std::sync::OnceLock<rows::GlueRows>,
    /// The 16-row unit (`--rows-max 16`), compiled on the first call of more than 8 rows.
    #[cfg(llvq_cuda)]
    rows16: std::sync::OnceLock<rows::GlueRows>,
    /// The tree glue unit, compiled on first use ([`Glue::tree_kernels`]).
    #[cfg(llvq_cuda)]
    tree: std::sync::OnceLock<TreeGlue>,
    #[cfg(llvq_cuda)]
    dev: Device,
}

/// The functions of `ink_p1.cu` the five levers launch, compiled for one
/// device. The unit also holds `p1_pre`, `p1_post_attn` and `p1_msg`, the
/// kernels of the closed levers `bar` and `prefetch`: nothing launches
/// them, and their text stays so that the unit's SHA-256, which the measured
/// `five` arm printed, does not move.
#[cfg(llvq_cuda)]
pub struct P1Glue {
    top8: Pipe,
    gate_down_bf: Pipe,
    gate_apply_bf: Pipe,
    router_bf: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// The functions of `ink_glue_tree.cu` (lever `Levers::glue_tree`, `--glue-sums tree`), compiled for one device:
/// each takes its served kernel's parameters and runs on blocks of `TREE_TG` threads. Class B.
#[cfg(llvq_cuda)]
pub struct TreeGlue {
    pre: Pipe,
    msg: Pipe,
    post_attn: Pipe,
    gate_down: Pipe,
    gate_apply: Pipe,
    router: Pipe,
    pub(crate) pre_rows: Pipe,
    pub(crate) msg_rows: Pipe,
    pub(crate) post_attn_rows: Pipe,
    pub(crate) gate_down_rows: Pipe,
    pub(crate) gate_apply_rows: Pipe,
    pub(crate) router_rows: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// A one-row kernel of the tree glue, by its served name.
#[derive(Clone, Copy)]
enum TreeK {
    Pre,
    Msg,
    PostAttn,
    GateDown,
    GateApply,
    Router,
}

#[cfg(llvq_cuda)]
impl TreeK {
    fn pipe(self, t: &TreeGlue) -> &Pipe {
        match self {
            TreeK::Pre => &t.pre,
            TreeK::Msg => &t.msg,
            TreeK::PostAttn => &t.post_attn,
            TreeK::GateDown => &t.gate_down,
            TreeK::GateApply => &t.gate_apply,
            TreeK::Router => &t.router,
        }
    }
}

/// Whether the tree gate kernels take a gate of `rank`: eight lanes a channel read 32 ranks a round. Another rank
/// keeps the served gate kernels (the model's is 64).
pub fn tree_gate_rank(rank: usize) -> bool {
    rank > 0 && rank.is_multiple_of(32)
}

/// What the phase 1 levers of a visit read beyond the served inputs; the
/// default (mask 0, all `None`) is the served visit.
#[derive(Default, Clone, Copy)]
pub struct P1Extra<'a> {
    /// The model's phase 1 mask (`Levers::p1`): `gate1`, `bf16w` and `top8`
    /// are read from it here (audit S8; it was the process-wide `p1` mask).
    pub mask: u32,
    /// BF16 copies (down, forget, gain) of the query, key and value gates (`bf16w`).
    pub pre_gates_bf: Option<[[&'a Tensor; 3]; 3]>,
    /// BF16 copies (down, forget, gain) of the MLP gate (`bf16w`).
    pub mlp_gate_bf: Option<[&'a Tensor; 3]>,
    /// The BF16 copy of the router (`bf16w`).
    pub router_bf: Option<&'a Tensor>,
    /// The model's `Levers::glue_tree`: the tree glue's kernels for the router, the gates, `pre` and `post_attn`.
    pub tree: bool,
}

/// The BF16 copies of one layer's router and message gates (lever `bf16w`):
/// the words the file stores, made from the f32 copies and refused unless
/// they widen back to them exactly.
pub struct P1Layer {
    pub router: Tensor,
    /// Query, key, value, MLP; each (down, forget, gain).
    pub gates: Option<[[Tensor; 3]; 4]>,
}

impl P1Layer {
    pub fn new(router: &Tensor, gates: Option<[[&Tensor; 3]; 4]>) -> Result<Self> {
        fn bf(t: &Tensor) -> Result<Tensor> {
            let b = t.to_dtype(DType::BF16)?.contiguous()?;
            let back = b.to_dtype(DType::F32)?;
            let same = t.eq(&back)?.flatten_all()?.min(0)?.to_scalar::<u8>()?;
            if same != 1 {
                candle_core::bail!("bf16w: a weight of {:?} is not a BF16 value; the lever would round it", t.dims());
            }
            Ok(b)
        }
        let three = |w: [&Tensor; 3]| -> Result<[Tensor; 3]> { Ok([bf(w[0])?, bf(w[1])?, bf(w[2])?]) };
        let gates = match gates {
            Some([q, k, v, m]) => Some([three(q)?, three(k)?, three(v)?, three(m)?]),
            None => None,
        };
        Ok(Self { router: bf(router)?, gates })
    }

    /// The extra inputs of a visit: the gates of `pre`, of the MLP, the router.
    pub fn extra(&self) -> P1Extra<'_> {
        let g = |i: usize| self.gates.as_ref().map(|g| [&g[i][0], &g[i][1], &g[i][2]]);
        P1Extra {
            mask: 0,
            pre_gates_bf: match (g(0), g(1), g(2)) {
                (Some(q), Some(k), Some(v)) => Some([q, k, v]),
                _ => None,
            },
            mlp_gate_bf: g(3),
            router_bf: Some(&self.router),
            tree: false,
        }
    }
}

const NAMES: [&str; 11] = [
    "glue_pre", "glue_post_attn", "glue_top8", "glue_post_mlp", "glue_ring_state", "glue_sel", "glue_msg", "glue_router",
    "glue_gate_down", "glue_gate_apply", "glue_gate_norm",
];

/// Whether the several-row gate and router sums read each weight once for every row (the switch of
/// [`super::attn_dense::set_wide_rows`]).
#[cfg(all(target_os = "macos", feature = "metal"))]
fn wide() -> bool {
    super::attn_dense::wide_rows()
}

/// The several-row entry points, Metal only.
#[cfg(all(target_os = "macos", feature = "metal"))]
const ROW_NAMES: [&str; 14] = [
    "glue_pre_rows", "glue_msg_rows", "glue_post_attn_rows", "glue_gate_down_rows", "glue_gate_apply_rows",
    "glue_gate_norm_rows", "glue_router_rows", "glue_top8_rows", "glue_sel_rows", "glue_post_mlp_rows",
    "glue_ring_commit", "glue_gate_down_wide", "glue_gate_apply_wide", "glue_router_wide",
];

#[cfg(all(target_os = "macos", feature = "metal"))]
fn compile(dev: &candle_core::MetalDevice, merged: bool, names: &[&str]) -> Result<Vec<ComputePipeline>> {
    use objc2_metal::{MTLCompileOptions, MTLMathFloatingPointFunctions, MTLMathMode};
    let raw = dev.device().clone();
    let src = format!("#define GLUE_TG {TG}u\n#define BAR_MERGED {}\n{SRC}", merged as u8);
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let opts = MTLCompileOptions::new();
        opts.setMathMode(MTLMathMode::Safe);
        opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let lib = raw.new_library_with_source(&src, Some(&opts))?;
        names
            .iter()
            .map(|n| raw.new_compute_pipeline_state_with_function(&lib.get_function(n, None)?))
            .collect::<std::result::Result<Vec<_>, _>>()
    }));
    match built {
        Ok(Ok(p)) => Ok(p),
        Ok(Err(e)) => candle_core::bail!("inkling glue: Metal refused the source: {e:?}"),
        Err(panic) => {
            let what = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "no diagnostics".into());
            candle_core::bail!("inkling glue: the MSL did not compile: {what}")
        }
    }
}

impl Glue {
    /// Compile the kernels for a CUDA device (`kernels/ink_glue.cu`, NVRTC),
    /// a module of its own on the device's stream.
    #[cfg(llvq_cuda)]
    pub fn new(device: &Device) -> Result<Self> {
        let Device::Cuda(dev) = device else { candle_core::bail!("the glue kernels want a CUDA device") };
        let src = llvq_cuda::gpu::KernelSource::new(&[super::units::glue(false).as_str()]);
        println!("NVRTC glue unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let mut p = NAMES
            .iter()
            .map(|n| module.func(n).map_err(candle_core::Error::msg))
            .collect::<Result<Vec<_>>>()?
            .into_iter();
        let mut next = || p.next().expect("eleven functions");
        Ok(Self {
            pre: next(),
            post_attn: next(),
            top8: next(),
            post_mlp: next(),
            ring_state: next(),
            sel: next(),
            msg: next(),
            router: next(),
            gate_down: next(),
            gate_apply: next(),
            gate_norm: next(),
            _module: module,
            p1: std::sync::OnceLock::new(),
            rows: std::sync::OnceLock::new(),
            rows16: std::sync::OnceLock::new(),
            tree: std::sync::OnceLock::new(),
            dev: device.clone(),
        })
    }

    /// Compile the kernels for a Metal device.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub fn new(device: &Device) -> Result<Self> {
        let Device::Metal(dev) = device else { candle_core::bail!("the glue kernels want a Metal device") };
        let mut p = compile(dev, false, &NAMES)?.into_iter();
        let mut next = || p.next().expect("eleven pipelines");
        let (pre, post_attn, top8, post_mlp, ring_state, sel, msg, router, gate_down, gate_apply, gate_norm) =
            (next(), next(), next(), next(), next(), next(), next(), next(), next(), next(), next());
        let mut m = compile(dev, true, &["glue_pre", "glue_post_attn", "glue_msg"])?.into_iter();
        let mut nm = || m.next().expect("three pipelines");
        let merged = [nm(), nm(), nm()];
        let mut x = compile(
            dev,
            false,
            &[
                "glue_top8_par",
                "glue_gate_down_u",
                "glue_gate_apply_u",
                "glue_router_u",
            ],
        )?
        .into_iter();
        let mut nx = || x.next().expect("four pipelines");
        let top8_par = nx();
        let rows = compile(dev, false, &ROW_NAMES)?;
        let unroll = [nx(), nx(), nx()];
        let g = Self {
            pre,
            post_attn,
            top8,
            post_mlp,
            ring_state,
            sel,
            msg,
            router,
            gate_down,
            gate_apply,
            gate_norm,
            merged,
            top8_par,
            unroll,
            rows,
        };
        for (name, pipe) in [
            ("glue_pre", &g.pre),
            ("glue_post_attn", &g.post_attn),
            ("glue_top8", &g.top8),
            ("glue_top8_par", &g.top8_par),
            ("glue_msg", &g.msg),
            ("glue_gate_norm", &g.gate_norm),
            ("glue_pre merged", &g.merged[0]),
            ("glue_post_attn merged", &g.merged[1]),
            ("glue_msg merged", &g.merged[2]),
        ] {
            let max = pipe.max_total_threads_per_threadgroup();
            if max < TG {
                candle_core::bail!("{name}: the pipeline takes {max} threads a threadgroup, the kernel needs {TG}");
            }
        }
        Ok(g)
    }

    /// Compile `ink_p1.cu` after `ink_glue.cu`, once.
    #[cfg(llvq_cuda)]
    pub fn p1_kernels(&self) -> Result<&P1Glue> {
        if let Some(k) = self.p1.get() {
            return Ok(k);
        }
        let Device::Cuda(dev) = &self.dev else { candle_core::bail!("the phase 1 glue wants a CUDA device") };
        let src = llvq_cuda::gpu::KernelSource::new(&[super::units::glue(true).as_str()]);
        println!("NVRTC phase 1 glue unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        let k = P1Glue {
            top8: f("p1_top8")?,
            gate_down_bf: f("p1_gate_down_bf")?,
            gate_apply_bf: f("p1_gate_apply_bf")?,
            router_bf: f("p1_router_bf")?,
            _module: module,
        };
        Ok(self.p1.get_or_init(|| k))
    }

    /// Compile `ink_glue_tree.cu` after `ink_glue.cu`, once (`units::glue_tree`).
    #[cfg(llvq_cuda)]
    pub fn tree_kernels(&self) -> Result<&TreeGlue> {
        if let Some(k) = self.tree.get() {
            return Ok(k);
        }
        let Device::Cuda(dev) = &self.dev else { candle_core::bail!("the tree glue wants a CUDA device") };
        let src = llvq_cuda::gpu::KernelSource::new(&[super::units::glue_tree().as_str()]);
        println!("NVRTC glue tree unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        let k = TreeGlue {
            pre: f("gt_pre")?,
            msg: f("gt_msg")?,
            post_attn: f("gt_post_attn")?,
            gate_down: f("gt_gate_down")?,
            gate_apply: f("gt_gate_apply")?,
            router: f("gt_router")?,
            pre_rows: f("gt_pre_rows")?,
            msg_rows: f("gt_msg_rows")?,
            post_attn_rows: f("gt_post_attn_rows")?,
            gate_down_rows: f("gt_gate_down_rows")?,
            gate_apply_rows: f("gt_gate_apply_rows")?,
            router_rows: f("gt_router_rows")?,
            _module: module,
        };
        Ok(self.tree.get_or_init(|| k))
    }

    /// `served`, or its `BAR_MERGED` twin (`merged[i]`) when lever `bar_merged` is on. CUDA has no twin.
    fn bar_pipe<'a>(&'a self, served: &'a Pipe, i: usize) -> &'a Pipe {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if crate::inkling::layers::phases::lever("bar_merged") {
            return &self.merged[i];
        }
        let _ = i;
        served
    }

    /// The message inputs of a loop visit, `[nq, H]`: `layers::block_attn_res`
    /// of each of the `nq` rows of `queries` over the previous pass's block
    /// `states` and its hidden state `partial`, each `[1, H]`. One launch, a
    /// threadgroup a query, the sums of `pre`'s block residual.
    pub fn messages(&self, queries: &Tensor, states: &[Tensor], partial: &Tensor) -> Result<Tensor> {
        self.messages_x(queries, states, partial, false)
    }

    /// [`Self::messages`] with the tree glue's `gt_msg` when `tree` (`Levers::glue_tree`, CUDA).
    pub fn messages_x(&self, queries: &Tensor, states: &[Tensor], partial: &Tensor, tree: bool) -> Result<Tensor> {
        let h = partial.elem_count();
        check_h(h)?;
        let n_states = states.len();
        if n_states > MAX_STATES {
            candle_core::bail!("messages: {n_states} block states, at most {MAX_STATES}");
        }
        let (nq, qh) = queries.dims2()?;
        if nq == 0 || qh != h {
            candle_core::bail!("messages: queries {:?} for a hidden size of {h}", queries.dims());
        }
        // PreArgs: h, n_states, nq, has_msg, n_norms, rank, eps, bar_eps, inv_h, bar_scale.
        let args = Words::default()
            .u(h)
            .u(n_states)
            .u(nq)
            .u(0)
            .u(0)
            .u(0)
            .f(0.0)
            .f(BAR_EPS as f32)
            .f((1.0 / h as f64) as f32)
            .f((h as f64).powf(-0.5) as f32);
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..MAX_STATES {
            v.push(Arg::Tensor(states.get(i).unwrap_or(partial), h));
        }
        v.push(Arg::Tensor(queries, nq * h));
        v.push(Arg::Out);
        let pipe = &self.msg;
        v.push(Arg::Bytes(args));
        let (pipe, grid) = self.tree_or(tree, TreeK::Msg, self.bar_pipe(pipe, 2), nq)?;
        let op = Launch {
            name: if tree { "glue-msg-tree" } else { "glue-msg" },
            pipe,
            args: v,
            out_elems: nq * h,
            out_shape: Shape::from((nq, h)),
            out_dtype: DType::F32,
            grid,
        };
        partial.apply_op1_no_bwd(&op)
    }

    /// The normed attention inputs `[n, H]`: `n` is 1 for a sliding visit
    /// without messages, 3 otherwise (query, key, value rows).
    pub fn pre(&self, a: &PreInputs) -> Result<Tensor> {
        self.pre_x(a, true, &P1Extra::default())
    }

    /// [`Self::pre`] with the message gates spread over threadgroups
    /// (`split_gates`, three more launches: [`Self::gates_split`]) or inside
    /// the kernel's one threadgroup an output. The same bits; `false` is the
    /// reference of the split's gate. A visit without messages is one launch
    /// either way.
    pub fn pre_with(&self, a: &PreInputs, split_gates: bool) -> Result<Tensor> {
        self.pre_x(a, split_gates, &P1Extra::default())
    }

    /// [`Self::pre_with`] with what the phase 1 levers read (`x`); the
    /// levers that are off ignore it.
    pub fn pre_x(&self, a: &PreInputs, split_gates: bool, x: &P1Extra) -> Result<Tensor> {
        let h = a.h.elem_count();
        check_h(h)?;
        let n_states = a.states.len();
        if n_states > MAX_STATES {
            candle_core::bail!("pre: {n_states} block states, at most {MAX_STATES}");
        }
        let nq = match a.queries {
            Some(q) => q.dims2()?.0,
            None => 0,
        };
        let has_msg = a.gates.is_some();
        #[cfg(llvq_cuda)]
        if has_msg && !split_gates {
            candle_core::bail!("pre: the CUDA kernels carry the split gates only");
        }
        let (want_q, want_n) = if a.sliding { (1, 1) } else { (3, 3) };
        if nq != 0 && nq != want_q {
            candle_core::bail!("pre: {nq} queries for a layer that takes {want_q}");
        }
        if a.norms.len() != want_n {
            candle_core::bail!("pre: {} norms for a layer that takes {want_n}", a.norms.len());
        }
        let nout = if a.sliding && !has_msg { 1 } else { 3 };
        let rank = match &a.gates {
            Some((_, g)) => gate_rank(g[0].down, h)?,
            None => 0,
        };
        // PreArgs: h, n_states, nq, has_msg, n_norms, rank, eps, bar_eps, inv_h, bar_scale.
        let args = Words::default()
            .u(h)
            .u(n_states)
            .u(nq)
            .u(if has_msg && split_gates { 2 } else { has_msg as usize })
            .u(want_n)
            .u(rank)
            .f(a.eps as f32)
            .f(BAR_EPS as f32)
            .f((1.0 / h as f64) as f32)
            .f((h as f64).powf(-0.5) as f32);
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..MAX_STATES {
            v.push(match a.states.get(i) {
                Some(s) => Arg::Tensor(s, h),
                None => Arg::Tensor(a.h, h),
            });
        }
        v.push(match a.queries {
            Some(q) => Arg::Tensor(q, nq * h),
            None => Arg::Tensor(a.h, h),
        });
        for i in 0..3 {
            v.push(Arg::Tensor(&a.norms[i % a.norms.len()], h));
        }
        match &a.gates {
            Some((m, g)) => {
                for mi in m {
                    v.push(Arg::Tensor(mi, h));
                }
                for gi in g {
                    v.push(Arg::Tensor(gi.down, rank * 2 * h));
                    v.push(Arg::Tensor(gi.forget, h * rank));
                    v.push(Arg::Tensor(gi.gain, h * rank));
                }
            }
            None => {
                for _ in 0..12 {
                    v.push(Arg::Tensor(a.h, h));
                }
            }
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args));
        let (pipe, grid) = self.tree_or(x.tree, TreeK::Pre, self.bar_pipe(&self.pre, 0), nout)?;
        if let (Some((m, g)), true) = (&a.gates, split_gates) {
            // Stage A: the rows before their gate, then the two factors a gate starts with.
            let n = nout * h + 2 * nout;
            let op = Launch {
                name: if x.tree { "glue-pre-a-tree" } else { "glue-pre-a" },
                pipe,
                args: v,
                out_elems: n,
                out_shape: Shape::from(n),
                out_dtype: DType::F32,
                grid,
            };
            let xa = a.h.apply_op1_no_bwd(&op)?;
            let norms: Vec<&Tensor> = a.norms.iter().collect();
            let bf = x.pre_gates_bf.as_ref().map(|b| &b[..nout]);
            return self.gates_split(&xa, nout, h, rank, m, g, &norms, a.eps, bf, x.mask, x.tree);
        }
        let op = Launch {
            name: if x.tree { "glue-pre-tree" } else { "glue-pre" },
            pipe,
            args: v,
            out_elems: nout * h,
            out_shape: Shape::from((nout, h)),
            out_dtype: DType::F32,
            grid,
        };
        a.h.apply_op1_no_bwd(&op)
    }

    /// `n` message gates and the weighted norm after each, spread over
    /// threadgroups: `xa` holds the rows before their gate `[n, H]` and then
    /// `(1 / rms(row), 1 / rms(message))` a gate, as stage A of `pre` or of
    /// `post_attn` wrote them. Three launches: the rank-`rank` projection, one
    /// simdgroup a row of `down`; the gate itself, one simdgroup a channel;
    /// the norm, one threadgroup a gate. The sums are `gate_inplace`'s, lane
    /// for lane. Gate `j` reads `msgs[j]`, `gates[j]` and `norms[j]`, or
    /// `norms[0]` when one norm serves every row. Returns `[n, H]`.
    #[allow(clippy::too_many_arguments)]
    fn gates_split(
        &self,
        xa: &Tensor,
        n: usize,
        h: usize,
        rank: usize,
        msgs: &[&Tensor],
        gates: &[GateW],
        norms: &[&Tensor],
        eps: f64,
        bf: Option<&[[&Tensor; 3]]>,
        mask: u32,
        tree: bool,
    ) -> Result<Tensor> {
        if n == 0 || n > 3 || msgs.len() != n || gates.len() != n || norms.is_empty() || norms.len() > 3 {
            candle_core::bail!("gates: {n} rows, {} messages, {} gates, {} norms", msgs.len(), gates.len(), norms.len());
        }
        if xa.elem_count() != n * h + 2 * n {
            candle_core::bail!("gates: stage A wrote {} values for {n} rows of {h}", xa.elem_count());
        }
        // Phase 1: `gate1` takes one channel a warp; `bf16w` the BF16 copies.
        #[cfg(llvq_cuda)]
        let (per, bf) = {
            use crate::inkling::p1;
            let lv = crate::inkling::Levers { p1: mask, ..crate::inkling::Levers::SERVED };
            let per = lv.glue_gate_channels(GATE_CHANNELS);
            let bf = if lv.p1_on(p1::BF16W) { bf.filter(|b| b.len() == n) } else { None };
            (per, bf)
        };
        #[cfg(not(llvq_cuda))]
        let (per, bf) = {
            let _ = mask;
            (GATE_CHANNELS, bf.filter(|_| false))
        };
        // GateArgs: h, rank, n, n_norms, eps, inv_h, per.
        let args = || Words::default().u(h).u(rank).u(n).u(norms.len()).f(eps as f32).f((1.0 / h as f64) as f32).u(per);
        let at = |i: usize| i.min(n - 1);
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..3 {
            v.push(Arg::Tensor(msgs[at(i)], h));
        }
        for i in 0..3 {
            v.push(match bf {
                #[cfg(llvq_cuda)]
                Some(b) => Arg::Half(b[at(i)][0], rank * 2 * h),
                _ => Arg::Tensor(gates[at(i)].down, rank * 2 * h),
            });
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args()));
        #[cfg(llvq_cuda)]
        let (pipe_down, pipe_apply) = match bf {
            Some(_) => {
                let k = self.p1_kernels()?;
                (&k.gate_down_bf, &k.gate_apply_bf)
            }
            None => (&self.gate_down, &self.gate_apply),
        };
        #[cfg(not(llvq_cuda))]
        let (pipe_down, pipe_apply) = (&self.gate_down, &self.gate_apply);
        // The tree gates at a rank they take (`tree_gate_rank`), else the served ones.
        let tree = tree && tree_gate_rank(rank);
        let (pipe_down, grid_down) = self.tree_or(tree, TreeK::GateDown, self.unrolled(pipe_down, 0), n * rank)?;
        let grid_down = if tree { grid_down } else { Grid::Simd(n * rank) };
        let down = Launch {
            name: if tree { "glue-gate-down-tree" } else { "glue-gate-down" },
            pipe: pipe_down,
            args: v,
            out_elems: n * rank,
            out_shape: Shape::from(n * rank),
            out_dtype: DType::F32,
            grid: grid_down,
        };
        let g = xa.apply_op1_no_bwd(&down)?;
        let mut v: Vec<Arg> = vec![Arg::Primary, Arg::Tensor(&g, n * rank)];
        for i in 0..3 {
            v.push(Arg::Tensor(msgs[at(i)], h));
        }
        for i in 0..3 {
            v.push(match bf {
                #[cfg(llvq_cuda)]
                Some(b) => Arg::Half(b[at(i)][1], h * rank),
                _ => Arg::Tensor(gates[at(i)].forget, h * rank),
            });
        }
        for i in 0..3 {
            v.push(match bf {
                #[cfg(llvq_cuda)]
                Some(b) => Arg::Half(b[at(i)][2], h * rank),
                _ => Arg::Tensor(gates[at(i)].gain, h * rank),
            });
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args()));
        let (pipe_apply, grid_apply) = self.tree_or(tree, TreeK::GateApply, self.unrolled(pipe_apply, 1), n * h.div_ceil(32))?;
        let grid_apply = if tree { grid_apply } else { Grid::Simd(n * h.div_ceil(per)) };
        let apply = Launch {
            name: if tree { "glue-gate-apply-tree" } else { "glue-gate-apply" },
            pipe: pipe_apply,
            args: v,
            out_elems: n * h,
            out_shape: Shape::from(n * h),
            out_dtype: DType::F32,
            grid: grid_apply,
        };
        let x = xa.apply_op1_no_bwd(&apply)?;
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..3 {
            v.push(Arg::Tensor(norms[i % norms.len()], h));
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args()));
        let norm = Launch {
            name: "glue-gate-norm",
            pipe: &self.gate_norm,
            args: v,
            out_elems: n * h,
            out_shape: Shape::from((n, h)),
            out_dtype: DType::F32,
            grid: Grid::Groups(n),
        };
        x.apply_op1_no_bwd(&norm)
    }

    /// The post-attention half up to the router's scores; `ring` is the
    /// post-attention convolution state, advanced by one row.
    pub fn post_attn(&self, a: &PostAttnInputs, ring: &mut ConvRing) -> Result<PostAttn> {
        self.post_attn_x(a, ring, true, &P1Extra::default())
    }

    /// [`Self::post_attn`] with the message gate and the router's scores in
    /// launches of their own (`split`: [`Self::gates_split`], and one
    /// simdgroup an expert for the scores), or inside the kernel's one
    /// threadgroup. The sums are the same, lane for lane, so the bits are;
    /// one threadgroup reads those weights at a fraction of the device's
    /// bandwidth. `false` is the reference of the split's gate.
    pub fn post_attn_with(&self, a: &PostAttnInputs, ring: &mut ConvRing, split: bool) -> Result<PostAttn> {
        self.post_attn_x(a, ring, split, &P1Extra::default())
    }

    /// [`Self::post_attn_with`] with what the phase 1 levers read (`x`).
    pub fn post_attn_x(&self, a: &PostAttnInputs, ring: &mut ConvRing, split: bool, x: &P1Extra) -> Result<PostAttn> {
        let h = a.h.elem_count();
        check_h(h)?;
        #[cfg(llvq_cuda)]
        if !split {
            candle_core::bail!("post_attn: the CUDA kernels carry the split gate and router only");
        }
        let k = a.conv_w.dims2()?.1;
        check_ring(ring, k, h)?;
        let n_states = a.states.len();
        if n_states > MAX_STATES {
            candle_core::bail!("post_attn: {n_states} block states, at most {MAX_STATES}");
        }
        let experts = a.router_w.dims2()?.0;
        if experts > MAX_EXPERTS {
            candle_core::bail!("post_attn: {experts} experts, at most {MAX_EXPERTS}");
        }
        let rank = match &a.gate {
            Some((_, g)) => gate_rank(g.down, h)?,
            None => 0,
        };
        // PostArgs: h, n_states, boundary, has_msg, rank, experts, k, pos,
        // eps, bar_eps, inv_h, bar_scale, conv_scale.
        let args = Words::default()
            .u(h)
            .u(n_states)
            .u(a.boundary as usize)
            .u(if a.gate.is_some() && split { 2 } else { a.gate.is_some() as usize })
            .u(rank)
            .u(if split { 0 } else { experts })
            .u(k)
            .u(ring.pos)
            .f(a.eps as f32)
            .f(BAR_EPS as f32)
            .f((1.0 / h as f64) as f32)
            .f((h as f64).powf(-0.5) as f32)
            .f(conv_scale(k));
        let mut v: Vec<Arg> =
            vec![Arg::Primary, Arg::Owned(&ring.buf, true), Arg::Tensor(a.conv_w, h * k), Arg::Tensor(a.h, h)];
        for i in 0..MAX_STATES {
            v.push(match a.states.get(i) {
                Some(s) => Arg::Tensor(s, h),
                None => Arg::Tensor(a.h, h),
            });
        }
        v.push(Arg::Tensor(a.mlp_query, h));
        match &a.gate {
            Some((m, g)) => {
                v.push(Arg::Tensor(m, h));
                v.push(Arg::Tensor(g.down, rank * 2 * h));
                v.push(Arg::Tensor(g.forget, h * rank));
                v.push(Arg::Tensor(g.gain, h * rank));
            }
            None => {
                for _ in 0..4 {
                    v.push(Arg::Tensor(a.h, h));
                }
            }
        }
        v.push(Arg::Tensor(a.norm, h));
        v.push(Arg::Tensor(a.router_w, experts * h));
        v.push(Arg::Out);
        #[cfg(llvq_cuda)]
        let bf16w = x.mask & crate::inkling::p1::BF16W != 0;
        #[cfg(llvq_cuda)]
        let (router_bf, mlp_bf) = if bf16w { (x.router_bf, x.mlp_gate_bf) } else { (None, None) };
        #[cfg(not(llvq_cuda))]
        let _ = x;
        v.push(Arg::Bytes(args));
        let (pipe, grid) = self.tree_or(x.tree, TreeK::PostAttn, self.bar_pipe(&self.post_attn, 1), 1)?;
        let gate_split = a.gate.is_some() && split;
        let n = match (split, gate_split) {
            (false, _) => 2 * h + experts,
            (true, false) => 2 * h,
            // stage A: the residual, the row before its gate, the two factors the gate starts with
            (true, true) => 2 * h + 2,
        };
        let op = Launch {
            name: if x.tree { "glue-post-attn-tree" } else { "glue-post-attn" },
            pipe,
            args: v,
            out_elems: n,
            out_shape: Shape::from(n),
            out_dtype: DType::F32,
            grid,
        };
        let out = a.attn_out.apply_op1_no_bwd(&op)?;
        ring.pos = (ring.pos + 1) % (k - 1);
        let xn = match (&a.gate, gate_split) {
            (Some((m, g)), true) => {
                let xa = out.narrow(0, h, h + 2)?;
                #[cfg(llvq_cuda)]
                let bf = mlp_bf.map(|b| [b]);
                #[cfg(not(llvq_cuda))]
                let bf: Option<[[&Tensor; 3]; 1]> = None;
                self.gates_split(&xa, 1, h, rank, &[*m], &[*g], &[a.norm], a.eps, bf.as_ref().map(|b| &b[..]), x.mask, x.tree)?
                    .reshape(h)?
            }
            _ => out.narrow(0, h, h)?,
        };
        let scores = if split {
            #[cfg(llvq_cuda)]
            let (pipe, w) = match router_bf {
                Some(r) => (&self.p1_kernels()?.router_bf, Arg::Half(r, experts * h)),
                None => (&self.router, Arg::Tensor(a.router_w, experts * h)),
            };
            #[cfg(not(llvq_cuda))]
            let (pipe, w) = (&self.router, Arg::Tensor(a.router_w, experts * h));
            let (pipe, grid) = self.tree_or(x.tree, TreeK::Router, self.unrolled(pipe, 2), experts)?;
            let w = if x.tree { Arg::Tensor(a.router_w, experts * h) } else { w };
            let op = Launch {
                name: if x.tree { "glue-router-tree" } else { "glue-router" },
                pipe,
                args: vec![
                    Arg::Primary,
                    w,
                    Arg::Out,
                    Arg::Bytes(Words::default().u(h).u(experts)),
                ],
                out_elems: experts,
                out_shape: Shape::from(experts),
                out_dtype: DType::F32,
                grid: if x.tree { grid } else { Grid::Simd(experts) },
            };
            xn.apply_op1_no_bwd(&op)?
        } else {
            out.narrow(0, 2 * h, experts)?
        };
        Ok(PostAttn { residual: out.narrow(0, 0, h)?.reshape((1, h))?, xn: xn.reshape((1, h))?, scores })
    }

    /// `served`, or its load-ahead twin `unroll[i]` under lever `glue_unroll` (Metal).
    #[allow(unused_variables)]
    fn unrolled<'a>(&'a self, served: &'a Pipe, i: usize) -> &'a Pipe {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if super::layers::phases::lever("glue_unroll") {
            return &self.unroll[i];
        }
        served
    }

    /// The tree kernel `pick` chose and `n` blocks of `TREE_TG` threads when `tree` (CUDA), else `served` and `n`
    /// threadgroups of `TG`. `tree` on another build is refused by name: the lever has CUDA kernels only.
    fn tree_or<'a>(&'a self, tree: bool, k: TreeK, served: &'a Pipe, n: usize) -> Result<(&'a Pipe, Grid)> {
        #[cfg(llvq_cuda)]
        if tree {
            return Ok((k.pipe(self.tree_kernels()?), Grid::Tree(n)));
        }
        #[cfg(not(llvq_cuda))]
        if tree {
            let _ = k;
            candle_core::bail!("--glue-sums tree: the tree glue has CUDA kernels only");
        }
        Ok((served, Grid::Groups(n)))
    }

    /// `glue_top8`, or `glue_top8_par` under lever `top8_par` (Metal). CUDA picks its own (`p1::TOP8`).
    #[cfg(not(llvq_cuda))]
    fn top8_pipe(&self) -> &Pipe {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if super::layers::phases::lever("top8_par") {
            return &self.top8_par;
        }
        &self.top8
    }

    /// `score + bias`, the top `k` and their weights, as `layers::route` on one row.
    pub fn top8(&self, scores: &Tensor, bias: &Tensor, k: usize, scale: f64) -> Result<Top8> {
        self.top8_p1(scores, bias, k, scale, 0)
    }

    /// [`Self::top8`] under the model's phase 1 mask (`p1`): `p1_top8` when lever `top8` is on (CUDA).
    pub fn top8_p1(&self, scores: &Tensor, bias: &Tensor, k: usize, scale: f64, p1: u32) -> Result<Top8> {
        let e = scores.elem_count();
        if e > MAX_EXPERTS || k == 0 || k >= e {
            candle_core::bail!("top8: {k} of {e} experts (at most {MAX_EXPERTS}, and k < experts)");
        }
        let args = Words::default().u(e).u(k).f(scale as f32);
        let n = e + 2 * k + 1;
        #[cfg(llvq_cuda)]
        let pipe = if p1 & crate::inkling::p1::TOP8 != 0 { &self.p1_kernels()?.top8 } else { &self.top8 };
        #[cfg(not(llvq_cuda))]
        let pipe = {
            let _ = p1;
            self.top8_pipe()
        };
        let op = Launch {
            name: "glue-top8",
            pipe,
            args: vec![Arg::Primary, Arg::Tensor(bias, e), Arg::Out, Arg::Bytes(args)],
            out_elems: n,
            out_shape: Shape::from(n),
            out_dtype: DType::F32,
            grid: Grid::Groups(1),
        };
        let out = scores.apply_op1_no_bwd(&op)?;
        Ok(Top8 {
            sel: out.narrow(0, 0, e)?,
            weights: out.narrow(0, e, k)?,
            margin: out.narrow(0, e + k, 1)?,
            ids: out.narrow(0, e + k + 1, k)?,
            raw: out,
        })
    }

    /// The routing of [`Self::top8`] as the fused MoE kernels read it, without
    /// a read back to the host: `[2k]` u32 on the device, the `k` expert ids
    /// ascending, then the bits of their weights.
    pub fn sel(&self, top: &Top8, k: usize) -> Result<Tensor> {
        let n = top.raw.elem_count();
        if k == 0 || n < 2 * k + 2 {
            candle_core::bail!("sel: a top8 output of {n} values for k = {k}");
        }
        let e = n - 2 * k - 1;
        let op = Launch {
            name: "glue-sel",
            pipe: &self.sel,
            args: vec![Arg::Primary, Arg::Out, Arg::Bytes(Words::default().u(e).u(k).f(0.0))],
            out_elems: 2 * k,
            out_shape: Shape::from(2 * k),
            out_dtype: DType::U32,
            grid: Grid::Threads(k),
        };
        top.raw.apply_op1_no_bwd(&op)
    }

    /// `residual + short_conv(moe)` on the post-MLP ring, `[1, H]`.
    pub fn post_mlp(&self, moe: &Tensor, residual: &Tensor, conv_w: &Tensor, ring: &mut ConvRing) -> Result<Tensor> {
        let h = moe.elem_count();
        let k = conv_w.dims2()?.1;
        check_ring(ring, k, h)?;
        let args = Words::default().u(h).u(k).u(ring.pos).f(conv_scale(k));
        let op = Launch {
            name: "glue-post-mlp",
            pipe: &self.post_mlp,
            args: vec![
                Arg::Primary,
                Arg::Owned(&ring.buf, true),
                Arg::Tensor(conv_w, h * k),
                Arg::Tensor(residual, h),
                Arg::Out,
                Arg::Bytes(args),
            ],
            out_elems: h,
            out_shape: Shape::from((1, h)),
            out_dtype: DType::F32,
            grid: Grid::Threads(h),
        };
        let out = moe.apply_op1_no_bwd(&op)?;
        ring.pos = (ring.pos + 1) % (k - 1);
        Ok(out)
    }
}

fn check_h(h: usize) -> Result<()> {
    if h == 0 || h > MAX_H {
        candle_core::bail!("hidden width {h}: the glue kernels take 1 to {MAX_H}");
    }
    Ok(())
}

fn check_ring(ring: &ConvRing, k: usize, h: usize) -> Result<()> {
    if ring.k != k || ring.c != h {
        candle_core::bail!("ring of {} taps over {} channels for a kernel of {k} over {h}", ring.k, ring.c);
    }
    Ok(())
}

fn gate_rank(down: &Tensor, h: usize) -> Result<usize> {
    let (rank, w) = down.dims2()?;
    if w != 2 * h || rank == 0 || rank > MAX_RANK {
        candle_core::bail!("message gate down {:?}: want [rank <= {MAX_RANK}, {}]", down.dims(), 2 * h);
    }
    Ok(rank)
}

/// One buffer argument of a launch, in buffer-index order.
// On CUDA a pointer carries no usage, so `Owned`'s flag is read on Metal only.
#[cfg_attr(llvq_cuda, allow(dead_code))]
enum Arg<'a> {
    /// The tensor the op is applied to.
    Primary,
    /// Another f32 tensor on the device, contiguous, of this many elements.
    Tensor(&'a Tensor, usize),
    /// A buffer this module owns; `true` if the kernel writes it.
    Owned(&'a Buf, bool),
    /// The output.
    Out,
    /// A small constant struct.
    Bytes(Words),
    /// A device address another module owns, passed as it is.
    #[cfg(llvq_cuda)]
    Raw(u64),
    /// A BF16 tensor on the device, contiguous, of this many elements (phase 1, `bf16w`).
    #[cfg(llvq_cuda)]
    Half(&'a Tensor, usize),
}

enum Grid {
    /// Threadgroups of `TG` threads.
    Groups(usize),
    /// Threads, in groups of `ELT_GROUP`.
    Threads(usize),
    /// Threadgroups of one simdgroup (32 threads).
    Simd(usize),
    /// Blocks of `TREE_TG` threads: the tree glue (`ink_glue_tree.cu`).
    #[cfg(llvq_cuda)]
    Tree(usize),
}

/// One kernel launch as a candle op.
struct Launch<'a> {
    name: &'static str,
    pipe: &'a Pipe,
    args: Vec<Arg<'a>>,
    out_elems: usize,
    out_shape: Shape,
    out_dtype: DType,
    grid: Grid,
}

struct Bound<'a> {
    guard: RwLockReadGuard<'a, Storage>,
    offset: usize,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl Bound<'_> {
    fn buffer(&self) -> &Buffer {
        match &*self.guard {
            Storage::Metal(m) => m.buffer(),
            _ => unreachable!("checked at bind"),
        }
    }
}

fn bind<'a>(op: &str, i: usize, t: &'a Tensor, want: usize) -> Result<Bound<'a>> {
    bind_as(op, i, t, want, DType::F32)
}

fn bind_as<'a>(op: &str, i: usize, t: &'a Tensor, want: usize, dtype: DType) -> Result<Bound<'a>> {
    let (guard, layout) = t.storage_and_layout();
    if t.dtype() != dtype {
        candle_core::bail!("{op}: buffer {i} is {:?}, the kernel takes {dtype:?}", t.dtype());
    }
    if !layout.is_contiguous() {
        candle_core::bail!("{op}: buffer {i} is not contiguous");
    }
    if t.elem_count() != want {
        candle_core::bail!("{op}: buffer {i} has {} elements, want {want}", t.elem_count());
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    let here = matches!(&*guard, Storage::Metal(_));
    #[cfg(llvq_cuda)]
    let here = matches!(&*guard, Storage::Cuda(_));
    if !here {
        candle_core::bail!("{op}: buffer {i} is not on the device of the kernels");
    }
    let offset = layout.start_offset() * dtype.size_in_bytes();
    Ok(Bound { guard, offset })
}

impl CustomOp1 for Launch<'_> {
    fn name(&self) -> &'static str {
        self.name
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{}: GPU only; its CPU reference is the layers.rs functions", self.name)
    }

    #[cfg(llvq_cuda)]
    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("{}: the primary input must be contiguous", self.name);
        }
        let dev = storage.device.clone();
        let stream = dev.cuda_stream();
        let f32_addr = |s: &CudaStorage, elems_off: usize| -> Result<u64> {
            Ok(s.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * elems_off as u64)
        };
        let mut bound: Vec<Option<Bound>> = Vec::with_capacity(self.args.len());
        for (i, a) in self.args.iter().enumerate() {
            bound.push(match a {
                Arg::Tensor(t, want) => Some(bind(self.name, i, t, *want)?),
                #[cfg(llvq_cuda)]
                Arg::Half(t, want) => Some(bind_as(self.name, i, t, *want, DType::BF16)?),
                _ => None,
            });
        }
        // The output, uninitialised: every kernel writes every word of it.
        enum Out {
            F(CudaSlice<f32>),
            U(CudaSlice<u32>),
        }
        let alloc_err = |e| candle_core::Error::msg(format!("{}: alloc of the output: {e}", self.name));
        let out = match self.out_dtype {
            // SAFETY: clause U of the `fused_cuda` launch contract, as the
            // comment above says; assumes every `ink_glue.cu` kernel stores all
            // `out_elems` words, not re-derived here kernel by kernel.
            DType::F32 => Out::F(unsafe { stream.alloc::<f32>(self.out_elems) }.map_err(alloc_err)?),
            // SAFETY: as for the F32 arm above; `u32` takes any bits too.
            DType::U32 => Out::U(unsafe { stream.alloc::<u32>(self.out_elems) }.map_err(alloc_err)?),
            o => candle_core::bail!("{}: an output of {o:?}", self.name),
        };
        // Pointers as their device addresses, the constant struct as its words: one kernel parameter each.
        let mut ptrs: Vec<u64> = Vec::new();
        let mut words: Vec<u32> = Vec::new();
        for (i, a) in self.args.iter().enumerate() {
            match a {
                Arg::Primary => ptrs.push(f32_addr(storage, layout.start_offset())?),
                Arg::Tensor(..) => {
                    let b = bound[i].as_ref().expect("bound above");
                    let Storage::Cuda(c) = &*b.guard else { unreachable!("checked at bind") };
                    ptrs.push(f32_addr(c, b.offset / 4)?);
                }
                Arg::Half(..) => {
                    let b = bound[i].as_ref().expect("bound above");
                    let Storage::Cuda(c) = &*b.guard else { unreachable!("checked at bind") };
                    ptrs.push(c.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0 + b.offset as u64);
                }
                Arg::Owned(b, _) => ptrs.push(b.device_ptr(&stream).0),
                Arg::Raw(p) => ptrs.push(*p),
                Arg::Out => ptrs.push(match &out {
                    Out::F(o) => o.device_ptr(&stream).0,
                    Out::U(o) => o.device_ptr(&stream).0,
                }),
                Arg::Bytes(w) => words.extend_from_slice(&w.0),
            }
        }
        let (grid, block) = match self.grid {
            Grid::Groups(n) => (n, TG),
            Grid::Threads(n) => (n.div_ceil(ELT_GROUP), ELT_GROUP),
            Grid::Simd(n) => (n, 32),
            Grid::Tree(n) => (n, TREE_TG),
        };
        let cfg = LaunchConfig { grid_dim: (grid as u32, 1, 1), block_dim: (block as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(self.pipe);
        for p in &ptrs {
            b.arg(p);
        }
        for w in &words {
            b.arg(w);
        }
        let probe = crate::inkling::probe_begin(|| stream.synchronize().is_ok());
        crate::inkling::count_launch();
        // SAFETY: the pattern of `attn_dense`'s `Launch`: buffers in parameter
        // order, then words; the guards in `bound` and the device's stream (`new`)
        // carry L2; each `Arg::Tensor` has the count `bind` checked. Unverified
        // here: that each `Launch` this file builds names its kernel's parameters
        // in order, and that each kernel stays inside those counts; the glue
        // kernels are many and this review did not walk `ink_glue.cu` one by one.
        unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("{}: {e}", self.name)))?;
        crate::inkling::probe_end(probe, self.name, || stream.synchronize().is_ok());
        drop(bound);
        let storage = match out {
            Out::F(o) => CudaStorage::wrap_cuda_slice(o, dev),
            Out::U(o) => CudaStorage::wrap_cuda_slice(o, dev),
        };
        Ok((storage, self.out_shape.clone()))
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn metal_fwd(&self, storage: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        if storage.dtype() != DType::F32 || !layout.is_contiguous() {
            candle_core::bail!("{}: the primary input must be contiguous f32", self.name);
        }
        let dev = storage.device().clone();
        // Bind the other tensors first: their read guards live to the end of the encode.
        let mut bound: Vec<Option<Bound>> = Vec::with_capacity(self.args.len());
        for (i, a) in self.args.iter().enumerate() {
            bound.push(match a {
                Arg::Tensor(t, want) => Some(bind(self.name, i, t, *want)?),
                #[cfg(llvq_cuda)]
                Arg::Half(t, want) => Some(bind_as(self.name, i, t, *want, DType::BF16)?),
                _ => None,
            });
        }
        let out = dev.new_buffer(self.out_elems, self.out_dtype, self.name)?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(self.pipe);
        for (i, a) in self.args.iter().enumerate() {
            match a {
                Arg::Primary => {
                    let off = layout.start_offset() * DType::F32.size_in_bytes();
                    enc.set_buffer(i, Some(storage.buffer()), off);
                    enc.use_resource(storage.buffer(), MTLResourceUsage::Read);
                }
                Arg::Tensor(..) => {
                    let b = bound[i].as_ref().expect("bound above");
                    enc.set_buffer(i, Some(b.buffer()), b.offset);
                    enc.use_resource(b.buffer(), MTLResourceUsage::Read);
                }
                Arg::Owned(b, writes) => {
                    let b: &Buffer = b;
                    enc.set_buffer(i, Some(b), 0);
                    let usage =
                        if *writes { MTLResourceUsage::Read | MTLResourceUsage::Write } else { MTLResourceUsage::Read };
                    enc.use_resource(b, usage);
                }
                Arg::Out => {
                    enc.set_buffer(i, Some(&out), 0);
                    enc.use_resource(&*out, MTLResourceUsage::Write);
                }
                Arg::Bytes(w) => enc.set_bytes_directly(i, 4 * w.0.len(), w.0.as_ptr() as *const std::ffi::c_void),
            }
        }
        for _ in 0..crate::inkling::layers::phases::dups(self.name) {
            match self.grid {
                Grid::Groups(n) => enc.dispatch_thread_groups(
                    MTLSize { width: n, height: 1, depth: 1 },
                    MTLSize { width: TG, height: 1, depth: 1 },
                ),
                Grid::Threads(n) => enc.dispatch_threads(
                    MTLSize { width: n, height: 1, depth: 1 },
                    MTLSize { width: ELT_GROUP, height: 1, depth: 1 },
                ),
                Grid::Simd(n) => enc.dispatch_thread_groups(
                    MTLSize { width: n, height: 1, depth: 1 },
                    MTLSize { width: 32, height: 1, depth: 1 },
                ),
            }
        }
        drop(enc);
        drop(bound);
        Ok((MetalStorage::new(out, dev, self.out_elems, self.out_dtype), self.out_shape.clone()))
    }
}

/// The stacked inputs of [`Glue::pre_rows`]: row `r` of each at `r * H`.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub struct PreRows<'a> {
    pub n: usize,
    pub h: &'a Tensor,
    pub states: &'a [Tensor],
    pub queries: Option<&'a Tensor>,
    pub norms: &'a [Tensor],
    /// `[n, 4, H]` messages (q, k, v, mlp) and the q, k, v gates.
    pub gates: Option<(&'a Tensor, [GateW<'a>; 3])>,
    pub sliding: bool,
    pub eps: f64,
}

/// The stacked inputs of [`Glue::post_attn_rows`].
#[cfg(all(target_os = "macos", feature = "metal"))]
pub struct PostAttnRows<'a> {
    pub n: usize,
    pub attn_out: &'a Tensor,
    pub h: &'a Tensor,
    pub states: &'a [Tensor],
    pub boundary: bool,
    pub conv_w: &'a Tensor,
    pub mlp_query: &'a Tensor,
    /// `[n, 4, H]` messages (the mlp one is the fourth) and the mlp gate.
    pub gate: Option<(&'a Tensor, GateW<'a>)>,
    pub norm: &'a Tensor,
    pub router_w: &'a Tensor,
    pub eps: f64,
}

/// What [`Glue::post_attn_rows`] gives: the blocks (`[n * (2H + 2)]`, residual first), the normed rows
/// (`xn`, rows of `xs` from `xo`) and the router's scores `[n, E]`.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub struct PostAttnRowsOut {
    pub blocks: Tensor,
    pub xn: Tensor,
    pub xs: usize,
    pub xo: usize,
    pub scores: Tensor,
}

#[cfg(all(target_os = "macos", feature = "metal"))]
#[allow(clippy::too_many_arguments)]
fn rows_words(n: usize, per: usize, hs: usize, ms: usize, mo: usize, xs: usize, xo: usize, os: usize) -> Words {
    Words::default().u(n).u(per).u(hs).u(ms).u(mo).u(xs).u(xo).u(os)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
impl Glue {
    /// [`Self::messages`] for `n` rows: `states` and `partial` `[n, H]`; `[n, nq, H]`, each row bit for bit.
    pub fn messages_rows(&self, queries: &Tensor, states: &[Tensor], partial: &Tensor, n: usize) -> Result<Tensor> {
        let (nq, h) = queries.dims2()?;
        check_h(h)?;
        if states.len() > MAX_STATES || partial.elem_count() != n * h {
            candle_core::bail!("messages_rows: {} states, partial of {}", states.len(), partial.elem_count());
        }
        let args = Words::default()
            .u(h)
            .u(states.len())
            .u(nq)
            .u(0)
            .u(0)
            .u(0)
            .f(0.0)
            .f(BAR_EPS as f32)
            .f((1.0 / h as f64) as f32)
            .f((h as f64).powf(-0.5) as f32);
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..MAX_STATES {
            v.push(Arg::Tensor(states.get(i).unwrap_or(partial), n * h));
        }
        v.push(Arg::Tensor(queries, nq * h));
        v.push(Arg::Out);
        v.push(Arg::Bytes(args));
        v.push(Arg::Bytes(rows_words(n, nq, h, 0, 0, 0, 0, nq * h)));
        let op = Launch {
            name: "glue-msg-rows",
            pipe: &self.rows[1],
            args: v,
            out_elems: n * nq * h,
            out_shape: Shape::from((n, nq, h)),
            out_dtype: DType::F32,
            grid: Grid::Groups(n * nq),
        };
        partial.apply_op1_no_bwd(&op)
    }

    /// [`Self::pre`] for `n` stacked rows (split gates): `[n, nout, H]`.
    pub fn pre_rows(&self, a: &PreRows) -> Result<Tensor> {
        let n = a.n;
        let h = a.h.elem_count() / n.max(1);
        check_h(h)?;
        let n_states = a.states.len();
        if n_states > MAX_STATES || a.h.elem_count() != n * h {
            candle_core::bail!("pre_rows: {n_states} states, h of {}", a.h.elem_count());
        }
        let nq = match a.queries {
            Some(q) => q.dims2()?.0,
            None => 0,
        };
        let has_msg = a.gates.is_some();
        let want_n = if a.sliding { 1 } else { 3 };
        let nout = if a.sliding && !has_msg { 1 } else { 3 };
        let rank = match &a.gates {
            Some((_, g)) => gate_rank(g[0].down, h)?,
            None => 0,
        };
        let args = Words::default()
            .u(h)
            .u(n_states)
            .u(nq)
            .u(if has_msg { 2 } else { 0 })
            .u(want_n)
            .u(rank)
            .f(a.eps as f32)
            .f(BAR_EPS as f32)
            .f((1.0 / h as f64) as f32)
            .f((h as f64).powf(-0.5) as f32);
        let os = if has_msg { nout * h + 2 * nout } else { nout * h };
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..MAX_STATES {
            v.push(Arg::Tensor(a.states.get(i).unwrap_or(a.h), n * h));
        }
        v.push(match a.queries {
            Some(q) => Arg::Tensor(q, nq * h),
            None => Arg::Tensor(a.h, n * h),
        });
        for i in 0..3 {
            v.push(Arg::Tensor(&a.norms[i % a.norms.len()], h));
        }
        v.push(match &a.gates {
            Some((m, _)) => Arg::Tensor(m, n * 4 * h),
            None => Arg::Tensor(a.h, n * h),
        });
        v.push(Arg::Out);
        v.push(Arg::Bytes(args));
        v.push(Arg::Bytes(rows_words(n, nout, h, 4 * h, 0, 0, 0, os)));
        let op = Launch {
            name: "glue-pre-rows",
            pipe: &self.rows[0],
            args: v,
            out_elems: n * os,
            out_shape: Shape::from(n * os),
            out_dtype: DType::F32,
            grid: Grid::Groups(n * nout),
        };
        let xa = a.h.apply_op1_no_bwd(&op)?;
        match &a.gates {
            None => xa.reshape((n, nout, h)),
            Some((m, g)) => {
                let norms: Vec<&Tensor> = a.norms.iter().collect();
                let x = self.gates_split_rows(&xa, n, nout, h, rank, (os, 0), m, 0, g, &norms, a.eps)?;
                x.reshape((n, nout, h))
            }
        }
    }

    /// [`Self::gates_split`] for `n` rows of `per` gates: row `r`'s stage A block at `r * xso.0 + xso.1`,
    /// laid out as the one-row stage A (`per` rows, then two factors a gate); gate `j` of row `r` reads message
    /// `mo + j` of row `r` in `msgs` `[n, 4, H]`. `[n * per, H]`.
    #[allow(clippy::too_many_arguments)]
    fn gates_split_rows(
        &self,
        xa: &Tensor,
        n: usize,
        per: usize,
        h: usize,
        rank: usize,
        xso: (usize, usize),
        msgs: &Tensor,
        mo: usize,
        gates: &[GateW],
        norms: &[&Tensor],
        eps: f64,
    ) -> Result<Tensor> {
        if gates.len() != per || norms.is_empty() || norms.len() > 3 {
            candle_core::bail!("gates_split_rows: {per} gates a row, {} weights, {} norms", gates.len(), norms.len());
        }
        let ng = n * per;
        let args = || {
            Words::default().u(h).u(rank).u(per).u(norms.len()).f(eps as f32).f((1.0 / h as f64) as f32).u(GATE_CHANNELS)
        };
        let rw = || rows_words(n, per, h, 4 * h, mo, xso.0, xso.1, 0);
        let at = |i: usize| i.min(per - 1);
        let xa_len = xa.elem_count();
        let mut v: Vec<Arg> = vec![Arg::Primary, Arg::Tensor(msgs, n * 4 * h)];
        for i in 0..3 {
            v.push(Arg::Tensor(gates[at(i)].down, rank * 2 * h));
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args()));
        v.push(Arg::Bytes(rw()));
        let down = Launch {
            name: "glue-gate-down-rows",
            pipe: if wide() { &self.rows[11] } else { &self.rows[3] },
            args: v,
            out_elems: ng * rank,
            out_shape: Shape::from(ng * rank),
            out_dtype: DType::F32,
            grid: Grid::Simd(if wide() { per * rank } else { ng * rank }),
        };
        let g = xa.apply_op1_no_bwd(&down)?;
        let mut v: Vec<Arg> = vec![Arg::Primary, Arg::Tensor(&g, ng * rank), Arg::Tensor(msgs, n * 4 * h)];
        for i in 0..3 {
            v.push(Arg::Tensor(gates[at(i)].forget, h * rank));
        }
        for i in 0..3 {
            v.push(Arg::Tensor(gates[at(i)].gain, h * rank));
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args()));
        v.push(Arg::Bytes(rw()));
        let apply = Launch {
            name: "glue-gate-apply-rows",
            pipe: if wide() { &self.rows[12] } else { &self.rows[4] },
            args: v,
            out_elems: ng * h,
            out_shape: Shape::from(ng * h),
            out_dtype: DType::F32,
            grid: Grid::Simd(if wide() { per } else { ng } * h.div_ceil(GATE_CHANNELS)),
        };
        let _ = xa_len;
        let x = xa.apply_op1_no_bwd(&apply)?;
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..3 {
            v.push(Arg::Tensor(norms[i % norms.len()], h));
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args()));
        v.push(Arg::Bytes(rw()));
        let norm = Launch {
            name: "glue-gate-norm-rows",
            pipe: &self.rows[5],
            args: v,
            out_elems: ng * h,
            out_shape: Shape::from((ng, h)),
            out_dtype: DType::F32,
            grid: Grid::Groups(ng),
        };
        x.apply_op1_no_bwd(&norm)
    }

    /// [`Self::post_attn`] for `n` stacked rows (split gate and router), `ring` advanced `n` rows.
    pub fn post_attn_rows(&self, a: &PostAttnRows, ring: &mut ConvRing) -> Result<PostAttnRowsOut> {
        let n = a.n;
        let h = a.h.elem_count() / n.max(1);
        check_h(h)?;
        let k = a.conv_w.dims2()?.1;
        check_ring(ring, k, h)?;
        let n_states = a.states.len();
        let experts = a.router_w.dims2()?.0;
        if n_states > MAX_STATES || experts > MAX_EXPERTS || a.attn_out.elem_count() != n * h {
            candle_core::bail!("post_attn_rows: {n_states} states, {experts} experts");
        }
        let rank = match &a.gate {
            Some((_, g)) => gate_rank(g.down, h)?,
            None => 0,
        };
        let args = Words::default()
            .u(h)
            .u(n_states)
            .u(a.boundary as usize)
            .u(if a.gate.is_some() { 2 } else { 0 })
            .u(rank)
            .u(0)
            .u(k)
            .u(ring.pos)
            .f(a.eps as f32)
            .f(BAR_EPS as f32)
            .f((1.0 / h as f64) as f32)
            .f((h as f64).powf(-0.5) as f32)
            .f(conv_scale(k));
        let os = 2 * h + 2;
        let mut v: Vec<Arg> =
            vec![Arg::Primary, Arg::Owned(&ring.buf, false), Arg::Tensor(a.conv_w, h * k), Arg::Tensor(a.h, n * h)];
        for i in 0..MAX_STATES {
            v.push(Arg::Tensor(a.states.get(i).unwrap_or(a.h), n * h));
        }
        v.push(Arg::Tensor(a.mlp_query, h));
        v.push(match &a.gate {
            Some((m, _)) => Arg::Tensor(m, n * 4 * h),
            None => Arg::Tensor(a.h, n * h),
        });
        v.push(Arg::Tensor(a.norm, h));
        v.push(Arg::Out);
        v.push(Arg::Bytes(args));
        v.push(Arg::Bytes(rows_words(n, 1, h, 4 * h, 3, 0, 0, os)));
        let op = Launch {
            name: "glue-post-attn-rows",
            pipe: &self.rows[2],
            args: v,
            out_elems: n * os,
            out_shape: Shape::from(n * os),
            out_dtype: DType::F32,
            grid: Grid::Groups(n),
        };
        // The ring is not written: `Glue::ring_commit` adds the rows a caller keeps.
        let blocks = a.attn_out.apply_op1_no_bwd(&op)?;
        let (xn, xs, xo) = match &a.gate {
            Some((m, g)) => {
                let x = self.gates_split_rows(&blocks, n, 1, h, rank, (os, h), m, 3, std::slice::from_ref(g), &[a.norm], a.eps)?;
                (x, h, 0)
            }
            None => (blocks.clone(), os, h),
        };
        let rop = Launch {
            name: "glue-router-rows",
            pipe: if wide() { &self.rows[13] } else { &self.rows[6] },
            args: vec![
                Arg::Primary,
                Arg::Tensor(a.router_w, experts * h),
                Arg::Out,
                Arg::Bytes(Words::default().u(h).u(experts)),
                Arg::Bytes(rows_words(n, 1, 0, 0, 0, xs, xo, 0)),
            ],
            out_elems: n * experts,
            out_shape: Shape::from((n, experts)),
            out_dtype: DType::F32,
            grid: Grid::Simd(if wide() { experts } else { n * experts }),
        };
        let scores = xn.apply_op1_no_bwd(&rop)?;
        Ok(PostAttnRowsOut { blocks, xn, xs, xo, scores })
    }

    /// [`Self::top8`] then [`Self::sel`] for `n` rows of scores `[n, E]`: every row's `k` ids, then every
    /// row's weight bits, `[2 n k]` u32.
    pub fn route_rows(&self, scores: &Tensor, bias: &Tensor, k: usize, scale: f64, n: usize) -> Result<Tensor> {
        let e = scores.elem_count() / n.max(1);
        if e > MAX_EXPERTS || k == 0 || k >= e || scores.elem_count() != n * e {
            candle_core::bail!("route_rows: {k} of {e} experts over {n} rows");
        }
        let args = || Words::default().u(e).u(k).f(scale as f32);
        let w = e + 2 * k + 1;
        let op = Launch {
            name: "glue-top8-rows",
            pipe: &self.rows[7],
            args: vec![Arg::Primary, Arg::Tensor(bias, e), Arg::Out, Arg::Bytes(args())],
            out_elems: n * w,
            out_shape: Shape::from(n * w),
            out_dtype: DType::F32,
            grid: Grid::Groups(n),
        };
        let top = scores.apply_op1_no_bwd(&op)?;
        let op = Launch {
            name: "glue-sel-rows",
            pipe: &self.rows[8],
            args: vec![
                Arg::Primary,
                Arg::Out,
                Arg::Bytes(Words::default().u(e).u(k).f(0.0)),
                Arg::Bytes(rows_words(n, 1, 0, 0, 0, 0, 0, 0)),
            ],
            out_elems: 2 * n * k,
            out_shape: Shape::from(2 * n * k),
            out_dtype: DType::U32,
            grid: Grid::Threads(n * k),
        };
        top.apply_op1_no_bwd(&op)
    }

    /// [`Self::post_mlp`] for `n` rows: `moe` `[n, H]`, the residuals in `blocks` at `r * rs`; `[n, H]`, `ring`
    /// advanced `n` rows.
    pub fn post_mlp_rows(&self, moe: &Tensor, blocks: &Tensor, rs: usize, conv_w: &Tensor, ring: &mut ConvRing, n: usize) -> Result<Tensor> {
        let h = moe.elem_count() / n.max(1);
        let k = conv_w.dims2()?.1;
        check_ring(ring, k, h)?;
        let args = Words::default().u(h).u(k).u(ring.pos).f(conv_scale(k));
        let op = Launch {
            name: "glue-post-mlp-rows",
            pipe: &self.rows[9],
            args: vec![
                Arg::Primary,
                Arg::Owned(&ring.buf, false),
                Arg::Tensor(conv_w, h * k),
                Arg::Tensor(blocks, blocks.elem_count()),
                Arg::Out,
                Arg::Bytes(args),
                Arg::Bytes(rows_words(n, 1, 0, 0, 0, rs, 0, 0)),
            ],
            out_elems: n * h,
            out_shape: Shape::from((n, h)),
            out_dtype: DType::F32,
            grid: Grid::Threads(h),
        };
        moe.apply_op1_no_bwd(&op)
    }

    /// Push the first `keep` rows of `x` (row `r` at `r * stride + off`, `c` channels) into the ring `buf` of
    /// `k - 1` rows whose oldest is at `pos`, oldest first; `pos` advanced `keep` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn ring_commit(
        &self,
        buf: &Buf,
        pos: &mut usize,
        k: usize,
        c: usize,
        x: &Tensor,
        stride: usize,
        off: usize,
        keep: usize,
    ) -> Result<()> {
        if keep == 0 {
            return Ok(());
        }
        if off + c > stride || x.elem_count() < keep * stride {
            candle_core::bail!("ring_commit: {keep} rows of {stride} from {off} for {c} channels in {}", x.elem_count());
        }
        let args = Words::default().u(c).u(k).u(*pos).u(keep).u(stride).u(off);
        let op = Launch {
            name: "glue-ring-commit",
            pipe: &self.rows[10],
            args: vec![Arg::Primary, Arg::Owned(buf, true), Arg::Bytes(args)],
            out_elems: 1,
            out_shape: Shape::from(1),
            out_dtype: DType::F32,
            grid: Grid::Threads(c),
        };
        x.contiguous()?.apply_op1_no_bwd(&op)?;
        *pos = (*pos + keep) % (k - 1);
        Ok(())
    }

    /// [`Self::ring_commit`] on a post-attention or post-MLP ring.
    pub fn conv_ring_commit(&self, ring: &mut ConvRing, x: &Tensor, keep: usize) -> Result<()> {
        let (k, c) = (ring.k, ring.c);
        self.ring_commit(&ring.buf.clone(), &mut ring.pos, k, c, x, c, 0, keep)
    }
}
