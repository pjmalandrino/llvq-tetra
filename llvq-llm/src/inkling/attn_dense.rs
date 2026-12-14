//! The dense products of one decoded attention row of Inkling 2 Mini, on
//! Metal, reading the weights in BF16 as the checkpoint stores them.
//!
//! A visit's attention today runs seven candle GEMMs over weights widened to
//! f32 at load, and about thirty small operations around them
//! (`AttnWeights::forward_chunked` in `inkling/layers/attn.rs`). These kernels do the same
//! work for ONE row in three launches, f32 accumulation throughout:
//!
//!   - [`AttnDense::stage_in`], launch 1 (`ad_products`): every product that
//!     reads an attention input, one SIMD-group a weight row, the rows of
//!     `wq`, `wr`, `attn_sink_proj`, `gate_attn` (query input), `wk` and the
//!     key `weight_proj` (key input), `wv` and the value `weight_proj` (value
//!     input), all from one owned BF16 buffer read once, in order.
//!   - [`AttnDense::stage_in`], launch 2 (`ad_finish`): one threadgroup a
//!     head. The query's learned scale, L2 clip and log scale; the relative
//!     states' scale, clip, log scale and their projection to the relative
//!     logits; the sinks; the output gate's sigmoid; the key and value
//!     convolutions (static or dynamic) on device rings, the key's L2 clip and
//!     the value's unweighted RMS norm.
//!   - [`AttnDense::stage_out`] (`ad_out`): `(a * gate) @ wo.T`, one SIMD-group
//!     an output row, the gate product formed as the reference forms it.
//!
//! Exactness. The products sum in a SIMD-group order, not in candle's GEMM
//! order, so every output is class B against `inkling/layers/` (gated at a
//! relative 1e-5 by `tests/inkling_attn_dense.rs`). Everything after a
//! product is the reference's operations in the reference's order: the
//! elementwise steps one for one (constants narrowed from f64 to f32 as
//! candle's `affine` narrows them, `fp contract(off)`, precise `sqrt`, `exp`
//! and division), and the sums of squares of the clips and the norm in the
//! lane order of candle's CPU `vec_sum` on aarch64 (16 lanes, then a fixed
//! fold). Given products that are exact in f32, the query, key, value, sinks
//! and rings are therefore bit for bit those of the CPU reference; the test
//! builds such inputs to prove it. Two outputs stay class B in every case:
//! the relative logits, whose 16-term product has the matmul's order problem
//! again, and the gate, whose `exp` is Metal's and differs from the host
//! libm's `expf` in the last bit on some inputs.
//!
//! The outputs keep the layouts `forward_chunked` hands to the cache and the
//! score step: the query `[heads, 1, d]`, the key and the value
//! `[kv_heads, 1, d]`, the relative logits `[heads, 1, extent]`, the sinks
//! `[heads, 1, 1]`, the gate `[1, heads * d]`.
//!
//! `inkling/layers/` runs these kernels for a one-row visit when the loader chose
//! them (`LayerWeights::load_dense`, through [`FusedAttn`]); the key and
//! value rings then live in the slot ([`AttnSlot`]). Same candle traps as
//! `crate::fused_metal` (its header) and `inkling::glue`: the compile runs
//! under `catch_unwind`; the weight and ring buffers are OWNED, so the
//! allocator never hands them out as scratch; every output word is written.
#![cfg(ink_glue)]

use std::sync::{Arc, RwLockReadGuard};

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

/// The score kernel of `super::attn_scores`.
pub type RowKernel = super::attn_scores::AttnRow;

/// A compiled kernel.
#[cfg(all(target_os = "macos", feature = "metal"))]
type Pipe = ComputePipeline;
#[cfg(llvq_cuda)]
type Pipe = CudaFunction;

/// A buffer this module owns on the device: BF16 weights or an f32 ring.
#[cfg(all(target_os = "macos", feature = "metal"))]
type Buf = Arc<Buffer>;
#[cfg(llvq_cuda)]
pub enum Buf {
    U16(CudaSlice<u16>),
    F32(CudaSlice<f32>),
    /// int8 codes (`attn_q8`).
    U8(CudaSlice<u8>),
    /// int8 scale and bias pairs (`attn_q8`).
    U32(CudaSlice<u32>),
}

#[cfg(llvq_cuda)]
impl Buf {
    /// The device address.
    fn addr(&self, st: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>) -> u64 {
        match self {
            Buf::U16(s) => s.device_ptr(st).0,
            Buf::F32(s) => s.device_ptr(st).0,
            Buf::U8(s) => s.device_ptr(st).0,
            Buf::U32(s) => s.device_ptr(st).0,
        }
    }

    /// Bytes on the device.
    fn bytes(&self) -> usize {
        match self {
            Buf::U16(s) => 2 * s.len(),
            Buf::F32(s) => 4 * s.len(),
            Buf::U8(s) => s.len(),
            Buf::U32(s) => 4 * s.len(),
        }
    }
}

/// The int8 g64 form of a layer's attention rows (`attn_q8`): the codes and
/// pairs of the rows `ad_products` reads, then of `wo`.
#[cfg(llvq_cuda)]
pub struct Q8Bufs {
    rows_codes: Buf,
    rows_pairs: Buf,
    wo_codes: Buf,
    wo_pairs: Buf,
}

pub use super::attn_q8::Q8Stats;

#[cfg(all(target_os = "macos", feature = "metal"))]
fn up_u16(device: &Device, v: &[u16]) -> Result<Buf> {
    let Device::Metal(dev) = device else { candle_core::bail!("attn_dense wants a Metal device") };
    dev.new_buffer_with_data(v)
}
#[cfg(all(target_os = "macos", feature = "metal"))]
fn up_f32(device: &Device, v: &[f32]) -> Result<Buf> {
    let Device::Metal(dev) = device else { candle_core::bail!("attn_dense wants a Metal device") };
    dev.new_buffer_with_data(v)
}
#[cfg(llvq_cuda)]
fn up_u16(device: &Device, v: &[u16]) -> Result<Buf> {
    let Device::Cuda(dev) = device else { candle_core::bail!("attn_dense wants a CUDA device") };
    Ok(Buf::U16(dev.cuda_stream().clone_htod(v).map_err(|e| candle_core::Error::msg(format!("attn_dense: upload: {e}")))?))
}
#[cfg(llvq_cuda)]
fn up_f32(device: &Device, v: &[f32]) -> Result<Buf> {
    let Device::Cuda(dev) = device else { candle_core::bail!("attn_dense wants a CUDA device") };
    Ok(Buf::F32(dev.cuda_stream().clone_htod(v).map_err(|e| candle_core::Error::msg(format!("attn_dense: upload: {e}")))?))
}

use super::config::InklingConfig;
use super::layers::{AttnMats, AttnWeights, KvConv};

/// Threads a threadgroup of the two matrix-vector kernels: 8 SIMD-groups,
/// one weight row each.
const MV_TG: usize = super::units::MV_TG;
/// Rows a simdgroup of `ad_products_q8` and `ad_out_q8` (lever `attn_q8`); `Q8_R` in the MSL.
const Q8_R: usize = 2;
/// Rows a simdgroup of `ad_products_r2` and `ad_out_r2` (lever `attn_r2`); `AD_R` in the MSL.
#[cfg(all(target_os = "macos", feature = "metal"))]
const AD_R: usize = 2;

/// Rows one SIMD-group of the products and out launches computes: `Q8_R` under `attn_q8`, `AD_R` under `attn_r2`,
/// else one.
/// `LLVQ_NIGHT_ATTN_Q8=only`: the int8 form built and the BF16 one dropped (measurement of the memory).
fn q8_only() -> bool {
    cfg!(all(target_os = "macos", feature = "metal")) && std::env::var("LLVQ_NIGHT_ATTN_Q8").is_ok_and(|v| v == "only")
}

fn rows_a_simdgroup(q8: bool) -> usize {
    if q8 {
        return Q8_R;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if super::layers::phases::lever("attn_r4") {
        return 4;
    }
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if super::layers::phases::lever("attn_r2") {
        return AD_R;
    }
    1
}
/// Threads a threadgroup of `ad_finish`.
const FIN_TG: usize = super::units::FIN_TG;
/// Largest head width `ad_finish` stages in threadgroup memory.
pub const MAX_HD: usize = 256;
/// Largest relative width.
pub const MAX_DREL: usize = 64;
/// Largest convolution kernel.
pub const MAX_TAPS: usize = 8;
/// The epsilon `layers::l2_clip` adds to the norm, fixed whatever the config.
const CLIP_EPS: f64 = 1e-6;

#[cfg(llvq_cuda)]
use super::units::ATTN_CU as SRC_CUDA;
// Stage fT of the draft route: the attention of T rows in the launches of
// one (`attn_dense_rows.rs`), a child module so it reads the private fields.
#[cfg(llvq_cuda)]
#[path = "attn_dense_rows.rs"]
mod rows;
#[cfg(llvq_cuda)]
pub use rows::StageInRows;

/// Lever L1: the int8 g64 twins of `ad_products`, `ad_out` and `ad_widen`
/// (`kernels/ink_attn_q8.cu`), appended after `ink_attn.cu` in a unit of its own.
#[cfg(llvq_cuda)]
use super::units::ATTN_Q8_CU as SRC_Q8_CUDA;
/// Widest `wo` input `ad_out_q8` stages in shared memory.
pub const Q8_MAX_DIN: usize = super::units::Q8_MAX_DIN;

#[cfg(all(target_os = "macos", feature = "metal"))]
const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#define NSG (MV_TG / 32u)
#define MAX_HD 256u
#define MAX_DREL 64u

struct ProdArgs { uint h; uint rows; uint q_rows; uint k_rows; };

struct FinArgs {
    uint nh; uint nkv; uint hd; uint dr; uint ext; uint taps; uint dyn; uint has_tau; uint pos_k; uint pos_v;
    uint off_r; uint off_s; uint off_g; uint off_k; uint off_pk; uint off_v; uint off_pv;
    uint so_rs; uint so_rp; uint so_kc; uint so_vc;
    uint oo_k; uint oo_v; uint oo_rel; uint oo_s; uint oo_g;
    float qk_thr; float rel_thr; float clip_eps; float eps; float inv_hd; float tau; float conv_scale;
};

struct OutArgs { uint din; uint rows; };

static inline float bf_lo(uint w) { return as_type<float>(w << 16); }
static inline float bf_hi(uint w) { return as_type<float>(w & 0xffff0000u); }
static inline float bfv(device const ushort *p, uint i) { return as_type<float>(uint(p[i]) << 16); }

// Eight BF16 weights (one uint4) against eight activations, added in index order.
static inline float dot8(uint4 w, float4 x0, float4 x1, float acc) {
    float p;
    p = bf_lo(w.x) * x0.x; acc = acc + p;
    p = bf_hi(w.x) * x0.y; acc = acc + p;
    p = bf_lo(w.y) * x0.z; acc = acc + p;
    p = bf_hi(w.y) * x0.w; acc = acc + p;
    p = bf_lo(w.z) * x1.x; acc = acc + p;
    p = bf_hi(w.z) * x1.y; acc = acc + p;
    p = bf_lo(w.w) * x1.z; acc = acc + p;
    p = bf_hi(w.w) * x1.w; acc = acc + p;
    return acc;
}

// Launch 1: out[r] = x(r) . w[r], one SIMD-group a row. Rows below q_rows read
// the query input, the next k_rows the key input, the rest the value input.
kernel void ad_products(
    device const float *xq [[buffer(0)]],
    device const float *xk [[buffer(1)]],
    device const float *xv [[buffer(2)]],
    device const uint4 *w [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ProdArgs &a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r = tg * NSG + sg;
    if (r >= a.rows) { return; }
    device const float *x = r < a.q_rows ? xq : (r < a.q_rows + a.k_rows ? xk : xv);
    device const packed_float4 *x4 = (device const packed_float4 *)x;
    const uint n8 = a.h / 8u;
    device const uint4 *wr = w + (ulong)r * n8;
    float acc = 0.0f;
    for (uint i = lane; i < n8; i += 32u) {
        acc = dot8(wr[i], float4(x4[2u * i]), float4(x4[2u * i + 1u]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) { out[r] = acc; }
}

// candle's CPU sum over a contiguous last dim on aarch64 (cpu/mod.rs vec_sum
// with the NEON unit): 16 lane sums over the whole 16-blocks, folded as
// vec_reduce folds them, then the leftovers in order.
static float cpu_sum(threadgroup const float *x, uint n) {
    float s[16];
    for (uint l = 0; l < 16u; l++) { s[l] = 0.0f; }
    const uint np = n & ~15u;
    for (uint i = 0; i < np; i += 16u) {
        for (uint l = 0; l < 16u; l++) { s[l] = s[l] + x[i + l]; }
    }
    float v[4];
    for (uint e = 0; e < 4u; e++) {
        float a = s[e] + s[4u + e];
        float b = s[8u + e] + s[12u + e];
        v[e] = a + b;
    }
    float lo = v[0] + v[1];
    float hi = v[2] + v[3];
    float b = lo + hi;
    for (uint i = np; i < n; i++) { b = b + x[i]; }
    return b;
}

// The factor of layers::l2_clip: min(thr * recip(sqrt(sum x^2) + 1e-6), 1),
// each step one candle op (affine = x * mul + add, both rounded).
static float clip_factor(threadgroup const float *sq, uint n, float thr, float ceps) {
    float s = cpu_sum(sq, n);
    float norm = precise::sqrt(s);
    float t = norm * 1.0f;
    t = t + ceps;
    float r = precise::divide(1.0f, t);
    float f = r * thr;
    f = f + 0.0f;
    return min(f, 1.0f);
}

// One channel of layers::short_conv on the ring: taps oldest first, then x;
// the residual and the output scale. x replaces the oldest row.
static float conv_static(device float *ring, device const ushort *wt, uint wo, float x, uint c, uint C, uint k,
                         uint pos, float scale) {
    const uint k1 = k - 1u;
    float acc = 0.0f;
    for (uint t = 0; t < k1; t++) {
        float v = ring[((pos + t) % k1) * C + c];
        float p = v * bfv(wt, wo + c * k + t);
        acc = acc + p;
    }
    float p = x * bfv(wt, wo + c * k + k1);
    acc = acc + p;
    ring[pos * C + c] = x;
    float o = acc + x;
    return o * scale;
}

// One channel of layers::dynamic_conv: tap `lag` back is dw[lag] +
// static_w[lag, c]; lag 0 is x, lag l the l-th newest history row.
static float conv_dyn(device float *ring, device const ushort *wt, uint so, device const float *dw, float x, uint c,
                      uint C, uint k, uint pos, float scale) {
    const uint k1 = k - 1u;
    float acc = 0.0f;
    for (uint lag = 0; lag < k; lag++) {
        float src = lag == 0u ? x : ring[((pos + k1 - lag) % k1) * C + c];
        float wv = dw[lag] + bfv(wt, so + lag * C + c);
        float p = src * wv;
        acc = acc + p;
    }
    ring[pos * C + c] = x;
    float o = acc + x;
    return o * scale;
}

// Launch 2. Threadgroups [0, nh): query head g, its relative states and
// logits, its sink, its gate channels. [nh, nh + nkv): key head. Then value heads.
kernel void ad_finish(
    device const float *P [[buffer(0)]],
    device const ushort *small [[buffer(1)]],
    device float *ring_k [[buffer(2)]],
    device float *ring_v [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant FinArgs &a [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float X[MAX_HD];
    threadgroup float SQ[MAX_HD];
    threadgroup float R[MAX_DREL];
    threadgroup float RS[MAX_DREL];
    threadgroup float FAC[2];
    const uint hd = a.hd;
    if (g < a.nh) {
        const uint h = g;
        for (uint c = tid; c < hd; c += FIN_TG) {
            float v = P[h * hd + c] * bfv(small, h * hd + c);
            X[c] = v;
            SQ[c] = v * v;
        }
        for (uint j = tid; j < a.dr; j += FIN_TG) {
            float v = P[a.off_r + h * a.dr + j] * bfv(small, a.so_rs + h * a.dr + j);
            R[j] = v;
            RS[j] = v * v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            FAC[0] = clip_factor(SQ, hd, a.qk_thr, a.clip_eps);
            FAC[1] = clip_factor(RS, a.dr, a.rel_thr, a.clip_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < hd; c += FIN_TG) {
            float q = X[c] * FAC[0];
            if (a.has_tau != 0u) { q = q * a.tau; }
            out[h * hd + c] = q;
        }
        for (uint j = tid; j < a.dr; j += FIN_TG) {
            float r = R[j] * FAC[1];
            if (a.has_tau != 0u) { r = r * a.tau; }
            R[j] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < a.ext; e += FIN_TG) {
            float acc = 0.0f;
            for (uint j = 0; j < a.dr; j++) {
                float p = R[j] * bfv(small, a.so_rp + j * a.ext + e);
                acc = acc + p;
            }
            out[a.oo_rel + h * a.ext + e] = acc;
        }
        if (tid == 0u) { out[a.oo_s + h] = P[a.off_s + h]; }
        for (uint c = tid; c < hd; c += FIN_TG) {
            float v = P[a.off_g + h * hd + c];
            float z = precise::exp(-v);
            z = z + 1.0f;
            out[a.oo_g + h * hd + c] = precise::divide(1.0f, z);
        }
        return;
    }
    const bool is_k = g < a.nh + a.nkv;
    const uint hh = is_k ? g - a.nh : g - a.nh - a.nkv;
    const uint C = a.nkv * hd;
    device float *ring = is_k ? ring_k : ring_v;
    const uint pos = is_k ? a.pos_k : a.pos_v;
    const uint off = is_k ? a.off_k : a.off_v;
    const uint offp = is_k ? a.off_pk : a.off_pv;
    const uint so = is_k ? a.so_kc : a.so_vc;
    for (uint c = tid; c < hd; c += FIN_TG) {
        const uint ch = hh * hd + c;
        float x = P[off + ch];
        float y = a.dyn != 0u
            ? conv_dyn(ring, small, so, P + offp + hh * a.taps, x, ch, C, a.taps, pos, a.conv_scale)
            : conv_static(ring, small, so, x, ch, C, a.taps, pos, a.conv_scale);
        X[c] = y;
        SQ[c] = y * y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        if (is_k) {
            FAC[0] = clip_factor(SQ, hd, a.qk_thr, a.clip_eps);
        } else {
            // layers::rms_unweighted: recip(sqrt(mean(x^2) + eps)).
            float s = cpu_sum(SQ, hd);
            float ms = s * a.inv_hd;
            ms = ms + 0.0f;
            ms = ms * 1.0f;
            ms = ms + a.eps;
            FAC[0] = precise::divide(1.0f, precise::sqrt(ms));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint oo = is_k ? a.oo_k : a.oo_v;
    for (uint c = tid; c < hd; c += FIN_TG) { out[oo + hh * hd + c] = X[c] * FAC[0]; }
}

// stage_out: out[r] = (a * gate) . wo[r], one SIMD-group a row.
kernel void ad_out(
    device const float *av [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant OutArgs &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r = tg * NSG + sg;
    if (r >= p.rows) { return; }
    device const packed_float4 *a4 = (device const packed_float4 *)av;
    device const packed_float4 *g4 = (device const packed_float4 *)gate;
    const uint n8 = p.din / 8u;
    device const uint4 *wr = w + (ulong)r * n8;
    float acc = 0.0f;
    for (uint i = lane; i < n8; i += 32u) {
        float4 x0 = float4(a4[2u * i]) * float4(g4[2u * i]);
        float4 x1 = float4(a4[2u * i + 1u]) * float4(g4[2u * i + 1u]);
        acc = dot8(wr[i], x0, x1, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) { out[r] = acc; }
}

// Lever attn_r2 (class A, night of 2026-12-11): ad_products and ad_out with
// AD_R rows a SIMD-group. The activation chunk is loaded once for the rows and
// each row's sum is the served one: same lanes, dot8 order, simd_sum.
#define AD_R 2u

kernel void ad_products_r2(
    device const float *xq [[buffer(0)]],
    device const float *xk [[buffer(1)]],
    device const float *xv [[buffer(2)]],
    device const uint4 *w [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ProdArgs &a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * AD_R;
    if (r0 >= a.rows) { return; }
    const uint n8 = a.h / 8u;
    device const packed_float4 *x4[AD_R];
    device const uint4 *wr[AD_R];
    float acc[AD_R];
    for (uint t = 0u; t < AD_R; t++) {
        uint r = min(r0 + t, a.rows - 1u);
        device const float *x = r < a.q_rows ? xq : (r < a.q_rows + a.k_rows ? xk : xv);
        x4[t] = (device const packed_float4 *)x;
        wr[t] = w + (ulong)r * n8;
        acc[t] = 0.0f;
    }
    const bool one_x = x4[0] == x4[AD_R - 1u];
    for (uint i = lane; i < n8; i += 32u) {
        float4 y0 = float4(x4[0][2u * i]);
        float4 y1 = float4(x4[0][2u * i + 1u]);
        for (uint t = 0u; t < AD_R; t++) {
            if (!one_x && t > 0u) { y0 = float4(x4[t][2u * i]); y1 = float4(x4[t][2u * i + 1u]); }
            acc[t] = dot8(wr[t][i], y0, y1, acc[t]);
        }
    }
    for (uint t = 0u; t < AD_R; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < a.rows) { out[r0 + t] = v; }
    }
}

kernel void ad_out_r2(
    device const float *av [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant OutArgs &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * AD_R;
    if (r0 >= p.rows) { return; }
    device const packed_float4 *a4 = (device const packed_float4 *)av;
    device const packed_float4 *g4 = (device const packed_float4 *)gate;
    const uint n8 = p.din / 8u;
    float acc[AD_R];
    for (uint t = 0u; t < AD_R; t++) { acc[t] = 0.0f; }
    for (uint i = lane; i < n8; i += 32u) {
        float4 x0 = float4(a4[2u * i]) * float4(g4[2u * i]);
        float4 x1 = float4(a4[2u * i + 1u]) * float4(g4[2u * i + 1u]);
        for (uint t = 0u; t < AD_R; t++) {
            uint r = min(r0 + t, p.rows - 1u);
            acc[t] = dot8(w[(ulong)r * n8 + i], x0, x1, acc[t]);
        }
    }
    for (uint t = 0u; t < AD_R; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < p.rows) { out[r0 + t] = v; }
    }
}

// Lever prod_unroll (class A, night of 2026-12-11): ad_products_r2 and
// ad_out_r2 with each lane's loads issued AD_U strides ahead of its sums. Each
// row's sum keeps the served order: same lanes, strides ascending, dot8, simd_sum.
#define AD_U 3u

kernel void ad_products_r2u(
    device const float *xq [[buffer(0)]],
    device const float *xk [[buffer(1)]],
    device const float *xv [[buffer(2)]],
    device const uint4 *w [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ProdArgs &a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * AD_R;
    if (r0 >= a.rows) { return; }
    const uint n8 = a.h / 8u;
    device const packed_float4 *x4[AD_R];
    device const uint4 *wr[AD_R];
    float acc[AD_R];
    for (uint t = 0u; t < AD_R; t++) {
        uint r = min(r0 + t, a.rows - 1u);
        device const float *x = r < a.q_rows ? xq : (r < a.q_rows + a.k_rows ? xk : xv);
        x4[t] = (device const packed_float4 *)x;
        wr[t] = w + (ulong)r * n8;
        acc[t] = 0.0f;
    }
    uint i = lane;
    for (; i + 32u * (AD_U - 1u) < n8; i += 32u * AD_U) {
        uint4 wv[AD_R][AD_U];
        float4 y0[AD_R][AD_U];
        float4 y1[AD_R][AD_U];
        for (uint u = 0u; u < AD_U; u++) {
            uint j = i + 32u * u;
            for (uint t = 0u; t < AD_R; t++) {
                wv[t][u] = wr[t][j];
                y0[t][u] = float4(x4[t][2u * j]);
                y1[t][u] = float4(x4[t][2u * j + 1u]);
            }
        }
        for (uint u = 0u; u < AD_U; u++) {
            for (uint t = 0u; t < AD_R; t++) { acc[t] = dot8(wv[t][u], y0[t][u], y1[t][u], acc[t]); }
        }
    }
    for (; i < n8; i += 32u) {
        for (uint t = 0u; t < AD_R; t++) {
            acc[t] = dot8(wr[t][i], float4(x4[t][2u * i]), float4(x4[t][2u * i + 1u]), acc[t]);
        }
    }
    for (uint t = 0u; t < AD_R; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < a.rows) { out[r0 + t] = v; }
    }
}

kernel void ad_out_r2u(
    device const float *av [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant OutArgs &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * AD_R;
    if (r0 >= p.rows) { return; }
    device const packed_float4 *a4 = (device const packed_float4 *)av;
    device const packed_float4 *g4 = (device const packed_float4 *)gate;
    const uint n8 = p.din / 8u;
    device const uint4 *wr[AD_R];
    float acc[AD_R];
    for (uint t = 0u; t < AD_R; t++) { wr[t] = w + (ulong)min(r0 + t, p.rows - 1u) * n8; acc[t] = 0.0f; }
    uint i = lane;
    for (; i + 32u * (AD_U - 1u) < n8; i += 32u * AD_U) {
        uint4 wv[AD_R][AD_U];
        float4 a0[AD_U], a1[AD_U], b0[AD_U], b1[AD_U];
        for (uint u = 0u; u < AD_U; u++) {
            uint j = i + 32u * u;
            a0[u] = float4(a4[2u * j]); b0[u] = float4(g4[2u * j]);
            a1[u] = float4(a4[2u * j + 1u]); b1[u] = float4(g4[2u * j + 1u]);
            for (uint t = 0u; t < AD_R; t++) { wv[t][u] = wr[t][j]; }
        }
        for (uint u = 0u; u < AD_U; u++) {
            float4 x0 = a0[u] * b0[u];
            float4 x1 = a1[u] * b1[u];
            for (uint t = 0u; t < AD_R; t++) { acc[t] = dot8(wv[t][u], x0, x1, acc[t]); }
        }
    }
    for (; i < n8; i += 32u) {
        float4 x0 = float4(a4[2u * i]) * float4(g4[2u * i]);
        float4 x1 = float4(a4[2u * i + 1u]) * float4(g4[2u * i + 1u]);
        for (uint t = 0u; t < AD_R; t++) { acc[t] = dot8(wr[t][i], x0, x1, acc[t]); }
    }
    for (uint t = 0u; t < AD_R; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < p.rows) { out[r0 + t] = v; }
    }
}

// Lever attn_r4: the same with four rows a SIMD-group.
#define AD_R4 4u

kernel void ad_products_r4(
    device const float *xq [[buffer(0)]],
    device const float *xk [[buffer(1)]],
    device const float *xv [[buffer(2)]],
    device const uint4 *w [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ProdArgs &a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * AD_R4;
    if (r0 >= a.rows) { return; }
    const uint n8 = a.h / 8u;
    device const packed_float4 *x4[AD_R4];
    device const uint4 *wr[AD_R4];
    float acc[AD_R4];
    for (uint t = 0u; t < AD_R4; t++) {
        uint r = min(r0 + t, a.rows - 1u);
        device const float *x = r < a.q_rows ? xq : (r < a.q_rows + a.k_rows ? xk : xv);
        x4[t] = (device const packed_float4 *)x;
        wr[t] = w + (ulong)r * n8;
        acc[t] = 0.0f;
    }
    const bool one_x = x4[0] == x4[AD_R4 - 1u];
    for (uint i = lane; i < n8; i += 32u) {
        float4 y0 = float4(x4[0][2u * i]);
        float4 y1 = float4(x4[0][2u * i + 1u]);
        for (uint t = 0u; t < AD_R4; t++) {
            if (!one_x && t > 0u) { y0 = float4(x4[t][2u * i]); y1 = float4(x4[t][2u * i + 1u]); }
            acc[t] = dot8(wr[t][i], y0, y1, acc[t]);
        }
    }
    for (uint t = 0u; t < AD_R4; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < a.rows) { out[r0 + t] = v; }
    }
}

kernel void ad_out_r4(
    device const float *av [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant OutArgs &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * AD_R4;
    if (r0 >= p.rows) { return; }
    device const packed_float4 *a4 = (device const packed_float4 *)av;
    device const packed_float4 *g4 = (device const packed_float4 *)gate;
    const uint n8 = p.din / 8u;
    float acc[AD_R4];
    for (uint t = 0u; t < AD_R4; t++) { acc[t] = 0.0f; }
    for (uint i = lane; i < n8; i += 32u) {
        float4 x0 = float4(a4[2u * i]) * float4(g4[2u * i]);
        float4 x1 = float4(a4[2u * i + 1u]) * float4(g4[2u * i + 1u]);
        for (uint t = 0u; t < AD_R4; t++) {
            uint r = min(r0 + t, p.rows - 1u);
            acc[t] = dot8(w[(ulong)r * n8 + i], x0, x1, acc[t]);
        }
    }
    for (uint t = 0u; t < AD_R4; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < p.rows) { out[r0 + t] = v; }
    }
}

// Lever attn_q8 (class B, night of 2026-12-11): the rows of launch 1 and of
// stage_out in int8 g64, the codes and pairs of `inkling::attn_q8::pack` (the
// CUDA lever's packer): per group of 64 weights along the input one f16 scale
// (low half) and one f16 bias (high half), w = fma(s, q, b), q in [0, 256).
// Sixteen codes (one uint4) against sixteen activations of one group.
static inline float dot16q8(uint4 w, float s, float b, float4 x0, float4 x1, float4 x2, float4 x3, float acc) {
    float4 a = fma(float4(s), float4(as_type<uchar4>(w.x)), float4(b));
    float4 c = fma(float4(s), float4(as_type<uchar4>(w.y)), float4(b));
    float4 d = fma(float4(s), float4(as_type<uchar4>(w.z)), float4(b));
    float4 e = fma(float4(s), float4(as_type<uchar4>(w.w)), float4(b));
    acc = fma(a.x, x0.x, acc); acc = fma(a.y, x0.y, acc); acc = fma(a.z, x0.z, acc); acc = fma(a.w, x0.w, acc);
    acc = fma(c.x, x1.x, acc); acc = fma(c.y, x1.y, acc); acc = fma(c.z, x1.z, acc); acc = fma(c.w, x1.w, acc);
    acc = fma(d.x, x2.x, acc); acc = fma(d.y, x2.y, acc); acc = fma(d.z, x2.z, acc); acc = fma(d.w, x2.w, acc);
    acc = fma(e.x, x3.x, acc); acc = fma(e.y, x3.y, acc); acc = fma(e.z, x3.z, acc); acc = fma(e.w, x3.w, acc);
    return acc;
}

static inline float2 q8_pair(uint p) {
    return float2(float(as_type<half>(ushort(p & 0xffffu))), float(as_type<half>(ushort(p >> 16))));
}

// Q8_R rows a simdgroup: the activation chunk is loaded once for them all,
// and each lane keeps Q8_R weight loads in flight. Each row's sum keeps the
// one-row order (lane chunks, then simd_sum).
#define Q8_R 2u

kernel void ad_products_q8(
    device const float *xq [[buffer(0)]],
    device const float *xk [[buffer(1)]],
    device const float *xv [[buffer(2)]],
    device const uint4 *w [[buffer(3)]],
    device const uint *pairs [[buffer(4)]],
    device float *out [[buffer(5)]],
    constant ProdArgs &a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * Q8_R;
    if (r0 >= a.rows) { return; }
    const uint n16 = a.h / 16u;
    const uint ng = a.h / 64u;
    device const packed_float4 *x4[Q8_R];
    uint rr[Q8_R];
    float acc[Q8_R];
    for (uint t = 0u; t < Q8_R; t++) {
        uint r = min(r0 + t, a.rows - 1u);
        rr[t] = r;
        device const float *x = r < a.q_rows ? xq : (r < a.q_rows + a.k_rows ? xk : xv);
        x4[t] = (device const packed_float4 *)x;
        acc[t] = 0.0f;
    }
    const bool one_x = x4[0] == x4[Q8_R - 1u];
    for (uint i = lane; i < n16; i += 32u) {
        float4 y0 = float4(x4[0][4u * i]), y1 = float4(x4[0][4u * i + 1u]);
        float4 y2 = float4(x4[0][4u * i + 2u]), y3 = float4(x4[0][4u * i + 3u]);
        for (uint t = 0u; t < Q8_R; t++) {
            if (!one_x && t > 0u) {
                y0 = float4(x4[t][4u * i]); y1 = float4(x4[t][4u * i + 1u]);
                y2 = float4(x4[t][4u * i + 2u]); y3 = float4(x4[t][4u * i + 3u]);
            }
            float2 sb = q8_pair(pairs[(ulong)rr[t] * ng + (i >> 2)]);
            acc[t] = dot16q8(w[(ulong)rr[t] * n16 + i], sb.x, sb.y, y0, y1, y2, y3, acc[t]);
        }
    }
    for (uint t = 0u; t < Q8_R; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < a.rows) { out[r0 + t] = v; }
    }
}

kernel void ad_out_q8(
    device const float *av [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device const uint *pairs [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant OutArgs &p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r0 = (tg * NSG + sg) * Q8_R;
    if (r0 >= p.rows) { return; }
    device const packed_float4 *a4 = (device const packed_float4 *)av;
    device const packed_float4 *g4 = (device const packed_float4 *)gate;
    const uint n16 = p.din / 16u;
    const uint ng = p.din / 64u;
    float acc[Q8_R];
    for (uint t = 0u; t < Q8_R; t++) { acc[t] = 0.0f; }
    for (uint i = lane; i < n16; i += 32u) {
        float4 x0 = float4(a4[4u * i]) * float4(g4[4u * i]);
        float4 x1 = float4(a4[4u * i + 1u]) * float4(g4[4u * i + 1u]);
        float4 x2 = float4(a4[4u * i + 2u]) * float4(g4[4u * i + 2u]);
        float4 x3 = float4(a4[4u * i + 3u]) * float4(g4[4u * i + 3u]);
        for (uint t = 0u; t < Q8_R; t++) {
            uint r = min(r0 + t, p.rows - 1u);
            float2 sb = q8_pair(pairs[(ulong)r * ng + (i >> 2)]);
            acc[t] = dot16q8(w[(ulong)r * n16 + i], sb.x, sb.y, x0, x1, x2, x3, acc[t]);
        }
    }
    for (uint t = 0u; t < Q8_R; t++) {
        float v = simd_sum(acc[t]);
        if (lane == 0u && r0 + t < p.rows) { out[r0 + t] = v; }
    }
}

// A ring in logical order, oldest row first: what SlotCache holds.
kernel void ad_ring_state(
    device const float *ring [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint4 &a [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    const uint c = a.x;
    const uint k1 = a.y - 1u;
    const uint pos = a.z;
    if (i >= k1 * c) { return; }
    out[i] = ring[((pos + i / c) % k1) * c + i % c];
}

// BF16 elements [off, off + n) of an owned buffer widened to f32: exact.
kernel void ad_widen(
    device const ushort *src [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant uint2 &a [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= a.y) { return; }
    out[i] = as_type<float>(uint(src[a.x + i]) << 16);
}
// ---- Several rows, each bit for bit the one-row kernels above (additive). ----

struct ProdRowsArgs { uint h; uint rows; uint q_rows; uint k_rows; uint nrows; uint tiles; };

// ad_products for nrows rows: x* are [nrows, h]; out [nrows, rows]. Threadgroup tg is
// row tg / tiles, weight rows (tg % tiles) * NSG + sg, the same sums as ad_products.
kernel void ad_products_rows(
    device const float *xq [[buffer(0)]],
    device const float *xk [[buffer(1)]],
    device const float *xv [[buffer(2)]],
    device const uint4 *w [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ProdRowsArgs &a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint j = tg / a.tiles;
    const uint r = (tg % a.tiles) * NSG + sg;
    if (j >= a.nrows || r >= a.rows) { return; }
    device const float *x = r < a.q_rows ? xq : (r < a.q_rows + a.k_rows ? xk : xv);
    device const packed_float4 *x4 = (device const packed_float4 *)(x + (ulong)j * a.h);
    const uint n8 = a.h / 8u;
    device const uint4 *wr = w + (ulong)r * n8;
    float acc = 0.0f;
    for (uint i = lane; i < n8; i += 32u) {
        acc = dot8(wr[i], float4(x4[2u * i]), float4(x4[2u * i + 1u]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) { out[(ulong)j * a.rows + r] = acc; }
}

struct FinRowsArgs { FinArgs b; uint nrows; uint p_stride; uint o_stride; float taus[8]; };

// History entry L of a row of a call, counted over the ring's k1 entries (oldest first, from pos0) then the
// call's own inputs (row r at P0 + r * ps + off): what the ring holds when that row runs in the one-row step.
static float hist_rows(device const float *ring, device const float *P0, uint ps, uint off, uint ch, uint C,
                       uint k1, uint pos0, uint L) {
    return L < k1 ? ring[((pos0 + L) % k1) * C + ch] : P0[(ulong)(L - k1) * ps + off + ch];
}

// conv_static for row `row` of a call, the ring left as it is: the same products in the same order.
static float conv_static_rows(device const float *ring, device const ushort *wt, uint wo, device const float *P0,
                              uint ps, uint off, float x, uint c, uint C, uint k, uint pos0, uint row, float scale) {
    const uint k1 = k - 1u;
    float acc = 0.0f;
    for (uint t = 0; t < k1; t++) {
        float v = hist_rows(ring, P0, ps, off, c, C, k1, pos0, row + t);
        float p = v * bfv(wt, wo + c * k + t);
        acc = acc + p;
    }
    float p = x * bfv(wt, wo + c * k + k1);
    acc = acc + p;
    float o = acc + x;
    return o * scale;
}

// conv_dyn for row `row` of a call, the ring left as it is.
static float conv_dyn_rows(device const float *ring, device const ushort *wt, uint so, device const float *dw,
                           device const float *P0, uint ps, uint off, float x, uint c, uint C, uint k, uint pos0,
                           uint row, float scale) {
    const uint k1 = k - 1u;
    float acc = 0.0f;
    for (uint lag = 0; lag < k; lag++) {
        float src = lag == 0u ? x : hist_rows(ring, P0, ps, off, c, C, k1, pos0, row + k1 - lag);
        float wv = dw[lag] + bfv(wt, so + lag * C + c);
        float p = src * wv;
        acc = acc + p;
    }
    float o = acc + x;
    return o * scale;
}

// ad_finish for nrows rows in order, each as ad_finish with its own products,
// output block, tau and ring positions; a channel's ring entries are read and
// written by the same thread from row to row.
kernel void ad_finish_rows(
    device const float *P0 [[buffer(0)]],
    device const ushort *small [[buffer(1)]],
    device float *ring_k [[buffer(2)]],
    device float *ring_v [[buffer(3)]],
    device float *out0 [[buffer(4)]],
    constant FinRowsArgs &ra [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float X[MAX_HD];
    threadgroup float SQ[MAX_HD];
    threadgroup float R[MAX_DREL];
    threadgroup float RS[MAX_DREL];
    threadgroup float FAC[2];
    constant FinArgs &a = ra.b;
    const uint hd = a.hd;
    const uint k1 = a.taps - 1u;
    for (uint row = 0; row < ra.nrows; row++) {
        device const float *P = P0 + (ulong)row * ra.p_stride;
        device float *out = out0 + (ulong)row * ra.o_stride;
        const float tau = ra.taus[row];
        if (g < a.nh) {
            const uint h = g;
            for (uint c = tid; c < hd; c += FIN_TG) {
                float v = P[h * hd + c] * bfv(small, h * hd + c);
                X[c] = v;
                SQ[c] = v * v;
            }
            for (uint j = tid; j < a.dr; j += FIN_TG) {
                float v = P[a.off_r + h * a.dr + j] * bfv(small, a.so_rs + h * a.dr + j);
                R[j] = v;
                RS[j] = v * v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                FAC[0] = clip_factor(SQ, hd, a.qk_thr, a.clip_eps);
                FAC[1] = clip_factor(RS, a.dr, a.rel_thr, a.clip_eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = tid; c < hd; c += FIN_TG) {
                float q = X[c] * FAC[0];
                if (a.has_tau != 0u) { q = q * tau; }
                out[h * hd + c] = q;
            }
            for (uint j = tid; j < a.dr; j += FIN_TG) {
                float r = R[j] * FAC[1];
                if (a.has_tau != 0u) { r = r * tau; }
                R[j] = r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < a.ext; e += FIN_TG) {
                float acc = 0.0f;
                for (uint j = 0; j < a.dr; j++) {
                    float p = R[j] * bfv(small, a.so_rp + j * a.ext + e);
                    acc = acc + p;
                }
                out[a.oo_rel + h * a.ext + e] = acc;
            }
            if (tid == 0u) { out[a.oo_s + h] = P[a.off_s + h]; }
            for (uint c = tid; c < hd; c += FIN_TG) {
                float v = P[a.off_g + h * hd + c];
                float z = precise::exp(-v);
                z = z + 1.0f;
                out[a.oo_g + h * hd + c] = precise::divide(1.0f, z);
            }
        } else {
            const bool is_k = g < a.nh + a.nkv;
            const uint hh = is_k ? g - a.nh : g - a.nh - a.nkv;
            const uint C = a.nkv * hd;
            device const float *ring = is_k ? ring_k : ring_v;
            const uint pos0 = is_k ? a.pos_k : a.pos_v;
            const uint off = is_k ? a.off_k : a.off_v;
            const uint offp = is_k ? a.off_pk : a.off_pv;
            const uint so = is_k ? a.so_kc : a.so_vc;
            for (uint c = tid; c < hd; c += FIN_TG) {
                const uint ch = hh * hd + c;
                float x = P[off + ch];
                float y = a.dyn != 0u
                    ? conv_dyn_rows(ring, small, so, P + offp + hh * a.taps, P0, ra.p_stride, off, x, ch, C, a.taps,
                                    pos0, row, a.conv_scale)
                    : conv_static_rows(ring, small, so, P0, ra.p_stride, off, x, ch, C, a.taps, pos0, row,
                                       a.conv_scale);
                X[c] = y;
                SQ[c] = y * y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                if (is_k) {
                    FAC[0] = clip_factor(SQ, hd, a.qk_thr, a.clip_eps);
                } else {
                    float s = cpu_sum(SQ, hd);
                    float ms = s * a.inv_hd;
                    ms = ms + 0.0f;
                    ms = ms * 1.0f;
                    ms = ms + a.eps;
                    FAC[0] = precise::divide(1.0f, precise::sqrt(ms));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint oo = is_k ? a.oo_k : a.oo_v;
            for (uint c = tid; c < hd; c += FIN_TG) { out[oo + hh * hd + c] = X[c] * FAC[0]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

struct OutRowsArgs { uint din; uint rows; uint nrows; uint tiles; uint g_off; uint g_stride; };

// ad_out for nrows rows: av [nrows, din]; the gate of row j at fin[j * g_stride + g_off].
kernel void ad_out_rows(
    device const float *av [[buffer(0)]],
    device const float *fin [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant OutRowsArgs &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint j = tg / p.tiles;
    const uint r = (tg % p.tiles) * NSG + sg;
    if (j >= p.nrows || r >= p.rows) { return; }
    device const packed_float4 *a4 = (device const packed_float4 *)(av + (ulong)j * p.din);
    device const packed_float4 *g4 = (device const packed_float4 *)(fin + (ulong)j * p.g_stride + p.g_off);
    const uint n8 = p.din / 8u;
    device const uint4 *wr = w + (ulong)r * n8;
    float acc = 0.0f;
    for (uint i = lane; i < n8; i += 32u) {
        float4 x0 = float4(a4[2u * i]) * float4(g4[2u * i]);
        float4 x1 = float4(a4[2u * i + 1u]) * float4(g4[2u * i + 1u]);
        acc = dot8(wr[i], x0, x1, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) { out[(ulong)j * p.rows + r] = acc; }
}

// ad_products_rows with each weight row read once for every row of the call: SIMD-group sg of threadgroup
// tg is weight row tg * NSG + sg, and keeps one sum a call row (at most 8), each the same chain as ad_products.
kernel void ad_products_wide(
    device const float *xq [[buffer(0)]],
    device const float *xk [[buffer(1)]],
    device const float *xv [[buffer(2)]],
    device const uint4 *w [[buffer(3)]],
    device float *out [[buffer(4)]],
    constant ProdRowsArgs &a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r = tg * NSG + sg;
    if (r >= a.rows) { return; }
    device const float *x = r < a.q_rows ? xq : (r < a.q_rows + a.k_rows ? xk : xv);
    const uint n8 = a.h / 8u;
    device const uint4 *wr = w + (ulong)r * n8;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = lane; i < n8; i += 32u) {
        const uint4 wv = wr[i];
        for (uint j = 0u; j < 8u; j++) {
            if (j < a.nrows) {
                device const packed_float4 *x4 = (device const packed_float4 *)(x + (ulong)j * a.h);
                acc[j] = dot8(wv, float4(x4[2u * i]), float4(x4[2u * i + 1u]), acc[j]);
            }
        }
    }
    for (uint j = 0u; j < 8u; j++) {
        if (j < a.nrows) {
            const float s = simd_sum(acc[j]);
            if (lane == 0u) { out[(ulong)j * a.rows + r] = s; }
        }
    }
}

// ad_out_rows with each weight row read once for every row of the call (see ad_products_wide).
kernel void ad_out_wide(
    device const float *av [[buffer(0)]],
    device const float *fin [[buffer(1)]],
    device const uint4 *w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant OutRowsArgs &p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint r = tg * NSG + sg;
    if (r >= p.rows) { return; }
    const uint n8 = p.din / 8u;
    device const uint4 *wr = w + (ulong)r * n8;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint i = lane; i < n8; i += 32u) {
        const uint4 wv = wr[i];
        for (uint j = 0u; j < 8u; j++) {
            if (j < p.nrows) {
                device const packed_float4 *a4 = (device const packed_float4 *)(av + (ulong)j * p.din);
                device const packed_float4 *g4 = (device const packed_float4 *)(fin + (ulong)j * p.g_stride + p.g_off);
                float4 x0 = float4(a4[2u * i]) * float4(g4[2u * i]);
                float4 x1 = float4(a4[2u * i + 1u]) * float4(g4[2u * i + 1u]);
                acc[j] = dot8(wv, x0, x1, acc[j]);
            }
        }
    }
    for (uint j = 0u; j < 8u; j++) {
        if (j < p.nrows) {
            const float s = simd_sum(acc[j]);
            if (lane == 0u) { out[(ulong)j * p.rows + r] = s; }
        }
    }
}

// LLVQ_NIGHT_ATTN_Q8=only (measurement): ad_widen from the int8 g64 form, w = fma(s, q, b) as the int8 kernels
// form it. Rows are row-major with a multiple of 64 columns, so element k's pair is pairs[k / 64].
kernel void ad_widen_q8(
    device const uchar *codes [[buffer(0)]],
    device const uint *pairs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint2 &a [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= a.y) { return; }
    const uint k = a.x + i;
    float2 sb = q8_pair(pairs[k / 64u]);
    out[i] = fma(sb.x, float(codes[k]), sb.y);
}
"#;

/// A constant struct of the MSL as its 4-byte words, in field order.
#[derive(Default, Clone)]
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

/// The f32 the reference's `Inkling2LoopLogScale` gives position `pos`:
/// the expression of `layers::log_scale`, term for term.
pub fn tau(cfg: &InklingConfig, pos: usize) -> f32 {
    tau_of(cfg.log_scaling_alpha, cfg.log_scaling_n_floor, pos)
}

fn tau_of(alpha: f64, n_floor: f64, pos: usize) -> f32 {
    let r = ((pos + 1) as f32 / n_floor as f32).max(1.0);
    1.0 + alpha as f32 * r.ln()
}

/// The BF16 bits of `t`, row-major. A BF16 tensor gives its bits; an f32
/// tensor must hold BF16 values exactly (what the loader's widening gives),
/// or it is refused, since a narrowing that rounds would change the weights.
pub fn bf16_bits(name: &str, t: &Tensor) -> Result<Vec<u16>> {
    let t = t.to_device(&Device::Cpu)?.flatten_all()?;
    match t.dtype() {
        DType::BF16 => Ok(t.to_vec1::<half::bf16>()?.into_iter().map(|v| v.to_bits()).collect()),
        DType::F32 => {
            let v = t.to_vec1::<f32>()?;
            let mut out = Vec::with_capacity(v.len());
            for (i, x) in v.into_iter().enumerate() {
                let b = half::bf16::from_f32(x);
                if b.to_f32().to_bits() != x.to_bits() {
                    candle_core::bail!("{name}: element {i} = {x:e} is not a BF16 value");
                }
                out.push(b.to_bits());
            }
            Ok(out)
        }
        d => candle_core::bail!("{name}: {d:?}, want BF16 or f32 holding BF16 values"),
    }
}

/// The weights of one attention block as the kernels read them: BF16, in
/// owned device buffers.
pub struct AttnDenseWeights {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub extent: usize,
    pub taps: usize,
    pub hidden: usize,
    pub sliding: bool,
    pub dynamic: bool,
    qk_thr: f32,
    rel_thr: f32,
    eps: f32,
    log_alpha: f64,
    log_floor: f64,
    /// Every row read from an attention input, in launch-1 order. `None`
    /// once the int8 form replaced it (`Q8Mode::On`).
    rows: Option<Buf>,
    /// `wo` `[hidden, heads * head_dim]`; `None` as `rows`.
    wo: Option<Buf>,
    /// The int8 g64 form, when `Inkling::set_attention_q8` built it.
    #[cfg(llvq_cuda)]
    q8: Option<Q8Bufs>,
    /// With both forms held, read the int8 one: the model's `Levers::attn_q8`, copied here by
    /// `Inkling::set_attention_q8_read` (audit S8; it was the process-wide `attn_q8::ON`).
    #[cfg(llvq_cuda)]
    read_q8: std::sync::atomic::AtomicBool,
    /// With the int8 form read, the four-rows-a-warp kernels (`kernels/ink_attn_quad.cu`): the model's
    /// `Levers::attn_quad`, copied here by `Inkling::set_attention_quad`. The same bits as today's int8 kernels.
    #[cfg(llvq_cuda)]
    read_quad: std::sync::atomic::AtomicBool,
    /// `q_scale | rel_scale | rel_proj | key conv | value conv`.
    small: Buf,
    lay: Offsets,
    /// Lever `attn_q8` (measurement, night of 2026-12-11): `rows` and `wo` in int8 g64 by `attn_q8::pack` (codes,
    /// pairs, codes, pairs), made at load only when `LLVQ_NIGHT_ATTN_Q8` is set. Metal only.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    q8: Option<[Buf; 4]>,
    /// `LLVQ_NIGHT_ATTN_Q8=only` (measurement of the int8 form served alone): `rows` and `wo` hold one element, the
    /// int8 form is read whatever the lever says, and the prefill widens from it. Metal only.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    q8_only: bool,
}

/// The SHA-256 over the decoded int8 values of every layer packed so far, in the CUDA lever's order (rows of
/// wq, wr, sink, gate, wk, wv, then wo, then the dynamic layers' weight_proj rows), and the layers it holds.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub static Q8_DIGEST: std::sync::Mutex<Option<(llvq_artifact::sha256::Sha256, usize)>> =
    std::sync::Mutex::new(None);
/// The tensors of one attention block, borrowed, for
/// [`AttnDenseWeights::from_parts`]: the fields of `AttnWeights` it reads.
pub struct DenseParts<'a> {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub sliding: bool,
    pub rel_extent: usize,
    pub wq: &'a Tensor,
    pub wr: &'a Tensor,
    pub sink: &'a Tensor,
    pub gate: &'a Tensor,
    pub wk: &'a Tensor,
    pub wv: &'a Tensor,
    pub wo: &'a Tensor,
    pub q_scale: &'a Tensor,
    pub rel_scale: &'a Tensor,
    pub rel_proj: &'a Tensor,
    pub k_conv: &'a KvConv,
    pub v_conv: &'a KvConv,
}

/// A convolution as BF16 bits: its weights in the kernel's layout, its
/// `weight_proj` rows when dynamic, its taps, and whether it is dynamic.
type ConvBits = (Vec<u16>, Option<Vec<u16>>, usize, bool);

#[derive(Clone, Copy, Debug)]
struct Offsets {
    q_rows: usize,
    k_rows: usize,
    rows: usize,
    off_r: usize,
    off_s: usize,
    off_g: usize,
    off_k: usize,
    off_pk: usize,
    off_v: usize,
    off_pv: usize,
    so_rs: usize,
    so_rp: usize,
    so_kc: usize,
    so_vc: usize,
    oo_k: usize,
    oo_v: usize,
    oo_rel: usize,
    oo_s: usize,
    oo_g: usize,
    out: usize,
}

#[cfg(llvq_cuda)]
impl AttnDenseWeights {
    /// Build this layer's int8 g64 form from its BF16 buffers (read back
    /// from the device), drop the BF16 ones unless `keep_bf16`, and feed
    /// `digest` the decoded values in the order of
    /// `Inkling::round_attention_q8` (`wq`, `wr`, sink, `gate`, `wk`, `wv`,
    /// `wo`, then the key and value `weight_proj` when dynamic), the order
    /// whose SHA-256 the Mac reading recorded.
    pub fn to_q8(&mut self, device: &Device, keep_bf16: bool, digest: &mut llvq_artifact::sha256::Sha256) -> anyhow::Result<Q8Stats> {
        use super::attn_q8::{decode_rows, le_bytes, pack};
        let Device::Cuda(dev) = device else { anyhow::bail!("the int8 attention runs on CUDA, the model is on {device:?}") };
        anyhow::ensure!(self.q8.is_none(), "this layer already holds its int8 form");
        let st = dev.cuda_stream();
        let back = |b: &Option<Buf>| -> anyhow::Result<Vec<u16>> {
            match b {
                Some(Buf::U16(s)) => st.clone_dtoh(s).map_err(|e| anyhow::anyhow!("attn q8: read back: {e}")),
                _ => anyhow::bail!("attn q8: the BF16 buffers are gone"),
            }
        };
        let (h, din, c) = (self.hidden, self.heads * self.head_dim, self.kv_heads * self.head_dim);
        anyhow::ensure!(din <= Q8_MAX_DIN, "attn q8: wo input {din} wider than {Q8_MAX_DIN}");
        let l = self.lay;
        let rows = pack("attention rows", &back(&self.rows)?, l.rows, h)?;
        let wo = pack("wo", &back(&self.wo)?, h, din)?;
        let mut parts: Vec<(&super::attn_q8::Q8Pack, usize, usize)> = vec![
            (&rows, 0, din),
            (&rows, l.off_r, self.heads * self.d_rel),
            (&rows, l.off_s, self.heads),
            (&rows, l.off_g, din),
            (&rows, l.off_k, c),
            (&rows, l.off_v, c),
            (&wo, 0, h),
        ];
        if self.dynamic {
            parts.push((&rows, l.off_pk, l.off_v - l.off_pk));
            parts.push((&rows, l.off_pv, l.rows - l.off_pv));
        }
        let mut s = Q8Stats { inexact: rows.inexact + wo.inexact, bytes: rows.bytes() + wo.bytes(), ..Default::default() };
        for (p, r0, n) in parts {
            digest.update(&le_bytes(&decode_rows(p, r0, n)));
            s.matrices += 1;
            s.weights += n * p.cols;
        }
        let up8 = |v: &[u8]| -> anyhow::Result<Buf> { Ok(Buf::U8(st.clone_htod(v).map_err(|e| anyhow::anyhow!("attn q8: upload: {e}"))?)) };
        let up32 = |v: &[u32]| -> anyhow::Result<Buf> { Ok(Buf::U32(st.clone_htod(v).map_err(|e| anyhow::anyhow!("attn q8: upload: {e}"))?)) };
        self.q8 = Some(Q8Bufs {
            rows_codes: up8(&rows.codes)?,
            rows_pairs: up32(&rows.pairs)?,
            wo_codes: up8(&wo.codes)?,
            wo_pairs: up32(&wo.pairs)?,
        });
        if !keep_bf16 {
            self.rows = None;
            self.wo = None;
        }
        Ok(s)
    }
}

impl AttnDenseWeights {
    /// The BF16 buffers of `w`, whose tensors are BF16 or f32 widened from
    /// BF16 (any other value is refused). `cfg` gives the thresholds and the
    /// norm epsilon.
    pub fn new(w: &AttnWeights, cfg: &InklingConfig, device: &Device) -> Result<Self> {
        let parts = DenseParts {
            heads: w.heads,
            kv_heads: w.kv_heads,
            head_dim: w.head_dim,
            sliding: w.sliding,
            rel_extent: w.rel_extent,
            wq: &w.wq,
            wr: &w.wr,
            sink: &w.sink,
            gate: &w.gate,
            wk: &w.wk,
            wv: &w.wv,
            wo: &w.wo,
            q_scale: &w.q_scale,
            rel_scale: &w.rel_scale,
            rel_proj: &w.rel_proj,
            k_conv: &w.k_conv,
            v_conv: &w.v_conv,
        };
        Self::from_parts(&parts, cfg, device)
    }

    /// [`Self::new`] from the tensors one by one, in BF16 or in f32 holding
    /// BF16 values, on any device: what the loader hands when no f32 copy of
    /// the matrices is to be kept.
    pub fn from_parts(w: &DenseParts, cfg: &InklingConfig, device: &Device) -> Result<Self> {
        let (nh, nkv, hd) = (w.heads, w.kv_heads, w.head_dim);
        let (hidden, din) = (w.wq.dim(1)?, nh * hd);
        let dr = w.rel_scale.dim(1)?;
        let ext = w.rel_extent;
        let c = nkv * hd;
        if hidden % 8 != 0 || din % 8 != 0 {
            candle_core::bail!("attn_dense: widths {hidden} and {din} must be multiples of 8");
        }
        if hd > MAX_HD || dr > MAX_DREL || dr == 0 {
            candle_core::bail!("attn_dense: head width {hd} (at most {MAX_HD}), relative width {dr} (1 to {MAX_DREL})");
        }
        let shape = |name: &str, t: &Tensor, want: &[usize]| -> Result<()> {
            if t.dims() != want {
                candle_core::bail!("attn_dense: {name} is {:?}, want {want:?}", t.dims());
            }
            Ok(())
        };
        shape("wq", w.wq, &[din, hidden])?;
        shape("wr", w.wr, &[nh * dr, hidden])?;
        shape("sink", w.sink, &[nh, hidden])?;
        shape("gate", w.gate, &[din, hidden])?;
        shape("wk", w.wk, &[c, hidden])?;
        shape("wv", w.wv, &[c, hidden])?;
        shape("wo", w.wo, &[hidden, din])?;
        shape("q_scale", w.q_scale, &[nh, hd])?;
        shape("rel_scale", w.rel_scale, &[nh, dr])?;
        shape("rel_proj", w.rel_proj, &[dr, ext])?;
        // (conv weights in the kernel's layout, weight_proj rows or none, taps)
        let conv = |name: &str, k: &KvConv| -> Result<ConvBits> {
            match k {
                KvConv::Static(cw) => {
                    let (cc, taps) = cw.dims2()?;
                    if cc != c {
                        candle_core::bail!("attn_dense: {name} conv over {cc} channels, want {c}");
                    }
                    Ok((bf16_bits(name, cw)?, None, taps, false))
                }
                KvConv::Dynamic { static_w, weight_proj } => {
                    let (taps, cc) = static_w.dims2()?;
                    if cc != c {
                        candle_core::bail!("attn_dense: {name} static_w over {cc} channels, want {c}");
                    }
                    shape("weight_proj", weight_proj, &[nkv * taps, hidden])?;
                    Ok((bf16_bits(name, static_w)?, Some(bf16_bits(name, weight_proj)?), taps, true))
                }
            }
        };
        let (kc, kp, taps, dynamic) = conv("k conv", w.k_conv)?;
        let (vc, vp, vtaps, vdyn) = conv("v conv", w.v_conv)?;
        if taps != vtaps || dynamic != vdyn || !(2..=MAX_TAPS).contains(&taps) {
            candle_core::bail!("attn_dense: key conv {taps} taps dynamic {dynamic}, value conv {vtaps} taps dynamic {vdyn}");
        }
        let np = if dynamic { nkv * taps } else { 0 };
        let q_rows = 2 * din + nh * dr + nh;
        let k_rows = c + np;
        let off_r = din;
        let off_s = off_r + nh * dr;
        let off_g = off_s + nh;
        let off_k = q_rows;
        let off_pk = off_k + c;
        let off_v = off_pk + np;
        let off_pv = off_v + c;
        let rows_n = off_pv + np;
        let mut rows: Vec<u16> = Vec::with_capacity(rows_n * hidden);
        for (name, t) in [("wq", w.wq), ("wr", w.wr), ("sink", w.sink), ("gate", w.gate), ("wk", w.wk)] {
            rows.extend(bf16_bits(name, t)?);
        }
        if let Some(p) = &kp {
            rows.extend_from_slice(p);
        }
        rows.extend(bf16_bits("wv", w.wv)?);
        if let Some(p) = &vp {
            rows.extend_from_slice(p);
        }
        debug_assert_eq!(rows.len(), rows_n * hidden);
        let so_rs = nh * hd;
        let so_rp = so_rs + nh * dr;
        let so_kc = so_rp + dr * ext;
        let so_vc = so_kc + c * taps;
        let mut small = bf16_bits("q_scale", w.q_scale)?;
        small.extend(bf16_bits("rel_scale", w.rel_scale)?);
        small.extend(bf16_bits("rel_proj", w.rel_proj)?);
        small.extend(kc);
        small.extend(vc);
        let oo_k = din;
        let oo_v = oo_k + c;
        let oo_rel = oo_v + c;
        let oo_s = oo_rel + nh * ext;
        let oo_g = oo_s + nh;
        let lay = Offsets {
            q_rows,
            k_rows,
            rows: rows_n,
            off_r,
            off_s,
            off_g,
            off_k,
            off_pk,
            off_v,
            off_pv,
            so_rs,
            so_rp,
            so_kc,
            so_vc,
            oo_k,
            oo_v,
            oo_rel,
            oo_s,
            oo_g,
            out: oo_g + din,
        };
        Ok(Self {
            heads: nh,
            kv_heads: nkv,
            head_dim: hd,
            d_rel: dr,
            extent: ext,
            taps,
            hidden,
            sliding: w.sliding,
            dynamic,
            qk_thr: cfg.qk_l2_clip_threshold as f32,
            rel_thr: cfg.rel_l2_clip_threshold as f32,
            eps: cfg.rms_norm_eps as f32,
            log_alpha: cfg.log_scaling_alpha,
            log_floor: cfg.log_scaling_n_floor,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            q8: if std::env::var_os("LLVQ_NIGHT_ATTN_Q8").is_some() {
                use super::attn_q8::{decode_rows, le_bytes, pack};
                let Device::Metal(dev) = device else {
                    candle_core::bail!("attn_dense wants a Metal device")
                };
                let e = |e: anyhow::Error| candle_core::Error::msg(format!("attn q8: {e}"));
                let rp = pack("attention rows", &rows, rows_n, hidden).map_err(e)?;
                let op = pack("wo", &bf16_bits("wo", w.wo)?, hidden, din).map_err(e)?;
                let mut parts = vec![
                    (&rp, 0, din),
                    (&rp, off_r, nh * dr),
                    (&rp, off_s, nh),
                    (&rp, off_g, din),
                    (&rp, off_k, c),
                    (&rp, off_v, c),
                    (&op, 0, hidden),
                ];
                if dynamic {
                    parts.push((&rp, off_pk, off_v - off_pk));
                    parts.push((&rp, off_pv, rows_n - off_pv));
                }
                let mut g = Q8_DIGEST.lock().expect("no panic holds this lock");
                let (h, n) = g.get_or_insert_with(|| (llvq_artifact::sha256::Sha256::new(), 0));
                for (p, r0, n) in parts {
                    h.update(&le_bytes(&decode_rows(p, r0, n)));
                }
                *n += 1;
                Some([
                    dev.new_buffer_with_data(&rp.codes)?,
                    dev.new_buffer_with_data(&rp.pairs)?,
                    dev.new_buffer_with_data(&op.codes)?,
                    dev.new_buffer_with_data(&op.pairs)?,
                ])
            } else {
                None
            },
            #[cfg(all(target_os = "macos", feature = "metal"))]
            q8_only: q8_only(),
            rows: Some(if q8_only() { up_u16(device, &[0u16])? } else { up_u16(device, &rows)? }),
            wo: Some(if q8_only() { up_u16(device, &[0u16])? } else { up_u16(device, &bf16_bits("wo", w.wo)?)? }),
            #[cfg(llvq_cuda)]
            q8: None,
            #[cfg(llvq_cuda)]
            read_q8: std::sync::atomic::AtomicBool::new(false),
            #[cfg(llvq_cuda)]
            read_quad: std::sync::atomic::AtomicBool::new(false),
            small: up_u16(device, &small)?,
            lay,
        })
    }

    /// Whether the kernels read this layer's int8 form: always when it is
    /// the only form, as the model's levers say when both are held
    /// ([`super::Levers::use_q8`], [`Self::set_read_q8`]), never on Metal.
    pub fn use_q8(&self) -> bool {
        #[cfg(llvq_cuda)]
        {
            super::Levers { attn_q8: self.read_q8.load(std::sync::atomic::Ordering::Relaxed), ..super::Levers::SERVED }.use_q8(self.rows.is_some(), self.q8.is_some())
        }
        #[cfg(not(llvq_cuda))]
        {
            false
        }
    }

    /// With both forms held, read the int8 one (`true`) or the BF16 one: the model's `Levers::attn_q8`.
    #[cfg(llvq_cuda)]
    pub fn set_read_q8(&self, on: bool) {
        self.read_q8.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether the one-row kernels read the int8 form four weight rows a warp (`ad_products_q8q`, `ad_out_q8q`):
    /// the int8 form read, and the model's `Levers::attn_quad` on.
    #[cfg(llvq_cuda)]
    pub fn use_quad(&self) -> bool {
        self.use_q8() && self.read_quad.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The model's `Levers::attn_quad`.
    #[cfg(llvq_cuda)]
    pub fn set_read_quad(&self, on: bool) {
        self.read_quad.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// What [`FusedAttn::widen`] reads: the rows' and `wo`'s int8 form when
    /// the kernels read it, else their BF16 buffers.
    fn widen_sources(&self) -> Result<(WidenSrc<'_>, WidenSrc<'_>)> {
        #[cfg(llvq_cuda)]
        if self.use_q8() {
            let q = self.q8.as_ref().expect("use_q8");
            return Ok((WidenSrc::Q8(&q.rows_codes, &q.rows_pairs), WidenSrc::Q8(&q.wo_codes, &q.wo_pairs)));
        }
        Ok((WidenSrc::Bf16(self.bf16_rows()?), WidenSrc::Bf16(self.bf16_wo()?)))
    }

    /// The BF16 rows, `ad_products`' buffer.
    fn bf16_rows(&self) -> Result<&Buf> {
        self.rows.as_ref().ok_or_else(|| candle_core::Error::msg("attn_dense: the BF16 rows were dropped for the int8 form"))
    }

    /// The BF16 `wo`.
    fn bf16_wo(&self) -> Result<&Buf> {
        self.wo.as_ref().ok_or_else(|| candle_core::Error::msg("attn_dense: the BF16 wo was dropped for the int8 form"))
    }

    /// Weight bytes one visit reads: every BF16 element once, or the int8
    /// codes and pairs of the rows and `wo` when the kernels read those.
    pub fn bytes_read(&self) -> usize {
        let l = &self.lay;
        let small = 2 * (l.so_vc + self.kv_heads * self.head_dim * self.taps);
        if let Some((p, o)) = self.q8_bytes() {
            return p + o + small;
        }
        2 * (l.rows * self.hidden + self.hidden * self.heads * self.head_dim) + small
    }

    /// Device bytes of the int8 form the kernels read, `(ad_products_q8,
    /// ad_out_q8)`, when they read it.
    pub fn q8_bytes(&self) -> Option<(usize, usize)> {
        #[cfg(llvq_cuda)]
        if self.use_q8() {
            let q = self.q8.as_ref().expect("use_q8");
            return Some((q.rows_codes.bytes() + q.rows_pairs.bytes(), q.wo_codes.bytes() + q.wo_pairs.bytes()));
        }
        None
    }

    /// Device bytes of the attention matrices this layer holds:
    /// `(BF16 rows and wo, int8 codes and pairs)`.
    pub fn held_bytes(&self) -> (usize, usize) {
        #[allow(unused_mut)]
        let mut q8 = 0;
        #[cfg(llvq_cuda)]
        if let Some(q) = &self.q8 {
            q8 = q.rows_codes.bytes() + q.rows_pairs.bytes() + q.wo_codes.bytes() + q.wo_pairs.bytes();
        }
        let bf = if self.rows.is_some() { self.matrix_bytes() } else { 0 };
        (bf, q8)
    }

    /// Bytes of the seven attention matrices in these buffers (`wq`, `wr`,
    /// `sink`, `gate`, `wk`, `wv`, `wo`), BF16: half their f32 size.
    pub fn matrix_bytes(&self) -> usize {
        let (din, c, h) = (self.heads * self.head_dim, self.kv_heads * self.head_dim, self.hidden);
        2 * ((2 * din + self.heads * self.d_rel + self.heads + 2 * c) * h + h * din)
    }

    /// The convolution width of the key and value rings, `kv_heads * head_dim`.
    pub fn conv_channels(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// A key or value convolution state: `taps - 1` rows of `channels` on the
/// device, read and rewritten in place by `ad_finish`, oldest row replaced.
pub struct KvRing {
    buf: Buf,
    taps: usize,
    c: usize,
    /// The physical row of the oldest input.
    pos: usize,
}

impl KvRing {
    /// A ring from a state `[taps - 1, c]` oldest row first (what `SlotCache`
    /// holds after a prompt), or zeros (an empty slot).
    pub fn new(device: &Device, taps: usize, c: usize, state: Option<&Tensor>) -> Result<Self> {
        if taps < 2 {
            candle_core::bail!("KvRing: kernel size {taps} has no state");
        }
        let host = match state {
            Some(s) => {
                if s.dims() != [taps - 1, c] {
                    candle_core::bail!("KvRing: state {:?} for [{}, {c}]", s.dims(), taps - 1);
                }
                s.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?
            }
            None => vec![0f32; (taps - 1) * c],
        };
        Ok(Self { buf: up_f32(device, &host)?, taps, c, pos: 0 })
    }

    /// Push the first `keep` rows of a call's inputs (row `r` at `r * stride + off` of `x`, `C` channels) into
    /// the ring, oldest first: the ring then holds what `keep` one-row steps leave.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub fn commit(&mut self, glue: &super::glue::Glue, x: &Tensor, stride: usize, off: usize, keep: usize) -> Result<()> {
        glue.ring_commit(&self.buf, &mut self.pos, self.taps, self.c, x, stride, off, keep)
    }

    /// The state `[taps - 1, c]`, oldest row first, as a new tensor on the
    /// device of `like`.
    pub fn state(&self, k: &AttnDense, like: &Tensor) -> Result<Tensor> {
        let args = Words::default().u(self.c).u(self.taps).u(self.pos).u(0);
        let n = (self.taps - 1) * self.c;
        let op = Launch {
            name: "attn-dense-ring-state",
            pipe: &k.ring_state,
            args: vec![Arg::Owned(&self.buf, false), Arg::Out, Arg::Bytes(args)],
            out_elems: n,
            out_shape: Shape::from((self.taps - 1, self.c)),
            grid: (n.div_ceil(256), 256),
        };
        like.apply_op1_no_bwd(&op)
    }
}

/// The key and value convolution states of one visit.
pub struct KvRings {
    pub k: KvRing,
    pub v: KvRing,
}

impl KvRings {
    /// Both rings for `w`, from the states a prompt left (`[taps - 1, kv_heads * head_dim]`
    /// each, oldest row first) or zeros.
    pub fn new(device: &Device, w: &AttnDenseWeights, k: Option<&Tensor>, v: Option<&Tensor>) -> Result<Self> {
        let c = w.conv_channels();
        Ok(Self { k: KvRing::new(device, w.taps, c, k)?, v: KvRing::new(device, w.taps, c, v)? })
    }
}

/// The attention of one layer through the kernels: the compiled library and
/// the layer's BF16 buffers, the only copy of its seven matrices on the
/// device once the loader hands them here.
pub struct FusedAttn {
    pub kernels: Arc<AttnDense>,
    pub w: AttnDenseWeights,
    /// The score kernel of `super::attn_scores`, when the loader chose it
    /// (`AttnKind::FusedScores`): a one-row visit then reads the keys and
    /// the values where the cache holds them, in one launch.
    pub row: Option<Arc<RowKernel>>,
    dev: Device,
    /// The widened matrices kept between several-row calls while
    /// [`set_keep_wide`] is on: a measurement arm, never served.
    kept: std::sync::Mutex<Option<Arc<AttnMats>>>,
}

/// Whether a several-row call keeps the widened f32 matrices for the next
/// call ([`FusedAttn::widen_for_call`]). Off by default and in every served
/// path: on, the process holds an f32 copy of every attention matrix.
static KEEP_WIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Keep the widened matrices between several-row calls (`true`), or widen
/// them for each call and drop them after it (`false`, the default). The
/// same f32 values either way.
pub fn set_keep_wide(on: bool) {
    KEEP_WIDE.store(on, std::sync::atomic::Ordering::Relaxed);
}

impl FusedAttn {
    pub fn new(kernels: Arc<AttnDense>, w: AttnDenseWeights, dev: &Device) -> Self {
        Self { kernels, w, row: None, dev: dev.clone(), kept: std::sync::Mutex::new(None) }
    }

    /// `x @ m.T` for one of the seven matrices, read in BF16 where the
    /// kernels hold it (`super::attn_wgemm`): the bits of the widened
    /// product. `None` when `x` is not laid out as that product reads it.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub fn product_in_place(&self, mat: AttnMat, x: &Tensor) -> Result<Option<Tensor>> {
        let g = self
            .kernels
            .wgemm
            .get_or_init(|| super::attn_wgemm::WGemm::new(&self.dev).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| candle_core::Error::msg(e.clone()))?;
        let w = &self.w;
        let l = &w.lay;
        let (din, c) = (w.heads * w.head_dim, w.kv_heads * w.head_dim);
        let (buf, first, rows) = match mat {
            AttnMat::Q => (w.bf16_rows()?, 0, din),
            AttnMat::R => (w.bf16_rows()?, l.off_r, w.heads * w.d_rel),
            AttnMat::Sink => (w.bf16_rows()?, l.off_s, w.heads),
            AttnMat::Gate => (w.bf16_rows()?, l.off_g, din),
            AttnMat::K => (w.bf16_rows()?, l.off_k, c),
            AttnMat::V => (w.bf16_rows()?, l.off_v, c),
            AttnMat::O => (w.bf16_wo()?, 0, w.hidden),
        };
        let k = if mat == AttnMat::O { din } else { w.hidden };
        if x.dim(x.rank().saturating_sub(1))? != k {
            candle_core::bail!("product_in_place: {mat:?} reads {k} columns, the input has {:?}", x.dims());
        }
        g.linear(x, buf, first, rows)
    }

    /// The seven f32 matrices for one several-row call: widened now, or the
    /// copy kept by an earlier call while [`set_keep_wide`] is on. Turning
    /// the switch off drops the kept copy at the next call.
    pub fn widen_for_call(&self) -> Result<Arc<AttnMats>> {
        let mut kept = self.kept.lock().expect("no panic holds this lock");
        if !KEEP_WIDE.load(std::sync::atomic::Ordering::Relaxed) {
            *kept = None;
            return Ok(Arc::new(self.widen()?));
        }
        if let Some(m) = kept.as_ref() {
            return Ok(m.clone());
        }
        let m = Arc::new(self.widen()?);
        *kept = Some(m.clone());
        Ok(m)
    }

    /// The seven matrices widened to f32 for one several-row call (each
    /// BF16 value widens exactly, so the call reads the values the f32 copies
    /// held). Dropped by the caller after the call.
    pub fn widen(&self) -> Result<AttnMats> {
        let like = Tensor::zeros(1, DType::F32, &self.dev)?;
        let w = &self.w;
        let l = &w.lay;
        let (h, din, c) = (w.hidden, w.heads * w.head_dim, w.kv_heads * w.head_dim);
        let one = |src: &WidenSrc, first_row: usize, rows: usize, cols: usize| -> Result<Tensor> {
            let n = rows * cols;
            let op = match src {
                WidenSrc::Bf16(buf) => Launch {
                    name: "attn-dense-widen",
                    pipe: &self.kernels.widen,
                    args: vec![Arg::Owned(buf, false), Arg::Out, Arg::Bytes(Words::default().u(first_row * cols).u(n))],
                    out_elems: n,
                    out_shape: Shape::from((rows, cols)),
                    grid: (n.div_ceil(256), 256),
                },
                #[cfg(llvq_cuda)]
                WidenSrc::Q8(codes, pairs) => Launch {
                    name: "attn-dense-widen-q8",
                    pipe: &self.kernels.q8(&self.dev)?.widen,
                    args: vec![
                        Arg::Owned(codes, false),
                        Arg::Owned(pairs, false),
                        Arg::Out,
                        Arg::Bytes(Words::default().u(first_row * cols).u(n).u(cols)),
                    ],
                    out_elems: n,
                    out_shape: Shape::from((rows, cols)),
                    grid: (n.div_ceil(256), 256),
                },
            };
            like.apply_op1_no_bwd(&op)
        };
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if let (true, Some(b)) = (w.q8_only, w.q8.as_ref()) {
            let q = |m: usize, first_row: usize, rows: usize, cols: usize| -> Result<Tensor> {
                let n = rows * cols;
                let op = Launch {
                    name: "attn-dense-widen-q8",
                    pipe: &self.kernels.widen_q8,
                    args: vec![
                        Arg::Owned(&b[2 * m], false),
                        Arg::Owned(&b[2 * m + 1], false),
                        Arg::Out,
                        Arg::Bytes(Words::default().u(first_row * cols).u(n)),
                    ],
                    out_elems: n,
                    out_shape: Shape::from((rows, cols)),
                    grid: (n.div_ceil(256), 256),
                };
                like.apply_op1_no_bwd(&op)
            };
            return Ok(AttnMats {
                wq: q(0, 0, din, h)?,
                wr: q(0, l.off_r, w.heads * w.d_rel, h)?,
                sink: q(0, l.off_s, w.heads, h)?,
                gate: q(0, l.off_g, din, h)?,
                wk: q(0, l.off_k, c, h)?,
                wv: q(0, l.off_v, c, h)?,
                wo: q(1, 0, h, din)?,
            });
        }
        let (rs, os) = w.widen_sources()?;
        Ok(AttnMats {
            wq: one(&rs, 0, din, h)?,
            wr: one(&rs, l.off_r, w.heads * w.d_rel, h)?,
            sink: one(&rs, l.off_s, w.heads, h)?,
            gate: one(&rs, l.off_g, din, h)?,
            wk: one(&rs, l.off_k, c, h)?,
            wv: one(&rs, l.off_v, c, h)?,
            wo: one(&os, 0, h, din)?,
        })
    }
}

/// One source of [`FusedAttn::widen`].
enum WidenSrc<'a> {
    Bf16(&'a Buf),
    /// int8 codes and pairs.
    #[cfg(llvq_cuda)]
    Q8(&'a Buf, &'a Buf),
}

/// One of the seven attention matrices, as [`FusedAttn::product_in_place`] names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnMat {
    Q,
    R,
    Sink,
    Gate,
    K,
    V,
    O,
}

/// The key and value convolution states of one cache slot while the kernels
/// step it: its rings and what reads them back.
pub struct AttnSlot {
    kernels: Arc<AttnDense>,
    pub rings: KvRings,
    dev: Device,
}

impl std::fmt::Debug for AttnSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AttnSlot {{ taps: {}, channels: {} }}", self.rings.k.taps, self.rings.k.c)
    }
}

impl AttnSlot {
    /// Rings for `a` from the states `[taps - 1, kv_heads * head_dim]` the
    /// slot holds (oldest row first), or zeros.
    pub fn new(a: &FusedAttn, k: Option<&Tensor>, v: Option<&Tensor>) -> Result<Self> {
        Ok(Self { kernels: a.kernels.clone(), rings: KvRings::new(&a.dev, &a.w, k, v)?, dev: a.dev.clone() })
    }

    /// The key and value states `[taps - 1, C]`, oldest row first, as new tensors.
    pub fn states(&self) -> Result<(Tensor, Tensor)> {
        let like = Tensor::zeros(1, DType::F32, &self.dev)?;
        Ok((self.rings.k.state(&self.kernels, &like)?, self.rings.v.state(&self.kernels, &like)?))
    }
}

/// What [`AttnDense::stage_in`] returns: views of one device buffer, in the
/// layouts `forward_chunked` gives the cache and the score step.
pub struct StageIn {
    /// `[heads, 1, head_dim]`: scaled, clipped, log-scaled in full layers.
    pub q: Tensor,
    /// `[kv_heads, 1, head_dim]`: convolved and clipped.
    pub k: Tensor,
    /// `[kv_heads, 1, head_dim]`: convolved and normed.
    pub v: Tensor,
    /// `[heads, 1, extent]`.
    pub rel_logits: Tensor,
    /// `[heads, 1, 1]`.
    pub sinks: Tensor,
    /// `[1, heads * head_dim]`: `sigmoid(xq @ gate.T)`.
    pub gate: Tensor,
}

/// The compiled kernels.
pub struct AttnDense {
    products: Pipe,
    finish: Pipe,
    out: Pipe,
    ring_state: Pipe,
    widen: Pipe,
    /// candle's GEMM over the BF16 rows in place (`super::attn_wgemm`),
    /// compiled at the first several-row call that asks for it.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    wgemm: std::sync::OnceLock<std::result::Result<super::attn_wgemm::WGemm, String>>,
    /// The several-row kernels: products, finish, out.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    rows_pipes: [Pipe; 5],
    /// `ad_products_q8` and `ad_out_q8` (lever `attn_q8`).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    q8: [Pipe; 2],
    /// `ad_products_r2` and `ad_out_r2` (lever `attn_r2`).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    r2: [Pipe; 2],
    /// `ad_products_r4` and `ad_out_r4` (lever `attn_r4`).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    r4: [Pipe; 2],
    /// `ad_products_r2u` and `ad_out_r2u` (lever `prod_unroll`, over `attn_r2`).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    r2u: [Pipe; 2],
    /// `ad_widen_q8` (`LLVQ_NIGHT_ATTN_Q8=only`).
    #[cfg(all(target_os = "macos", feature = "metal"))]
    widen_q8: Pipe,
    /// The module the functions live in.
    #[cfg(llvq_cuda)]
    _module: llvq_cuda::gpu::Cuda,
    /// The int8 kernels and their unit, compiled on first use ([`Self::q8`]).
    #[cfg(llvq_cuda)]
    q8: std::sync::OnceLock<Q8Pipes>,
    /// The rows unit of stage fT, compiled on first use ([`Self::rows_kernels`]).
    #[cfg(llvq_cuda)]
    rows: std::sync::OnceLock<rows::AttnRowsKernels>,
    /// The int8 rows unit, compiled on first use ([`Self::rows_q8_kernels`]).
    #[cfg(llvq_cuda)]
    rows_q8: std::sync::OnceLock<rows::AttnRowsQ8Kernels>,
    /// The output projections with the gate pack folded (lead D), compiled on first use ([`Self::fold_kernels`]).
    #[cfg(llvq_cuda)]
    rows_fold: std::sync::OnceLock<rows::AttnRowsFoldKernels>,
    /// The three rows units above from the 16-row texts (`inkling::rows16`, `--rows-max 16`), compiled on the first
    /// call of more than 8 rows.
    #[cfg(llvq_cuda)]
    rows16: std::sync::OnceLock<rows::AttnRowsKernels>,
    #[cfg(llvq_cuda)]
    rows_q8_16: std::sync::OnceLock<rows::AttnRowsQ8Kernels>,
    #[cfg(llvq_cuda)]
    rows_fold16: std::sync::OnceLock<rows::AttnRowsFoldKernels>,
    /// The four-rows-a-warp int8 kernels (lever `attn_quad`), compiled on first use ([`Self::quad`]).
    #[cfg(llvq_cuda)]
    quad: std::sync::OnceLock<QuadPipes>,
}

/// The int8 g64 kernels of `kernels/ink_attn_q8.cu`.
#[cfg(llvq_cuda)]
pub struct Q8Pipes {
    products: Pipe,
    out: Pipe,
    widen: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// The four-rows-a-warp int8 kernels of `kernels/ink_attn_quad.cu` (lever `attn_quad`): one row and rows of a pass.
#[cfg(llvq_cuda)]
pub struct QuadPipes {
    pub(crate) products: Pipe,
    pub(crate) out: Pipe,
    pub(crate) products_rows: Pipe,
    pub(crate) out_rows: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// Threads a block of the four-rows-a-warp kernels (`QUAD_TG` of `ink_attn_quad.cu`).
#[cfg(llvq_cuda)]
pub(crate) const QUAD_TG: usize = 128;
/// Weight rows a block of the four-rows-a-warp kernels covers: `QUAD_TG / 32` warps of `QUAD_R` = 4 rows.
#[cfg(llvq_cuda)]
pub(crate) const QUAD_ROWS: usize = QUAD_TG / 32 * 4;

const NAMES: [&str; 5] = ["ad_products", "ad_finish", "ad_out", "ad_ring_state", "ad_widen"];
/// The several-row entry points, Metal only.
#[cfg(all(target_os = "macos", feature = "metal"))]
const ROW_NAMES: [&str; 5] = ["ad_products_rows", "ad_finish_rows", "ad_out_rows", "ad_products_wide", "ad_out_wide"];

/// Whether the several-row products read each weight row once for all rows ([`set_wide_rows`]).
static WIDE_ROWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The several-row attention products with each weight row read once for every row of the call
/// (`ad_products_wide`, `ad_out_wide`), each row the same sums. Off by default.
pub fn set_wide_rows(on: bool) {
    WIDE_ROWS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`set_wide_rows`] is on.
pub fn wide_rows() -> bool {
    WIDE_ROWS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
fn compile(dev: &candle_core::MetalDevice, names: &[&str]) -> Result<Vec<ComputePipeline>> {
    use objc2_metal::{MTLCompileOptions, MTLMathFloatingPointFunctions, MTLMathMode};
    let raw = dev.device().clone();
    let src = format!("#define MV_TG {MV_TG}u\n#define FIN_TG {FIN_TG}u\n{SRC}");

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
        Ok(Err(e)) => candle_core::bail!("inkling attn_dense: Metal refused the source: {e:?}"),
        Err(panic) => {
            let what = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "no diagnostics".into());
            candle_core::bail!("inkling attn_dense: the MSL did not compile: {what}")
        }
    }
}

impl AttnDense {
    /// Compile the kernels for a CUDA device (`kernels/ink_attn.cu`, NVRTC),
    /// a module of its own on the device's stream.
    #[cfg(llvq_cuda)]
    pub fn new(device: &Device) -> Result<Self> {
        let Device::Cuda(dev) = device else { candle_core::bail!("the attn_dense kernels want a CUDA device") };
        let src = llvq_cuda::gpu::KernelSource::new(&[super::units::attn(super::units::AttnUnit::Attn).as_str()]);
        println!("NVRTC attn unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let mut p = NAMES
            .iter()
            .map(|n| module.func(n).map_err(candle_core::Error::msg))
            .collect::<Result<Vec<_>>>()?
            .into_iter();
        let mut next = || p.next().expect("five functions");
        Ok(Self {
            products: next(),
            finish: next(),
            out: next(),
            ring_state: next(),
            widen: next(),
            _module: module,
            q8: std::sync::OnceLock::new(),
            rows: std::sync::OnceLock::new(),
            rows_q8: std::sync::OnceLock::new(),
            rows_fold: std::sync::OnceLock::new(),
            rows16: std::sync::OnceLock::new(),
            rows_q8_16: std::sync::OnceLock::new(),
            rows_fold16: std::sync::OnceLock::new(),
            quad: std::sync::OnceLock::new(),
        })
    }

    /// The four-rows-a-warp int8 kernels (`AttnUnit::Quad`), a unit of their own compiled on first use: no served
    /// unit's text changes.
    #[cfg(llvq_cuda)]
    pub fn quad(&self, device: &Device) -> Result<&QuadPipes> {
        if let Some(k) = self.quad.get() {
            return Ok(k);
        }
        let Device::Cuda(dev) = device else { candle_core::bail!("the int8 attention kernels want a CUDA device") };
        let src = llvq_cuda::gpu::KernelSource::new(&[super::units::attn(super::units::AttnUnit::Quad).as_str()]);
        println!("NVRTC attn quad unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        let k = QuadPipes {
            products: f("ad_products_q8q")?,
            out: f("ad_out_q8q")?,
            products_rows: f("ad_products_rows_q8q")?,
            out_rows: f("ad_out_rows_q8q")?,
            _module: module,
        };
        Ok(self.quad.get_or_init(|| k))
    }

    /// The int8 kernels (`kernels/ink_attn_q8.cu` after `ink_attn.cu`), a
    /// unit of their own compiled on first use: the served unit's text does
    /// not change.
    #[cfg(llvq_cuda)]
    pub fn q8(&self, device: &Device) -> Result<&Q8Pipes> {
        if self.q8.get().is_none() {
            let Device::Cuda(dev) = device else { candle_core::bail!("the int8 attention kernels want a CUDA device") };
            let src = llvq_cuda::gpu::KernelSource::new(&[super::units::attn(super::units::AttnUnit::Q8).as_str()]);
            println!("NVRTC attn q8 unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
            let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
            let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
            let p = Q8Pipes { products: f("ad_products_q8")?, out: f("ad_out_q8")?, widen: f("ad_widen_q8")?, _module: module };
            let _ = self.q8.set(p);
        }
        Ok(self.q8.get().expect("set above"))
    }

    /// Compile the kernels for a Metal device.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub fn new(device: &Device) -> Result<Self> {
        let Device::Metal(dev) = device else { candle_core::bail!("the attn_dense kernels want a Metal device") };
        let mut names = NAMES.to_vec();
        names.extend([
            "ad_products_q8",
            "ad_out_q8",
            "ad_products_r2",
            "ad_out_r2",
            "ad_products_r4",
            "ad_out_r4",
            "ad_products_r2u",
            "ad_out_r2u",
            "ad_widen_q8",
        ]);
        names.extend(ROW_NAMES);
        let mut p = compile(dev, &names)?.into_iter();
        let mut next = || p.next().expect("nineteen pipelines");
        let (products, finish, out, ring_state, widen) = (next(), next(), next(), next(), next());
        let q8 = [next(), next()];
        let r2 = [next(), next()];
        let r4 = [next(), next()];
        let r2u = [next(), next()];
        let widen_q8 = next();
        let rows_pipes = [next(), next(), next(), next(), next()];
        let k = Self {
            products,
            finish,
            out,
            ring_state,
            widen,
            q8,
            r2,
            r4,
            r2u,
            widen_q8,
            wgemm: std::sync::OnceLock::new(),
            rows_pipes,
        };
        for (name, pipe, tg) in [
            ("ad_products", &k.products, MV_TG),
            ("ad_finish", &k.finish, FIN_TG),
            ("ad_out", &k.out, MV_TG),
        ] {
            let max = pipe.max_total_threads_per_threadgroup();
            if max < tg {
                candle_core::bail!("{name}: the pipeline takes {max} threads a threadgroup, the kernel needs {tg}");
            }
        }
        Ok(k)
    }

    /// Launches 1 and 2 for one row at absolute position `pos` (the log
    /// scale of full layers reads it). `xq`, `xk`, `xv` are `[1, hidden]`,
    /// the same tensor when the visit has one input. Both rings advance one row.
    pub fn stage_in(
        &self,
        w: &AttnDenseWeights,
        xq: &Tensor,
        xk: &Tensor,
        xv: &Tensor,
        pos: usize,
        rings: &mut KvRings,
    ) -> Result<StageIn> {
        let KvRings { k: ring_k, v: ring_v } = rings;
        let h = w.hidden;
        let c = w.conv_channels();
        for (name, r) in [("key", &*ring_k), ("value", &*ring_v)] {
            if r.taps != w.taps || r.c != c {
                candle_core::bail!("stage_in: {name} ring of {} taps over {} for {} over {c}", r.taps, r.c, w.taps);
            }
        }
        let l = &w.lay;
        let pargs = Words::default().u(h).u(l.rows).u(l.q_rows).u(l.k_rows);
        #[allow(unused_mut)]
        let mut prod = None;
        #[cfg(llvq_cuda)]
        if w.use_q8() {
            let q = w.q8.as_ref().expect("use_q8");
            let quad = w.use_quad();
            prod = Some(Launch {
                name: if quad { "attn-dense-products-q8q" } else { "attn-dense-products-q8" },
                pipe: if quad { &self.quad(xq.device())?.products } else { &self.q8(xq.device())?.products },
                args: vec![
                    Arg::Primary,
                    Arg::Tensor(xk, h),
                    Arg::Tensor(xv, h),
                    Arg::Owned(&q.rows_codes, false),
                    Arg::Owned(&q.rows_pairs, false),
                    Arg::Out,
                    Arg::Bytes(pargs.clone()),
                ],
                out_elems: l.rows,
                out_shape: Shape::from(l.rows),
                grid: if quad { (l.rows.div_ceil(QUAD_ROWS), QUAD_TG) } else { (l.rows.div_ceil(MV_TG / 32), MV_TG) },
            });
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let q8 = w.q8.as_ref().filter(|_| w.q8_only || super::layers::phases::lever("attn_q8"));
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let q8: Option<&[Buf; 4]> = None;
        let prod = match prod {
            Some(p) => p,
            None => Launch {
                name: "attn-dense-products",
                pipe: match q8 {
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    Some(_) => &self.q8[0],
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    None if super::layers::phases::lever("attn_r4") => &self.r4[0],
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    None if super::layers::phases::lever("attn_r2") && super::layers::phases::lever("prod_unroll") => {
                        &self.r2u[0]
                    }
                    #[cfg(all(target_os = "macos", feature = "metal"))]
                    None if super::layers::phases::lever("attn_r2") => &self.r2[0],
                    _ => &self.products,
                },
                args: match q8 {
                    Some(b) => vec![
                        Arg::Primary,
                        Arg::Tensor(xk, h),
                        Arg::Tensor(xv, h),
                        Arg::Owned(&b[0], false),
                        Arg::Owned(&b[1], false),
                        Arg::Out,
                        Arg::Bytes(pargs),
                    ],
                    None => vec![
                        Arg::Primary,
                        Arg::Tensor(xk, h),
                        Arg::Tensor(xv, h),
                        Arg::Owned(w.bf16_rows()?, false),
                        Arg::Out,
                        Arg::Bytes(pargs),
                    ],
                },
                out_elems: l.rows,
                out_shape: Shape::from(l.rows),
                grid: (
                    l.rows.div_ceil(MV_TG / 32 * rows_a_simdgroup(q8.is_some())),
                    MV_TG,
                ),
            },
        };
        if xq.elem_count() != h {
            candle_core::bail!("stage_in: query input of {} elements, want {h}", xq.elem_count());
        }
        let p = xq.apply_op1_no_bwd(&prod)?;
        let (nh, nkv, hd) = (w.heads, w.kv_heads, w.head_dim);
        let conv_scale = if w.dynamic {
            1.0 / ((2 * w.taps + 1) as f64).sqrt()
        } else {
            1.0 / ((w.taps + 1) as f64).sqrt()
        } as f32;
        let fargs = Words::default()
            .u(nh)
            .u(nkv)
            .u(hd)
            .u(w.d_rel)
            .u(w.extent)
            .u(w.taps)
            .u(w.dynamic as usize)
            .u(!w.sliding as usize)
            .u(ring_k.pos)
            .u(ring_v.pos)
            .u(l.off_r)
            .u(l.off_s)
            .u(l.off_g)
            .u(l.off_k)
            .u(l.off_pk)
            .u(l.off_v)
            .u(l.off_pv)
            .u(l.so_rs)
            .u(l.so_rp)
            .u(l.so_kc)
            .u(l.so_vc)
            .u(l.oo_k)
            .u(l.oo_v)
            .u(l.oo_rel)
            .u(l.oo_s)
            .u(l.oo_g)
            .f(w.qk_thr)
            .f(w.rel_thr)
            .f(CLIP_EPS as f32)
            .f(w.eps)
            .f((1.0 / hd as f64) as f32)
            .f(if w.sliding { 1.0 } else { tau_of(w.log_alpha, w.log_floor, pos) })
            .f(conv_scale);
        let args = vec![
            Arg::Primary,
            Arg::Owned(&w.small, false),
            Arg::Owned(&ring_k.buf, true),
            Arg::Owned(&ring_v.buf, true),
            Arg::Out,
            Arg::Bytes(fargs),
        ];
        let fin = Launch {
            name: "attn-dense-finish",
            pipe: &self.finish,
            args,
            out_elems: l.out,
            out_shape: Shape::from(l.out),
            grid: (nh + 2 * nkv, FIN_TG),
        };
        let o = p.apply_op1_no_bwd(&fin)?;
        ring_k.pos = (ring_k.pos + 1) % (w.taps - 1);
        ring_v.pos = (ring_v.pos + 1) % (w.taps - 1);
        Ok(StageIn {
            q: o.narrow(0, 0, nh * hd)?.reshape((nh, 1, hd))?,
            k: o.narrow(0, l.oo_k, nkv * hd)?.reshape((nkv, 1, hd))?,
            v: o.narrow(0, l.oo_v, nkv * hd)?.reshape((nkv, 1, hd))?,
            rel_logits: o.narrow(0, l.oo_rel, nh * w.extent)?.reshape((nh, 1, w.extent))?,
            sinks: o.narrow(0, l.oo_s, nh)?.reshape((nh, 1, 1))?,
            gate: o.narrow(0, l.oo_g, nh * hd)?.reshape((1, nh * hd))?,
        })
    }

    /// [`Self::stage_in`] for `n` rows at absolute positions `pos..pos + n`, in one launch each:
    /// `xq`, `xk`, `xv` are `[n, hidden]` contiguous. Every row bit for bit what `stage_in` gives it, the
    /// rings advanced `n` rows. The finish output `[n * out]`, row `j` at `j * out`, laid out as
    /// `stage_in`'s single row, and that row length.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[allow(clippy::too_many_arguments)]
    pub fn stage_in_rows(
        &self,
        w: &AttnDenseWeights,
        xq: &Tensor,
        xk: &Tensor,
        xv: &Tensor,
        pos: usize,
        n: usize,
        rings: &mut KvRings,
    ) -> Result<(Tensor, usize, Tensor)> {
        let KvRings { k: ring_k, v: ring_v } = rings;
        let h = w.hidden;
        let c = w.conv_channels();
        if n == 0 || n > 8 {
            candle_core::bail!("stage_in_rows: {n} rows, 1 to 8");
        }
        for (name, r) in [("key", &*ring_k), ("value", &*ring_v)] {
            if r.taps != w.taps || r.c != c {
                candle_core::bail!("stage_in_rows: {name} ring of {} taps over {} for {} over {c}", r.taps, r.c, w.taps);
            }
        }
        if xq.elem_count() != n * h {
            candle_core::bail!("stage_in_rows: query input of {} elements, want {}", xq.elem_count(), n * h);
        }
        let l = &w.lay;
        let tiles = l.rows.div_ceil(MV_TG / 32);
        let pargs = Words::default().u(h).u(l.rows).u(l.q_rows).u(l.k_rows).u(n).u(tiles);
        let prod = Launch {
            name: "attn-dense-products-rows",
            pipe: if wide_rows() { &self.rows_pipes[3] } else { &self.rows_pipes[0] },
            args: vec![
                Arg::Primary,
                Arg::Tensor(xk, n * h),
                Arg::Tensor(xv, n * h),
                Arg::Owned(w.bf16_rows()?, false),
                Arg::Out,
                Arg::Bytes(pargs),
            ],
            out_elems: n * l.rows,
            out_shape: Shape::from(n * l.rows),
            grid: (if wide_rows() { tiles } else { n * tiles }, MV_TG),
        };
        let p = xq.apply_op1_no_bwd(&prod)?;
        let (nh, nkv, hd) = (w.heads, w.kv_heads, w.head_dim);
        let conv_scale = if w.dynamic {
            1.0 / ((2 * w.taps + 1) as f64).sqrt()
        } else {
            1.0 / ((w.taps + 1) as f64).sqrt()
        } as f32;
        let mut fargs = Words::default()
            .u(nh)
            .u(nkv)
            .u(hd)
            .u(w.d_rel)
            .u(w.extent)
            .u(w.taps)
            .u(w.dynamic as usize)
            .u(!w.sliding as usize)
            .u(ring_k.pos)
            .u(ring_v.pos)
            .u(l.off_r)
            .u(l.off_s)
            .u(l.off_g)
            .u(l.off_k)
            .u(l.off_pk)
            .u(l.off_v)
            .u(l.off_pv)
            .u(l.so_rs)
            .u(l.so_rp)
            .u(l.so_kc)
            .u(l.so_vc)
            .u(l.oo_k)
            .u(l.oo_v)
            .u(l.oo_rel)
            .u(l.oo_s)
            .u(l.oo_g)
            .f(w.qk_thr)
            .f(w.rel_thr)
            .f(CLIP_EPS as f32)
            .f(w.eps)
            .f((1.0 / hd as f64) as f32)
            .f(1.0)
            .f(conv_scale)
            .u(n)
            .u(l.rows)
            .u(l.out);
        for j in 0..8 {
            fargs = fargs.f(if w.sliding || j >= n { 1.0 } else { tau_of(w.log_alpha, w.log_floor, pos + j) });
        }
        let fin = Launch {
            name: "attn-dense-finish-rows",
            pipe: &self.rows_pipes[1],
            args: vec![
                Arg::Primary,
                Arg::Owned(&w.small, false),
                Arg::Owned(&ring_k.buf, false),
                Arg::Owned(&ring_v.buf, false),
                Arg::Out,
                Arg::Bytes(fargs),
            ],
            out_elems: n * l.out,
            out_shape: Shape::from(n * l.out),
            grid: (nh + 2 * nkv, FIN_TG),
        };
        // The rings are not written: `KvRing::commit` adds the rows a caller keeps.
        let o = p.apply_op1_no_bwd(&fin)?;
        Ok((o, l.out, p))
    }

    /// Where the key and value rings' inputs sit in a products row: `(off_k, off_v, row length)`.
    pub fn ring_inputs(w: &AttnDenseWeights) -> (usize, usize, usize) {
        (w.lay.off_k, w.lay.off_v, w.lay.rows)
    }

    /// Offsets in a finish row: `(oo_k, oo_v, oo_rel, oo_s, oo_g)`.
    pub fn finish_offsets(w: &AttnDenseWeights) -> (usize, usize, usize, usize, usize) {
        let l = &w.lay;
        (l.oo_k, l.oo_v, l.oo_rel, l.oo_s, l.oo_g)
    }

    /// [`Self::stage_out`] for `n` rows: `a` `[n, heads * head_dim]` contiguous, the gates read in `fin` (the
    /// output of [`Self::stage_in_rows`], rows of `stride`); `[n, hidden]`.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    pub fn stage_out_rows(&self, w: &AttnDenseWeights, a: &Tensor, fin: &Tensor, n: usize, stride: usize) -> Result<Tensor> {
        let din = w.heads * w.head_dim;
        if a.elem_count() != n * din {
            candle_core::bail!("stage_out_rows: attention output of {} elements, want {}", a.elem_count(), n * din);
        }
        let tiles = w.hidden.div_ceil(MV_TG / 32);
        let args = Words::default().u(din).u(w.hidden).u(n).u(tiles).u(w.lay.oo_g).u(stride);
        let op = Launch {
            name: "attn-dense-out-rows",
            pipe: if wide_rows() { &self.rows_pipes[4] } else { &self.rows_pipes[2] },
            args: vec![Arg::Primary, Arg::Tensor(fin, n * stride), Arg::Owned(w.bf16_wo()?, false), Arg::Out, Arg::Bytes(args)],
            out_elems: n * w.hidden,
            out_shape: Shape::from((n, w.hidden)),
            grid: (if wide_rows() { tiles } else { n * tiles }, MV_TG),
        };
        a.apply_op1_no_bwd(&op)
    }

    /// `(a * gate) @ wo.T`, `[1, hidden]`: `a` is the attention output
    /// `[1, heads * head_dim]` of the score step, `gate` that of [`Self::stage_in`].
    pub fn stage_out(&self, w: &AttnDenseWeights, a: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let din = w.heads * w.head_dim;
        if a.elem_count() != din {
            candle_core::bail!("stage_out: attention output of {} elements, want {din}", a.elem_count());
        }
        let args = Words::default().u(din).u(w.hidden);
        #[cfg(llvq_cuda)]
        if w.use_q8() {
            let q = w.q8.as_ref().expect("use_q8");
            let quad = w.use_quad();
            let op = Launch {
                name: if quad { "attn-dense-out-q8q" } else { "attn-dense-out-q8" },
                pipe: if quad { &self.quad(a.device())?.out } else { &self.q8(a.device())?.out },
                args: vec![
                    Arg::Primary,
                    Arg::Tensor(gate, din),
                    Arg::Owned(&q.wo_codes, false),
                    Arg::Owned(&q.wo_pairs, false),
                    Arg::Out,
                    Arg::Bytes(args),
                ],
                out_elems: w.hidden,
                out_shape: Shape::from((1, w.hidden)),
                grid: if quad { (w.hidden.div_ceil(QUAD_ROWS), QUAD_TG) } else { (w.hidden.div_ceil(MV_TG / 32), MV_TG) },
            };
            return a.apply_op1_no_bwd(&op);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let q8 = w.q8.as_ref().filter(|_| w.q8_only || super::layers::phases::lever("attn_q8"));
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let q8: Option<&[Buf; 4]> = None;
        let op = Launch {
            name: "attn-dense-out",
            pipe: match q8 {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                Some(_) => &self.q8[1],
                #[cfg(all(target_os = "macos", feature = "metal"))]
                None if super::layers::phases::lever("attn_r4") => &self.r4[1],
                #[cfg(all(target_os = "macos", feature = "metal"))]
                None if super::layers::phases::lever("attn_r2") && super::layers::phases::lever("prod_unroll") => {
                    &self.r2u[1]
                }
                #[cfg(all(target_os = "macos", feature = "metal"))]
                None if super::layers::phases::lever("attn_r2") => &self.r2[1],
                _ => &self.out,
            },
            args: match q8 {
                Some(b) => vec![
                    Arg::Primary,
                    Arg::Tensor(gate, din),
                    Arg::Owned(&b[2], false),
                    Arg::Owned(&b[3], false),
                    Arg::Out,
                    Arg::Bytes(args),
                ],
                None => vec![Arg::Primary, Arg::Tensor(gate, din), Arg::Owned(w.bf16_wo()?, false), Arg::Out, Arg::Bytes(args)],
            },
            out_elems: w.hidden,
            out_shape: Shape::from((1, w.hidden)),
            grid: (
                w.hidden
                    .div_ceil(MV_TG / 32 * rows_a_simdgroup(q8.is_some())),
                MV_TG,
            ),
        };
        a.apply_op1_no_bwd(&op)
    }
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
}

/// One kernel launch as a candle op; `grid` is (threadgroups, threads a group).
struct Launch<'a> {
    name: &'static str,
    pipe: &'a Pipe,
    args: Vec<Arg<'a>>,
    out_elems: usize,
    out_shape: Shape,
    grid: (usize, usize),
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
    let (guard, layout) = t.storage_and_layout();
    if t.dtype() != DType::F32 {
        candle_core::bail!("{op}: buffer {i} is {:?}, the kernels take f32", t.dtype());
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
    let offset = layout.start_offset() * DType::F32.size_in_bytes();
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
                _ => None,
            });
        }
        // Uninitialised: every kernel writes every word of its output.
        // SAFETY: clause U of the `fused_cuda` launch contract, as the line above
        // says; assumes each of the five `ad_*` kernels (`kernels/ink_attn.cu`)
        // and the three `ad_*_q8` kernels (`kernels/ink_attn_q8.cu`), and of
        // the two `ad_*_rows_q8` (`kernels/ink_attn_rows_q8.cu`, whose host
        // replay checks no word is left unwritten),
        // stores all `out_elems` words of its output, which this file does not
        // re-derive from the kernel text.
        let out = unsafe { stream.alloc::<f32>(self.out_elems) }
            .map_err(|e| candle_core::Error::msg(format!("{}: alloc of the output: {e}", self.name)))?;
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
                Arg::Owned(b, _) => ptrs.push(b.addr(&stream)),
                Arg::Out => ptrs.push(out.device_ptr(&stream).0),
                Arg::Bytes(w) => words.extend_from_slice(&w.0),
            }
        }
        let (groups, threads) = self.grid;
        let cfg = LaunchConfig { grid_dim: (groups as u32, 1, 1), block_dim: (threads as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(self.pipe);
        for p in &ptrs {
            b.arg(p);
        }
        for w in &words {
            b.arg(w);
        }
        let probe = crate::inkling::probe_begin(|| stream.synchronize().is_ok());
        crate::inkling::count_launch();
        // SAFETY: L1: every `Launch` of this file lists its buffers in the kernel's
        // parameter order and then its words, one `u32` each (floats as their bits);
        // checked by reading for the five `ad_*` kernels, the three `ad_*_q8`
        // and the two `ad_*_rows_q8` (codes and pairs two buffers, in that order). L2: the tensors are held
        // by the read guards in `bound` until after the launch, the owned buffers by
        // `self`, and the module is on the device's stream (`AttnDense::new`), so
        // any free is ordered after the kernel. L3: each `Arg::Tensor` has the
        // element count `bind` checked, the owned buffers were sized at upload, the
        // output holds `out_elems`; assumes each kernel's indices stay inside those
        // counts for the shapes its words carry, which is kernel text.
        unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("{}: {e}", self.name)))?;
        crate::inkling::probe_end(probe, self.name, || stream.synchronize().is_ok());
        drop(bound);
        Ok((CudaStorage::wrap_cuda_slice(out, dev), self.out_shape.clone()))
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
                _ => None,
            });
        }
        let out = dev.new_buffer(self.out_elems, DType::F32, self.name)?;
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
        let (groups, threads) = self.grid;
        for _ in 0..crate::inkling::layers::phases::dups(self.name) {
            enc.dispatch_thread_groups(
                MTLSize { width: groups, height: 1, depth: 1 },
                MTLSize { width: threads, height: 1, depth: 1 },
            );
        }
        drop(enc);
        drop(bound);
        Ok((MetalStorage::new(out, dev, self.out_elems, DType::F32), self.out_shape.clone()))
    }
}
