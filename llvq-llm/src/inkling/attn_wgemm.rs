//! The attention products of a several-row call on Metal, reading the BF16
//! matrices where `super::attn_dense` holds them, with candle's own GEMM.
//!
//! A several-row attention call (a prompt piece, or the rows a draft verify
//! step reads) multiplies its inputs by the seven attention matrices. The
//! one-row kernels hold those matrices once, in BF16; the several-row path
//! used to widen all seven to new f32 tensors for every visit
//! (`FusedAttn::widen`) and hand them to candle's matmul, 48 visits a call.
//!
//! [`WGemm`] runs the same products without the widened copies. Its kernel is
//! candle's own MLX GEMM (`candle_metal_kernels::source::MLX_GEMM`, the text
//! candle compiles for `Tensor::matmul`), taken at run time and changed in one
//! place: the loader of the right-hand operand reads BF16 from device memory
//! and writes f32 to threadgroup memory. Widening a BF16 value is exact, so
//! the threadgroup tiles hold the floats the widened tensor held, and every
//! instruction after the load is the reference's. The tile configuration, the
//! alignment constants, the grid and the compile options are chosen as
//! `candle_metal_kernels::call_mlx_gemm` and `Kernels::load_library` choose
//! them for `x.matmul(&w.t())` with `x` contiguous f32 `[m, k]` and `w` an
//! f32 `[n, k]`. The products are meant to be the same bits as the widened
//! path (class A), and `tests/inkling_attn_wgemm.rs` gates every f32.
//!
//! Scope: an `x` whose layout is not the contiguous `[m, k]` the reference
//! reads as "not transposed" is refused, and the caller keeps the widened path.
#![cfg(all(target_os = "macos", feature = "metal"))]

use std::collections::HashMap;
use std::sync::Mutex;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::{Buffer, ComputePipeline, ConstantValues, Library, MetalDeviceType, Value};
use objc2_metal::{MTLResourceUsage, MTLSize};

/// One tile configuration of the MLX GEMM: `(bm, bn, bk, wm, wn)`.
pub type Tile = (usize, usize, usize, usize, usize);

/// The five tile configurations of candle's `mlx_gemm.rs`.
pub const TILES: [Tile; 5] = [(32, 32, 16, 2, 2), (64, 64, 16, 2, 2), (64, 64, 16, 1, 2), (64, 32, 32, 2, 2), (32, 64, 16, 1, 2)];

/// The tile candle's `select_tile_config` picks for an f32 product, `nt`
/// (left operand as stored, right operand transposed), batch 1: the branches
/// of that function with `dtype == F32`, `a_trans == false`, `b_trans == true`.
pub fn select_tile(m: usize, n: usize, device: MetalDeviceType) -> Tile {
    if m < 16 {
        return (32, 32, 16, 2, 2);
    }
    let large = m * n >= (1 << 20);
    match device {
        // nt on small devices
        MetalDeviceType::Phone | MetalDeviceType::BasePro => (64, 32, 32, 2, 2),
        MetalDeviceType::Ultra => {
            if large {
                (64, 64, 16, 2, 2)
            } else {
                (32, 64, 16, 1, 2)
            }
        }
        MetalDeviceType::Max | MetalDeviceType::Medium => {
            if large {
                (64, 64, 16, 2, 2)
            } else {
                (32, 64, 16, 1, 2)
            }
        }
    }
}

fn kernel_name((bm, bn, bk, wm, wn): Tile) -> String {
    format!("gemmw_nt_f32_bf16_{bm}_{bn}_{bk}_{wm}_{wn}")
}

/// `text` with `from` replaced by `to`, refused unless `from` occurs exactly
/// `count` times: a candle version whose source moved fails here, by name.
fn replace_n(text: &str, from: &str, to: &str, count: usize, what: &str) -> Result<String> {
    let n = text.matches(from).count();
    if n != count {
        candle_core::bail!("attn_wgemm: {what}: {n} sites in candle's mlx_gemm.metal, want {count}");
    }
    Ok(text.replace(from, to))
}

/// The template whose declaration holds `name` (from the `template <` before
/// it) to the first `end` at column 0 after `body` (included).
fn segment<'a>(text: &'a str, name: &str, body: &str, end: &str, what: &str) -> Result<&'a str> {
    let at = text.find(name).ok_or_else(|| candle_core::Error::msg(format!("attn_wgemm: {what}: not found")))?;
    let s = text[..at].rfind("template <").ok_or_else(|| candle_core::Error::msg(format!("attn_wgemm: {what}: no template")))?;
    let a = text[at..].find(body).ok_or_else(|| candle_core::Error::msg(format!("attn_wgemm: {what}: body not found")))? + at;
    let e = text[a..].find(end).ok_or_else(|| candle_core::Error::msg(format!("attn_wgemm: {what}: end not found")))? + a;
    Ok(&text[s..e + end.len()])
}

/// The MSL the kernels compile from: candle's MLX GEMM up to its
/// instantiations, then the three templates it needs with the right-hand
/// operand read as BF16, then one instantiation a tile of [`TILES`].
pub fn source() -> Result<String> {
    let full = candle_metal_kernels::source::MLX_GEMM;
    let head_end = full
        .find("#define instantiate_gemm(")
        .ok_or_else(|| candle_core::Error::msg("attn_wgemm: candle's instantiation macro not found"))?;
    let head = &full[..head_end];

    // The block loader, its source pointer of type S, each element converted on its way to threadgroup memory.
    let loader = segment(head, "struct BlockLoader {", "METAL_FUNC void next()", "\n};\n", "BlockLoader")?;
    let loader = replace_n(loader, "template <\n    typename T,\n", "template <\n    typename T,\n    typename S,\n", 1, "loader template")?;
    let loader = replace_n(&loader, "struct BlockLoader {", "struct BlockLoaderW {", 1, "loader name")?;
    let loader = replace_n(&loader, "  const device T* src;", "  const device S* src;", 1, "loader source pointer")?;
    let loader = replace_n(&loader, "METAL_FUNC BlockLoader(\n      const device T* src_,", "METAL_FUNC BlockLoaderW(\n      const device S* src_,", 1, "loader constructor")?;
    let loader = replace_n(
        &loader,
        "      *((threadgroup ReadVector*)(&dst[i * dst_ld])) =\n          *((const device ReadVector*)(&src[i * src_ld]));",
        "      STEEL_PRAGMA_UNROLL\n      for (short j = 0; j < vec_size; j++) {\n        dst[i * dst_ld + j] = static_cast<T>(src[i * src_ld + j]);\n      }",
        1,
        "loader unsafe load",
    )?;
    let loader = replace_n(
        &loader,
        "tmp_val[j] = src[(tmp_idx[j] ? i * src_ld + j : 0)];",
        "tmp_val[j] = static_cast<T>(src[(tmp_idx[j] ? i * src_ld + j : 0)]);",
        1,
        "loader safe load",
    )?;

    // The kernel class, its right-hand loader the one above over BF16.
    let class = segment(head, "struct GEMMKernel {", "static METAL_FUNC void run(", "\n};\n", "GEMMKernel")?;
    let class = replace_n(class, "struct GEMMKernel {", "struct GEMMKernelW {", 1, "class name")?;
    let class = replace_n(class.as_str(), "  using loader_b_t = BlockLoader<\n      T,\n", "  using loader_b_t = BlockLoaderW<\n      T,\n      bfloat,\n", 1, "class right-hand loader")?;
    let class = replace_n(
        &class,
        "      const device T* B [[buffer(1)]],\n      device U* D [[buffer(2)]],",
        "      const device bfloat* B [[buffer(1)]],\n      device U* D [[buffer(2)]],",
        1,
        "class run operand",
    )?;

    // The kernel entry, its right-hand operand BF16: the last template before the instantiations.
    let entry_at = head
        .find("// clang-format off\ntemplate <\n    typename T,\n    int BM,")
        .ok_or_else(|| candle_core::Error::msg("attn_wgemm: the gemm entry not found"))?;
    let entry = &head[entry_at..];
    let entry = replace_n(entry, "]] void gemm(", "]] void gemm_w(", 1, "entry name")?;
    let entry = replace_n(&entry, "    const device T* B [[buffer(1)]],", "    const device bfloat* B [[buffer(1)]],", 1, "entry operand")?;
    let entry = replace_n(&entry, "  using gemm_kernel = GEMMKernel<", "  using gemm_kernel = GEMMKernelW<", 1, "entry class")?;

    let mut out = String::with_capacity(head.len() + 16_384);
    out.push_str(head);
    out.push_str("\n#if defined(__HAVE_BFLOAT__)\n// llvq attn_wgemm: the right-hand operand read as BF16.\n");
    out.push_str(&loader);
    out.push('\n');
    out.push_str(&class);
    out.push('\n');
    out.push_str(&entry);
    out.push('\n');
    for t in TILES {
        let (bm, bn, bk, wm, wn) = t;
        out.push_str(&format!(
            "template [[host_name(\"{name}\")]] [[kernel]] void gemm_w<float, {bm}, {bn}, {bk}, {wm}, {wn}, false, true, float>(\n\
             const device float *A [[buffer(0)]],\n\
             const device bfloat *B [[buffer(1)]],\n\
             const device float *C [[buffer(2), function_constant(use_out_source)]],\n\
             device float *D [[buffer(3)]],\n\
             const constant GEMMParams* params [[buffer(4)]],\n\
             const constant GEMMAddMMParams* addmm_params [[buffer(5), function_constant(use_out_source)]],\n\
             const constant int* batch_shape [[buffer(6)]],\n\
             const constant size_t* batch_strides [[buffer(7)]],\n\
             const constant uint32_t* lhs_indices [[buffer(10), function_constant(do_gather)]],\n\
             const constant uint32_t* rhs_indices [[buffer(11), function_constant(do_gather)]],\n\
             const constant uint32_t* C_indices [[buffer(12), function_constant(gather_bias)]],\n\
             const constant int* operand_shape [[buffer(13), function_constant(do_gather)]],\n\
             const constant size_t* operand_strides [[buffer(14), function_constant(do_gather)]],\n\
             const constant packed_int3& operand_batch_ndim [[buffer(15), function_constant(do_gather)]],\n\
             uint simd_lane_id [[thread_index_in_simdgroup]],\n\
             uint simd_group_id [[simdgroup_index_in_threadgroup]],\n\
             uint3 tid [[threadgroup_position_in_grid]],\n\
             uint3 lid [[thread_position_in_threadgroup]]);\n",
            name = kernel_name(t)
        ));
    }
    out.push_str("#endif\n");
    Ok(out)
}

/// Whether candle compiles its kernels in fast math: `get_compile_options`
/// of `candle_metal_kernels::kernel`, which reads this variable with this
/// parse and this default.
fn candle_fast_math() -> bool {
    std::env::var("CANDLE_METAL_ENABLE_FAST_MATH")
        .map(|s| matches!(s.as_str(), "true" | "t" | "yes" | "y" | "1"))
        .unwrap_or(true)
}

/// The compiled library and its pipelines, one a tile and alignment.
pub struct WGemm {
    lib: Library,
    device_type: MetalDeviceType,
    pipes: Mutex<HashMap<(Tile, [bool; 3]), ComputePipeline>>,
}

impl WGemm {
    /// Compile [`source`] for `device` with candle's compile options (this
    /// crate runs on macOS 15 or later, where candle sets the math mode).
    pub fn new(device: &Device) -> Result<Self> {
        use objc2_metal::{MTLCompileOptions, MTLMathFloatingPointFunctions, MTLMathMode};
        let Device::Metal(dev) = device else { candle_core::bail!("attn_wgemm wants a Metal device") };
        let src = source()?;
        let raw = dev.device().clone();
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let opts = MTLCompileOptions::new();
            if candle_fast_math() {
                opts.setMathMode(MTLMathMode::Fast);
                opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
            } else {
                opts.setMathMode(MTLMathMode::Relaxed);
                opts.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
            }
            raw.new_library_with_source(&src, Some(&opts))
        }));
        let lib = match built {
            Ok(Ok(l)) => l,
            Ok(Err(e)) => candle_core::bail!("attn_wgemm: Metal refused the source: {e:?}"),
            Err(_) => candle_core::bail!("attn_wgemm: the MSL did not compile"),
        };
        Ok(Self { lib, device_type: raw.device_type(), pipes: Mutex::new(HashMap::new()) })
    }

    fn pipe(&self, dev: &candle_core::MetalDevice, tile: Tile, align: [bool; 3]) -> Result<ComputePipeline> {
        let mut pipes = self.pipes.lock().expect("no panic holds this lock");
        if let Some(p) = pipes.get(&(tile, align)) {
            return Ok(p.clone());
        }
        // The constants `call_mlx_gemm` sets, in its order.
        let constants = ConstantValues::new(vec![
            (10, Value::Bool(false)),
            (100, Value::Bool(false)),
            (110, Value::Bool(false)),
            (200, Value::Bool(align[0])),
            (201, Value::Bool(align[1])),
            (202, Value::Bool(align[2])),
            (300, Value::Bool(false)),
        ]);
        let f = self.lib.get_function(&kernel_name(tile), Some(&constants)).map_err(|e| candle_core::Error::msg(format!("attn_wgemm: {e}")))?;
        let p = dev
            .device()
            .new_compute_pipeline_state_with_function(&f)
            .map_err(|e| candle_core::Error::msg(format!("attn_wgemm: {e}")))?;
        pipes.insert((tile, align), p.clone());
        Ok(p)
    }

    /// `x @ w.T` for `x` contiguous f32 `[m, k]` on the device and `w` the
    /// `n` BF16 rows of `k` elements at element `first` of `buf`: `[m, n]`
    /// f32, the bits `x.matmul(&w_f32.t())` gives on the widened rows.
    /// `None` when `x` is not laid out as the reference reads it untransposed.
    pub fn linear(&self, x: &Tensor, buf: &Buffer, first: usize, n: usize) -> Result<Option<Tensor>> {
        if x.dtype() != DType::F32 || x.rank() != 2 {
            return Ok(None);
        }
        let (m, k) = x.dims2()?;
        let st = x.stride();
        // The reference's test for "not transposed": stride 1 on k (or k == 1), stride k on m (or m == 1).
        if !((st[1] == 1 || k == 1) && (st[0] == k || m == 1)) || m == 0 || n == 0 {
            return Ok(None);
        }
        if (first + n) * k * 2 > buf.length() {
            candle_core::bail!("attn_wgemm: rows {first}..{} of {k} BF16 elements past a buffer of {} bytes", first + n, buf.length());
        }
        let op = WOp { g: self, buf, first, n, k };
        x.apply_op1_no_bwd(&op).map(Some)
    }
}

/// One launch of [`WGemm::linear`] as a candle op on `x`.
struct WOp<'a> {
    g: &'a WGemm,
    buf: &'a Buffer,
    first: usize,
    n: usize,
    k: usize,
}

/// `GemmParams` of `call_mlx_gemm`, field for field.
#[repr(C)]
struct GemmParams {
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    tiles_n: i32,
    tiles_m: i32,
    batch_stride_a: isize,
    batch_stride_b: isize,
    batch_stride_d: isize,
    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,
    batch_ndim: i32,
}

impl CustomOp1 for WOp<'_> {
    fn name(&self) -> &'static str {
        "attn-wgemm"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("attn-wgemm: Metal only; its reference is the widened matmul")
    }

    fn metal_fwd(&self, storage: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        let (m, k) = layout.shape().dims2()?;
        if k != self.k || storage.dtype() != DType::F32 {
            candle_core::bail!("attn-wgemm: left operand {:?} {:?}, want f32 [m, {}]", layout.shape(), storage.dtype(), self.k);
        }
        let n = self.n;
        let dev = storage.device().clone();
        let tile @ (bm, bn, bk, wm, wn) = select_tile(m, n, self.g.device_type);
        let align = [m.is_multiple_of(bm), n.is_multiple_of(bn), k.is_multiple_of(bk)];
        let pipe = self.g.pipe(&dev, tile, align)?;
        let tn = n.div_ceil(bn);
        let tm = m.div_ceil(bm);
        let params = GemmParams {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            lda: k as i32,
            ldb: k as i32,
            ldd: n as i32,
            tiles_n: tn as i32,
            tiles_m: tm as i32,
            batch_stride_a: (m * k) as isize,
            batch_stride_b: (n * k) as isize,
            batch_stride_d: (m * n) as isize,
            swizzle_log: 0,
            gemm_k_iterations_aligned: (k / bk) as i32,
            batch_ndim: 1,
        };
        let batch: i32 = 1;
        let strides: [isize; 2] = [params.batch_stride_a, params.batch_stride_b];
        let out = dev.new_buffer(m * n, DType::F32, "attn-wgemm")?;
        let enc = dev.command_encoder()?;
        enc.set_compute_pipeline_state(&pipe);
        enc.set_buffer(0, Some(storage.buffer()), layout.start_offset() * 4);
        enc.set_buffer(1, Some(self.buf), self.first * k * 2);
        enc.set_buffer(3, Some(&out), 0);
        enc.set_bytes(4, &params);
        enc.set_bytes(6, &batch);
        enc.set_bytes_directly(7, std::mem::size_of_val(&strides), strides.as_ptr().cast());
        enc.use_resource(storage.buffer(), MTLResourceUsage::Read);
        enc.use_resource(self.buf, MTLResourceUsage::Read);
        enc.use_resource(&*out, MTLResourceUsage::Write);
        enc.dispatch_thread_groups(MTLSize { width: tn, height: tm, depth: 1 }, MTLSize { width: 32, height: wn, depth: wm });
        drop(enc);
        Ok((MetalStorage::new(out, dev, m * n, DType::F32), Shape::from((m, n))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_derives_from_candles_gemm() {
        let s = source().expect("every site found once");
        assert!(s.contains("struct BlockLoaderW {") && s.contains("struct GEMMKernelW {") && s.contains("void gemm_w("));
        for t in TILES {
            assert_eq!(s.matches(&format!("\"{}\"", kernel_name(t))).count(), 1, "{t:?}");
        }
        // candle's own kernels stay untouched before the addition.
        let head_end = candle_metal_kernels::source::MLX_GEMM.find("#define instantiate_gemm(").unwrap();
        assert!(s.starts_with(&candle_metal_kernels::source::MLX_GEMM[..head_end]));
        // The derived entry ends where candle's does, before its instantiation macro.
        let w = s.find("void gemm_w(").unwrap();
        assert!(!s[w..].contains("#define instantiate_gemm("));
    }

    #[test]
    fn tiles_follow_candles_rule_for_f32_nt() {
        use MetalDeviceType::*;
        // m below 16: the vector tile on every device
        for d in [Phone, BasePro, Max, Ultra, Medium] {
            assert_eq!(select_tile(4, 3072, d), (32, 32, 16, 2, 2));
        }
        // 512 rows by 2,304 columns is past 1 M outputs: large
        assert_eq!(select_tile(512, 2304, Max), (64, 64, 16, 2, 2));
        assert_eq!(select_tile(512, 1024, Max), (32, 64, 16, 1, 2));
        assert_eq!(select_tile(512, 2304, Ultra), (64, 64, 16, 2, 2));
        assert_eq!(select_tile(37, 24, Ultra), (32, 64, 16, 1, 2));
        assert_eq!(select_tile(512, 2304, BasePro), (64, 32, 32, 2, 2));
        assert_eq!(select_tile(16, 24, Medium), (32, 64, 16, 1, 2));
    }
}
