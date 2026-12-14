//! The int4 g64 output head of an f32 model through `ink_head.cu`. One file
//! because it is one additive module with its own table and op.

use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use candle_core::{CudaStorage, DType, Layout, Shape, Tensor};

use super::{FusedRuntime, THREADS};

// ---------------------------------------------------------------------------
// The int4 g64 output head of an f32 model (`ink_head.cu`), CUDA twin of
// `fused_metal::head_q4_f32`. Additive: a module of its own on the stream.
// ---------------------------------------------------------------------------

const INK_HEAD_CU_EMBED: &str = include_str!("../../kernels/ink_head.cu");

/// An int4 g64 table on the device with the kernel that projects through it.
pub struct Q4HeadF32 {
    pub name: String,
    pub rows: usize,
    pub d: usize,
    gpr: u32,
    wq: CudaSlice<u32>,
    scales: CudaSlice<u16>,
    biases: CudaSlice<u16>,
    f: CudaFunction,
    f_rows: CudaFunction,
    _module: llvq_cuda::gpu::Cuda,
    /// The unit's text with the 16-row head (`inkling::units::head16`, `--rows-max 16`) in place of `ink_head.cu`,
    /// compiled on the first launch of more than 8 rows into [`Self::rows16`].
    parts16: Vec<String>,
    rows16: std::sync::OnceLock<(CudaFunction, llvq_cuda::gpu::Cuda)>,
}

impl Q4HeadF32 {
    /// `tv_emb_q4_xf_rows` of the 16-row unit, compiled once.
    fn f_rows16(&self, rt: &FusedRuntime) -> candle_core::Result<&CudaFunction> {
        if let Some((f, _)) = self.rows16.get() {
            return Ok(f);
        }
        let parts: Vec<&str> = self.parts16.iter().map(String::as_str).collect();
        let src = llvq_cuda::gpu::KernelSource::new(&parts);
        println!("NVRTC head 16 unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(rt.device.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = module.func("tv_emb_q4_xf_rows").map_err(candle_core::Error::msg)?;
        Ok(&self.rows16.get_or_init(|| (f, module)).0)
    }
}

impl FusedRuntime {
    /// Upload an int4 g64 table of `rows` rows of `d` (`rows` a multiple of 8,
    /// `d` a multiple of 64) and compile its f32 head.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_head_q4_f32(
        &self,
        name: &str,
        rows: usize,
        d: usize,
        gpr: usize,
        wq: &[u32],
        scales: &[u16],
        biases: &[u16],
    ) -> candle_core::Result<Q4HeadF32> {
        if rows == 0 || !rows.is_multiple_of(8) || !d.is_multiple_of(64) || gpr != d / 64 {
            candle_core::bail!("{name}: {rows} rows of {d} with {gpr} groups a row: want rows % 8 == 0 and d % 64 == 0");
        }
        if wq.len() != rows * d / 8 || scales.len() != rows * gpr || biases.len() != rows * gpr {
            candle_core::bail!("{name}: payload of {} words, {} scales, {} biases for {rows} rows", wq.len(), scales.len(), biases.len());
        }
        let base = llvq_cuda::load_sources_many(&["llvq_slot.cuh", "matvec.cu"]).map_err(candle_core::Error::msg)?;
        let (emb, _) = crate::fused::load_emb_q4_sources().map_err(candle_core::Error::msg)?;
        let defines = format!("{}{}", self.tile.define(), self.prefill.defines());
        let parts: Vec<&str> = std::iter::once(defines.as_str())
            .chain(base.parts.iter().map(String::as_str))
            .chain([emb.as_str(), INK_HEAD_CU_EMBED])
            .collect();
        let src = llvq_cuda::gpu::KernelSource::new(&parts);
        let head16 = crate::inkling::units::head16();
        let parts16: Vec<String> = parts[..parts.len() - 1].iter().map(|p| p.to_string()).chain([head16]).collect();
        println!("NVRTC head unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(self.device.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = module.func_dynamic_shared("tv_emb_q4_xf", (d * 4) as u32).map_err(candle_core::Error::msg)?;
        let f_rows = module.func("tv_emb_q4_xf_rows").map_err(candle_core::Error::msg)?;
        let up = |e: String| candle_core::Error::msg(format!("{name}: {e}"));
        Ok(Q4HeadF32 {
            name: name.to_string(),
            rows,
            d,
            gpr: gpr as u32,
            wq: module.up_u32(wq).map_err(up)?,
            scales: module.up_u16(scales).map_err(up)?,
            biases: module.up_u16(biases).map_err(up)?,
            f,
            f_rows,
            _module: module,
            parts16,
            rows16: std::sync::OnceLock::new(),
        })
    }

    /// `h` `[.., d]` f32 through the table: f32 `[.., rows]`, a launch a row.
    pub fn head_q4_f32(&self, t: &Q4HeadF32, h: &Tensor) -> candle_core::Result<Tensor> {
        self.head_q4_f32_rows(t, h, 1)
    }

    /// [`Self::head_q4_f32`], with up to `ROWS_MAX` rows a launch when `wide` (`tv_emb_q4_xf_rows`, each row's
    /// logits the one-row launch's): the model's rows levers, handed down as `launch_rows` (1: a launch a row; 8;
    /// 16). Under 16 (`--rows-max 16`) a call of 9 to `ROWS16` rows runs in one launch of the 16-row unit; any other
    /// call runs the 8-row unit's launches, as before the lever.
    pub fn head_q4_f32_rows(&self, t: &Q4HeadF32, h: &Tensor, launch_rows: usize) -> candle_core::Result<Tensor> {
        let d = *h.dims().last().expect("rank >= 1");
        if d != t.d {
            candle_core::bail!("{}: hidden of {d} for d={}", t.name, t.d);
        }
        let h = h.to_dtype(DType::F32)?.contiguous()?;
        h.apply_op1_no_bwd(&HeadF32Op { rt: self, t, wide: launch_rows > 1, sixteen: launch_rows >= crate::fused::ROWS16 })
    }
}

struct HeadF32Op<'a> {
    rt: &'a FusedRuntime,
    t: &'a Q4HeadF32,
    /// Several rows a launch ([`FusedRuntime::head_q4_f32_rows`]).
    wide: bool,
    /// Up to 16 rows a launch: a call of 9 to 16 rows in one launch of the 16-row unit (`--rows-max 16`).
    sixteen: bool,
}

impl candle_core::CustomOp1 for HeadF32Op<'_> {
    fn name(&self) -> &'static str {
        "llvq-head-q4-f32"
    }

    fn cpu_fwd(&self, _: &candle_core::CpuStorage, _: &Layout) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        candle_core::bail!("the int4 f32 head has no CPU path")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> candle_core::Result<(CudaStorage, Shape)> {
        let t = self.t;
        let x = storage.as_cuda_slice::<f32>()?;
        let (start, end) = layout
            .contiguous_offsets()
            .ok_or_else(|| candle_core::Error::msg(format!("{}: non-contiguous hidden state", t.name)))?;
        let n = (end - start) / t.d;
        if n == 0 || (end - start) % t.d != 0 {
            candle_core::bail!("{}: {} values for rows of {}", t.name, end - start, t.d);
        }
        let stream = self.rt.device.cuda_stream();
        // SAFETY: clause U of the launch contract (`fused_cuda` module doc):
        // launch `r` below writes `y[r * rows + row]` for every `row < rows`
        // (one warp a row, `rows % 8 == 0` refused otherwise by
        // `upload_head_q4_f32`), so all `n * rows` floats are stored, provided
        // `y_off` fits a `u32` (next comment).
        let mut y = unsafe { stream.alloc::<f32>(n * t.rows) }
            .map_err(|e| candle_core::Error::msg(format!("{}: alloc of the logits: {e}", t.name)))?;
        let cfg = LaunchConfig {
            grid_dim: ((t.rows as u32) * 32 / THREADS, 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (t.d * 4) as u32,
        };
        let (d, gpr) = (t.d as u32, t.gpr);
        // The wide rows (`self.wide`): up to ROWS_MAX rows a
        // launch, each row's activation read as 16-byte loads, so its start
        // must be a multiple of 4 floats (`d` is a multiple of 64).
        if self.wide && n > 1 && start % 4 == 0 {
            // `HEAD_ROWS_MAX` of `ink_head.cu`, checked at compile time against this value; 16 in the 16-row unit,
            // which only a call of more than 8 rows compiles, so a call of 8 rows or fewer is the launch it was.
            let (f_rows, head_rows_max) = if self.sixteen && crate::fused::rows_unit(n) == crate::fused::ROWS16 && n <= crate::fused::ROWS16 {
                (t.f_rows16(self.rt)?, crate::fused::ROWS16)
            } else {
                (&t.f_rows, crate::fused::ROWS_MAX)
            };
            let cfg = LaunchConfig { grid_dim: ((t.rows as u32) * 32 / THREADS, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
            let vocab = t.rows as u32;
            for r0 in (0..n).step_by(head_rows_max) {
                let nr = head_rows_max.min(n - r0) as u32;
                let (x_off, y_off) = ((start + r0 * t.d) as u32, (r0 * t.rows) as u32);
                let mut b = stream.launch_builder(f_rows);
                b.arg(&t.wq).arg(&t.scales).arg(&t.biases).arg(x).arg(&mut y).arg(&d).arg(&gpr).arg(&x_off).arg(&y_off).arg(&nr).arg(&vocab);
                let probe = crate::kernel_profile::probe_begin(|| stream.synchronize().is_ok());
                crate::kernel_profile::count_launch();
                // SAFETY: as the one-row launches below, for rows r0 .. r0 + nr:
                // the eleven arguments of `tv_emb_q4_xf_rows`; row r0 + i reads
                // `x[x_off + i d .. + d]` (16-byte aligned: the slice's start
                // and `start % 4 == 0`, `d % 64 == 0`) and writes
                // `y[y_off + i rows + row]` for every `row < rows`.
                unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("tv_emb_q4_xf_rows: {e}")))?;
                crate::kernel_profile::probe_end(probe, "tv_emb_q4_xf_rows", || stream.synchronize().is_ok());
            }
            let mut dims = layout.dims().to_vec();
            *dims.last_mut().expect("rank >= 1") = t.rows;
            return Ok((CudaStorage::wrap_cuda_slice(y, self.rt.device.clone()), Shape::from(dims)));
        }
        for r in 0..n {
            let (x_off, y_off) = ((start + r * t.d) as u32, (r * t.rows) as u32);
            let mut b = stream.launch_builder(&t.f);
            b.arg(&t.wq).arg(&t.scales).arg(&t.biases).arg(x).arg(&mut y).arg(&d).arg(&gpr).arg(&x_off).arg(&y_off);
            let probe = crate::kernel_profile::probe_begin(|| stream.synchronize().is_ok());
                crate::kernel_profile::count_launch();
                // SAFETY: the launch contract (`fused_cuda` module doc). L1:
                // the nine arguments of `tv_emb_q4_xf` (`kernels/ink_head.cu`),
                // `x` and `y` f32. L3: the table holds `rows * d / 8` words
                // and `rows * gpr` scales and biases (`upload_head_q4_f32`);
                // `x` holds `start + n * d` floats; `y` `n * rows`. Assumes
                // `start + n * d` and `n * rows` fit a `u32` (unchecked casts
                // above). L4: `rows % 8 == 0`. `t.f` holds its module alive.
                unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("tv_emb_q4_xf: {e}")))?;
                crate::kernel_profile::probe_end(probe, "tv_emb_q4_xf", || stream.synchronize().is_ok());
        }
        let mut dims = layout.dims().to_vec();
        *dims.last_mut().expect("rank >= 1") = t.rows;
        Ok((CudaStorage::wrap_cuda_slice(y, self.rt.device.clone()), Shape::from(dims)))
    }
}
