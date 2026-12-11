//! The scores of T decoded attention rows in one launch (stage fT of the
//! draft route on CUDA): `kernels/ink_scores_rows.cu` after a copy of
//! `ink_scores.cu` whose `attn_row` is a device function
//! (`llvq_cuda::bodies`), built on first use. Row t sees the positions the
//! one-row launch at `pos0 + t` sees, its own key and those of the rows
//! before it included: the cache holds the T keys before the launch. Each
//! row's output is the one-row launch's, bit for bit, on the host replay
//! (`llvq-cuda/tests/ink_rows_matches_served.rs`).

use candle_core::cuda_backend::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
use candle_core::{CpuStorage, CudaStorage, CustomOp1, Layout, Result, Shape, Storage, Tensor};

use super::{bind, strides, visible, AttnRow, Pipe, MAX_HD, SRC_CUDA, TG};

const SRC_ROWS_CUDA: &str = include_str!("../../kernels/ink_scores_rows.cu");

/// Rows a call holds.
pub const ROWS_MAX: usize = 8;

/// What [`AttnRow::forward_rows`] reads. `q`, `rel` and `sinks` are flat
/// contiguous views whose row t starts at `t * stride`.
pub struct RowsInputs<'a> {
    pub q: &'a Tensor,
    pub rel: &'a Tensor,
    pub sinks: &'a Tensor,
    /// The row stride shared by the three views (the finish launch's output row).
    pub stride: usize,
    pub heads: usize,
    pub extent: usize,
    /// Keys and values `[kv_heads, held, hd]`, any strides, the T rows' own included.
    pub keys: &'a Tensor,
    pub values: &'a Tensor,
    /// Row 0's position counted from the first key held.
    pub pos0: usize,
    pub rows: usize,
    pub window: Option<usize>,
}

impl AttnRow {
    fn rows_pipe(&self, dev: &candle_core::CudaDevice) -> Result<&Pipe> {
        if let Some((_, p)) = self.rows.get() {
            return Ok(p);
        }
        let names = llvq_cuda::bodies::ROWS_SOURCES
            .iter()
            .find(|(f, _)| *f == "ink_scores.cu")
            .map(|(_, n)| *n)
            .expect("ink_scores.cu is a rows source");
        let bodies = llvq_cuda::bodies::kernel_bodies(SRC_CUDA, names).map_err(candle_core::Error::msg)?;
        let define = format!("#define ATTN_TG {TG}u\n");
        let src = llvq_cuda::gpu::KernelSource::new(&[define.as_str(), bodies.as_str(), SRC_ROWS_CUDA]);
        println!("NVRTC scores rows unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let pipe = module.func("attn_rows").map_err(candle_core::Error::msg)?;
        Ok(&self.rows.get_or_init(|| (module, pipe)).1)
    }

    /// The attention outputs of T rows: `[T * out_stride]` and `out_stride`,
    /// row t's `heads * hd` outputs at `t * out_stride` (its score scratch after them).
    pub fn forward_rows(&self, x: &RowsInputs) -> Result<(Tensor, usize)> {
        let candle_core::Device::Cuda(dev) = x.q.device() else { candle_core::bail!("attn_rows wants a CUDA device") };
        let (nkv, held, hd) = x.keys.dims3()?;
        let (nh, t, ext) = (x.heads, x.rows, x.extent);
        if x.values.dims() != [nkv, held, hd] || hd == 0 || hd > MAX_HD || nkv == 0 || nh == 0 || nh % nkv != 0 {
            candle_core::bail!("attn_rows: keys {:?}, values {:?}, {nh} heads", x.keys.dims(), x.values.dims());
        }
        if t == 0 || t > ROWS_MAX || ext == 0 || x.pos0 + t > held || x.window == Some(0) {
            candle_core::bail!("attn_rows: {t} rows from position {} in a cache of {held}, extent {ext}", x.pos0);
        }
        let last = (t - 1) * x.stride;
        if x.q.elem_count() < last + nh * hd || x.rel.elem_count() < last + nh * ext || x.sinks.elem_count() < last + nh {
            candle_core::bail!("attn_rows: views of {}, {}, {} values for {t} rows of stride {}", x.q.elem_count(), x.rel.elem_count(), x.sinks.elem_count(), x.stride);
        }
        let (_, nvis_max) = visible(x.pos0 + t - 1, x.window);
        let out_stride = nh * hd + nh * nvis_max;
        let ks = strides(x.keys, "keys")?;
        let vs = strides(x.values, "values")?;
        let w = |v: usize| u32::try_from(v).map_err(|_| candle_core::Error::Msg(format!("attn_rows: argument {v} > u32")));
        let mut words = vec![w(nh)?, w(nkv)?, w(hd)?, w(ext)?, w(x.pos0)?, w(x.window.unwrap_or(0))?];
        for s in ks.iter().chain(vs.iter()) {
            words.push(w(*s)?);
        }
        words.push(((hd as f64).powf(-0.5) as f32).to_bits());
        for s in [x.stride, x.stride, x.stride, out_stride] {
            words.push(w(s)?);
        }
        let pipe = self.rows_pipe(dev)?;
        let op = RowsLaunch { pipe, x, words, grid: nh * t, out_elems: t * out_stride };
        Ok((x.q.apply_op1_no_bwd(&op)?, out_stride))
    }
}

struct RowsLaunch<'a> {
    pipe: &'a Pipe,
    x: &'a RowsInputs<'a>,
    words: Vec<u32>,
    grid: usize,
    out_elems: usize,
}

impl CustomOp1 for RowsLaunch<'_> {
    fn name(&self) -> &'static str {
        "inkling-attn-rows"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("attn_rows: GPU only")
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("attn_rows: the queries must be contiguous f32");
        }
        let dev = storage.device.clone();
        let stream = dev.cuda_stream();
        let bound = [
            bind("rel", self.x.rel, true)?,
            bind("sinks", self.x.sinks, true)?,
            bind("keys", self.x.keys, false)?,
            bind("values", self.x.values, false)?,
        ];
        // SAFETY: clause U of the `fused_cuda` launch contract; assumes
        // `attn_rows` writes row t's `nh * hd + nh * nvis_t` values at
        // `t * out_stride`. Row t < T - 1 leaves the scratch words past its
        // `nvis_t` unwritten; nobody reads them (`stage_out_rows` reads the
        // first `nh * hd` of each row).
        let out = unsafe { stream.alloc::<f32>(self.out_elems) }
            .map_err(|e| candle_core::Error::msg(format!("attn_rows: alloc of the output: {e}")))?;
        let mut ptrs: Vec<u64> =
            vec![storage.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * layout.start_offset() as u64];
        for b in &bound {
            let Storage::Cuda(c) = &*b.guard else { unreachable!("checked at bind") };
            ptrs.push(c.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + b.offset as u64);
        }
        ptrs.push(out.device_ptr(&stream).0);
        let cfg = LaunchConfig { grid_dim: (self.grid as u32, 1, 1), block_dim: (TG as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(self.pipe);
        for p in &ptrs {
            b.arg(p);
        }
        for w in &self.words {
            b.arg(w);
        }
        let probe = crate::inkling::probe_begin(|| stream.synchronize().is_ok());
        crate::inkling::count_launch();
        // SAFETY: L1: the six pointers of `attn_rows` (`kernels/ink_scores_rows.cu`),
        // then its seventeen words in order. L2: `bound` holds the read guards
        // past the launch, the module is on the device's stream. L3:
        // `forward_rows` checked the views hold T rows of the stride and
        // `pos0 + T <= held`; the keys' and values' strides are their layouts'.
        unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("attn_rows: {e}")))?;
        crate::inkling::probe_end(probe, "attn_rows", || stream.synchronize().is_ok());
        drop(bound);
        Ok((CudaStorage::wrap_cuda_slice(out, dev), Shape::from(self.out_elems)))
    }
}
