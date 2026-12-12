//! The kernels of lever `fused` of the block drafter (`kernels/ink_draft.cu`, [`super::draft::DraftLever::Fused`]):
//! each replaces a chain of candle ops of [`super::draft`] between two cuBLAS products and computes its values
//! (the host replay `llvq-cuda/tests/ink_draft_matches_candle.rs` compares the bytes). Its own NVRTC unit: nothing
//! of the served units moves when it is compiled.

use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CudaStorage, CustomOp1, DType, Device, Layout, Result, Shape, Storage, Tensor};

const INK_DRAFT_CU: &str = include_str!("../../kernels/ink_draft.cu");

/// candle's reduction block for a row of `n` (`reduce.cu`'s launch): `min(1024, n)` rounded up to a power of two.
pub fn reduce_block(n: usize) -> u32 {
    n.min(1024).next_power_of_two() as u32
}

/// The compiled unit.
pub struct DraftKernels {
    add_rms: CudaFunction,
    qkv: CudaFunction,
    softmax: CudaFunction,
    rnn_in: CudaFunction,
    bias: CudaFunction,
    gate: CudaFunction,
    out: CudaFunction,
    pick: CudaFunction,
    /// The pick's scratch row (the softcapped logits), grown to the largest vocabulary seen.
    scratch: std::sync::Mutex<Option<(CudaSlice<f32>, usize)>>,
    /// The sha256 of the text NVRTC compiled.
    pub sha256: String,
    _module: llvq_cuda::gpu::Cuda,
}

impl DraftKernels {
    /// Compile `ink_draft.cu` on the stream of `dev`.
    pub fn new(dev: &Device) -> Result<Self> {
        let cuda = dev.as_cuda_device()?;
        let src = llvq_cuda::gpu::KernelSource::new(&[INK_DRAFT_CU]);
        println!("NVRTC draft unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(cuda.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        Ok(Self {
            add_rms: f("dr_add_rms")?,
            qkv: f("dr_qkv")?,
            softmax: f("dr_softmax")?,
            rnn_in: f("dr_rnn_in")?,
            bias: f("dr_bias")?,
            gate: f("dr_gate")?,
            out: f("dr_out")?,
            pick: f("dr_pick")?,
            scratch: std::sync::Mutex::new(None),
            sha256: src.sha256,
            _module: module,
        })
    }

    /// `h' = h + d` (when `d`) and the RMS norm of `h'` by `w` (f32), rows of `h` `[R, n]` in BF16: `(h', y)`.
    pub fn add_rms(&self, h: &Tensor, d: Option<&Tensor>, w: &Tensor, eps: f64) -> Result<(Tensor, Tensor)> {
        let (rows, n) = h.dims2()?;
        let others = vec![d.unwrap_or(h), w];
        let words = vec![n as u32, rows as u32, d.is_some() as u32, ((1.0f64 / n as f64) as f32).to_bits(), (eps as f32).to_bits()];
        let o = run(h, DLaunch::new("dr_add_rms", &self.add_rms, rows as u32, reduce_block(n), others, words, DType::BF16, (2, rows, n)))?;
        Ok((o.get(0)?, o.get(1)?))
    }

    /// Queries `[t, nh*hd]`, keys and values `[t, kvh*hd]` (BF16) normed by `qw`, `kw` and rotated by the tables
    /// `cos`, `sin` `[t, hd/2]`: `q' [nh, t, hd]`, `k' [kvh, t, hd]`, `v' [kvh, t, hd]`.
    #[allow(clippy::too_many_arguments)]
    pub fn qkv(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        qw: &Tensor,
        kw: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        (nh, kvh, hd): (usize, usize, usize),
        eps: f64,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let t = q.dim(0)?;
        if !hd.is_power_of_two() || !(32..=1024).contains(&hd) {
            candle_core::bail!("dr_qkv: head of {hd}, the kernel takes a power of two from 32 to 1024");
        }
        let others = vec![k, v, qw, kw, cos, sin];
        let words = vec![nh as u32, kvh as u32, hd as u32, t as u32, ((1.0f64 / hd as f64) as f32).to_bits(), (eps as f32).to_bits()];
        let grid = ((nh + 2 * kvh) * t) as u32;
        let o = run(q, DLaunch::new("dr_qkv", &self.qkv, grid, hd as u32, others, words, DType::BF16, ((nh + 2 * kvh) * t * hd,)))?;
        let q = o.narrow(0, 0, nh * t * hd)?.reshape((nh, t, hd))?;
        let k = o.narrow(0, nh * t * hd, kvh * t * hd)?.reshape((kvh, t, hd))?;
        let v = o.narrow(0, (nh + kvh) * t * hd, kvh * t * hd)?.reshape((kvh, t, hd))?;
        Ok((q, k, v))
    }

    /// The attention weights from the scores `s` (BF16, last dimension the keys): `s * mul` in BF16, softmax in
    /// f32, back to BF16. `mul` is the scale as candle casts it to BF16.
    pub fn softmax(&self, s: &Tensor, mul: f32) -> Result<Tensor> {
        let dims = s.dims().to_vec();
        let n = *dims.last().expect("rank >= 1");
        let rows = s.elem_count() / n;
        let o = run(s, DLaunch::new("dr_softmax", &self.softmax, rows as u32, 32, vec![], vec![n as u32, mul.to_bits()], DType::BF16, dims))?;
        Ok(o)
    }

    /// `cat([state, w1[prev], row, f_rnn], 1)`, `[1, 2r + 2H]` in BF16.
    pub fn rnn_in(&self, state: &Tensor, w1: &Tensor, prev: u32, row: &Tensor, frnn: &Tensor) -> Result<Tensor> {
        let (vocab, r) = w1.dims2()?;
        let hh = row.elem_count();
        if prev as usize >= vocab {
            candle_core::bail!("dr_rnn_in: token {prev} past the {vocab} rows of w1");
        }
        let n = 2 * r + 2 * hh;
        let words = vec![r as u32, hh as u32, prev];
        run(state, DLaunch::new("dr_rnn_in", &self.rnn_in, n.div_ceil(256) as u32, 256, vec![w1, row, frnn], words, DType::BF16, (1, n)))
    }

    /// `p + b` (BF16, the bias broadcast over one row).
    pub fn bias(&self, p: &Tensor, b: &Tensor) -> Result<Tensor> {
        let n = p.elem_count();
        let dims = p.dims().to_vec();
        run(p, DLaunch::new("dr_bias", &self.bias, n.div_ceil(256) as u32, 256, vec![b], vec![n as u32], DType::BF16, dims))
    }

    /// From the biased projection `pb [1, 3r]` and its sigmoid `g [1, r]`: `(state', o)`, each `[1, r]`.
    pub fn gate(&self, pb: &Tensor, g: &Tensor, state: &Tensor) -> Result<(Tensor, Tensor)> {
        let r = state.elem_count();
        let o = run(pb, DLaunch::new("dr_gate", &self.gate, r.div_ceil(256) as u32, 256, vec![g, state], vec![r as u32], DType::BF16, (2, 1, r)))?;
        Ok((o.get(0)?, o.get(1)?))
    }

    /// `f32(row + (delta + hob))`, `[1, H]`.
    pub fn out(&self, delta: &Tensor, hob: &Tensor, row: &Tensor) -> Result<Tensor> {
        let n = delta.elem_count();
        run(delta, DLaunch::new("dr_out", &self.out, n.div_ceil(256) as u32, 256, vec![hob, row], vec![n as u32], DType::F32, (1, n)))
    }

    /// The draft and `sum(exp(c - max c))` of the softcapped first `n` logits of `l` (f32, padded rows past `n`
    /// allowed), read to the host: the token and the drafter's probability `1 / sum`.
    pub fn pick(&self, l: &Tensor, n: usize, cap: f64) -> Result<(u32, f32)> {
        if l.elem_count() < n || n < 1024 {
            candle_core::bail!("dr_pick: {} logits for a vocabulary of {n} (at least 1,024)", l.elem_count());
        }
        let l = l.flatten_all()?;
        let stream = l.device().as_cuda_device()?.cuda_stream();
        let mut scratch = self.scratch.lock().expect("draft pick scratch");
        if scratch.as_ref().is_none_or(|(_, len)| *len < n) {
            // SAFETY: clause U of the `fused_cuda` launch contract: `dr_pick` writes element i of its scratch row
            // before it reads it, for every i below n, in the same thread.
            let s = unsafe { stream.alloc::<f32>(n) }.map_err(|e| candle_core::Error::msg(format!("dr_pick: alloc of the scratch: {e}")))?;
            *scratch = Some((s, n));
        }
        let c = scratch.as_ref().expect("allocated above").0.device_ptr(&stream).0;
        let words = vec![n as u32, ((1.0f64 / cap) as f32).to_bits(), (cap as f32).to_bits()];
        let mut op = DLaunch::new("dr_pick", &self.pick, 1, 1024, vec![], words, DType::F32, (2,));
        op.raw.push(c);
        // two floats: the read below copies 8 bytes, not a vocabulary row
        let v = run(&l, op)?.to_vec1::<f32>()?;
        Ok((v[0] as u32, 1.0 / v[1]))
    }
}

fn run(primary: &Tensor, op: DLaunch) -> Result<Tensor> {
    primary.apply_op1_no_bwd(&op)
}

/// One launch of an `ink_draft.cu` kernel as a candle op: the parameters are the primary tensor, `others` in
/// order, the device addresses of `raw`, the output, then `words` (each a 4-byte scalar, `u32` or the bits of an
/// `f32`).
struct DLaunch<'a> {
    name: &'static str,
    f: &'a CudaFunction,
    grid: u32,
    block: u32,
    others: Vec<&'a Tensor>,
    raw: Vec<u64>,
    words: Vec<u32>,
    out_dtype: DType,
    out_shape: Shape,
}

impl<'a> DLaunch<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: &'static str,
        f: &'a CudaFunction,
        grid: u32,
        block: u32,
        others: Vec<&'a Tensor>,
        words: Vec<u32>,
        out_dtype: DType,
        out_shape: impl Into<Shape>,
    ) -> Self {
        Self { name, f, grid, block, others, raw: vec![], words, out_dtype, out_shape: out_shape.into() }
    }
}

/// The device address of a contiguous tensor's first element.
fn address(name: &str, c: &CudaStorage, l: &Layout) -> Result<u64> {
    if !l.is_contiguous() {
        candle_core::bail!("{name}: an input is not contiguous");
    }
    let stream = c.device.cuda_stream();
    let off = l.start_offset() as u64;
    Ok(match c.dtype() {
        DType::BF16 => c.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0 + 2 * off,
        DType::F32 => c.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * off,
        DType::U32 => c.as_cuda_slice::<u32>()?.device_ptr(&stream).0 + 4 * off,
        d => candle_core::bail!("{name}: an input of {d:?}"),
    })
}

impl CustomOp1 for DLaunch<'_> {
    fn name(&self) -> &'static str {
        self.name
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("{}: a CUDA kernel; its CPU reference is the candle path of inkling::draft", self.name)
    }

    fn cuda_fwd(&self, storage: &CudaStorage, layout: &Layout) -> Result<(CudaStorage, Shape)> {
        let dev = storage.device.clone();
        let stream = dev.cuda_stream();
        let mut ptrs = vec![address(self.name, storage, layout)?];
        let guards: Vec<_> = self.others.iter().map(|t| t.storage_and_layout()).collect();
        for (g, l) in &guards {
            let Storage::Cuda(c) = &**g else { candle_core::bail!("{}: an input is not on the CUDA device", self.name) };
            ptrs.push(address(self.name, c, l)?);
        }
        ptrs.extend_from_slice(&self.raw);
        let elems = self.out_shape.elem_count();
        let alloc_err = |e| candle_core::Error::msg(format!("{}: alloc of the output: {e}", self.name));
        // SAFETY: clause U of the `fused_cuda` launch contract: each `ink_draft.cu` kernel stores every element of
        // its output for the grid this op launches (`dr_add_rms` both halves of every row, `dr_qkv` every head
        // and row, `dr_pick` the two results and the n softcapped values; the element-wise kernels every index
        // below n); the host replay counts the words left at the poison.
        let out = match self.out_dtype {
            DType::BF16 => CudaStorage::wrap_cuda_slice(unsafe { stream.alloc::<half::bf16>(elems) }.map_err(alloc_err)?, dev.clone()),
            DType::F32 => CudaStorage::wrap_cuda_slice(unsafe { stream.alloc::<f32>(elems) }.map_err(alloc_err)?, dev.clone()),
            d => candle_core::bail!("{}: an output of {d:?}", self.name),
        };
        ptrs.push(address(self.name, &out, &Layout::contiguous(self.out_shape.clone()))?);
        let cfg = LaunchConfig { grid_dim: (self.grid, 1, 1), block_dim: (self.block, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(self.f);
        for p in &ptrs {
            b.arg(p);
        }
        for w in &self.words {
            b.arg(w);
        }
        let probe = super::probe_begin(|| stream.synchronize().is_ok());
        super::count_launch();
        // SAFETY: the launch contract of `fused_cuda`: L1, the kernel's parameters are its pointers (the primary
        // tensor, `others` in order, the output) then its 4-byte scalars, as each `DraftKernels` method builds
        // them against the signature in `ink_draft.cu`; L2, the read guards in `guards` keep the inputs alive and
        // unwritten until the launch is queued on the one stream; L3, each method passes the element counts of
        // its tensors (checked by their dims there), and every kernel reads inside them.
        unsafe { b.launch(cfg) }.map_err(|e| candle_core::Error::msg(format!("{}: {e}", self.name)))?;
        super::probe_end(probe, self.name, || stream.synchronize().is_ok());
        drop(guards);
        Ok((out, self.out_shape.clone()))
    }
}
