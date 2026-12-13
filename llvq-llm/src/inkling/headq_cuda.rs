//! Speculative sampling's work on the card (`kernels/ink_headq.cu`), behind two levers off by default
//! ([`super::Levers::sampled_head_q`], [`super::Levers::sampled_row_p`]; `llvq serve --sampled-head-q`,
//! `--sampled-row-p`). Its own NVRTC unit: nothing of the served units moves when it is compiled.
//!
//! - [`card_draw`]: the head's `q` as integer weights and one draw from it, 40 bytes read back instead of a row of
//!   200,058 f32 and the host's softmax. The method and its host replay are [`crate::decode::card`].
//! - [`card_row_stats`]: the statistics of a rows pass's drafted rows in one launch, 88 bytes a row read back, from
//!   which the host decides most acceptance tests without the row ([`crate::decode::card::bounds`]).
//!
//! The kernels run on a card only: the card job's `check` arms are their test against the host replays.

#[cfg(llvq_cuda)]
mod device {
    use crate::decode::card::{RowStats, FIXED_MAX_VOCAB, HQ_TG, STATS_WORDS};
    use candle_core::cuda_backend::cudarc::driver::{CudaFunction, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
    use candle_core::{DType, Result, Storage, Tensor};
    use std::sync::{Arc, OnceLock};

    struct HeadqKernels {
        draw: CudaFunction,
        stats: CudaFunction,
        _module: llvq_cuda::gpu::Cuda,
    }

    // One device a process, as the pick unit: the module is bound to the stream of the first call, and a compile error
    // stays for the process.
    static HEADQ: OnceLock<std::result::Result<HeadqKernels, String>> = OnceLock::new();

    fn kernels(stream: &Arc<CudaStream>) -> Result<&'static HeadqKernels> {
        HEADQ
            .get_or_init(|| {
                let src = llvq_cuda::gpu::KernelSource::new(&[super::super::units::HEADQ_CU]);
                println!("NVRTC headq unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
                let module = llvq_cuda::gpu::Cuda::on_stream(stream.clone(), &src)?;
                Ok(HeadqKernels { draw: module.func("hq_draw")?, stats: module.func("hq_rowstats")?, _module: module })
            })
            .as_ref()
            .map_err(|e| candle_core::Error::msg(format!("headq unit: {e}")))
    }

    fn err(what: &str) -> impl Fn(candle_core::cuda_backend::cudarc::driver::DriverError) -> candle_core::Error + '_ {
        move |e| candle_core::Error::msg(format!("{what}: {e}"))
    }

    /// The draw of [`crate::decode::card`] on the card: `l` the head's projection before its softcap (`[1, >= n]`),
    /// `n` the vocabulary, `cap` the softcap, `temp` the temperature, `u53` the stream value's top 53 bits. Returns
    /// (token, W of the token, total, largest W, flag), and every W when `export`.
    pub fn card_draw(l: &Tensor, n: usize, cap: f64, temp: f32, u53: u64, export: bool) -> Result<([u64; 5], Option<Vec<u64>>)> {
        let l = l.to_dtype(DType::F32)?.flatten_all()?.contiguous()?;
        if n == 0 || n >= FIXED_MAX_VOCAB || l.elem_count() < n {
            candle_core::bail!("hq_draw: {} logits for a vocabulary of {n} (1 to {})", l.elem_count(), FIXED_MAX_VOCAB - 1);
        }
        if !(temp > 0.0 && temp.is_finite()) {
            candle_core::bail!("hq_draw: temperature {temp}");
        }
        let stream = l.device().as_cuda_device()?.cuda_stream();
        let k = kernels(&stream)?;
        let (g, layout) = l.storage_and_layout();
        let Storage::Cuda(c) = &*g else { candle_core::bail!("hq_draw: the projection is not on the CUDA device") };
        let x = c.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * layout.start_offset() as u64;
        // SAFETY: clause U of the `fused_cuda` launch contract: `hq_draw` stores out[2..5] from thread 0 and out[0..2]
        // from the one thread whose chunk holds the target (or out[0..5] from thread 0 on a NaN), every word below.
        let mut out = unsafe { stream.alloc::<u64>(5) }.map_err(err("hq_draw: alloc"))?;
        // SAFETY: as above: under `export` every W, i in 0..n, is stored once by the thread of its chunk.
        let mut wout = if export { Some(unsafe { stream.alloc::<u64>(n) }.map_err(err("hq_draw: alloc"))?) } else { None };
        let o = out.device_ptr_mut(&stream).0;
        let w = wout.as_mut().map_or(0u64, |b| b.device_ptr_mut(&stream).0);
        let (nn, inv, capf) = (n as u32, (1.0f64 / cap) as f32, cap as f32);
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (HQ_TG as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&k.draw);
        b.arg(&x);
        b.arg(&o);
        b.arg(&w);
        b.arg(&nn);
        b.arg(&inv);
        b.arg(&capf);
        b.arg(&temp);
        b.arg(&u53);
        crate::kernel_profile::count_launch();
        // SAFETY: the launch contract of `fused_cuda`: L1, the parameters are `hq_draw`'s (l, out, wout, n, inv_cap,
        // cap, temp, u53); L2, the read guard `g` keeps the projection alive and unwritten until the launch is queued
        // on its stream; L3, l holds at least n f32 (checked above), out 5 u64 and wout n u64 or null.
        unsafe { b.launch(cfg) }.map_err(err("hq_draw"))?;
        drop(g);
        let v = stream.clone_dtoh(&out).map_err(err("hq_draw: D2H"))?;
        let words = [v[0], v[1], v[2], v[3], v[4]];
        let all = match wout {
            Some(b) => Some(stream.clone_dtoh(&b).map_err(err("hq_draw: D2H of the weights"))?),
            None => None,
        };
        Ok((words, all))
    }

    /// The statistics of rows `0..xs.len()` of `logits` (`[T, vocab]` or `[vocab]`, on a CUDA device), `xs[i]` the
    /// token drafted after row `i`, at `temp`: one launch, one read of 88 bytes a row.
    pub fn card_row_stats(logits: &Tensor, xs: &[u32], temp: f32) -> Result<Vec<RowStats>> {
        let l = logits.to_dtype(DType::F32)?;
        let l = if l.rank() == 1 { l.unsqueeze(0)? } else { l };
        let l = l.contiguous()?;
        let (rows, cols) = l.dims2()?;
        if xs.is_empty() || xs.len() > rows || cols == 0 || cols > u32::MAX as usize {
            candle_core::bail!("hq_rowstats: {} drafted rows of a pass of {rows} rows of {cols}", xs.len());
        }
        let stream = l.device().as_cuda_device()?.cuda_stream();
        let k = kernels(&stream)?;
        let (g, layout) = l.storage_and_layout();
        let Storage::Cuda(c) = &*g else { candle_core::bail!("hq_rowstats: the logits are not on the CUDA device") };
        let x = c.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * layout.start_offset() as u64;
        let toks = stream.clone_htod(xs).map_err(err("hq_rowstats: H2D"))?;
        let t = toks.device_ptr(&stream).0;
        let r = xs.len();
        // SAFETY: clause U of the `fused_cuda` launch contract: `hq_rowstats` stores out[b * 11 .. b * 11 + 11] from
        // thread 0 of every block b of the grid below, one block a row, on each of its three exits.
        let mut out = unsafe { stream.alloc::<f64>(r * STATS_WORDS) }.map_err(err("hq_rowstats: alloc"))?;
        let o = out.device_ptr_mut(&stream).0;
        let n = cols as u32;
        let cfg = LaunchConfig { grid_dim: (r as u32, 1, 1), block_dim: (HQ_TG as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&k.stats);
        b.arg(&x);
        b.arg(&t);
        b.arg(&o);
        b.arg(&n);
        b.arg(&temp);
        crate::kernel_profile::count_launch();
        // SAFETY: the launch contract of `fused_cuda`: L1, the parameters are `hq_rowstats`'s (x, xs, out, cols,
        // temp); L2, the read guard `g` keeps the logits alive and unwritten until the launch is queued, and `toks`
        // lives to the read below; L3, x holds rows * cols f32 (contiguous, checked by `dims2`), the grid reads its
        // first r rows, xs r u32, out r * 11 f64.
        unsafe { b.launch(cfg) }.map_err(err("hq_rowstats"))?;
        drop(g);
        let v = stream.clone_dtoh(&out).map_err(err("hq_rowstats: D2H"))?;
        drop(toks);
        Ok(v.chunks(STATS_WORDS).map(RowStats::from_words).collect())
    }
}

#[cfg(llvq_cuda)]
pub use device::{card_draw, card_row_stats};

#[cfg(test)]
mod tests {
    use crate::decode::card::{h_of, row_stats_twin, HQ_TG, STATS_WORDS};

    /// The unit computes its replays' arithmetic: each clause of [`crate::decode::card::fixed_weight`],
    /// [`crate::decode::card::fixed_target`], [`crate::decode::card::fixed_draw`] and
    /// [`crate::decode::card::row_stats_twin`] has its line in the unit, and the unit's constants are the replays'.
    #[test]
    fn the_kernel_computes_the_replays_arithmetic() {
        let k = super::super::units::HEADQ_CU;
        for line in [
            "#define HQ_TG 1024u",
            "#define HQ_STATS 11u",
            "#define HQ_SCALE 17179869184.0f",
            "const float w = expf(__fdiv_rn(__fsub_rn(c, m), temp));",
            "return __float2ull_rn(__fmul_rn(w, HQ_SCALE));",
            "const u32 chunk = (n + HQ_TG - 1u) / HQ_TG;",
            "const u64 r = __umul64hi(u53 << 11, total);",
            "if (excl <= r && r < excl + sum) {",
            "if (acc > r) {",
            "frexp(__dmul_rn(s, 1.0 + 0.0009765625), &e);",
            "const double h = ldexp(1.0, e - 24);",
            "bt = __dadd_rn(bt, fmin(v, h));",
            "const double tlo = __dsub_rn(__dmul_rn(s, 1.0 - k18), __dmul_rn(bt, 1.0 + k18));",
            "const double thr = __dmul_rn(vx, 1.0 - 1.0 / 131072.0);",
            "bacc = __dadd_rn(bacc, fmin(__dmul_rn(__ddiv_rn(v, tlo), 1.0 + k18), half));",
            "if (v >= thr) g = __dadd_rn(g, v);",
        ] {
            assert!(k.contains(line), "ink_headq.cu: no line {line:?}");
        }
        assert_eq!((HQ_TG, STATS_WORDS), (1024, 11));
        assert_eq!(17179869184.0f32, (1u64 << crate::decode::card::FIXED_SHIFT) as f32);
        assert_eq!(1.0 + 0.0009765625, 1.0 + 2f64.powi(-10));
        // The twin's h is the unit's frexp and ldexp.
        assert_eq!(h_of(3.0), 2f64.powi(2 - 24));
        let st = row_stats_twin(&[0.0, -1.0], 1, 1.0, &|_, a| a.exp());
        assert_eq!(st.n, 2);
    }

    /// The unit's text, pinned: a change to the kernel fails here first.
    #[test]
    fn the_headq_unit_is_pinned() {
        let got = llvq_artifact::sha256::sha256_hex(super::super::units::HEADQ_CU.as_bytes());
        assert!(got.starts_with("91ee1858"), "headq unit: sha256 {got}");
    }
}
