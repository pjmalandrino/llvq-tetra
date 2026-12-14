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
    use crate::decode::card::{CardDraw, DrawQ, PStat, PStats, RowStats, DRAW_NONE, FIXED_MAX_VOCAB, HQ_TG, PSTAT_WORDS, STATS_WORDS};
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

    // The draws on the card (`kernels/ink_sampdraw.cu`, lever `Levers::sampled_draw`): a unit of its own, so the
    // headq unit's pin does not move.
    struct SampDrawKernels {
        pstats: CudaFunction,
        draw: CudaFunction,
        _module: llvq_cuda::gpu::Cuda,
    }

    static SAMPDRAW: OnceLock<std::result::Result<SampDrawKernels, String>> = OnceLock::new();

    fn sampdraw(stream: &Arc<CudaStream>) -> Result<&'static SampDrawKernels> {
        SAMPDRAW
            .get_or_init(|| {
                let src = llvq_cuda::gpu::KernelSource::new(&[super::super::units::SAMPDRAW_CU]);
                println!("NVRTC sampdraw unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
                let module = llvq_cuda::gpu::Cuda::on_stream(stream.clone(), &src)?;
                Ok(SampDrawKernels { pstats: module.func("sd_pstats")?, draw: module.func("sd_draw")?, _module: module })
            })
            .as_ref()
            .map_err(|e| candle_core::Error::msg(format!("sampdraw unit: {e}")))
    }

    /// What the card keeps of a card-q draft for a draw there (`decode::card::FixedRow::card`): the head's projection
    /// before its softcap, the vocabulary, the softcap and the temperature the draft was drawn at.
    pub struct HeadqProj {
        pub l: Tensor,
        pub vocab: usize,
        pub cap: f64,
        pub temp: f32,
    }

    /// The logits of a rows pass as `[rows, cols]` f32 on the card.
    fn rows_f32(logits: &Tensor) -> Result<Tensor> {
        let l = logits.to_dtype(DType::F32)?;
        let l = if l.rank() == 1 { l.unsqueeze(0)? } else { l };
        l.contiguous()
    }

    /// `p`'s statistics of rows `0..xs.len()` of `logits` on the card (`sd_pstats`), `xs[i]` the token drafted after
    /// row `i` (`DRAW_NONE`: none), at `temp`: one launch, 32 bytes a row read back, and with `export` every row's
    /// integer weights (the check arm's replay).
    pub fn card_pstats(logits: &Tensor, xs: &[u32], temp: f32, export: bool) -> Result<PStats> {
        let l = rows_f32(logits)?;
        let (rows, cols) = l.dims2()?;
        if xs.is_empty() || xs.len() > rows || cols == 0 || cols >= FIXED_MAX_VOCAB {
            candle_core::bail!("sd_pstats: {} rows of a pass of {rows} rows of {cols}", xs.len());
        }
        if !(temp > 0.0 && temp.is_finite()) {
            candle_core::bail!("sd_pstats: temperature {temp}");
        }
        let stream = l.device().as_cuda_device()?.cuda_stream();
        let k = sampdraw(&stream)?;
        let (g, layout) = l.storage_and_layout();
        let Storage::Cuda(c) = &*g else { candle_core::bail!("sd_pstats: the logits are not on the CUDA device") };
        let x = c.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * layout.start_offset() as u64;
        let toks = stream.clone_htod(xs).map_err(err("sd_pstats: H2D"))?;
        let t = toks.device_ptr(&stream).0;
        let r = xs.len();
        // SAFETY: clause U of the `fused_cuda` launch contract: `sd_pstats` stores out[b * 4 .. b * 4 + 4] from thread 0
        // of every block b of the grid below, one block a row, on both of its exits.
        let mut out = unsafe { stream.alloc::<u64>(r * PSTAT_WORDS) }.map_err(err("sd_pstats: alloc"))?;
        // SAFETY: as above: under `export` every weight of every row of the grid is stored once, on the good exit; a
        // flagged row's are never read (its statistics say so).
        let mut pout = if export { Some(unsafe { stream.alloc::<u64>(r * cols) }.map_err(err("sd_pstats: alloc"))?) } else { None };
        let o = out.device_ptr_mut(&stream).0;
        let po = pout.as_mut().map_or(0u64, |b| b.device_ptr_mut(&stream).0);
        let n = cols as u32;
        let cfg = LaunchConfig { grid_dim: (r as u32, 1, 1), block_dim: (HQ_TG as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&k.pstats);
        b.arg(&x);
        b.arg(&t);
        b.arg(&o);
        b.arg(&po);
        b.arg(&n);
        b.arg(&temp);
        crate::kernel_profile::count_launch();
        // SAFETY: the launch contract of `fused_cuda`: L1, the parameters are `sd_pstats`'s (x, xs, out, pout, cols,
        // temp); L2, the read guard `g` keeps the logits alive and unwritten until the launch is queued, and `toks`
        // lives to the read below; L3, x holds rows * cols f32 (contiguous), the grid reads its first r rows, xs r u32,
        // out r * 4 u64, pout r * cols u64 or null.
        unsafe { b.launch(cfg) }.map_err(err("sd_pstats"))?;
        drop(g);
        let v = stream.clone_dtoh(&out).map_err(err("sd_pstats: D2H"))?;
        drop(toks);
        let all = match pout {
            Some(b) => Some(stream.clone_dtoh(&b).map_err(err("sd_pstats: D2H of the weights"))?.chunks(cols).map(<[u64]>::to_vec).collect()),
            None => None,
        };
        Ok((v.chunks(PSTAT_WORDS).map(PStat::from_words).collect(), all))
    }

    /// One draw on the card from row `i` of `logits` (`sd_draw`): `max(0, p - q)` normalised, `q` a card-q draft's
    /// (its projection kept by the draft, [`HeadqProj`]) or a point draft's, or `p`'s own draw; `sp` the row's total,
    /// `u53` the stream value's top 53 bits. 48 bytes read back.
    pub fn card_sample_draw(logits: &Tensor, i: usize, q: DrawQ, sp: u64, temp: f32, u53: u64) -> Result<CardDraw> {
        let l = rows_f32(logits)?;
        let (rows, cols) = l.dims2()?;
        if i >= rows || cols == 0 || cols >= FIXED_MAX_VOCAB {
            candle_core::bail!("sd_draw: row {i} of a pass of {rows} rows of {cols}");
        }
        if !(temp > 0.0 && temp.is_finite()) {
            candle_core::bail!("sd_draw: temperature {temp}");
        }
        let stream = l.device().as_cuda_device()?.cuda_stream();
        let k = sampdraw(&stream)?;
        // The draft's projection, held for the launch.
        let (proj, xq, sq, inv, capf, qtemp) = match q {
            DrawQ::None => (None, DRAW_NONE, 0u64, 0.0f32, 0.0f32, 1.0f32),
            DrawQ::Point(x) => (None, x, 0u64, 0.0, 0.0, 1.0),
            DrawQ::Fixed { total, row } => {
                let h = row
                    .card()
                    .and_then(|a| a.downcast_ref::<HeadqProj>())
                    .ok_or_else(|| candle_core::Error::msg("sd_draw: a card-q draft whose projection was not kept on the card"))?;
                if h.vocab != cols {
                    candle_core::bail!("sd_draw: a draft over {} tokens against rows of {cols}", h.vocab);
                }
                let lq = h.l.to_dtype(DType::F32)?.flatten_all()?.contiguous()?;
                if lq.elem_count() < cols {
                    candle_core::bail!("sd_draw: a projection of {} values for {cols} tokens", lq.elem_count());
                }
                (Some(lq), DRAW_NONE, total, (1.0f64 / h.cap) as f32, h.cap as f32, h.temp)
            }
        };
        let (g, layout) = l.storage_and_layout();
        let Storage::Cuda(c) = &*g else { candle_core::bail!("sd_draw: the logits are not on the CUDA device") };
        let p = c.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * (layout.start_offset() + i * cols) as u64;
        let qg = proj.as_ref().map(|t| t.storage_and_layout());
        let lp = match &qg {
            Some((gq, lay)) => {
                let Storage::Cuda(cq) = &**gq else { candle_core::bail!("sd_draw: the projection is not on the CUDA device") };
                cq.as_cuda_slice::<f32>()?.device_ptr(&stream).0 + 4 * lay.start_offset() as u64
            }
            None => 0u64,
        };
        // SAFETY: clause U of the `fused_cuda` launch contract: `sd_draw` stores out[0..6] from thread 0 on its three
        // early exits, else out[2], out[3], out[5] from thread 0 and out[0], out[1], out[4] from the one thread whose
        // chunk holds the target (the target is under the total, so one chunk holds it).
        let mut out = unsafe { stream.alloc::<u64>(6) }.map_err(err("sd_draw: alloc"))?;
        let o = out.device_ptr_mut(&stream).0;
        let n = cols as u32;
        let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (HQ_TG as u32, 1, 1), shared_mem_bytes: 0 };
        let mut b = stream.launch_builder(&k.draw);
        b.arg(&p);
        b.arg(&lp);
        b.arg(&o);
        b.arg(&n);
        b.arg(&temp);
        b.arg(&inv);
        b.arg(&capf);
        b.arg(&qtemp);
        b.arg(&xq);
        b.arg(&sp);
        b.arg(&sq);
        b.arg(&u53);
        crate::kernel_profile::count_launch();
        // SAFETY: the launch contract of `fused_cuda`: L1, the parameters are `sd_draw`'s (p, l, out, n, temp,
        // inv_cap, cap, qtemp, xq, sp, sq, u53); L2, the read guards `g` and `qg` keep the row and the projection
        // alive and unwritten until the launch is queued; L3, p holds n f32 (row i of a contiguous [rows, n]), l n f32
        // or null (checked above), out 6 u64.
        unsafe { b.launch(cfg) }.map_err(err("sd_draw"))?;
        drop(qg);
        drop(g);
        let v = stream.clone_dtoh(&out).map_err(err("sd_draw: D2H"))?;
        Ok(CardDraw::from_words(&v))
    }
}

#[cfg(llvq_cuda)]
pub use device::{card_draw, card_pstats, card_row_stats, card_sample_draw, HeadqProj};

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

    /// The draws unit computes its twins' arithmetic: each clause of [`crate::decode::card::p_weights_twin`],
    /// [`crate::decode::card::resid_weight`] and [`crate::decode::card::draw_twin`] has its line in the unit, its
    /// constants are the twins', and its softcap and weight are the headq unit's own lines, so the draft's weights it
    /// recomputes are `hq_draw`'s, bit for bit (the totals are checked on the card besides).
    #[test]
    fn the_sampdraw_kernel_computes_the_twins_arithmetic() {
        use crate::decode::card::{DRAW_NONE, PSTAT_WORDS, RESID_SHIFT};
        let k = super::super::units::SAMPDRAW_CU;
        let h = super::super::units::HEADQ_CU;
        for line in [
            "#define SD_TG 1024u",
            "#define SD_SCALE 17179869184.0f",
            "#define SD_RSCALE 4503599627370496.0",
            "#define SD_NONE 0xFFFFFFFFu",
            "const double r = __dsub_rn(__ddiv_rn((double)p, (double)sp), q);",
            "return r > 0.0 ? __double2ull_rn(__dmul_rn(r, SD_RSCALE)) : 0ull;",
            "const u64 r = __umul64hi(u53 << 11, total);",
            "if (excl <= r && r < excl + sum) {",
            "if (acc > r) {",
            "const u32 chunk = (n + SD_TG - 1u) / SD_TG;",
            "if (psum != sp || (l != 0 && qsum != sq)) {",
            "o[2] = tok < cols ? sd_weight(row[tok], m, temp) : 0ull;",
        ] {
            assert!(k.contains(line), "ink_sampdraw.cu: no line {line:?}");
        }
        let q = "const double q = l != 0 ? __ddiv_rn((double)sd_weight(sd_cap(l[i], inv_cap, cap), mq, qtemp), dsq) : (i == xq ? 1.0 : 0.0);";
        assert_eq!(k.matches(q).count(), 2, "the residual's q, in the sum and in the scan");
        for (ours, theirs) in [
            ("return __fmaf_rn(tanhf(__fmaf_rn(l, inv_cap, 0.0f)), cap, 0.0f);", "return __fmaf_rn(tanhf(__fmaf_rn(l, inv_cap, 0.0f)), cap, 0.0f);"),
            ("const float w = expf(__fdiv_rn(__fsub_rn(c, m), temp));", "const float w = expf(__fdiv_rn(__fsub_rn(c, m), temp));"),
            ("return __float2ull_rn(__fmul_rn(w, SD_SCALE));", "return __float2ull_rn(__fmul_rn(w, HQ_SCALE));"),
        ] {
            assert!(k.contains(ours) && h.contains(theirs), "{ours}");
        }
        assert_eq!((DRAW_NONE, PSTAT_WORDS, HQ_TG), (0xFFFF_FFFF, 4, 1024));
        assert_eq!(4503599627370496.0f64, 2f64.powi(RESID_SHIFT));
    }

    /// The unit's text, pinned: a change to the kernel fails here first.
    #[test]
    fn the_headq_unit_is_pinned() {
        let got = llvq_artifact::sha256::sha256_hex(super::super::units::HEADQ_CU.as_bytes());
        assert!(got.starts_with("91ee1858"), "headq unit: sha256 {got}");
    }
}
