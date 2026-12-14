//! The dense attention launches of T decoded rows (stage fT of the draft
//! route on CUDA): `kernels/ink_attn_rows.cu` after `ink_attn.cu`, in a unit
//! of its own built on first use. The products and the output projection
//! read each BF16 weight row once for the T rows; each row's values are those
//! of the one-row launches, bit for bit, on the host replay
//! (`llvq-cuda/tests/ink_rows_matches_served.rs`). The key and value rings
//! are read, not moved: [`AttnDense::kv_commit`] moves them past the rows a
//! caller accepts.

use candle_core::{Device, Result, Shape, Tensor};

use super::{tau_of, Arg, AttnDense, AttnDenseWeights, KvRing, KvRings, Launch, Pipe, Words, CLIP_EPS, FIN_TG, MV_TG, Q8_MAX_DIN, QUAD_ROWS, QUAD_TG, SRC_CUDA, SRC_Q8_CUDA};

/// Rows a call holds, `ROWS_MAX` of `ink_attn_rows.cu` and `Q8_ROWS_MAX` of `ink_attn_rows_q8.cu` (checked at
/// compile time against this value).
use crate::inkling::levers::{AttnRowsForm, Levers};
use crate::inkling::units::{attn, AttnUnit};
use crate::fused::rows_unit;
use crate::inkling::{ROWS16, ROWS_MAX};

use crate::inkling::units::ATTN_ROWS_Q8_CU as SRC_ROWS_Q8_CUDA;

/// The functions of `ink_attn_rows.cu`, compiled for one device.
pub struct AttnRowsKernels {
    products: Pipe,
    finish: Pipe,
    out: Pipe,
    commit: Pipe,
    pack: Pipe,
    products_w: Pipe,
    out_w: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// The functions of `ink_attn_rows_q8.cu`, compiled for one device.
pub struct AttnRowsQ8Kernels {
    products: Pipe,
    out: Pipe,
    products_w: Pipe,
    out_w: Pipe,
    products_d: Pipe,
    out_d: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// The folded output projections of `ink_attn_rows_fold.cu` (lead D), compiled for one device.
pub struct AttnRowsFoldKernels {
    out_wg: Pipe,
    out_q8wg: Pipe,
    out_q8dg: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// Whether `t` starts on 16 bytes on the device, as the 16-byte loads of the wide forms read it unpacked.
fn on_16_bytes(t: &Tensor) -> Result<bool> {
    let Device::Cuda(dev) = t.device() else { return Ok(false) };
    if !t.is_contiguous() || t.dtype() != candle_core::DType::F32 {
        return Ok(false);
    }
    Ok(crate::inkling::commit_cuda::src_at(t, &dev.cuda_stream())?.addr.is_multiple_of(16))
}

/// What [`AttnDense::stage_in_rows`] returns: the products and the finished
/// rows, flat.
pub struct StageInRows {
    /// `[T * rows]`: row t's products at `t * rows`, what the commits read.
    pub p: Tensor,
    /// `[T * out]`: row t's query, key, value, relative logits, sinks and
    /// gate at `t * out` (`out` = [`Self::stride`]).
    pub o: Tensor,
    pub t: usize,
    rows: usize,
    out: usize,
    oo_k: usize,
    oo_v: usize,
    oo_rel: usize,
    oo_s: usize,
    oo_g: usize,
    kv: (usize, usize),
}

impl StageInRows {
    /// Values a row of [`Self::o`] holds.
    pub fn stride(&self) -> usize {
        self.out
    }

    /// The keys `[kv_heads, T, head_dim]`, as `SlotCache::append_kv` takes them.
    pub fn k(&self) -> Result<Tensor> {
        let (nkv, hd) = self.kv;
        self.o.reshape((self.t, self.out))?.narrow(1, self.oo_k, nkv * hd)?.reshape((self.t, nkv, hd))?.transpose(0, 1)
    }

    /// The values `[kv_heads, T, head_dim]`.
    pub fn v(&self) -> Result<Tensor> {
        let (nkv, hd) = self.kv;
        self.o.reshape((self.t, self.out))?.narrow(1, self.oo_v, nkv * hd)?.reshape((self.t, nkv, hd))?.transpose(0, 1)
    }

    /// `[T * out - off]` from `off`: the view whose row t starts at `t * out`.
    fn from(&self, off: usize) -> Result<Tensor> {
        self.o.narrow(0, off, self.o.elem_count() - off)
    }

    /// The queries' view (offset 0), the relative logits', the sinks'.
    pub fn q_rel_sinks(&self) -> Result<(Tensor, Tensor, Tensor)> {
        Ok((self.from(0)?, self.from(self.oo_rel)?, self.from(self.oo_s)?))
    }

    /// Products a row of [`Self::p`] holds.
    pub fn rows(&self) -> usize {
        self.rows
    }
}

impl AttnDense {
    /// Compile `ink_attn_rows.cu` after `ink_attn.cu`, once: the 8-row unit for a call of `t` rows up to
    /// [`ROWS_MAX`], so every pass the measured bound allows runs the kernels it ran; the 16-row unit
    /// ([`AttnUnit::Rows16`]) for 9 to [`ROWS16`].
    pub fn rows_kernels(&self, device: &Device, t: usize) -> Result<&AttnRowsKernels> {
        let (cell, unit, tag) = if rows_unit(t) == ROWS_MAX { (&self.rows, AttnUnit::Rows, "") } else { (&self.rows16, AttnUnit::Rows16, " 16") };
        if let Some(k) = cell.get() {
            return Ok(k);
        }
        let Device::Cuda(dev) = device else { candle_core::bail!("the attention rows want a CUDA device") };
        let src = llvq_cuda::gpu::KernelSource::new(&[attn(unit).as_str()]);
        println!("NVRTC attn rows{tag} unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        let k = AttnRowsKernels {
            products: f("ad_products_rows")?,
            finish: f("ad_finish_rows")?,
            out: f("ad_out_rows")?,
            commit: f("ad_kv_commit")?,
            pack: f("ad_pack_rows")?,
            products_w: f("ad_products_rows_w")?,
            out_w: f("ad_out_rows_w")?,
            _module: module,
        };
        Ok(cell.get_or_init(|| k))
    }

    /// Compile `ink_attn_q8.cu` and `ink_attn_rows_q8.cu` after `ink_attn.cu`, once; for 9 to [`ROWS16`] rows the
    /// 16-row unit ([`AttnUnit::Q8Rows16`]), as [`Self::rows_kernels`].
    pub fn rows_q8_kernels(&self, device: &Device, t: usize) -> Result<&AttnRowsQ8Kernels> {
        let eight = rows_unit(t) == ROWS_MAX;
        let cell = if eight { &self.rows_q8 } else { &self.rows_q8_16 };
        if let Some(k) = cell.get() {
            return Ok(k);
        }
        let Device::Cuda(dev) = device else { candle_core::bail!("the int8 attention rows want a CUDA device") };
        let define = format!("#define MV_TG {MV_TG}u\n#define FIN_TG {FIN_TG}u\n#define Q8_MAX_DIN {Q8_MAX_DIN}u\n");
        let src = if eight {
            llvq_cuda::gpu::KernelSource::new(&[define.as_str(), SRC_CUDA, SRC_Q8_CUDA, SRC_ROWS_Q8_CUDA])
        } else {
            llvq_cuda::gpu::KernelSource::new(&[attn(AttnUnit::Q8Rows16).as_str()])
        };
        let tag = if eight { "" } else { " 16" };
        println!("NVRTC attn rows q8{tag} unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        let k = AttnRowsQ8Kernels {
            products: f("ad_products_rows_q8")?,
            out: f("ad_out_rows_q8")?,
            products_w: f("ad_products_rows_q8w")?,
            out_w: f("ad_out_rows_q8w")?,
            products_d: f("ad_products_rows_q8d")?,
            out_d: f("ad_out_rows_q8d")?,
            _module: module,
        };
        Ok(cell.get_or_init(|| k))
    }

    /// Compile the folded output projections (`AttnUnit::RowsFold`), once; for 9 to [`ROWS16`] rows
    /// [`AttnUnit::RowsFold16`], as [`Self::rows_kernels`].
    pub fn fold_kernels(&self, device: &Device, t: usize) -> Result<&AttnRowsFoldKernels> {
        let (cell, unit, tag) = if rows_unit(t) == ROWS_MAX { (&self.rows_fold, AttnUnit::RowsFold, "") } else { (&self.rows_fold16, AttnUnit::RowsFold16, " 16") };
        if let Some(k) = cell.get() {
            return Ok(k);
        }
        let Device::Cuda(dev) = device else { candle_core::bail!("the folded attention rows want a CUDA device") };
        let src = llvq_cuda::gpu::KernelSource::new(&[attn(unit).as_str()]);
        println!("NVRTC attn rows fold{tag} unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        let k = AttnRowsFoldKernels { out_wg: f("ad_out_rows_wg")?, out_q8wg: f("ad_out_rows_q8wg")?, out_q8dg: f("ad_out_rows_q8dg")?, _module: module };
        Ok(cell.get_or_init(|| k))
    }

    /// Launches 1 and 2 for T rows at absolute positions `pos0..pos0 + T`:
    /// `x` `[T, nout, hidden]` (`nout` 1: one input; 3: query, key, value).
    /// The rings are read, not moved.
    /// `lv` is the model's levers: the wide forms and the dequantize-once forms ([`Levers::attn_rows_form`]).
    pub fn stage_in_rows(&self, w: &AttnDenseWeights, x: &Tensor, pos0: usize, rings: &KvRings, lv: &Levers) -> Result<StageInRows> {
        let (t, nout, h) = x.dims3()?;
        if t == 0 || t > ROWS16 || !(nout == 1 || nout == 3) || h != w.hidden {
            candle_core::bail!("stage_in_rows: inputs {:?} for {} hidden", x.dims(), w.hidden);
        }
        if w.taps - 1 > ROWS_MAX {
            candle_core::bail!("stage_in_rows: {} taps, the commit holds {ROWS_MAX} history rows", w.taps);
        }
        let KvRings { k: ring_k, v: ring_v } = rings;
        let c = w.conv_channels();
        for (name, r) in [("key", ring_k), ("value", ring_v)] {
            if r.taps != w.taps || r.c != c {
                candle_core::bail!("stage_in_rows: {name} ring of {} taps over {} for {} over {c}", r.taps, r.c, w.taps);
            }
        }
        let k = self.rows_kernels(x.device(), t)?;
        let l = &w.lay;
        let x = x.contiguous()?;
        let (xk, xv) = if nout == 3 { (h, 2 * h) } else { (0, 0) };
        let pargs = Words::default().u(h).u(l.rows).u(l.q_rows).u(l.k_rows).u(t).u(nout * h).u(xk).u(xv);
        let form = lv.attn_rows_form(w.use_q8());
        if lv.rows.wide {
            // The rows packed from a fresh allocation, then the products on
            // 16-byte loads (`ink_attn_rows.cu`, the wide forms).
            let n = nout * h;
            // Lead D: the pack is a copy into a buffer whose rows start on 16 bytes. Rows that already do (the
            // input on 16 bytes, its width a multiple of four floats) are read in place: the same values at the
            // same offsets, so the same products, with one launch and one buffer fewer.
            // Under the four-rows-a-warp kernels (`attn_quad`) the packs stay: that lever is measured on its own.
            let quad = form == AttnRowsForm::Q8Quad;
            let xp = if lv.pass.fold_packs && !quad && h.is_multiple_of(4) && on_16_bytes(&x)? {
                x.clone()
            } else {
                x.apply_op1_no_bwd(&pack_launch(k, "attn-dense-pack-rows", n, t, n, 0, false, None))?
            };
            let prod = if quad {
                let q = w.q8.as_ref().expect("use_q8");
                Launch {
                    name: "attn-dense-products-rows-q8q",
                    pipe: &self.quad(x.device())?.products_rows,
                    args: vec![Arg::Primary, Arg::Owned(&q.rows_codes, false), Arg::Owned(&q.rows_pairs, false), Arg::Out, Arg::Bytes(pargs)],
                    out_elems: t * l.rows,
                    out_shape: Shape::from(t * l.rows),
                    grid: (l.rows.div_ceil(QUAD_ROWS), QUAD_TG),
                }
            } else if w.use_q8() {
                let q = w.q8.as_ref().expect("use_q8");
                let kq = self.rows_q8_kernels(x.device(), t)?;
                let once = form == AttnRowsForm::Q8Once;
                Launch {
                    name: if once { "attn-dense-products-rows-q8d" } else { "attn-dense-products-rows-q8w" },
                    pipe: if once { &kq.products_d } else { &kq.products_w },
                    args: vec![Arg::Primary, Arg::Owned(&q.rows_codes, false), Arg::Owned(&q.rows_pairs, false), Arg::Out, Arg::Bytes(pargs)],
                    out_elems: t * l.rows,
                    out_shape: Shape::from(t * l.rows),
                    grid: (l.rows.div_ceil(MV_TG / 32), MV_TG),
                }
            } else {
                Launch {
                    name: "attn-dense-products-rows-w",
                    pipe: &k.products_w,
                    args: vec![Arg::Primary, Arg::Owned(w.bf16_rows()?, false), Arg::Out, Arg::Bytes(pargs)],
                    out_elems: t * l.rows,
                    out_shape: Shape::from(t * l.rows),
                    grid: (l.rows.div_ceil(MV_TG / 32), MV_TG),
                }
            };
            let p = xp.apply_op1_no_bwd(&prod)?;
            return self.finish_rows(w, p, t, pos0, rings, k);
        }
        let prod = if w.use_q8() {
            let q = w.q8.as_ref().expect("use_q8");
            Launch {
                name: "attn-dense-products-rows-q8",
                pipe: &self.rows_q8_kernels(x.device(), t)?.products,
                args: vec![Arg::Primary, Arg::Owned(&q.rows_codes, false), Arg::Owned(&q.rows_pairs, false), Arg::Out, Arg::Bytes(pargs)],
                out_elems: t * l.rows,
                out_shape: Shape::from(t * l.rows),
                grid: (l.rows.div_ceil(MV_TG / 32), MV_TG),
            }
        } else {
            Launch {
                name: "attn-dense-products-rows",
                pipe: &k.products,
                args: vec![Arg::Primary, Arg::Owned(w.bf16_rows()?, false), Arg::Out, Arg::Bytes(pargs)],
                out_elems: t * l.rows,
                out_shape: Shape::from(t * l.rows),
                grid: (l.rows.div_ceil(MV_TG / 32), MV_TG),
            }
        };
        let p = x.apply_op1_no_bwd(&prod)?;
        self.finish_rows(w, p, t, pos0, rings, k)
    }

    /// Launch 2 for T rows on the products `p` of launch 1.
    fn finish_rows(&self, w: &AttnDenseWeights, p: Tensor, t: usize, pos0: usize, rings: &KvRings, k: &AttnRowsKernels) -> Result<StageInRows> {
        let KvRings { k: ring_k, v: ring_v } = rings;
        let l = &w.lay;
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
            .f(conv_scale)
            .u(l.rows)
            .u(l.out);
        // Each row's log scale, at its own position (1 in sliding layers, unread there): as many as the unit's finish
        // names, 8 or 16 (`k` is the unit of `t` rows).
        for i in 0..rows_unit(t) {
            fargs = fargs.f(if w.sliding || i >= t { 1.0 } else { tau_of(w.log_alpha, w.log_floor, pos0 + i) });
        }
        let fin = Launch {
            name: "attn-dense-finish-rows",
            pipe: &k.finish,
            args: vec![
                Arg::Primary,
                Arg::Owned(&w.small, false),
                Arg::Owned(&ring_k.buf, false),
                Arg::Owned(&ring_v.buf, false),
                Arg::Out,
                Arg::Bytes(fargs),
            ],
            out_elems: t * l.out,
            out_shape: Shape::from(t * l.out),
            grid: ((nh + 2 * nkv) * t, FIN_TG),
        };
        let o = p.apply_op1_no_bwd(&fin)?;
        Ok(StageInRows {
            p,
            o,
            t,
            rows: l.rows,
            out: l.out,
            oo_k: l.oo_k,
            oo_v: l.oo_v,
            oo_rel: l.oo_rel,
            oo_s: l.oo_s,
            oo_g: l.oo_g,
            kv: (nkv, hd),
        })
    }

    /// `(a_t * gate_t) @ wo.T` for T rows, `[T, hidden]`: `a` the score
    /// launch's output, row t's attention output at `t * a_stride`.
    /// `lv` as [`Self::stage_in_rows`].
    pub fn stage_out_rows(&self, w: &AttnDenseWeights, a: &Tensor, a_stride: usize, st: &StageInRows, lv: &Levers) -> Result<Tensor> {
        let din = w.heads * w.head_dim;
        let t = st.t;
        if a.elem_count() < (t - 1) * a_stride + din || a_stride < din {
            candle_core::bail!("stage_out_rows: {} values for {t} rows of stride {a_stride}", a.elem_count());
        }
        let gate = st.from(st.oo_g)?;
        let form = lv.attn_rows_form(w.use_q8());
        if lv.rows.wide {
            // Each row's `a * gate` packed by the same rounded product, then
            // the projection on 16-byte loads.
            let a = a.contiguous()?;
            let quad = form == AttnRowsForm::Q8Quad;
            if lv.pass.fold_packs && !quad && a_stride.is_multiple_of(4) && st.out.is_multiple_of(4) && on_16_bytes(&a)? && on_16_bytes(&gate)? {
                // Lead D: the gate pack folded into the projection, each product formed by the same `__fmul_rn`
                // on the same 16-byte loads before the same dot (`ink_attn_rows_fold.cu`).
                let kf = self.fold_kernels(a.device(), t)?;
                let args = Words::default().u(din).u(w.hidden).u(t).u(a_stride).u(st.out);
                let gate_arg = Arg::Tensor(&gate, gate.elem_count());
                let op = if w.use_q8() {
                    let q = w.q8.as_ref().expect("use_q8");
                    let once = form == AttnRowsForm::Q8Once;
                    Launch {
                        name: if once { "attn-dense-out-rows-q8dg" } else { "attn-dense-out-rows-q8wg" },
                        pipe: if once { &kf.out_q8dg } else { &kf.out_q8wg },
                        args: vec![Arg::Primary, gate_arg, Arg::Owned(&q.wo_codes, false), Arg::Owned(&q.wo_pairs, false), Arg::Out, Arg::Bytes(args)],
                        out_elems: t * w.hidden,
                        out_shape: Shape::from((t, w.hidden)),
                        grid: (w.hidden.div_ceil(MV_TG / 32), MV_TG),
                    }
                } else {
                    Launch {
                        name: "attn-dense-out-rows-wg",
                        pipe: &kf.out_wg,
                        args: vec![Arg::Primary, gate_arg, Arg::Owned(w.bf16_wo()?, false), Arg::Out, Arg::Bytes(args)],
                        out_elems: t * w.hidden,
                        out_shape: Shape::from((t, w.hidden)),
                        grid: (w.hidden.div_ceil(MV_TG / 32), MV_TG),
                    }
                };
                return a.apply_op1_no_bwd(&op);
            }
            let k = self.rows_kernels(a.device(), t)?;
            let xg = a.apply_op1_no_bwd(&pack_launch(k, "attn-dense-pack-gate-rows", din, t, a_stride, st.out, true, Some(&gate)))?;
            let args = Words::default().u(din).u(w.hidden).u(t);
            let op = if quad {
                let q = w.q8.as_ref().expect("use_q8");
                Launch {
                    name: "attn-dense-out-rows-q8q",
                    pipe: &self.quad(a.device())?.out_rows,
                    args: vec![Arg::Primary, Arg::Owned(&q.wo_codes, false), Arg::Owned(&q.wo_pairs, false), Arg::Out, Arg::Bytes(args)],
                    out_elems: t * w.hidden,
                    out_shape: Shape::from((t, w.hidden)),
                    grid: (w.hidden.div_ceil(QUAD_ROWS), QUAD_TG),
                }
            } else if w.use_q8() {
                let q = w.q8.as_ref().expect("use_q8");
                let kq = self.rows_q8_kernels(a.device(), t)?;
                let once = form == AttnRowsForm::Q8Once;
                Launch {
                    name: if once { "attn-dense-out-rows-q8d" } else { "attn-dense-out-rows-q8w" },
                    pipe: if once { &kq.out_d } else { &kq.out_w },
                    args: vec![Arg::Primary, Arg::Owned(&q.wo_codes, false), Arg::Owned(&q.wo_pairs, false), Arg::Out, Arg::Bytes(args)],
                    out_elems: t * w.hidden,
                    out_shape: Shape::from((t, w.hidden)),
                    grid: (w.hidden.div_ceil(MV_TG / 32), MV_TG),
                }
            } else {
                Launch {
                    name: "attn-dense-out-rows-w",
                    pipe: &k.out_w,
                    args: vec![Arg::Primary, Arg::Owned(w.bf16_wo()?, false), Arg::Out, Arg::Bytes(args)],
                    out_elems: t * w.hidden,
                    out_shape: Shape::from((t, w.hidden)),
                    grid: (w.hidden.div_ceil(MV_TG / 32), MV_TG),
                }
            };
            return xg.apply_op1_no_bwd(&op);
        }
        let args = Words::default().u(din).u(w.hidden).u(t).u(a_stride).u(st.out);
        let op = if w.use_q8() {
            let q = w.q8.as_ref().expect("use_q8");
            Launch {
                name: "attn-dense-out-rows-q8",
                pipe: &self.rows_q8_kernels(a.device(), t)?.out,
                args: vec![
                    Arg::Primary,
                    Arg::Tensor(&gate, gate.elem_count()),
                    Arg::Owned(&q.wo_codes, false),
                    Arg::Owned(&q.wo_pairs, false),
                    Arg::Out,
                    Arg::Bytes(args),
                ],
                out_elems: t * w.hidden,
                out_shape: Shape::from((t, w.hidden)),
                grid: (w.hidden.div_ceil(MV_TG / 32), MV_TG),
            }
        } else {
            Launch {
                name: "attn-dense-out-rows",
                pipe: &self.rows_kernels(a.device(), t)?.out,
                args: vec![Arg::Primary, Arg::Tensor(&gate, gate.elem_count()), Arg::Owned(w.bf16_wo()?, false), Arg::Out, Arg::Bytes(args)],
                out_elems: t * w.hidden,
                out_shape: Shape::from((t, w.hidden)),
                grid: (w.hidden.div_ceil(MV_TG / 32), MV_TG),
            }
        };
        a.contiguous()?.apply_op1_no_bwd(&op)
    }

    /// The key and value rings of `w` as the fused commit's table names them, with where [`Self::kv_commit`] reads
    /// each from the products: `(key, value, products row width, key offset, value offset)`. Read, not moved.
    pub fn kv_commit_at(
        w: &AttnDenseWeights,
        rings: &KvRings,
        stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> (crate::inkling::commit_table::RingAt, crate::inkling::commit_table::RingAt, usize, usize, usize) {
        let at = |r: &KvRing| crate::inkling::commit_table::RingAt { addr: r.buf.addr(stream), taps: r.taps, c: r.c, pos: r.pos };
        let l = &w.lay;
        (at(&rings.k), at(&rings.v), l.rows, l.off_k, l.off_v)
    }

    /// What [`Self::kv_commit`] leaves beside the rings' contents once the fused commit has copied them: each oldest
    /// row at 0 after a commit of at least one row, nothing after a commit of none.
    pub fn kv_settle(rings: &mut KvRings, n: usize) {
        if n > 0 {
            rings.k.pos = 0;
            rings.v.pos = 0;
        }
    }

    /// Move both rings past the first `n` rows of `st`: the states n one-row
    /// steps leave, each oldest row at 0.
    pub fn kv_commit(&self, w: &AttnDenseWeights, rings: &mut KvRings, st_p: &Tensor, t: usize, n: usize) -> Result<()> {
        if n > t {
            candle_core::bail!("kv_commit: {n} of {t} rows");
        }
        if n == 0 {
            return Ok(());
        }
        // The commit reads the products row by row and holds the taps, not the pass's rows: the 8-row unit's for
        // any pass.
        let k = self.rows_kernels(st_p.device(), 1)?;
        let l = &w.lay;
        let one = |ring: &mut KvRing, off: usize| -> Result<()> {
            let args = Words::default().u(ring.c).u(ring.taps).u(ring.pos).u(n).u(l.rows).u(off);
            // The launch writes the ring. Its output is one word the kernel
            // never writes and nobody reads: `Launch` always allocates one.
            let op = Launch {
                name: "attn-dense-kv-commit",
                pipe: &k.commit,
                args: vec![Arg::Owned(&ring.buf, true), Arg::Primary, Arg::Bytes(args)],
                out_elems: 1,
                out_shape: Shape::from(1),
                grid: (ring.c.div_ceil(256), 256),
            };
            let _ = st_p.apply_op1_no_bwd(&op)?;
            ring.pos = 0;
            Ok(())
        };
        one(&mut rings.k, l.off_k)?;
        one(&mut rings.v, l.off_v)
    }
}

/// `ad_pack_rows`: `nrows` rows of `n` floats, row t of the primary at
/// `t * a_stride`, times (mul) row t of `b` at `t * b_stride`, into a fresh
/// `[nrows * n]` whose rows start on 16 bytes when `n % 4 == 0`.
#[allow(clippy::too_many_arguments)]
fn pack_launch<'a>(
    k: &'a AttnRowsKernels,
    name: &'static str,
    n: usize,
    nrows: usize,
    a_stride: usize,
    b_stride: usize,
    mul: bool,
    b: Option<&'a Tensor>,
) -> Launch<'a> {
    let words = Words::default().u(n).u(nrows).u(a_stride).u(b_stride).u(mul as usize);
    let second = match b {
        Some(t) => Arg::Tensor(t, t.elem_count()),
        None => Arg::Primary,
    };
    Launch {
        name,
        pipe: &k.pack,
        args: vec![Arg::Primary, second, Arg::Out, Arg::Bytes(words)],
        out_elems: n * nrows,
        out_shape: Shape::from(n * nrows),
        grid: ((n * nrows).div_ceil(256), 256),
    }
}
