//! One decoder layer: the message gates of the loop layers, [`LayerWeights`] with its loaders, the
//! candle forward and the fused one-row forward. One file because the three forwards share the
//! weights and the order of the reference's steps.

use candle_core::{DType, Device, Result, Tensor};

use crate::fused_cpu::phases::{timed, CONVS, GLUE, ROUTER};
use crate::inkling::config::InklingConfig;
use crate::inkling::Levers;
use crate::inkling::loader::NativeCheckpoint;

use super::moe::route_host_bias;
use super::phases::{mark, Phase};
#[cfg(ink_glue)]
use super::phases::switch;
use super::{
    block_attn_res, linear, rms_norm, rms_unweighted, short_conv, AttnWeights, CpuAttnProj, KvConv, MoeSource, Routing,
    SlotCache, DEFAULT_ATTN_CHUNK,
};

/// `Inkling2LoopMessageGate`, lines 79-96: `(1 - forget) * h + gain * message`,
/// both gates `tanh` of a rank-`gate_rank` projection of the two unweighted-
/// normed inputs side by side. Names per `conversion_mapping.py` 2685-2697.
pub struct MessageGate {
    /// `down_weight` `[rank, 2H]`.
    pub down: Tensor,
    /// `forget_weight` `[H, rank]`.
    pub forget: Tensor,
    /// `gain_weight` `[H, rank]` (`message_gate_proj`).
    pub gain: Tensor,
}

impl MessageGate {
    pub fn forward(&self, h: &Tensor, message: &Tensor, eps: f64) -> Result<Tensor> {
        let g = Tensor::cat(&[rms_unweighted(h, eps)?, rms_unweighted(message, eps)?], 1)?;
        let g = linear(&g, &self.down)?;
        let forget = linear(&g, &self.forget)?.tanh()?;
        let gain = linear(&g, &self.gain)?.tanh()?;
        (forget.neg()? + 1.0)?.mul(h)? + gain.mul(message)?
    }
}

/// The four message gates of a loop layer: query, key, value, MLP (lines 931-934).
pub struct MessageGates {
    pub q: MessageGate,
    pub k: MessageGate,
    pub v: MessageGate,
    pub mlp: MessageGate,
}

/// The weights of a decoder layer: sliding (lines 856-873, loop variant
/// 913-934) or full (lines 1000-1019, loop variant 1065-1088).
pub struct LayerWeights {
    pub index: usize,
    pub sliding: bool,
    pub boundary: bool,
    /// `[nq, H]`: 1 query in sliding layers, 3 in full ones; absent in layer 0 (lines 862, 1006).
    pub attention_input: Option<Tensor>,
    pub mlp_input: Tensor,
    /// `input_layernorm` in sliding layers; `q/k/v_input_layernorm` in full ones.
    pub norms_in: Vec<Tensor>,
    pub post_attention_layernorm: Tensor,
    pub attn: AttnWeights,
    pub post_attention_convolution: Tensor,
    pub post_mlp_convolution: Tensor,
    pub router_w: Tensor,
    pub router_bias: Tensor,
    /// `router_bias` read to the host once, at load.
    pub router_bias_host: Vec<f32>,
    /// Loop layers only (`controllers.*` in the file).
    pub message_gates: Option<MessageGates>,
}

fn conv_weight(ck: &NativeCheckpoint, name: &str, dev: &Device) -> Result<Tensor> {
    let w = ck.f32(name, dev)?; // [C, 1, K]
    let (c, one, k) = w.dims3()?;
    if one != 1 {
        candle_core::bail!("{name}: [{c}, {one}, {k}], expected a depthwise kernel");
    }
    w.reshape((c, k))
}

impl LayerWeights {
    /// Load layer `l` from the native file, names per `conversion_mapping.py`
    /// lines 353-416 (`inkling2_text`) and 2679-2706 (`inkling2_loop_text`).
    pub fn load(ck: &NativeCheckpoint, cfg: &InklingConfig, l: usize, dev: &Device) -> Result<Self> {
        Self::load_impl(ck, cfg, l, dev, false)
    }

    /// [`Self::load`] with the attention through the kernels of
    /// `super::attn_dense` (`kernels`, compiled once for the model): the seven
    /// attention matrices are read from the file in BF16 straight into the
    /// kernels' buffers, and no f32 copy of them is put on `dev`. With `row`,
    /// the scores over the cache run through `super::attn_scores` too.
    #[cfg(ink_glue)]
    pub fn load_dense(
        ck: &NativeCheckpoint,
        cfg: &InklingConfig,
        l: usize,
        dev: &Device,
        kernels: &std::sync::Arc<super::attn_dense::AttnDense>,
        row: Option<&std::sync::Arc<super::attn_dense::RowKernel>>,
    ) -> Result<Self> {
        let mut lw = Self::load_impl(ck, cfg, l, dev, true)?;
        let a = &mut lw.attn;
        let w = super::attn_dense::AttnDenseWeights::new(a, cfg, dev)?;
        let empty = Tensor::zeros(0, DType::F32, &Device::Cpu)?;
        for m in [&mut a.wq, &mut a.wr, &mut a.sink, &mut a.gate, &mut a.wk, &mut a.wv, &mut a.wo] {
            *m = empty.clone();
        }
        let mut fused = super::attn_dense::FusedAttn::new(kernels.clone(), w, dev);
        fused.row = row.cloned();
        a.dense = Some(fused);
        Ok(lw)
    }

    /// [`Self::load`] on the CPU with the attention products through the
    /// CPU kernels: the seven attention matrices are read from the file as
    /// it stores them and held in BF16 ([`CpuAttnProj`]), and no f32 copy of
    /// them is made. A file that stores them otherwise than in BF16 keeps
    /// them in f32 on candle, as [`Self::load`] does.
    pub fn load_cpu(ck: &NativeCheckpoint, cfg: &InklingConfig, l: usize) -> Result<Self> {
        let mut lw = Self::load_impl(ck, cfg, l, &Device::Cpu, true)?;
        let a = &mut lw.attn;
        let mats = [&mut a.wq, &mut a.wr, &mut a.sink, &mut a.gate, &mut a.wk, &mut a.wv, &mut a.wo];
        if mats.iter().any(|m| m.dtype() != DType::BF16) {
            for m in mats {
                *m = m.to_dtype(DType::F32)?;
            }
            return Ok(lw);
        }
        let p = |s: &str, t: &Tensor| crate::fused_cpu::CpuBf16::from_tensor(format!("layers.{l}.attn.{s}"), t);
        a.cpu = Some(CpuAttnProj {
            wq: p("wq_du", &a.wq)?,
            wr: p("wr_du", &a.wr)?,
            sink: p("attn_sink_proj", &a.sink)?,
            gate: p("gate_attn", &a.gate)?,
            wk: p("wk_dv", &a.wk)?,
            wv: p("wv_dv", &a.wv)?,
            wo: p("wo_ud", &a.wo)?,
        });
        let empty = Tensor::zeros(0, DType::F32, &Device::Cpu)?;
        for m in [&mut a.wq, &mut a.wr, &mut a.sink, &mut a.gate, &mut a.wk, &mut a.wv, &mut a.wo] {
            *m = empty.clone();
        }
        Ok(lw)
    }

    /// The body of [`Self::load`]; `host_bf16` reads the seven attention
    /// matrices as the file stores them, on the host, for [`Self::load_dense`]
    /// and [`Self::load_cpu`].
    fn load_impl(ck: &NativeCheckpoint, cfg: &InklingConfig, l: usize, dev: &Device, host_bf16: bool) -> Result<Self> {
        if l >= cfg.num_hidden_layers {
            candle_core::bail!("layer {l}: the model has {} layers", cfg.num_hidden_layers);
        }
        let p = |s: &str| format!("layers.{l}.{s}");
        let f = |s: &str| ck.f32(&p(s), dev);
        let big = |s: &str| if host_bf16 { ck.raw(&p(s), &Device::Cpu) } else { f(s) };
        let sliding = cfg.is_sliding(l);
        let (heads, kv_heads, head_dim) = cfg.attn_shape(l);
        let kv_conv = |which: &str| -> Result<KvConv> {
            if sliding {
                Ok(KvConv::Static(conv_weight(ck, &p(&format!("attn.{which}_sconv.weight")), dev)?))
            } else {
                Ok(KvConv::Dynamic {
                    static_w: f(&format!("attn.{which}_sconv.static_w"))?,
                    weight_proj: f(&format!("attn.{which}_sconv.weight_proj"))?,
                })
            }
        };
        let attn = AttnWeights {
            heads,
            kv_heads,
            head_dim,
            sliding,
            rel_extent: cfg.layer_rel_extent(l),
            wq: big("attn.wq_du.weight")?,
            q_scale: f("attn.q_l2_clip.scale")?,
            wk: big("attn.wk_dv.weight")?,
            k_conv: kv_conv("k")?,
            wv: big("attn.wv_dv.weight")?,
            v_conv: kv_conv("v")?,
            gate: big("attn.gate_attn.weight")?,
            wo: big("attn.wo_ud.weight")?,
            sink: big("attn.attn_sink_proj.weight")?,
            wr: big("attn.wr_du.weight")?,
            rel_scale: f("attn.rel_l2_clip.scale")?,
            rel_proj: f("attn.rel_logits_proj.proj")?,
            #[cfg(ink_glue)]
            dense: None,
            cpu: None,
        };
        // `attn_res.attn_queries.{i}` is layer i+1's (Inkling2IndexOffsetWeightRename, offset 1).
        let attention_input = if l > 0 {
            let q = ck.f32(&format!("attn_res.attn_queries.{}", l - 1), dev)?;
            let q = if q.rank() == 1 { q.unsqueeze(0)? } else { q };
            let want = if sliding { 1 } else { 3 };
            if q.dim(0)? != want {
                candle_core::bail!("layer {l}: {} attention-input queries, expected {want}", q.dim(0)?);
            }
            Some(q)
        } else {
            None
        };
        let norms_in = if sliding {
            vec![f("attn_norm.weight")?]
        } else {
            vec![f("q_input_norm.weight")?, f("k_input_norm.weight")?, f("v_input_norm.weight")?]
        };
        let message_gates = if cfg.is_loop_layer(l) {
            let gate = |which: &str| -> Result<MessageGate> {
                Ok(MessageGate {
                    down: f(&format!("controllers.{which}.down_weight"))?,
                    forget: f(&format!("controllers.{which}.forget_weight"))?,
                    gain: f(&format!("controllers.{which}.gain_weight"))?,
                })
            };
            // `controllers.attn` is the query gate (conversion_mapping.py line 2685)
            Some(MessageGates { q: gate("attn")?, k: gate("k")?, v: gate("v")?, mlp: gate("mlp")? })
        } else {
            None
        };
        Ok(Self {
            index: l,
            sliding,
            boundary: cfg.is_block_boundary(l),
            attention_input,
            mlp_input: ck.f32(&format!("attn_res.mlp_queries.{l}"), dev)?.unsqueeze(0)?,
            norms_in,
            post_attention_layernorm: f("mlp_norm.weight")?,
            attn,
            post_attention_convolution: conv_weight(ck, &p("attn_sconv.weight"), dev)?,
            post_mlp_convolution: conv_weight(ck, &p("mlp_sconv.weight"), dev)?,
            router_w: f("mlp.gate.weight")?,
            router_bias_host: f("mlp.gate.bias")?.to_vec1::<f32>()?,
            router_bias: f("mlp.gate.bias")?,
            message_gates,
        })
    }

    /// One visit of the decoder layer: sliding (lines 886-910, loop variant
    /// 957-997) or full (lines 1032-1062, loop variant 1111-1149).
    /// `block_states` are those the model holds before this layer; `messages`
    /// (query, key, value, MLP) are given in the loop passes after the first.
    /// Returns the layer output and the routing of its MoE.
    pub fn forward(
        &self,
        cfg: &InklingConfig,
        h: &Tensor,
        block_states: &[Tensor],
        messages: Option<&[Tensor]>,
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
    ) -> Result<(Tensor, Routing)> {
        self.forward_chunked(cfg, h, block_states, messages, experts, cache, DEFAULT_ATTN_CHUNK)
    }

    /// [`Self::forward`] with the attention scores taken `attn_chunk` query
    /// rows at a time ([`AttnWeights::forward_chunked`]).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_chunked(
        &self,
        cfg: &InklingConfig,
        h: &Tensor,
        block_states: &[Tensor],
        messages: Option<&[Tensor]>,
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
        attn_chunk: usize,
    ) -> Result<(Tensor, Routing)> {
        self.forward_rows(cfg, h, block_states, messages, experts, cache, attn_chunk, None, &Levers::SERVED)
    }

    /// [`Self::forward_chunked`], with `glue` given when a call of several
    /// rows routes on the device ([`super::rows_device_routing`]): each row's
    /// top 8 by the fused glue's `top8` on the router scores candle computes,
    /// and its experts by the source's one-row path with the routing on the
    /// device, the rows put back in order. No read back to the host; the
    /// returned routing is then empty. Meant to be the same bits as the host
    /// routing and the several-row MoE.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows(
        &self,
        cfg: &InklingConfig,
        h: &Tensor,
        block_states: &[Tensor],
        messages: Option<&[Tensor]>,
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
        attn_chunk: usize,
        #[cfg(ink_glue)] glue: Option<&std::sync::Arc<super::glue::Glue>>,
        #[cfg(not(ink_glue))] glue: Option<&()>,
        lv: &Levers,
    ) -> Result<(Tensor, Routing)> {
        let eps = cfg.rms_norm_eps;
        let dev = h.device();
        let gates = match (messages, &self.message_gates) {
            (None, _) => None,
            (Some(m), Some(g)) if m.len() == 4 => Some((m, g)),
            _ => candle_core::bail!("layer {}: messages given to a layer without message gates", self.index),
        };
        // a slot the fused glue stepped hands its two rings back first
        cache.settle_rings()?;
        let block_residual = h;
        let attn_out = if self.sliding {
            let w = &self.norms_in[0];
            let (xq, xk, xv) = timed(GLUE, || -> Result<(Tensor, Tensor, Tensor)> {
                let x = match &self.attention_input {
                    Some(q) => block_attn_res(q, block_states, h)?.remove(0),
                    None => h.clone(),
                };
                match gates {
                    // lines 961-962
                    None => {
                        let xn = rms_norm(&x, w, eps)?;
                        Ok((xn.clone(), xn.clone(), xn))
                    }
                    // lines 964-967: one input, three gated copies, one norm
                    Some((m, g)) => Ok((
                        rms_norm(&g.q.forward(&x, &m[0], eps)?, w, eps)?,
                        rms_norm(&g.k.forward(&x, &m[1], eps)?, w, eps)?,
                        rms_norm(&g.v.forward(&x, &m[2], eps)?, w, eps)?,
                    )),
                }
            })?;
            mark(dev, Phase::NormsGates)?;
            self.attn.forward_chunked(cfg, &xq, &xk, &xv, cache, attn_chunk)?
        } else {
            let (xq, xk, xv) = timed(GLUE, || -> Result<(Tensor, Tensor, Tensor)> {
                let (mut xq, mut xk, mut xv) = match &self.attention_input {
                    Some(q) => {
                        let mut v = block_attn_res(q, block_states, h)?;
                        let xv = v.pop().expect("3 queries");
                        let xk = v.pop().expect("3 queries");
                        (v.pop().expect("3 queries"), xk, xv)
                    }
                    None => (h.clone(), h.clone(), h.clone()),
                };
                // lines 1115-1119
                if let Some((m, g)) = gates {
                    xq = g.q.forward(&xq, &m[0], eps)?;
                    xk = g.k.forward(&xk, &m[1], eps)?;
                    xv = g.v.forward(&xv, &m[2], eps)?;
                }
                Ok((
                    rms_norm(&xq, &self.norms_in[0], eps)?,
                    rms_norm(&xk, &self.norms_in[1], eps)?,
                    rms_norm(&xv, &self.norms_in[2], eps)?,
                ))
            })?;
            mark(dev, Phase::NormsGates)?;
            self.attn.forward_chunked(cfg, &xq, &xk, &xv, cache, attn_chunk)?
        };
        let a = timed(CONVS, || short_conv(&attn_out, &self.post_attention_convolution, &mut cache.conv_attn))?;
        mark(dev, Phase::Convolutions)?;

        // lines 901-905: at a block boundary the layer input becomes a block state and the residual restarts
        let mut states: Vec<Tensor> = block_states.to_vec();
        let (residual, xn) = timed(GLUE, || -> Result<(Tensor, Tensor)> {
            let residual = if self.boundary {
                states.push(block_residual.clone());
                a
            } else {
                (block_residual + a)?
            };
            let mut m_in = block_attn_res(&self.mlp_input, &states, &residual)?.remove(0);
            if let Some((m, g)) = gates {
                m_in = g.mlp.forward(&m_in, &m[3], eps)?; // lines 991-992
            }
            let xn = rms_norm(&m_in, &self.post_attention_layernorm, eps)?;
            Ok((residual, xn))
        })?;
        mark(dev, Phase::NormsGates)?;
        #[cfg(ink_glue)]
        let on_device = match glue {
            Some(g) if xn.dim(0)? >= 2 => self.moe_rows_on_device(cfg, &xn, experts, g, lv)?,
            _ => None,
        };
        #[cfg(not(ink_glue))]
        let on_device: Option<Tensor> = {
            let _ = (glue, lv);
            None
        };
        let (m, routing) = match on_device {
            Some(m) => (m, Routing { indices: vec![], weights: vec![], margin: vec![], scores: vec![] }),
            None => {
                let routing = timed(ROUTER, || {
                    route_host_bias(&xn, &self.router_w, &self.router_bias_host, cfg.num_experts_per_tok, cfg.route_scale)
                })?;
                mark(dev, Phase::Routing)?;
                (experts.moe_with(&xn, &routing, cfg, lv)?, routing)
            }
        };
        mark(dev, Phase::Moe)?;
        let m = timed(CONVS, || short_conv(&m, &self.post_mlp_convolution, &mut cache.conv_mlp))?;
        mark(dev, Phase::Convolutions)?;
        let out = timed(GLUE, || residual + m)?;
        mark(dev, Phase::NormsGates)?;
        Ok((out, routing))
    }

    /// The MoE of the rows of `xn` with the routing kept on the device (see
    /// [`Self::forward_rows`]): the router product and sigmoid as
    /// `route_host_bias` computes them, then per row `top8`, `sel` and the
    /// source's one-row routed path. `None` when the source has no such path.
    #[cfg(ink_glue)]
    fn moe_rows_on_device(
        &self,
        cfg: &InklingConfig,
        xn: &Tensor,
        experts: &dyn MoeSource,
        g: &std::sync::Arc<super::glue::Glue>,
        lv: &Levers,
    ) -> Result<Option<Tensor>> {
        let scores = candle_nn::ops::sigmoid(&linear(xn, &self.router_w)?)?;
        let (t, e) = scores.dims2()?;
        let k = cfg.num_experts_per_tok;
        let mut rows = Vec::with_capacity(t);
        for r in 0..t {
            let top = g.top8_p1(&scores.narrow(0, r, 1)?.reshape(e)?, &self.router_bias, k, cfg.route_scale, lv.p1)?;
            let sel = g.sel(&top, k)?;
            match experts.moe_routed_on_device(&xn.narrow(0, r, 1)?, &sel, e, cfg, lv)? {
                Some(y) => rows.push(y),
                None => return Ok(None),
            }
        }
        mark(xn.device(), Phase::Routing)?;
        Tensor::cat(&rows, 0).map(Some)
    }

    /// One visit of several rows, each row bit for bit what
    /// [`Self::forward_fused`] gives it as a one-row call, the slot stepping
    /// one row after the other: `h[r]` `[1, H]`, its block states and
    /// messages. The routing stays on the device.
    #[cfg(ink_glue)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fused_rows(
        &self,
        cfg: &InklingConfig,
        h: &[Tensor],
        block_states: &[Vec<Tensor>],
        messages: &[Option<Vec<Tensor>>],
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
        glue: &std::sync::Arc<super::glue::Glue>,
        lv: &Levers,
    ) -> Result<Vec<Tensor>> {
        if !ROWS_KERNELS.load(std::sync::atomic::Ordering::Relaxed) {
            let mut out = Vec::with_capacity(h.len());
            for r in 0..h.len() {
                let (y, _) =
                    self.forward_fused(cfg, &h[r], &block_states[r], messages[r].as_deref(), experts, cache, glue, false, None, lv)?;
                out.push(y);
            }
            return Ok(out);
        }
        self.fused_rows_inner(cfg, h, block_states, messages, experts, cache, glue, lv)
    }

    /// [`Self::forward_fused`] for `n` rows held stacked: `h` and every block state `[n, H]`, the messages
    /// `[n, 4, H]` (q, k, v, mlp). Every step one launch for the rows (the rings advanced in the kernel, row
    /// after row); each row bit for bit what the one-row step gives it. `[n, H]`.
    #[cfg(all(ink_glue, target_os = "macos", feature = "metal"))]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fused_stacked(
        &self,
        cfg: &InklingConfig,
        h: &Tensor,
        states: &[Tensor],
        msgs: Option<&Tensor>,
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
        glue: &std::sync::Arc<super::glue::Glue>,
    ) -> Result<(Tensor, [super::cache::RowIn; 4])> {
        use super::glue::{FusedRings, GateW, PostAttnRows, PreRows};
        fn gw(g: &MessageGate) -> GateW<'_> {
            GateW { down: &g.down, forget: &g.forget, gain: &g.gain }
        }
        let (n, hd) = h.dims2()?;
        let eps = cfg.rms_norm_eps;
        let dev = h.device();
        let c = self.post_attention_convolution.dim(0)?;
        let (k_attn, k_mlp) = (self.post_attention_convolution.dim(1)?, self.post_mlp_convolution.dim(1)?);
        if cache.fused.is_none() {
            let a = cache.conv_attn.block(k_attn)?;
            let m = cache.conv_mlp.block(k_mlp)?;
            cache.fused = Some(FusedRings::new(glue.clone(), dev, c, k_attn, a.as_ref(), k_mlp, m.as_ref())?);
        }
        let gates = match (msgs, &self.message_gates) {
            (None, _) => None,
            (Some(m), Some(g)) => Some((m, g)),
            _ => candle_core::bail!("layer {}: messages given to a layer without message gates", self.index),
        };
        let pre = PreRows {
            n,
            h,
            states,
            queries: self.attention_input.as_ref(),
            norms: &self.norms_in,
            gates: gates.map(|(m, g)| (m, [gw(&g.q), gw(&g.k), gw(&g.v)])),
            sliding: self.sliding,
            eps,
        };
        let x = glue.pre_rows(&pre)?;
        mark(dev, Phase::NormsGates)?;
        let nout = x.dim(1)?;
        let (xq, xk, xv) = if nout == 1 {
            let x = x.reshape((n, hd))?;
            (x.clone(), x.clone(), x)
        } else {
            (x.narrow(1, 0, 1)?.contiguous()?, x.narrow(1, 1, 1)?.contiguous()?, x.narrow(1, 2, 1)?.contiguous()?)
        };
        let Some((a, [kin, vin])) = self.attn.forward_dense_rows(cfg, &xq, &xk, &xv, cache)? else {
            candle_core::bail!("layer {}: the stacked rows need the fused attention kernels", self.index)
        };
        mark(dev, Phase::AttnProducts)?;
        let rings = cache.fused.as_mut().expect("filled above");
        let post = PostAttnRows {
            n,
            attn_out: &a,
            h,
            states,
            boundary: self.boundary,
            conv_w: &self.post_attention_convolution,
            mlp_query: &self.mlp_input,
            gate: gates.map(|(m, g)| (m, gw(&g.mlp))),
            norm: &self.post_attention_layernorm,
            router_w: &self.router_w,
            eps,
        };
        let pa = glue.post_attn_rows(&post, &mut rings.attn)?;
        let k = cfg.num_experts_per_tok;
        let e = pa.scores.dim(1)?;
        let sel = glue.route_rows(&pa.scores, &self.router_bias, k, cfg.route_scale, n)?;
        mark(dev, Phase::Routing)?;
        let xn = if pa.xs == hd && pa.xo == 0 {
            pa.xn.reshape((n, hd))?
        } else {
            pa.xn.reshape((n, pa.xs))?.narrow(1, pa.xo, hd)?.contiguous()?
        };
        let Some(m) = experts.moe_routed_rows_on_device(&xn, &sel, k, e, cfg)? else {
            candle_core::bail!("layer {}: the stacked rows need the MoE routed on the device", self.index)
        };
        mark(dev, Phase::Moe)?;
        let rings = cache.fused.as_mut().expect("filled above");
        let m = m.contiguous()?;
        let out = glue.post_mlp_rows(&m, &pa.blocks, 2 * hd + 2, &self.post_mlp_convolution, &mut rings.mlp, n)?;
        mark(dev, Phase::Convolutions)?;
        let ri = |x: Tensor, k1| super::cache::RowIn { x, stride: hd, off: 0, c: hd, k1 };
        Ok((out, [kin, vin, ri(a, k_attn - 1), ri(m, k_mlp - 1)]))
    }

    /// The steps of [`Self::forward_fused`], each over the rows: the attention in one launch a kernel, the rest
    /// one row after the other in the one-row order.
    #[cfg(ink_glue)]
    #[allow(clippy::too_many_arguments)]
    fn fused_rows_inner(
        &self,
        cfg: &InklingConfig,
        h: &[Tensor],
        block_states: &[Vec<Tensor>],
        messages: &[Option<Vec<Tensor>>],
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
        glue: &std::sync::Arc<super::glue::Glue>,
        lv: &Levers,
    ) -> Result<Vec<Tensor>> {
        use super::glue::{FusedRings, GateW, P1Extra, PostAttnInputs, PreInputs};
        let p1x = P1Extra { mask: lv.p1, tree: lv.glue_tree, ..P1Extra::default() };
        fn gw(g: &MessageGate) -> GateW<'_> {
            GateW { down: &g.down, forget: &g.forget, gain: &g.gain }
        }
        let n = h.len();
        let eps = cfg.rms_norm_eps;
        let dev = h[0].device();
        let c = self.post_attention_convolution.dim(0)?;
        let (k_attn, k_mlp) = (self.post_attention_convolution.dim(1)?, self.post_mlp_convolution.dim(1)?);
        if cache.fused.is_none() {
            let a = cache.conv_attn.block(k_attn)?;
            let m = cache.conv_mlp.block(k_mlp)?;
            cache.fused = Some(FusedRings::new(glue.clone(), dev, c, k_attn, a.as_ref(), k_mlp, m.as_ref())?);
        }
        let mut hs = Vec::with_capacity(n);
        let mut states_all = Vec::with_capacity(n);
        let mut msgs_all = Vec::with_capacity(n);
        let mut xs = Vec::with_capacity(n);
        for r in 0..n {
            let gates = match (messages[r].as_deref(), &self.message_gates) {
                (None, _) => None,
                (Some(m), Some(g)) if m.len() == 4 => Some((m, g)),
                _ => candle_core::bail!("layer {}: messages given to a layer without message gates", self.index),
            };
            let hr = h[r].contiguous()?;
            let states = block_states[r].iter().map(|s| s.contiguous()).collect::<Result<Vec<_>>>()?;
            let msgs = match gates {
                Some((m, _)) => Some(m.iter().map(|t| t.contiguous()).collect::<Result<Vec<_>>>()?),
                None => None,
            };
            let pre = PreInputs {
                h: &hr,
                states: &states,
                queries: self.attention_input.as_ref(),
                norms: &self.norms_in,
                gates: match (&msgs, gates) {
                    (Some(m), Some((_, g))) => Some(([&m[0], &m[1], &m[2]], [gw(&g.q), gw(&g.k), gw(&g.v)])),
                    _ => None,
                },
                sliding: self.sliding,
                eps,
            };
            xs.push(glue.pre_x(&pre, true, &p1x)?);
            hs.push(hr);
            states_all.push(states);
            msgs_all.push(msgs);
        }
        mark(dev, Phase::NormsGates)?;
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let pick = |x: &Tensor, i: usize| -> Result<Tensor> { if x.dim(0)? == 1 { Ok(x.clone()) } else { x.narrow(0, i, 1) } };
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let cat = |i: usize| -> Result<Tensor> { Tensor::cat(&xs.iter().map(|x| pick(x, i)).collect::<Result<Vec<_>>>()?, 0) };
        #[cfg(all(target_os = "macos", feature = "metal"))]
        let rows_out = self.attn.forward_dense_rows(cfg, &cat(0)?, &cat(1)?, &cat(2)?, cache)?.map(|r| r.0);
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        let rows_out: Option<Tensor> = None;
        let attn_outs: Vec<Tensor> = match rows_out {
            Some(a) => (0..n).map(|r| a.narrow(0, r, 1)?.contiguous()).collect::<Result<_>>()?,
            None => {
                let mut v = Vec::with_capacity(n);
                for x in &xs {
                    let a = if x.dim(0)? == 1 {
                        self.attn.forward_chunked(cfg, x, x, x, cache, DEFAULT_ATTN_CHUNK)?
                    } else {
                        let (xq, xk, xv) = (x.narrow(0, 0, 1)?, x.narrow(0, 1, 1)?, x.narrow(0, 2, 1)?);
                        self.attn.forward_chunked(cfg, &xq, &xk, &xv, cache, DEFAULT_ATTN_CHUNK)?
                    };
                    v.push(a.contiguous()?);
                }
                v
            }
        };
        mark(dev, Phase::AttnProducts)?;
        let k = cfg.num_experts_per_tok;
        let mut pas = Vec::with_capacity(n);
        let mut sels = Vec::with_capacity(n);
        for r in 0..n {
            let gates = match (messages[r].as_deref(), &self.message_gates) {
                (Some(m), Some(g)) if m.len() == 4 => Some((m, g)),
                _ => None,
            };
            let rings = cache.fused.as_mut().expect("filled above");
            let post = PostAttnInputs {
                attn_out: &attn_outs[r],
                h: &hs[r],
                states: &states_all[r],
                boundary: self.boundary,
                conv_w: &self.post_attention_convolution,
                mlp_query: &self.mlp_input,
                gate: match (&msgs_all[r], gates) {
                    (Some(m), Some((_, g))) => Some((&m[3], gw(&g.mlp))),
                    _ => None,
                },
                norm: &self.post_attention_layernorm,
                router_w: &self.router_w,
                eps,
            };
            let pa = glue.post_attn_x(&post, &mut rings.attn, true, &p1x)?;
            let top = glue.top8_p1(&pa.scores, &self.router_bias, k, cfg.route_scale, lv.p1)?;
            sels.push(glue.sel(&top, k)?);
            pas.push(pa);
        }
        mark(dev, Phase::Routing)?;
        let experts_n = pas[0].scores.elem_count();
        let moe_rows = if n > 1 {
            let xs = Tensor::cat(&pas.iter().map(|p| p.xn.reshape((1, ()))).collect::<Result<Vec<_>>>()?, 0)?;
            let sel_all = Tensor::stack(&sels, 0)?.reshape((n, 2, k))?.transpose(0, 1)?.contiguous()?.flatten_all()?;
            experts.moe_routed_rows_on_device(&xs, &sel_all, k, experts_n, cfg)?
        } else {
            None
        };
        let ms: Vec<Tensor> = match moe_rows {
            Some(y) => (0..n).map(|r| y.narrow(0, r, 1)?.contiguous()).collect::<Result<_>>()?,
            None => {
                let mut v = Vec::with_capacity(n);
                for r in 0..n {
                    match experts.moe_routed_on_device(&pas[r].xn, &sels[r], experts_n, cfg, lv)? {
                        Some(m) => v.push(m.contiguous()?),
                        None => candle_core::bail!("layer {}: the exact rows need the MoE routed on the device", self.index),
                    }
                }
                v
            }
        };
        mark(dev, Phase::Moe)?;
        let mut out = Vec::with_capacity(n);
        for r in 0..n {
            let rings = cache.fused.as_mut().expect("filled above");
            out.push(glue.post_mlp(&ms[r], &pas[r].residual, &self.post_mlp_convolution, &mut rings.mlp)?);
        }
        mark(dev, Phase::Convolutions)?;
        Ok(out)
    }

    /// [`Self::forward_chunked`] for one row on Metal, its small steps
    /// through the fused glue kernels (`super::glue`, plan item D7): `pre`
    /// for the block residual, message gates and input norms; the attention
    /// as candle runs it; `post_attn` for the post-attention convolution, the
    /// residual, the MLP input and the router scores; `top8` for the routing,
    /// read back once when `want_routing` asks for it and handed to the MoE
    /// on the device otherwise (the returned routing is then empty); the MoE
    /// as the source runs it; `post_mlp` for the post-MLP convolution and the
    /// residual.
    ///
    /// The post-attention and post-MLP states move into two device rings,
    /// filled from what the slot held (a prompt's block, a candle step's
    /// ring, or zeros). Class B against the candle glue: `pre`, the normed
    /// MLP input and the scores sum in another order.
    #[cfg(ink_glue)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fused(
        &self,
        cfg: &InklingConfig,
        h: &Tensor,
        block_states: &[Tensor],
        messages: Option<&[Tensor]>,
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
        glue: &std::sync::Arc<super::glue::Glue>,
        want_routing: bool,
        p1: Option<&super::glue::P1Layer>,
        lv: &Levers,
    ) -> Result<(Tensor, Routing)> {
        use super::glue::{FusedRings, GateW, PostAttnInputs, PreInputs};
        fn gw(g: &MessageGate) -> GateW<'_> {
            GateW { down: &g.down, forget: &g.forget, gain: &g.gain }
        }
        let eps = cfg.rms_norm_eps;
        let dev = h.device();
        if h.dim(0)? != 1 {
            candle_core::bail!("layer {}: the fused glue takes one row, not {}", self.index, h.dim(0)?);
        }
        let gates = match (messages, &self.message_gates) {
            (None, _) => None,
            (Some(m), Some(g)) if m.len() == 4 => Some((m, g)),
            _ => candle_core::bail!("layer {}: messages given to a layer without message gates", self.index),
        };
        let c = self.post_attention_convolution.dim(0)?;
        let (k_attn, k_mlp) = (self.post_attention_convolution.dim(1)?, self.post_mlp_convolution.dim(1)?);
        if cache.fused.is_none() {
            let a = cache.conv_attn.block(k_attn)?;
            let m = cache.conv_mlp.block(k_mlp)?;
            cache.fused = Some(FusedRings::new(glue.clone(), dev, c, k_attn, a.as_ref(), k_mlp, m.as_ref())?);
        }
        let h = h.contiguous()?;
        let states = block_states.iter().map(|s| s.contiguous()).collect::<Result<Vec<_>>>()?;
        let msgs = match gates {
            Some((m, _)) => Some(m.iter().map(|t| t.contiguous()).collect::<Result<Vec<_>>>()?),
            None => None,
        };

        let pre = PreInputs {
            h: &h,
            states: &states,
            queries: self.attention_input.as_ref(),
            norms: &self.norms_in,
            gates: match (&msgs, gates) {
                (Some(m), Some((_, g))) => Some(([&m[0], &m[1], &m[2]], [gw(&g.q), gw(&g.k), gw(&g.v)])),
                _ => None,
            },
            sliding: self.sliding,
            eps,
        };
        // Phase 1 (`inkling::p1`): what its levers read; nothing when they are off.
        let p1x = super::glue::P1Extra { mask: lv.p1, tree: lv.glue_tree, ..p1.map(|l| l.extra()).unwrap_or_default() };
        let x = if switch("skip_pre") {
            if pre.gates.is_some() { Tensor::cat(&[&h, &h, &h], 0)? } else { h.clone() }
        } else {
            glue.pre_x(&pre, true, &p1x)?
        };
        mark(dev, Phase::NormsGates)?;
        let attn_out = if switch("skip_attn") {
            Tensor::zeros((1, h.dim(1)?), DType::F32, dev)?
        } else if x.dim(0)? == 1 {
            self.attn.forward_chunked(cfg, &x, &x, &x, cache, DEFAULT_ATTN_CHUNK)?
        } else {
            let (xq, xk, xv) = (x.narrow(0, 0, 1)?, x.narrow(0, 1, 1)?, x.narrow(0, 2, 1)?);
            self.attn.forward_chunked(cfg, &xq, &xk, &xv, cache, DEFAULT_ATTN_CHUNK)?
        };
        let attn_out = attn_out.contiguous()?;

        let rings = cache.fused.as_mut().expect("filled above");
        let post = PostAttnInputs {
            attn_out: &attn_out,
            h: &h,
            states: &states,
            boundary: self.boundary,
            conv_w: &self.post_attention_convolution,
            mlp_query: &self.mlp_input,
            gate: match (&msgs, gates) {
                (Some(m), Some((_, g))) => Some((&m[3], gw(&g.mlp))),
                _ => None,
            },
            norm: &self.post_attention_layernorm,
            router_w: &self.router_w,
            eps,
        };
        let pa = if switch("skip_post_attn") {
            super::glue::PostAttn {
                residual: h.clone(),
                xn: h.clone(),
                scores: Tensor::zeros(self.router_w.dim(0)?, DType::F32, dev)?,
            }
        } else {
            glue.post_attn_x(&post, &mut rings.attn, true, &p1x)?
        };
        mark(dev, Phase::NormsGates)?;
        let k = cfg.num_experts_per_tok;
        let top = glue.top8_p1(&pa.scores, &self.router_bias, k, cfg.route_scale, lv.p1)?;
        // Without a caller for the routing, hand it to the MoE on the device:
        // the host waits on nothing in this visit. Same ids, same weights.
        let skip_moe = switch("skip_moe");
        let on_device = if skip_moe {
            Some(pa.xn.zeros_like()?)
        } else if want_routing {
            None
        } else {
            let sel = glue.sel(&top, k)?;
            mark(dev, Phase::Routing)?;
            experts.moe_routed_on_device(&pa.xn, &sel, pa.scores.elem_count(), cfg, lv)?
        };
        let (m, routing) = match on_device {
            Some(m) => (m.contiguous()?, Routing { indices: vec![], weights: vec![], margin: vec![], scores: vec![] }),
            None => {
                let r = top.read(k)?;
                let routing =
                    Routing { indices: vec![r.ids], weights: vec![r.weights], margin: vec![r.margin], scores: vec![r.sel] };
                mark(dev, Phase::Routing)?;
                (experts.moe_with(&pa.xn, &routing, cfg, lv)?.contiguous()?, routing)
            }
        };
        mark(dev, Phase::Moe)?;
        let rings = cache.fused.as_mut().expect("filled above");
        let out = if switch("skip_post_mlp") {
            pa.residual.clone()
        } else {
            glue.post_mlp(&m, &pa.residual, &self.post_mlp_convolution, &mut rings.mlp)?
        };
        mark(dev, Phase::Convolutions)?;
        Ok((out, routing))
    }
}

/// What [`LayerWeights::forward_rows_step`] leaves for [`LayerWeights::commit_rows`]:
/// the rows the four convolution rings take, and where the slot stood.
#[cfg(llvq_cuda)]
pub struct RowsPending {
    /// The attention outputs `[T, H]`: the post-attention ring's inputs.
    attn_out: Tensor,
    /// The routed experts' outputs `[T, H]`: the post-MLP ring's inputs.
    moe: Tensor,
    /// The attention products, what the key and value rings take.
    p: Tensor,
    len0: usize,
    t: usize,
}

#[cfg(llvq_cuda)]
impl LayerWeights {
    /// [`Self::forward_fused`] of T rows in the launches of one, the routing
    /// on the device (stage fT of the draft route): `h` and each block state
    /// `[T, H]`, `messages` `[T, 4, H]`. The keys and values of the T rows
    /// are appended to the slot; its four convolution rings are read, not
    /// moved, until [`Self::commit_rows`]. Each row's output is the one-row
    /// visit's, bit for bit, by construction of the kernels (host replay
    /// `llvq-cuda/tests/ink_rows_matches_served.rs`). The caller checked the
    /// configuration (`Inkling::rows_refusal`); the phase 1 mask may be
    /// anything, and only `rotreg` under the rows levers reaches these
    /// launches (`fused_cuda::moe_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_rows_step(
        &self,
        cfg: &InklingConfig,
        h: &Tensor,
        block_states: &[Tensor],
        messages: Option<&Tensor>,
        experts: &dyn MoeSource,
        cache: &mut SlotCache,
        glue: &std::sync::Arc<super::glue::Glue>,
        lv: &Levers,
    ) -> Result<(Tensor, RowsPending)> {
        use super::glue::{FusedRings, GateW, PostRows, PreRows};
        fn gw(g: &MessageGate) -> GateW<'_> {
            GateW { down: &g.down, forget: &g.forget, gain: &g.gain }
        }
        let eps = cfg.rms_norm_eps;
        let dev = h.device();
        let t = h.dim(0)?;
        let gates = match (messages, &self.message_gates) {
            (None, _) => None,
            (Some(m), Some(g)) => Some((m, g)),
            _ => candle_core::bail!("layer {}: messages given to a layer without message gates", self.index),
        };
        let c = self.post_attention_convolution.dim(0)?;
        let (k_attn, k_mlp) = (self.post_attention_convolution.dim(1)?, self.post_mlp_convolution.dim(1)?);
        if cache.fused.is_none() {
            let a = cache.conv_attn.block(k_attn)?;
            let m = cache.conv_mlp.block(k_mlp)?;
            cache.fused = Some(FusedRings::new(glue.clone(), dev, c, k_attn, a.as_ref(), k_mlp, m.as_ref())?);
        }
        let h = h.contiguous()?;
        let states = block_states.iter().map(|s| s.contiguous()).collect::<Result<Vec<_>>>()?;
        let msgs = match gates {
            Some((m, _)) => Some(m.contiguous()?),
            None => None,
        };
        let pre = PreRows {
            h: &h,
            states: &states,
            queries: self.attention_input.as_ref(),
            norms: &self.norms_in,
            gates: match (&msgs, gates) {
                (Some(m), Some((_, g))) => Some((m, [gw(&g.q), gw(&g.k), gw(&g.v)])),
                _ => None,
            },
            sliding: self.sliding,
            eps,
        };
        let x = glue.pre_rows(&pre, lv.glue_tree)?;
        let len0 = cache.len();
        let (attn_out, p) = self.attn.forward_dense_rows(cfg, &x, cache, lv)?;
        let attn_out = attn_out.contiguous()?;
        let post = PostRows {
            attn_out: &attn_out,
            h: &h,
            states: &states,
            boundary: self.boundary,
            conv_w: &self.post_attention_convolution,
            mlp_query: &self.mlp_input,
            gate: match (&msgs, gates) {
                (Some(m), Some((_, g))) => Some((m, gw(&g.mlp))),
                _ => None,
            },
            norm: &self.post_attention_layernorm,
            router_w: &self.router_w,
            eps,
        };
        let rings = cache.fused.as_ref().expect("filled above");
        let pa = glue.post_attn_rows(&post, &rings.attn, lv.rows.wide, lv.glue_tree)?;
        let k = cfg.num_experts_per_tok;
        let top = glue.top8_rows(&pa.scores, &self.router_bias, k, cfg.route_scale)?;
        let sel = glue.sel_rows(&top, k)?;
        let Some(m) = experts.moe_rows_on_device(&pa.xn, &sel, t, pa.scores.dim(1)?, cfg, lv)? else {
            candle_core::bail!("layer {}: the experts have no rows path on the device", self.index)
        };
        let m = m.contiguous()?;
        let rings = cache.fused.as_ref().expect("filled above");
        let out = glue.post_mlp_rows(&m, &pa.raw, pa.stride, &self.post_mlp_convolution, &rings.mlp)?;
        Ok((out, RowsPending { attn_out, moe: m, p, len0, t }))
    }

    /// Keep the first `n` rows of a [`Self::forward_rows_step`] call: the slot
    /// forgets the others' keys and values, and its four convolution rings
    /// move past the `n` kept, as `n` one-row visits leave them.
    pub fn commit_rows(&self, cache: &mut SlotCache, glue: &super::glue::Glue, p: &RowsPending, n: usize) -> Result<()> {
        self.attn.commit_rows(cache, &p.p, p.len0, p.t, n)?;
        let Some(rings) = cache.fused.as_mut() else { candle_core::bail!("layer {}: commit without the glue rings", self.index) };
        glue.ring_commit(&mut rings.attn, &p.attn_out, n)?;
        glue.ring_commit(&mut rings.mlp, &p.moe, n)
    }

    /// What the fused commit's table needs of this visit ([`crate::inkling::commit_table::Visit`], lead C): its four
    /// rings and the three sources they read, addresses on `stream`. Refused as [`Self::commit_rows`] refuses; the
    /// slot is read, not moved.
    pub fn commit_visit(
        &self,
        cache: &SlotCache,
        p: &RowsPending,
        stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> Result<crate::inkling::commit_table::Visit> {
        use crate::inkling::commit_cuda::src_at;
        use crate::inkling::commit_table::Visit;
        let (key, value, products, p_stride, off_k, off_v) = self.attn.commit_visit(cache, &p.p, p.len0, p.t, stream)?;
        let Some(rings) = cache.fused.as_ref() else { candle_core::bail!("layer {}: commit without the glue rings", self.index) };
        let (t, h) = p.attn_out.dims2()?;
        if p.moe.dims() != [t, h] || t != p.t {
            candle_core::bail!("layer {}: commit of {} rows from outputs {:?} and {:?}", self.index, p.t, p.attn_out.dims(), p.moe.dims());
        }
        Ok(Visit {
            t,
            key,
            value,
            products,
            p_stride,
            off_k,
            off_v,
            post_attn: super::super::glue::Glue::ring_at(&rings.attn, stream),
            post_mlp: super::super::glue::Glue::ring_at(&rings.mlp, stream),
            attn_out: src_at(&p.attn_out, stream)?,
            moe: src_at(&p.moe, stream)?,
            h,
        })
    }

    /// What [`Self::commit_rows`] leaves beside the rings' contents, once the fused commit has copied them: the
    /// four rings' oldest row at 0 (a commit of at least one row) and the slot cut to the rows kept.
    pub fn commit_settle(&self, cache: &mut SlotCache, p: &RowsPending, n: usize) -> Result<()> {
        self.attn.commit_settle(cache, p.len0, n)?;
        let Some(rings) = cache.fused.as_mut() else { candle_core::bail!("layer {}: commit without the glue rings", self.index) };
        super::super::glue::Glue::ring_settle(&mut rings.attn, n);
        super::super::glue::Glue::ring_settle(&mut rings.mlp, n);
        Ok(())
    }
}

/// Whether [`LayerWeights::forward_fused_rows`] runs its rows through the several-row kernels (`true`) or one
/// row after the other through [`LayerWeights::forward_fused`] (`false`, the default). Meant to be the same bits;
/// `inkverify xident` is the gate. For a process.
#[cfg(ink_glue)]
pub static ROWS_KERNELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn [`ROWS_KERNELS`] on or off.
#[cfg(ink_glue)]
pub fn set_rows_kernels(on: bool) {
    ROWS_KERNELS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`ROWS_KERNELS`] is on.
#[cfg(ink_glue)]
pub fn rows_kernels() -> bool {
    ROWS_KERNELS.load(std::sync::atomic::Ordering::Relaxed)
}
