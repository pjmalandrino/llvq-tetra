//! The glue of T decoded rows of one visit in the launches of one row (stage
//! fT of the draft route on CUDA): `kernels/ink_glue_rows.cu` after a copy of
//! `ink_glue.cu` whose kernels are device functions (`llvq_cuda::bodies`).
//! Each row's values are those of the served launches on that row, bit for
//! bit, on the host replay (`llvq-cuda/tests/ink_rows_matches_served.rs`):
//! the convolutions read the rings without writing them, and
//! [`Glue::ring_commit`] moves a ring past the rows a caller accepts.
//!
//! The rows of a call are `[T, H]` tensors; the messages of a loop visit
//! `[T, 4, H]`. The served path's phase 1 levers are not carried: these
//! launches are the same whatever the mask, which the caller does not refuse.
//!
//! Under `Levers::glue_tree` (`tree`) the router, the gates, `pre`, `post_attn`
//! and the messages run the rows kernels of `ink_glue_tree.cu`, whose rows
//! are the tree glue's one-row launches bit for bit
//! (`llvq-cuda/tests/ink_liaison_matches_twin.rs`).

use candle_core::{DType, Device, Result, Shape, Tensor};

use super::{tree_gate_rank, Arg, ConvRing, GateW, Glue, Grid, Launch, Pipe, Words, BAR_EPS, GATE_CHANNELS, MAX_STATES, TG};

/// Rows a call holds, `ROWS_MAX` of `ink_glue_rows.cu` (checked at compile time against this value).
pub use crate::inkling::ROWS_MAX;
use crate::inkling::ROWS16;

const SRC_ROWS_CUDA: &str = include_str!("../../kernels/ink_glue_rows.cu");

/// The functions of `ink_glue_rows.cu`, compiled for one device.
pub struct GlueRows {
    msg: Pipe,
    pre: Pipe,
    gate_down: Pipe,
    gate_apply: Pipe,
    gate_norm: Pipe,
    post_attn: Pipe,
    router: Pipe,
    router_w: Pipe,
    top8: Pipe,
    sel: Pipe,
    post_mlp: Pipe,
    commit: Pipe,
    _module: llvq_cuda::gpu::Cuda,
}

/// What [`Glue::pre_rows`] reads.
pub struct PreRows<'a> {
    /// `[T, H]`.
    pub h: &'a Tensor,
    /// Each `[T, H]`.
    pub states: &'a [Tensor],
    pub queries: Option<&'a Tensor>,
    pub norms: &'a [Tensor],
    /// The messages `[T, 4, H]` and the query, key and value gates.
    pub gates: Option<(&'a Tensor, [GateW<'a>; 3])>,
    pub sliding: bool,
    pub eps: f64,
}

/// What [`Glue::post_attn_rows`] reads.
pub struct PostRows<'a> {
    /// `[T, H]`: the attention outputs, the convolution's inputs.
    pub attn_out: &'a Tensor,
    pub h: &'a Tensor,
    pub states: &'a [Tensor],
    pub boundary: bool,
    pub conv_w: &'a Tensor,
    pub mlp_query: &'a Tensor,
    /// The messages `[T, 4, H]` (row 3 is the MLP's) and the MLP gate.
    pub gate: Option<(&'a Tensor, GateW<'a>)>,
    pub norm: &'a Tensor,
    pub router_w: &'a Tensor,
    pub eps: f64,
}

/// The outputs of [`Glue::post_attn_rows`].
pub struct PostRowsOut {
    /// `[T * stride]`: row t's residual at `t * stride`.
    pub raw: Tensor,
    pub stride: usize,
    /// `[T, H]`: the normed MLP inputs.
    pub xn: Tensor,
    /// `[T, E]`: the router's scores before the bias.
    pub scores: Tensor,
}

/// `t`'s elements from `off` on, flat: a contiguous view a kernel offsets by row.
fn from(t: &Tensor, off: usize) -> Result<(Tensor, usize)> {
    let f = t.flatten_all()?;
    let n = f.elem_count() - off;
    Ok((f.narrow(0, off, n)?, n))
}

/// The rows of a call: 1 to [`ROWS16`]; a call of more than [`ROWS_MAX`] runs the 16-row unit
/// ([`Glue::rows_kernels_for`]), which the pass levers allow only under `--rows-max 16`.
/// The tree glue sums (`--glue-sums tree`, dropped on 2026-12-14) have rows kernels of 8 rows only: a pass of more
/// rows under them is refused by name, never run on another unit.
fn tree_rows_fit(what: &str, t: usize) -> Result<()> {
    if crate::fused::rows_unit(t) != ROWS_MAX {
        candle_core::bail!("{what}: {t} rows under the tree glue sums, which hold at most {ROWS_MAX}");
    }
    Ok(())
}

fn check_rows(what: &str, x: &Tensor, h: usize) -> Result<usize> {
    let (t, w) = x.dims2()?;
    if t == 0 || t > ROWS16 || w != h {
        candle_core::bail!("{what}: rows {:?}, want [1..={ROWS16}, {h}]", x.dims());
    }
    Ok(t)
}

impl Glue {
    /// Compile the rows unit after a rewritten copy of `ink_glue.cu`, once.
    pub fn rows_kernels(&self) -> Result<&GlueRows> {
        if let Some(k) = self.rows.get() {
            return Ok(k);
        }
        let k = self.build_rows(SRC_ROWS_CUDA, "")?;
        Ok(self.rows.get_or_init(|| k))
    }

    /// The rows unit of a call of `t` rows: the 8-row unit ([`Self::rows_kernels`]) for 8 rows or fewer, so every
    /// pass the measured bound allows runs the kernels it ran; the 16-row unit (`inkling::rows16`, compiled on the
    /// first call of more than 8 rows) for 9 to 16.
    pub fn rows_kernels_for(&self, t: usize) -> Result<&GlueRows> {
        if crate::fused::rows_unit(t) == ROWS_MAX {
            return self.rows_kernels();
        }
        if t > ROWS16 {
            candle_core::bail!("glue rows: {t} rows, the units hold 1 to {ROWS16}");
        }
        if let Some(k) = self.rows16.get() {
            return Ok(k);
        }
        let k = self.build_rows(&super::super::units::glue_rows16(), " 16")?;
        Ok(self.rows16.get_or_init(|| k))
    }

    fn build_rows(&self, src_rows: &str, tag: &str) -> Result<GlueRows> {
        let Device::Cuda(dev) = &self.dev else { candle_core::bail!("the rows glue wants a CUDA device") };
        let names = llvq_cuda::bodies::ROWS_SOURCES
            .iter()
            .find(|(f, _)| *f == "ink_glue.cu")
            .map(|(_, n)| *n)
            .expect("ink_glue.cu is a rows source");
        let bodies = llvq_cuda::bodies::kernel_bodies(super::super::units::GLUE_CU, names).map_err(candle_core::Error::msg)?;
        let define = format!("#define GLUE_TG {TG}u\n");
        let src = llvq_cuda::gpu::KernelSource::new(&[define.as_str(), bodies.as_str(), src_rows]);
        println!("NVRTC glue rows{tag} unit: {} bytes, sha256 {}", src.text.len(), src.sha256);
        let module = llvq_cuda::gpu::Cuda::on_stream(dev.cuda_stream(), &src).map_err(candle_core::Error::msg)?;
        let f = |n: &str| module.func(n).map_err(candle_core::Error::msg);
        let k = GlueRows {
            msg: f("glue_msg_rows")?,
            pre: f("glue_pre_rows")?,
            gate_down: f("glue_gate_down_rows")?,
            gate_apply: f("glue_gate_apply_rows")?,
            gate_norm: f("glue_gate_norm_rows")?,
            post_attn: f("glue_post_attn_rows")?,
            router: f("glue_router_rows")?,
            router_w: f("glue_router_rows_w")?,
            top8: f("glue_top8_rows")?,
            sel: f("glue_sel_rows")?,
            post_mlp: f("glue_post_mlp_rows")?,
            commit: f("glue_ring_commit")?,
            _module: module,
        };
        Ok(k)
    }

    /// The message inputs of a loop visit for T rows, `[T, nq, H]`:
    /// [`Self::messages`] row by row. `states` and `partial` are `[T, H]`. `tree`: `Levers::glue_tree`.
    pub fn messages_rows(&self, queries: &Tensor, states: &[Tensor], partial: &Tensor, tree: bool) -> Result<Tensor> {
        let (nq, h) = queries.dims2()?;
        let t = check_rows("messages rows", partial, h)?;
        if states.len() > MAX_STATES || nq == 0 {
            candle_core::bail!("messages rows: {} states, {nq} queries", states.len());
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
            v.push(Arg::Tensor(states.get(i).unwrap_or(partial), t * h));
        }
        v.push(Arg::Tensor(queries, nq * h));
        v.push(Arg::Out);
        v.push(Arg::Bytes(args));
        let (pipe, grid) = if tree {
            tree_rows_fit("msg rows", t)?;
            (&self.tree_kernels()?.msg_rows, Grid::Tree(nq * t))
        } else {
            (&self.rows_kernels_for(t)?.msg, Grid::Groups(nq * t))
        };
        let op = Launch {
            name: if tree { "glue-msg-rows-tree" } else { "glue-msg-rows" },
            pipe,
            args: v,
            out_elems: t * nq * h,
            out_shape: Shape::from((t, nq, h)),
            out_dtype: DType::F32,
            grid,
        };
        partial.apply_op1_no_bwd(&op)
    }

    /// The normed attention inputs of T rows, `[T, nout, H]`: [`Self::pre_with`]
    /// with split gates, row by row. `tree`: `Levers::glue_tree`.
    pub fn pre_rows(&self, a: &PreRows, tree: bool) -> Result<Tensor> {
        let h = a.h.dim(1)?;
        let t = check_rows("pre rows", a.h, h)?;
        let n_states = a.states.len();
        if n_states > MAX_STATES {
            candle_core::bail!("pre rows: {n_states} block states, at most {MAX_STATES}");
        }
        let nq = match a.queries {
            Some(q) => q.dims2()?.0,
            None => 0,
        };
        let has_msg = a.gates.is_some();
        let want_n = if a.sliding { 1 } else { 3 };
        if a.norms.len() != want_n {
            candle_core::bail!("pre rows: {} norms for a layer that takes {want_n}", a.norms.len());
        }
        let nout = if a.sliding && !has_msg { 1 } else { 3 };
        let rank = match &a.gates {
            Some((_, g)) => super::gate_rank(g[0].down, h)?,
            None => 0,
        };
        let out_stride = if has_msg { nout * h + 2 * nout } else { nout * h };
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
            .f((h as f64).powf(-0.5) as f32)
            .u(nout)
            .u(if has_msg { 4 * h } else { 0 })
            .u(out_stride);
        let msg_views = match &a.gates {
            Some((m, _)) => {
                if m.dims() != [t, 4, h] {
                    candle_core::bail!("pre rows: messages {:?}, want [{t}, 4, {h}]", m.dims());
                }
                Some([from(m, 0)?, from(m, h)?, from(m, 2 * h)?])
            }
            None => None,
        };
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..MAX_STATES {
            v.push(Arg::Tensor(a.states.get(i).unwrap_or(a.h), t * h));
        }
        v.push(match a.queries {
            Some(q) => Arg::Tensor(q, nq * h),
            None => Arg::Tensor(a.h, t * h),
        });
        for i in 0..3 {
            v.push(Arg::Tensor(&a.norms[i % a.norms.len()], h));
        }
        match (&a.gates, &msg_views) {
            (Some((_, g)), Some(mv)) => {
                for (m, n) in mv {
                    v.push(Arg::Tensor(m, *n));
                }
                for gi in g {
                    v.push(Arg::Tensor(gi.down, rank * 2 * h));
                    v.push(Arg::Tensor(gi.forget, h * rank));
                    v.push(Arg::Tensor(gi.gain, h * rank));
                }
            }
            _ => {
                for _ in 0..12 {
                    v.push(Arg::Tensor(a.h, t * h));
                }
            }
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args));
        let (pipe, grid) = if tree {
            tree_rows_fit("pre rows", t)?;
            (&self.tree_kernels()?.pre_rows, Grid::Tree(nout * t))
        } else {
            (&self.rows_kernels_for(t)?.pre, Grid::Groups(nout * t))
        };
        let op = Launch {
            name: if tree { "glue-pre-rows-tree" } else { "glue-pre-rows" },
            pipe,
            args: v,
            out_elems: t * out_stride,
            out_shape: Shape::from(t * out_stride),
            out_dtype: DType::F32,
            grid,
        };
        let xa = a.h.apply_op1_no_bwd(&op)?;
        match (&a.gates, &msg_views) {
            (Some((_, g)), Some(mv)) => {
                let norms: Vec<&Tensor> = a.norms.iter().collect();
                let y = self.gates_rows(&xa, out_stride, t, nout, h, rank, [&mv[0], &mv[1], &mv[2]], g, &norms, a.eps, tree)?;
                y.reshape((t, nout, h))
            }
            _ => xa.reshape((t, nout, h)),
        }
    }

    /// `n` message gates a row over T rows and the norm after each: the three
    /// launches of [`Self::gates_split`] row by row. `xa`: row t's stage A at
    /// `t * xa_stride`; `msgs`: views whose row t's message is at `t * 4H`.
    /// Returns `[T * n * H]`.
    #[allow(clippy::too_many_arguments)]
    fn gates_rows(
        &self,
        xa: &Tensor,
        xa_stride: usize,
        t: usize,
        n: usize,
        h: usize,
        rank: usize,
        msgs: [&(Tensor, usize); 3],
        gates: &[GateW],
        norms: &[&Tensor],
        eps: f64,
        tree: bool,
    ) -> Result<Tensor> {
        if n == 0 || n > 3 || gates.len() != n || norms.is_empty() || norms.len() > 3 {
            candle_core::bail!("gates rows: {n} gates, {} weights, {} norms", gates.len(), norms.len());
        }
        let per = GATE_CHANNELS;
        let k = self.rows_kernels_for(t)?;
        // The tree gates at a rank they take, as the one-row path chooses them.
        let tree = tree && tree_gate_rank(rank);
        if tree {
            tree_rows_fit("gates rows", t)?;
        }
        let at = |i: usize| i.min(n - 1);
        let args = || {
            Words::default().u(h).u(rank).u(n).u(norms.len()).f(eps as f32).f((1.0 / h as f64) as f32).u(per)
        };
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..3 {
            let (m, c) = msgs[at(i)];
            v.push(Arg::Tensor(m, *c));
        }
        for i in 0..3 {
            v.push(Arg::Tensor(gates[at(i)].down, rank * 2 * h));
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args().u(xa_stride).u(4 * h)));
        let (pipe, grid) = if tree {
            (&self.tree_kernels()?.gate_down_rows, Grid::Tree(t * n * rank))
        } else {
            (&k.gate_down, Grid::Simd(t * n * rank))
        };
        let down = Launch {
            name: if tree { "glue-gate-down-rows-tree" } else { "glue-gate-down-rows" },
            pipe,
            args: v,
            out_elems: t * n * rank,
            out_shape: Shape::from(t * n * rank),
            out_dtype: DType::F32,
            grid,
        };
        let g = xa.apply_op1_no_bwd(&down)?;
        let mut v: Vec<Arg> = vec![Arg::Primary, Arg::Tensor(&g, t * n * rank)];
        for i in 0..3 {
            let (m, c) = msgs[at(i)];
            v.push(Arg::Tensor(m, *c));
        }
        for i in 0..3 {
            v.push(Arg::Tensor(gates[at(i)].forget, h * rank));
        }
        for i in 0..3 {
            v.push(Arg::Tensor(gates[at(i)].gain, h * rank));
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args().u(xa_stride).u(4 * h)));
        let (pipe, grid) = if tree {
            (&self.tree_kernels()?.gate_apply_rows, Grid::Tree(t * n * h.div_ceil(32)))
        } else {
            (&k.gate_apply, Grid::Simd(t * n * h.div_ceil(per)))
        };
        let apply = Launch {
            name: if tree { "glue-gate-apply-rows-tree" } else { "glue-gate-apply-rows" },
            pipe,
            args: v,
            out_elems: t * n * h,
            out_shape: Shape::from(t * n * h),
            out_dtype: DType::F32,
            grid,
        };
        let x = xa.apply_op1_no_bwd(&apply)?;
        let mut v: Vec<Arg> = vec![Arg::Primary];
        for i in 0..3 {
            v.push(Arg::Tensor(norms[i % norms.len()], h));
        }
        v.push(Arg::Out);
        v.push(Arg::Bytes(args()));
        let norm = Launch {
            name: "glue-gate-norm-rows",
            pipe: &k.gate_norm,
            args: v,
            out_elems: t * n * h,
            out_shape: Shape::from(t * n * h),
            out_dtype: DType::F32,
            grid: Grid::Groups(t * n),
        };
        x.apply_op1_no_bwd(&norm)
    }

    /// The post-attention half of T rows up to the router's scores:
    /// [`Self::post_attn_with`] split, row by row. The ring is read, not
    /// moved: [`Self::ring_commit`] moves it past the rows kept.
    /// `wide`: the model's rows levers (`Levers::rows`), the router a warp a row and expert. `tree`:
    /// `Levers::glue_tree`, the tree glue's rows kernels whatever `wide` says.
    pub fn post_attn_rows(&self, a: &PostRows, ring: &ConvRing, wide: bool, tree: bool) -> Result<PostRowsOut> {
        let h = a.h.dim(1)?;
        let t = check_rows("post rows", a.h, h)?;
        if a.attn_out.dims() != [t, h] {
            candle_core::bail!("post rows: attention outputs {:?} for {t} rows of {h}", a.attn_out.dims());
        }
        let k = a.conv_w.dims2()?.1;
        super::check_ring(ring, k, h)?;
        if k - 1 > ROWS_MAX {
            candle_core::bail!("post rows: a ring of {} rows, the commit holds {ROWS_MAX}", k - 1);
        }
        let n_states = a.states.len();
        if n_states > MAX_STATES {
            candle_core::bail!("post rows: {n_states} block states, at most {MAX_STATES}");
        }
        let experts = a.router_w.dims2()?.0;
        let rank = match &a.gate {
            Some((_, g)) => super::gate_rank(g.down, h)?,
            None => 0,
        };
        let stride = if a.gate.is_some() { 2 * h + 2 } else { 2 * h };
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
            .f(super::conv_scale(k))
            .u(if a.gate.is_some() { 4 * h } else { 0 })
            .u(stride);
        let msg3 = match &a.gate {
            Some((m, _)) => {
                if m.dims() != [t, 4, h] {
                    candle_core::bail!("post rows: messages {:?}, want [{t}, 4, {h}]", m.dims());
                }
                Some(from(m, 3 * h)?)
            }
            None => None,
        };
        let mut v: Vec<Arg> =
            vec![Arg::Primary, Arg::Owned(&ring.buf, false), Arg::Tensor(a.conv_w, h * k), Arg::Tensor(a.h, t * h)];
        for i in 0..MAX_STATES {
            v.push(Arg::Tensor(a.states.get(i).unwrap_or(a.h), t * h));
        }
        v.push(Arg::Tensor(a.mlp_query, h));
        match (&a.gate, &msg3) {
            (Some((_, g)), Some((m, n))) => {
                v.push(Arg::Tensor(m, *n));
                v.push(Arg::Tensor(g.down, rank * 2 * h));
                v.push(Arg::Tensor(g.forget, h * rank));
                v.push(Arg::Tensor(g.gain, h * rank));
            }
            _ => {
                for _ in 0..4 {
                    v.push(Arg::Tensor(a.h, t * h));
                }
            }
        }
        v.push(Arg::Tensor(a.norm, h));
        v.push(Arg::Tensor(a.router_w, experts * h));
        v.push(Arg::Out);
        v.push(Arg::Bytes(args));
        let kr = self.rows_kernels_for(t)?;
        let (pipe, grid) = if tree {
            tree_rows_fit("post attn rows", t)?;
            (&self.tree_kernels()?.post_attn_rows, Grid::Tree(t))
        } else {
            (&kr.post_attn, Grid::Groups(t))
        };
        let op = Launch {
            name: if tree { "glue-post-attn-rows-tree" } else { "glue-post-attn-rows" },
            pipe,
            args: v,
            out_elems: t * stride,
            out_shape: Shape::from(t * stride),
            out_dtype: DType::F32,
            grid,
        };
        let raw = a.attn_out.apply_op1_no_bwd(&op)?;
        // The normed MLP inputs: through the MLP gate, or the second half of each row.
        let (xn_src, xn_stride, xn) = match (&a.gate, &msg3) {
            (Some((_, g)), Some(m3)) => {
                let (xa, _) = from(&raw, h)?;
                let y = self.gates_rows(&xa, stride, t, 1, h, rank, [m3, m3, m3], &[*g], &[a.norm], a.eps, tree)?;
                let y = y.reshape((t, h))?;
                (y.clone(), h, y)
            }
            _ => {
                let (xs, _) = from(&raw, h)?;
                let xn = raw.reshape((t, stride))?.narrow(1, h, h)?.contiguous()?;
                (xs, stride, xn)
            }
        };
        // The wide router (a warp a row and expert) under the wide rows kernels, the same scores; the tree router (a
        // block a row and expert) under the tree glue.
        let (name, pipe, grid) = if tree {
            ("glue-router-rows-tree", &self.tree_kernels()?.router_rows, Grid::Tree(experts * t))
        } else if wide {
            ("glue-router-rows-w", &kr.router_w, Grid::Simd(experts * t))
        } else {
            ("glue-router-rows", &kr.router, Grid::Simd(experts))
        };
        let op = Launch {
            name,
            pipe,
            args: vec![Arg::Primary, Arg::Tensor(a.router_w, experts * h), Arg::Out, Arg::Bytes(Words::default().u(h).u(experts).u(t).u(xn_stride))],
            out_elems: t * experts,
            out_shape: Shape::from((t, experts)),
            out_dtype: DType::F32,
            grid,
        };
        let scores = xn_src.apply_op1_no_bwd(&op)?;
        Ok(PostRowsOut { raw, stride, xn, scores })
    }

    /// [`Self::top8`] of T rows: `[T, E + 2k + 1]`.
    pub fn top8_rows(&self, scores: &Tensor, bias: &Tensor, k: usize, scale: f64) -> Result<Tensor> {
        let (t, e) = scores.dims2()?;
        if e > super::MAX_EXPERTS || k == 0 || k >= e || t == 0 || t > ROWS16 {
            candle_core::bail!("top8 rows: {t} rows, {k} of {e} experts");
        }
        let kr = self.rows_kernels_for(t)?;
        let n = e + 2 * k + 1;
        let op = Launch {
            name: "glue-top8-rows",
            pipe: &kr.top8,
            args: vec![Arg::Primary, Arg::Tensor(bias, e), Arg::Out, Arg::Bytes(Words::default().u(e).u(k).f(scale as f32))],
            out_elems: t * n,
            out_shape: Shape::from((t, n)),
            out_dtype: DType::F32,
            grid: Grid::Groups(t),
        };
        scores.contiguous()?.apply_op1_no_bwd(&op)
    }

    /// The routing of T rows as the rows MoE reads it, u32 `[4 T k]`: the
    /// flat routing `[ids T*k | weights T*k]`, then each row's `[ids k | weights k]`.
    pub fn sel_rows(&self, top: &Tensor, k: usize) -> Result<Tensor> {
        let (t, n) = top.dims2()?;
        if k == 0 || n < 2 * k + 2 {
            candle_core::bail!("sel rows: a top8 output of {n} values for k = {k}");
        }
        let e = n - 2 * k - 1;
        let kr = self.rows_kernels_for(t)?;
        let op = Launch {
            name: "glue-sel-rows",
            pipe: &kr.sel,
            args: vec![Arg::Primary, Arg::Out, Arg::Bytes(Words::default().u(e).u(k).u(t))],
            out_elems: 4 * t * k,
            out_shape: Shape::from(4 * t * k),
            out_dtype: DType::U32,
            grid: Grid::Threads(t * k),
        };
        top.apply_op1_no_bwd(&op)
    }

    /// `residual + short_conv(moe)` of T rows on the post-MLP ring, `[T, H]`;
    /// the ring is read, not moved. `residual`: row t's at `t * res_stride`.
    pub fn post_mlp_rows(&self, moe: &Tensor, residual: &Tensor, res_stride: usize, conv_w: &Tensor, ring: &ConvRing) -> Result<Tensor> {
        let (t, h) = moe.dims2()?;
        let k = conv_w.dims2()?.1;
        super::check_ring(ring, k, h)?;
        let kr = self.rows_kernels_for(t)?;
        let args = Words::default().u(h).u(k).u(ring.pos).f(super::conv_scale(k)).u(t).u(res_stride);
        let op = Launch {
            name: "glue-post-mlp-rows",
            pipe: &kr.post_mlp,
            args: vec![
                Arg::Primary,
                Arg::Owned(&ring.buf, false),
                Arg::Tensor(conv_w, h * k),
                Arg::Tensor(residual, residual.elem_count()),
                Arg::Out,
                Arg::Bytes(args),
            ],
            out_elems: t * h,
            out_shape: Shape::from((t, h)),
            out_dtype: DType::F32,
            grid: Grid::Threads(t * h),
        };
        moe.apply_op1_no_bwd(&op)
    }

    /// `ring` as the fused commit's table names it ([`crate::inkling::commit_table::RingAt`]), its buffer's address on
    /// `stream`: read, not moved.
    pub fn ring_at(
        ring: &ConvRing,
        stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>,
    ) -> crate::inkling::commit_table::RingAt {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        crate::inkling::commit_table::RingAt { addr: ring.buf.device_ptr(stream).0, taps: ring.k, c: ring.c, pos: ring.pos }
    }

    /// What [`Self::ring_commit`] leaves beside the ring's contents once the fused commit has copied them: the oldest
    /// row at 0 after a commit of at least one row, nothing after a commit of none.
    pub fn ring_settle(ring: &mut ConvRing, n: usize) {
        if n > 0 {
            ring.pos = 0;
        }
    }

    /// Move `ring` past the first `n` of the rows `xs` `[T, H]` whose
    /// convolution read it: the state n one-row steps leave, its oldest row
    /// at 0. `n == 0` leaves it as it is.
    pub fn ring_commit(&self, ring: &mut ConvRing, xs: &Tensor, n: usize) -> Result<()> {
        let (t, h) = xs.dims2()?;
        if n > t || ring.c != h || ring.k - 1 > ROWS_MAX {
            candle_core::bail!("ring commit: {n} of {t} rows of {h} on a ring of {} over {}", ring.k, ring.c);
        }
        if n == 0 {
            return Ok(());
        }
        let kr = self.rows_kernels_for(t)?;
        let args = Words::default().u(h).u(ring.k).u(ring.pos).u(n);
        // The launch writes the ring. Its output is one word the kernel never
        // writes and nobody reads, dropped below: `Launch` always allocates one.
        let op = Launch {
            name: "glue-ring-commit",
            pipe: &kr.commit,
            args: vec![Arg::Owned(&ring.buf, true), Arg::Primary, Arg::Bytes(args)],
            out_elems: 1,
            out_shape: Shape::from(1),
            out_dtype: DType::F32,
            grid: Grid::Threads(h),
        };
        let _ = xs.contiguous()?.apply_op1_no_bwd(&op)?;
        ring.pos = 0;
        Ok(())
    }
}
