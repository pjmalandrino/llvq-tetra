//! Stage fT of the draft route on CUDA: T decoded rows after a cached
//! context in the launches of one step, each row's logits those of T one-row
//! steps, bit for bit, by construction of the rows kernels (host replay
//! `llvq-cuda/tests/ink_rows_matches_served.rs`). The weight rows of the
//! attention and the router are read once for the T rows, each expert once
//! for the rows that route to it. The keys and values of the T rows are
//! written to the cache and cut back to the rows kept (`RowsUndo`,
//! `truncate_kv`); the convolution rings are written only when
//! [`Inkling::commit_rows`] keeps the first `n` rows.
//!
//! Served one-row configuration only: the fused glue, the dense attention
//! with its score kernel, the routing on the device, resident experts.
//! Anything else is refused by name. The phase 1 levers
//! (`inkling::p1`) may be on, whatever the mask: [`Inkling::rows_refusal`]
//! does not read it. The rows kernels read one lever only, `rotreg`, and only
//! while the rows levers are on (`RowsLevers::once`): the rows'
//! down rotation then runs `moe_rot_p1` with its stages in registers. Every
//! other lever switches one-row launches only. Each is meant to keep every
//! bit, so a run with `--p1` is gated against plain decode under the same
//! mask. The int8 attention (`--attn-q8 on`) is read by the rows twins of its
//! kernels (`kernels/ink_attn_rows_q8.cu`). The levers are the model's
//! ([`super::Levers`]), read once at the start of a pass.
//!
//! **What tests the orchestration** (audit S3). The kernels have host replays
//! with mutants (`ink_rows_matches_served.rs`, `ink_rows_q8_matches_q8.rs`,
//! `ink_visit_matches_served.rs`) and the undo a CPU test. The composition in
//! this file (the schedule walk, the per-slot pending list, the taps, the
//! commit) has no host twin: it runs only on CUDA kernels. Its test is the card
//! gate, by decision: `inkrun --spec` (every drafted arm's tokens equal plain
//! decoding's, `gate_identical`) and `inkrun --rows-ab` (the commit check: keep
//! `m` of `n` rows, then one one-row step, bit for bit the reference row), as
//! `ops/jobs/inkling-refactor-gate.sh` runs them.

use candle_core::{Result, Tensor};

use super::layers::{self, block_attn_res, MoeSource, RowsPending};
use super::{glue, Inkling, InklingCache, LayerExperts, RowsUndo};

/// What [`Inkling::forward_rows`] returns. It holds the cache until
/// [`Inkling::commit_rows`]; dropped before, the slots forget the pass's rows
/// ([`RowsUndo`]).
#[must_use = "a rows pass is undone when dropped; commit it with Inkling::commit_rows"]
pub struct RowsOut<'c> {
    /// Softcapped logits `[T, vocab]`.
    pub logits: Tensor,
    /// The final normed hidden states `[T, H]`, what the head reads.
    pub normed: Tensor,
    /// The hidden state after each visit `forward_rows` was asked for, `[T, H]`, in the order asked.
    pub taps: Vec<Tensor>,
    ids: Vec<u32>,
    undo: RowsUndo<'c>,
    pending: Vec<(usize, usize, RowsPending)>,
}

impl RowsOut<'_> {
    /// Rows of the call.
    pub fn rows(&self) -> usize {
        self.ids.len()
    }
}

impl Inkling {
    /// Why [`Self::forward_rows`] would refuse this model, or `None`.
    pub fn rows_refusal(&self) -> Option<String> {
        if self.glue.is_none() {
            return Some("the fused glue is off".into());
        }
        if !self.routing_on_device {
            return Some("the routing is read back to the host".into());
        }
        for (l, e) in self.experts.iter().enumerate() {
            if !matches!(e, LayerExperts::Source(_)) {
                return Some(format!("layer {l} has native experts"));
            }
        }
        None
    }

    /// `ids` (1 to [`glue::ROWS_MAX`] tokens) at positions `cache.len()..`
    /// through the rows step. The slots hold their keys and values after the
    /// call; the cache's length, tokens and convolution rings do not move
    /// until [`Self::commit_rows`]. The returned [`RowsOut`] borrows `cache`
    /// until then, and an error inside the call or a drop of the result rolls
    /// every slot back to `cache.len()`. `taps`: visit indices, in schedule
    /// order, whose outputs are kept.
    pub fn forward_rows<'c>(&self, ids: &[u32], cache: &'c mut InklingCache, taps: &[usize]) -> Result<RowsOut<'c>> {
        if let Some(why) = self.rows_refusal() {
            candle_core::bail!("forward_rows: {why}");
        }
        // This model's levers, read once for the pass and handed to every launch that chooses a kernel.
        let lv = self.levers();
        let _census = crate::kernel_profile::scope(lv.kernel_profile);
        let t = ids.len();
        // The pass levers' bound: 8 rows, or 16 under `--rows-max 16` (a pass of 9 to 16 runs the 16-row units).
        let bound = lv.pass.rows_max.rows();
        if t == 0 || t > bound {
            candle_core::bail!("forward_rows: {t} rows, the step takes 1 to {bound} (--rows-max {})", lv.pass.rows_max.name());
        }
        self.check_cache(cache, "forward_rows")?;
        // A bounded slot whose slack is below t - 1 could keep fewer than its window after the commit.
        for s in &cache.slots {
            s.check_rows(t).map_err(|e| candle_core::Error::msg(format!("forward_rows: {e}")))?;
        }
        // From here every slot may hold rows past the cache's length: undone on any early return.
        let mut undo = RowsUndo::new(cache);
        let g = self.glue.as_ref().expect("checked by rows_refusal");
        let lc = &self.cfg.loop_config;
        let eps = self.cfg.rms_norm_eps;
        // The embedding row by row: each row the one-row step's bits (`embed_normed` of one id is the one-row
        // step's embedding and norm, audit S10).
        let mut rows = Vec::with_capacity(t);
        for id in ids {
            rows.push(self.embed_normed(&[*id])?);
        }
        let mut h = Tensor::cat(&rows, 0)?;
        let mut bs: Vec<Tensor> = vec![];
        let mut pre: Option<(Tensor, Vec<Tensor>)> = None;
        let mut prev: Option<(Vec<Tensor>, Tensor)> = None;
        let mut kept = vec![None; taps.len()];
        let mut pending = Vec::with_capacity(self.schedule().len());
        for (visit, (layer, pass)) in self.schedule().into_iter().enumerate() {
            let lw = &self.layers[layer];
            if pass >= 2 && layer == lc.core_start {
                let (pre_h, pre_bs) = pre.clone().expect("pre-loop states");
                prev = Some((bs[pre_bs.len() + 1..].to_vec(), h.clone()));
                h = pre_h;
                bs = pre_bs;
            }
            let messages = if pass >= 2 {
                let (pbs, ph) = prev.as_ref().expect("previous pass");
                if pbs.len() > glue::MAX_STATES {
                    candle_core::bail!("forward_rows: {} block states for the messages", pbs.len());
                }
                let queries = &self.message_queries[layer - lc.core_start];
                let states = pbs.iter().map(|s| s.contiguous()).collect::<Result<Vec<_>>>()?;
                Some(g.messages_rows(&queries.contiguous()?, &states, &ph.contiguous()?, lv.glue_tree)?)
            } else {
                None
            };
            let LayerExperts::Source(src) = &self.experts[layer] else { unreachable!("checked by rows_refusal") };
            let src: &dyn MoeSource = src.as_ref();
            let slot_i = self.slot(layer, pass);
            let slot = &mut undo.cache().slots[slot_i];
            let (next, p) = lw.forward_rows_step(&self.cfg, &h, &bs, messages.as_ref(), src, slot, g, &lv)?;
            pending.push((slot_i, layer, p));
            if let Some(pr) = self.visit_probe.lock().expect("no panic holds this lock").as_mut() {
                pr();
            }
            if lw.boundary {
                bs.push(h.clone());
            }
            h = next;
            if pass == 0 && layer + 1 == lc.core_start {
                pre = Some((h.clone(), bs.clone()));
            }
            for (i, &v) in taps.iter().enumerate() {
                if v == visit {
                    kept[i] = Some(h.clone());
                }
            }
        }
        let taps = kept
            .into_iter()
            .zip(taps)
            .map(|(k, v)| k.ok_or_else(|| candle_core::Error::msg(format!("forward_rows: no visit {v}"))))
            .collect::<Result<Vec<_>>>()?;
        // The final input, its norm and the head, row by row: each the one-row step's bits.
        let mut normed = Vec::with_capacity(t);
        let mut logits = Vec::with_capacity(t);
        let wide = lv.rows.wide && self.out_proj.is_some();
        for r in 0..t {
            let one = |x: &Tensor| x.narrow(0, r, 1);
            let rbs = bs.iter().map(one).collect::<Result<Vec<_>>>()?;
            let hr = block_attn_res(&self.final_query, &rbs, &one(&h)?)?.remove(0);
            let hr = layers::rms_norm(&hr, &self.norm, eps)?;
            if !wide {
                logits.push(self.head_rows(&hr, &lv)?);
            }
            normed.push(hr);
        }
        let normed = Tensor::cat(&normed, 0)?;
        // The wide rows: one int4 head launch for the rows (`tv_emb_q4_xf_rows`,
        // each row's logits the one-row launch's) and one softcap, elementwise.
        let logits = if wide { self.head_rows(&normed, &lv)? } else { Tensor::cat(&logits, 0)? };
        Ok(RowsOut {
            logits,
            normed,
            taps,
            ids: ids.to_vec(),
            undo,
            pending,
        })
    }

    /// Keep the first `n` rows of `out` (0 to its row count): every slot
    /// forgets the other rows' keys and values, the convolution rings move
    /// past the `n` kept, and the cache holds `n` more tokens. The state is
    /// then that of `n` one-row steps. A refused count undoes the pass. A
    /// commit that fails inside a slot poisons the cache
    /// ([`InklingCache::commit_slots`]): every later forward refuses it.
    pub fn commit_rows(&self, out: RowsOut<'_>, n: usize) -> Result<()> {
        let RowsOut { ids, undo, pending, .. } = out;
        if n > ids.len() {
            candle_core::bail!("commit_rows: {n} of {} rows at {}", ids.len(), undo.len0());
        }
        let cache = undo.disarm();
        let lv = self.levers();
        let _census = crate::kernel_profile::scope(lv.kernel_profile);
        let g = self.glue.as_ref().expect("forward_rows checked it");
        if lv.pass.fused_commit {
            // Lead C: one table of every ring copy of the pass, one launch, then what each served commit left beside
            // the rings (their positions, the slots' lengths). The table is built and checked before anything moves;
            // any failure poisons the cache, as a served commit's does.
            let candle_core::Device::Cuda(dev) = &self.dev else { candle_core::bail!("commit_rows: the fused commit wants a CUDA device") };
            let stream = dev.cuda_stream();
            cache.commit_slots("commit_rows", |slots| {
                let visits = pending
                    .iter()
                    .map(|(slot_i, layer, p)| self.layers[*layer].commit_visit(&slots[*slot_i], p, &stream))
                    .collect::<Result<Vec<_>>>()?;
                let table = super::commit_table::plan(&visits, n).map_err(candle_core::Error::msg)?;
                super::commit_cuda::launch(&stream, &table)?;
                pending.iter().try_for_each(|(slot_i, layer, p)| self.layers[*layer].commit_settle(&mut slots[*slot_i], p, n))
            })?;
        } else {
            cache.commit_slots("commit_rows", |slots| {
                pending.iter().try_for_each(|(slot_i, layer, p)| self.layers[*layer].commit_rows(&mut slots[*slot_i], g, p, n))
            })?;
        }
        cache.len += n;
        cache.tokens.extend_from_slice(&ids[..n]);
        Ok(())
    }
}
