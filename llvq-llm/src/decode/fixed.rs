//! The plain loop and the fixed-k loop: one served step a token, or `k` drafts of one source a pass through the
//! target's rows pass and the token gate. Every model's fixed-k decoding runs here: Inkling's block drafter on CUDA and
//! on Metal, Qwen's drafter model and its copy source on 4E's chain verify ([`crate::speculative`]).

use candle_core::Result;

use super::auto::{gate_of, GenOut};
use super::{Committed, DraftSource, Emit, Target};

/// Plain greedy decoding from `first` (the target's pick after what its cache holds): one served step a token, up to
/// `max_new` tokens or a stop token (not kept), each token handed to `em` before the step that follows it.
pub(crate) fn plain_loop<T: Target>(t: &mut T, first: u32, max_new: usize, em: &mut Emit) -> Result<GenOut> {
    let stop = t.stop_tokens().to_vec();
    let (mut anchor, mut margin) = (first, t.margin(0));
    let mut out = GenOut::default();
    let t1 = t.now();
    while out.tokens.len() < max_new && !stop.contains(&anchor) {
        out.tokens.push(anchor);
        out.margins.extend(margin);
        if !em.flush(&out.tokens) || out.tokens.len() == max_new {
            break;
        }
        let tp = t.now();
        anchor = t.step(anchor, false)?.0;
        margin = t.margin(0);
        out.passes += 1;
        out.pass_log.push((1, 0, t.now() - tp, 0.0));
    }
    em.flush(&out.tokens);
    out.cancelled = em.cancelled();
    out.decode_s = t.now() - t1;
    out.stopped = !out.cancelled && out.tokens.len() < max_new;
    Ok(out)
}

/// Greedy decoding with up to `k` drafts a pass from `src` ([`DraftSource::block`]), from `first` (the target's pick
/// after `prompt`, which its cache holds). A pass of no draft is a served step; a pass of drafts is a rows pass whose
/// drafts are kept while they equal the target's picks, and which commits what plain decoding would have fed
/// ([`super::auto::rows_to_commit`]). The emitted tokens are the target's greedy picks whatever the source drafts, each
/// pass's handed to `em` before the next pass.
pub(crate) fn fixed_loop<T: Target, S: DraftSource<T>>(
    t: &mut T,
    src: &mut S,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    k: usize,
    em: &mut Emit,
) -> Result<GenOut> {
    if k == 0 || k + 1 > t.max_rows() {
        candle_core::bail!("decode: {k} drafts a pass, the target's rows pass takes 1 to {}", t.max_rows().saturating_sub(1));
    }
    let stop = t.stop_tokens().to_vec();
    let taps = src.needs_taps();
    let (mut anchor, mut margin) = (first, t.margin(0));
    let mut out = GenOut { hist: vec![0; k + 1], ..Default::default() };
    // The text so far, for a source that copies: the prompt and every emitted token.
    let mut text = prompt.to_vec();
    let t1 = t.now();
    'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
        out.tokens.push(anchor);
        out.margins.extend(margin);
        text.push(anchor);
        if !em.flush(&out.tokens) || out.tokens.len() == max_new {
            break;
        }
        let room = max_new - out.tokens.len();
        let td = t.now();
        let drafts = src.block(t, &text, anchor, k, room)?;
        let ds = t.now() - td;
        out.draft_s += ds;
        if drafts.len() > k {
            candle_core::bail!("decode: a source asked for {k} drafts made {}", drafts.len());
        }
        let tr = t.now();
        if drafts.is_empty() {
            let (p, x) = t.step(anchor, taps)?;
            src.observe(t, x, Committed::Step)?;
            anchor = p;
            margin = t.margin(0);
            out.passes += 1;
            out.hist[0] += 1;
            out.pass_log.push((1, 0, t.now() - tr, ds));
            continue;
        }
        let mut rows = Vec::with_capacity(drafts.len() + 1);
        rows.push(anchor);
        rows.extend_from_slice(&drafts);
        let gate = gate_of(&drafts, &stop, room);
        let (picks, a, x) = t.rows(&rows, taps, &gate)?;
        src.observe(t, x, Committed::Rows)?;
        src.result(t, &drafts, a)?;
        out.passes += 1;
        out.drafted += drafts.len();
        out.accepted += a;
        out.hist[a] += 1;
        out.pass_log.push((rows.len(), a, t.now() - tr, ds));
        for (i, &d) in drafts[..a].iter().enumerate() {
            if stop.contains(&d) || out.tokens.len() == max_new {
                break 'gen;
            }
            out.tokens.push(d);
            out.margins.extend(t.margin(i));
            text.push(d);
        }
        anchor = picks[a];
        margin = t.margin(a);
    }
    em.flush(&out.tokens);
    out.cancelled = em.cancelled();
    out.decode_s = t.now() - t1;
    out.stopped = !out.cancelled && out.tokens.len() < max_new;
    Ok(out)
}
