//! Drafts copied from the context ("prompt lookup"), host side only.
//!
//! When the last `n` tokens of the text so far (prompt and emitted tokens) occur earlier in it, the tokens that
//! followed that earlier occurrence are proposed as drafts. The longest `n` in `n_min..=n_max` that matches wins,
//! and among the occurrences of that `n` the most recent one. The drafter only proposes: a caller keeps a draft
//! only when the target picks the same token at that row, so the emitted tokens are the target's own choices.
//!
//! With `follow` on ([`propose_from`]), a copy that is under way keeps its source: where the last copy was read
//! from, moved on by the tokens emitted since, is taken first when the text's last tokens still match there. This
//! keeps a rewrite of a file aligned on the file when its short n-grams also occur closer in the output.

/// The matcher's settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyConfig {
    /// Shortest suffix that may match.
    pub n_min: usize,
    /// Longest suffix tried first.
    pub n_max: usize,
    /// Whether a copy under way keeps its source ([`propose_from`]).
    pub follow: bool,
}

impl Default for CopyConfig {
    fn default() -> Self {
        CopyConfig { n_min: 2, n_max: 4, follow: false }
    }
}

/// A copy found in the context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyDraft {
    /// The suffix length that matched.
    pub n: usize,
    /// Where the copied tokens start in the text.
    pub from: usize,
    /// Up to `k` tokens that followed the earlier occurrence.
    pub tokens: Vec<u32>,
}

/// Up to `k` drafts copied from `text` after its last `n` tokens, the longest `n` first; `None` when no suffix of
/// length `n_min..=n_max` occurs earlier, or when `k` is 0.
pub fn propose(text: &[u32], k: usize, cfg: CopyConfig) -> Option<CopyDraft> {
    if k == 0 || cfg.n_min == 0 || cfg.n_min > cfg.n_max {
        return None;
    }
    let len = text.len();
    for n in (cfg.n_min..=cfg.n_max).rev() {
        if n >= len {
            continue;
        }
        let suffix = &text[len - n..];
        // An earlier occurrence ends at `end` (exclusive) with `end < len`, so at least one token follows it.
        // Scan from the most recent.
        for end in (n..len).rev() {
            if &text[end - n..end] == suffix {
                let tokens: Vec<u32> = text[end..len.min(end + k)].to_vec();
                return Some(CopyDraft { n, from: end, tokens });
            }
        }
    }
    None
}

/// [`propose`], except that `prefer`, a position of `text`, is taken first when `cfg.follow` is on and the `n_min`
/// to `n_max` tokens before it equal the text's last tokens (the longest such `n` is reported).
pub fn propose_from(text: &[u32], k: usize, cfg: CopyConfig, prefer: Option<usize>) -> Option<CopyDraft> {
    if k == 0 || cfg.n_min == 0 || cfg.n_min > cfg.n_max {
        return None;
    }
    let len = text.len();
    if let Some(p) = prefer.filter(|&p| cfg.follow && p < len) {
        let mut n = 0;
        while n < cfg.n_max && n < p && text[p - 1 - n] == text[len - 1 - n] {
            n += 1;
        }
        if n >= cfg.n_min {
            return Some(CopyDraft { n, from: p, tokens: text[p..len.min(p + k)].to_vec() });
        }
    }
    propose(text, k, cfg)
}

/// Tokens before `src` equal to the last tokens of `text`, counted back from both, at most `cap`: how long the
/// text has followed the copy source that ends at `src` (the gate's evidence, [`CopyGate`]).
pub fn run_before(text: &[u32], src: usize, cap: usize) -> usize {
    let len = text.len();
    let src = src.min(len);
    let mut n = 0;
    while n < cap && n < src && text[src - 1 - n] == text[len - 1 - n] {
        n += 1;
    }
    n
}

/// When a copy may be verified (`inkrun --spec-draft copy-gate+head`): only once the text has followed a copy
/// source for `open_at` tokens in a row ([`run_before`] of the matcher's proposal), the mark of a rewrite of the
/// prompt or of the text. Open, every pass is the copy loop's; it closes after `close_after` copied passes in a row
/// that kept no draft, and opens again on the same evidence. Closed, the pass is the head's as if no copy source
/// existed: the matcher still runs on the host (microseconds a pass, `docs/mesures/inkling-copy-gate-2026-12-12.txt`)
/// and nothing else changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyGate {
    pub open_at: usize,
    pub close_after: usize,
}

impl CopyGate {
    /// The gate replayed on the L40S copy record (`ops/inkling/copy_gate_replay.py`): no prompt of reasoning, code or
    /// chat follows a source for more than 38 tokens there, and the two edits open it once each.
    pub const DEFAULT: CopyGate = CopyGate { open_at: 64, close_after: 3 };
}

/// The state of a [`CopyGate`] during one generation: closed at the start.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GateState {
    pub open: bool,
    /// Copied passes in a row that kept no draft, while open.
    misses: usize,
    /// Times the gate opened.
    pub opens: usize,
}

impl GateState {
    /// A proposal whose source the text has followed for `run` tokens: opens a closed gate at `g.open_at`. Returns
    /// whether the gate is open.
    pub fn see(&mut self, g: CopyGate, run: usize) -> bool {
        if !self.open && run >= g.open_at {
            (self.open, self.misses) = (true, 0);
            self.opens += 1;
        }
        self.open
    }

    /// A copied pass kept `kept` drafts: `g.close_after` passes in a row that kept none close the gate.
    pub fn result(&mut self, g: CopyGate, kept: usize) {
        self.misses = if kept > 0 { 0 } else { self.misses + 1 };
        if self.misses >= g.close_after {
            (self.open, self.misses) = (false, 0);
        }
    }
}

/// How many copied drafts the auto loop proposes a pass ([`super::auto`]'s `CalibratedRule`), on a target whose rows
/// pass may hold more than eight rows (`--rows-max 16`). Deterministic, read from the copied passes alone:
///
/// - the width starts at [`CopyWidth::BASE`] drafts, an 8-row pass, the width every copy had before 16 rows;
/// - a copied pass that proposed the full width and kept every draft grows it: `w` drafts become `2 (w + 1) - 1`, an
///   8-row pass becomes a 16-row one, capped at the target's `max_rows - 1`;
/// - a copied pass that kept fewer than half its drafts shrinks it back to [`CopyWidth::BASE`];
/// - any other copied pass leaves it.
///
/// A target of eight rows or fewer never moves it: its width is `max_rows - 1`, the width before this rule, so the
/// decisions on an 8-row target are those recorded before it (`the_cuda_rule_decides_as_recorded`). How many of the
/// proposed drafts a pass verifies is still the cost model's ([`super::auto`]'s `copy_count`); the width bounds the
/// proposal, so a copy rejected late does not keep paying for a 16-row pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyWidth {
    now: usize,
    base: usize,
    max: usize,
}

impl CopyWidth {
    /// Drafts of an 8-row pass: an anchor and seven drafts.
    pub const BASE: usize = 7;

    /// The width of a target whose rows pass holds `max_rows` rows (at least 1).
    pub fn new(max_rows: usize) -> Self {
        let max = max_rows.saturating_sub(1);
        let base = Self::BASE.min(max);
        CopyWidth { now: base, base, max }
    }

    /// The drafts the next copied pass may propose.
    pub fn drafts(&self) -> usize {
        self.now
    }

    /// A copied pass verified `n` drafts and kept `kept`.
    pub fn after(&mut self, n: usize, kept: usize) {
        if n == self.now && kept == n && self.now < self.max {
            self.now = (2 * (self.now + 1) - 1).min(self.max);
        } else if 2 * kept < n {
            self.now = self.base;
        }
    }
}

/// The copy matcher as a draft source of any target, for the fixed-k loop ([`super::fixed::FixedRule`]): up to
/// `min(k, room - 1)` tokens a pass from [`propose`], none when no suffix matches (the pass is then a served step).
/// With `probe > 0`, a pass drafts one token until `probe` drafted tokens in a row were kept, then up to `k`; a pass
/// that loses a draft goes back to one (Qwen's `lookup-n<N>p<P>` arms, [`crate::speculative::LookupPolicy`]).
#[derive(Debug, Clone)]
pub struct CopySource {
    pub cfg: CopyConfig,
    pub probe: usize,
    /// Drafted tokens kept in a row.
    streak: usize,
    /// Passes that proposed drafts, and nanoseconds in the matcher.
    pub launches: usize,
    pub ns: u64,
}

impl CopySource {
    pub fn new(cfg: CopyConfig, probe: usize) -> Self {
        CopySource { cfg, probe, streak: 0, launches: 0, ns: 0 }
    }
}

impl<T: super::Target> super::DraftSource<T> for CopySource {
    fn needs_taps(&self) -> bool {
        false
    }

    fn reset(&mut self) -> candle_core::Result<()> {
        self.streak = 0;
        Ok(())
    }

    fn block(&mut self, _t: &mut T, text: &[u32], _anchor: u32, k: usize, room: usize) -> candle_core::Result<Vec<u32>> {
        let mut kk = k.min(room.saturating_sub(1));
        if self.probe > 0 && self.streak < self.probe {
            kk = kk.min(1);
        }
        let t0 = std::time::Instant::now();
        let d = propose(text, kk, self.cfg).map(|c| c.tokens).unwrap_or_default();
        self.ns += t0.elapsed().as_nanos() as u64;
        self.launches += usize::from(!d.is_empty());
        Ok(d)
    }

    fn result(&mut self, _t: &mut T, drafts: &[u32], kept: usize) -> candle_core::Result<()> {
        self.streak = if kept == drafts.len() { self.streak + kept } else { 0 };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The width grows after a full copy kept whole, shrinks after a copy mostly refused, and never moves on a target
    /// of eight rows.
    #[test]
    fn the_copy_width_grows_on_full_copies_and_shrinks_on_refusals() {
        let mut w = CopyWidth::new(16);
        assert_eq!(w.drafts(), 7);
        w.after(5, 5); // short of the width: no growth
        assert_eq!(w.drafts(), 7);
        w.after(7, 6); // one refused: stays
        assert_eq!(w.drafts(), 7);
        w.after(7, 7);
        assert_eq!(w.drafts(), 15);
        w.after(15, 15); // at the cap
        assert_eq!(w.drafts(), 15);
        w.after(15, 8); // more than half kept: stays
        assert_eq!(w.drafts(), 15);
        w.after(15, 7); // fewer than half: back to an 8-row pass
        assert_eq!(w.drafts(), 7);
        w.after(1, 0);
        assert_eq!(w.drafts(), 7);
        // Eight rows: the width before the rule, whatever the passes.
        let mut e = CopyWidth::new(8);
        for (n, k) in [(7, 7), (7, 0), (3, 3), (7, 7)] {
            e.after(n, k);
            assert_eq!(e.drafts(), 7);
        }
        // Fewer rows than the base: the target's own width.
        let mut s = CopyWidth::new(4);
        s.after(3, 3);
        assert_eq!(s.drafts(), 3);
        assert_eq!(CopyWidth::new(1).drafts(), 0);
        // Twelve rows: grows to the cap, 11.
        let mut m = CopyWidth::new(12);
        m.after(7, 7);
        assert_eq!(m.drafts(), 11);
    }

    const C: CopyConfig = CopyConfig { n_min: 2, n_max: 4, follow: false };
    const F: CopyConfig = CopyConfig { n_min: 2, n_max: 4, follow: true };

    #[test]
    fn follow_keeps_the_source_of_a_copy_under_way() {
        // The file [1 2 3 4 8 1 2 3 4 9] is being copied, the output so far [1 2 3 4 8 1 2 3 4]. The most recent
        // [1 2 3 4] is the output's first one (end 15, then 8); the aligned source ends at 9 (then 9).
        let t = [1, 2, 3, 4, 8, 1, 2, 3, 4, 9, 0, 1, 2, 3, 4, 8, 1, 2, 3, 4];
        assert_eq!(propose(&t, 1, F).unwrap().tokens, vec![8]);
        assert_eq!(propose_from(&t, 1, C, Some(9)).unwrap().tokens, vec![8], "follow off ignores prefer");
        let d = propose_from(&t, 2, F, Some(9)).unwrap();
        assert_eq!((d.n, d.from, d.tokens), (4, 9, vec![9, 0]));
        // A source that no longer matches falls back to the plain search.
        assert_eq!(propose_from(&t, 1, F, Some(10)), propose(&t, 1, F));
        // Out of the text, or none: ignored.
        assert_eq!(propose_from(&t, 1, F, Some(20)), propose(&t, 1, F));
        assert_eq!(propose_from(&t, 1, F, None), propose(&t, 1, F));
        assert_eq!(propose_from(&t, 0, F, Some(9)), None);
    }

    #[test]
    fn follow_matches_a_brute_force_reference() {
        let mut x = 777u32;
        let text: Vec<u32> = (0..200)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (x >> 16) % 3
            })
            .collect();
        for len in 1..text.len() {
            let t = &text[..len];
            for p in 0..=len {
                let got = propose_from(t, 3, F, Some(p));
                let n = (1..=F.n_max.min(p)).take_while(|&n| t[p - n..p] == t[len - n..]).last().unwrap_or(0);
                let want = if p < len && n >= F.n_min {
                    Some(CopyDraft { n, from: p, tokens: t[p..len.min(p + 3)].to_vec() })
                } else {
                    propose(t, 3, F)
                };
                assert_eq!(got, want, "len {len} p {p}");
            }
        }
    }

    #[test]
    fn copies_what_followed() {
        // ... 1 2 3 4 5 6 ... 1 2 3 -> 4 5 6
        let t = [9, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3];
        let d = propose(&t, 3, C).unwrap();
        assert_eq!(d, CopyDraft { n: 3, from: 4, tokens: vec![4, 5, 6] });
    }

    #[test]
    fn longest_suffix_wins() {
        // Suffix [7 1 2] occurs once, after 7; suffix [1 2] occurs more recently, after 5.
        let t = [7, 1, 2, 30, 31, 5, 1, 2, 40, 41, 7, 1, 2];
        let d = propose(&t, 2, C).unwrap();
        assert_eq!(d.n, 3);
        assert_eq!(d.tokens, vec![30, 31]);
    }

    #[test]
    fn most_recent_occurrence_of_a_length() {
        let t = [1, 2, 10, 1, 2, 20, 1, 2];
        let d = propose(&t, 1, C).unwrap();
        assert_eq!((d.n, d.from, d.tokens), (2, 5, vec![20]));
    }

    #[test]
    fn capped_at_k_and_at_the_end_of_the_text() {
        let t = [1, 2, 3, 1, 2];
        assert_eq!(propose(&t, 5, C).unwrap().tokens, vec![3, 1, 2]);
        assert_eq!(propose(&t, 1, C).unwrap().tokens, vec![3]);
        // A run repeats itself: the overlapping occurrence is allowed.
        let r = [5, 5, 5, 5];
        assert_eq!(propose(&r, 4, C).unwrap().tokens, vec![5]);
    }

    #[test]
    fn no_match_and_degenerate_settings() {
        assert_eq!(propose(&[1, 2, 3, 4, 5], 3, C), None);
        assert_eq!(propose(&[1, 2, 1, 2], 0, C), None);
        assert_eq!(propose(&[1, 2], 3, C), None);
        assert_eq!(propose(&[1, 2, 1, 2], 3, CopyConfig { n_min: 3, n_max: 2, follow: false }), None);
        // A single repeated token is under n_min = 2.
        assert_eq!(propose(&[4, 8, 9, 4], 3, C), None);
        assert_eq!(propose(&[4, 8, 9, 4], 3, CopyConfig { n_min: 1, n_max: 4, follow: false }).unwrap().tokens, vec![8, 9, 4]);
    }

    #[test]
    fn matches_a_brute_force_reference() {
        // A small LCG text over 4 symbols, every prefix, every k: the reference tries every n and every end.
        let mut x = 12345u32;
        let text: Vec<u32> = (0..300)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (x >> 16) % 4
            })
            .collect();
        for len in 0..text.len() {
            let t = &text[..len];
            for k in 0..6 {
                let mut want = None;
                'n: for n in (C.n_min..=C.n_max).rev() {
                    if k == 0 || n >= len {
                        continue;
                    }
                    let mut best = None;
                    for end in n..len {
                        if t[end - n..end] == t[len - n..] {
                            best = Some(end);
                        }
                    }
                    if let Some(end) = best {
                        want = Some(CopyDraft { n, from: end, tokens: t[end..(end + k).min(len)].to_vec() });
                        break 'n;
                    }
                }
                assert_eq!(propose(t, k, C), want, "len {len} k {k}");
            }
        }
    }

    #[test]
    fn run_before_counts_the_text_that_followed_a_source() {
        // The text [1 2 3 4 5 | 9 | 2 3 4 5]: before position 5 (the 5 then 9) four tokens equal the last four.
        let t = [1, 2, 3, 4, 5, 9, 2, 3, 4, 5];
        assert_eq!(run_before(&t, 5, 64), 4);
        assert_eq!(run_before(&t, 5, 3), 3);
        assert_eq!(run_before(&t, 0, 64), 0);
        assert_eq!(run_before(&t, 3, 64), 0);
        // A source at the end compares the text with itself, up to the cap; one past the end is the end.
        assert_eq!(run_before(&t, t.len(), 7), 7);
        assert_eq!(run_before(&t, t.len() + 4, 7), 7);
        // Against a reference over every source of a small text.
        let mut x = 99u32;
        let text: Vec<u32> = (0..120)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (x >> 16) % 2
            })
            .collect();
        for len in 0..text.len() {
            let t = &text[..len];
            for src in 0..=len {
                let want = (0..=src.min(9)).take_while(|&n| t[src - n..src] == t[len - n..]).last().unwrap_or(0);
                assert_eq!(run_before(t, src, 9), want, "len {len} src {src}");
            }
        }
    }

    #[test]
    fn the_gate_opens_on_evidence_and_closes_on_misses() {
        let g = CopyGate { open_at: 5, close_after: 3 };
        let mut s = GateState::default();
        assert!(!s.open);
        for run in [0, 2, 4, 4] {
            assert!(!s.see(g, run), "{run}");
        }
        assert!(s.see(g, 5));
        assert_eq!(s.opens, 1);
        // Open, the evidence no longer matters: only copied passes close it.
        assert!(s.see(g, 0));
        s.result(g, 0);
        s.result(g, 0);
        s.result(g, 2);
        s.result(g, 0);
        s.result(g, 0);
        assert!(s.see(g, 0), "a kept draft resets the misses");
        s.result(g, 0);
        assert!(!s.see(g, 4), "three misses in a row close it");
        assert!(s.see(g, 9));
        assert_eq!(s.opens, 2);
        assert_eq!(CopyGate::DEFAULT, CopyGate { open_at: 64, close_after: 3 });
    }
}
