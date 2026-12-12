//! Drafts copied from the context ("prompt lookup"), host side only.
//!
//! When the last `n` tokens of the text so far (prompt and emitted tokens) occur earlier in it, the tokens that
//! followed that earlier occurrence are proposed as drafts. The longest `n` in `n_min..=n_max` that matches wins,
//! and among the occurrences of that `n` the most recent one. The drafter only proposes: a caller keeps a draft
//! only when the target picks the same token at that row, so the emitted tokens are the target's own choices.

/// The matcher's settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyConfig {
    /// Shortest suffix that may match.
    pub n_min: usize,
    /// Longest suffix tried first.
    pub n_max: usize,
}

impl Default for CopyConfig {
    fn default() -> Self {
        CopyConfig { n_min: 2, n_max: 4 }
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

#[cfg(test)]
mod tests {
    use super::*;

    const C: CopyConfig = CopyConfig { n_min: 2, n_max: 4 };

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
        assert_eq!(propose(&[1, 2, 1, 2], 3, CopyConfig { n_min: 3, n_max: 2 }), None);
        // A single repeated token is under n_min = 2.
        assert_eq!(propose(&[4, 8, 9, 4], 3, C), None);
        assert_eq!(propose(&[4, 8, 9, 4], 3, CopyConfig { n_min: 1, n_max: 4 }).unwrap().tokens, vec![8, 9, 4]);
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
}
