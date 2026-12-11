//! The levers of phase 1 of the Inkling 2 Mini CUDA decode step
//! (`proofs/preregistration-inkling-phase1-2026-12-11.md`): eight switches,
//! each meant to keep every logit bit, each off by default. Off, a visit runs
//! the served launches; a process can flip them between steps, so one card
//! job alternates the arms round by round (`inkrun --p1-ab`).
//!
//!   - `gate1`: `glue_gate_apply` at one channel a warp instead of 16.
//!   - `msghoist`: the messages of the twelve loop layers of a pass in one
//!     `glue_msg` launch at the pass's start, instead of one a visit.
//!   - `top8`: `p1_top8`, the selection listed by a warp ballot.
//!   - `bf16w`: the router and message-gate weights read as BF16 words.
//!   - `bar`: the block residual attention with its trees batched.
//!   - `prefetch`: idle blocks of `pre`, `post_attn` and the two expert
//!     rotations ask L2 for the rows the next launches stream.
//!   - `rotreg`: the expert rotations' Walsh-Hadamard stages in registers.
//!   - `downslot`: the down projection of the routed experts, one warp a slot.
//!
//! The switches are a process-wide mask, read at each launch. CUDA only:
//! `Inkling::set_phase1` refuses a non-zero mask elsewhere.

use std::sync::atomic::{AtomicU32, Ordering};

pub const GATE1: u32 = 1;
pub const MSGHOIST: u32 = 2;
pub const TOP8: u32 = 4;
pub const BF16W: u32 = 8;
pub const BAR: u32 = 16;
pub const PREFETCH: u32 = 32;
pub const ROTREG: u32 = 64;
pub const DOWNSLOT: u32 = 128;
pub const ALL: u32 = 255;
/// The five levers that each gained alone on the L4 on 2026-12-11
/// (`docs/mesures/inkling-phase1-l4-2026-12-11.txt`): gate1, msghoist, top8,
/// bf16w, rotreg. Preregistered as one arm in
/// `proofs/preregistration-inkling-phase1-five-2026-12-11.md`.
pub const FIVE: u32 = GATE1 | MSGHOIST | TOP8 | BF16W | ROTREG;

/// The levers by name, in the order of the prereg's table.
pub const LEVERS: [(&str, u32); 8] = [
    ("gate1", GATE1),
    ("msghoist", MSGHOIST),
    ("top8", TOP8),
    ("bf16w", BF16W),
    ("bar", BAR),
    ("prefetch", PREFETCH),
    ("rotreg", ROTREG),
    ("downslot", DOWNSLOT),
];

/// Bytes of the attention product rows a visit's `pre` prefetches at most:
/// the head of the stream `ad_products` reads next. Fixed by the prereg.
pub const PF_ROWS_CAP: usize = 16 << 20;

static MASK: AtomicU32 = AtomicU32::new(0);

/// Whether lever `bit` is on.
pub fn on(bit: u32) -> bool {
    MASK.load(Ordering::Relaxed) & bit != 0
}

/// The current mask.
pub fn mask() -> u32 {
    MASK.load(Ordering::Relaxed)
}

/// Set the mask; `Inkling::set_phase1` checks the device and builds what the
/// levers need first.
pub(crate) fn store(mask: u32) {
    MASK.store(mask, Ordering::Relaxed);
}

/// `none`, `all`, `five`, or lever names separated by `+`; any other word refused.
pub fn parse(s: &str) -> Result<u32, String> {
    match s {
        "none" | "base" => return Ok(0),
        "all" => return Ok(ALL),
        "five" => return Ok(FIVE),
        _ => {}
    }
    let mut m = 0;
    for w in s.split(['+', ',']) {
        match LEVERS.iter().find(|(n, _)| *n == w) {
            Some((_, b)) => m |= b,
            None => return Err(format!("phase 1 lever {w:?}: one of none, all, five, {}", LEVERS.map(|l| l.0).join(", "))),
        }
    }
    Ok(m)
}

/// The mask's name: `base`, `all`, `five`, or the levers joined by `+`.
pub fn name(mask: u32) -> String {
    match mask {
        0 => "base".into(),
        ALL => "all".into(),
        FIVE => "five".into(),
        m => LEVERS.iter().filter(|(_, b)| m & b != 0).map(|(n, _)| *n).collect::<Vec<_>>().join("+"),
    }
}

/// Prefetch blocks for `bytes`, at `threads` a block and about eight lines a
/// thread, between 1 and 128.
pub fn pf_blocks(bytes: usize, threads: usize) -> usize {
    bytes.div_ceil(128).div_ceil(threads * 8).clamp(1, 128)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_name_round_trip() {
        assert_eq!(parse("none").unwrap(), 0);
        assert_eq!(parse("all").unwrap(), ALL);
        assert_eq!(parse("gate1+bar").unwrap(), GATE1 | BAR);
        assert_eq!(parse("downslot,rotreg").unwrap(), DOWNSLOT | ROTREG);
        assert!(parse("gate").is_err());
        assert!(parse("").is_err());
        for (n, b) in LEVERS {
            assert_eq!(name(b), n);
            assert_eq!(parse(n).unwrap(), b);
        }
        assert_eq!(name(ALL), "all");
        assert_eq!(parse("five").unwrap(), parse("gate1+msghoist+top8+bf16w+rotreg").unwrap());
        assert_eq!(name(FIVE), "five");
        assert_eq!(name(0), "base");
        assert_eq!(LEVERS.iter().fold(0, |m, l| m | l.1), ALL);
    }

    #[test]
    fn prefetch_blocks_are_bounded() {
        assert_eq!(pf_blocks(0, 1024), 1);
        assert_eq!(pf_blocks(PF_ROWS_CAP, 1024), 16);
        assert_eq!(pf_blocks(1 << 40, 256), 128);
    }
}
