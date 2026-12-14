//! The phase clock of `inkrun`'s measurement flag: the parts of a forward, the switch and the
//! accumulator one mark charges. One file because the three share two statics and nothing else.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use candle_core::{Device, Result};

/// The parts of a forward.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The embedding rows and their norm.
    Embed,
    /// The output head and its softcap.
    Head,
    /// The logits read back to the host.
    Readback,
    /// Router product, sigmoid, read back, top-k on the host.
    Routing,
    /// The attention projections (query, key, value, relative, sink,
    /// gate, output) with their clips and scales.
    AttnProducts,
    /// Relative bias and mask, scores, sinks, softmax, value product.
    AttnScores,
    /// The cache append and the copies of what it holds.
    CacheCopies,
    /// The four short convolutions of a visit.
    Convolutions,
    /// Block residuals, message gates, norms, residual adds.
    NormsGates,
    /// The MoE call.
    Moe,
    /// Whatever no other mark charged.
    Other,
}

pub const ALL: [Phase; 11] = [
    Phase::Embed,
    Phase::Head,
    Phase::Readback,
    Phase::Routing,
    Phase::AttnProducts,
    Phase::AttnScores,
    Phase::CacheCopies,
    Phase::Convolutions,
    Phase::NormsGates,
    Phase::Moe,
    Phase::Other,
];

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Phase::Embed => "embed",
            Phase::Head => "head",
            Phase::Readback => "readback",
            Phase::Routing => "routing",
            Phase::AttnProducts => "attention_products",
            Phase::AttnScores => "attention_scores_softmax",
            Phase::CacheCopies => "cache_append_copies",
            Phase::Convolutions => "convolutions",
            Phase::NormsGates => "norms_gates_residual",
            Phase::Moe => "moe",
            Phase::Other => "other",
        }
    }
}

static ON: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<(Instant, [f64; 11])>> = Mutex::new(None);

/// Drain `dev` and start charging from now.
pub fn start(dev: &Device) -> Result<()> {
    dev.synchronize()?;
    *STATE.lock().expect("no panic holds this lock") = Some((Instant::now(), [0.0; 11]));
    ON.store(true, Ordering::SeqCst);
    Ok(())
}

/// Stop and return the seconds charged to each part, in the order of [`ALL`].
pub fn stop() -> [f64; 11] {
    ON.store(false, Ordering::SeqCst);
    STATE.lock().expect("no panic holds this lock").take().map(|s| s.1).unwrap_or([0.0; 11])
}

/// Drain `dev` and charge the time since the last mark to `p`.
#[inline]
pub fn mark(dev: &Device, p: Phase) -> Result<()> {
    if !ON.load(Ordering::Relaxed) {
        return Ok(());
    }
    dev.synchronize()?;
    let now = Instant::now();
    if let Some((last, acc)) = STATE.lock().expect("no panic holds this lock").as_mut() {
        acc[p as usize] += now.duration_since(*last).as_secs_f64();
        *last = now;
    }
    Ok(())
}

/// Named switches a measurement turns on and off between decode steps (`inkrun --alternate`), read at each
/// dispatch site that has one. Off by default; a name never set reads off. Two families: `skip_<part>`, an
/// ablation that replaces a part of a one-row visit by zeros of its shape (the values then mean nothing: a
/// timing instrument only), and the night's levers of 2026-12-11, each a class-A path whose default is the
/// served one.
///
/// The names are resolved once, when they are set ([`set_switches`]), into a [`Switches`] of booleans; a dispatch
/// site reads a field of it. `None` is the served state: no ablation, every lever at its default, no duplicate.
static SWITCHES: std::sync::RwLock<Option<Switches>> = std::sync::RwLock::new(None);

/// The switches resolved from their names: each ablation of [`SKIPS`], each lever of [`LEVERS`] (its default
/// flipped by `flip_<name>`), and the kernels a `dup_<name>` encodes twice.
#[derive(Debug, Clone, PartialEq)]
pub struct Switches {
    pub skip: [bool; SKIPS.len()],
    pub lever: [bool; LEVERS.len()],
    pub dup: Vec<String>,
}

impl Switches {
    /// The served state: no ablation, every lever at its default, no duplicate.
    pub fn served() -> Self {
        Self::resolve(&[])
    }

    /// The switches named `on` (every other one off), resolved.
    pub fn resolve(on: &[String]) -> Self {
        let has = |n: &str| on.iter().any(|x| x == n);
        Switches {
            skip: SKIPS.map(has),
            lever: LEVERS.map(|(n, d)| d != on.iter().any(|x| x.strip_prefix("flip_") == Some(n))),
            dup: on.iter().filter_map(|x| x.strip_prefix("dup_")).map(str::to_string).collect(),
        }
    }
}

/// The ablations [`switch`] knows, by name. A part outside this list is refused by `inkrun`.
pub const SKIPS: [&str; 8] =
    ["skip_pre", "skip_attn", "skip_scores", "skip_attn_out", "skip_post_attn", "skip_moe", "skip_post_mlp", "skip_head"];

/// Whether `name` is on.
#[inline]
pub fn switch(name: &str) -> bool {
    let s = SWITCHES.read().expect("no panic holds this lock");
    match (s.as_ref(), SKIPS.iter().position(|n| *n == name)) {
        (Some(s), Some(i)) => s.skip[i],
        _ => false,
    }
}

/// Set the switches that are on (every other one off), resolved once here; none is the served state.
pub fn set_switches(on: &[String]) {
    *SWITCHES.write().expect("no panic holds this lock") = if on.is_empty() { None } else { Some(Switches::resolve(on)) };
}

/// How many times a dispatch site encodes its kernel: 2 when `dup_<name>` is on (a timing instrument: the
/// second dispatch rewrites the same outputs, and a kernel that advances a ring advances it twice), else 1.
#[inline]
pub fn dups(name: &str) -> usize {
    let s = SWITCHES.read().expect("no panic holds this lock");
    match s.as_ref() {
        Some(s) if s.dup.iter().any(|n| n == name) => 2,
        _ => 1,
    }
}

/// The levers of the night of 2026-12-11 (prereg `inkling-mac-nuit-2026-12-11`), by name, with the default each
/// one serves. Every lever but `attn_q8` keeps the logits byte for byte; `flip_<name>` among the switches turns it
/// to the other side for a measurement (`inkrun --alternate`), and nothing else does.
pub const LEVERS: [(&str, bool); 14] = [
    // Gate and up of the fused one-row MoE call reading the activation from device memory, no tile, no barrier.
    ("gu_dev", true),
    // The glue's block residual (pre, post_attn, messages): every source's sums in one pass and one reduction.
    ("bar_merged", false),
    // Class B: the attention rows of launch 1 and `wo` read as int8 (needs `LLVQ_NIGHT_ATTN_Q8` at load). Strictly
    // opt-in: serving it is the operator's decision.
    ("attn_q8", false),
    // The MoE rotations write each block's values in the order the Tetra dot reads them; gate/up and down read
    // them with contiguous loads (implies the device-read gate/up and the one-simdgroup-a-slot down).
    ("x_perm", false),
    // `down` of the fused one-row call with two output rows a threadgroup (one-simdgroup-a-slot path only).
    ("down_r2", true),
    // The BF16 attention products and out with two rows a SIMD-group, each row's served order.
    ("attn_r2", true),
    // Gate/up of the device-read kernel with two or four output rows a simdgroup (four wins when both are on).
    ("gu_r2", true),
    ("gu_r4", false),
    // `down` with four output rows a threadgroup (wins over down_r2).
    ("down_r4", false),
    // The BF16 attention products and out with four rows a SIMD-group (wins over attn_r2).
    ("attn_r4", false),
    // `glue_top8` with the scores staged in threadgroup memory and the selected experts placed in parallel.
    ("top8_par", true),
    // The message gate's down and apply launches and the router with their loads issued ahead, the same sums.
    ("glue_unroll", true),
    // The attention scores' key loads issued eight at a time ahead of each position's fma chain.
    ("scores_unroll", true),
    // The BF16 attention products and out with each lane's loads three strides ahead (takes effect over attn_r2).
    ("prod_unroll", false),
];

/// Whether lever `name` is on: its default, flipped when `flip_<name>` is set.
#[inline]
pub fn lever(name: &str) -> bool {
    let i = LEVERS.iter().position(|(n, _)| *n == name).expect("a lever of LEVERS");
    let s = SWITCHES.read().expect("no panic holds this lock");
    match s.as_ref() {
        Some(s) => s.lever[i],
        None => LEVERS[i].1,
    }
}

#[cfg(test)]
mod switch_tests {
    use super::*;

    /// The resolved switches read as the names did: an ablation on by its name, a lever at its default unless
    /// `flip_<name>` is set, a kernel twice under `dup_<name>`, and nothing set is the served state.
    #[test]
    fn resolved_switches_read_as_their_names() {
        let names: Vec<String> = ["skip_moe", "flip_gu_dev", "flip_x_perm", "dup_head-int4", "other"].map(String::from).into();
        let s = Switches::resolve(&names);
        for (i, n) in SKIPS.iter().enumerate() {
            assert_eq!(s.skip[i], *n == "skip_moe", "{n}");
        }
        for (i, (n, d)) in LEVERS.iter().enumerate() {
            assert_eq!(s.lever[i], *d != (*n == "gu_dev" || *n == "x_perm"), "{n}");
        }
        assert_eq!(s.dup, vec!["head-int4".to_string()]);
        let served = Switches::served();
        assert!(served.skip.iter().all(|b| !b) && served.dup.is_empty());
        assert_eq!(served.lever, LEVERS.map(|(_, d)| d));
    }
}
