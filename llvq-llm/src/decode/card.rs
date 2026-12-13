//! What speculative sampling ([`super::sample`]) can compute on the card instead of the host, and the host twins the
//! tests drive. Two levers, each off by default ([`CardMode::Host`]):
//!
//! - **The head's `q` on the card** (`llvq serve --sampled-head-q card`). A draft's distribution is the source's own
//!   choice: the method is lossless for any `q`, provided the draft is drawn from `q` and the tests and the residual
//!   read that same `q`. The card's `q` is integer weights, `W_y = rint(exp((c_y - max c) / T) * 2^34)` over the
//!   softcapped logits `c` ([`fixed_weight`]), `q(y) = W_y / ΣW` exactly: every `W_y` and `ΣW` is an integer below
//!   2^53 (a vocabulary under 2^19 tokens), so their sums do not depend on their order and convert to f64 exactly. The
//!   draw is the inverse CDF in token order on the integers ([`fixed_target`], [`fixed_draw`]): token `y` for exactly
//!   `W_y` of the `ΣW` targets. It reads one value of the stream, where the host's draw reads one. It is not the host's
//!   `q` ([`super::sample::q_dense`], f32 weights summed in f64): the card's `expf` and `tanhf` are not the host's, and
//!   tokens under `2^-35` of the largest weigh zero. So the same seed gives the same distribution, not the same draft.
//! - **`p` at a drafted token on the card** (`llvq serve --sampled-row-p card`). The acceptance test needs `p(x)` at one
//!   token, `w_x / M`, `w_x` the plain sampler's weight of `x` and `M` the exact sum of the weights its nucleus keeps.
//!   The card reads the row once and returns a few sums ([`RowStats`]); the host computes `w_x` itself, by the plain
//!   sampler's own expression, and bounds `M` from the sums ([`bounds`]). When `u` falls clear of the test's threshold
//!   on both bounds the decision is the host's, without reading the row ([`decide`]); otherwise the row is read and the
//!   host decides as before. A rejection and a full acceptance read their row as before (the draw needs every token).
//!   So the accepted drafts, the token after them and the stream are the host path's, seed for seed; only the `ln p`
//!   of a draft accepted on the card's bounds is an estimate. The plain sampler's nucleus is a sorted running sum in
//!   f32, which the card does not reproduce: the bounds are taken only at `top_p >= 1`, where they cover its cut, and
//!   every row at `top_p < 1` is read on the host, by name ([`bounds`]).
//!
//! The bounds rest on one assumption about the card, stated where it is used: the card's `expf` is within 2 ulp of
//! the exact value (CUDA's documented bound without fast math) and the host's within 1 ulp, so the two weights of a
//! token differ by at most 3 ulp. [`EPS`] allows 16 or more (an ulp of f32 is 2^-24 to 2^-23 of the value). The card job's `check` arm reads both paths and counts any
//! decision that differs.

use candle_core::Result;
use std::cell::OnceCell;
use std::rc::Rc;

/// Where a lever computes: the host (the default, today's path), the card, or both with the card's result checked
/// against the host's (a card job's gate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CardMode {
    #[default]
    Host,
    Card,
    Check,
}

impl CardMode {
    pub fn name(self) -> &'static str {
        match self {
            CardMode::Host => "host",
            CardMode::Card => "card",
            CardMode::Check => "check",
        }
    }

    /// `host`, `card` or `check`, else `None`.
    pub fn parse(v: &str) -> Option<CardMode> {
        match v {
            "host" => Some(CardMode::Host),
            "card" => Some(CardMode::Card),
            "check" => Some(CardMode::Check),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The head's q on the card.
// ---------------------------------------------------------------------------------------------------------------

/// The scale of the integer weights: `2^34`.
pub const FIXED_SHIFT: i32 = 34;
/// The largest vocabulary the integer weights serve: `2^19 * 2^34 = 2^53`.
pub const FIXED_MAX_VOCAB: usize = 1 << 19;
/// Threads of the card's draw (`hq_draw`): the row is cut in this many contiguous chunks.
pub const HQ_TG: usize = 1024;

/// The integer weight of a weight `w` in `[0, 1]`: `rint(w * 2^34)`, ties to even (`__float2ull_rn` on the card).
/// The product is exact in f32 (a power of two).
pub fn fixed_weight(w: f32) -> u64 {
    (w * (1u64 << FIXED_SHIFT) as f32).round_ties_even() as u64
}

/// The draw's target for the stream value's top 53 bits `u53` and the total `total`: `floor(u53 * total / 2^53)`, in
/// `[0, total)`. On the card `__umul64hi(u53 << 11, total)`, the same integer.
pub fn fixed_target(u53: u64, total: u64) -> u64 {
    ((u128::from(u53) * u128::from(total)) >> 53) as u64
}

/// The first token whose running sum of `w`, in token order, exceeds `r`, as the card finds it: the row cut in
/// `threads` contiguous chunks, the chunk whose range of running sums holds `r` found from the chunks' sums, then
/// scanned. Integers, so the same token as one scan from the first token ([`fixed_scan`]) whatever the chunks.
/// `None` when `r` is not below the total.
pub fn fixed_draw(w: &[u64], r: u64, threads: usize) -> Option<u32> {
    let chunk = w.len().div_ceil(threads.max(1)).max(1);
    let mut excl = 0u64;
    for part in w.chunks(chunk) {
        let sum: u64 = part.iter().sum();
        if r < excl + sum {
            let base = (part.as_ptr() as usize - w.as_ptr() as usize) / std::mem::size_of::<u64>();
            let mut acc = excl;
            for (j, &x) in part.iter().enumerate() {
                acc += x;
                if acc > r {
                    return Some((base + j) as u32);
                }
            }
        }
        excl += sum;
    }
    None
}

/// The reference of [`fixed_draw`]: one scan from the first token.
pub fn fixed_scan(w: &[u64], r: u64) -> Option<u32> {
    let mut acc = 0u64;
    for (i, &x) in w.iter().enumerate() {
        acc += x;
        if acc > r {
            return Some(i as u32);
        }
    }
    None
}

/// The integer weights of a row of softcapped logits at `temp`, the host twin of the card's: the largest logit, then
/// `rint(exp((c - max) / temp) * 2^34)` a token, with the host's `exp` (the card's `expf` may differ by an ulp, so a
/// weight may differ by one in its last places). Refuses NaN, `+inf`, a row with no finite logit and a vocabulary of
/// [`FIXED_MAX_VOCAB`] or more, as the card's caller does.
pub fn fixed_weights_twin(c: &[f32], temp: f32) -> Result<Vec<u64>> {
    if c.is_empty() || c.len() >= FIXED_MAX_VOCAB {
        candle_core::bail!("sample: a card q over {} tokens (1 to {})", c.len(), FIXED_MAX_VOCAB - 1);
    }
    if !(temp > 0.0 && temp.is_finite()) {
        candle_core::bail!("sample: a draft at temperature {temp}");
    }
    let (m, bad) = crate::nucleus::max_and_bad(c);
    if bad || !m.is_finite() {
        candle_core::bail!("sample: a card q over a row with a NaN, +inf or no finite logit");
    }
    Ok(c.iter().map(|&x| fixed_weight(((x - m) / temp).exp())).collect())
}

/// A card draft's whole row of integer weights, read from the card only when a residual needs it (a rejection), then
/// kept. Built by the card's source with the function that reads it.
#[derive(Clone)]
pub struct FixedRow(Rc<FixedRowInner>);

struct FixedRowInner {
    fetch: Box<dyn Fn() -> Result<Vec<u64>>>,
    got: OnceCell<Vec<u64>>,
    /// What the card's source keeps of the draft on the device (the head's projection), for a draw on the card that
    /// recomputes the row there instead of reading it ([`DrawQ`]); opaque to the decoder.
    card: Option<Rc<dyn std::any::Any>>,
}

impl FixedRow {
    pub fn new(fetch: impl Fn() -> Result<Vec<u64>> + 'static) -> Self {
        FixedRow(Rc::new(FixedRowInner { fetch: Box::new(fetch), got: OnceCell::new(), card: None }))
    }

    /// [`Self::new`] with the device handle a draw on the card reads (`--sampled-draw`).
    pub fn on_card(fetch: impl Fn() -> Result<Vec<u64>> + 'static, card: Rc<dyn std::any::Any>) -> Self {
        FixedRow(Rc::new(FixedRowInner { fetch: Box::new(fetch), got: OnceCell::new(), card: Some(card) }))
    }

    /// The device handle of [`Self::on_card`], if any.
    pub fn card(&self) -> Option<&dyn std::any::Any> {
        self.0.card.as_deref()
    }

    /// A row already on the host (the twins').
    pub fn host(w: Vec<u64>) -> Self {
        let r = FixedRow::new(|| candle_core::bail!("a host row is never fetched"));
        let _ = r.0.got.set(w);
        r
    }

    /// The row, read once.
    pub fn get(&self) -> Result<&[u64]> {
        if self.0.got.get().is_none() {
            let w = (self.0.fetch)()?;
            let _ = self.0.got.set(w);
        }
        Ok(self.0.got.get().expect("set above"))
    }

    /// The row if it was read.
    pub fn cached(&self) -> Option<&[u64]> {
        self.0.got.get().map(Vec::as_slice)
    }
}

impl std::fmt::Debug for FixedRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FixedRow({})", if self.cached().is_some() { "read" } else { "on the card" })
    }
}

impl PartialEq for FixedRow {
    fn eq(&self, o: &Self) -> bool {
        Rc::ptr_eq(&self.0, &o.0)
    }
}

/// A draft drawn from integer weights `w` with the stream value `bits`: the host twin of the card's draw. One value
/// of the stream, as [`super::sample::draw_draft`] reads one.
pub fn fixed_draft(w: Vec<u64>, bits: u64) -> Result<super::Draft> {
    let total: u64 = w.iter().sum();
    let wmax = w.iter().copied().max().unwrap_or(0);
    if total == 0 {
        candle_core::bail!("sample: a card q of no weight");
    }
    let r = fixed_target(bits >> 11, total);
    let token = fixed_draw(&w, r, HQ_TG).expect("a target under the total");
    let wx = w[token as usize];
    let q = super::DraftQ::Fixed { wx, total, wmax, row: FixedRow::host(w) };
    Ok(super::Draft { token, conf: q.conf(), q })
}

// ---------------------------------------------------------------------------------------------------------------
// p at a drafted token on the card.
// ---------------------------------------------------------------------------------------------------------------

/// Doubles a row's statistics take on the card (`hq_rowstats`'s output stride).
pub const STATS_WORDS: usize = 11;

/// What the card returns of one row of a rows pass, `x` the token drafted after it, `v_y` the card's weight
/// `expf((l_y - max) / T)` of each token:
/// `flag` 0 when the sums are good, else the row is read on the host (a NaN or `+inf` logit, no finite logit, or a
/// lower total under zero); `max` the largest logit, `lx` the logit of `x`, `s = Σ v`, `h` a power of two above
/// every running sum of the row's weights in f32 divided by `2^24`, `bt = Σ min(v, h)`, `tlo` the lower total the
/// card divided by, `bacc = Σ min(v (1 + 2^-18) / tlo, 2^-24)`, `g = Σ v` over the tokens of `v >= v_x (1 - 2^-17)`,
/// `vx = v_x`, `n` the row's length.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RowStats {
    pub flag: u32,
    pub max: f32,
    pub lx: f32,
    pub s: f64,
    pub h: f64,
    pub bt: f64,
    pub tlo: f64,
    pub bacc: f64,
    pub g: f64,
    pub vx: f64,
    pub n: u32,
}

impl RowStats {
    /// From the card's words, in the order of the kernel's output.
    pub fn from_words(w: &[f64]) -> RowStats {
        RowStats {
            flag: w[0] as u32,
            max: w[1] as f32,
            lx: w[2] as f32,
            s: w[3],
            h: w[4],
            bt: w[5],
            tlo: w[6],
            bacc: w[7],
            g: w[8],
            vx: w[9],
            n: w[10] as u32,
        }
    }
}

/// The relative bound on `|v_y - w_y| / w_y`, the card's weight against the host's: 2^-19, 16 to 32 ulp of f32 where
/// 3 are expected (CUDA's `expf` within 2 ulp, the host's within 1).
pub const EPS: f64 = 1.0 / (1u64 << 19) as f64;
/// The absolute bound on the same difference a token, for weights near the subnormal range: 2^-125.
const ETA: f64 = 2.350_988_701_644_575_e-38;

/// `2^e` as an f64.
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// The card's `h` for a sum `s`: `2^(E - 24)` with `2^E > s (1 + 2^-10) >= 2^(E-1)`, as `frexp` gives `E`.
pub fn h_of(s: f64) -> f64 {
    let u = s * (1.0 + pow2(-10));
    let e = ((u.to_bits() >> 52) & 0x7FF) as i32 - 1022;
    pow2(e - 24)
}

/// The kept mass's bounds and whether the drafted token is surely in the nucleus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    pub lo: f64,
    pub hi: f64,
    pub kept: bool,
}

/// Bounds on `M`, the exact sum of the weights the plain sampler's nucleus keeps ([`crate::repl::nucleus`]), rounded
/// once to f64 as [`crate::nucleus::Row::kept_mass`] rounds it, from the card's statistics of the row, `n` its
/// vocabulary, `wx` the host's weight of the drafted token. `None` when the statistics bound nothing (`flag`), at
/// `top_p < 1` (the nucleus's cut is a sorted f32 running sum the bounds do not cover: the host path, by name), or
/// when a bound's own premise fails (the row read on the host).
///
/// The nucleus at `top_p >= 1`: the weights sorted in descending order, their f32 total `T` in that order, the f32
/// running sum of `w / T` cut at the first that reaches `top_p`. With `W = Σ w`:
/// - `|T - W| <= Σ min(w, ulp)`: each f32 addition is off by at most its addend and at most half an ulp of a sum under
///   `2^E`, `h` an ulp there (`bt`).
/// - the running share is off by at most `Σ min(share, 2^-24)`, half an ulp of a sum under 2 (`bacc`), and each share
///   by `2^-24` of itself.
/// - So the kept mass is `W` when the running share cannot reach `top_p`, and at least `(top_p - E) T / (1 + 2^-24)`
///   when it can; and `x` is kept when the share of the other tokens at or above its weight cannot reach `top_p`
///   (`g - v_x`): the nucleus keeps the token whose running share reaches `top_p`.
pub fn bounds(st: &RowStats, n: usize, top_p: f32, wx: f32) -> Option<Bounds> {
    if st.flag != 0 || top_p < 1.0 || !top_p.is_finite() {
        return None;
    }
    let eps = EPS + pow2(-33);
    let eta = n as f64 * ETA;
    let (w_hi, w_lo) = (st.s * (1.0 + eps) + eta, st.s * (1.0 - eps) - eta);
    let e_t = st.bt * (1.0 + eps) + eta;
    // Every running sum of T stays under 2^E = h 2^24, so h bounds its ulp.
    if w_hi + e_t >= st.h * pow2(24) {
        return None;
    }
    let t_lo = w_lo - e_t;
    // The card's lower total must not exceed the host's, or its share bound is not one.
    if !(t_lo > 0.0 && st.tlo > 0.0 && st.tlo <= t_lo) {
        return None;
    }
    let e_acc = st.bacc * (1.0 + pow2(-33)) + eta / t_lo;
    let sum_s = w_hi / t_lo * (1.0 + pow2(-24));
    // Every running share stays under 2, so 2^-24 bounds its half ulp.
    if sum_s + e_acc >= 2.0 {
        return None;
    }
    let tp = f64::from(top_p);
    let no_cut = sum_s + e_acc < tp;
    let lo = if no_cut { w_lo } else { w_lo.min((tp - e_acc) * t_lo / (1.0 + pow2(-24))) };
    if lo.is_nan() || lo <= 0.0 {
        return None;
    }
    // `x` is kept when the running share before it stays under `top_p`: the tokens sorted before it are among those
    // of w >= w_x other than `x` itself (ties may come first), and the tokens of v >= v_x (1 - 2^-17) hold every token
    // of w >= w_x when w_x >= 2^-90. Their sum less `v_x` bounds the share before `x`; the f64 subtraction is covered
    // by `g n 2^-52`.
    let others_hi = (st.g - st.vx).max(0.0) * (1.0 + eps) + st.g * n as f64 * pow2(-52) + eta;
    let kept = no_cut || (f64::from(wx) >= pow2(-90) && others_hi / t_lo * (1.0 + pow2(-24)) + e_acc < tp);
    Some(Bounds { lo: lo * (1.0 - pow2(-40)), hi: w_hi * (1.0 + pow2(-40)), kept })
}

/// The acceptance test `u < min(1, p(x) / q)` decided from bounds of the mass, `p(x) = w_x / M` when `x` is kept and
/// 0 otherwise, as the host computes it in f64: `Some(true)` or `Some(false)` when both bounds give the same answer,
/// `None` otherwise. The host's division and comparison are monotone in `M`, so the bounds' answers bracket its.
pub fn decide(u: f64, q: f64, wx: f32, b: &Bounds) -> Option<bool> {
    let w = f64::from(wx);
    let a_hi = (w / b.lo / q).min(1.0);
    if u >= a_hi {
        return Some(false);
    }
    let a_lo = (w / b.hi / q).min(1.0);
    if b.kept && u < a_lo {
        return Some(true);
    }
    None
}

/// The host's weight of `x` from the card's statistics: the plain sampler's own expression,
/// [`crate::nucleus::Row::weight`]'s.
pub fn host_weight(st: &RowStats, temp: f32) -> f32 {
    ((st.lx - st.max) / temp).exp()
}

/// The card's statistics of one row, computed on the host as `hq_rowstats` computes them, with `v` the card's
/// weights given by the caller (the host's own, or the host's off by a few ulp, as a test needs): the twin the tests
/// drive. `x` the drafted token (`u32::MAX`: none).
pub fn row_stats_twin(row: &[f32], x: u32, temp: f32, v: &dyn Fn(usize, f32) -> f32) -> RowStats {
    let mut bad = false;
    let mut m = f32::NEG_INFINITY;
    for &l in row {
        if l.is_nan() || l == f32::INFINITY {
            bad = true;
        } else {
            m = m.max(l);
        }
    }
    if bad || m == f32::NEG_INFINITY {
        return RowStats { flag: 1, n: row.len() as u32, ..RowStats::default() };
    }
    let vs: Vec<f64> = row.iter().enumerate().map(|(i, &l)| f64::from(v(i, (l - m) / temp))).collect();
    let s: f64 = vs.iter().sum();
    let (lx, vx) = if (x as usize) < row.len() { (row[x as usize], vs[x as usize]) } else { (0.0, 0.0) };
    let h = h_of(s);
    let bt: f64 = vs.iter().map(|&y| y.min(h)).sum();
    let tlo = s * (1.0 - pow2(-18)) - bt * (1.0 + pow2(-18));
    if tlo.is_nan() || tlo <= 0.0 {
        return RowStats { flag: 2, max: m, lx, s, h, bt, tlo, vx, n: row.len() as u32, ..RowStats::default() };
    }
    let bacc: f64 = vs.iter().map(|&y| (y / tlo * (1.0 + pow2(-18))).min(pow2(-24))).sum();
    let thr = vx * (1.0 - pow2(-17));
    let g: f64 = vs.iter().filter(|&&y| y >= thr).sum();
    RowStats { flag: 0, max: m, lx, s, h, bt, tlo, bacc, g, vx, n: row.len() as u32 }
}

/// What the rows of a pass were decided by, counted over an answer: a test decided on the card's bounds (accepted,
/// rejected), a test whose bounds straddled `u` (the row read), and a test read on the host (lever off, `top_p < 1`,
/// a bad row).
///
/// Under the draws lever ([`CardMode`] of `--sampled-draw`), `drawn` counts the passes whose tests and draw ran on the
/// card's integer `p` (no row read), `draw_host` the passes the lever sent to the host path by name (a nucleus, a
/// draft whose `q` is neither the card's nor a point mass).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowCounts {
    pub card_accept: usize,
    pub card_reject: usize,
    pub straddled: usize,
    pub host: usize,
    pub drawn: usize,
    pub draw_host: usize,
}

impl RowCounts {
    pub fn plus(self, o: &RowCounts) -> RowCounts {
        RowCounts {
            card_accept: self.card_accept + o.card_accept,
            card_reject: self.card_reject + o.card_reject,
            straddled: self.straddled + o.straddled,
            host: self.host + o.host,
            drawn: self.drawn + o.drawn,
            draw_host: self.draw_host + o.draw_host,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The draws on the card: no row of a rows pass crosses to the host.
// ---------------------------------------------------------------------------------------------------------------
//
// Lever `--sampled-draw card` (`Levers::sampled_draw`, off by default). The target's `p` of a row is the card's integer
// weights `P_y = rint(exp((l_y - max l) / T) * 2^34)`, `p(y) = P_y / SP` exactly ([`p_weights_twin`]): the same
// rounding as the head's `q` ([`fixed_weight`]), over the logits as the rows pass hands them (no softcap, no nucleus).
// A pass is then decided from two integers a row and one draw:
//
// - the statistics of every row of the pass in one launch (`sd_pstats`): `SP`, and `P_x` of the token drafted after
//   the row ([`PStat`]); 32 bytes a row come back;
// - each acceptance test `u < min(1, p(x) / q(x))` on the host, `p(x) = P_x / SP` and `q(x)` the draft's own (a card
//   `q`'s `W_x / SQ`, a point mass's 1), the uniform the host's stream's, in the host path's order;
// - at the first rejection, one draw on the card (`sd_draw`) from `max(0, p - q)` normalised: `r_y = P_y / SP - q_y`
//   in f64, each operation rounded once, `R_y = rint(r_y 2^52)` where positive ([`resid_weight`]), the token the
//   first whose running sum of `R` in token order exceeds `floor(u53 ΣR / 2^53)` ([`fixed_target`], [`fixed_scan`]):
//   one value of the stream, as the host's residual reads one. No residual mass (a rejection of probability zero):
//   a draw from `p` with the next value, as the host's residual does;
// - after every draft is accepted, the same draw from `p` alone (`q = 0`) on the last row.
//
// `ln p` of every emitted token is `ln(P / SP)` of the card's own `p`, from the integers that came back.
//
// What this is exactly. The method is lossless for the `p` it judges with, so the emitted tokens follow the card's
// `p`: the softmax at `T` of the row, each weight rounded to `2^-34` of the largest (`expf` within 2 ulp of the
// exact value, CUDA's documented bound), tokens under `2^-35` of the largest weighing zero. The plain sampler's `p` is
// the same softmax in f32, its running sum absorbing tokens under about `2^-25` of the kept mass. The two are not the
// same bits, so a seed does not give the host path's tokens (the final draw scans in token order, the plain sampler's
// in descending weight); the claim is the distribution, and a seed gives one answer on a given card and build (every
// sum is an integer or a fixed sequence of rounded f64 operations). At `top_p < 1` the nucleus is a sorted f32 running
// sum the card does not compute: such a pass runs the host path, by name (`draw_host`).

/// One row's statistics of `p` on the card: `flag` 0 when good (1: a NaN or `+inf` logit, or no finite logit), `sp`
/// the total of the integer weights, `px` the weight of the token drafted after the row (0 for none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PStat {
    pub flag: u64,
    pub sp: u64,
    pub px: u64,
}

/// The statistics of a pass's rows, and under `check` every row's integer weights.
pub type PStats = (Vec<PStat>, Option<Vec<Vec<u64>>>);

/// u64 words a row's [`PStat`] takes on the card (`sd_pstats`'s output stride).
pub const PSTAT_WORDS: usize = 4;
/// The token value of "no token" in the card's draws (`SD_NONE`).
pub const DRAW_NONE: u32 = u32::MAX;
/// The scale of the residual's integer weights: `2^52`.
pub const RESID_SHIFT: i32 = 52;

impl PStat {
    /// From the card's words, in the order of the kernel's output.
    pub fn from_words(w: &[u64]) -> PStat {
        PStat { flag: w[0], sp: w[1], px: w[2] }
    }
}

/// What the card's draw subtracts from `p`: nothing (`p`'s own draw), a point mass on a token, or a card `q`
/// ([`super::DraftQ::Fixed`]), its whole row and total.
#[derive(Clone, Copy)]
pub enum DrawQ<'a> {
    None,
    Point(u32),
    Fixed { total: u64, row: &'a FixedRow },
}

/// What one draw on the card returned: the token, its residual weight `r` and the residual's total, the flag
/// (0 drawn, 1 a NaN, 2 the row's total is not the one given, 3 the draft's total is not its own, 4 no residual
/// mass), and `p`'s integer weight of the token (`ln p` of it is `ln(pw / SP)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CardDraw {
    pub token: u32,
    pub r: u64,
    pub rtotal: u64,
    pub flag: u64,
    pub pw: u64,
}

impl CardDraw {
    /// From the card's six words.
    pub fn from_words(w: &[u64]) -> CardDraw {
        CardDraw { token: w[0] as u32, r: w[1], rtotal: w[2], flag: w[3], pw: w[4] }
    }
}

/// The integer weights of `p` of a row of logits at `temp`, the host twin of the card's (`sd_pstats`): the largest
/// logit, then `rint(exp((l - max) / temp) * 2^34)` a token, `exp` given by the caller (`v(index, argument)`: the host's
/// own, or off by a few ulp as a test needs). `None` for a row the card flags (a NaN or `+inf`, no finite logit).
pub fn p_weights_twin(row: &[f32], temp: f32, v: &dyn Fn(usize, f32) -> f32) -> Option<Vec<u64>> {
    let mut m = f32::NEG_INFINITY;
    for &l in row {
        if l.is_nan() || l == f32::INFINITY {
            return None;
        }
        m = m.max(l);
    }
    if m == f32::NEG_INFINITY {
        return None;
    }
    Some(row.iter().enumerate().map(|(i, &l)| fixed_weight(v(i, (l - m) / temp))).collect())
}

/// [`PStat`] of integer weights `p`, `x` the drafted token ([`DRAW_NONE`]: none).
pub fn pstat_of(p: &[u64], x: u32) -> PStat {
    PStat { flag: 0, sp: p.iter().sum(), px: p.get(x as usize).copied().unwrap_or(0) }
}

/// The residual's integer weight of a token: `r = P / SP - q` in f64, each operation rounded once, `rint(r 2^52)` when
/// positive, else 0. The card's `sd_resid`, bit for bit (every integer here is below 2^53, so exact in f64).
pub fn resid_weight(p: u64, sp: u64, q: f64) -> u64 {
    let r = p as f64 / sp as f64 - q;
    if r > 0.0 {
        (r * pow2(RESID_SHIFT)).round_ties_even() as u64
    } else {
        0
    }
}

/// The draw of `sd_draw` on the host, from the card's integer weights: `p` the row's, `sp` its total as given, `q`
/// what is subtracted (a card `q` as its weights and total), `u53` the stream value's top 53 bits. The flags are the
/// card's: 2 when `sp` is not `p`'s total, 3 when a card `q`'s weights do not sum to its total, 4 when no residual
/// mass is left.
pub fn draw_twin(p: &[u64], sp: u64, q: DrawQTwin, u53: u64) -> CardDraw {
    let bad = |flag| CardDraw { token: DRAW_NONE, flag, ..CardDraw::default() };
    if p.iter().sum::<u64>() != sp {
        return bad(2);
    }
    if let DrawQTwin::Fixed { w, total } = q {
        if w.len() != p.len() || w.iter().sum::<u64>() != total {
            return bad(3);
        }
    }
    let qy = |y: usize| -> f64 {
        match q {
            DrawQTwin::None => 0.0,
            DrawQTwin::Point(x) => f64::from(u8::from(y == x as usize)),
            DrawQTwin::Fixed { w, total } => w[y] as f64 / total as f64,
        }
    };
    let r: Vec<u64> = p.iter().enumerate().map(|(y, &pw)| resid_weight(pw, sp, qy(y))).collect();
    let rtotal: u64 = r.iter().sum();
    if rtotal == 0 {
        return bad(4);
    }
    let token = fixed_draw(&r, fixed_target(u53, rtotal), HQ_TG).expect("a target under the total");
    CardDraw { token, r: r[token as usize], rtotal, flag: 0, pw: p[token as usize] }
}

/// What [`draw_twin`] subtracts: [`DrawQ`] with a card `q`'s weights already on the host.
#[derive(Clone, Copy)]
pub enum DrawQTwin<'a> {
    None,
    Point(u32),
    Fixed { w: &'a [u64], total: u64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mix(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// The card's chunked draw is one scan from the first token, on rows built to break it: zeros, chunks of no
    /// weight, a single token, targets at every chunk boundary, and random rows of every chunk count.
    #[test]
    fn the_chunked_draw_is_one_scan() {
        let mut z = 3u64;
        for case in 0..3000 {
            z = mix(z);
            let n = 1 + (z % 5000) as usize;
            let w: Vec<u64> = (0..n)
                .map(|i| {
                    let y = mix(z ^ i as u64);
                    match case % 4 {
                        0 => y % 3,
                        1 => if y.is_multiple_of(50) { y >> 30 } else { 0 },
                        2 => 1u64 << (y % 35),
                        _ => y >> 40,
                    }
                })
                .collect();
            let total: u64 = w.iter().sum();
            if total == 0 {
                assert_eq!(fixed_draw(&w, 0, HQ_TG), None);
                continue;
            }
            let mut rs: Vec<u64> = (0..20).map(|k| mix(z + k) % total).collect();
            rs.extend([0, total - 1]);
            // Every chunk boundary's running sum, and one under it.
            let chunk = n.div_ceil(HQ_TG).max(1);
            let mut acc = 0u64;
            for c in w.chunks(chunk) {
                acc += c.iter().sum::<u64>();
                if acc < total {
                    rs.push(acc);
                }
                rs.push(acc.saturating_sub(1).min(total - 1));
            }
            for r in rs {
                for threads in [HQ_TG, 1, 7, 64] {
                    assert_eq!(fixed_draw(&w, r, threads), fixed_scan(&w, r), "case {case} n {n} r {r} threads {threads}");
                }
            }
            assert_eq!(fixed_draw(&w, total, HQ_TG), None);
        }
    }

    /// The draw's distribution, enumerated: over every target `r` in `[0, ΣW)`, token `y` comes out exactly `W_y`
    /// times, so `q(y) = W_y / ΣW`; and the target of the stream's 53 bits covers every `r`, each by `2^53 / ΣW`
    /// values give or take one.
    #[test]
    fn the_card_draw_is_q_exactly() {
        for w in [vec![3u64, 0, 5, 1, 0, 7], vec![1u64; 9], vec![0, 0, 4], vec![1u64 << 34, 1, 2, 3]] {
            let total: u64 = w.iter().sum();
            if total > 100_000 {
                // Too wide to enumerate: the tokens of small weight still come out exactly W_y times around them.
                let mut c = vec![0u64; w.len()];
                for r in 0..1000 {
                    c[fixed_draw(&w, r, HQ_TG).unwrap() as usize] += 1;
                }
                assert_eq!(c[0], 1000);
                for (y, &want) in w.iter().enumerate().skip(1) {
                    let mut n = 0u64;
                    let start = w[..y].iter().sum::<u64>();
                    for r in start.saturating_sub(2)..start + want + 2 {
                        n += u64::from(fixed_draw(&w, r, HQ_TG) == Some(y as u32));
                    }
                    assert_eq!(n, want, "token {y}");
                }
                continue;
            }
            let mut c = vec![0u64; w.len()];
            for r in 0..total {
                c[fixed_draw(&w, r, HQ_TG).unwrap() as usize] += 1;
            }
            assert_eq!(c, w);
            // The stream's 53 bits onto [0, total): every r reached, by floor or ceil of 2^53 / total values.
            let per = (1u64 << 53) / total;
            for r in 0..total {
                let first = ((u128::from(r) << 53).div_ceil(u128::from(total))) as u64;
                let next = ((u128::from(r + 1) << 53).div_ceil(u128::from(total))) as u64;
                assert_eq!(fixed_target(first, total), r);
                assert!(first == 0 || fixed_target(first - 1, total) < r);
                assert!(next - first == per || next - first == per + 1, "r {r}: {} values", next - first);
            }
        }
    }

    /// The integer weights: the largest token weighs exactly 2^34, weights round to even, a token at `-inf` or far
    /// below weighs zero, NaN and `+inf` and an empty row are refused, and the total stays under 2^53.
    #[test]
    fn the_integer_weights_are_exact() {
        let w = fixed_weights_twin(&[1.0, 1.0, -3.0, f32::NEG_INFINITY, -40.0], 1.0).unwrap();
        assert_eq!((w[0], w[1], w[3], w[4]), (1u64 << 34, 1u64 << 34, 0, 0));
        assert_eq!(w[2], fixed_weight((-4.0f32).exp()));
        assert_eq!(fixed_weight(0.5), 1u64 << 33);
        assert_eq!(fixed_weight(f32::from_bits(1)), 0);
        // 2^-35 exactly is half a unit: ties to even, 0; a hair over rounds to 1.
        assert_eq!(fixed_weight(2f32.powi(-35)), 0);
        assert_eq!(fixed_weight(2f32.powi(-35) * 1.000_001), 1);
        for bad in [vec![f32::NAN, 1.0], vec![f32::INFINITY], vec![f32::NEG_INFINITY; 3], vec![]] {
            assert!(fixed_weights_twin(&bad, 1.0).is_err(), "{bad:?}");
        }
        assert!(fixed_weights_twin(&[0.0], 0.0).is_err());
        let all_equal = fixed_weights_twin(&vec![2.5f32; FIXED_MAX_VOCAB - 1], 0.7).unwrap();
        let total: u64 = all_equal.iter().sum();
        assert!(total < 1u64 << 53 && total as f64 as u64 == total);
        assert!(fixed_weights_twin(&vec![0.0f32; FIXED_MAX_VOCAB], 1.0).is_err());
    }

    /// The card's `h` is a power of two with every f32 running sum of the row under `2^24 h`.
    #[test]
    fn h_bounds_the_running_sums() {
        for s in [1.0f64, 1.5, 2.0, 3.999, 1234.5, 200_058.0] {
            let h = h_of(s);
            assert_eq!(h.to_bits() & ((1u64 << 52) - 1), 0, "a power of two");
            assert!(h * pow2(24) > s * (1.0 + pow2(-10)) && h * pow2(23) <= s * (1.0 + pow2(-10)), "s {s} h {h}");
        }
    }
}
