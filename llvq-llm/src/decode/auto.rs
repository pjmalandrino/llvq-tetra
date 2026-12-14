//! The decisions of `--spec-k auto`, host side and on every build: how many drafts a pass verifies, where they come
//! from, which are kept, what is committed. The device work goes through [`Target`] and the head through
//! [`super::DraftSource`]: Inkling's on CUDA in `inkling::spec_cuda` (the rows step, `Inkling::forward_rows`), on Metal
//! in [`crate::inkling::spec`] (`Inkling::forward_rows_exact` with deferred rows). The tests below drive the same loops
//! with a fake model.
//!
//! Two draft sources ([`Sources`]): the head (Inkling's block drafter, `mtp.safetensors`) and copies from the context
//! ([`super::copy`], the prompt and every emitted token). A copied pass goes through the same rows pass and the same
//! token gate as a drafted one: a draft is kept only while the target's own pick on its row is that draft, so the
//! emitted tokens are the target's greedy picks whatever the source proposes.
//!
//! Two rules ([`AutoRule`]) choose the draft count, one a backend, each the one its journals measured:
//! [`AutoRule::Calibrated`] on CUDA (`AUTO=5,0.8,0,0,8,0`, `docs/mesures/inkling-nuit-cuda-2026-12-12.txt` line 69)
//! and [`AutoRule::Buckets`] on Metal (`--tau 0.3 --kmax 7`, `docs/mesures/inkling-recopie-mac-2026-12-12.txt` line 6).
//! They differ in how they price a draft: the first calibrates the drafter's probability by one ratio and stops
//! drafting under `stop_p`; the second measures the acceptance of each tenth of probability and stops drafting when
//! the chance that every draft so far is kept falls under `tau`. Neither has been measured on the other backend.

use candle_core::Result;

use super::copy::{self, CopyConfig, CopyGate, CopyWidth, GateState};
use super::engine::{drive, Greedy, Mode, Plan, PreDraw, Rule};
use super::{Emit, Target};
#[cfg(test)]
use crate::inkling::ROWS_MAX;

/// The CUDA rule's knobs ([`AutoRule::Calibrated`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Calibrated {
    /// Drafting stops after a draft whose calibrated probability is under this.
    pub stop_p: f32,
    /// Plain steps taken in a row once two drafted passes in a row did not pay (0: never).
    pub plain_run: usize,
    /// Drafts a drafted pass keeps at least (0: a plain step may win), and drafting does not stop before.
    pub kmin: usize,
    /// The calibration's prior: `prior` kept over `prior` predicted.
    pub prior: f64,
    /// Whether a pass of `i` drafts is priced with its drafting (measured a draft) as well as its rows pass.
    pub count_draft: bool,
    /// The head's ledger (0: off): the realised rate of every pass the head drafted, drafting included, over a plain
    /// step's, kept as an exponential mean (0.8 old, 0.2 new); once it holds two passes and falls under 1, the head
    /// drafts nothing for `ledger` passes, which take a plain step (its taps still kept) unless a copy is verified,
    /// then the mean starts again. Unlike `plain_run`, copies are still proposed while the head is off.
    pub ledger: usize,
    /// Whether a plain step is priced in steady state: the first step after the prompt is taken but not priced (on
    /// the card it reads 18 to 19 ms against about 13 for the steps after it), so the loop takes a second plain step
    /// and prices plain from it on. Off, the first step prices plain, and under `kmin` 0 with no plain run a rule
    /// that rarely takes another plain step keeps that price for the whole answer.
    pub steady_plain: bool,
}

/// How an auto pass chooses its drafts ([`run`] in the greedy mode, [`super::sample::decode_sampled`] in the sampled mode).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AutoRule {
    /// CUDA's rule ([`CalibratedRule`]): the drafter's probabilities calibrated by the ratio of drafts kept to
    /// probabilities verified, a pass priced from a prior table rescaled by the passes timed, copies behind an
    /// optional gate.
    Calibrated(Calibrated),
    /// The Mac's rule ([`BucketRule`]): drafts while the measured chance that every draft so far is kept stays at
    /// least `tau`, the acceptance of each probability measured by tenths, the drafter idle 8 plain steps after two
    /// passes that verified no draft. No copy gate.
    Buckets { tau: f32 },
}

/// The knobs of `--spec-k auto`: the most drafts a pass verifies and the rule that chooses them. One type for both
/// backends; each backend's default is a named preset ([`Self::TUNED`] on CUDA, [`Self::METAL`] on the Mac).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoK {
    /// Drafts a pass at most (1 to 7).
    pub kmax: usize,
    pub rule: AutoRule,
}

impl AutoK {
    /// CUDA's rule, tuned off the card by replay of the trace job (`ops/inkling/spec_sim.py`,
    /// `docs/mesures/inkling-nuit-cuda-2026-12-12.txt` section 4): kmax 5, stop_p 0.8, no plain run, kmin 0,
    /// prior 8, drafting not priced. The rule every CUDA headline job runs (`AUTO=5,0.8,0,0,8,0`), and the default of
    /// `Auto` in `spec_sim.py` (`tuned_rule_is_the_one_default`).
    pub const TUNED: AutoK =
        AutoK::calibrated(5, Calibrated { stop_p: 0.8, plain_run: 0, kmin: 0, prior: 8.0, count_draft: false, ledger: 0, steady_plain: false });

    /// [`Self::TUNED`] with plain priced in steady state ([`Calibrated::steady_plain`]): the first step after the
    /// prompt is not priced (`proofs/preregistration-inkling-rows-2026-12-13.md`). `--spec-auto 5,0.8,0,0,8,0,0,1`.
    pub const STEADY: AutoK =
        AutoK::calibrated(5, Calibrated { stop_p: 0.8, plain_run: 0, kmin: 0, prior: 8.0, count_draft: false, ledger: 0, steady_plain: true });

    /// The rule of the CUDA wide rows job of 2026-12-12 (`6b1c92f5`, `old auto` in its journal), before the tuning.
    /// `--spec-auto 6,0.25,8,0,2,0` reproduces it.
    pub const WIDE_ROWS_JOB: AutoK =
        AutoK::calibrated(6, Calibrated { stop_p: 0.25, plain_run: 8, kmin: 0, prior: 2.0, count_draft: false, ledger: 0, steady_plain: false });

    /// The Mac's rule as its journals measured it: kmax 7, tau 0.3 (`inkspec --tau 0.3 --kmax 7`,
    /// `docs/mesures/inkling-recopie-mac-2026-12-12.txt` line 6, and S2c of `inkling-spec-mac-2026-12-11.txt`).
    pub const METAL: AutoK = AutoK { kmax: 7, rule: AutoRule::Buckets { tau: 0.3 } };

    /// [`AutoRule::Calibrated`] with `kmax`.
    pub const fn calibrated(kmax: usize, c: Calibrated) -> AutoK {
        AutoK { kmax, rule: AutoRule::Calibrated(c) }
    }

    /// The CUDA rule's knobs, when this is that rule.
    pub fn calibration(&self) -> Option<Calibrated> {
        match self.rule {
            AutoRule::Calibrated(c) => Some(c),
            AutoRule::Buckets { .. } => None,
        }
    }

    /// `kmax,stop_p,plain_run[,kmin,prior,count_draft[,ledger[,steady_plain]]]` (`inkrun --spec-auto`, the CUDA
    /// rule); the fields absent are [`Self::TUNED`]'s. `count_draft` and `steady_plain` are `0` or `1`; any other
    /// word is refused. The ranges are the caller's to check.
    pub fn parse(v: &str) -> std::result::Result<AutoK, String> {
        let f: Vec<&str> = v.split(',').map(str::trim).collect();
        if ![3, 6, 7, 8].contains(&f.len()) {
            return Err(format!("{v}: kmax,stop_p,plain_run[,kmin,prior,count_draft[,ledger[,steady_plain]]]"));
        }
        fn num<T: std::str::FromStr>(v: &str, name: &str, w: &str) -> std::result::Result<T, String> {
            w.parse().map_err(|_| format!("{v}: {name} {w:?} is not a number"))
        }
        let AutoRule::Calibrated(mut c) = AutoK::TUNED.rule else { unreachable!("TUNED is calibrated") };
        let kmax = num(v, "kmax", f[0])?;
        c.stop_p = num(v, "stop_p", f[1])?;
        c.plain_run = num(v, "plain_run", f[2])?;
        if f.len() == 6 {
            c.kmin = num(v, "kmin", f[3])?;
            c.prior = num(v, "prior", f[4])?;
            c.count_draft = match f[5] {
                "0" => false,
                "1" => true,
                w => return Err(format!("{v}: count_draft {w:?}, 0 or 1")),
            };
        }
        if f.len() >= 7 {
            c.ledger = num(v, "ledger", f[6])?;
        }
        if f.len() == 8 {
            c.steady_plain = match f[7] {
                "0" => false,
                "1" => true,
                w => return Err(format!("{v}: steady_plain {w:?}, 0 or 1")),
            };
        }
        Ok(AutoK::calibrated(kmax, c))
    }
}

impl Default for AutoK {
    /// CUDA's rule, the default of `inkrun`.
    fn default() -> Self {
        AutoK::TUNED
    }
}

/// Where the drafts of an auto pass come from (`inkrun --spec-draft`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sources {
    /// Copies from the context, tried first at every pass, with the matcher's settings.
    pub copy: Option<CopyConfig>,
    /// The block drafter: the source when no copy is verified, and its taps kept up to date at every pass.
    pub head: bool,
    /// When the copies may be verified ([`CopyGate`]); `None`: at every pass, as the copy arms first ran.
    pub gate: Option<CopyGate>,
}

impl Sources {
    /// The block drafter alone, no copies.
    pub const HEAD: Sources = Sources { copy: None, head: true, gate: None };

    /// `head`, `copy`, `copy+head`, `copy-follow`, `copy-follow+head` (the matcher's n from 4 down to 2), or
    /// `copy-gate`, `copy-gate+head` (copy-follow behind [`CopyGate::DEFAULT`]); any other word is refused.
    pub fn parse(s: &str) -> Option<Self> {
        let cfg = |follow| Some(CopyConfig { follow, ..CopyConfig::default() });
        let gate = Some(CopyGate::DEFAULT);
        Some(match s {
            "head" => Self::HEAD,
            "copy" => Sources { copy: cfg(false), head: false, gate: None },
            "copy+head" => Sources { copy: cfg(false), head: true, gate: None },
            "copy-follow" => Sources { copy: cfg(true), head: false, gate: None },
            "copy-follow+head" => Sources { copy: cfg(true), head: true, gate: None },
            "copy-gate" => Sources { copy: cfg(true), head: false, gate },
            "copy-gate+head" => Sources { copy: cfg(true), head: true, gate },
            _ => return None,
        })
    }

    /// Whether the block drafter is read (its taps kept and its chains asked for).
    pub fn uses_head(self) -> bool {
        self.head
    }

    /// The word [`Self::parse`] reads; a gate other than [`CopyGate::DEFAULT`], or one on copies without follow,
    /// has none and is named `gated`.
    pub fn name(self) -> &'static str {
        match (self.copy.map(|c| c.follow), self.head, self.gate) {
            (None, _, _) => "head",
            (Some(false), false, None) => "copy",
            (Some(false), true, None) => "copy+head",
            (Some(true), false, None) => "copy-follow",
            (Some(true), true, None) => "copy-follow+head",
            (Some(true), false, Some(CopyGate::DEFAULT)) => "copy-gate",
            (Some(true), true, Some(CopyGate::DEFAULT)) => "copy-gate+head",
            (Some(_), _, Some(_)) => "gated",
        }
    }
}

/// What one generation did.
#[derive(Debug, Clone, Default)]
pub struct GenOut {
    pub tokens: Vec<u32>,
    /// Seconds to read the prompt and pick the first token.
    pub first_s: f64,
    /// Seconds from the first token to the last.
    pub decode_s: f64,
    /// Forward calls after the prompt.
    pub passes: usize,
    /// Drafts proposed and drafts kept.
    pub drafted: usize,
    pub accepted: usize,
    /// Seconds in the drafter, within `decode_s`.
    pub draft_s: f64,
    /// `hist[a]`: passes that kept `a` drafts.
    pub hist: Vec<usize>,
    /// `--spec-k auto` only: `chosen[k]`, passes run with `k` drafts (0: a plain step).
    pub chosen: Vec<usize>,
    /// Every pass after the first token, in order: (rows, drafts kept, seconds of the pass, seconds drafting before
    /// it). A plain step is `(1, 0, s, d)`.
    pub pass_log: Vec<(usize, usize, f64, f64)>,
    /// `Inkling::greedy_trace` only: at every emitted position but the last, the drafter's chain from that
    /// position's token, `(token, probability)` a draft.
    pub trace: Vec<Vec<(u32, f32)>>,
    /// Passes whose drafts were copied from the context, their drafts and the drafts kept (within `passes`,
    /// `drafted` and `accepted`).
    pub copy_passes: usize,
    pub copy_drafted: usize,
    pub copy_accepted: usize,
    /// Times the copy gate opened (`Sources::gate`); 0 without a gate.
    pub gate_opens: usize,
    /// For every emitted token, the margin of its pick over the second logit on the row that picked it, when the
    /// target reports margins ([`Target::margin`]; the Mac's loops); empty otherwise.
    pub margins: Vec<f32>,
    /// Sampled decoding ([`super::sample`]) only: `ln p` of every emitted token after the first, under the
    /// distribution it was drawn from (the plain sampler's, nucleus included); empty otherwise.
    pub logp: Vec<f32>,
    /// The Mac's fixed-k loop with `Verify::Exact` off the row kernels: calls that read again the rows kept after a
    /// refusal.
    pub replays: usize,
    /// The Mac's fixed-k loop with `LLVQ_SPEC_PHASES` set (a measurement mode; the device drained at each boundary):
    /// seconds in the verify call and its read back, the ring commit, the drafter's append.
    pub parts: [f64; 3],
    /// Sampled decoding with the phases timed ([`super::phases`], `llvq serve --sampled-phases on`): every pass's
    /// seconds a phase, in the order of `pass_log`; empty otherwise.
    pub phases: Vec<super::phases::Phases>,
    /// Sampled decoding: how the acceptance tests were decided ([`super::card::RowCounts`]).
    pub row_counts: super::card::RowCounts,
    /// Whether a stop token ended the generation (else `max_new` did, or the sink).
    pub stopped: bool,
    /// Whether the sink of [`super::decode_stream`] stopped the generation.
    pub cancelled: bool,
}

/// The tests' fake models: a target and its head in one object, the shape the auto loop had before [`Target`] and
/// [`super::DraftSource`] split it. [`auto_loop`] runs them through the engine ([`Joined`]).
#[cfg(test)]
pub(crate) trait AutoTarget {
    /// One one-row step of `id`, its taps handed to the drafter when `tapped`; the target's pick.
    fn plain(&mut self, id: u32, tapped: bool) -> Result<u32>;
    /// One rows pass of `rows` (the anchor, then the drafts): every row's pick read, `gate(picks) = (a, c)`: `a`
    /// drafts kept, the first `c` rows committed (1 to `a + 1`, [`rows_to_commit`]), and with `tapped` their taps
    /// handed to the drafter. Returns the picks and the drafts kept.
    fn rows(&mut self, rows: &[u32], tapped: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize)>;
    /// Start a chain of the block drafter from `anchor`.
    fn head_begin(&mut self, anchor: u32) -> Result<()>;
    /// The chain's next draft and the drafter's probability of it.
    fn head_next(&mut self) -> Result<(u32, f32)>;
    /// Before a chain of [`AutoRule::Buckets`], outside the drafting time it charges: the Mac's target gives the
    /// drafter the taps it holds. Nothing by default.
    fn head_prepare(&mut self) -> Result<()> {
        Ok(())
    }
    /// A chain of up to `k` drafts from `anchor`, stopped before the first draft whose probability `go` refuses (that
    /// draft not kept): what [`AutoRule::Buckets`] asks for. By default [`Self::head_begin`] then
    /// [`Self::head_next`]; a target whose drafter makes a chain otherwise (the Mac's, `Drafter::draft_until`)
    /// overrides it.
    fn head_chain(&mut self, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
        let mut out = vec![];
        if k == 0 {
            return Ok(out);
        }
        self.head_begin(anchor)?;
        while out.len() < k {
            let (t, p) = self.head_next()?;
            if !go(p) {
                break;
            }
            out.push((t, p));
        }
        Ok(out)
    }
    /// The margin of the pick on row `row` of the last pass (row 0 of a plain step; before any pass, the pick that
    /// gave the first token), when the target reads margins. `None` by default.
    fn margin(&self, _row: usize) -> Option<f32> {
        None
    }
    /// Seconds on a clock that only moves forward.
    fn now(&self) -> f64;
}

/// When a target that defers the drafter's appends gives it the taps of committed positions (the Mac's,
/// `spec::MetalTarget`): the taps of plain steps and of copied passes wait, and reach the drafter in one append just
/// before its next chain; the taps of a pass the head drafted reach it at once. The appends the drafter sees, and so
/// its bits, are those of the Mac's loop of `9e464d15`. `X` is the taps of some positions.
#[derive(Debug)]
pub struct TapQueue<X> {
    pending: Vec<X>,
    /// Whether the head started a chain since the last pass.
    drafted: bool,
}

impl<X> Default for TapQueue<X> {
    fn default() -> Self {
        TapQueue { pending: vec![], drafted: false }
    }
}

impl<X> TapQueue<X> {
    /// A plain step committed one position, with its taps when the drafter reads them.
    pub fn plain(&mut self, taps: Option<X>) {
        self.pending.extend(taps);
        self.drafted = false;
    }

    /// A rows pass committed positions with taps `kept`: returned when they go to the drafter at once (the head
    /// drafted this pass), else held.
    pub fn rows(&mut self, kept: Option<X>) -> Option<X> {
        let now = std::mem::take(&mut self.drafted);
        match kept {
            Some(k) if now => Some(k),
            Some(k) => {
                self.pending.push(k);
                None
            }
            None => None,
        }
    }

    /// The head starts a chain: the taps held, oldest first, for one append before it.
    pub fn chain(&mut self) -> Vec<X> {
        self.drafted = true;
        std::mem::take(&mut self.pending)
    }
}

/// A running mean that forgets: the first value, then 0.8 old + 0.2 new.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Ema {
    pub(super) v: f64,
    pub(super) n: usize,
}

impl Ema {
    pub(super) fn add(&mut self, x: f64) {
        self.v = if self.n == 0 { x } else { 0.8 * self.v + 0.2 * x };
        self.n += 1;
    }
}

/// What a pass costs, in seconds, measured as the loop runs: a plain step (its taps given to the drafter
/// included), a rows pass of T rows (its commit and the drafter's append included). A T not run yet is priced
/// from the plain step by a prior ratio, scaled by how the rows run so far compare with theirs.
///
/// Under a [`CostTable`] (sampled decoding) every price is the table's, in plain steps, and nothing measured is
/// read: the counts the rule chooses, so the stream a seed consumes, then depend on no clock. The measured means are
/// still kept, their counts read for the order of the first steps only (a step's position, never its time).
pub(super) struct Costs {
    pub(super) plain: Ema,
    rows: Vec<Ema>,
    /// The target's prior cost of a rows pass of T rows over a plain step ([`super::Target::rows_prior`]).
    prior: Vec<f64>,
    fit: Ema,
    /// Seconds a draft.
    pub(super) draft: Ema,
    /// The fixed prices of sampled decoding, `None` for greedy decoding's measured ones.
    table: Option<CostTable>,
}

/// The fixed prices of the sampled auto rule, in plain steps: `rows[t]` a rows pass of `t` rows (index 0 unused,
/// `rows[1]` a plain step, 1), `draft` one draft of the head. Sampled decoding prices from it and from nothing
/// measured, so that a request with a seed gives the same tokens on every run: the rule's draft counts decide how
/// many values of the stream a pass reads, and counts priced from wall-clock means made a seed's text depend on
/// timing (the card gate of refactor 2, 28 of 28 timed sampled answers of the speculative server differ between two
/// jobs, `docs/mesures/inkling-refactor2-gate-2026-12-13.txt`). The distribution was exact either way: every count is
/// decided before the draws it covers. Greedy decoding keeps its measured prices: its tokens do not depend on them.
#[derive(Debug, Clone, PartialEq)]
pub struct CostTable {
    pub rows: Vec<f64>,
    pub draft: f64,
}

/// Inkling 2 Mini's sampled cost table, measured on the L40S on 2026-12-13, as ratios to a plain step (12.55 ms,
/// the median of 1,182 later plain steps) so that they carry roughly to other cards: the verify ms of a rows pass
/// inside the loop, wide kernels, int8 attention, pick on the card, V(2) 16.66, V(4) 20.64, V(6) 25.70, V(8) 30.42
/// (`docs/mesures/inkling-rows-2026-12-13.txt`, DIAGNOSTICS); V(3), V(5), V(7) the means of their neighbours; one
/// draft 1.75 ms (the same journal, 1.74 to 1.77 ms of drafting for one draft). The sampled pass also reads its rows
/// on the host, about 0.36 ms a row read (`docs/mesures/inkling-sampling-2026-12-13.txt`), which the table leaves
/// out.
pub const INKLING_SAMPLED_COSTS: [f64; 9] = [1.0, 1.0, 1.327, 1.486, 1.645, 1.846, 2.048, 2.236, 2.424];
/// One head draft of [`INKLING_SAMPLED_COSTS`], in plain steps.
pub const INKLING_SAMPLED_DRAFT: f64 = 0.139;

impl CostTable {
    /// The table a target's prior gives: its rows ratios as they are, no drafting cost (what the toy targets read).
    pub fn of_prior(prior: &[f64]) -> Self {
        let mut rows = prior.to_vec();
        if rows.len() > 1 {
            rows[1] = 1.0;
        }
        CostTable { rows, draft: 0.0 }
    }

    /// Inkling 2 Mini's L40S table ([`INKLING_SAMPLED_COSTS`]).
    pub fn inkling() -> Self {
        CostTable { rows: INKLING_SAMPLED_COSTS.to_vec(), draft: INKLING_SAMPLED_DRAFT }
    }

    /// `v2,v3,...,vN,draft`: the rows pass of 2 to N rows and one draft, in plain steps, each finite and positive,
    /// the rows not decreasing; refused by name otherwise. A plain step is 1.
    pub fn parse(v: &str) -> std::result::Result<Self, String> {
        let xs: Vec<f64> = v.split(',').map(|x| x.trim().parse::<f64>()).collect::<std::result::Result<_, _>>().map_err(|e| format!("{v:?}: {e}"))?;
        if xs.len() < 2 {
            return Err(format!("{v:?}: v2,...,vN,draft in plain steps, at least one row cost and the draft"));
        }
        let (rows, draft) = xs.split_at(xs.len() - 1);
        let mut r = vec![1.0, 1.0];
        r.extend_from_slice(rows);
        if r.iter().chain(draft).any(|x| !x.is_finite() || *x < 0.0) || r[2..].iter().any(|x| *x <= 0.0) {
            return Err(format!("{v:?}: every cost finite, the rows above zero, the draft not below"));
        }
        if r.windows(2).any(|w| w[1] < w[0]) {
            return Err(format!("{v:?}: a pass of more rows costs no less"));
        }
        Ok(CostTable { rows: r, draft: draft[0] })
    }

    /// The table for a target of rows passes of 1 to `rows_max` rows: rows beyond the table priced on its last
    /// slope; refused when it prices fewer than 2 rows.
    pub fn fit(&self, rows_max: usize) -> std::result::Result<Self, String> {
        if self.rows.len() < 3 {
            return Err("a cost table prices a rows pass of 2 rows at least".into());
        }
        let mut rows = self.rows.clone();
        let n = rows.len();
        let slope = rows[n - 1] - rows[n - 2];
        while rows.len() <= rows_max {
            let last = rows[rows.len() - 1];
            rows.push(last + slope);
        }
        rows.truncate(rows_max + 1);
        Ok(CostTable { rows, draft: self.draft })
    }
}

static SAMPLED_COSTS: std::sync::Mutex<Option<CostTable>> = std::sync::Mutex::new(None);

/// The sampled cost table of this process from now on (`llvq serve --sampled-costs`); `None` for the target's own
/// ([`super::Target::sampled_costs`]).
pub fn set_sampled_costs(t: Option<CostTable>) {
    *SAMPLED_COSTS.lock().unwrap_or_else(|e| e.into_inner()) = t;
}

/// The table [`set_sampled_costs`] set, if any.
pub fn sampled_costs_set() -> Option<CostTable> {
    SAMPLED_COSTS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Inkling's rows step on CUDA, its prior cost of a rows pass of T rows over a plain step (T = 0..=8, index 0
/// unused; [`crate::inkling::spec_cuda::CudaTarget`]'s [`super::Target::rows_prior`]): an estimate for the wide rows
/// on the L4, written (4c0f531b) before they were timed. The rows-wide job then measured w1 1.194, w2 1.404,
/// w4 1.872, w8 2.890 on the L4 (`docs/mesures/inkling-nuit-cuda-2026-12-12.txt` section 3), below it; no other
/// card. The loop rescales it by the passes it times (`Costs::fit`).
pub const ROWS_PRIOR: [f64; 9] = [1.0, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3];

/// [`ROWS_PRIOR`] carried to 16 rows, the prior of a target whose rows pass holds 16 (`--rows-max 16`): the same
/// values to 8 rows, then an *estimate* past them that no card has measured. It extrapolates the slope of the verify
/// pass timed inside the loop on the L40S with the wide kernels, 16.66 / 20.64 / 25.70 / 30.42 ms at 2 / 4 / 6 / 8
/// rows (`docs/mesures/inkling-rows-2026-12-13.txt`, DIAGNOSTICS): 2.29 ms a row, 7.54 % of the 8-row pass, so
/// `prior(T) = 3.3 (1 + 0.0754 (T - 8))` for T = 9..=16 (*computed*, two decimals). The greedy loop corrects it
/// online: the fit of every timed pass scales it (`Costs::fit`), and each T's own mean replaces it once T has run.
/// The MoE part of a pass may cost more than linear when its rows touch more distinct experts, which this line does
/// not see; the fit does.
pub const ROWS_PRIOR_16: [f64; 17] = [1.0, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.55, 3.80, 4.05, 4.30, 4.54, 4.79, 5.04, 5.29];

impl Costs {
    /// The costs priced from CUDA's prior ([`ROWS_PRIOR`]), what the tests read.
    #[cfg(test)]
    fn new() -> Self {
        Self::with_prior(ROWS_PRIOR.to_vec())
    }
    pub(super) fn with_prior(prior: Vec<f64>) -> Self {
        Costs { plain: Ema::default(), rows: vec![Ema::default(); prior.len()], prior, fit: Ema::default(), draft: Ema::default(), table: None }
    }
    /// A plain step's price: 1 under a table, else the measured mean.
    pub(super) fn plain_v(&self) -> f64 {
        if self.table.is_some() {
            1.0
        } else {
            self.plain.v
        }
    }
    /// A draft's price, 0 before one is measured.
    pub(super) fn draft_v(&self) -> f64 {
        match &self.table {
            Some(t) => t.draft,
            None if self.draft.n > 0 => self.draft.v,
            None => 0.0,
        }
    }
    pub(super) fn rows(&self, t: usize) -> f64 {
        if let Some(tab) = &self.table {
            tab.rows[t]
        } else if self.rows[t].n > 0 {
            self.rows[t].v
        } else {
            self.plain.v * self.prior[t] * if self.fit.n > 0 { self.fit.v } else { 1.0 }
        }
    }
    pub(super) fn add_rows(&mut self, t: usize, s: f64) {
        self.rows[t].add(s);
        if self.plain.n > 0 {
            self.fit.add(s / (self.plain.v * self.prior[t]));
        }
    }
}

/// The acceptance of a copied draft given that the drafts before it were kept, one rate for every row: (kept, seen)
/// pseudo-trials, starting at this prior of three in four. One in two (the Mac's) verifies nothing under
/// [`ROWS_PRIOR`]: two rows at 1.5 steps for an expected 1.5 tokens never beats a plain step, so the rate would
/// never be measured.
pub(super) const COPY_PRIOR: (f64, f64) = (3.0, 4.0);

/// At every pass where the matcher proposes a copy, both counts move this far back toward [`COPY_PRIOR`]
/// (`c <- f c + (1 - f) prior`) before the choice. The rate follows the last twenty or so copies, and a rate that
/// fell low enough to stop the copies climbs back to the prior while matches keep coming, so a copy that starts
/// late (a file after the reasoning) is tried again.
pub(super) const COPY_FORGET: f64 = 0.95;

/// How many of `n` copied drafts a pass verifies: the auto rule's cost model with a zero drafting cost. With `q`
/// the copy acceptance rate, a pass of `i` copied drafts is expected to give `1 + q + .. + q^i` tokens for the cost
/// of a rows pass of `i + 1` rows ([`Costs::rows`], the measured cost or its prior); `i = 0` is a plain step at its
/// measured cost. The `i` of most tokens a second wins, the smaller on a tie. `stop_p`, `kmin` and `count_draft`
/// govern the head's drafting and are not read: a copy costs no drafting.
pub(super) fn copy_count(costs: &Costs, q: f64, n: usize) -> usize {
    let mut best = (1.0 / costs.plain_v(), 0usize);
    let (mut keep, mut expect) = (1.0f64, 1.0f64);
    for i in 1..=n {
        keep *= q;
        expect += keep;
        let rate = expect / costs.rows(i + 1);
        if rate > best.0 {
            best = (rate, i);
        }
    }
    best.1
}

/// The token gate: the drafts kept are the longest prefix of `drafts` equal to the target's picks on their rows
/// (`picks[i]` is the pick after row `i`, so draft `i` is checked against `picks[i]`).
pub fn kept(drafts: &[u32], picks: &[u32]) -> usize {
    drafts.iter().zip(picks).take_while(|(d, p)| d == p).count()
}

/// Rows a pass commits of the anchor and `a` kept drafts, so that the cache holds what plain decoding fed: the
/// tokens emitted, but neither a stop token nor what follows it, nor the last token when the pass reaches `max_new`
/// (`room` tokens may still be emitted, at least 1). Plain decoding feeds every emitted token but the last of a
/// generation cut by `max_new`, and never feeds a stop. Audit S5: before, `a + 1` rows, the stop and the drafts after
/// it included, so a second turn on the same cache read them.
pub fn rows_to_commit(drafts: &[u32], a: usize, stop: &[u32], room: usize) -> usize {
    let s = drafts[..a].iter().position(|d| stop.contains(d)).unwrap_or(a);
    let e = s.min(room);
    if e == room {
        e
    } else {
        e + 1
    }
}

/// The token gate of a pass and its commit ([`Target::rows`]).
pub(crate) fn gate_of<'a>(drafts: &'a [u32], stop: &'a [u32], room: usize) -> impl Fn(&[u32]) -> (usize, usize) + 'a {
    move |picks: &[u32]| {
        let a = kept(drafts, picks);
        (a, rows_to_commit(drafts, a, stop, room))
    }
}

/// What an auto policy refuses before its first pass, by name (`who` the loop's name in the message): a draft count
/// the target's rows pass cannot verify, a prior of the wrong length, no source. Returns the target's prior.
pub(crate) fn check<T: Target>(t: &T, auto: AutoK, src: Sources, who: &str) -> Result<Vec<f64>> {
    let kmax = auto.kmax;
    let rows_max = t.max_rows();
    if kmax == 0 || kmax + 1 > rows_max {
        candle_core::bail!("{who}: {kmax} drafts at most, the rows step takes 1 to {}", rows_max.saturating_sub(1));
    }
    let prior = t.rows_prior();
    if prior.len() != rows_max + 1 {
        candle_core::bail!("{who}: a prior of {} costs for a rows pass of 1 to {rows_max} rows", prior.len());
    }
    if src.copy.is_none() && !src.head {
        candle_core::bail!("{who}: a draft source copies or reads the head");
    }
    Ok(prior)
}

/// Greedy decoding with the number of drafts chosen pass by pass (`--spec-k auto`), from `first` (the target's
/// pick after `prompt`, read by the caller, the head's taps of the prompt given when `src.head`). Every emitted
/// token is the target's pick, whatever is chosen. The rule is `auto.rule`'s: [`CalibratedRule`] or
/// [`BucketRule`]. `head` is read only when `src.head`. Each pass's tokens go to `em` before the next pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run<T: Target, S: super::DraftSource<T>>(
    t: &mut T,
    head: &mut S,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    auto: AutoK,
    src: Sources,
    em: &mut Emit,
) -> Result<GenOut> {
    let prior = check(t, auto, src, "greedy_auto")?;
    match auto.rule {
        AutoRule::Calibrated(c) => {
            let mut rule = CalibratedRule::new(auto.kmax, c, src, prior);
            drive(t, head, &mut Greedy, &mut rule, first, prompt, max_new, em)
        }
        AutoRule::Buckets { tau } => {
            let mut rule = BucketRule::new(auto.kmax, tau, src, prior)?;
            drive(t, head, &mut Greedy, &mut rule, first, prompt, max_new, em)
        }
    }
}

/// A fake model of the tests as a [`Target`] (`Taps = ()`; its own `plain` and `rows` count the taps).
#[cfg(test)]
pub(crate) struct Joined<'a, A> {
    pub inner: &'a mut A,
    pub stop: Vec<u32>,
    /// The prior of the rule's own target: CUDA's for the calibrated rule, the Mac's for the bucket rule.
    pub prior: Vec<f64>,
}

#[cfg(test)]
impl<A: AutoTarget> Target for Joined<'_, A> {
    type Taps = ();
    type Mark = ();
    fn feed(&mut self, _prompt: &[u32], _taps: bool) -> Result<(u32, Vec<()>)> {
        candle_core::bail!("a fake model is fed by its constructor")
    }
    fn step(&mut self, id: u32, taps: bool) -> Result<(u32, Option<()>)> {
        Ok((self.inner.plain(id, taps)?, None))
    }
    fn max_rows(&self) -> usize {
        self.prior.len() - 1
    }
    fn exactness(&self) -> super::Exactness {
        super::Exactness::BitIdentical
    }
    fn rows_prior(&self) -> Vec<f64> {
        self.prior.clone()
    }
    fn rows(&mut self, rows: &[u32], taps: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize, Option<()>)> {
        let (p, a) = self.inner.rows(rows, taps, gate)?;
        Ok((p, a, None))
    }
    fn margin(&self, row: usize) -> Option<f32> {
        self.inner.margin(row)
    }
    fn mark(&self) {}
    fn rollback(&mut self, _m: &()) -> Result<()> {
        Ok(())
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn stop_tokens(&self) -> &[u32] {
        &self.stop
    }
    fn now(&self) -> f64 {
        self.inner.now()
    }
}

/// The head of a fake model, read through [`Joined`].
#[cfg(test)]
pub(crate) struct JoinedHead;

#[cfg(test)]
impl<A: AutoTarget> super::DraftSource<Joined<'_, A>> for JoinedHead {
    fn needs_taps(&self) -> bool {
        true
    }
    fn reset(&mut self) -> Result<()> {
        Ok(())
    }
    fn prepare(&mut self, t: &mut Joined<'_, A>) -> Result<()> {
        t.inner.head_prepare()
    }
    fn begin(&mut self, t: &mut Joined<'_, A>, anchor: u32) -> Result<()> {
        t.inner.head_begin(anchor)
    }
    fn next(&mut self, t: &mut Joined<'_, A>) -> Result<(u32, f32)> {
        t.inner.head_next()
    }
    fn chain(&mut self, t: &mut Joined<'_, A>, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
        t.inner.head_chain(anchor, k, go)
    }
    fn block(&mut self, _t: &mut Joined<'_, A>, _text: &[u32], _anchor: u32, _k: usize, _room: usize) -> Result<Vec<u32>> {
        candle_core::bail!("the fake head drafts chains")
    }
}

/// The engine's auto loop ([`run`]) on a fake model, with the signature the loop had before the split, so the tests
/// and their recorded decisions read it unchanged.
#[cfg(test)]
pub(crate) fn auto_loop<T: AutoTarget>(t: &mut T, first: u32, prompt: &[u32], max_new: usize, stop: &[u32], auto: AutoK, src: Sources) -> Result<GenOut> {
    let prior = match auto.rule {
        AutoRule::Calibrated(_) => ROWS_PRIOR.to_vec(),
        AutoRule::Buckets { .. } => super::linear_prior(ROWS_MAX, 0.5),
    };
    auto_loop_prior(t, first, prompt, max_new, stop, auto, src, prior)
}

/// [`auto_loop`] on a target of `prior.len() - 1` rows a pass: a fake model of 16 rows reads [`ROWS_PRIOR_16`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_loop_prior<T: AutoTarget>(
    t: &mut T,
    first: u32,
    prompt: &[u32],
    max_new: usize,
    stop: &[u32],
    auto: AutoK,
    src: Sources,
    prior: Vec<f64>,
) -> Result<GenOut> {
    let mut j = Joined { inner: t, stop: stop.to_vec(), prior };
    run(&mut j, &mut JoinedHead, first, prompt, max_new, auto, src, &mut Emit::new(&mut |_| true))
}

/// The name the tests give [`Sources`], the name it had before the [`super::DraftSource`] trait.
#[cfg(test)]
use self::Sources as DraftSource;

/// The calibrated rule's price of a head pass, one draft at a time: with `P_i` the product of the first `i`
/// calibrated confidences, a rows pass of `i` drafts is expected to give `1 + P_1 + .. + P_i` tokens, priced at a
/// rows pass of `i + 1` rows (its measured cost or its prior), plus `i` drafts' drafting under `count_draft`.
///
/// Two ways to read it, one a mode ([`super::engine::Mode::head_chain`]). The greedy mode drafts the chain, calls
/// [`Self::after_draft`] with each draft's probability, and verifies [`Self::best_after_chain`]: the count of most
/// tokens a second over the whole chain. The sampled mode calls [`Self::before_draw`] with each draft's [`PreDraw`]
/// alone, which admits it or not before the next is drawn: the count may not depend on a drawn token.
pub(crate) struct HeadPricer<'a> {
    costs: &'a Costs,
    c: f64,
    auto: Calibrated,
    per_draft: f64,
    p_run: f64,
    expect: f64,
    best_k: usize,
    best_rate: f64,
    /// Drafts priced so far.
    n: usize,
}

/// What [`HeadPricer::before_draw`] decides of a sampled draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Admit {
    /// Verified, and drafting goes on.
    Take,
    /// Verified, and drafting stops after it (its confidence is under `stop_p`).
    TakeLast,
    /// Not worth its row: dropped, and no draft after it.
    Drop,
}

impl<'a> HeadPricer<'a> {
    /// `c` the calibration ratio, kept drafts over predicted.
    fn new(costs: &'a Costs, c: f64, auto: Calibrated) -> Self {
        let best_rate = if auto.kmin == 0 { 1.0 / costs.plain_v() } else { f64::NEG_INFINITY };
        let per_draft = costs.draft_v();
        HeadPricer { costs, c, auto, per_draft, p_run: 1.0, expect: 1.0, best_k: 0, best_rate, n: 0 }
    }

    fn cost(&self, i: usize) -> f64 {
        self.costs.rows(i + 1) + if self.auto.count_draft { self.per_draft * i as f64 } else { 0.0 }
    }

    /// Greedy: draft `n + 1`, of probability `p`, was drafted. Whether drafting stops after it.
    pub(crate) fn after_draft(&mut self, p: f32) -> bool {
        let q = (self.c * p as f64).min(1.0);
        self.p_run *= q;
        self.expect += self.p_run;
        self.n += 1;
        let i = self.n;
        let rate = self.expect / self.cost(i);
        if i >= self.auto.kmin && rate > self.best_rate {
            (self.best_k, self.best_rate) = (i, rate);
        }
        q < self.auto.stop_p as f64 && i >= self.auto.kmin
    }

    /// Greedy: the drafts verified of the chain priced, 0 for a plain step. With `kmin > 0` a plain step is not a
    /// candidate: the best of `i >= kmin`, or all that was drafted.
    pub(crate) fn best_after_chain(&self) -> usize {
        if self.best_k == 0 && self.auto.kmin > 0 {
            self.n
        } else {
            self.best_k
        }
    }

    /// Sampled: whether draft `n + 1` is verified, from its confidence before the draw. A draft is verified when it
    /// raises the expected tokens a second of the pass over the best count so far.
    pub(crate) fn before_draw(&mut self, conf: PreDraw) -> Admit {
        let q = (self.c * f64::from(conf.get())).min(1.0);
        let i = self.n + 1;
        let rate = (self.expect + self.p_run * q) / self.cost(i);
        if i > self.auto.kmin && rate <= self.best_rate {
            return Admit::Drop;
        }
        self.p_run *= q;
        self.expect += self.p_run;
        if i >= self.auto.kmin {
            self.best_rate = self.best_rate.max(rate);
        }
        self.n = i;
        if q < f64::from(self.auto.stop_p) && i >= self.auto.kmin {
            Admit::TakeLast
        } else {
            Admit::Take
        }
    }
}

/// What the last pass of [`CalibratedRule`] was, for its bookkeeping after the pass.
enum CalPass {
    /// A plain step: the first (it prices the rest), a plain run, the head idled by the ledger, or no head.
    Plain,
    /// The head drafted, and no count was worth a rows pass: a plain step, the drafting lost.
    Missed { draft_s: f64, calls: usize },
    /// A rows pass of copied drafts.
    Copy,
    /// A rows pass of the head's drafts, their confidences.
    Head { confs: Vec<f32>, draft_s: f64, calls: usize },
}

/// [`AutoRule::Calibrated`], CUDA's rule, in either mode.
///
/// The head: each pass drafts one token at a time with the drafter's probability of it, calibrated by the ratio of
/// the drafts kept to the probabilities of the drafts verified so far, and priced by a [`HeadPricer`]: the greedy
/// mode verifies the count of most tokens a second over the chain, `i = 0` a plain step at its measured cost, and
/// drafting stops after a draft under `stop_p`; the sampled mode decides draft by draft before each draw. Two passes
/// in a row that delivered fewer tokens a second, drafting included, than a plain step would have switch to
/// `plain_run` plain steps, then the rule drafts again. The first step is plain: it prices the rest, unless
/// `steady_plain`, under which it is not priced and the second step, plain too, prices the rest. The sampled mode
/// keeps `steady_plain` because it cannot bias the output: whether a step is priced reads only its position, never a
/// drawn token or a verdict.
///
/// A copy source (`src.copy`): after the first step and outside a plain run, every pass first asks the matcher for
/// up to `rows_max - 1` tokens (fewer near `max_new`), from the last copy's source moved on when `follow` is set;
/// [`copy_count`] picks how many to verify. With a gate (`src.gate`), only while it is open: a proposal whose source
/// the text has not followed long enough leaves the pass to the head, the copy rate untouched. A pass of at least
/// one copied draft is a rows pass of those drafts (point masses in the sampled mode); it does not draft with the
/// head and does not count toward the plain run. Otherwise the pass is the head's (with `src.head`) or a plain step.
pub(crate) struct CalibratedRule {
    kmax: usize,
    rows_max: usize,
    /// How many copied drafts a pass may propose ([`CopyWidth`]): `rows_max - 1` on a target of 8 rows or fewer.
    copy_width: CopyWidth,
    auto: Calibrated,
    src: Sources,
    costs: Costs,
    /// Calibration of the drafter's probabilities: kept drafts over predicted, from `prior` pseudo-trials.
    kept_sum: f64,
    pred_sum: f64,
    plain_left: usize,
    misses: usize,
    copy_acc: (f64, f64),
    /// The last copy's source and the text's length then: where that copy stands now is `from + len - then`.
    source: Option<(usize, usize)>,
    gate: GateState,
    /// The head's ledger ([`Calibrated::ledger`]): the mean realised rate and the passes in it; passes left idle.
    ledger_mean: f64,
    ledger_n: usize,
    head_off: usize,
    /// Under `steady_plain`, the first step after the prompt is not priced ([`Calibrated::steady_plain`]).
    unpriced: bool,
    last: CalPass,
}

impl CalibratedRule {
    /// The rule of sampled decoding: prices from `table` ([`CostTable`]), never from a clock.
    pub(crate) fn sampled(kmax: usize, auto: Calibrated, src: Sources, prior: Vec<f64>, table: CostTable) -> Self {
        let mut r = Self::new(kmax, auto, src, prior);
        r.costs.table = Some(table);
        r
    }

    /// A pass's drafting in plain steps: its seconds over a measured plain step, or `calls` drafts of the table.
    fn drafting(&self, draft_s: f64, calls: usize) -> f64 {
        match &self.costs.table {
            Some(t) => t.draft * calls as f64,
            None => draft_s / self.costs.plain.v,
        }
    }

    /// A pass's verify in plain steps: its seconds over a measured plain step, or the table's pass of `rows`.
    fn verify(&self, sec: f64, rows: usize) -> f64 {
        match &self.costs.table {
            Some(t) => t.rows[rows],
            None => sec / self.costs.plain.v,
        }
    }

    pub(crate) fn new(kmax: usize, auto: Calibrated, src: Sources, prior: Vec<f64>) -> Self {
        CalibratedRule {
            kmax,
            rows_max: prior.len() - 1,
            copy_width: CopyWidth::new(prior.len() - 1),
            auto,
            src,
            costs: Costs::with_prior(prior),
            kept_sum: auto.prior,
            pred_sum: auto.prior,
            plain_left: 0,
            misses: 0,
            copy_acc: COPY_PRIOR,
            source: None,
            gate: GateState::default(),
            ledger_mean: 0.0,
            ledger_n: 0,
            head_off: 0,
            unpriced: auto.steady_plain,
            last: CalPass::Plain,
        }
    }

    /// A pass that drafted and did not pay counts toward a plain run.
    fn missed(&mut self) {
        self.misses += 1;
        if self.misses >= 2 && self.auto.plain_run > 0 {
            (self.plain_left, self.misses) = (self.auto.plain_run, 0);
        }
    }
}

impl<T: Target, M: Mode<T>> Rule<T, M> for CalibratedRule {
    fn out(&self) -> GenOut {
        // A copied pass may hold up to rows_max - 1 drafts, more than kmax.
        let width = if self.src.copy.is_some() { self.rows_max } else { self.kmax + 1 };
        GenOut { hist: vec![0; width], chosen: vec![0; width], ..Default::default() }
    }

    fn plan<S: super::DraftSource<T>>(&mut self, t: &mut T, head: &mut S, mode: &mut M, text: &[u32], anchor: u32, room: usize, out: &mut GenOut) -> Result<Plan<M::D>> {
        let plain_step = self.plain_left > 0 || self.costs.plain.n == 0;
        if !plain_step {
            if let Some(cfg) = self.src.copy {
                let prefer = self.source.map(|(from, then)| from + text.len() - then);
                let found = copy::propose_from(text, self.copy_width.drafts().min(room), cfg, prefer);
                if let Some(c) = &found {
                    self.source = Some((c.from, text.len()));
                }
                let (gate, sg) = (&mut self.gate, self.src.gate);
                let open = |c: &copy::CopyDraft| match sg {
                    None => true,
                    Some(g) => gate.see(g, copy::run_before(text, c.from, g.open_at)),
                };
                if let Some(c) = found.filter(open) {
                    self.copy_acc.0 = COPY_FORGET * self.copy_acc.0 + (1.0 - COPY_FORGET) * COPY_PRIOR.0;
                    self.copy_acc.1 = COPY_FORGET * self.copy_acc.1 + (1.0 - COPY_FORGET) * COPY_PRIOR.1;
                    let n = copy_count(&self.costs, self.copy_acc.0 / self.copy_acc.1, c.tokens.len());
                    if n > 0 {
                        self.last = CalPass::Copy;
                        return Ok(Plan::rows(c.tokens[..n].iter().map(|&x| M::point(x)).collect(), self.src.head, 0.0));
                    }
                }
            }
        }
        if plain_step || !self.src.head || self.head_off > 0 {
            if !plain_step && self.src.head {
                // The ledger idles the head: a plain step that keeps its taps.
                self.head_off -= 1;
            }
            self.last = CalPass::Plain;
            return Ok(Plan::step(self.src.head, 0.0));
        }
        let td = t.now();
        let c = self.kept_sum / self.pred_sum;
        head.begin(t, anchor)?;
        let mut pricer = HeadPricer::new(&self.costs, c, self.auto);
        let (drafts, confs, calls) = mode.head_chain(t, head, self.kmax, &mut pricer)?;
        let draft_s = t.now() - td;
        self.costs.draft.add(draft_s / calls.max(1) as f64);
        out.chosen[drafts.len()] += 1;
        if drafts.is_empty() {
            self.last = CalPass::Missed { draft_s, calls };
            return Ok(Plan::step(true, draft_s));
        }
        self.last = CalPass::Head { confs, draft_s, calls };
        Ok(Plan::rows(drafts, true, draft_s))
    }

    fn after_step(&mut self, sec: f64, out: &mut GenOut) {
        match self.last {
            CalPass::Plain => {
                if !std::mem::take(&mut self.unpriced) {
                    self.costs.plain.add(sec);
                }
                self.plain_left = self.plain_left.saturating_sub(1);
                out.chosen[0] += 1;
            }
            CalPass::Missed { draft_s, calls } => {
                self.costs.plain.add(sec);
                self.missed();
                let r = 1.0 / (self.drafting(draft_s, calls) + self.verify(sec, 1));
                self.head_off = ledger(self.auto.ledger, &mut self.ledger_mean, &mut self.ledger_n, r);
            }
            CalPass::Copy | CalPass::Head { .. } => unreachable!("a rows pass planned"),
        }
    }

    fn after_rows(&mut self, n: usize, a: usize, sec: f64, out: &mut GenOut) {
        match std::mem::replace(&mut self.last, CalPass::Plain) {
            CalPass::Copy => {
                out.chosen[n] += 1;
                out.copy_passes += 1;
                out.copy_drafted += n;
                out.copy_accepted += a;
                // Each verified copy is a trial: those kept, and the first refused.
                self.copy_acc.0 += a as f64;
                self.copy_acc.1 += (a + 1).min(n) as f64;
                if let Some(g) = self.src.gate {
                    self.gate.result(g, a);
                }
                self.copy_width.after(n, a);
                self.costs.add_rows(n + 1, sec);
            }
            CalPass::Head { confs, draft_s, calls } => {
                // Each verified draft is a trial: those kept, and the first refused.
                for (j, &p) in confs.iter().enumerate().take(a + 1) {
                    self.pred_sum += f64::from(p);
                    self.kept_sum += (j < a) as u32 as f64;
                }
                self.costs.add_rows(n + 1, sec);
                // Did the pass, drafting included, beat a plain step? Its tokens over its cost in plain steps.
                let r = (a + 1) as f64 / (self.drafting(draft_s, calls) + self.verify(sec, n + 1));
                self.head_off = ledger(self.auto.ledger, &mut self.ledger_mean, &mut self.ledger_n, r);
                if r < 1.0 {
                    self.missed();
                } else {
                    self.misses = 0;
                }
            }
            CalPass::Plain | CalPass::Missed { .. } => unreachable!("a step planned"),
        }
    }

    fn finish(&self, out: &mut GenOut) {
        out.gate_opens = self.gate.opens;
    }
}

/// One head pass into the ledger ([`Calibrated::ledger`]): `r` its realised rate over a plain step's. The passes the
/// head now stays idle: `idle` when the mean of two passes or more is under 1 (the mean then starts again), else 0.
pub(super) fn ledger(idle: usize, mean: &mut f64, n: &mut usize, r: f64) -> usize {
    if idle == 0 {
        return 0;
    }
    *mean = if *n == 0 { r } else { 0.8 * *mean + 0.2 * r };
    *n += 1;
    if *n >= 2 && *mean < 1.0 {
        *n = 0;
        return idle;
    }
    0
}

/// Probability buckets of [`AutoRule::Buckets`]: tenths.
const BUCKETS: usize = 10;

/// Plain steps the drafter stays idle ([`BucketRule`]) after [`IDLE_AFTER`] passes in a row that verified no draft
/// (`docs/mesures/inkling-spec-mac-2026-12-11.txt` line 107).
const IDLE: usize = 8;
const IDLE_AFTER: usize = 2;

/// The bucket rule's prior on a copied draft, kept given the drafts before it: one in two
/// (`docs/mesures/inkling-recopie-mac-2026-12-12.txt` line 26), as (kept, seen) pseudo-trials.
const MAC_COPY_PRIOR: (f64, f64) = (1.0, 2.0);

/// Running estimates of [`BucketRule`]: the acceptance of a draft by its drafter probability (tenths), the seconds
/// of a pass by its row count, the seconds of a drafter call.
struct BucketState {
    /// (accepted, seen) a probability bucket, from a prior of 2 drafts at the bucket's lower edge.
    acc: [(f64, f64); BUCKETS],
    /// Seconds of a call of `n + 1` rows (index n), exponential mean; `None` until measured.
    cost: Vec<Option<f64>>,
    draft_s: Option<f64>,
    /// (accepted, seen) of a copied draft given that the drafts before it were kept, one rate for every row, from
    /// a prior of one in two (`docs/mesures/inkling-recopie-mac-2026-12-12.txt` line 26).
    copy_acc: (f64, f64),
    /// The target's prior cost of a call of T rows over a one-row step ([`super::Target::rows_prior`]).
    prior: Vec<f64>,
}

impl BucketState {
    /// The state priced from the Mac's prior (slope 0.5), what the tests read.
    #[cfg(test)]
    fn new(kmax: usize) -> Self {
        Self::with_prior(kmax, super::linear_prior(kmax + 1, 0.5))
    }
    fn with_prior(kmax: usize, prior: Vec<f64>) -> Self {
        let mut acc = [(0.0, 0.0); BUCKETS];
        for (b, a) in acc.iter_mut().enumerate() {
            *a = (2.0 * b as f64 / BUCKETS as f64, 2.0);
        }
        BucketState { acc, cost: vec![None; kmax + 2], draft_s: None, copy_acc: MAC_COPY_PRIOR, prior }
    }

    fn bucket(p: f32) -> usize {
        ((p.max(0.0) * BUCKETS as f32) as usize).min(BUCKETS - 1)
    }

    fn rate(&self, p: f32) -> f64 {
        let (a, n) = self.acc[Self::bucket(p)];
        a / n
    }

    fn see(&mut self, p: f32, ok: bool) {
        let e = &mut self.acc[Self::bucket(p)];
        e.0 += f64::from(u8::from(ok));
        e.1 += 1.0;
    }

    fn ema(slot: &mut Option<f64>, v: f64) {
        *slot = Some(match *slot {
            None => v,
            Some(m) => 0.8 * m + 0.2 * v,
        });
    }

    /// Seconds of a call of `rows` rows: measured, else the one-row step times the target's prior. On the Mac
    /// ([`crate::inkling::spec::MetalTarget`]) that is 1 + 0.5 (rows - 1), the slope `inkverify steady` reads with
    /// the wide rows (2.49 one-row steps at 4 rows, 4.35 at 8).
    fn cost_of(&self, rows: usize) -> Option<f64> {
        self.cost[rows - 1].or_else(|| self.cost[0].map(|c| c * self.prior[rows]))
    }

    /// The draft count of best expected tokens a second, 0 for a plain step.
    fn choose(&self, probs: &[f32]) -> usize {
        let rates: Vec<f64> = probs.iter().map(|&p| self.rate(p)).collect();
        self.choose_rates(&rates)
    }

    /// Acceptance of a copied draft given that the drafts before it were kept.
    fn copy_rate(&self) -> f64 {
        self.copy_acc.0 / self.copy_acc.1
    }

    /// [`Self::choose`] from each draft's chance of being kept given the drafts before it.
    fn choose_rates(&self, rates: &[f64]) -> usize {
        let Some(c1) = self.cost_of(1) else { return 0 };
        let mut best = (1.0 / c1, 0usize);
        let (mut keep, mut tokens) = (1.0f64, 1.0f64);
        for (i, &r) in rates.iter().enumerate() {
            keep *= r;
            tokens += keep;
            if let Some(c) = self.cost_of(i + 2) {
                if tokens / c > best.0 {
                    best = (tokens / c, i + 1);
                }
            }
        }
        best.1
    }
}

/// [`AutoRule::Buckets`], the Mac's rule (its `greedy_auto` as measured on 2026-12-12, `9e464d15`). Greedy only: it
/// truncates a chain after the drafts are drawn, so it implements [`Rule`] for [`Greedy`] alone and has no sampled
/// form.
///
/// Each pass first asks the copy source, when there is one, for up to `kmax` tokens (fewer near `max_new`), from the
/// last copy's source moved on when `follow` is set, and verifies the count of best expected tokens a second under
/// one copy rate for every row. Otherwise, once the drafter is not idle, the head drafts while the measured chance
/// that every draft so far is kept stays at least `tau` ([`super::DraftSource::chain`]), and the pass verifies the count
/// of best expected tokens a second, the acceptance of each draft read from its probability's tenth. A count of
/// zero is a plain one-row step; so is every pass until a plain step has been timed. After two passes in a row that
/// verified no drafted draft, the drafter stays idle for 8 plain steps; the loop starts with it idle for 2.
pub(crate) struct BucketRule {
    kmax: usize,
    tau: f32,
    src: Sources,
    st: BucketState,
    /// Plain steps left with the drafter idle; passes in a row that verified no draft.
    idle_left: usize,
    empty: usize,
    /// The last copy's source and the text's length then: where that copy stands now is `from + len - then`.
    source: Option<(usize, usize)>,
    /// The last pass: whether its drafts were copied, and their drafter probabilities.
    copied: bool,
    probs: Vec<f32>,
}

impl BucketRule {
    fn new(kmax: usize, tau: f32, src: Sources, prior: Vec<f64>) -> Result<Self> {
        if src.gate.is_some() {
            candle_core::bail!("greedy_auto: the bucket rule has no copy gate (source {})", src.name());
        }
        Ok(BucketRule {
            kmax,
            tau,
            src,
            st: BucketState::with_prior(kmax, prior),
            idle_left: 2,
            empty: 0,
            source: None,
            copied: false,
            probs: vec![],
        })
    }
}

impl<T: Target> Rule<T, Greedy> for BucketRule {
    fn out(&self) -> GenOut {
        GenOut { hist: vec![0; self.kmax + 1], ..Default::default() }
    }

    fn plan<S: super::DraftSource<T>>(&mut self, t: &mut T, head: &mut S, _mode: &mut Greedy, text: &[u32], anchor: u32, room: usize, _out: &mut GenOut) -> Result<Plan<u32>> {
        let mut drafts: Vec<(u32, f32)> = vec![];
        let (mut copied, mut pass_ds) = (false, 0.0);
        if let Some(cfg) = self.src.copy {
            let prefer = self.source.map(|(from, then)| from + text.len() - then);
            if let Some(c) = copy::propose_from(text, self.kmax.min(room), cfg, prefer) {
                self.source = Some((c.from, text.len()));
                let rates = vec![self.st.copy_rate(); c.tokens.len()];
                let n = self.st.choose_rates(&rates);
                drafts = c.tokens[..n].iter().map(|&t| (t, f32::NAN)).collect();
                copied = n > 0;
            }
        }
        if !copied && self.idle_left == 0 && self.src.head {
            head.prepare(t)?;
            let td = t.now();
            // Draft while the chance that every draft so far is taken stays at least `tau`.
            let (st, tau) = (&self.st, self.tau);
            let mut keep = 1.0f64;
            let mut go = |p: f32| {
                keep *= st.rate(p);
                keep >= f64::from(tau)
            };
            drafts = head.chain(t, anchor, self.kmax, &mut go)?;
            let ds = t.now() - td;
            pass_ds = ds;
            BucketState::ema(&mut self.st.draft_s, ds);
            let probs: Vec<f32> = drafts.iter().map(|d| d.1).collect();
            drafts.truncate(self.st.choose(&probs));
        }
        self.copied = copied;
        self.probs = drafts.iter().map(|d| d.1).collect();
        Ok(if drafts.is_empty() {
            Plan::step(self.src.head, pass_ds)
        } else {
            Plan::rows(drafts.into_iter().map(|d| d.0).collect(), self.src.head, pass_ds)
        })
    }

    fn after_step(&mut self, sec: f64, out: &mut GenOut) {
        out.hist[0] += 1;
        BucketState::ema(&mut self.st.cost[0], sec);
        if self.idle_left > 0 {
            self.idle_left -= 1;
        } else {
            self.empty += 1;
            if self.empty >= IDLE_AFTER {
                self.idle_left = IDLE;
                self.empty = 0;
            }
        }
    }

    fn after_rows(&mut self, n: usize, a: usize, sec: f64, out: &mut GenOut) {
        BucketState::ema(&mut self.st.cost[n], sec);
        if self.copied {
            out.copy_passes += 1;
            out.copy_drafted += n;
            out.copy_accepted += a;
            self.st.copy_acc.0 += a as f64;
            self.st.copy_acc.1 += (a + 1).min(n) as f64;
        } else {
            for (i, &p) in self.probs.iter().enumerate().take((a + 1).min(n)) {
                self.st.see(p, i < a);
            }
            self.empty = if a == 0 { self.empty + 1 } else { 0 };
            if self.empty >= IDLE_AFTER {
                self.idle_left = IDLE;
                self.empty = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STOP: u32 = 1;

    /// [`AutoK::TUNED`] with a floor of two drafts and the drafting priced.
    fn kmin2() -> AutoK {
        let c = AutoK::TUNED.calibration().unwrap();
        AutoK::calibrated(5, Calibrated { kmin: 2, count_draft: true, ..c })
    }

    /// A model's pick after a history.
    type Model = Box<dyn Fn(&[u32]) -> u32>;

    /// A model on the host: its pick after a history is `next(history)`. The cache is the committed history; a
    /// rows pass commits what the gate keeps and nothing else. The clock moves by fixed costs, so every decision
    /// of the loop is reproducible.
    struct Fake {
        next: Model,
        hist: Vec<u32>,
        clock: f64,
        /// Positions whose taps went to the drafter.
        taps: usize,
        /// The head's chain: its context and how many drafts it gave.
        chain: Vec<u32>,
        drafted: usize,
        /// Every rows pass: (rows, rows committed).
        commits: Vec<(usize, usize)>,
        /// The head is right `head_right` times in four (3 by default), and says 0.95 when right, 0.4 when wrong;
        /// with `overconfident`, 0.95 always.
        head_right: usize,
        overconfident: bool,
        /// The head's probability when wrong (0.4 by default).
        wrong_p: f32,
        /// From this history length on, the head is right one time in four (never, by default).
        weak_from: usize,
        /// Seconds the first plain step costs above [`PLAIN_S`] (0 by default): the step after the prompt.
        slow_first: f64,
        /// Plain steps taken.
        plains: usize,
        /// The most rows a pass holds ([`ROWS_MAX`] by default, 16 for `--rows-max 16`).
        max_rows: usize,
    }

    /// Seconds of a plain step and of a rows pass of T rows (the L40S's base ratios, rounded).
    const PLAIN_S: f64 = 1.0;
    const ROWS_S: [f64; ROWS_MAX + 1] = [0.0, 1.33, 1.55, 1.75, 1.79, 1.95, 2.1, 2.25, 2.4];
    /// Seconds of a rows pass of 9 to 16 rows on the 16-row fake: 2.4 and 0.18 a row past 8 (the L40S's 2.29 ms
    /// a row over a 12.55 ms plain step, rounded), a line the prior does not know exactly.
    fn rows_s(t: usize) -> f64 {
        if t <= ROWS_MAX {
            ROWS_S[t]
        } else {
            ROWS_S[ROWS_MAX] + 0.18 * (t - ROWS_MAX) as f64
        }
    }

    impl Fake {
        fn new(next: Model, prompt: &[u32]) -> (Self, u32) {
            let first = next(prompt);
            (
                Fake {
                    next,
                    hist: prompt.to_vec(),
                    clock: 0.0,
                    taps: 0,
                    chain: vec![],
                    drafted: 0,
                    commits: vec![],
                    head_right: 3,
                    overconfident: false,
                    wrong_p: 0.4,
                    weak_from: usize::MAX,
                    slow_first: 0.0,
                    plains: 0,
                    max_rows: ROWS_MAX,
                },
                first,
            )
        }
    }

    impl AutoTarget for Fake {
        fn plain(&mut self, id: u32, tapped: bool) -> Result<u32> {
            self.hist.push(id);
            self.clock += PLAIN_S + if self.plains == 0 { self.slow_first } else { 0.0 };
            self.plains += 1;
            self.taps += tapped as usize;
            Ok((self.next)(&self.hist))
        }
        fn rows(&mut self, rows: &[u32], tapped: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize)> {
            assert!(!rows.is_empty() && rows.len() <= self.max_rows, "{} rows", rows.len());
            let mut h = self.hist.clone();
            let mut picks = vec![];
            for &r in rows {
                h.push(r);
                picks.push((self.next)(&h));
            }
            let (a, c) = gate(&picks);
            assert!(a < rows.len() && (1..=a + 1).contains(&c), "kept {a} of {} drafts, commit {c}", rows.len() - 1);
            self.hist.extend_from_slice(&rows[..c]);
            self.clock += rows_s(rows.len());
            self.taps += if tapped { c } else { 0 };
            self.commits.push((rows.len(), c));
            Ok((picks, a))
        }
        fn head_begin(&mut self, anchor: u32) -> Result<()> {
            self.chain = self.hist.clone();
            self.chain.push(anchor);
            self.drafted = 0;
            self.clock += 0.02;
            Ok(())
        }
        fn head_next(&mut self) -> Result<(u32, f32)> {
            // Right `head_right` times in four, and confident when right (always, when overconfident).
            let right = (self.next)(&self.chain);
            let right_in_four = if self.chain.len() >= self.weak_from { 1 } else { self.head_right };
            let wrong = (self.chain.len() + self.drafted) % 4 >= right_in_four;
            let tok = if wrong { right + 1 } else { right };
            self.chain.push(tok);
            self.drafted += 1;
            self.clock += 0.05;
            Ok((tok, if wrong && !self.overconfident { self.wrong_p } else { 0.95 }))
        }
        fn now(&self) -> f64 {
            self.clock
        }
    }

    /// A file of `n` tokens in 2..=40, with some 7s.
    fn file(n: usize, seed: u32) -> Vec<u32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                2 + (x >> 16) % 39
            })
            .collect()
    }

    /// An edit: the prompt holds a file, the model writes it back with every 7 renamed 99, then stops.
    fn edit_model(prompt_len: usize, f: Vec<u32>) -> Model {
        Box::new(move |h: &[u32]| {
            let i = h.len() - prompt_len;
            match f.get(i) {
                Some(7) => 99,
                Some(&t) => t,
                None => STOP,
            }
        })
    }

    /// Fresh text: a hash of the last three tokens over a small vocabulary, so short n-grams recur and copies are
    /// proposed and often refused. Never the stop token.
    fn fresh_model() -> Model {
        Box::new(|h: &[u32]| {
            let n = h.len();
            let a = h[n.saturating_sub(3)..].iter().fold(2166136261u32, |s, &t| (s ^ t).wrapping_mul(16777619));
            2 + a % 23
        })
    }

    fn plain_ref(next: &dyn Fn(&[u32]) -> u32, prompt: &[u32], max_new: usize) -> Vec<u32> {
        let mut h = prompt.to_vec();
        let mut out = vec![];
        let mut t = next(&h);
        while out.len() < max_new && t != STOP {
            out.push(t);
            h.push(t);
            t = next(&h);
        }
        out
    }

    const SOURCES: [&str; 7] = ["head", "copy", "copy+head", "copy-follow", "copy-follow+head", "copy-gate", "copy-gate+head"];

    /// Fresh text that never repeats for long: a hash of the last three tokens and of the position, so short n-grams
    /// recur, copies are proposed and refused, and no source is followed for long. Never the stop token.
    fn chatter_model() -> Model {
        Box::new(|h: &[u32]| {
            let n = h.len();
            let a = h[n.saturating_sub(3)..].iter().fold(2166136261u32 ^ n as u32, |s, &t| (s ^ t).wrapping_mul(16777619));
            2 + a % 23
        })
    }

    /// A rewrite after a preamble: the model writes 80 tokens of chatter, then the prompt's file of 500 tokens with
    /// its two 7s renamed 99, then stops.
    fn rewrite_model(prompt_len: usize, f: Vec<u32>) -> Model {
        let chatter = chatter_model();
        Box::new(move |h: &[u32]| {
            let i = h.len() - prompt_len;
            if i < 80 {
                return chatter(h);
            }
            match f.get(i - 80) {
                Some(7) => 99,
                Some(&t) => t,
                None => STOP,
            }
        })
    }

    /// The two models, by name, with their prompt.
    fn case(name: &str) -> (Vec<u32>, Model) {
        match name {
            "edit" => {
                let f = file(300, 5);
                let mut prompt = vec![3, 4, 5];
                prompt.extend_from_slice(&f);
                prompt.push(6);
                let m = edit_model(prompt.len(), f);
                (prompt, m)
            }
            "rewrite" => {
                // A file whose only 7s are at 150 and 320.
                let mut f: Vec<u32> = file(500, 11).into_iter().map(|t| if t == 7 { 8 } else { t }).collect();
                (f[150], f[320]) = (7, 7);
                let mut prompt = vec![3, 4, 5];
                prompt.extend_from_slice(&f);
                prompt.push(6);
                let m = rewrite_model(prompt.len(), f);
                (prompt, m)
            }
            "chatter" => (vec![9, 10, 11, 12], chatter_model()),
            _ => (vec![9, 10, 11, 12], fresh_model()),
        }
    }

    fn run(name: &str, s: &str, max_new: usize) -> (GenOut, Fake, Vec<u32>) {
        let (prompt, m) = case(name);
        let (mut fake, first) = Fake::new(m, &prompt);
        let g = auto_loop(&mut fake, first, &prompt, max_new, &[STOP], AutoK::TUNED, DraftSource::parse(s).unwrap()).unwrap();
        (g, fake, prompt)
    }

    #[test]
    fn every_source_emits_the_plain_tokens() {
        for name in ["edit", "fresh", "rewrite", "chatter"] {
            for max_new in [1, 2, 7, 8, 30, 301, 302, 1000] {
                let (prompt, m) = case(name);
                let want = plain_ref(m.as_ref(), &prompt, max_new);
                for s in SOURCES {
                    let src = DraftSource::parse(s).unwrap();
                    let (g, fake, _) = run(name, s, max_new);
                    assert_eq!(g.tokens, want, "{name} max_new {max_new} {s}");
                    // The cache holds what plain decoding fed: the prompt, then every emitted token, but the last when
                    // the generation reached max_new; never a stop token or a row after it (audit S5).
                    let n = g.tokens.len();
                    let fed = if n == max_new { n - 1 } else { n };
                    assert_eq!(fake.hist[prompt.len()..], g.tokens[..fed], "{name} {max_new} {s}");
                    // The drafter read every committed position when the head is a source, none otherwise.
                    assert_eq!(fake.taps, if src.head { fake.hist.len() - prompt.len() } else { 0 }, "{name} {max_new} {s}");
                    assert_eq!(g.passes, g.pass_log.len());
                    assert_eq!(g.chosen.iter().sum::<usize>(), g.passes, "{name} {max_new} {s}");
                    assert_eq!(g.hist.iter().sum::<usize>(), fake.commits.len());
                    assert_eq!(g.pass_log.iter().map(|p| p.1).sum::<usize>(), g.accepted);
                    assert!(g.copy_accepted <= g.copy_drafted && g.accepted <= g.drafted);
                    if src.copy.is_none() {
                        assert_eq!((g.copy_passes, g.hist.len()), (0, AutoK::TUNED.kmax + 1));
                    } else {
                        assert_eq!(g.hist.len(), ROWS_MAX);
                    }
                }
            }
        }
    }

    /// Turn 1 rewrites a file, then turn 2 (`3 4 6` after it) rewrites it again, each token shifted by where turn 2
    /// starts: a cache that kept a stop token or the drafts after it would shift them otherwise.
    #[test]
    fn the_cache_after_a_stop_is_plain_decodings() {
        let f = file(60, 5);
        let mut prompt = vec![3, 4, 5];
        prompt.extend_from_slice(&f);
        prompt.push(6);
        let model = |f: Vec<u32>| -> Model {
            Box::new(move |h: &[u32]| {
                let m = h.iter().rposition(|&t| t == 6).unwrap();
                match f.get(h.len() - m - 1) {
                    Some(7) => 99,
                    Some(&t) => t + (m % 5) as u32,
                    None => STOP,
                }
            })
        };
        let user = [3u32, 4, 6];
        let mut cut = 0;
        for s in SOURCES {
            for max_new in [61, 1000] {
                let m = model(f.clone());
                let t1 = plain_ref(m.as_ref(), &prompt, max_new);
                let mut plain_hist = prompt.clone();
                plain_hist.extend_from_slice(&t1);
                plain_hist.extend_from_slice(&user);
                let t2 = plain_ref(m.as_ref(), &plain_hist, max_new);

                let (mut fake, first) = Fake::new(model(f.clone()), &prompt);
                let g1 = auto_loop(&mut fake, first, &prompt, max_new, &[STOP], AutoK::TUNED, DraftSource::parse(s).unwrap()).unwrap();
                assert_eq!(g1.tokens, t1, "{s} turn 1");
                assert_eq!(g1.tokens.len(), 60, "{s}: the stop ends turn 1");
                if let (Some(c), Some(p)) = (fake.commits.last(), g1.pass_log.iter().rev().find(|p| p.0 > 1)) {
                    cut += usize::from(c.1 < p.1 + 1);
                }
                let mut next = 0;
                for &u in &user {
                    next = fake.plain(u, DraftSource::parse(s).unwrap().head).unwrap();
                }
                let hist = fake.hist.clone();
                let g2 = auto_loop(&mut fake, next, &hist, max_new, &[STOP], AutoK::TUNED, DraftSource::parse(s).unwrap()).unwrap();
                assert_eq!(g2.tokens, t2, "{s} max_new {max_new}: turn 2 is not plain decoding's");
            }
        }
        assert!(cut > 0, "no case met a stop inside an accepted run");
    }

    #[test]
    fn a_rows_pass_commits_the_anchor_and_the_drafts_kept() {
        for s in SOURCES {
            for name in ["edit", "fresh", "rewrite", "chatter"] {
                let (g, fake, _) = run(name, s, 400);
                // Every pass of more than one row is a rows pass; each committed its anchor and the drafts kept, but
                // the last, which stops at a stop token or at max_new (rows_to_commit).
                let mut rows: Vec<(usize, usize)> = g.pass_log.iter().filter(|p| p.0 > 1).map(|p| (p.0, p.1 + 1)).collect();
                assert_eq!(rows.len(), fake.commits.len(), "{name} {s}");
                let (Some(last), Some(got)) = (rows.pop(), fake.commits.last()) else { continue };
                assert_eq!(rows[..], fake.commits[..fake.commits.len() - 1], "{name} {s}");
                assert!(last.0 == got.0 && (1..=last.1).contains(&got.1), "{name} {s}: last pass {last:?}, committed {got:?}");
                assert!(fake.commits.iter().all(|&(r, k)| k <= r));
            }
        }
    }

    /// A target of 16 rows a pass (`--rows-max 16`): every source emits the plain tokens; on an edit the copy width
    /// grows and passes of more than eight rows land, so the file takes fewer passes than on 8 rows; on chatter, where
    /// copies are refused, the width shrinks back and few passes run past eight rows. The head keeps its own cap.
    #[test]
    fn a_sixteen_row_target_copies_in_wider_passes_and_emits_the_plain_tokens() {
        let run16 = |name: &str, s: &str, max_new: usize, rows: usize| {
            let (prompt, m) = case(name);
            let (mut fake, first) = Fake::new(m, &prompt);
            fake.max_rows = rows;
            let prior = if rows == 16 { ROWS_PRIOR_16.to_vec() } else { ROWS_PRIOR.to_vec() };
            let g = auto_loop_prior(&mut fake, first, &prompt, max_new, &[STOP], AutoK::TUNED, DraftSource::parse(s).unwrap(), prior).unwrap();
            (g, fake)
        };
        for name in ["edit", "fresh", "rewrite", "chatter"] {
            for max_new in [1, 9, 17, 301, 1000] {
                let (prompt, m) = case(name);
                let want = plain_ref(m.as_ref(), &prompt, max_new);
                for s in SOURCES {
                    let (g, fake) = run16(name, s, max_new, 16);
                    assert_eq!(g.tokens, want, "{name} {max_new} {s}");
                    assert!(fake.commits.iter().all(|&(r, _)| r <= 16));
                    // The head drafts at most kmax a pass, whatever the target holds.
                    if DraftSource::parse(s).unwrap().copy.is_none() {
                        assert!(fake.commits.iter().all(|&(r, _)| r <= AutoK::TUNED.kmax + 1), "{name} {s}");
                    }
                }
            }
        }
        let (g16, f16) = run16("edit", "copy-follow", 1000, 16);
        let (g8, f8) = run16("edit", "copy-follow", 1000, 8);
        assert_eq!(g16.tokens, g8.tokens);
        let wide = f16.commits.iter().filter(|c| c.0 > 8).count();
        assert!(wide * 4 > f16.commits.len(), "{wide} wide passes of {}", f16.commits.len());
        assert!(f16.commits.len() < f8.commits.len(), "{} passes on 16 rows, {} on 8", f16.commits.len(), f8.commits.len());
        assert!(f16.clock < f8.clock, "{} s on 16 rows, {} on 8", f16.clock, f8.clock);
        assert_eq!(g16.hist.len(), 16);
        for (name, src) in [("edit", "copy-gate+head"), ("rewrite", "copy-gate+head"), ("rewrite", "copy-follow"), ("chatter", "copy-gate+head"), ("fresh", "copy-gate+head")] {
            let (a, fa) = run16(name, src, 1000, 16);
            let (b, fb) = run16(name, src, 1000, 8);
            // On this fake no case is slower on 16 rows: rewrite and fresh copy in fewer passes, edit (the gate
            // seldom opens on it) and chatter run the 8-row passes.
            assert_eq!(a.tokens, b.tokens, "{name} {src}");
            assert!(fa.clock <= fb.clock && fa.commits.len() <= fb.commits.len(), "{name} {src}: {} s on 16 rows, {} on 8", fa.clock, fb.clock);
        }
        let (_, c16) = run16("chatter", "copy-gate+head", 600, 16);
        let wide = c16.commits.iter().filter(|c| c.0 > 8).count();
        assert!(wide * 10 < c16.commits.len().max(1), "{wide} wide passes of {} on chatter", c16.commits.len());
    }

    /// A pass of eight rows or fewer is decided under `--rows-max 16` as under `--rows-max 8`: the passes, their rows
    /// and their commits are the same on a target of 16 rows and on one of 8, on every case and source, up to and
    /// including the first copy that proposes its full width of 7 drafts and keeps them all (the only event that
    /// widens a copy, `CopyWidth::after`); with the head alone, or with no such copy, over the whole answer. The prior
    /// of 1 to 8 rows is the same values (`ROWS_PRIOR_16[..9] == ROWS_PRIOR`).
    #[test]
    fn a_sixteen_row_target_decides_eight_row_passes_as_an_eight_row_one() {
        assert_eq!(ROWS_PRIOR_16[..=ROWS_MAX], ROWS_PRIOR[..]);
        let run_at = |name: &str, s: &str, max_new: usize, rows: usize| {
            let (prompt, m) = case(name);
            let (mut fake, first) = Fake::new(m, &prompt);
            fake.max_rows = rows;
            let prior = if rows == 16 { ROWS_PRIOR_16.to_vec() } else { ROWS_PRIOR.to_vec() };
            let g = auto_loop_prior(&mut fake, first, &prompt, max_new, &[STOP], AutoK::TUNED, DraftSource::parse(s).unwrap(), prior).unwrap();
            (g, fake)
        };
        let mut compared = 0;
        for name in ["edit", "fresh", "rewrite", "chatter"] {
            for max_new in [1, 9, 17, 301, 1000] {
                for s in SOURCES {
                    let (g8, f8) = run_at(name, s, max_new, 8);
                    let (g16, f16) = run_at(name, s, max_new, 16);
                    assert_eq!(g16.tokens, g8.tokens, "{name} {max_new} {s}");
                    let full = f8.commits.iter().position(|&(r, c)| r == ROWS_MAX && c == ROWS_MAX);
                    let upto = match full {
                        Some(i) if DraftSource::parse(s).unwrap().copy.is_some() => i + 1,
                        _ => f8.commits.len(),
                    };
                    assert!(f16.commits.len() >= upto, "{name} {max_new} {s}");
                    assert_eq!(f16.commits[..upto], f8.commits[..upto], "{name} {max_new} {s}: the passes differ on 16 rows");
                    assert!(f16.commits[..upto].iter().all(|&(r, _)| r <= ROWS_MAX), "{name} {max_new} {s}");
                    compared += usize::from(full.is_some());
                }
            }
        }
        // Some runs reach a full copy, so the prefix up to it is read where the width would first move.
        assert!(compared > 0, "no run reaches a full copy");
    }

    #[test]
    fn copy_follow_copies_a_file_in_full_passes() {
        let (g, _, _) = run("edit", "copy-follow", 1000);
        assert_eq!(g.tokens.len(), 300);
        // Most passes copy, and many verify and keep ROWS_MAX - 1 drafts.
        assert!(g.copy_passes * 2 > g.passes, "{} copied passes of {}", g.copy_passes, g.passes);
        assert!(g.hist[ROWS_MAX - 1] > 10, "{:?}", g.hist);
        assert!(g.passes * 3 < g.tokens.len(), "{} passes for {} tokens", g.passes, g.tokens.len());
        // Without follow the copy also lands, the rename breaks it at every 7.
        let (c, _, _) = run("edit", "copy", 1000);
        assert_eq!(c.tokens, g.tokens);
        assert!(c.copy_passes > 0);
        // copy+head drafts with the head where no copy is verified.
        let (h, _, _) = run("fresh", "copy+head", 300);
        assert!(h.drafted > h.copy_drafted && h.draft_s > 0.0);
        let (n, _, _) = run("fresh", "copy", 300);
        assert_eq!(n.draft_s, 0.0);
        assert_eq!(n.drafted, n.copy_drafted);
    }

    /// Runs `s` and the head alone on `name`: (gated, head).
    fn against_head(name: &str, s: &str, max_new: usize) -> ((GenOut, Fake), (GenOut, Fake)) {
        let (g, a, _) = run(name, s, max_new);
        let (h, b, _) = run(name, "head", max_new);
        ((g, a), (h, b))
    }

    #[test]
    fn a_closed_gate_is_the_head_alone() {
        // On text that never follows a source for 64 tokens the matcher proposes copies at most passes, and the
        // gated arm is the head's pass for pass: tokens, passes, timings, taps and commits.
        let (prompt, _) = case("chatter");
        let mut text = prompt.clone();
        let (g0, _, _) = run("chatter", "head", 400);
        text.extend_from_slice(&g0.tokens);
        let proposed = (prompt.len() + 1..text.len()).filter(|&l| copy::propose(&text[..l], 7, CopyConfig::default()).is_some()).count();
        assert!(proposed > 100, "{proposed} proposals");
        let longest = (prompt.len() + 1..text.len())
            .filter_map(|l| copy::propose(&text[..l], 7, CopyConfig::default()).map(|c| copy::run_before(&text[..l], c.from, 64)))
            .max()
            .unwrap();
        assert!(longest < CopyGate::DEFAULT.open_at, "a run of {longest}");
        for max_new in [1, 2, 64, 400] {
            let ((g, a), (h, b)) = against_head("chatter", "copy-gate+head", max_new);
            let tag = format!("max_new {max_new}");
            assert_eq!((g.gate_opens, g.copy_passes, g.copy_drafted), (0, 0, 0), "{tag}");
            assert_eq!(g.tokens, h.tokens, "{tag}");
            assert_eq!(g.pass_log, h.pass_log, "{tag}");
            assert_eq!((g.passes, g.drafted, g.accepted, g.draft_s, g.decode_s), (h.passes, h.drafted, h.accepted, h.draft_s, h.decode_s), "{tag}");
            assert_eq!(g.chosen[..=AutoK::TUNED.kmax], h.chosen[..], "{tag}");
            assert_eq!((a.hist, a.taps, a.commits), (b.hist, b.taps, b.commits), "{tag}");
        }
        // Ungated, the same text pays copied passes.
        let (u, _, _) = run("chatter", "copy-follow+head", 400);
        assert!(u.copy_passes > 0);
    }

    #[test]
    fn the_gate_opens_on_a_rewrite_and_copies_it() {
        let ((g, _), (h, _)) = against_head("rewrite", "copy-gate+head", 1000);
        assert_eq!(g.tokens, h.tokens);
        assert_eq!(g.tokens.len(), 580);
        // Opened once the file had been followed for 64 tokens, then the copy carries the file.
        assert!(g.gate_opens >= 1, "{} openings", g.gate_opens);
        assert!(g.copy_passes * 2 > g.passes, "{} copied passes of {}", g.copy_passes, g.passes);
        assert!(g.decode_s < h.decode_s * 0.9, "{} against the head's {}", g.decode_s, h.decode_s);
        // Before the gate opens, the passes are the head's: the preamble and the file's first 64 tokens at least.
        let same = g.pass_log.iter().zip(&h.pass_log).take_while(|(x, y)| x == y).count();
        let covered: usize = h.pass_log[..same].iter().map(|p| p.1 + 1).sum();
        assert!(covered >= 80 + CopyGate::DEFAULT.open_at - ROWS_MAX, "{covered} tokens alike");
    }

    #[test]
    fn copy_count_reads_the_cost_model() {
        let mut c = Costs::new();
        c.plain.add(1.0);
        // Priors 1.2, 1.5, 1.8 .. 3.3: at q = 1/2 no pass beats a plain step (2 rows: 1.5 tokens for 1.5 steps,
        // a tie, and the plain step wins it); at the prior's 3/4, 4 rows; at q = 0.95, 8 rows.
        assert_eq!(copy_count(&c, 0.5, 7), 0);
        assert_eq!(copy_count(&c, 0.75, 7), 3);
        assert_eq!(copy_count(&c, 0.95, 7), 7);
        assert_eq!(copy_count(&c, 0.95, 3), 3);
        assert_eq!(copy_count(&c, 0.95, 0), 0);
        // A copy that is never kept is a plain step.
        assert_eq!(copy_count(&c, 0.0, 7), 0);
        // Measured costs replace the priors: an 8-row pass at 10 steps is not worth it.
        c.add_rows(8, 10.0);
        assert!(copy_count(&c, 0.95, 7) < 7);
    }

    #[test]
    fn sources_parse_and_name() {
        for s in SOURCES {
            assert_eq!(DraftSource::parse(s).unwrap().name(), s);
        }
        assert_eq!(DraftSource::parse("head"), Some(DraftSource::HEAD));
        assert_eq!(DraftSource::parse("copy-follow").unwrap().copy, Some(CopyConfig { n_min: 2, n_max: 4, follow: true }));
        assert_eq!(DraftSource::parse("copy-gate+head").unwrap().gate, Some(CopyGate::DEFAULT));
        assert_eq!(DraftSource::parse("copy-gate").unwrap().copy, Some(CopyConfig { n_min: 2, n_max: 4, follow: true }));
        assert_eq!(DraftSource::parse("copy-follow+head").unwrap().gate, None);
        let other = DraftSource { gate: Some(CopyGate { open_at: 8, close_after: 1 }), ..DraftSource::parse("copy-gate").unwrap() };
        assert_eq!(other.name(), "gated");
        for bad in ["", "Head", "copy+follow", "head+copy", "copy-follow+", "gate", "copy-gate+", "gated"] {
            assert_eq!(DraftSource::parse(bad), None, "{bad}");
        }
        let (prompt, m) = case("fresh");
        let (mut fake, first) = Fake::new(m, &prompt);
        assert!(auto_loop(&mut fake, first, &prompt, 5, &[STOP], AutoK::TUNED, DraftSource { copy: None, head: false, gate: None }).is_err());
    }

    /// `greedy_auto` as it stood at cfbf509d (`spec_cuda.rs`), transcribed onto [`AutoTarget`] line for line: the
    /// head's decisions are this one's.
    fn auto_cfbf509d<T: AutoTarget>(t: &mut T, first: u32, max_new: usize, stop: &[u32], auto: AutoK) -> Result<GenOut> {
        let kmax = auto.kmax;
        let auto = auto.calibration().expect("the CUDA rule");
        let mut anchor = first;
        let mut out = GenOut { hist: vec![0; kmax + 1], chosen: vec![0; kmax + 1], ..Default::default() };
        let t1 = t.now();
        let mut costs = Costs::new();
        let (mut kept_sum, mut pred_sum) = (auto.prior, auto.prior);
        let (mut plain_left, mut misses) = (0usize, 0usize);
        'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
            out.tokens.push(anchor);
            if out.tokens.len() == max_new {
                break;
            }
            if plain_left > 0 || costs.plain.n == 0 {
                let tp = t.now();
                anchor = t.plain(anchor, true)?;
                costs.plain.add(t.now() - tp);
                out.pass_log.push((1, 0, t.now() - tp, 0.0));
                plain_left = plain_left.saturating_sub(1);
                out.passes += 1;
                out.chosen[0] += 1;
                continue;
            }
            let td = t.now();
            let c = kept_sum / pred_sum;
            t.head_begin(anchor)?;
            let mut drafts: Vec<(u32, f32)> = vec![];
            let (mut p_run, mut expect) = (1.0f64, 1.0f64);
            let (mut best_k, mut best_rate) = if auto.kmin == 0 { (0usize, 1.0 / costs.plain.v) } else { (0usize, f64::NEG_INFINITY) };
            let per_draft = if costs.draft.n > 0 { costs.draft.v } else { 0.0 };
            while drafts.len() < kmax {
                let (tok, p) = t.head_next()?;
                let q = (c * p as f64).min(1.0);
                p_run *= q;
                expect += p_run;
                drafts.push((tok, p));
                let i = drafts.len();
                let cost = costs.rows(i + 1) + if auto.count_draft { per_draft * i as f64 } else { 0.0 };
                let rate = expect / cost;
                if i >= auto.kmin && rate > best_rate {
                    (best_k, best_rate) = (i, rate);
                }
                if q < auto.stop_p as f64 && i >= auto.kmin {
                    break;
                }
            }
            if best_k == 0 && auto.kmin > 0 {
                best_k = drafts.len();
            }
            let draft_s = t.now() - td;
            out.draft_s += draft_s;
            costs.draft.add(draft_s / drafts.len().max(1) as f64);
            out.chosen[best_k] += 1;
            if best_k == 0 {
                let tp = t.now();
                anchor = t.plain(anchor, true)?;
                let s = t.now() - tp;
                costs.plain.add(s);
                out.pass_log.push((1, 0, s, draft_s));
                out.passes += 1;
                misses += 1;
                if misses >= 2 && auto.plain_run > 0 {
                    (plain_left, misses) = (auto.plain_run, 0);
                }
                continue;
            }
            let tr = t.now();
            let mut rows = Vec::with_capacity(best_k + 1);
            rows.push(anchor);
            rows.extend(drafts[..best_k].iter().map(|d| d.0));
            let r1 = rows[1..].to_vec();
            // One change since cfbf509d: the commit cut at a stop or at max_new (rows_to_commit, audit S5).
            let room = max_new - out.tokens.len();
            let (picks, a) = t.rows(&rows, true, &|p: &[u32]| {
                let a = r1.iter().zip(p).take_while(|(d, p)| d == p).count();
                (a, rows_to_commit(&r1, a, stop, room))
            })?;
            out.passes += 1;
            out.drafted += best_k;
            out.accepted += a;
            out.hist[a] += 1;
            for (j, d) in drafts[..best_k].iter().enumerate().take(a + 1) {
                pred_sum += d.1 as f64;
                kept_sum += (j < a) as u32 as f64;
            }
            costs.add_rows(best_k + 1, t.now() - tr);
            out.pass_log.push((best_k + 1, a, t.now() - tr, draft_s));
            let rate = (a + 1) as f64 / (draft_s + (t.now() - tr));
            if rate < 1.0 / costs.plain.v {
                misses += 1;
                if misses >= 2 && auto.plain_run > 0 {
                    (plain_left, misses) = (auto.plain_run, 0);
                }
            } else {
                misses = 0;
            }
            for &d in &rows[1..=a] {
                if stop.contains(&d) || out.tokens.len() == max_new {
                    break 'gen;
                }
                out.tokens.push(d);
            }
            anchor = picks[a];
        }
        out.decode_s = t.now() - t1;
        Ok(out)
    }

    #[test]
    fn the_head_source_decides_as_before_copies() {
        let rules = [AutoK::TUNED, AutoK::WIDE_ROWS_JOB, kmin2()];
        for name in ["edit", "fresh"] {
            for auto in rules {
                for max_new in [1, 5, 64, 400] {
                    let (prompt, m) = case(name);
                    let (mut a, first) = Fake::new(m, &prompt);
                    let new = auto_loop(&mut a, first, &prompt, max_new, &[STOP], auto, DraftSource::HEAD).unwrap();
                    let (_, m) = case(name);
                    let (mut b, first) = Fake::new(m, &prompt);
                    let old = auto_cfbf509d(&mut b, first, max_new, &[STOP], auto).unwrap();
                    let tag = format!("{name} {auto:?} {max_new}");
                    assert_eq!(new.tokens, old.tokens, "{tag}");
                    assert_eq!(new.pass_log, old.pass_log, "{tag}");
                    assert_eq!((&new.chosen, &new.hist), (&old.chosen, &old.hist), "{tag}");
                    assert_eq!((new.passes, new.drafted, new.accepted), (old.passes, old.drafted, old.accepted), "{tag}");
                    assert_eq!((new.draft_s, new.decode_s), (old.draft_s, old.decode_s), "{tag}");
                    assert_eq!((a.hist, a.taps, a.commits), (b.hist, b.taps, b.commits), "{tag}");
                }
            }
        }
    }

    /// The CUDA rule's decisions before the two backends' rules became one type (recorded from this loop as it stood
    /// on `6b933876`, with the commits; recorded again without them at the merge, before the commit was cut at a stop
    /// token): per model and source, a digest of every pass (rows, drafts kept, fake seconds), the counts and the
    /// tokens, over three rules and four lengths. The same digests after: the CUDA rule decides exactly as before.
    /// The rows committed and the drafter's taps are left out: a pass that meets a stop or the end commits fewer
    /// since the cut ([`rows_to_commit`]), which `the_cache_after_a_stop_is_plain_decodings` checks.
    const CUDA_RULE_RECORD: [(&str, &str, u64); 28] = [
        ("edit", "head", 0xbed283d20f858cef),
        ("edit", "copy", 0x4efae7087513618a),
        ("edit", "copy+head", 0x4287893d59b8be6f),
        ("edit", "copy-follow", 0x9ef3fe63f1d2565c),
        ("edit", "copy-follow+head", 0xcf499d697035c8db),
        ("edit", "copy-gate", 0xc7b57a5e4920f75b),
        ("edit", "copy-gate+head", 0x770132eb271c4bc2),
        ("fresh", "head", 0xe908fc14eb1ec990),
        ("fresh", "copy", 0xf12c1a0c093125b2),
        ("fresh", "copy+head", 0x74f1684a7e610981),
        ("fresh", "copy-follow", 0xf12c1a0c093125b2),
        ("fresh", "copy-follow+head", 0x74f1684a7e610981),
        ("fresh", "copy-gate", 0xbbaff7e350bf34b6),
        ("fresh", "copy-gate+head", 0xda2c1e3187bf9fbf),
        ("rewrite", "head", 0x2e5f80b43636d3df),
        ("rewrite", "copy", 0x6bd5e4775cf02d86),
        ("rewrite", "copy+head", 0xa254b6523434e6b4),
        ("rewrite", "copy-follow", 0x6bd5e4775cf02d86),
        ("rewrite", "copy-follow+head", 0xa254b6523434e6b4),
        ("rewrite", "copy-gate", 0x05b1a2644c12b152),
        ("rewrite", "copy-gate+head", 0x867ad95ad2f592e5),
        ("chatter", "head", 0xac850ce97997bf9c),
        ("chatter", "copy", 0xb09a759bdbc37c26),
        ("chatter", "copy+head", 0x77d89be7f2892353),
        ("chatter", "copy-follow", 0xb09a759bdbc37c26),
        ("chatter", "copy-follow+head", 0x77d89be7f2892353),
        ("chatter", "copy-gate", 0xdc323c1d73b3c3d6),
        ("chatter", "copy-gate+head", 0xb9b8e576220297da),
    ];

    fn cuda_rule_digest(name: &str, s: &str) -> u64 {
        let rules = [AutoK::TUNED, AutoK::WIDE_ROWS_JOB, kmin2()];
        let mut h: u64 = 0xcbf29ce484222325;
        for auto in rules {
            for max_new in [1usize, 7, 64, 400] {
                let (prompt, m) = case(name);
                let (mut fake, first) = Fake::new(m, &prompt);
                let g = auto_loop(&mut fake, first, &prompt, max_new, &[STOP], auto, DraftSource::parse(s).unwrap()).unwrap();
                let mut f = |x: u64| {
                    h ^= x;
                    h = h.wrapping_mul(0x100000001b3);
                };
                for p in &g.pass_log {
                    f(p.0 as u64);
                    f(p.1 as u64);
                    f(p.2.to_bits());
                    f(p.3.to_bits());
                }
                for &c in g.chosen.iter().chain(&g.hist) {
                    f(c as u64);
                }
                for &t in &g.tokens {
                    f(t as u64);
                }
                for x in [g.copy_passes, g.copy_drafted, g.copy_accepted, g.gate_opens] {
                    f(x as u64);
                }
                for c in &fake.commits {
                    f(c.0 as u64);
                }
            }
        }
        h
    }

    #[test]
    fn the_cuda_rule_decides_as_recorded() {
        for (name, s, want) in CUDA_RULE_RECORD {
            assert_eq!(cuda_rule_digest(name, s), want, "{name} {s}");
        }
    }

    /// The plain and fixed-k greedy loops' outputs, as a digest per case (the copy source in the fixed-k loop, k 1
    /// to 4, four lengths): tokens, pass log, counts, the rows committed and the taps. Recorded on `e8c7e2a4`, before
    /// the greedy and sampled loops became one skeleton (`docs/mesures/inkling-refactor2-2026-12-13.txt`).
    const FIXED_RECORD: [(&str, u64); 4] =
        [("edit", 0x2687419d95837f59), ("fresh", 0x5f6fc67e726f5fc4), ("rewrite", 0x246f73d4cd465a15), ("chatter", 0x1a73734a8df50804)];

    fn fixed_digest(name: &str) -> u64 {
        use crate::decode::copy::CopySource;
        let mut h: u64 = 0xcbf29ce484222325;
        let mut f = |x: u64| {
            h ^= x;
            h = h.wrapping_mul(0x100000001b3);
        };
        for policy in [crate::decode::Policy::Plain, crate::decode::Policy::Fixed(1), crate::decode::Policy::Fixed(2), crate::decode::Policy::Fixed(4)] {
            for max_new in [1usize, 7, 64, 400] {
                let (prompt, m) = case(name);
                let (mut fake, first) = Fake::new(m, &prompt);
                let mut j = Joined { inner: &mut fake, stop: vec![STOP], prior: ROWS_PRIOR.to_vec() };
                let g = crate::decode::decode_from(&mut j, &mut CopySource::new(CopyConfig::default(), 2), first, &prompt, max_new, policy).unwrap();
                for p in &g.pass_log {
                    f(p.0 as u64);
                    f(p.1 as u64);
                    f(p.2.to_bits());
                    f(p.3.to_bits());
                }
                for &c in g.chosen.iter().chain(&g.hist) {
                    f(c as u64);
                }
                for &t in &g.tokens {
                    f(t as u64);
                }
                for x in [g.passes, g.drafted, g.accepted, usize::from(g.stopped), fake.taps] {
                    f(x as u64);
                }
                f(g.decode_s.to_bits());
                for c in &fake.commits {
                    f(c.0 as u64);
                    f(c.1 as u64);
                }
            }
        }
        h
    }

    #[test]
    fn the_fixed_loops_decide_as_recorded() {
        let got: Vec<(&str, u64)> = FIXED_RECORD.iter().map(|(c, _)| (*c, fixed_digest(c))).collect();
        for (c, d) in &got {
            eprintln!("        (\"{c}\", {d:#018x}),");
        }
        for ((c, want), (_, d)) in FIXED_RECORD.iter().zip(&got) {
            assert_eq!(*d, *want, "{c}: the fixed-k loop moved");
        }
    }

    #[test]
    fn auto_k_parses_and_refuses() {
        assert_eq!(AutoK::default(), AutoK::TUNED);
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0").unwrap(), AutoK::TUNED);
        assert_eq!(AutoK::parse("6,0.25,8,0,2,0").unwrap(), AutoK::WIDE_ROWS_JOB);
        assert_eq!(AutoK::parse("5,0.8,0").unwrap(), AutoK::TUNED);
        assert!(AutoK::parse("5,0.8,0,0,8,1").unwrap().calibration().unwrap().count_draft);
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0,0").unwrap(), AutoK::TUNED);
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0,12").unwrap().calibration().unwrap().ledger, 12);
        for bad in ["5,0.8,0,0,8,true", "5,0.8,0,0,8,2", "5,0.8,0,0,8,", "5,0.8", "5,0.8,0,0", "x,0.8,0", "5,0.8,0,0,8,0,x", "5,0.8,0,0,8,0,1,2"] {
            assert!(AutoK::parse(bad).is_err(), "{bad} accepted");
        }
        assert_eq!(AutoK::METAL, AutoK { kmax: 7, rule: AutoRule::Buckets { tau: 0.3 } });
        assert_eq!(AutoK::METAL.calibration(), None);
    }

    /// `ops/inkling/spec_sim.py`'s `Auto` defaults to the same rule as [`AutoK::TUNED`].
    #[test]
    fn tuned_rule_is_the_one_default() {
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../ops/inkling/spec_sim.py")).expect("ops/inkling/spec_sim.py");
        let line = src.lines().find(|l| l.trim_start().starts_with("def __init__(self, kmax=")).expect("Auto.__init__ in spec_sim.py");
        let c = AutoK::TUNED.calibration().unwrap();
        let want = format!(
            "def __init__(self, kmax={}, stop_p={}, plain_run={}, misses=2, kmin={}, prior={:.1}, count_draft={}",
            AutoK::TUNED.kmax,
            c.stop_p,
            c.plain_run,
            c.kmin,
            c.prior,
            if c.count_draft { "True" } else { "False" }
        );
        assert!(line.trim_start().starts_with(&want), "spec_sim.py: {line:?}, want {want:?}");
    }

    /// What the Mac's rule meets in the tests: the target's picks are `next(history)`; the drafter's chain from a
    /// history follows the target three times in four, with probabilities spread over the tenths (high when right,
    /// low when wrong); the margins are a function of the position. The clock moves by fixed costs, the drafter's
    /// appends included; a rows pass of T rows costs `1 + 0.1 (T - 1)` plain steps, cheap enough that the rule's
    /// measured costs make copies pay once a drafted pass has timed a row count.
    struct Script {
        next: Model,
        clock: f64,
        /// Every append to the drafter, in positions, in order.
        appends: Vec<usize>,
    }

    impl Script {
        fn chain(&mut self, hist: &[u32], anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Vec<(u32, f32)> {
            let mut c = hist.to_vec();
            c.push(anchor);
            let mut out = vec![];
            self.clock += 0.02;
            for i in 0..k {
                let right = (self.next)(&c);
                let x = (c.len() * 31 + i * 17) % 40;
                let wrong = x % 4 == 3;
                let (tok, p) = if wrong { (right + 1, 0.05 + 0.015 * x as f32) } else { (right, 0.4 + 0.015 * x as f32) };
                self.clock += 0.05;
                if !go(p) {
                    break;
                }
                out.push((tok, p));
                c.push(tok);
            }
            out
        }
        fn rows_s(t: usize) -> f64 {
            1.0 + 0.1 * (t - 1) as f64
        }
        fn margin(len: usize) -> f32 {
            ((len * 7) % 13) as f32 * 0.25
        }
        fn append(&mut self, n: usize) {
            if n > 0 {
                self.appends.push(n);
                self.clock += 0.01 * n as f64;
            }
        }
    }

    /// The Mac's rule on [`AutoTarget`], with the drafter's appends through [`TapQueue`] as `spec::MetalTarget` does.
    struct Bucketed {
        sc: Script,
        hist: Vec<u32>,
        taps: TapQueue<usize>,
        margins: Vec<f32>,
    }

    impl AutoTarget for Bucketed {
        fn plain(&mut self, id: u32, tapped: bool) -> Result<u32> {
            self.hist.push(id);
            self.sc.clock += PLAIN_S;
            self.taps.plain(tapped.then_some(1));
            self.margins = vec![Script::margin(self.hist.len())];
            Ok((self.sc.next)(&self.hist))
        }
        fn rows(&mut self, rows: &[u32], tapped: bool, gate: &dyn Fn(&[u32]) -> (usize, usize)) -> Result<(Vec<u32>, usize)> {
            let mut h = self.hist.clone();
            let mut picks = vec![];
            self.margins.clear();
            for &r in rows {
                h.push(r);
                picks.push((self.sc.next)(&h));
                self.margins.push(Script::margin(h.len()));
            }
            let (a, c) = gate(&picks);
            self.hist.extend_from_slice(&rows[..c]);
            self.sc.clock += Script::rows_s(rows.len());
            if let Some(n) = self.taps.rows(tapped.then_some(c)) {
                self.sc.append(n);
            }
            Ok((picks, a))
        }
        fn head_begin(&mut self, _anchor: u32) -> Result<()> {
            unreachable!("the bucket rule asks for chains")
        }
        fn head_next(&mut self) -> Result<(u32, f32)> {
            unreachable!("the bucket rule asks for chains")
        }
        fn head_prepare(&mut self) -> Result<()> {
            let held: usize = self.taps.chain().into_iter().sum();
            self.sc.append(held);
            Ok(())
        }
        fn head_chain(&mut self, anchor: u32, k: usize, go: &mut dyn FnMut(f32) -> bool) -> Result<Vec<(u32, f32)>> {
            let hist = self.hist.clone();
            Ok(self.sc.chain(&hist, anchor, k, go))
        }
        fn margin(&self, row: usize) -> Option<f32> {
            self.margins.get(row).copied()
        }
        fn now(&self) -> f64 {
            self.sc.clock
        }
    }

    /// The Mac's `auto_inner` as it stood at `9e464d15` (`inkling/spec.rs`), transcribed line for line with its
    /// model and drafter calls on the [`Script`]: `forward` one row, `forward_rows_exact` then `commit_rows`, the
    /// pending taps and the drafter's `append` and `draft_until`. Its state is the rule's [`BucketState`], moved
    /// unchanged.
    fn auto_9e464d15(sc: &mut Script, prompt: &[u32], max_new: usize, stop: &[u32], kmax: usize, tau: f32, src: DraftSource) -> GenOut {
        let head_on = src.head;
        let copy_on = src.copy.is_some();
        let mut hist = prompt.to_vec();
        let (mut anchor, mut margin) = ((sc.next)(&hist), Script::margin(hist.len()));
        let mut out = GenOut { hist: vec![0; kmax + 1], ..Default::default() };
        let t1 = sc.clock;
        let mut st = BucketState::new(kmax);
        let (mut idle_left, mut empty) = (2usize, 0usize);
        let mut pending: Vec<usize> = vec![];
        let mut text: Vec<u32> = if copy_on { prompt.to_vec() } else { vec![] };
        let mut source: Option<(usize, usize)> = None;
        'gen: while out.tokens.len() < max_new && !stop.contains(&anchor) {
            out.tokens.push(anchor);
            out.margins.push(margin);
            if copy_on {
                text.push(anchor);
            }
            if out.tokens.len() == max_new {
                break;
            }
            let mut drafts: Vec<(u32, f32)> = vec![];
            let mut copied = false;
            if copy_on {
                let room = kmax.min(max_new - out.tokens.len());
                let prefer = source.map(|(from, then)| from + text.len() - then);
                if let Some(c) = copy::propose_from(&text, room, src.copy.unwrap(), prefer) {
                    source = Some((c.from, text.len()));
                    let rates = vec![st.copy_rate(); c.tokens.len()];
                    let n = st.choose_rates(&rates);
                    drafts = c.tokens[..n].iter().map(|&t| (t, f32::NAN)).collect();
                    copied = n > 0;
                }
            }
            if !copied && idle_left == 0 && head_on {
                if !pending.is_empty() {
                    let n = pending.iter().sum();
                    sc.append(n);
                    pending.clear();
                }
                let td = sc.clock;
                let mut keep = 1.0f64;
                let mut go = |p: f32| {
                    keep *= st.rate(p);
                    keep >= f64::from(tau)
                };
                drafts = sc.chain(&hist, anchor, kmax, &mut go);
                let ds = sc.clock - td;
                out.draft_s += ds;
                BucketState::ema(&mut st.draft_s, ds);
                let probs: Vec<f32> = drafts.iter().map(|d| d.1).collect();
                drafts.truncate(st.choose(&probs));
            }
            let tp = sc.clock;
            if drafts.is_empty() {
                hist.push(anchor);
                sc.clock += PLAIN_S;
                out.passes += 1;
                out.hist[0] += 1;
                if head_on {
                    pending.push(1);
                }
                (anchor, margin) = ((sc.next)(&hist), Script::margin(hist.len()));
                BucketState::ema(&mut st.cost[0], sc.clock - tp);
                if idle_left > 0 {
                    idle_left -= 1;
                } else {
                    empty += 1;
                    if empty >= 2 {
                        idle_left = 8;
                        empty = 0;
                    }
                }
                continue;
            }
            let mut rows = Vec::with_capacity(drafts.len() + 1);
            rows.push(anchor);
            rows.extend(drafts.iter().map(|d| d.0));
            let mut h = hist.clone();
            let mut pm = vec![];
            for &r in &rows {
                h.push(r);
                pm.push(((sc.next)(&h), Script::margin(h.len())));
            }
            sc.clock += Script::rows_s(rows.len());
            out.passes += 1;
            let a = drafts.iter().zip(pm.iter().map(|p| p.0)).take_while(|(d, p)| d.0 == *p).count();
            out.drafted += drafts.len();
            out.accepted += a;
            out.hist[a] += 1;
            // One change since 9e464d15: the commit cut at a stop or at max_new (rows_to_commit, audit S5).
            let c = rows_to_commit(&rows[1..], a, stop, max_new - out.tokens.len());
            hist.extend_from_slice(&rows[..c]);
            if head_on {
                if copied {
                    pending.push(c);
                } else {
                    sc.append(c);
                }
            }
            BucketState::ema(&mut st.cost[drafts.len()], sc.clock - tp);
            if copied {
                out.copy_passes += 1;
                out.copy_drafted += drafts.len();
                out.copy_accepted += a;
                st.copy_acc.0 += a as f64;
                st.copy_acc.1 += (a + 1).min(drafts.len()) as f64;
            } else {
                for (i, d) in drafts.iter().enumerate().take((a + 1).min(drafts.len())) {
                    st.see(d.1, i < a);
                }
                empty = if a == 0 { empty + 1 } else { 0 };
                if empty >= 2 {
                    idle_left = 8;
                    empty = 0;
                }
            }
            for (i, d) in drafts[..a].iter().enumerate() {
                if stop.contains(&d.0) || out.tokens.len() == max_new {
                    break 'gen;
                }
                out.tokens.push(d.0);
                out.margins.push(pm[i].1);
                if copy_on {
                    text.push(d.0);
                }
            }
            (anchor, margin) = pm[a];
        }
        out.decode_s = sc.clock - t1;
        out
    }

    /// The Mac's rule, now [`bucket_loop`] behind [`AutoTarget`], decides as its loop of `9e464d15` did: on every
    /// model, source, tau and length, the same tokens, margins, passes, drafts kept (`hist`), copy counts, drafter
    /// seconds, and the same appends to the drafter in the same order.
    #[test]
    fn the_metal_rule_decides_as_its_loop_did() {
        let mac_sources = ["head", "copy", "copy+head", "copy-follow", "copy-follow+head"];
        let mut seen_hist = std::collections::BTreeSet::new();
        for name in ["edit", "fresh", "rewrite", "chatter"] {
            for s in mac_sources {
                for tau in [0.3f32, 0.5, 0.05] {
                    for max_new in [1usize, 2, 9, 64, 400] {
                        let src = DraftSource::parse(s).unwrap();
                        let (prompt, m) = case(name);
                        let mut old_sc = Script { next: m, clock: 0.0, appends: vec![] };
                        let old = auto_9e464d15(&mut old_sc, &prompt, max_new, &[STOP], 7, tau, src);
                        let (_, m) = case(name);
                        let first = m(&prompt);
                        let mut b = Bucketed {
                            sc: Script { next: m, clock: 0.0, appends: vec![] },
                            hist: prompt.clone(),
                            taps: TapQueue::default(),
                            margins: vec![Script::margin(prompt.len())],
                        };
                        let auto = AutoK { kmax: 7, rule: AutoRule::Buckets { tau } };
                        let new = auto_loop(&mut b, first, &prompt, max_new, &[STOP], auto, src).unwrap();
                        let tag = format!("{name} {s} tau {tau} max_new {max_new}");
                        assert_eq!(new.tokens, old.tokens, "{tag}");
                        assert_eq!(new.margins, old.margins, "{tag}");
                        assert_eq!((&new.hist, new.passes, new.drafted, new.accepted), (&old.hist, old.passes, old.drafted, old.accepted), "{tag}");
                        assert_eq!((new.copy_passes, new.copy_drafted, new.copy_accepted), (old.copy_passes, old.copy_drafted, old.copy_accepted), "{tag}");
                        assert_eq!((new.draft_s, new.decode_s), (old.draft_s, old.decode_s), "{tag}");
                        assert_eq!(b.sc.appends, old_sc.appends, "{tag}");
                        assert_eq!(new.pass_log.len(), new.passes, "{tag}");
                        seen_hist.insert((s, new.hist.iter().skip(1).any(|&n| n > 0), new.copy_passes > 0));
                    }
                }
            }
        }
        // The cases reach drafted passes that keep drafts and copied ones, so the comparison reads both paths.
        for want in [("head", true, false), ("copy+head", true, true), ("copy-follow+head", true, true)] {
            assert!(seen_hist.contains(&want), "{want:?} not reached: {seen_hist:?}");
        }
        // A gate is the CUDA rule's.
        let (prompt, m) = case("edit");
        let first = m(&prompt);
        let mut b = Bucketed { sc: Script { next: m, clock: 0.0, appends: vec![] }, hist: prompt.clone(), taps: TapQueue::default(), margins: vec![] };
        assert!(auto_loop(&mut b, first, &prompt, 9, &[STOP], AutoK::METAL, DraftSource::parse("copy-gate").unwrap()).is_err());
    }

    #[test]
    fn the_tap_queue_appends_as_the_mac_loop_did() {
        let mut q = TapQueue::default();
        q.plain(Some(1));
        q.plain(None);
        q.plain(Some(1));
        assert_eq!(q.rows(Some(3)), None, "a copied pass waits");
        assert_eq!(q.chain(), vec![1, 1, 3]);
        assert_eq!(q.rows(Some(4)), Some(4), "a drafted pass goes at once");
        assert_eq!(q.rows(Some(2)), None, "the next pass is not drafted");
        q.chain();
        q.plain(Some(1));
        assert_eq!(q.rows(Some(5)), None, "a plain step after a chain ends it");
        assert_eq!(q.chain(), vec![1, 5]);
        assert_eq!(q.chain(), Vec::<usize>::new());
    }

    /// CUDA's prior decides how many copied drafts a pass verifies before any rows pass is timed: at a plain step of
    /// 1 second and copy rates 0.40 to 0.99, the counts of [`copy_count`] over seven copied tokens. Each of the
    /// prior's entries 2 to 8 moved by 3 % changes at least one count; entries 0 and 1 are never read (a rows pass
    /// has at least two rows), so their mutants are equivalent.
    #[test]
    fn the_cuda_prior_sets_the_copy_counts() {
        let mut c = Costs::new();
        c.plain.add(1.0);
        let got: Vec<usize> = (40..100).map(|k| copy_count(&c, k as f64 / 100.0, 7)).collect();
        #[rustfmt::skip]
        let want = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
        ];
        assert_eq!(got, want);
    }

    /// The Mac's copy prior of one in two verifies no copy before a copy is kept: two rows at 1.5 one-row steps for
    /// an expected 1.5 tokens never beat a step. CUDA's three in four would verify one.
    #[test]
    fn the_mac_copy_prior_verifies_no_first_copy() {
        let mut st = BucketState::new(7);
        st.cost[0] = Some(1.0);
        assert_eq!(st.copy_rate(), 0.5);
        assert_eq!(st.choose_rates(&[st.copy_rate(); 7]), 0);
        st.copy_acc = COPY_PRIOR;
        assert!(st.choose_rates(&[st.copy_rate(); 7]) > 0);
    }

    /// [`run`] on a fake model with `sink` ([`super::super::decode_stream`]'s path), under `auto`.
    fn run_sink(name: &str, s: &str, max_new: usize, auto: AutoK, sink: &mut dyn FnMut(&[u32]) -> bool) -> GenOut {
        let (prompt, m) = case(name);
        let (mut fake, first) = Fake::new(m, &prompt);
        let mut j = Joined { inner: &mut fake, stop: vec![STOP], prior: ROWS_PRIOR.to_vec() };
        super::run(&mut j, &mut JoinedHead, first, &prompt, max_new, auto, DraftSource::parse(s).unwrap(), &mut Emit::new(sink)).unwrap()
    }

    /// The sink sees every emitted token once, in order, pass by pass: one call a pass at least (the server streams
    /// a run of tokens as soon as its pass is verified), and the generation it watched is the one without a sink.
    #[test]
    fn the_sink_sees_every_token_pass_by_pass() {
        for name in ["edit", "fresh", "rewrite", "chatter"] {
            for max_new in [1, 7, 30, 301] {
                for s in SOURCES {
                    for auto in [AutoK::TUNED, kmin2()] {
                        let mut seen: Vec<Vec<u32>> = vec![];
                        let g = run_sink(name, s, max_new, auto, &mut |t: &[u32]| {
                            seen.push(t.to_vec());
                            true
                        });
                        let all: Vec<u32> = seen.concat();
                        assert_eq!(all, g.tokens, "{name} {max_new} {s}");
                        assert!(seen.iter().all(|t| !t.is_empty()), "an empty slice handed to the sink");
                        assert!(seen.len() >= g.passes.max(1), "{name} {max_new} {s}: {} sink calls for {} passes", seen.len(), g.passes);
                        let (prompt, m) = case(name);
                        let (mut fake, first) = Fake::new(m, &prompt);
                        let plain = auto_loop(&mut fake, first, &prompt, max_new, &[STOP], auto, DraftSource::parse(s).unwrap()).unwrap();
                        assert_eq!((g.pass_log, g.cancelled, g.stopped), (plain.pass_log, false, plain.stopped), "{name} {max_new} {s}");
                    }
                }
            }
        }
    }

    /// A sink that refuses stops the generation after the slice it refused: the tokens so far are plain decoding's,
    /// at most one pass past the refusal, and the generation says it was cancelled, not stopped.
    #[test]
    fn a_sink_that_refuses_ends_the_generation() {
        for name in ["edit", "rewrite", "chatter"] {
            let (prompt, m) = case(name);
            let want = plain_ref(m.as_ref(), &prompt, 400);
            for s in SOURCES {
                for at in [1usize, 5, 40] {
                    let mut taken = 0;
                    let g = run_sink(name, s, 400, AutoK::TUNED, &mut |t: &[u32]| {
                        taken += t.len();
                        taken < at
                    });
                    assert!(g.cancelled && !g.stopped, "{name} {s} at {at}: cancelled {} stopped {}", g.cancelled, g.stopped);
                    assert_eq!(g.tokens[..], want[..g.tokens.len()], "{name} {s} at {at}");
                    assert!(g.tokens.len() >= at && g.tokens.len() < at + ROWS_MAX, "{name} {s} at {at}: {} tokens", g.tokens.len());
                    assert_eq!(taken, g.tokens.len(), "every emitted token went to the sink");
                }
            }
        }
    }

    /// Plain priced in steady state ([`Calibrated::steady_plain`]): the step after the prompt costs 1.5 plain steps;
    /// the head is right three times in four for 100 tokens, then one time in four, saying 0.1 when wrong. TUNED
    /// prices plain at that first step for the whole answer: once the rows passes are timed, a pass of one weak
    /// draft always looks cheaper than a plain step, and it never takes another. STEADY prices plain at the second
    /// step, takes a plain step where the first draft is weak, and decodes faster. The tokens are plain decoding's
    /// for both.
    #[test]
    fn steady_plain_takes_plain_steps_where_a_draft_is_weak() {
        let go = |auto: AutoK, slow_first: f64, s: &str| {
            let (prompt, m) = case("chatter");
            let want = plain_ref(m.as_ref(), &prompt, 300);
            let (mut fake, first) = Fake::new(m, &prompt);
            (fake.weak_from, fake.wrong_p, fake.slow_first) = (prompt.len() + 100, 0.1, slow_first);
            let g = auto_loop(&mut fake, first, &prompt, 300, &[STOP], auto, DraftSource::parse(s).unwrap()).unwrap();
            assert_eq!(g.tokens, want, "{s}");
            assert_eq!(fake.plains, g.chosen[0], "{s}: every plain step is a pass of no draft");
            g
        };
        for s in ["head", "copy-gate+head"] {
            let (tuned, steady) = (go(AutoK::TUNED, 0.5, s), go(AutoK::STEADY, 0.5, s));
            assert_eq!(tuned.chosen[0], 1, "{s}: TUNED took a plain step after the first");
            assert!(steady.chosen[0] > 20, "{s}: STEADY took {} plain steps", steady.chosen[0]);
            assert!(steady.decode_s < 0.95 * tuned.decode_s, "{s}: {:.1} s against {:.1}", steady.decode_s, tuned.decode_s);
            // The first two passes of STEADY are plain, the first not priced: the same choice with no slow step.
            let even = go(AutoK::STEADY, 0.0, s);
            assert_eq!(even.pass_log[..2].iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(), vec![(1, 0), (1, 0)], "{s}");
            assert_eq!((even.chosen, even.hist), (steady.chosen, steady.hist), "{s}: the slow first step moved a decision");
        }
    }

    /// The published rule is reachable and unchanged: TUNED's fields, its parse, and STEADY differing in
    /// `steady_plain` alone; an eighth field other than 0 or 1 is refused.
    #[test]
    fn steady_is_tuned_with_plain_priced_in_steady_state() {
        let (t, st) = (AutoK::TUNED.calibration().unwrap(), AutoK::STEADY.calibration().unwrap());
        assert!(!t.steady_plain && st.steady_plain);
        assert_eq!(AutoK::STEADY, AutoK::calibrated(AutoK::TUNED.kmax, Calibrated { steady_plain: true, ..t }));
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0"), Ok(AutoK::TUNED));
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0,0"), Ok(AutoK::TUNED));
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0,0,0"), Ok(AutoK::TUNED));
        assert_eq!(AutoK::parse("5,0.8,0,0,8,0,0,1"), Ok(AutoK::STEADY));
        assert!(AutoK::parse("5,0.8,0,0,8,0,0,2").is_err());
        assert!(AutoK::parse("5,0.8,0,0,8,0,0,1,1").is_err());
    }

    /// The head's ledger idles a head that loses: on a weak, overconfident head (right one time in four, 0.95 always)
    /// over fresh text, TUNED with a ledger of 8 drafts fewer times and decodes faster than TUNED alone, the tokens
    /// plain decoding's; on the default head (right three times in four) the ledger never idles it, and every
    /// decision is TUNED's.
    #[test]
    fn the_ledger_idles_a_head_that_loses() {
        let with_ledger = |n: usize| AutoK::calibrated(5, Calibrated { ledger: n, ..AutoK::TUNED.calibration().unwrap() });
        // weak: right one time in four, overconfident; else right `right` times in four
        let go_right = |auto: AutoK, weak: bool, right: usize, s: &str| {
            let (prompt, m) = case("chatter");
            let want = plain_ref(m.as_ref(), &prompt, 300);
            let (mut fake, first) = Fake::new(m, &prompt);
            fake.head_right = right;
            if weak {
                (fake.head_right, fake.overconfident) = (1, true);
            }
            let g = auto_loop(&mut fake, first, &prompt, 300, &[STOP], auto, DraftSource::parse(s).unwrap()).unwrap();
            assert_eq!(g.tokens, want, "{s}");
            assert_eq!(fake.taps, fake.hist.len() - prompt.len(), "{s}: an idle head still reads every position");
            g
        };
        let go = |auto: AutoK, weak: bool, s: &str| go_right(auto, weak, 3, s);
        for s in ["head", "copy-gate+head"] {
            let (tuned, led) = (go(AutoK::TUNED, true, s), go(with_ledger(8), true, s));
            let heads = |g: &GenOut| g.pass_log.iter().filter(|p| p.3 > 0.0).count();
            assert!(heads(&led) * 2 < heads(&tuned), "{s}: {} head passes against {}", heads(&led), heads(&tuned));
            assert!(led.decode_s < tuned.decode_s, "{s}: {:.1} s against {:.1}", led.decode_s, tuned.decode_s);
            let (tuned, led) = (go(AutoK::TUNED, false, s), go(with_ledger(8), false, s));
            assert_eq!((led.pass_log, led.chosen), (tuned.pass_log, tuned.chosen), "{s}: the ledger idled a head that pays");
            let (tuned, led) = (go_right(AutoK::TUNED, false, 2, s), go_right(with_ledger(8), false, 2, s));
            // a head near break-even (right two times in four) costs the ledger little: 293.6 s against 296.6 here
            assert!(led.decode_s <= 1.02 * tuned.decode_s, "{s}: {:.1} s against {:.1}", led.decode_s, tuned.decode_s);
        }
    }

    /// A cost table parsed from `v2,...,vN,draft`, refused by name when a cost is not finite, a row not above zero, a
    /// draft below zero or a longer pass cheaper; fitted to a target by its last slope, or cut; Inkling's table as
    /// the journal gives it.
    #[test]
    fn a_cost_table_parses_and_fits() {
        let t = CostTable::parse("1.3, 1.5, 1.7, 0.1").unwrap();
        assert_eq!((t.rows.clone(), t.draft), (vec![1.0, 1.0, 1.3, 1.5, 1.7], 0.1));
        for bad in ["", "1.3", "1.3,x", "1.3,inf,0.1", "0,0.1", "1.3,-0.1", "1.5,1.3,0.1"] {
            assert!(CostTable::parse(bad).is_err(), "{bad}");
        }
        let f = t.fit(6).unwrap();
        assert_eq!(f.rows.len(), 7);
        assert!((f.rows[6] - 2.1).abs() < 1e-12 && (f.rows[5] - 1.9).abs() < 1e-12, "{:?}", f.rows);
        assert_eq!(t.fit(3).unwrap().rows, vec![1.0, 1.0, 1.3, 1.5]);
        assert!(CostTable::of_prior(&[1.0, 1.0]).fit(4).is_err());
        let k = CostTable::inkling();
        assert_eq!((k.rows.len(), k.rows[2], k.rows[8], k.draft), (9, 1.327, 2.424, 0.139));
        assert!((16.66f64 / 12.55 - k.rows[2]).abs() < 5e-4 && (30.42f64 / 12.55 - k.rows[8]).abs() < 5e-4);
        assert!((1.75f64 / 12.55 - k.draft).abs() < 5e-4);
    }
}
