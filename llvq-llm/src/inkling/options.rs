//! The Inkling 2 options of the three doors that load the model: `llvq serve`, `inkspec` (both through the server's
//! loader, [`Door::Serve`]) and `inkrun` (the bench, [`Door::Bench`]).
//!
//! One value, [`InkOptions`], holds what a door was given, parsed and checked against the build by one function,
//! [`InkOptions::of`] (the bench's [`InkOptions::of_bench`] parses the flags it shares with the server by the same
//! parsers). Every default is stated once, in [`defaults`]; [`InkOptions::resolve`] turns the value and a load into
//! the concrete form, [`Resolved`], whose [`Resolved::line`] is the line each door prints. The refusals that need the
//! load (its stack, its drafter) are the `*_for` methods, each tested here. Nothing in this module is a process
//! global: the server carries the value to its loader.
//!
//! [`SERVE_OPTIONS`] is the table of `llvq-runtime/README.md`: flag, values, default. A test there reads the README
//! and compares it with this constant; a test here checks each row against the parsers and [`defaults`].

use super::{GlueSums, PassLevers, RowsMax, ServedSpec, SpecRows, SpecRule, GLUE_SUMS_SERVED};
use crate::decode::card::CardMode;

/// The build a door runs on, as the server's `Backend` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Build {
    Cuda,
    Metal,
    Cpu,
}

impl Build {
    pub fn label(self) -> &'static str {
        match self {
            Build::Cuda => "cuda",
            Build::Metal => "metal",
            Build::Cpu => "cpu",
        }
    }
}

/// The stack a load on `build` runs, as the refusals and the prefix key name it.
pub fn stack_name(build: Build, fused: bool) -> &'static str {
    match (build, fused) {
        (Build::Cpu, _) => "cpu",
        (_, true) => "fused",
        (_, false) => "candle",
    }
}

/// Which door reads the options: the server's loader (`llvq serve`, `inkspec`, `inkverify`), or the bench `inkrun`,
/// whose run names the served form by flag (`docs/inkrun.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Door {
    Serve,
    Bench,
}

/// The arm of `llvq serve --attn-window` (and `inkrun --attn-window`): the sliding layers of Inkling 2 score every
/// key their slot holds (`full`, the default and what is served) or only the keys their window sees (`narrow`,
/// `layers::set_window_scores`). The arm is class B: its logits differ, its greedy tokens and its perplexity band
/// held on Metal under the fused stack (`docs/mesures/inkling-mac-fenetre-2026-11-27.txt`), and it has been read
/// nowhere else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttnWindow {
    #[default]
    Full,
    Narrow,
}

impl AttnWindow {
    pub fn label(self) -> &'static str {
        match self {
            AttnWindow::Full => "full",
            AttnWindow::Narrow => "narrow",
        }
    }
}

/// Whether greedy answers of Inkling 2 decode speculatively when `--speculative` is not given, on a load that can
/// (CUDA, fused stack, the drafter named in the local file). A load that cannot decodes one token a step, and its
/// log says why. On since the operator's go of 2026-12-13; the tokens are those of the plain loop, so the answers do
/// not change. `--speculative off` gets the plain loop back.
pub const SPECULATIVE_SERVED_ON_CUDA: bool = true;

/// The attention form Inkling 2 serves when `--attn-q8` is not given, on a load that has the int8 kernels (CUDA,
/// fused stack): int8 g64 since the operator's go of 2026-12-13, not bit for bit with BF16 and served under the
/// tolerance of `docs/ETAT.md` §4. `--attn-q8 off` reads BF16. Every other load reads BF16, the only form it has
/// kernels for.
pub const ATTN_Q8_SERVED_ON_CUDA: bool = true;

/// Whether the int8 attention runs its kernels four weight rows a warp (`--attn-quad`, [`super::Levers::attn_quad`])
/// when the option is not given: on, served on CUDA since 2026-12-14. The same bits as today's int8 kernels; its own
/// job read the server x1.022 under its bar of x1.03, and the L4 arrival measured the served whole with it
/// (`docs/mesures/inkling-l4-arrival-2026-12-14.txt`, arm a2). A server that asks `--rows-max 16` or `--fold-packs on`
/// without naming it runs without it ([`InkOptions::attn_quad_for`]). The bench's default stays off.
pub const ATTN_QUAD_SERVED: bool = true;
/// Whether Inkling 2 decodes each routed expert once for the slots naming it when `--experts-lead` is not given
/// (`Levers::experts_lead`, `docs/plan-noyau-experts-2026-12-14.md`): on, kept on the L4 on 2026-12-14 (the one-row
/// step x1.060 to x1.067, every answer and logit equal, `docs/mesures/inkling-l4-arrival-2026-12-14.txt`). The same
/// bits either way; it serves CUDA under the fused stack, and a server that asks `--rows-max 16` or `--spec-rows
/// shared` without naming it runs without it ([`InkOptions::experts_lead_for`]). The bench's default stays off.
pub const EXPERTS_LEAD_SERVED: bool = true;

/// What a door runs for every option it was not given: the one place a default is stated. `cuda_fused` is a load
/// with the CUDA kernels under the fused stack, the only load the int8 attention, the phase 1 levers and the
/// speculative loop run on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Defaults {
    pub window: AttnWindow,
    pub speculative: bool,
    pub sampling: bool,
    pub attn_q8: bool,
    pub p1: u32,
    pub spec: ServedSpec,
    pub sampled: SampledCard,
    pub glue_sums: GlueSums,
    pub attn_quad: bool,
    pub experts_lead: bool,
}

/// Speculative sampling's levers of `llvq serve` (`--sampled-phases`, `--sampled-head-q`, `--sampled-row-p`,
/// `--sampled-draw`),
/// all off by default: the phases of each pass timed on the host and logged a line an answer
/// ([`crate::decode::phases`]); the head's `q` drawn on the card; the acceptance tests decided from the card's
/// statistics of the rows ([`crate::decode::card`]). `check` runs the card's form and the host's and refuses a
/// difference: a card job's gate, not a served form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SampledCard {
    pub phases: bool,
    pub head_q: CardMode,
    pub row_p: CardMode,
    /// `--sampled-draw`: each pass's tests and draw on the card's integer `p`, no row read back
    /// ([`crate::decode::card`]).
    pub draw: CardMode,
    /// `--sampled-costs`: the sampled auto rule's fixed prices, a rows pass of 2 to 8 rows and one draft, in
    /// thousandths of a plain step; `None` for the target's table (Inkling 2 Mini's on the L40S,
    /// [`crate::decode::auto::INKLING_SAMPLED_COSTS`]). Never measured: a seed gives the same tokens on every run.
    pub costs: Option<[u32; 8]>,
}

impl SampledCard {
    /// The cost table `--sampled-costs` names, if any.
    pub fn cost_table(&self) -> Option<crate::decode::auto::CostTable> {
        self.costs.map(|c| {
            let mut rows = vec![1.0, 1.0];
            rows.extend(c[..7].iter().map(|&x| f64::from(x) / 1000.0));
            crate::decode::auto::CostTable { rows, draft: f64::from(c[7]) / 1000.0 }
        })
    }
}

/// The options [`defaults`] gives the bench another default than the server, by flag: `inkrun` runs BF16 attention,
/// host picks, the commit a launch a ring, the experts per slot and today's attention kernels unless named, as every
/// bench figure before 2026-12-13 did, and decodes speculatively only under `--spec`. `docs/inkrun.md` names the same
/// six.
pub const BENCH_DEPARTS: [&str; 6] = ["--attn-q8", "--device-pick", "--speculative", "--fused-commit", "--experts-lead", "--attn-quad"];

/// Every default of every door.
pub fn defaults(door: Door, build: Build, fused: bool) -> Defaults {
    let cuda_fused = build == Build::Cuda && fused;
    let served = Defaults {
        window: AttnWindow::Full,
        speculative: cuda_fused && SPECULATIVE_SERVED_ON_CUDA,
        sampling: true,
        attn_q8: cuda_fused && ATTN_Q8_SERVED_ON_CUDA,
        p1: 0,
        spec: ServedSpec::SERVED,
        sampled: SampledCard::default(),
        glue_sums: GLUE_SUMS_SERVED,
        attn_quad: cuda_fused && ATTN_QUAD_SERVED,
        experts_lead: cuda_fused && EXPERTS_LEAD_SERVED,
    };
    match door {
        Door::Serve => served,
        Door::Bench => Defaults {
            speculative: false,
            attn_q8: false,
            spec: ServedSpec { device_pick: false, pass: super::PassLevers::OFF, ..served.spec },
            experts_lead: false,
            attn_quad: false,
            ..served
        },
    }
}

/// One row of the options table of `llvq-runtime/README.md`: the flag, its values, its default as the README says
/// it. The first value in backticks of the default is what [`defaults`] gives on CUDA under the fused stack.
pub const SERVE_OPTIONS: [(&str, &str, &str); 20] = [
    ("--speculative", "`on`, `off`", "`on` where the load can (CUDA, fused stack, a drafter named), else the plain loop, named in the log"),
    ("--spec-draft", "`none`, `copy-gate`", "`none`: the head and the copies on CUDA; `copy-gate` with `--speculative on` is the copy-only loop, Metal under the fused stack only"),
    ("--speculative-sampling", "`on`, `off`", "`on`, where the speculative loop is on"),
    ("--spec-rows", "`wide`, `shared`", "`wide` (`SpecRows::SERVED`)"),
    ("--device-pick", "`on`, `off`", "`on` (`DEVICE_PICK_SERVED`)"),
    ("--spec-rule", "`tuned`, `steady`", "`tuned` (`SpecRule::SERVED`)"),
    ("--attn-q8", "`on`, `off`", "`on` on CUDA under the fused stack, `off` (BF16) on every other load"),
    ("--p1", "`none`, `five`", "`none`"),
    ("--attn-window", "`full`, `narrow`", "`full`; hidden, `narrow` on Metal under the fused stack only"),
    ("--fused-commit", "`on`, `off`", "`on` (`PassLevers::SERVED`)"),
    ("--fold-packs", "`on`, `off`", "`off` (`PassLevers::SERVED`)"),
    ("--sampled-phases", "`on`, `off`", "`off`; `on` logs the host time of each phase of the sampled passes, an answer a line"),
    ("--sampled-head-q", "`host`, `card`, `check`", "`host`; `card` draws the head's q on the card (the same distribution, another draft a seed)"),
    ("--sampled-row-p", "`host`, `card`, `check`", "`host`; `card` decides the acceptance tests from the card's sums of the rows at top_p 1 (the same tokens a seed)"),
    ("--sampled-draw", "`host`, `card`, `check`", "`host`; `card` decides each pass and draws its token on the card at top_p 1, no row read back (the same distribution, another answer a seed)"),
    ("--sampled-costs", "`card`, `v2,...,v8,draft`", "`card`: the target's table (L40S, 2026-12-13); the sampled auto rule's prices in plain steps, never measured, so a seed gives the same tokens"),
    ("--rows-max", "`8`, `16`", "`8` (`PassLevers::SERVED`)"),
    ("--glue-sums", "`chain`, `tree`", "`chain` (`GLUE_SUMS_SERVED`); `tree` on CUDA under the fused stack only, class B"),
    ("--attn-quad", "`on`, `off`", "`on` (`ATTN_QUAD_SERVED`) where the int8 attention is read; off beside `--rows-max 16` or `--fold-packs on`"),
    ("--experts-lead", "`on`, `off`", "`on` (`EXPERTS_LEAD_SERVED`), off beside `--rows-max 16` or `--spec-rows shared`"),
];

/// `full` or `narrow`; any other value refused by name.
pub fn parse_attn_window(v: &str) -> Result<AttnWindow, String> {
    match v {
        "full" => Ok(AttnWindow::Full),
        "narrow" => Ok(AttnWindow::Narrow),
        o => Err(format!("--attn-window {o:?}: full or narrow")),
    }
}

/// `on` or `off`; any other value refused by name.
pub fn parse_speculative(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--speculative {o:?}: on or off")),
    }
}

/// What `--spec-draft` asks: the draft sources of the speculative loop restricted to the copies behind the copy gate
/// (`copy-gate`, [`crate::decode::Sources::parse`]), the only form it names. The loop of CUDA reads the head as well
/// and is not named here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecDraft {
    /// Copies from the context behind [`crate::decode::copy::CopyGate::DEFAULT`], no head drafter loaded, no taps:
    /// the copy-only loop of Metal (`proofs/preregistration-inkling-mac-copy-2026-12-14.md`).
    CopyGate,
}

impl SpecDraft {
    /// The word [`parse_spec_draft`] reads, the name of its draft sources.
    pub fn name(self) -> &'static str {
        match self {
            SpecDraft::CopyGate => "copy-gate",
        }
    }
}

/// `none` (not asked) or `copy-gate`; any other value refused by name, the head's sources included: the head's loop
/// is CUDA's, and `--speculative on` asks for it there.
pub fn parse_spec_draft(v: &str) -> Result<Option<SpecDraft>, String> {
    match v {
        "none" => Ok(None),
        "copy-gate" => Ok(Some(SpecDraft::CopyGate)),
        o => Err(format!("--spec-draft {o:?}: none or copy-gate (the head drafts on CUDA only, under --speculative on)")),
    }
}

/// `on` or `off` for `--speculative-sampling`; any other value refused by name.
pub fn parse_speculative_sampling(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--speculative-sampling {o:?}: on or off")),
    }
}

/// What `--attn-q8` sets: the attention weights the dense kernels of Inkling 2 read, `on` for int8 g64
/// (`inkling::attn_q8`, the BF16 buffers dropped, `Q8Mode::On`), `off` for BF16. The int8 read is class B: its
/// logits differ from BF16's, its quality was read against the perplexity tolerance of `docs/ETAT.md` §4
/// (`docs/mesures/inkling-attn-int8-mac-2026-12-11.txt`) and as a KL on the card
/// (`docs/mesures/inkling-attn-q8-cuda-2026-12-11.txt`). `on` or `off`; any other value refused by name.
pub fn parse_attn_q8(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--attn-q8 {o:?}: on (int8 g64) or off (BF16)")),
    }
}

/// What `llvq serve --p1` sets: the phase 1 levers of the CUDA decode step (`inkling::p1`), `none` or `five`, the
/// set `inkrun --p1 five` measured. Each lever is meant to keep every bit; `five` wrote the logits of `none` byte for
/// byte on the card (`docs/mesures/inkling-phase1-l4-2026-12-11.txt`, `docs/mesures/inkling-nuit-cuda-2026-12-12.txt`).
/// Any other value, single lever names included, refused by name: the server serves the measured set.
pub fn parse_p1(v: &str) -> Result<u32, String> {
    match v {
        "none" => Ok(0),
        "five" => Ok(super::p1::FIVE),
        o => Err(format!("--p1 {o:?}: none or five")),
    }
}

/// What `--spec-rows` sets: the rows kernels of the speculative passes on CUDA ([`SpecRows`]), `wide` or `shared`.
/// Both keep the tokens of the plain loop; they differ in time. Any other value refused by name.
pub fn parse_spec_rows(v: &str) -> Result<SpecRows, String> {
    SpecRows::parse(v).ok_or_else(|| format!("--spec-rows {v:?}: wide or shared"))
}

/// What `--device-pick` sets: every greedy pick of the speculative loop on CUDA taken on the card (`on`, one u32 a
/// row read back, `kernels/ink_pick.cu`) or on the host (`off`, the rows of logits read back). The same tokens
/// either way. Greedy answers only: an answer at a temperature above zero reads its rows on the host whatever this
/// says. `on` or `off`; any other value refused by name.
pub fn parse_device_pick(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--device-pick {o:?}: on or off")),
    }
}

/// What `--fused-commit` sets: the commit of every rows pass of the speculative loop on CUDA in one launch (`on`,
/// `kernels/ink_commit.cu`) or in one launch a convolution ring (`off`, 192 a pass, the measured form). The same
/// copies, so the same bits and the same tokens; they differ in time. `on` or `off`; any other value refused by name.
pub fn parse_fused_commit(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--fused-commit {o:?}: on or off")),
    }
}

/// What `--fold-packs` sets: the two pack launches of the wide attention rows of every rows pass on CUDA folded
/// away (`on`: the input read in place, the gate product formed in the projection, `kernels/ink_attn_rows_fold.cu`)
/// or run (`off`, the measured form). The same values, so the same tokens. `on` or `off`; any other value refused.
pub fn parse_fold_packs(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--fold-packs {o:?}: on or off")),
    }
}

/// `on` or `off` for `--sampled-phases`; any other value refused by name.
pub fn parse_sampled_phases(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--sampled-phases {o:?}: on or off")),
    }
}

/// `host`, `card` or `check` for `--sampled-head-q`; any other value refused by name.
pub fn parse_sampled_head_q(v: &str) -> Result<CardMode, String> {
    CardMode::parse(v).ok_or_else(|| format!("--sampled-head-q {v:?}: host, card or check"))
}

/// `host`, `card` or `check` for `--sampled-row-p`; any other value refused by name.
pub fn parse_sampled_row_p(v: &str) -> Result<CardMode, String> {
    CardMode::parse(v).ok_or_else(|| format!("--sampled-row-p {v:?}: host, card or check"))
}

/// `host`, `card` or `check` for `--sampled-draw`; any other value refused by name.
pub fn parse_sampled_draw(v: &str) -> Result<CardMode, String> {
    CardMode::parse(v).ok_or_else(|| format!("--sampled-draw {v:?}: host, card or check"))
}

/// `card` (the target's table) or `v2,v3,v4,v5,v6,v7,v8,draft` for `--sampled-costs`: the sampled auto rule's price
/// of a rows pass of 2 to 8 rows and of one draft, in plain steps ([`crate::decode::auto::CostTable::parse`]), kept
/// to a thousandth.
pub fn parse_sampled_costs(v: &str) -> Result<Option<[u32; 8]>, String> {
    if v == "card" {
        return Ok(None);
    }
    let t = crate::decode::auto::CostTable::parse(v).map_err(|e| format!("--sampled-costs {e}"))?;
    if t.rows.len() != 9 {
        return Err(format!("--sampled-costs {v:?}: eight values, v2 to v8 and the draft, in plain steps"));
    }
    let mut out = [0u32; 8];
    for (o, x) in out.iter_mut().zip(t.rows[2..].iter().chain(std::iter::once(&t.draft))) {
        if *x > 1000.0 {
            return Err(format!("--sampled-costs {v:?}: a pass of a thousand plain steps"));
        }
        *o = (x * 1000.0).round() as u32;
    }
    Ok(Some(out))
}

/// What `--rows-max` sets: the most rows one pass of the speculative loop on CUDA verifies ([`RowsMax`]), `8` (the
/// measured bound) or `16` (a pass of 9 to 16 rows runs the 16-row units, `inkling::rows16`; the copy source then
/// proposes up to 15 drafts, the head keeps its own cap). Each row is the one-row step's, so the tokens are the plain
/// loop's either way; the passes differ. Greedy answers only: a sampled answer verifies 8 rows at most whatever this
/// says. `8` or `16`; any other value refused by name.
pub fn parse_rows_max(v: &str) -> Result<RowsMax, String> {
    RowsMax::parse(v).ok_or_else(|| format!("--rows-max {v:?}: 8 or 16"))
}

/// What `--glue-sums` sets: the order of the float sums of the fused glue on CUDA (`Levers::glue_tree`), `chain` (the
/// served kernels of `kernels/ink_glue.cu`) or `tree` (`kernels/ink_glue_tree.cu`, fixed trees over blocks of 256
/// threads, `docs/plan-noyau-liaison-2026-12-13.md`). CLASS B: the tree order gives other logits, so other tokens
/// in places; a rows pass under either order gives that order's plain step bit for bit. Any other value refused.
pub fn parse_glue_sums(v: &str) -> Result<GlueSums, String> {
    GlueSums::parse(v).ok_or_else(|| format!("--glue-sums {v:?}: chain or tree"))
}

/// What `--attn-quad` sets: the int8 attention of Inkling 2 on CUDA read four weight rows a warp (`on`,
/// `kernels/ink_attn_quad.cu`, the one-row step and the rows of a pass) or by today's kernels (`off`). The same values,
/// so the same tokens; they differ in time. It needs the int8 attention, and it keeps the packs of the wide rows
/// (`--fold-packs on` with it is refused). `on` or `off`; any other value refused by name.
pub fn parse_attn_quad(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--attn-quad {o:?}: on or off")),
    }
}

/// What `--experts-lead` sets: each routed expert decoded once for the slots naming it, on CUDA under the fused
/// stack (`on`: the one-row step on the wide kernels, a wide rows pass on the lead kernels, `kernels/moe_lead.cu`) or
/// today's kernels (`off`). The same values, so the same tokens. `on` or `off`; any other value refused.
pub fn parse_experts_lead(v: &str) -> Result<bool, String> {
    match v {
        "on" => Ok(true),
        "off" => Ok(false),
        o => Err(format!("--experts-lead {o:?}: on or off")),
    }
}

/// What `--spec-rule` sets: the auto rule of the speculative loop ([`SpecRule`]), `tuned` (the published rule) or
/// `steady` (the same, the first step after the prompt not priced). Both keep the tokens. Any other value refused by
/// name.
pub fn parse_spec_rule(v: &str) -> Result<SpecRule, String> {
    SpecRule::parse(v).ok_or_else(|| format!("--spec-rule {v:?}: tuned or steady"))
}

/// The options as a door was given them: the text after each flag, `None` when not given. The field names are the
/// flags', underscores for dashes.
#[derive(Debug, Clone, Default)]
pub struct Asked {
    pub attn_window: Option<String>,
    pub speculative: Option<String>,
    pub speculative_sampling: Option<String>,
    pub attn_q8: Option<String>,
    pub p1: Option<String>,
    pub spec_rows: Option<String>,
    pub device_pick: Option<String>,
    pub spec_rule: Option<String>,
    pub fused_commit: Option<String>,
    pub fold_packs: Option<String>,
    pub sampled_phases: Option<String>,
    pub sampled_head_q: Option<String>,
    pub sampled_row_p: Option<String>,
    pub sampled_draw: Option<String>,
    pub sampled_costs: Option<String>,
    pub rows_max: Option<String>,
    pub glue_sums: Option<String>,
    pub attn_quad: Option<String>,
    pub experts_lead: Option<String>,
    pub spec_draft: Option<String>,
}

/// The Inkling 2 options of one process, parsed and checked against the build: what was asked, `None` (or the
/// served value for the window and the levers) where nothing was. Built once by [`InkOptions::of`] (or
/// [`InkOptions::of_bench`]) and carried to every load; the default value is a process given nothing.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct InkOptions {
    pub window: AttnWindow,
    pub speculative: Option<bool>,
    pub sampling: Option<bool>,
    pub attn_q8: Option<bool>,
    pub p1: u32,
    pub spec_rows: Option<SpecRows>,
    pub device_pick: Option<bool>,
    pub spec_rule: Option<SpecRule>,
    pub fused_commit: Option<bool>,
    pub fold_packs: Option<bool>,
    pub sampled_phases: Option<bool>,
    pub sampled_head_q: Option<CardMode>,
    pub sampled_row_p: Option<CardMode>,
    pub sampled_draw: Option<CardMode>,
    /// `--sampled-costs` asked: `Some(None)` for `card`.
    pub sampled_costs: Option<Option<[u32; 8]>>,
    pub rows_max: Option<RowsMax>,
    pub glue_sums: Option<GlueSums>,
    pub attn_quad: Option<bool>,
    pub experts_lead: Option<bool>,
    /// `--spec-draft copy-gate`: the copy-only loop, Metal only, with `--speculative on`.
    pub spec_draft: Option<SpecDraft>,
}

fn parse<T>(v: &Option<String>, f: impl Fn(&str) -> Result<T, String>) -> Result<Option<T>, String> {
    v.as_deref().map(f).transpose()
}

impl InkOptions {
    /// The options of `llvq serve` (and of every door through the server's loader), parsed and checked against the
    /// build: each value refused by name, an option of the CUDA loop on another build refused, and an option of the
    /// speculative loop with `--speculative off` refused as a contradiction, not taken as a no-op (audit 2026-12-13
    /// B2). The stack and the drafter are checked at load (the `*_for` methods).
    pub fn of(a: &Asked, build: Build) -> Result<InkOptions, String> {
        let cuda = build == Build::Cuda;
        // An option of the CUDA loop on another build: refused before anything binds. The stack is checked at load.
        let on_cuda = |given: bool, why: &str| -> Result<(), String> {
            if given && !cuda {
                return Err(format!("{why}, and this build is {}", build.label()));
            }
            Ok(())
        };
        let window = parse(&a.attn_window, parse_attn_window)?.unwrap_or_default();
        let spec = parse(&a.speculative, parse_speculative)?;
        let spec_draft = parse(&a.spec_draft, parse_spec_draft)?.flatten();
        // The copy-only loop runs on Metal, the head's loop on CUDA: each refused by name on the other builds.
        if spec_draft.is_some() && build != Build::Metal {
            return Err(format!(
                "--spec-draft copy-gate: the copy-only loop runs on Metal only (CUDA serves the head with the copies under --speculative on), and this build is {}",
                build.label()
            ));
        }
        if spec_draft.is_some() && spec != Some(true) {
            return Err("--spec-draft copy-gate: the copy-only loop is asked with --speculative on, and it was not".into());
        }
        on_cuda(
            spec == Some(true) && spec_draft.is_none(),
            "--speculative on: the rows step of the head runs on CUDA only (on Metal, --speculative on --spec-draft copy-gate is the copy-only loop)",
        )?;
        // With the loop off, an option of it is a contradiction, not a no-op.
        let not_off = |given: bool, why: &str| -> Result<(), String> {
            if given && spec == Some(false) {
                return Err(why.into());
            }
            Ok(())
        };
        let sampling = parse(&a.speculative_sampling, parse_speculative_sampling)?;
        not_off(
            sampling == Some(true),
            "--speculative-sampling on: sampled answers go through the speculative loop, and --speculative off turns it off",
        )?;
        on_cuda(sampling == Some(true), "--speculative-sampling on: the speculative loop runs on CUDA only")?;
        let attn_q8 = parse(&a.attn_q8, parse_attn_q8)?;
        on_cuda(attn_q8 == Some(true), "--attn-q8 on: the int8 attention kernels are CUDA's")?;
        let p1 = parse(&a.p1, parse_p1)?.unwrap_or(0);
        on_cuda(p1 != 0, "--p1 five: the phase 1 levers are launches of the CUDA fused glue")?;
        let spec_rows = parse(&a.spec_rows, parse_spec_rows)?;
        on_cuda(spec_rows.is_some(), "--spec-rows: the rows step runs on CUDA only")?;
        not_off(spec_rows.is_some(), "--spec-rows with --speculative off: the plain loop runs no rows pass")?;
        let device_pick = parse(&a.device_pick, parse_device_pick)?;
        on_cuda(device_pick.is_some(), "--device-pick: the pick kernel runs on CUDA only")?;
        not_off(device_pick.is_some(), "--device-pick with --speculative off: it serves the speculative loop's picks")?;
        let spec_rule = parse(&a.spec_rule, parse_spec_rule)?;
        on_cuda(spec_rule.is_some(), "--spec-rule: the speculative loop runs on CUDA only")?;
        not_off(spec_rule.is_some(), "--spec-rule with --speculative off: the plain loop has no rule")?;
        let fused_commit = parse(&a.fused_commit, parse_fused_commit)?;
        on_cuda(fused_commit.is_some(), "--fused-commit: the rows step runs on CUDA only")?;
        not_off(fused_commit.is_some(), "--fused-commit with --speculative off: the plain loop commits no rows pass")?;
        let fold_packs = parse(&a.fold_packs, parse_fold_packs)?;
        on_cuda(fold_packs.is_some(), "--fold-packs: the rows step runs on CUDA only")?;
        not_off(fold_packs.is_some(), "--fold-packs with --speculative off: the plain loop runs no rows pass")?;
        let sampled_phases = parse(&a.sampled_phases, parse_sampled_phases)?;
        let sampled_head_q = parse(&a.sampled_head_q, parse_sampled_head_q)?;
        let sampled_row_p = parse(&a.sampled_row_p, parse_sampled_row_p)?;
        let sampled_draw = parse(&a.sampled_draw, parse_sampled_draw)?;
        let sampled_costs = parse(&a.sampled_costs, parse_sampled_costs)?;
        for (given, flag) in [
            (sampled_phases.is_some(), "--sampled-phases"),
            (sampled_head_q.is_some(), "--sampled-head-q"),
            (sampled_row_p.is_some(), "--sampled-row-p"),
            (sampled_draw.is_some(), "--sampled-draw"),
            (sampled_costs.is_some(), "--sampled-costs"),
        ] {
            on_cuda(given, &format!("{flag}: speculative sampling runs on CUDA only"))?;
            not_off(given, &format!("{flag} with --speculative off: the plain loop samples one token a step"))?;
            if given && sampling == Some(false) {
                return Err(format!("{flag} with --speculative-sampling off: sampled answers take one token a step"));
            }
        }
        let rows_max = parse(&a.rows_max, parse_rows_max)?;
        on_cuda(rows_max.is_some(), "--rows-max: the rows step and its 16-row units run on CUDA only")?;
        not_off(rows_max.is_some(), "--rows-max with --speculative off: the plain loop runs no rows pass")?;
        rows16_with(rows_max, spec_rows)?;
        let glue_sums = parse(&a.glue_sums, parse_glue_sums)?;
        on_cuda(glue_sums == Some(GlueSums::Tree), "--glue-sums tree: the tree glue's kernels are CUDA's")?;
        if glue_sums == Some(GlueSums::Tree) && p1 != 0 {
            return Err(format!("--glue-sums tree with --p1 {}: the tree glue replaces the kernels two of them switch", p1_label(p1)));
        }
        let attn_quad = parse(&a.attn_quad, parse_attn_quad)?;
        on_cuda(attn_quad == Some(true), "--attn-quad on: the four-rows-a-warp kernels are CUDA's")?;
        quad_with(attn_quad, attn_q8, fold_packs, rows_max)?;
        // The lever serves the plain loop too: no contradiction with `--speculative off`.
        let experts_lead = parse(&a.experts_lead, parse_experts_lead)?;
        on_cuda(experts_lead == Some(true), "--experts-lead on: the lead kernels run on CUDA only")?;
        lead_with(experts_lead, spec_rows, rows_max)?;
        Ok(InkOptions {
            window,
            speculative: spec,
            sampling,
            attn_q8,
            p1,
            spec_rows,
            device_pick,
            spec_rule,
            fused_commit,
            fold_packs,
            rows_max,
            sampled_phases,
            sampled_head_q,
            sampled_row_p,
            sampled_draw,
            sampled_costs,
            glue_sums,
            attn_quad,
            experts_lead,
            spec_draft,
        })
    }

    /// The options `inkrun` shares with the server, by the same parsers: `--attn-window`, `--attn-q8`,
    /// `--device-pick`, the pass levers (`--fused-commit`, `--fold-packs`) and `--glue-sums`. The bench's other forms of `--p1` and `--spec-moe` are its own, and no build is refused
    /// here: `--attn-q8 on` under `--attn candle` is the Mac's measurement switch, and `inkrun` refuses its own
    /// combinations of modes. Any other field asked is refused: the bench does not read it.
    pub fn of_bench(a: &Asked) -> Result<InkOptions, String> {
        let foreign = [
            ("--speculative", &a.speculative),
            ("--speculative-sampling", &a.speculative_sampling),
            ("--p1", &a.p1),
            ("--spec-rows", &a.spec_rows),
            ("--spec-rule", &a.spec_rule),
            ("--sampled-phases", &a.sampled_phases),
            ("--sampled-head-q", &a.sampled_head_q),
            ("--sampled-row-p", &a.sampled_row_p),
            ("--sampled-draw", &a.sampled_draw),
            ("--sampled-costs", &a.sampled_costs),
            ("--spec-draft", &a.spec_draft),
        ];
        if let Some((k, _)) = foreign.iter().find(|(_, v)| v.is_some()) {
            return Err(format!("{k}: an option of llvq serve, not of the bench"));
        }
        let o = InkOptions {
            window: parse(&a.attn_window, parse_attn_window)?.unwrap_or_default(),
            attn_q8: parse(&a.attn_q8, parse_attn_q8)?,
            device_pick: parse(&a.device_pick, parse_device_pick)?,
            fused_commit: parse(&a.fused_commit, parse_fused_commit)?,
            fold_packs: parse(&a.fold_packs, parse_fold_packs)?,
            rows_max: parse(&a.rows_max, parse_rows_max)?,
            glue_sums: parse(&a.glue_sums, parse_glue_sums)?,
            attn_quad: parse(&a.attn_quad, parse_attn_quad)?,
            experts_lead: parse(&a.experts_lead, parse_experts_lead)?,
            ..InkOptions::default()
        };
        quad_with(o.attn_quad, o.attn_q8, o.fold_packs, o.rows_max)?;
        lead_with(o.experts_lead, None, o.rows_max)?;
        if o.attn_quad == Some(true) && o.attn_q8 != Some(true) {
            return Err("--attn-quad on: the bench reads BF16 unless --attn-q8 on is named, and the lever reads the int8 attention".into());
        }
        Ok(o)
    }

    /// The options of the speculative loop asked, by name: `--spec-rows`, `--device-pick`, `--spec-rule`,
    /// `--speculative-sampling on`.
    pub fn spec_asked(&self) -> Vec<&'static str> {
        let mut v = vec![];
        if self.spec_rows.is_some() {
            v.push("--spec-rows");
        }
        if self.device_pick.is_some() {
            v.push("--device-pick");
        }
        if self.spec_rule.is_some() {
            v.push("--spec-rule");
        }
        if self.sampling == Some(true) {
            v.push("--speculative-sampling on");
        }
        if self.fused_commit.is_some() {
            v.push("--fused-commit");
        }
        if self.fold_packs.is_some() {
            v.push("--fold-packs");
        }
        if self.sampled_phases.is_some() {
            v.push("--sampled-phases");
        }
        if self.sampled_head_q.is_some() {
            v.push("--sampled-head-q");
        }
        if self.sampled_row_p.is_some() {
            v.push("--sampled-row-p");
        }
        if self.sampled_draw.is_some() {
            v.push("--sampled-draw");
        }
        if self.sampled_costs.is_some() {
            v.push("--sampled-costs");
        }
        if self.rows_max.is_some() {
            v.push("--rows-max");
        }
        v
    }

    /// Speculative sampling's levers: each option asked, else the field of [`defaults`] (all off).
    pub fn sampled(&self) -> SampledCard {
        let d = defaults(Door::Serve, Build::Cuda, true).sampled;
        SampledCard {
            phases: self.sampled_phases.unwrap_or(d.phases),
            head_q: self.sampled_head_q.unwrap_or(d.head_q),
            row_p: self.sampled_row_p.unwrap_or(d.row_p),
            draw: self.sampled_draw.unwrap_or(d.draw),
            costs: self.sampled_costs.flatten().or(d.costs),
        }
    }

    /// The speculative loop's form at `door`: each option asked, else the field of [`defaults`].
    pub fn spec(&self, door: Door) -> ServedSpec {
        let d = defaults(door, Build::Cuda, true).spec;
        ServedSpec {
            rows: self.spec_rows.unwrap_or(d.rows),
            device_pick: self.device_pick.unwrap_or(d.device_pick),
            rule: self.spec_rule.unwrap_or(d.rule),
            pass: PassLevers {
                fused_commit: self.fused_commit.unwrap_or(d.pass.fused_commit),
                fold_packs: self.fold_packs.unwrap_or(d.pass.fold_packs),
                rows_max: self.rows_max.unwrap_or(d.pass.rows_max),
            },
        }
    }

    /// Whether answers at a temperature above zero go through the speculative loop when it is on: speculative
    /// sampling (`decode::sample`), whose tokens follow the plain sampler's distribution, not its tokens.
    pub fn sampling_on(&self) -> bool {
        self.sampling.unwrap_or(defaults(Door::Serve, Build::Cuda, true).sampling)
    }

    /// Whether a load runs the int8 attention four weight rows a warp: asked `on`, the load must read the int8
    /// attention (`attn_q8`, resolved), refused by name otherwise; not asked, the default of [`defaults`] where the
    /// int8 attention is read, off where the quad kernels cannot run: a pass of 16 rows (`--rows-max 16`) or the
    /// folded packs (`--fold-packs on`).
    pub fn attn_quad_for(&self, door: Door, build: Build, fused: bool, attn_q8: bool) -> Result<bool, String> {
        match self.attn_quad {
            Some(true) if attn_q8 => Ok(true),
            Some(true) => Err(format!(
                "--attn-quad on: the four-rows-a-warp kernels read the int8 attention, and this load reads BF16 ({}, stack {})",
                build.label(),
                stack_name(build, fused)
            )),
            Some(false) => Ok(false),
            None => Ok(attn_q8
                && defaults(door, build, fused).attn_quad
                && self.rows_max != Some(RowsMax::R16)
                && self.fold_packs != Some(true)),
        }
    }

    /// Whether a load on `build` and its stack reads the int8 attention. Asked `on`, the load must have the int8
    /// kernels (CUDA under the fused stack), and is refused by name otherwise, never read as BF16 in silence. Not
    /// asked, the default of [`defaults`].
    pub fn attn_q8_for(&self, door: Door, build: Build, fused: bool) -> Result<bool, String> {
        let kernels = build == Build::Cuda && fused;
        match self.attn_q8 {
            Some(true) if kernels => Ok(true),
            Some(true) => Err(format!(
                "--attn-q8 on: the int8 attention kernels are CUDA's, under the fused stack, and this load is {}, stack {}",
                build.label(),
                stack_name(build, fused)
            )),
            Some(false) => Ok(false),
            None => Ok(defaults(door, build, fused).attn_q8),
        }
    }

    /// Whether a load on `build` and its stack decodes each routed expert once for the slots naming it. Asked `on`,
    /// the load must be CUDA under the fused stack, and is refused by name otherwise. Not asked, the default of
    /// [`defaults`], off where the lead kernels cannot run: a pass of 16 rows (`--rows-max 16`) or the shared rows.
    pub fn experts_lead_for(&self, door: Door, build: Build, fused: bool) -> Result<bool, String> {
        match self.experts_lead {
            Some(true) if build == Build::Cuda && fused => Ok(true),
            Some(true) => Err(format!(
                "--experts-lead on: the lead kernels are CUDA's, under the fused stack, and this load is {}, stack {}",
                build.label(),
                stack_name(build, fused)
            )),
            Some(false) => Ok(false),
            None => Ok(defaults(door, build, fused).experts_lead
                && self.rows_max != Some(RowsMax::R16)
                && self.spec_rows != Some(SpecRows::Shared)),
        }
    }

    /// The phase 1 mask a load on `build` and its stack runs: any mask on CUDA under the fused stack (the levers
    /// switch the fused glue's launches), only 0 on every other load, the rest refused by name.
    pub fn p1_for(&self, build: Build, fused: bool) -> Result<u32, String> {
        let mask = self.p1;
        if mask == 0 || (build == Build::Cuda && fused) {
            return Ok(mask);
        }
        Err(format!(
            "--p1 {}: the phase 1 levers are launches of the CUDA fused glue, and this load is {}, stack {}",
            super::p1::name(mask),
            build.label(),
            stack_name(build, fused)
        ))
    }

    /// The order of the glue's sums a load on `build` and its stack runs: `tree` on CUDA under the fused stack only,
    /// refused by name elsewhere; not asked, the default of [`defaults`].
    pub fn glue_sums_for(&self, build: Build, fused: bool) -> Result<GlueSums, String> {
        match self.glue_sums {
            Some(GlueSums::Tree) if build == Build::Cuda && fused => Ok(GlueSums::Tree),
            Some(GlueSums::Tree) => Err(format!(
                "--glue-sums tree: the tree glue's kernels are CUDA's, under the fused stack, and this load is {}, stack {}",
                build.label(),
                stack_name(build, fused)
            )),
            Some(g) => Ok(g),
            None => Ok(defaults(Door::Serve, build, fused).glue_sums),
        }
    }

    /// Whether a load decodes greedy answers speculatively, and the line its log prints when the default could not
    /// be served. Asked `on`, a load that cannot is refused by name; asked `off`, the plain loop; not asked, the
    /// default where the load can, and otherwise the plain loop with the reason named (on CUDA, where the default
    /// would have served it), never in silence. `drafter`: whether the local file names the drafter's files.
    pub fn speculative_for(&self, build: Build, fused: bool, drafter: bool) -> Result<(bool, Option<String>), String> {
        if self.spec_draft.is_some() {
            // The copy-only loop: no drafter read, the rows kernels of the fused stack on Metal.
            return match (self.speculative, build, fused) {
                (Some(true), Build::Metal, true) => Ok((true, None)),
                (Some(true), Build::Metal, false) => Err(
                    "--spec-draft copy-gate: the copy-only loop verifies on the Metal rows kernels of the fused stack, and this local file names candle"
                        .into(),
                ),
                _ => Err(format!("--spec-draft copy-gate: asked with --speculative on on Metal only, and this load is {}", build.label())),
            };
        }
        let why = speculative_refusal(build, fused, drafter);
        match (self.speculative, why) {
            (Some(true), Some(w)) => Err(format!("--speculative on: {w}")),
            (Some(true), None) => Ok((true, None)),
            (Some(false), _) => Ok((false, None)),
            (None, None) => Ok((defaults(Door::Serve, build, fused).speculative, None)),
            (None, Some(w)) if SPECULATIVE_SERVED_ON_CUDA && build == Build::Cuda => {
                Ok((false, Some(format!("speculative: off, the plain loop, although it is the default on CUDA: {w}"))))
            }
            (None, Some(_)) => Ok((false, None)),
        }
    }

    /// Whether a load on `build` and its stack turns the window scores on: `narrow` on Metal under the fused stack,
    /// the only place the arm was read; refused by name on every other load. `full` never turns them on.
    pub fn window_scores_for(&self, build: Build, fused: bool) -> Result<bool, String> {
        match (self.window, build, fused) {
            (AttnWindow::Full, _, _) => Ok(false),
            (AttnWindow::Narrow, Build::Metal, true) => Ok(true),
            (AttnWindow::Narrow, _, _) => Err(format!(
                "--attn-window narrow: the window scores have been read on Metal under the fused stack only, and this load is {}, stack {}",
                build.label(),
                stack_name(build, fused)
            )),
        }
    }

    /// The concrete form a load on `build` and its stack runs at `door`. At the server's door every refusal of the
    /// load is made here but the drafter's; the bench refuses its own combinations of modes, so at its door each
    /// value asked is taken as asked and each one not asked is the default.
    pub fn resolve(&self, door: Door, build: Build, fused: bool) -> Result<Resolved, String> {
        let d = defaults(door, build, fused);
        Ok(match door {
            Door::Serve => Resolved {
                window: self.window,
                window_scores: self.window_scores_for(build, fused)?,
                attn_q8: self.attn_q8_for(door, build, fused)?,
                attn_quad: self.attn_quad_for(door, build, fused, self.attn_q8_for(door, build, fused)?)?,
                p1: self.p1_for(build, fused)?,
                speculative: self.speculative_for(build, fused, true)?.0,
                // The copy-only loop decodes greedy answers only: a sampled answer takes one token a step.
                sampling: self.sampling_on() && self.spec_draft.is_none(),
                copy_only: self.spec_draft.is_some(),
                spec: self.spec(door),
                sampled: self.sampled(),
                glue_sums: self.glue_sums_for(build, fused)?,
                experts_lead: self.experts_lead_for(door, build, fused)?,
            },
            Door::Bench => Resolved {
                window: self.window,
                window_scores: self.window == AttnWindow::Narrow,
                attn_q8: self.attn_q8.unwrap_or(d.attn_q8),
                attn_quad: self.attn_quad.unwrap_or(d.attn_quad),
                p1: self.p1,
                speculative: self.speculative.unwrap_or(d.speculative),
                sampling: self.sampling.unwrap_or(d.sampling),
                copy_only: false,
                spec: self.spec(door),
                sampled: d.sampled,
                glue_sums: self.glue_sums.unwrap_or(d.glue_sums),
                experts_lead: self.experts_lead.unwrap_or(d.experts_lead),
            },
        })
    }
}

/// `--rows-max 16` with `--spec-rows shared` is refused by name: the shared kernels build the union table, whose
/// entry holds eight slots an expert (`crate::fused::moe_rows_fit`), so they verify eight rows at most.
pub fn rows16_with(rows_max: Option<RowsMax>, spec_rows: Option<SpecRows>) -> Result<(), String> {
    if rows_max == Some(RowsMax::R16) && spec_rows == Some(SpecRows::Shared) {
        return Err("--rows-max 16 with --spec-rows shared: the shared kernels' union table holds eight rows; 16 rows run the wide kernels (--spec-rows wide)".into());
    }
    Ok(())
}

/// Why a load on `build` and its stack, `drafter` whether its local file names the drafter's two files, cannot
/// decode speculatively, or `None`: the rows step and the fused drafter are CUDA's, under the fused stack.
fn speculative_refusal(build: Build, fused: bool, drafter: bool) -> Option<String> {
    if build != Build::Cuda {
        return Some(format!("the rows step runs on CUDA only, and this build is {}", build.label()));
    }
    if !fused {
        return Some("the rows step runs under the fused stack, and this local file names candle".into());
    }
    if !drafter {
        return Some(
            "the local file names no drafter: name its files in \"mtp\" and \"mtp_config\", or \"drafter\": \"dflash2\" with \"dflash2\" and \"dflash2_config\""
                .into(),
        );
    }
    None
}

/// `--attn-quad on` refused by name where it cannot act as measured: with `--attn-q8 off` (it reads the int8 form),
/// with `--fold-packs on` (it keeps the packs of the wide rows) and with `--rows-max 16` (its rows hold 8); the
/// server and the bench refuse alike.
fn quad_with(quad: Option<bool>, attn_q8: Option<bool>, fold_packs: Option<bool>, rows_max: Option<RowsMax>) -> Result<(), String> {
    if quad != Some(true) {
        return Ok(());
    }
    if attn_q8 == Some(false) {
        return Err("--attn-quad on with --attn-q8 off: the four-rows-a-warp kernels read the int8 attention".into());
    }
    if fold_packs == Some(true) {
        return Err("--attn-quad on with --fold-packs on: the four-rows-a-warp rows read packed rows, the two are not built together".into());
    }
    if rows_max == Some(RowsMax::R16) {
        return Err("--attn-quad on with --rows-max 16: the four-rows-a-warp rows hold 8 rows, the two are not built together".into());
    }
    Ok(())
}

/// `--experts-lead on` refused by name where it cannot act: beside `--spec-rows shared`, which decodes each expert
/// once already, and beside `--rows-max 16` (the lead kernels hold 8 rows); the server and the bench refuse alike.
fn lead_with(lead: Option<bool>, spec_rows: Option<SpecRows>, rows_max: Option<RowsMax>) -> Result<(), String> {
    if lead != Some(true) {
        return Ok(());
    }
    if spec_rows == Some(SpecRows::Shared) {
        return Err("--experts-lead on with --spec-rows shared: the shared rows form decodes each expert once already, \
                    and the lead kernels serve the wide form"
            .into());
    }
    if rows_max == Some(RowsMax::R16) {
        return Err("--experts-lead on with --rows-max 16: the lead kernels hold 8 rows, the two are not built together".into());
    }
    Ok(())
}

/// The phase 1 mask as `--p1` names it: `none` for no lever, else `inkling::p1::name`.
pub fn p1_label(mask: u32) -> String {
    if mask == 0 {
        "none".into()
    } else {
        super::p1::name(mask)
    }
}

/// Refused by name when a load decodes one token a step (`why`) while an option of the speculative loop was asked:
/// the option would be ignored in silence. `--speculative off` with one of them is refused before the load
/// ([`InkOptions::of`]); this covers the default that falls back to the plain loop (audit 2026-12-13 B1).
pub fn spec_options_without_loop(asked: &[&str], why: &str) -> Result<(), String> {
    match asked {
        [] => Ok(()),
        _ => Err(format!("{}: asked, but this load decodes one token a step ({why})", asked.join(", "))),
    }
}

/// The speculative form as a load's line names it, `sources` the draft sources' name.
pub fn spec_line(s: &ServedSpec, sources: &str) -> String {
    let a = s.rule.auto();
    let c = a.calibration().expect("the served rules are calibrated");
    format!(
        "auto rule {} ({},{},{},{},{},{},{},{}), sources {}, rows kernels {}, greedy picks {}, commit {}",
        s.rule.name().to_uppercase(),
        a.kmax,
        c.stop_p,
        c.plain_run,
        c.kmin,
        c.prior,
        c.count_draft as u8,
        c.ledger,
        c.steady_plain as u8,
        sources,
        s.rows.name(),
        if s.device_pick { "on the card (sampled answers on the host)" } else { "on the host" },
        commit_label(s.pass)
    )
}

/// The pass levers as the lines name them: the commit `fused` (one launch) or `per ring`, the packs `folded` or
/// `kept`, then the rows bound (`rows max 8` or `rows max 16`), last so the lines read before it still match.
pub fn commit_label(p: PassLevers) -> String {
    format!(
        "{}, packs {}, rows max {}",
        if p.fused_commit { "fused" } else { "per ring" },
        if p.fold_packs { "folded" } else { "kept" },
        p.rows_max.name()
    )
}

/// The form one load runs, every option resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Resolved {
    pub window: AttnWindow,
    /// Whether the window scores are on (`narrow` on a load that runs it).
    pub window_scores: bool,
    pub attn_q8: bool,
    /// Whether the int8 attention runs four weight rows a warp ([`super::Levers::attn_quad`]).
    pub attn_quad: bool,
    pub p1: u32,
    /// Whether greedy answers decode speculatively where the drafter loads.
    pub speculative: bool,
    pub sampling: bool,
    /// Whether the speculative loop is the copy-only one (`--spec-draft copy-gate`, Metal).
    pub copy_only: bool,
    pub spec: ServedSpec,
    /// Speculative sampling's levers.
    pub sampled: SampledCard,
    /// The order of the glue's sums.
    pub glue_sums: GlueSums,
    /// Whether each routed expert is decoded once for the slots naming it (`--experts-lead`).
    pub experts_lead: bool,
}

/// The experts' kernels as the lines name them.
pub fn experts_label(lead: bool) -> &'static str {
    if lead {
        "lead"
    } else {
        "per slot"
    }
}

impl Resolved {
    /// The resolved form in one line, as each door prints it before its load.
    pub fn line(&self) -> String {
        let onoff = |b: bool| if b { "on" } else { "off" };
        format!(
            "options: attention window {}, attention {}, phase 1 {}, speculative {}{} (sampled answers {}), rows kernels {}, greedy picks {}, auto rule {}, commit {}, sampled phases {}, sampled head q {}, sampled rows p {}, sampled draws {}, sampled costs {}, glue sums {}, experts {}",
            self.window.label(),
            if self.attn_q8 { "int8 g64" } else { "BF16" },
            p1_label(self.p1),
            onoff(self.speculative),
            if self.copy_only { ", copy-gate only" } else { "" },
            onoff(self.sampling),
            self.spec.rows.name(),
            if self.spec.device_pick { "on the card" } else { "on the host" },
            self.spec.rule.name(),
            commit_label(self.spec.pass),
            onoff(self.sampled.phases),
            self.sampled.head_q.name(),
            self.sampled.row_p.name(),
            self.sampled.draw.name(),
            match self.sampled.costs {
                None => "the target's".to_string(),
                Some(c) => c.iter().map(|x| format!("{:.3}", f64::from(*x) / 1000.0)).collect::<Vec<_>>().join(","),
            },
            self.glue_sums.name(),
            experts_label(self.experts_lead)
        ) + quad_label(self.attn_quad)
    }

    /// The bench's line: the three options it shares with the server (`inkrun`'s speculative arms are chosen by its
    /// `--spec` flags, not here).
    pub fn bench_line(&self) -> String {
        format!(
            "options shared with llvq serve: attention window {}, attention {}, greedy picks of the spec arms {}, commit {}, glue sums {}, experts {}",
            self.window.label(),
            if self.attn_q8 { "int8 g64" } else { "BF16" },
            if self.spec.device_pick { "on the card" } else { "on the host" },
            commit_label(self.spec.pass),
            self.glue_sums.name(),
            experts_label(self.experts_lead)
        ) + quad_label(self.attn_quad)
    }
}

/// What the lines add under `--attn-quad on`; nothing when off, so every line printed before the lever reads the same.
fn quad_label(on: bool) -> &'static str {
    if on {
        ", attention kernels four rows a warp"
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::DEVICE_PICK_SERVED;

    /// Each row of [`SERVE_OPTIONS`] lists the values its parser takes, in order, and its default names the value
    /// [`defaults`] gives on CUDA under the fused stack.
    #[test]
    fn the_options_table_matches_the_parsers_and_the_defaults() {
        let d = defaults(Door::Serve, Build::Cuda, true);
        let onoff = |b: bool| if b { "on" } else { "off" };
        for (flag, values, default) in SERVE_OPTIONS {
            let vals: Vec<&str> = values.split(", ").map(|v| v.trim_matches('`')).collect();
            let ok = |v: &str| -> bool {
                match flag {
                    "--speculative" => parse_speculative(v).is_ok(),
                    "--speculative-sampling" => parse_speculative_sampling(v).is_ok(),
                    "--spec-rows" => parse_spec_rows(v).is_ok(),
                    "--device-pick" => parse_device_pick(v).is_ok(),
                    "--spec-rule" => parse_spec_rule(v).is_ok(),
                    "--spec-draft" => parse_spec_draft(v).is_ok(),
                    "--attn-q8" => parse_attn_q8(v).is_ok(),
                    "--p1" => parse_p1(v).is_ok(),
                    "--attn-window" => parse_attn_window(v).is_ok(),
                    "--fused-commit" => parse_fused_commit(v).is_ok(),
                    "--fold-packs" => parse_fold_packs(v).is_ok(),
                    "--sampled-phases" => parse_sampled_phases(v).is_ok(),
                    "--sampled-head-q" => parse_sampled_head_q(v).is_ok(),
                    "--sampled-row-p" => parse_sampled_row_p(v).is_ok(),
                    "--sampled-draw" => parse_sampled_draw(v).is_ok(),
                    "--sampled-costs" => v == "v2,...,v8,draft" || parse_sampled_costs(v).is_ok(),
                    "--rows-max" => parse_rows_max(v).is_ok(),
                    "--glue-sums" => parse_glue_sums(v).is_ok(),
                    "--attn-quad" => parse_attn_quad(v).is_ok(),
                    "--experts-lead" => parse_experts_lead(v).is_ok(),
                    f => panic!("{f}: a row with no parser"),
                }
            };
            for v in &vals {
                assert!(ok(v), "{flag} {v}");
            }
            let want = match flag {
                "--speculative" => onoff(d.speculative).to_string(),
                "--speculative-sampling" => onoff(d.sampling).to_string(),
                "--spec-rows" => d.spec.rows.name().to_string(),
                "--device-pick" => onoff(d.spec.device_pick).to_string(),
                "--spec-rule" => d.spec.rule.name().to_string(),
                "--spec-draft" => "none".to_string(),
                "--attn-q8" => onoff(d.attn_q8).to_string(),
                "--p1" => p1_label(d.p1),
                "--attn-window" => d.window.label().to_string(),
                "--fused-commit" => onoff(d.spec.pass.fused_commit).to_string(),
                "--fold-packs" => onoff(d.spec.pass.fold_packs).to_string(),
                "--sampled-phases" => onoff(d.sampled.phases).to_string(),
                "--sampled-head-q" => d.sampled.head_q.name().to_string(),
                "--sampled-row-p" => d.sampled.row_p.name().to_string(),
                "--sampled-draw" => d.sampled.draw.name().to_string(),
                "--sampled-costs" => if d.sampled.costs.is_none() { "card" } else { "a table" }.to_string(),
                "--rows-max" => d.spec.pass.rows_max.name().to_string(),
                "--glue-sums" => d.glue_sums.name().to_string(),
                "--attn-quad" => onoff(d.attn_quad).to_string(),
                "--experts-lead" => onoff(d.experts_lead).to_string(),
                _ => unreachable!(),
            };
            let first = default.split('`').nth(1).expect("a default names its value in backticks");
            assert_eq!(first, want, "{flag}: the table says {default:?}");
            assert!(vals.contains(&first), "{flag}: the default {first} is not among {values}");
        }
    }

    /// The bench departs from the server in exactly [`BENCH_DEPARTS`], on every load; the server's loader gives
    /// every door through it the same defaults.
    #[test]
    fn the_bench_departs_from_the_server_in_the_named_options_only() {
        for (b, fused) in [(Build::Cuda, true), (Build::Cuda, false), (Build::Metal, true), (Build::Metal, false), (Build::Cpu, false)] {
            let (s, r) = (defaults(Door::Serve, b, fused), defaults(Door::Bench, b, fused));
            let mut differ = vec![];
            if s.attn_q8 != r.attn_q8 {
                differ.push("--attn-q8");
            }
            if s.spec.device_pick != r.spec.device_pick {
                differ.push("--device-pick");
            }
            if s.speculative != r.speculative {
                differ.push("--speculative");
            }
            if s.spec.pass.fused_commit != r.spec.pass.fused_commit {
                differ.push("--fused-commit");
            }
            if s.experts_lead != r.experts_lead {
                differ.push("--experts-lead");
            }
            if s.attn_quad != r.attn_quad {
                differ.push("--attn-quad");
            }
            assert_eq!(
                (s.window, s.sampling, s.p1, s.spec.rows, s.spec.rule, s.spec.pass.fold_packs, s.sampled),
                (r.window, r.sampling, r.p1, r.spec.rows, r.spec.rule, r.spec.pass.fold_packs, r.sampled)
            );
            assert_eq!((s.glue_sums, r.glue_sums), (GlueSums::Chain, GlueSums::Chain));
            for d in &differ {
                assert!(BENCH_DEPARTS.contains(d), "{d} departs on {b:?} {fused} and is not named");
            }
            if (b, fused) == (Build::Cuda, true) {
                assert_eq!(differ, BENCH_DEPARTS.to_vec(), "on CUDA fused every named departure is one");
            }
        }
        // The served values, once: what `llvq serve` runs with nothing given.
        let s = defaults(Door::Serve, Build::Cuda, true);
        assert_eq!(s.spec, ServedSpec::SERVED);
        assert_eq!(s.spec.device_pick, DEVICE_PICK_SERVED);
        assert_eq!((s.speculative, s.attn_q8), (SPECULATIVE_SERVED_ON_CUDA, ATTN_Q8_SERVED_ON_CUDA));
        let none = InkOptions::of(&Asked::default(), Build::Cuda).unwrap();
        assert_eq!(none, InkOptions::default());
        let r = none.resolve(Door::Serve, Build::Cuda, true).unwrap();
        assert_eq!((r.attn_q8, r.p1, r.speculative, r.sampling, r.spec), (s.attn_q8, s.p1, s.speculative, s.sampling, s.spec));
        let bench = InkOptions::of_bench(&Asked::default()).unwrap().resolve(Door::Bench, Build::Cuda, true).unwrap();
        assert_eq!((bench.attn_q8, bench.spec.device_pick, bench.speculative), (false, false, false));
    }

    #[test]
    fn the_bench_reads_its_three_flags_and_refuses_the_servers() {
        let a = Asked { attn_q8: Some("on".into()), device_pick: Some("on".into()), attn_window: Some("narrow".into()), ..Asked::default() };
        let o = InkOptions::of_bench(&a).unwrap();
        assert_eq!((o.attn_q8, o.device_pick, o.window), (Some(true), Some(true), AttnWindow::Narrow));
        assert!(InkOptions::of_bench(&Asked { attn_q8: Some("int8".into()), ..Asked::default() }).unwrap_err().contains("--attn-q8"));
        for a in [
            Asked { speculative: Some("on".into()), ..Asked::default() },
            Asked { p1: Some("five".into()), ..Asked::default() },
            Asked { spec_rule: Some("tuned".into()), ..Asked::default() },
        ] {
            assert!(InkOptions::of_bench(&a).unwrap_err().contains("not of the bench"), "{a:?}");
        }
    }

    /// `inkrun` reads its three shared flags through [`InkOptions::of_bench`] and its fields from the resolved value,
    /// with no default of its own: a default changed in the bench alone fails here.
    #[test]
    fn inkrun_reads_the_shared_options_through_the_one_function() {
        let src = include_str!("../bin/inkrun.rs");
        let call = r#"let ink = InkOptions::of_bench(&Asked { attn_window: take("attn-window"), attn_q8: take("attn-q8"), device_pick: take("device-pick"), fused_commit: take("fused-commit"), fold_packs: take("fold-packs"), rows_max: take("rows-max"), glue_sums: take("glue-sums"), attn_quad: take("attn-quad"), experts_lead: take("experts-lead"), ..Asked::default() })"#;
        assert_eq!(src.matches(call).count(), 1, "inkrun builds its options by one call, verbatim");
        for flag in ["\"attn-window\"", "\"attn-q8\"", "\"device-pick\"", "\"fused-commit\"", "\"fold-packs\"", "\"rows-max\"", "\"glue-sums\"", "\"attn-quad\"", "\"experts-lead\""] {
            assert_eq!(src.matches(&format!("take({flag})")).count(), 1, "{flag} is taken once, in that call");
        }
        for field in ["attn_window_narrow: ink.window_scores,", "attn_q8: ink.attn_q8,", "device_pick: ink.spec.device_pick,", "pass: ink.spec.pass,", "glue_sums: ink.glue_sums,", "attn_quad: ink.attn_quad,", "experts_lead: ink.experts_lead,"] {
            assert_eq!(src.matches(field).count(), 1, "{field}: the field reads the resolved value");
        }
        assert_eq!(src.matches(".resolve(Door::Bench,").count(), 1, "resolved at the bench's door");
    }

    /// `--rows-max` takes 8 or 16 on CUDA; on another build, with the loop off, or with the shared kernels, it is
    /// refused by name. Asked, it reaches the loop's form; not asked, the bound is 8; a sampled answer runs 8 rows.
    #[test]
    fn rows_max_parses_and_is_refused_where_it_cannot_run() {
        let r16 = Asked { rows_max: Some("16".into()), ..Asked::default() };
        let o = InkOptions::of(&r16, Build::Cuda).unwrap();
        assert_eq!(o.rows_max, Some(RowsMax::R16));
        let s = o.spec(Door::Serve);
        assert_eq!((s.pass.rows_max.rows(), s.sampled().pass.rows_max.rows()), (16, 8));
        assert!(o.spec_asked().contains(&"--rows-max"));
        assert_eq!(InkOptions::default().spec(Door::Serve).pass.rows_max, RowsMax::R8);
        for b in [Build::Metal, Build::Cpu] {
            assert!(InkOptions::of(&r16, b).unwrap_err().contains("CUDA only"), "{b:?}");
        }
        let off = Asked { speculative: Some("off".into()), ..r16.clone() };
        assert!(InkOptions::of(&off, Build::Cuda).unwrap_err().contains("--rows-max with --speculative off"));
        let shared = Asked { spec_rows: Some("shared".into()), ..r16.clone() };
        assert!(InkOptions::of(&shared, Build::Cuda).unwrap_err().contains("--spec-rows shared"));
        let shared8 = Asked { spec_rows: Some("shared".into()), rows_max: Some("8".into()), ..Asked::default() };
        assert!(InkOptions::of(&shared8, Build::Cuda).is_ok());
        for v in ["12", "32", "", "sixteen"] {
            let a = Asked { rows_max: Some(v.into()), ..Asked::default() };
            assert!(InkOptions::of(&a, Build::Cuda).unwrap_err().contains("--rows-max"), "{v}");
        }
        assert_eq!(InkOptions::of_bench(&r16).unwrap().rows_max, Some(RowsMax::R16));
        let quad16 = Asked { attn_quad: Some("on".into()), ..r16.clone() };
        assert!(InkOptions::of(&quad16, Build::Cuda).unwrap_err().contains("--attn-quad on with --rows-max 16"));
        let quad16b = Asked { attn_q8: Some("on".into()), ..quad16.clone() };
        assert!(InkOptions::of_bench(&quad16b).unwrap_err().contains("--attn-quad on with --rows-max 16"));
        let lead16 = Asked { experts_lead: Some("on".into()), ..r16.clone() };
        assert!(InkOptions::of(&lead16, Build::Cuda).unwrap_err().contains("--experts-lead on with --rows-max 16"));
        assert!(InkOptions::of_bench(&lead16).unwrap_err().contains("--experts-lead on with --rows-max 16"));
        let line = o.resolve(Door::Serve, Build::Cuda, true).unwrap().line();
        assert!(line.contains("auto rule tuned, commit fused, packs kept, rows max 16, sampled phases off"), "{line}");
    }


    /// `--glue-sums tree` runs on CUDA under the fused stack only, and not beside `--p1`; `chain` is taken anywhere.
    #[test]
    fn the_tree_glue_is_refused_off_cuda_and_beside_phase1() {
        let asked = |g: &str, p1: Option<&str>| Asked { glue_sums: Some(g.into()), p1: p1.map(Into::into), ..Asked::default() };
        assert_eq!(InkOptions::of(&asked("tree", None), Build::Cuda).unwrap().glue_sums, Some(GlueSums::Tree));
        for b in [Build::Metal, Build::Cpu] {
            assert!(InkOptions::of(&asked("tree", None), b).unwrap_err().contains("--glue-sums tree"));
            assert_eq!(InkOptions::of(&asked("chain", None), b).unwrap().glue_sums, Some(GlueSums::Chain));
        }
        assert!(InkOptions::of(&asked("tree", Some("five")), Build::Cuda).unwrap_err().contains("--p1 five"));
        assert!(InkOptions::of(&asked("wide", None), Build::Cuda).unwrap_err().contains("chain or tree"));
        let tree = InkOptions { glue_sums: Some(GlueSums::Tree), ..InkOptions::default() };
        assert!(tree.glue_sums_for(Build::Cuda, false).unwrap_err().contains("stack"));
        assert_eq!(tree.glue_sums_for(Build::Cuda, true), Ok(GlueSums::Tree));
        assert_eq!(InkOptions::default().glue_sums_for(Build::Metal, true), Ok(GlueSums::Chain));
        let bench = InkOptions::of_bench(&Asked { glue_sums: Some("tree".into()), ..Asked::default() }).unwrap();
        assert_eq!(bench.resolve(Door::Bench, Build::Cuda, true).unwrap().glue_sums, GlueSums::Tree);
    }

    fn asked(pairs: &[(&str, &str)]) -> Asked {
        let get = |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string());
        Asked { speculative: get("speculative"), speculative_sampling: get("speculative-sampling"), spec_draft: get("spec-draft"), ..Asked::default() }
    }

    /// `--spec-draft copy-gate` (prereg `inkling-mac-copy-2026-12-14`): accepted on Metal with `--speculative on`
    /// under the fused stack, and refused by name everywhere else; `--speculative on` alone stays refused on Metal
    /// (the head). Each refusal has its one-site mutant in the journal.
    #[test]
    fn the_copy_only_loop_is_metal_s_and_asked_by_name() {
        let copy = [("speculative", "on"), ("spec-draft", "copy-gate")];
        let o = InkOptions::of(&asked(&copy), Build::Metal).unwrap();
        assert_eq!((o.speculative, o.spec_draft), (Some(true), Some(SpecDraft::CopyGate)));
        let r = o.resolve(Door::Serve, Build::Metal, true).unwrap();
        assert_eq!((r.speculative, r.copy_only, r.sampling), (true, true, false), "greedy answers only");
        assert!(r.line().contains("speculative on, copy-gate only (sampled answers off)"), "{}", r.line());
        // The drafter's files are not read: a local file with none serves it.
        assert_eq!(o.speculative_for(Build::Metal, true, false), Ok((true, None)));
        let e = o.speculative_for(Build::Metal, false, true).unwrap_err();
        assert!(e.starts_with("--spec-draft copy-gate") && e.contains("candle"), "{e}");
        // The head on Metal: refused by name, the copy-only form named in the refusal.
        let e = InkOptions::of(&asked(&[("speculative", "on")]), Build::Metal).unwrap_err();
        assert!(e.starts_with("--speculative on") && e.contains("--spec-draft copy-gate") && e.contains("this build is metal"), "{e}");
        for b in [Build::Cuda, Build::Cpu] {
            let e = InkOptions::of(&asked(&copy), b).unwrap_err();
            assert!(e.starts_with("--spec-draft copy-gate") && e.contains(&format!("this build is {}", b.label())), "{e}");
        }
        for pairs in [&[("spec-draft", "copy-gate")][..], &[("speculative", "off"), ("spec-draft", "copy-gate")][..]] {
            let e = InkOptions::of(&asked(pairs), Build::Metal).unwrap_err();
            assert!(e.starts_with("--spec-draft copy-gate") && e.contains("--speculative on"), "{pairs:?}: {e}");
        }
        let e = InkOptions::of(&asked(&[("speculative", "on"), ("spec-draft", "copy-gate"), ("speculative-sampling", "on")]), Build::Metal).unwrap_err();
        assert!(e.starts_with("--speculative-sampling on"), "{e}");
        for bad in ["head", "copy-gate+head", "copy", "copy-follow", "on"] {
            let e = parse_spec_draft(bad).unwrap_err();
            assert!(e.starts_with("--spec-draft") && e.contains(bad), "{bad}: {e}");
        }
        // `none` asks for nothing: every build takes it, the defaults unchanged.
        for b in [Build::Cuda, Build::Metal, Build::Cpu] {
            assert_eq!(InkOptions::of(&asked(&[("spec-draft", "none")]), b).unwrap(), InkOptions::default(), "{b:?}");
        }
        // The bench does not read it.
        assert!(InkOptions::of_bench(&asked(&[("spec-draft", "copy-gate")])).unwrap_err().contains("--spec-draft"));
    }

    /// The copy-only loop's policy: the auto loop under the one rule with a copy gate, copies behind the default
    /// gate, the head never read. The engine's tests drive the same source on the fake model
    /// (`decode::auto::tests::every_source_emits_the_plain_tokens`, `copy-gate`).
    #[test]
    fn the_copy_only_policy_reads_no_head() {
        let crate::decode::Policy::Auto(a, s) = crate::inkling::spec::copy_only_policy() else {
            panic!("the copy-only loop is an auto policy")
        };
        assert_eq!(a, crate::decode::AutoK::TUNED);
        assert!(a.calibration().is_some(), "the bucket rule has no copy gate");
        assert_eq!((s.name(), s.uses_head()), ("copy-gate", false));
        assert_eq!(s.gate, Some(crate::decode::copy::CopyGate::DEFAULT));
    }

    #[test]
    fn the_resolved_line_names_every_choice() {
        let r = InkOptions::default().resolve(Door::Serve, Build::Cuda, true).unwrap();
        assert_eq!(
            r.line(),
            "options: attention window full, attention int8 g64, phase 1 none, speculative on (sampled answers on), rows kernels wide, greedy picks on the card, auto rule tuned, commit fused, packs kept, rows max 8, sampled phases off, sampled head q host, sampled rows p host, sampled draws host, sampled costs the target's, glue sums chain, experts lead, attention kernels four rows a warp"
        );
        let tree = InkOptions { glue_sums: Some(GlueSums::Tree), ..InkOptions::default() };
        assert!(tree.resolve(Door::Serve, Build::Cuda, true).unwrap().line().ends_with(", glue sums tree, experts lead, attention kernels four rows a warp"));
        let m = InkOptions::default().resolve(Door::Serve, Build::Metal, true).unwrap();
        assert!(m.line().contains("attention BF16") && m.line().contains("speculative off"), "{}", m.line());
        let q = InkOptions { attn_quad: Some(false), ..InkOptions::default() }.resolve(Door::Serve, Build::Cuda, true).unwrap();
        assert_eq!(format!("{}, attention kernels four rows a warp", q.line()), r.line());
    }

    /// `--attn-quad on` is refused where it cannot act as built (another build, BF16 attention, folded packs), by
    /// name, and passes on CUDA with the int8 attention. Not named, it is served on CUDA under the fused stack
    /// (2026-12-14), off at the bench, off beside `--attn-q8 off`, `--rows-max 16` and `--fold-packs on`, and a BF16
    /// load never runs it.
    #[test]
    fn the_quad_lever_is_refused_where_it_cannot_act() {
        let on = |extra: &[(&str, &str)]| {
            let mut a = Asked { attn_quad: Some("on".into()), ..Asked::default() };
            for (k, v) in extra {
                match *k {
                    "attn-q8" => a.attn_q8 = Some(v.to_string()),
                    "fold-packs" => a.fold_packs = Some(v.to_string()),
                    _ => unreachable!(),
                }
            }
            a
        };
        assert!(InkOptions::of(&on(&[]), Build::Metal).unwrap_err().starts_with("--attn-quad on"));
        assert!(InkOptions::of(&on(&[("attn-q8", "off")]), Build::Cuda).unwrap_err().contains("--attn-q8 off"));
        assert!(InkOptions::of(&on(&[("fold-packs", "on")]), Build::Cuda).unwrap_err().contains("--fold-packs on"));
        assert!(InkOptions::of_bench(&on(&[("fold-packs", "on")])).unwrap_err().contains("--fold-packs on"));
        assert!(parse_attn_quad("yes").unwrap_err().contains("--attn-quad"));
        let o = InkOptions::of(&on(&[]), Build::Cuda).unwrap();
        assert!(o.resolve(Door::Serve, Build::Cuda, true).unwrap().attn_quad);
        // asked on a load that reads BF16 (the candle stack): refused at load, by name
        assert!(o.resolve(Door::Serve, Build::Cuda, false).unwrap_err().contains("reads BF16"));
        assert!(InkOptions::default().resolve(Door::Serve, Build::Cuda, true).unwrap().attn_quad, "served");
        assert!(!InkOptions::default().resolve(Door::Bench, Build::Cuda, true).unwrap().attn_quad, "bench");
        for (b, fused) in [(Build::Cuda, false), (Build::Metal, true), (Build::Cpu, false)] {
            assert!(!InkOptions::default().resolve(Door::Serve, b, fused).unwrap().attn_quad, "{b:?} {fused}");
        }
        for (k, v) in [("attn-q8", "off"), ("rows-max", "16"), ("fold-packs", "on")] {
            let mut a = Asked::default();
            match k {
                "attn-q8" => a.attn_q8 = Some(v.into()),
                "rows-max" => a.rows_max = Some(v.into()),
                _ => a.fold_packs = Some(v.into()),
            }
            let r = InkOptions::of(&a, Build::Cuda).unwrap().resolve(Door::Serve, Build::Cuda, true).unwrap();
            assert!(!r.attn_quad, "--{k} {v}");
        }
        let off = Asked { attn_quad: Some("off".into()), ..Asked::default() };
        assert!(!InkOptions::of(&off, Build::Cuda).unwrap().resolve(Door::Serve, Build::Cuda, true).unwrap().attn_quad);
    }

    /// Speculative sampling's four options: off or the card's table by default, parsed by name, refused off CUDA, with the loop off and
    /// with sampled answers one token a step, and named in the resolved line and among the loop's options.
    #[test]
    fn the_sampled_levers_are_off_by_default_and_refused_where_they_cannot_run() {
        let none = InkOptions::of(&Asked::default(), Build::Cuda).unwrap();
        assert_eq!(none.sampled(), SampledCard::default());
        assert_eq!(SampledCard::default(), SampledCard { phases: false, head_q: CardMode::Host, row_p: CardMode::Host, draw: CardMode::Host, costs: None });
        let a = Asked {
            sampled_phases: Some("on".into()),
            sampled_head_q: Some("card".into()),
            sampled_row_p: Some("check".into()),
            sampled_draw: Some("card".into()),
            ..Asked::default()
        };
        let o = InkOptions::of(&a, Build::Cuda).unwrap();
        assert_eq!(o.sampled(), SampledCard { phases: true, head_q: CardMode::Card, row_p: CardMode::Check, draw: CardMode::Card, costs: None });
        let r = o.resolve(Door::Serve, Build::Cuda, true).unwrap();
        assert!(r.line().ends_with("sampled phases on, sampled head q card, sampled rows p check, sampled draws card, sampled costs the target's, glue sums chain, experts lead, attention kernels four rows a warp"), "{}", r.line());
        let c = Asked { sampled_costs: Some("1.3,1.5,1.6,1.8,2,2.2,2.4,0.14".into()), ..Asked::default() };
        assert_eq!(o.spec_asked(), vec!["--sampled-phases", "--sampled-head-q", "--sampled-row-p", "--sampled-draw"]);
        let o = InkOptions::of(&c, Build::Cuda).unwrap();
        assert_eq!(o.sampled().costs, Some([1300, 1500, 1600, 1800, 2000, 2200, 2400, 140]));
        let t = o.sampled().cost_table().unwrap();
        assert_eq!((t.rows.len(), t.rows[1], t.rows[8], t.draft), (9, 1.0, 2.4, 0.14));
        assert!(o.resolve(Door::Serve, Build::Cuda, true).unwrap().line().ends_with("sampled costs 1.300,1.500,1.600,1.800,2.000,2.200,2.400,0.140, glue sums chain, experts lead, attention kernels four rows a warp"));
        for bad in ["1.3,1.5", "1.3,1.2,1.6,1.8,2,2.2,2.4,0.1", "1.3,1.5,1.6,1.8,2,2.2,nan,0.1", "1.3,1.5,1.6,1.8,2,2.2,2.4,-1", "a"] {
            let a = Asked { sampled_costs: Some(bad.into()), ..Asked::default() };
            assert!(InkOptions::of(&a, Build::Cuda).unwrap_err().contains("--sampled-costs"), "{bad}");
        }
        assert_eq!(o.spec_asked(), vec!["--sampled-costs"]);
        let card = InkOptions::of(&Asked { sampled_costs: Some("card".into()), ..Asked::default() }, Build::Cuda).unwrap();
        assert_eq!((card.sampled().costs, card.spec_asked()), (None, vec!["--sampled-costs"]));
        for (flag, a) in [
            ("--sampled-phases", Asked { sampled_phases: Some("yes".into()), ..Asked::default() }),
            ("--sampled-head-q", Asked { sampled_head_q: Some("gpu".into()), ..Asked::default() }),
            ("--sampled-row-p", Asked { sampled_row_p: Some("Card".into()), ..Asked::default() }),
            ("--sampled-draw", Asked { sampled_draw: Some("gpu".into()), ..Asked::default() }),
        ] {
            assert!(InkOptions::of(&a, Build::Cuda).unwrap_err().contains(flag), "{flag}");
        }
        let one = |k: &str| match k {
            "phases" => Asked { sampled_phases: Some("off".into()), ..Asked::default() },
            "head" => Asked { sampled_head_q: Some("host".into()), ..Asked::default() },
            "costs" => Asked { sampled_costs: Some("1.3,1.5,1.6,1.8,2,2.2,2.4,0.14".into()), ..Asked::default() },
            "draw" => Asked { sampled_draw: Some("host".into()), ..Asked::default() },
            _ => Asked { sampled_row_p: Some("host".into()), ..Asked::default() },
        };
        for k in ["phases", "head", "rows", "draw", "costs"] {
            assert!(InkOptions::of(&one(k), Build::Metal).unwrap_err().contains("CUDA only"), "{k}");
            let off = Asked { speculative: Some("off".into()), ..one(k) };
            assert!(InkOptions::of(&off, Build::Cuda).unwrap_err().contains("--speculative off"), "{k}");
            let plain = Asked { speculative_sampling: Some("off".into()), ..one(k) };
            assert!(InkOptions::of(&plain, Build::Cuda).unwrap_err().contains("--speculative-sampling off"), "{k}");
            assert!(InkOptions::of_bench(&one(k)).unwrap_err().contains("not of the bench"), "{k}");
        }
        assert_eq!(InkOptions::default().resolve(Door::Bench, Build::Cuda, true).unwrap().sampled, SampledCard::default());
    }

    /// `--experts-lead`: served on CUDA under the fused stack unless named off (2026-12-14), off at the bench, off
    /// by default beside `--rows-max 16` and the shared rows, refused when asked on a build or a stack without the
    /// lead kernels or beside the shared rows form, and never a contradiction of `--speculative off`.
    #[test]
    fn the_lead_lever_is_off_unless_asked_and_refused_where_it_cannot_run() {
        let on = Asked { experts_lead: Some("on".into()), ..Asked::default() };
        assert!(InkOptions::default().resolve(Door::Serve, Build::Cuda, true).unwrap().experts_lead, "served");
        assert!(!InkOptions::default().resolve(Door::Bench, Build::Cuda, true).unwrap().experts_lead, "bench");
        for b in [Build::Metal, Build::Cpu] {
            assert!(!InkOptions::default().resolve(Door::Serve, b, true).unwrap().experts_lead, "{b:?}");
        }
        assert!(!InkOptions::default().resolve(Door::Serve, Build::Cuda, false).unwrap().experts_lead, "candle stack");
        let off_named = Asked { experts_lead: Some("off".into()), ..Asked::default() };
        assert!(!InkOptions::of(&off_named, Build::Cuda).unwrap().resolve(Door::Serve, Build::Cuda, true).unwrap().experts_lead);
        for a in [Asked { rows_max: Some("16".into()), ..Asked::default() }, Asked { spec_rows: Some("shared".into()), ..Asked::default() }] {
            let r = InkOptions::of(&a, Build::Cuda).unwrap().resolve(Door::Serve, Build::Cuda, true).unwrap();
            assert!(!r.experts_lead, "{a:?}");
        }
        let o = InkOptions::of(&on, Build::Cuda).unwrap();
        assert!(o.resolve(Door::Serve, Build::Cuda, true).unwrap().experts_lead);
        assert!(o.resolve(Door::Serve, Build::Cuda, true).unwrap().line().ends_with("experts lead, attention kernels four rows a warp"));
        assert!(o.resolve(Door::Serve, Build::Cuda, false).unwrap_err().contains("--experts-lead on"));
        assert!(InkOptions::of(&on, Build::Metal).unwrap_err().contains("--experts-lead on"));
        let off = Asked { speculative: Some("off".into()), ..on.clone() };
        assert_eq!(InkOptions::of(&off, Build::Cuda).unwrap().experts_lead, Some(true));
        let shared = Asked { spec_rows: Some("shared".into()), ..on.clone() };
        assert!(InkOptions::of(&shared, Build::Cuda).unwrap_err().contains("--spec-rows shared"));
        assert!(parse_experts_lead("yes").unwrap_err().contains("--experts-lead"));
        assert_eq!(InkOptions::of_bench(&on).unwrap().experts_lead, Some(true));
    }
}
