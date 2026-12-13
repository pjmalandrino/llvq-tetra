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

use super::{PassLevers, ServedSpec, SpecRows, SpecRule};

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
/// when the option is not given. Off: the lever is built and proved bit for bit on the host
/// (`docs/plan-noyau-attention-2026-12-13.md`), not yet measured on a card.
pub const ATTN_QUAD_SERVED: bool = false;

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
    pub attn_quad: bool,
}

/// The options [`defaults`] gives the bench another default than the server, by flag: `inkrun` runs BF16 attention
/// and host picks unless named, as every bench figure before 2026-12-13 did, and decodes speculatively only under
/// `--spec`. `docs/inkrun.md` names the same three.
pub const BENCH_DEPARTS: [&str; 3] = ["--attn-q8", "--device-pick", "--speculative"];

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
        attn_quad: cuda_fused && ATTN_QUAD_SERVED,
    };
    match door {
        Door::Serve => served,
        Door::Bench => Defaults {
            speculative: false,
            attn_q8: false,
            spec: ServedSpec { device_pick: false, ..served.spec },
            ..served
        },
    }
}

/// One row of the options table of `llvq-runtime/README.md`: the flag, its values, its default as the README says
/// it. The first value in backticks of the default is what [`defaults`] gives on CUDA under the fused stack.
pub const SERVE_OPTIONS: [(&str, &str, &str); 11] = [
    ("--speculative", "`on`, `off`", "`on` where the load can (CUDA, fused stack, a drafter named), else the plain loop, named in the log"),
    ("--speculative-sampling", "`on`, `off`", "`on`, where the speculative loop is on"),
    ("--spec-rows", "`wide`, `shared`", "`wide` (`SpecRows::SERVED`)"),
    ("--device-pick", "`on`, `off`", "`on` (`DEVICE_PICK_SERVED`)"),
    ("--spec-rule", "`tuned`, `steady`", "`tuned` (`SpecRule::SERVED`)"),
    ("--attn-q8", "`on`, `off`", "`on` on CUDA under the fused stack, `off` (BF16) on every other load"),
    ("--p1", "`none`, `five`", "`none`"),
    ("--attn-window", "`full`, `narrow`", "`full`; hidden, `narrow` on Metal under the fused stack only"),
    ("--fused-commit", "`on`, `off`", "`off` (`PassLevers::OFF`)"),
    ("--fold-packs", "`on`, `off`", "`off` (`PassLevers::OFF`)"),
    ("--attn-quad", "`on`, `off`", "`off` (`ATTN_QUAD_SERVED`); CUDA, int8 attention, packs kept"),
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
    pub attn_quad: Option<String>,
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
    pub attn_quad: Option<bool>,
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
        on_cuda(spec == Some(true), "--speculative on: the rows step runs on CUDA only")?;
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
        let attn_quad = parse(&a.attn_quad, parse_attn_quad)?;
        on_cuda(attn_quad == Some(true), "--attn-quad on: the four-rows-a-warp kernels are CUDA's")?;
        quad_with(attn_quad, attn_q8, fold_packs)?;
        Ok(InkOptions { window, speculative: spec, sampling, attn_q8, p1, spec_rows, device_pick, spec_rule, fused_commit, fold_packs, attn_quad })
    }

    /// The options `inkrun` shares with the server, by the same parsers: `--attn-window`, `--attn-q8`,
    /// `--device-pick`, and the pass levers (`--fused-commit`, `--fold-packs`). The bench's other forms of `--p1` and `--spec-moe` are its own, and no build is refused
    /// here: `--attn-q8 on` under `--attn candle` is the Mac's measurement switch, and `inkrun` refuses its own
    /// combinations of modes. Any other field asked is refused: the bench does not read it.
    pub fn of_bench(a: &Asked) -> Result<InkOptions, String> {
        let foreign = [
            ("--speculative", &a.speculative),
            ("--speculative-sampling", &a.speculative_sampling),
            ("--p1", &a.p1),
            ("--spec-rows", &a.spec_rows),
            ("--spec-rule", &a.spec_rule),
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
            attn_quad: parse(&a.attn_quad, parse_attn_quad)?,
            ..InkOptions::default()
        };
        quad_with(o.attn_quad, o.attn_q8, o.fold_packs)?;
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
        v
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
    /// int8 attention is read, else off.
    pub fn attn_quad_for(&self, door: Door, build: Build, fused: bool, attn_q8: bool) -> Result<bool, String> {
        match self.attn_quad {
            Some(true) if attn_q8 => Ok(true),
            Some(true) => Err(format!(
                "--attn-quad on: the four-rows-a-warp kernels read the int8 attention, and this load reads BF16 ({}, stack {})",
                build.label(),
                stack_name(build, fused)
            )),
            Some(false) => Ok(false),
            None => Ok(attn_q8 && defaults(door, build, fused).attn_quad),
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

    /// Whether a load decodes greedy answers speculatively, and the line its log prints when the default could not
    /// be served. Asked `on`, a load that cannot is refused by name; asked `off`, the plain loop; not asked, the
    /// default where the load can, and otherwise the plain loop with the reason named (on CUDA, where the default
    /// would have served it), never in silence. `drafter`: whether the local file names the drafter's files.
    pub fn speculative_for(&self, build: Build, fused: bool, drafter: bool) -> Result<(bool, Option<String>), String> {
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
                sampling: self.sampling_on(),
                spec: self.spec(door),
            },
            Door::Bench => Resolved {
                window: self.window,
                window_scores: self.window == AttnWindow::Narrow,
                attn_q8: self.attn_q8.unwrap_or(d.attn_q8),
                attn_quad: self.attn_quad.unwrap_or(d.attn_quad),
                p1: self.p1,
                speculative: self.speculative.unwrap_or(d.speculative),
                sampling: self.sampling.unwrap_or(d.sampling),
                spec: self.spec(door),
            },
        })
    }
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

/// `--attn-quad on` refused by name where it cannot act as measured: with `--attn-q8 off` (it reads the int8 form)
/// and with `--fold-packs on` (it keeps the packs of the wide rows; the two are not built together).
fn quad_with(quad: Option<bool>, attn_q8: Option<bool>, fold_packs: Option<bool>) -> Result<(), String> {
    if quad != Some(true) {
        return Ok(());
    }
    if attn_q8 == Some(false) {
        return Err("--attn-quad on with --attn-q8 off: the four-rows-a-warp kernels read the int8 attention".into());
    }
    if fold_packs == Some(true) {
        return Err("--attn-quad on with --fold-packs on: the four-rows-a-warp rows read packed rows, the two are not built together".into());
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
/// `kept`.
pub fn commit_label(p: PassLevers) -> String {
    format!("{}, packs {}", if p.fused_commit { "fused" } else { "per ring" }, if p.fold_packs { "folded" } else { "kept" })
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
    pub spec: ServedSpec,
}

impl Resolved {
    /// The resolved form in one line, as each door prints it before its load.
    pub fn line(&self) -> String {
        let onoff = |b: bool| if b { "on" } else { "off" };
        format!(
            "options: attention window {}, attention {}, phase 1 {}, speculative {} (sampled answers {}), rows kernels {}, greedy picks {}, auto rule {}, commit {}",
            self.window.label(),
            if self.attn_q8 { "int8 g64" } else { "BF16" },
            p1_label(self.p1),
            onoff(self.speculative),
            onoff(self.sampling),
            self.spec.rows.name(),
            if self.spec.device_pick { "on the card" } else { "on the host" },
            self.spec.rule.name(),
            commit_label(self.spec.pass)
        ) + quad_label(self.attn_quad)
    }

    /// The bench's line: the three options it shares with the server (`inkrun`'s speculative arms are chosen by its
    /// `--spec` flags, not here).
    pub fn bench_line(&self) -> String {
        format!(
            "options shared with llvq serve: attention window {}, attention {}, greedy picks of the spec arms {}, commit {}",
            self.window.label(),
            if self.attn_q8 { "int8 g64" } else { "BF16" },
            if self.spec.device_pick { "on the card" } else { "on the host" },
            commit_label(self.spec.pass)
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
                    "--attn-q8" => parse_attn_q8(v).is_ok(),
                    "--p1" => parse_p1(v).is_ok(),
                    "--attn-window" => parse_attn_window(v).is_ok(),
                    "--fused-commit" => parse_fused_commit(v).is_ok(),
                    "--fold-packs" => parse_fold_packs(v).is_ok(),
                    "--attn-quad" => parse_attn_quad(v).is_ok(),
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
                "--attn-q8" => onoff(d.attn_q8).to_string(),
                "--p1" => p1_label(d.p1),
                "--attn-window" => d.window.label().to_string(),
                "--fused-commit" => onoff(d.spec.pass.fused_commit).to_string(),
                "--fold-packs" => onoff(d.spec.pass.fold_packs).to_string(),
                "--attn-quad" => onoff(d.attn_quad).to_string(),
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
            assert_eq!((s.window, s.sampling, s.p1, s.spec.rows, s.spec.rule, s.spec.pass, s.attn_quad), (r.window, r.sampling, r.p1, r.spec.rows, r.spec.rule, r.spec.pass, r.attn_quad));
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
        let call = r#"let ink = InkOptions::of_bench(&Asked { attn_window: take("attn-window"), attn_q8: take("attn-q8"), device_pick: take("device-pick"), fused_commit: take("fused-commit"), fold_packs: take("fold-packs"), attn_quad: take("attn-quad"), ..Asked::default() })"#;
        assert_eq!(src.matches(call).count(), 1, "inkrun builds its options by one call, verbatim");
        for flag in ["\"attn-window\"", "\"attn-q8\"", "\"device-pick\"", "\"fused-commit\"", "\"fold-packs\"", "\"attn-quad\""] {
            assert_eq!(src.matches(&format!("take({flag})")).count(), 1, "{flag} is taken once, in that call");
        }
        for field in ["attn_window_narrow: ink.window_scores,", "attn_q8: ink.attn_q8,", "device_pick: ink.spec.device_pick,", "pass: ink.spec.pass,", "attn_quad: ink.attn_quad,"] {
            assert_eq!(src.matches(field).count(), 1, "{field}: the field reads the resolved value");
        }
        assert_eq!(src.matches(".resolve(Door::Bench,").count(), 1, "resolved at the bench's door");
    }

    #[test]
    fn the_resolved_line_names_every_choice() {
        let r = InkOptions::default().resolve(Door::Serve, Build::Cuda, true).unwrap();
        assert_eq!(
            r.line(),
            "options: attention window full, attention int8 g64, phase 1 none, speculative on (sampled answers on), rows kernels wide, greedy picks on the card, auto rule tuned, commit per ring, packs kept"
        );
        let m = InkOptions::default().resolve(Door::Serve, Build::Metal, true).unwrap();
        assert!(m.line().contains("attention BF16") && m.line().contains("speculative off"), "{}", m.line());
        let q = InkOptions { attn_quad: Some(true), ..InkOptions::default() }.resolve(Door::Serve, Build::Cuda, true).unwrap();
        assert_eq!(q.line(), format!("{}, attention kernels four rows a warp", r.line()));
    }

    /// `--attn-quad on` is refused where it cannot act as built (another build, BF16 attention, folded packs), by
    /// name, and passes on CUDA with the int8 attention; off is the default everywhere, and a BF16 load never runs it.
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
        for (b, fused) in [(Build::Cuda, true), (Build::Cuda, false), (Build::Metal, true), (Build::Cpu, false)] {
            assert!(!InkOptions::default().resolve(Door::Serve, b, fused).unwrap().attn_quad, "{b:?} {fused}");
        }
    }
}
