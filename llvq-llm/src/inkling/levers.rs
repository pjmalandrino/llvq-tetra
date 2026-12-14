//! The levers of the CUDA path of one Inkling model, as one configuration value (audit S8,
//! `docs/archive/audit-code-2026-12-12.md`). Seven process-wide switches became the fields of [`Levers`]: the rows
//! kernels (`ROWS_WIDE`, `ROWS_SHARED`, `ROWS_LEVERS` of `fused_cuda`, `UNION` of `fused_cuda::moe_rows`), the int8
//! attention read with both forms held (`attn_q8::ON`), the phase 1 mask (`p1::MASK`) and the kernel census
//! (`KERNEL_PROFILE`). The model owns one ([`super::Inkling::levers`]), built from the command line or a served
//! config, and hands it down to every call that chooses a kernel: two models in one process never share it.
//!
//! The Mac half has the same shape (`layers::phases::Switches`, commit 7a7540f2): names resolved once into booleans,
//! a dispatch site reads a field. Every default is the served path: [`Levers::SERVED`] is all off.
//!
//! The choices themselves are the functions below, so a host test pins what each configuration selects
//! ([`tests::every_job_configuration_selects_what_it_selected_before`] against `levers_recorded.rs`, recorded
//! before the change).

use super::p1;
use crate::decode::card::CardMode;
use crate::decode::AutoK;
use crate::fused::MoeRowsPath;

/// The kernels of a rows pass (stage fT, `Inkling::forward_rows`), each the same bits as the default on its host
/// replay. All off by default; `shared` and `once` act only under `wide`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RowsLevers {
    /// The wide kernels: the routed experts two output rows a warp over every slot (`moe_slots_wide`), the dense
    /// attention on packed rows and 16-byte loads (`ad_*_rows_w`, `ad_*_rows_q8w`), the router a warp a row and
    /// expert, the int4 head in one launch for the rows (`tv_emb_q4_xf_rows`).
    pub wide: bool,
    /// Under `wide`, each expert of the rows' union read and decoded once for every slot naming it
    /// (`moe_shared_wide`).
    pub shared: bool,
    /// Each expert of the rows' union read once (`moe_union_*`), whatever `wide` says.
    pub union: bool,
    /// Under `wide` with the int8 attention, the dequantize-once forms (`ad_products_rows_q8d`, `ad_out_rows_q8d`);
    /// with phase 1 `rotreg` on, the experts' down rotation of the rows through `moe_rot_p1` in registers.
    pub once: bool,
}

/// The levers of a whole rows pass beyond its kernels (`proofs/preregistration-inkling-pass-2026-12-13.md`): each
/// meant to keep every bit of the pass. The server runs [`PassLevers::SERVED`]; every other door runs [`PassLevers::OFF`]
/// unless a flag names them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PassLevers {
    /// The commit of a pass in one launch (`kernels/ink_commit.cu`, [`super::commit_cuda`]) in place of a launch a
    /// ring (`ad_kv_commit`, `glue_ring_commit`): the same copies.
    pub fused_commit: bool,
    /// The two pack launches of the wide attention rows folded away (lead D): the input read in place when it starts
    /// on 16 bytes, the gate product formed inside the output projection (`kernels/ink_attn_rows_fold.cu`). The same
    /// values at every step, the pack kept where a buffer is off 16 bytes.
    pub fold_packs: bool,
    /// The most rows a pass verifies ([`RowsMax`], `--rows-max`): 8, the measured bound, or 16, a pass of 9 to 16
    /// rows running the 16-row units (`inkling::rows16`). A pass of 8 rows or fewer runs the 8-row units either way.
    pub rows_max: RowsMax,
}

impl PassLevers {
    /// Every pass lever off: the pass as measured before 2026-12-13.
    pub const OFF: PassLevers = PassLevers { fused_commit: false, fold_packs: false, rows_max: RowsMax::R8 };
    /// What the server runs when no option is given: the fused commit, kept by its prereg's rule on the L40S
    /// (x1.027 to x1.043, `docs/mesures/inkling-pass-2026-12-13.txt`, D19); the folded packs off, dropped by the same
    /// rule (x0.971 to x0.997 over it, D20); eight rows a pass, the bound measured.
    pub const SERVED: PassLevers = PassLevers { fused_commit: true, fold_packs: false, rows_max: RowsMax::R8 };
}

/// The rows bound of a pass (`llvq serve --rows-max`, `inkrun --rows-max`). Each row of a pass of either bound is the
/// one-row step's, bit for bit (host replays of the 16-row units against n one-row steps); the bound changes how
/// many drafts one pass may verify, so the passes, not the tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RowsMax {
    /// Eight rows a pass: [`super::ROWS_MAX`], the bound every figure before 2026-12-13 ran.
    #[default]
    R8,
    /// Sixteen rows a pass: [`crate::fused::ROWS16`]. Only the wide rows kernels take it (`moe_rows_fit`).
    R16,
}

impl RowsMax {
    /// The rows a pass may hold.
    pub const fn rows(self) -> usize {
        match self {
            RowsMax::R8 => super::ROWS_MAX,
            RowsMax::R16 => crate::fused::ROWS16,
        }
    }

    /// `8` or `16`, as the option names it.
    pub fn name(self) -> &'static str {
        match self {
            RowsMax::R8 => "8",
            RowsMax::R16 => "16",
        }
    }

    /// The bound named `v`, else `None`.
    pub fn parse(v: &str) -> Option<RowsMax> {
        match v {
            "8" => Some(RowsMax::R8),
            "16" => Some(RowsMax::R16),
            _ => None,
        }
    }
}

/// One model's CUDA levers. [`Levers::SERVED`] is the served path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Levers {
    pub rows: RowsLevers,
    /// With both attention forms held (`attn_q8::Q8Mode::Both`), read the int8 one. A layer holding one form reads
    /// it whatever this says.
    pub attn_q8: bool,
    /// The phase 1 mask ([`p1`]); 0 is the served path.
    pub p1: u32,
    /// Time every kernel on its own ([`crate::kernel_profile`]): a census, not a step's time.
    pub kernel_profile: bool,
    /// Pick greedy tokens on the card (`kernels/ink_pick.cu`, [`super::pick_cuda`]): one u32 a row read back
    /// instead of the row. The same tokens; off by default.
    pub device_pick: bool,
    /// The levers of a whole rows pass ([`PassLevers`]); all off by default.
    pub pass: PassLevers,
    /// Sampled answers: the head's `q` drawn on the card (`kernels/ink_headq.cu`, `hq_draw`), 40 bytes read back a
    /// draft instead of a row; `Check` also reads the weights and replays the draw on the host. Another `q`, so
    /// another draft for a seed, the same distribution of the tokens. Off (`Host`) by default.
    pub sampled_head_q: crate::decode::card::CardMode,
    /// Sampled answers: the acceptance tests decided from the card's statistics of the drafted rows (`hq_rowstats`)
    /// where their bounds decide them, at `top_p >= 1`; the same tokens for a seed. `Check` reads every row and
    /// refuses a decision of the bounds the host does not make. Off (`Host`) by default.
    pub sampled_row_p: crate::decode::card::CardMode,
    /// Sampled answers: each pass's tests and its one draw on the card's integer `p` (`kernels/ink_sampdraw.cu`,
    /// `sd_pstats`, `sd_draw`), no row of logits read back; at `top_p < 1`, or with a draft whose `q` is not the
    /// card's, the pass runs the host path by name. The same distribution, another answer for a seed than the host
    /// path's; one answer a seed. `Check` reads the card's weights back and replays every statistic and draw on the
    /// host. Off (`Host`) by default.
    pub sampled_draw: crate::decode::card::CardMode,
    /// The glue's sums as fixed trees over a block of 256 threads (`kernels/ink_glue_tree.cu`, `--glue-sums tree`):
    /// the router, the message gates, the block residual attention and its norms of one-row visits and of rows
    /// passes alike. CLASS B: another order of float additions, so other logits than the served chain order; a rows
    /// pass under it still gives the plain step of the same setting, bit for bit (`llvq-cuda/tests/
    /// ink_liaison_matches_twin.rs`). Dropped on the L4 (D26): `inkrun`'s measurement mode, which `llvq serve`
    /// refuses (`options::TREE_NOT_SERVED`).
    pub glue_tree: bool,
    /// With the int8 attention read, its kernels four weight rows a warp (`kernels/ink_attn_quad.cu`,
    /// `docs/plan-noyau-attention-2026-12-13.md`): the one-row step and, under `wide`, the rows of a pass. The same
    /// bits as today's int8 kernels (`llvq-cuda/tests/ink_attn_quad_matches_q8.rs`). Off in [`Levers::SERVED`];
    /// `llvq serve` turns it on where the int8 attention is read (`options::ATTN_QUAD_SERVED`). Under it the packs of
    /// the wide rows stay whatever `pass.fold_packs` says.
    pub attn_quad: bool,
    /// The routed experts with each expert decoded once for the slots naming it
    /// (`docs/plan-noyau-experts-2026-12-14.md`): the one-row step's gate/up and down on the wide kernels
    /// (`moe_slots_wide`, `moe_union_combine`), and, under `wide` without `shared` or `union`, a rows pass of two
    /// to eight rows on the lead kernels (`kernels/moe_lead.cu`). The same bits as today's kernels
    /// (`llvq-cuda/tests/ink_rows_matches_served.rs`, command `L`). Off in [`Levers::SERVED`]; `llvq serve` turns it
    /// on where it can (`options::EXPERTS_LEAD_SERVED`).
    pub experts_lead: bool,
}

/// The order of the glue's sums when `--glue-sums` is not given: the served chain order.
pub const GLUE_SUMS_SERVED: GlueSums = GlueSums::Chain;

/// The order of the glue's sums (`--glue-sums`): the served kernels of `ink_glue.cu`, or the tree kernels of
/// `ink_glue_tree.cu` ([`Levers::glue_tree`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlueSums {
    #[default]
    Chain,
    Tree,
}

impl GlueSums {
    /// `chain` or `tree`, as the option names it.
    pub fn name(self) -> &'static str {
        match self {
            GlueSums::Chain => "chain",
            GlueSums::Tree => "tree",
        }
    }

    /// The order named `v`, else `None`.
    pub fn parse(v: &str) -> Option<GlueSums> {
        match v {
            "chain" => Some(GlueSums::Chain),
            "tree" => Some(GlueSums::Tree),
            _ => None,
        }
    }

    /// Whether it is the tree order.
    pub fn tree(self) -> bool {
        self == GlueSums::Tree
    }
}

/// The int8 g64 or BF16 form, and the kernels, of the dense attention of a rows pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnRowsForm {
    Plain,
    Wide,
    Q8,
    Q8Wide,
    Q8Once,
    /// The int8 rows four weight rows a warp (lever `attn_quad`), on packed rows.
    Q8Quad,
}

impl AttnRowsForm {
    /// `(products, out)` kernels, and whether the rows are packed first (`ad_pack_rows`).
    pub fn kernels(self) -> (&'static str, &'static str, bool) {
        match self {
            AttnRowsForm::Plain => ("ad_products_rows", "ad_out_rows", false),
            AttnRowsForm::Wide => ("ad_products_rows_w", "ad_out_rows_w", true),
            AttnRowsForm::Q8 => ("ad_products_rows_q8", "ad_out_rows_q8", false),
            AttnRowsForm::Q8Wide => ("ad_products_rows_q8w", "ad_out_rows_q8w", true),
            AttnRowsForm::Q8Once => ("ad_products_rows_q8d", "ad_out_rows_q8d", true),
            AttnRowsForm::Q8Quad => ("ad_products_rows_q8q", "ad_out_rows_q8q", true),
        }
    }
}

impl Levers {
    /// Rows a launch of the int4 head may take (`OutputProjection::project_rows`): 1 without the wide rows kernels,
    /// else the pass's bound, 8, or 16 under `--rows-max 16`.
    pub fn head_launch_rows(&self) -> usize {
        if self.rows.wide {
            self.pass.rows_max.rows()
        } else {
            1
        }
    }

    /// Every lever off: the model's path outside the served options. `llvq serve` turns some on where it can
    /// (`inkling::options::defaults`: the int8 attention, its quad kernels, the experts lead; the speculative loop's
    /// form, [`ServedSpec::SERVED`], with the device pick and the fused commit), so this is not the served form of
    /// every load.
    pub const SERVED: Levers =
        Levers {
            rows: RowsLevers { wide: false, shared: false, union: false, once: false },
            attn_q8: false,
            p1: 0,
            kernel_profile: false,
            device_pick: false,
            pass: PassLevers::OFF,
            sampled_head_q: CardMode::Host,
            sampled_row_p: CardMode::Host,
            sampled_draw: CardMode::Host,
            glue_tree: false,
            attn_quad: false,
            experts_lead: false,
        };

    /// Whether phase 1 lever `bit` is on.
    pub fn p1_on(&self, bit: u32) -> bool {
        self.p1 & bit != 0
    }

    /// How a rows pass reads the routed experts: the union first, then shared under wide, then the lead kernels
    /// under wide with `experts_lead`, then wide.
    pub fn moe_rows_path(&self) -> MoeRowsPath {
        let r = self.rows;
        if r.union {
            MoeRowsPath::Union
        } else if r.wide && r.shared {
            MoeRowsPath::Shared
        } else if r.wide && self.experts_lead {
            MoeRowsPath::Lead
        } else if r.wide {
            MoeRowsPath::Wide
        } else {
            MoeRowsPath::Slots
        }
    }

    /// The one-row step's gate/up and down kernels (`experts_lead`: the wide kernels and the combine).
    pub fn moe_one_row_kernels(&self) -> &'static str {
        if self.experts_lead {
            "moe_slots_wide moe_union_combine"
        } else {
            "moe_tetra_gu moe_tetra_down"
        }
    }

    /// Whether a rows pass rotates the experts' down inputs through `moe_rot_p1` (rows levers and `rotreg`).
    pub fn moe_rows_down_p1(&self) -> bool {
        self.rows.once && self.p1_on(p1::ROTREG)
    }

    /// The dense attention of a rows pass, `q8` whether the layer reads its int8 form. `attn_quad` acts under `wide`
    /// on the int8 form, before `once`.
    pub fn attn_rows_form(&self, q8: bool) -> AttnRowsForm {
        match (self.rows.wide, q8, self.attn_quad, self.rows.once) {
            (false, false, _, _) => AttnRowsForm::Plain,
            (false, true, _, _) => AttnRowsForm::Q8,
            (true, false, _, _) => AttnRowsForm::Wide,
            (true, true, true, _) => AttnRowsForm::Q8Quad,
            (true, true, false, false) => AttnRowsForm::Q8Wide,
            (true, true, false, true) => AttnRowsForm::Q8Once,
        }
    }

    /// The one-row dense attention's kernels, `q8` whether the layer reads its int8 form.
    pub fn attn_kernels(&self, q8: bool) -> (&'static str, &'static str) {
        match (q8, self.attn_quad) {
            (false, _) => ("ad_products", "ad_out"),
            (true, false) => ("ad_products_q8", "ad_out_q8"),
            (true, true) => ("ad_products_q8q", "ad_out_q8q"),
        }
    }

    /// Whether a layer's attention reads its int8 form: always when it is the only form held, never when only the
    /// BF16 one is, as [`Self::attn_q8`] says when both are.
    pub fn use_q8(&self, bf16_held: bool, q8_held: bool) -> bool {
        match (bf16_held, q8_held) {
            (_, false) => false,
            (false, true) => true,
            (true, true) => self.attn_q8,
        }
    }

    /// Why this configuration is refused, or `None`: the tree glue replaces the router and gate kernels that the
    /// phase 1 levers `gate1` and `bf16w` switch, so together they would be a lever on in name and off in fact.
    pub fn refusal(&self) -> Option<String> {
        if self.glue_tree && (self.p1_on(p1::GATE1) || self.p1_on(p1::BF16W)) {
            return Some(format!(
                "--glue-sums tree with phase 1 {}: the tree glue replaces the kernels gate1 and bf16w switch",
                p1::name(self.p1)
            ));
        }
        None
    }

    /// Channels a warp of the one-row gates (`gate1`: one; else 16, `GATE_CHANNELS`).
    pub fn glue_gate_channels(&self, served: usize) -> usize {
        if self.p1_on(p1::GATE1) {
            1
        } else {
            served
        }
    }
}

/// The rows kernels of the server's speculative passes (`llvq serve --spec-rows`, `inkrun --spec-moe`): the wide
/// kernels, or the wide kernels with each expert of the rows' union read once for every slot naming it. Both keep
/// every bit of the one-row step (host replays, `inkrun --rows-ab` commit checks); they differ in time only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecRows {
    Wide,
    Shared,
}

impl SpecRows {
    /// The form the server runs when `--spec-rows` is not given.
    pub const SERVED: SpecRows = SpecRows::Wide;

    /// The rows levers of the form.
    pub const fn levers(self) -> RowsLevers {
        match self {
            SpecRows::Wide => RowsLevers { wide: true, shared: false, union: false, once: false },
            SpecRows::Shared => RowsLevers { wide: true, shared: true, union: false, once: false },
        }
    }

    /// `wide` or `shared`, as the option and `inkrun --spec-moe` name it.
    pub fn name(self) -> &'static str {
        match self {
            SpecRows::Wide => "wide",
            SpecRows::Shared => "shared",
        }
    }

    /// The form named `v`, else `None`.
    pub fn parse(v: &str) -> Option<SpecRows> {
        match v {
            "wide" => Some(SpecRows::Wide),
            "shared" => Some(SpecRows::Shared),
            _ => None,
        }
    }
}

/// The auto rule of the server's speculative loop (`llvq serve --spec-rule`): the published one, or the same with
/// plain priced in steady state. Both keep the tokens; they choose the drafts a pass verifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecRule {
    /// [`AutoK::TUNED`], the rule of every headline since 2026-12-12.
    Tuned,
    /// [`AutoK::STEADY`]: TUNED, the first step after the prompt not priced.
    Steady,
}

impl SpecRule {
    /// The rule the server runs when `--spec-rule` is not given.
    pub const SERVED: SpecRule = SpecRule::Tuned;

    /// The rule's knobs.
    pub fn auto(self) -> AutoK {
        match self {
            SpecRule::Tuned => AutoK::TUNED,
            SpecRule::Steady => AutoK::STEADY,
        }
    }

    /// `tuned` or `steady`, as the option names it.
    pub fn name(self) -> &'static str {
        match self {
            SpecRule::Tuned => "tuned",
            SpecRule::Steady => "steady",
        }
    }

    /// The rule named `v`, else `None`.
    pub fn parse(v: &str) -> Option<SpecRule> {
        match v {
            "tuned" => Some(SpecRule::Tuned),
            "steady" => Some(SpecRule::Steady),
            _ => None,
        }
    }
}

/// Whether the server's speculative loop picks its greedy tokens on the card (`llvq serve --device-pick`,
/// [`Levers::device_pick`]) when the option is not given.
pub const DEVICE_PICK_SERVED: bool = true;

/// How the server's speculative loop runs (`llvq serve`, `Inkling::decode_served_spec`): one value a model, set at
/// load from the server's options. Each field keeps the tokens of the plain loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServedSpec {
    /// The rows kernels of every rows pass.
    pub rows: SpecRows,
    /// Every greedy pick of the loop on the card ([`Levers::device_pick`]): one u32 a row read back, the rows of a
    /// pass in one launch and one read. The loop is greedy by construction; a sampled decoding reads full rows and
    /// never runs under it.
    pub device_pick: bool,
    /// The auto rule.
    pub rule: SpecRule,
    /// The levers of every rows pass of the loop ([`PassLevers`]); [`PassLevers::SERVED`] by default.
    pub pass: PassLevers,
}

impl ServedSpec {
    /// What the server runs when no option is given.
    pub const SERVED: ServedSpec = ServedSpec { rows: SpecRows::SERVED, device_pick: DEVICE_PICK_SERVED, rule: SpecRule::SERVED, pass: PassLevers::SERVED };

    /// The levers of the loop: the model's `lv` with this form's rows kernels and pick.
    pub fn levers(&self, lv: Levers) -> Levers {
        Levers { rows: self.rows.levers(), device_pick: self.device_pick, pass: self.pass, ..lv }
    }

    /// This form for a sampled decoding: the device pick ignored, by name, because a sampler reads whole rows of
    /// logits and the pick reads back one index a row; and passes of eight rows at most, the sampled loop's measured
    /// width (`--rows-max 16` widens the greedy loop only). Every other field kept.
    pub fn sampled(&self) -> ServedSpec {
        ServedSpec { device_pick: false, pass: PassLevers { rows_max: RowsMax::R8, ..self.pass }, ..*self }
    }

    /// The configuration name `levers_recorded.rs` gives this form.
    pub fn recorded_name(&self) -> String {
        let mut s = format!("served spec {}{}", self.rows.name(), if self.device_pick { ", device pick" } else { "" });
        if self.pass.fused_commit {
            s.push_str(", fused commit");
        }
        if self.pass.fold_packs {
            s.push_str(", folded packs");
        }
        if self.pass.rows_max == RowsMax::R16 {
            s.push_str(", 16 rows");
        }
        s
    }
}

impl Default for ServedSpec {
    fn default() -> Self {
        ServedSpec::SERVED
    }
}

#[cfg(test)]
mod tests {
    use super::super::levers_recorded::RECORDED;
    use super::super::units::{
        attn, glue, glue_rows16, glue_tree, head16, AttnUnit, COMMIT_CU, DRAFT_CU, HEADQ_CU, MOE_LEAD_CU, PICK_CU, SAMPDRAW_CU,
    };
    use super::*;

    /// What a configuration selects, site by site, composed from the functions the CUDA path calls; `rows` when an
    /// arm runs rows passes, `bf16_held` and `q8_held` the attention forms the layers hold.
    fn selection(lv: &Levers, rows: bool, bf16_held: bool, q8_held: bool) -> Vec<(&'static str, String)> {
        let q8 = lv.use_q8(bf16_held, q8_held);
        let bf16w = lv.p1_on(p1::BF16W);
        let tree = lv.glue_tree;
        let msg = if tree { "gt_msg" } else { "glue_msg" };
        let mut v = vec![
            ("attn", { let (p, o) = lv.attn_kernels(q8); format!("{p} {o}") }),
            (
                "glue gates",
                if tree {
                    // the gates at rank % 32 == 0, the model's 64; another rank keeps the served gate kernels
                    "gt_gate_down gt_gate_apply".to_string()
                } else {
                    format!(
                        "{} {}/{}",
                        if bf16w { "p1_gate_down_bf" } else { "glue_gate_down" },
                        if bf16w { "p1_gate_apply_bf" } else { "glue_gate_apply" },
                        lv.glue_gate_channels(16)
                    )
                },
            ),
            ("glue messages", format!("{msg} {}", if lv.p1_on(p1::MSGHOIST) { "a pass" } else { "a visit" })),
            ("glue router", if tree { "gt_router" } else if bf16w { "p1_router_bf" } else { "glue_router" }.to_string()),
            ("glue top8", if lv.p1_on(p1::TOP8) { "p1_top8" } else { "glue_top8" }.to_string()),
        ];
        // A site of its own only when the lever is on, as `rows commit` below: the recordings before it name none.
        if tree {
            v.push(("glue visit", "gt_pre gt_post_attn".to_string()));
        }
        v.push(("moe rotations", if lv.p1_on(p1::ROTREG) { "moe_rot_p1" } else { "moe_rot" }.to_string()));
        // A site of its own only when the lever is on, in its sorted place: the configurations recorded before it name
        // no site for the one-row experts, which ran `moe_tetra_gu` and `moe_tetra_down`.
        if lv.experts_lead {
            let at = v.iter().position(|(s, _)| *s == "moe rotations").expect("the one-row sites hold the rotations");
            v.insert(at, ("moe experts", lv.moe_one_row_kernels().to_string()));
        }
        if lv.device_pick {
            v.push(("pick", "pk_first_max".to_string()));
        }
        if rows {
            let form = lv.attn_rows_form(q8);
            let (products, out, packed) = form.kernels();
            if packed && lv.pass.fold_packs && form != AttnRowsForm::Q8Quad {
                // The packs folded: the input read in place, the gate in the projection (on 16-byte buffers, as the
                // model's are; the pack stays the fallback of a buffer off 16 bytes and names no site here).
                v.push(("rows attn", format!("{products} {out}g")));
            } else {
                let pack = if packed { "ad_pack_rows " } else { "" };
                v.push(("rows attn", format!("{pack}{products} {out}")));
            }
            // A site of its own only when the lever is on: the configurations recorded before it reach the served
            // commit, a launch a ring, and name no site for it.
            if lv.pass.fused_commit {
                v.push(("rows commit", "ink_ring_commit".to_string()));
            }
            let router = if tree {
                "gt_router_rows"
            } else if lv.rows.wide {
                "glue_router_rows_w"
            } else {
                "glue_router_rows"
            };
            v.push(("rows glue router", router.to_string()));
            if tree {
                v.push(("rows glue visit", "gt_pre_rows gt_msg_rows gt_post_attn_rows gt_gate_down_rows gt_gate_apply_rows".to_string()));
            }
            v.push(("rows head", if lv.rows.wide { "tv_emb_q4_xf_rows" } else { "tv_emb_q4_xf" }.to_string()));
            v.push(("rows moe", lv.moe_rows_path().kernels().to_string()));
            v.push(("rows moe down rotation", if lv.moe_rows_down_p1() { "moe_rot_p1" } else { "moe_rot" }.to_string()));
            // A site of its own only under `--rows-max 16`, as the commit's: the configurations recorded before it
            // name none.
            if lv.pass.rows_max == RowsMax::R16 {
                v.push(("rows over 8", "the 16-row units".to_string()));
            }
        }
        if lv.sampled_head_q != CardMode::Host {
            v.push(("sampled head q", "hq_draw".to_string()));
        }
        if lv.sampled_row_p != CardMode::Host {
            v.push(("sampled rows p", "hq_rowstats".to_string()));
        }
        if lv.sampled_draw != CardMode::Host {
            v.push(("sampled draws", "sd_pstats sd_draw".to_string()));
        }
        v
    }

    /// The pinned units a configuration compiles, as `levers_recorded.rs` lists them.
    fn units(lv: &Levers, rows: bool, q8_held: bool, draft_fused: bool) -> Vec<(&'static str, String)> {
        let hash = |t: String| llvq_artifact::sha256::sha256_hex(t.as_bytes())[..8].to_string();
        let mut v = vec![("attn", hash(attn(AttnUnit::Attn)))];
        if q8_held {
            v.push(("attn q8", hash(attn(AttnUnit::Q8))));
        }
        if rows {
            v.push(("attn rows", hash(attn(AttnUnit::Rows))));
        }
        if draft_fused {
            v.push(("draft", hash(DRAFT_CU.to_string())));
        }
        v.push(("glue", hash(glue(false))));
        if lv.p1 != 0 {
            v.push(("phase 1 glue", hash(glue(true))));
        }
        if lv.glue_tree {
            v.push(("glue tree", hash(glue_tree())));
        }
        if lv.device_pick {
            v.push(("pick", hash(PICK_CU.to_string())));
        }
        if rows && lv.pass.fused_commit {
            v.push(("commit", hash(COMMIT_CU.to_string())));
        }
        if rows && lv.pass.fold_packs && lv.rows.wide {
            v.push(("attn rows fold", hash(attn(AttnUnit::RowsFold))));
        }
        // `--rows-max 16`: the 16-row units a pass of more than eight rows compiles, after every 8-row unit.
        if rows && lv.pass.rows_max == RowsMax::R16 {
            v.push(("attn rows 16", hash(attn(AttnUnit::Rows16))));
            if q8_held {
                v.push(("attn rows q8 16", hash(attn(AttnUnit::Q8Rows16))));
            }
            if lv.pass.fold_packs && lv.rows.wide {
                v.push(("attn rows fold 16", hash(attn(AttnUnit::RowsFold16))));
            }
            v.push(("glue rows 16 part", hash(glue_rows16())));
            v.push(("head 16 part", hash(head16())));
        }
        if lv.sampled_head_q != CardMode::Host || lv.sampled_row_p != CardMode::Host {
            v.push(("headq", hash(HEADQ_CU.to_string())));
        }
        if lv.sampled_draw != CardMode::Host {
            v.push(("sampdraw", hash(SAMPDRAW_CU.to_string())));
        }
        if q8_held && lv.attn_quad {
            v.push(("attn quad", hash(attn(AttnUnit::Quad))));
        }
        if rows && lv.moe_rows_path() == MoeRowsPath::Lead {
            v.push(("moe lead", hash(MOE_LEAD_CU.to_string())));
        }
        v
    }

    /// The four configurations of the card jobs (base, and `--attn-q8 on --p1 five`; plain, and the auto arms on
    /// the fused drafter with the shared rows kernels) select, built as one value, the kernels and units the
    /// process-wide switches selected at 39cdf0d4.
    #[test]
    fn every_job_configuration_selects_what_it_selected_before() {
        let auto = RowsLevers { wide: true, shared: true, union: false, once: false };
        let q8five = Levers { attn_q8: true, p1: p1::FIVE, ..Levers::SERVED };
        // (name, levers, rows passes, int8 attention held alone, fused drafter)
        let configs = [
            ("base plain", Levers::SERVED, false, false, false),
            ("base auto", Levers { rows: auto, ..Levers::SERVED }, true, false, true),
            ("q8five plain", q8five, false, true, false),
            ("q8five auto", Levers { rows: auto, ..q8five }, true, true, true),
            ("served spec shared", served_spec(&form(SpecRows::Shared, false)), true, true, true),
            ("served spec wide", served_spec(&form(SpecRows::Wide, false)), true, true, true),
            ("served spec shared, device pick", served_spec(&form(SpecRows::Shared, true)), true, true, true),
            ("served spec wide, device pick", served_spec(&form(SpecRows::Wide, true)), true, true, true),
            ("served spec wide, device pick, fused commit", served_spec(&pass(PassLevers { fused_commit: true, ..PassLevers::OFF })), true, true, true),
            ("served spec wide, device pick, fused commit, folded packs", served_spec(&pass(PassLevers { fused_commit: true, fold_packs: true, ..PassLevers::OFF })), true, true, true),
            ("served spec wide, sampled on the card", sampled_card(&form(SpecRows::Wide, true)), true, true, true),
            ("served spec wide, device pick, 16 rows", served_spec(&pass(PassLevers { rows_max: RowsMax::R16, ..PassLevers::OFF })), true, true, true),
            (
                "served spec wide, device pick, fused commit, folded packs, 16 rows",
                served_spec(&pass(PassLevers { fused_commit: true, fold_packs: true, rows_max: RowsMax::R16 })),
                true,
                true,
                true,
            ),
            // Stage 1 of the plain step (2026-12-13): the tree glue, plain, then the served speculative form.
            ("served plain, glue tree", Levers { attn_q8: true, glue_tree: true, ..Levers::SERVED }, false, true, false),
            ("served spec wide, device pick, glue tree", Levers { glue_tree: true, ..served_spec(&form(SpecRows::Wide, true)) }, true, true, true),
            ("q8 plain, attn quad", Levers { attn_quad: true, ..Levers::SERVED }, false, true, false),
            ("served spec wide, device pick, attn quad", Levers { attn_quad: true, ..served_spec(&form(SpecRows::Wide, true)) }, true, true, true),
            ("q8 plain, experts lead", Levers { attn_q8: true, experts_lead: true, ..Levers::SERVED }, false, true, false),
            ("served spec wide, device pick, experts lead", Levers { experts_lead: true, ..served_spec(&form(SpecRows::Wide, true)) }, true, true, true),
            // The served whole since 2026-12-14.
            ("served plain, attn quad, experts lead", Levers { attn_q8: true, attn_quad: true, experts_lead: true, ..Levers::SERVED }, false, true, false),
            (
                "served spec wide, device pick, fused commit, attn quad, experts lead",
                Levers { attn_quad: true, experts_lead: true, ..served_spec(&pass(PassLevers { fused_commit: true, ..PassLevers::OFF })) },
                true,
                true,
                true,
            ),
        ];
        assert_eq!(configs.len(), RECORDED.len());
        for ((name, lv, rows, q8, draft), r) in configs.into_iter().zip(&RECORDED) {
            assert_eq!(name, r.config);
            let got = selection(&lv, rows, !q8, q8);
            let want: Vec<(&str, String)> = r.kernels.iter().map(|&(s, k)| (s, k.to_string())).collect();
            assert_eq!(got, want, "{name}: kernels");
            let want: Vec<(&str, String)> = r.units.iter().map(|&(u, h)| (u, h.to_string())).collect();
            assert_eq!(units(&lv, rows, q8, draft), want, "{name}: units");
        }
    }

    /// The served speculative form with the rows form `r` and the pick `device_pick`, the pass levers off: the
    /// recordings name the pass levers they run.
    fn form(rows: SpecRows, device_pick: bool) -> ServedSpec {
        ServedSpec { rows, device_pick, pass: PassLevers::OFF, ..ServedSpec::SERVED }
    }

    /// The served speculative form (wide rows, the pick on the card) with the pass levers `p`.
    fn pass(p: PassLevers) -> ServedSpec {
        ServedSpec { pass: p, ..form(SpecRows::Wide, true) }
    }

    /// The levers of a sampled answer under `spec` with both of speculative sampling's card levers on: the device
    /// pick off ([`ServedSpec::sampled`]), the head's `q` and the rows' `p` on the card.
    fn sampled_card(spec: &ServedSpec) -> Levers {
        Levers { sampled_head_q: CardMode::Card, sampled_row_p: CardMode::Card, ..spec.sampled().levers(Levers::SERVED) }
    }

    /// The levers a rows pass of the server's speculative loop runs under `spec`, the model loaded as the server
    /// loads it (int8 attention alone, no phase 1 lever): `Inkling::decode_served_spec` sets them.
    fn served_spec(spec: &ServedSpec) -> Levers {
        spec.levers(Levers::SERVED)
    }

    /// The server's speculative form selects one recorded configuration, the one its name says: a change of the
    /// served default lands on a recorded selection or fails here.
    #[test]
    fn the_served_spec_selects_a_recorded_configuration() {
        let s = ServedSpec::SERVED;
        let name = s.recorded_name();
        let r = RECORDED.iter().find(|r| r.config == name).unwrap_or_else(|| panic!("{name}: not recorded"));
        let want: Vec<(&str, String)> = r.kernels.iter().map(|&(s, k)| (s, k.to_string())).collect();
        assert_eq!(selection(&served_spec(&s), true, false, true), want, "{name}: kernels");
        let want: Vec<(&str, String)> = r.units.iter().map(|&(u, h)| (u, h.to_string())).collect();
        assert_eq!(units(&served_spec(&s), true, true, true), want, "{name}: units");
    }

    /// What `llvq serve` runs with nothing named, on CUDA under the fused stack, its plain step and its speculative
    /// form, as `options::defaults` states it: each lands on a recorded configuration, so a change of a served default
    /// lands on a recorded selection or fails here.
    #[test]
    fn the_served_whole_selects_a_recorded_configuration() {
        let d = super::super::options::defaults(super::super::options::Door::Serve, super::super::options::Build::Cuda, true);
        let suffix = format!("{}{}", if d.attn_quad { ", attn quad" } else { "" }, if d.experts_lead { ", experts lead" } else { "" });
        let plain = Levers { attn_q8: d.attn_q8, attn_quad: d.attn_quad, experts_lead: d.experts_lead, ..Levers::SERVED };
        let spec = Levers { attn_quad: d.attn_quad, experts_lead: d.experts_lead, ..served_spec(&d.spec) };
        for (name, lv, rows, draft) in [(format!("served plain{suffix}"), plain, false, false), (format!("{}{suffix}", d.spec.recorded_name()), spec, true, true)] {
            let r = RECORDED.iter().find(|r| r.config == name).unwrap_or_else(|| panic!("{name}: not recorded"));
            let want: Vec<(&str, String)> = r.kernels.iter().map(|&(s, k)| (s, k.to_string())).collect();
            assert_eq!(selection(&lv, rows, !d.attn_q8, d.attn_q8), want, "{name}: kernels");
            let want: Vec<(&str, String)> = r.units.iter().map(|&(u, h)| (u, h.to_string())).collect();
            assert_eq!(units(&lv, rows, d.attn_q8, draft), want, "{name}: units");
        }
    }

    /// Each rows form is named as it parses, the two differ in `shared` alone, and any other name is refused.
    #[test]
    fn the_spec_rows_forms_parse_by_name() {
        for f in [SpecRows::Wide, SpecRows::Shared] {
            assert_eq!(SpecRows::parse(f.name()), Some(f));
            assert!(f.levers().wide && !f.levers().union && !f.levers().once);
        }
        assert!(SpecRows::Shared.levers().shared && !SpecRows::Wide.levers().shared);
        for v in ["slot", "union", "both", "Wide", ""] {
            assert_eq!(SpecRows::parse(v), None, "{v}");
        }
        assert_eq!(ServedSpec::default(), ServedSpec::SERVED);
        for r in [SpecRule::Tuned, SpecRule::Steady] {
            assert_eq!(SpecRule::parse(r.name()), Some(r));
        }
        assert_eq!((SpecRule::Tuned.auto(), SpecRule::Steady.auto()), (AutoK::TUNED, AutoK::STEADY));
        assert_eq!(SpecRule::parse("TUNED"), None);
    }

    /// The tree glue is refused beside the two phase 1 levers whose kernels it replaces, and only those; the glue
    /// orders parse by name.
    #[test]
    fn the_tree_glue_refuses_gate1_and_bf16w() {
        for (mask, refused) in [(0, false), (p1::GATE1, true), (p1::BF16W, true), (p1::MSGHOIST | p1::TOP8 | p1::ROTREG, false), (p1::FIVE, true)] {
            let lv = Levers { glue_tree: true, p1: mask, ..Levers::SERVED };
            assert_eq!(lv.refusal().is_some(), refused, "{}", p1::name(mask));
            assert!(Levers { glue_tree: false, ..lv }.refusal().is_none());
        }
        for g in [GlueSums::Chain, GlueSums::Tree] {
            assert_eq!(GlueSums::parse(g.name()), Some(g));
        }
        assert_eq!(GlueSums::parse("wide"), None);
        assert!(GlueSums::Tree.tree() && !GlueSums::Chain.tree());
    }

    /// A sampled decoding never runs under the device pick, whatever the form says; the rows kernels stay.
    #[test]
    fn a_sampled_decoding_reads_its_rows_on_the_host() {
        for rows in [SpecRows::Wide, SpecRows::Shared] {
            for device_pick in [false, true] {
                let s = ServedSpec { rows, device_pick, rule: SpecRule::SERVED, pass: PassLevers::OFF }.sampled();
                assert!(!s.device_pick && !s.levers(Levers::SERVED).device_pick);
                assert_eq!(s.rows, rows);
            }
        }
    }

    /// The served value is every lever off, and the default is the served value.
    #[test]
    fn the_served_levers_are_all_off() {
        assert_eq!(Levers::default(), Levers::SERVED);
        let s = Levers::SERVED;
        assert_eq!(s.moe_rows_path(), MoeRowsPath::Slots);
        assert!(!s.moe_rows_down_p1());
        assert_eq!(s.attn_rows_form(false), AttnRowsForm::Plain);
        assert!(!s.attn_quad);
        assert_eq!(s.attn_kernels(true), ("ad_products_q8", "ad_out_q8"));
        assert!(!s.experts_lead);
        assert_eq!(s.moe_one_row_kernels(), "moe_tetra_gu moe_tetra_down");
        assert_eq!(s.glue_gate_channels(16), 16);
        assert!(!s.glue_tree && s.refusal().is_none());
        assert_eq!((GLUE_SUMS_SERVED, GlueSums::default()), (GlueSums::Chain, GlueSums::Chain));
        assert!(!s.use_q8(true, true) && s.use_q8(false, true) && !s.use_q8(true, false));
    }

    /// `experts_lead` moves the one-row experts to the wide kernels and the wide rows to the lead kernels; the shared
    /// and union forms, and a pass without `wide`, keep their kernels.
    #[test]
    fn the_lead_lever_selects_its_kernels() {
        let on = |rows: RowsLevers| Levers { rows, experts_lead: true, ..Levers::SERVED };
        assert_eq!(on(SpecRows::Wide.levers()).moe_rows_path(), MoeRowsPath::Lead);
        assert_eq!(on(SpecRows::Shared.levers()).moe_rows_path(), MoeRowsPath::Shared);
        assert_eq!(on(RowsLevers { union: true, ..SpecRows::Wide.levers() }).moe_rows_path(), MoeRowsPath::Union);
        assert_eq!(on(RowsLevers::default()).moe_rows_path(), MoeRowsPath::Slots);
        assert_eq!(on(RowsLevers::default()).moe_one_row_kernels(), "moe_slots_wide moe_union_combine");
        assert_eq!(MoeRowsPath::Lead.kernels(), "moe_rot_rows moe_lead_wide moe_union_combine");
        // the served speculative form keeps the model's lever: a load under `--experts-lead on` runs it in the loop
        let lv = ServedSpec::SERVED.levers(on(RowsLevers::default()));
        assert!(lv.experts_lead && lv.moe_rows_path() == MoeRowsPath::Lead);
    }
}
