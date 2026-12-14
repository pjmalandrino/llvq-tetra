//! The kernels the CUDA path of Inkling selects for each lever configuration the card jobs run, recorded by reading
//! the code at commit 39cdf0d4, before the seven process-wide switches became per-model state (audit S8,
//! `docs/archive/audit-code-2026-12-12.md`). Data only: the test of `levers.rs` compares the selection made from a
//! configuration value with this list, so a change of what a flag selects fails on every build.
//!
//! The first four configurations are those of `ops/jobs/inkling-copy-gate.sh` and `inkling-headline-final.sh`: base, and
//! `--attn-q8 on --p1 five`; each with the plain arm (one-row visits only) and the auto arms on the fused drafter,
//! with or without the copy gate (`--spec-moe shared --spec-k auto`, rows wide and shared, rows levers off,
//! `inkrun.rs:1633-1638`). Both auto arms select the same kernels: the copy gate decides on the host which drafts a
//! pass verifies, not how.
//!
//! Each site names where the choice was made at 39cdf0d4:
//!
//! | site | where | switch read |
//! |---|---|---|
//! | `glue gates` | `glue.rs:2146-2175` (`gates_split`) | `p1::GATE1` (channels a warp), `p1::BF16W` (pipes) |
//! | `glue router` | `glue.rs:2316`, `2364-2368` (`post_attn_x`) | `p1::BF16W` |
//! | `glue top8` | `glue.rs:2411` (`top8`) | `p1::TOP8` |
//! | `glue messages` | `mod.rs:1610` (`forward_tapped`) | `p1::MSGHOIST` |
//! | `moe rotations` | `resident_cuda.rs:325` (`four_launches`) | `p1::ROTREG` |
//! | `attn` | `attn_dense.rs:1563-1570` (`use_q8`), `:2162`, `:2458` | `attn_q8::on` (with both forms held) |
//! | `rows moe` | `moe_rows.rs:117`, `:128`, `:139` (`moe_rows_forward`) | `UNION`, `ROWS_WIDE`, `ROWS_SHARED` |
//! | `rows moe down rotation` | `moe_rows.rs:231` | `ROWS_LEVERS` and `p1::ROTREG` |
//! | `rows head` | `rows_step.rs:157`, `fused_cuda/head.rs:129` | `ROWS_WIDE` |
//! | `rows glue router` | `glue_rows.rs:454` | `ROWS_WIDE` |
//! | `rows attn` | `attn_dense_rows.rs:166-174`, `:309-318` | `ROWS_WIDE`, `ROWS_LEVERS`, `use_q8` |
//!
//! `KERNEL_PROFILE` (`mod.rs:604`) selects no kernel: it drains the stream around each launch.
//!
//! The units are the pinned NVRTC units of `units.rs` a configuration compiles, by the prefix `units_are_pinned`
//! holds: the attention unit always (`AttnDense::new`), the glue unit always (`Glue::new`), the phase 1 glue unit
//! when a phase 1 lever is on (`Inkling::set_phase1` calls `Glue::p1_kernels`), the int8 attention unit under
//! `--attn-q8 on` (`AttnDense::q8`), the attention rows unit when a rows pass runs (`AttnDense::rows_kernels`, which
//! the int8 rows also call for `ad_pack_rows`), and the drafter's unit on the fused drafter.

/// One configuration of a card job and what it selected at 39cdf0d4.
pub(crate) struct Recorded {
    /// `base` or `q8five`, then the arm: `plain` or `auto` (the fused drafter, with or without the copy gate).
    pub config: &'static str,
    /// `(site, kernel)`, sorted by site; a site absent was not reached by the configuration.
    pub kernels: &'static [(&'static str, &'static str)],
    /// `(unit, sha256 prefix)` of the pinned units compiled.
    pub units: &'static [(&'static str, &'static str)],
}

const ONE_ROW_BASE: [(&str, &str); 6] = [
    ("attn", "ad_products ad_out"),
    ("glue gates", "glue_gate_down glue_gate_apply/16"),
    ("glue messages", "glue_msg a visit"),
    ("glue router", "glue_router"),
    ("glue top8", "glue_top8"),
    ("moe rotations", "moe_rot"),
];

const ONE_ROW_Q8FIVE: [(&str, &str); 6] = [
    ("attn", "ad_products_q8 ad_out_q8"),
    ("glue gates", "p1_gate_down_bf p1_gate_apply_bf/1"),
    ("glue messages", "glue_msg a pass"),
    ("glue router", "p1_router_bf"),
    ("glue top8", "p1_top8"),
    ("moe rotations", "moe_rot_p1"),
];

/// The one-row kernels of the served form since 2026-12-13: the int8 attention alone, no phase 1 lever.
const ONE_ROW_SERVED: [(&str, &str); 6] = [
    ("attn", "ad_products_q8 ad_out_q8"),
    ("glue gates", "glue_gate_down glue_gate_apply/16"),
    ("glue messages", "glue_msg a visit"),
    ("glue router", "glue_router"),
    ("glue top8", "glue_top8"),
    ("moe rotations", "moe_rot"),
];

/// The units of the served speculative form: the int8 attention alone, the rows, the fused drafter.
const UNITS_SERVED_SPEC: [(&str, &str); 5] =
    [("attn", "52fcac0a"), ("attn q8", "bd8772a9"), ("attn rows", "cc33d1d4"), ("draft", "b1702bfa"), ("glue", "83b2073f")];

/// [`UNITS_SERVED_SPEC`] and the device pick's unit (`units::PICK_CU`).
const UNITS_SERVED_SPEC_PICK: [(&str, &str); 6] = [
    ("attn", "52fcac0a"),
    ("attn q8", "bd8772a9"),
    ("attn rows", "cc33d1d4"),
    ("draft", "b1702bfa"),
    ("glue", "83b2073f"),
    ("pick", "eb09c1d8"),
];

pub(crate) const RECORDED: [Recorded; 21] = [
    Recorded { config: "base plain", kernels: &ONE_ROW_BASE, units: &[("attn", "52fcac0a"), ("glue", "83b2073f")] },
    Recorded {
        config: "base auto",
        kernels: &[
            ONE_ROW_BASE[0],
            ONE_ROW_BASE[1],
            ONE_ROW_BASE[2],
            ONE_ROW_BASE[3],
            ONE_ROW_BASE[4],
            ONE_ROW_BASE[5],
            ("rows attn", "ad_pack_rows ad_products_rows_w ad_out_rows_w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_union_build moe_shared_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[("attn", "52fcac0a"), ("attn rows", "cc33d1d4"), ("draft", "b1702bfa"), ("glue", "83b2073f")],
    },
    Recorded {
        config: "q8five plain",
        kernels: &ONE_ROW_Q8FIVE,
        units: &[("attn", "52fcac0a"), ("attn q8", "bd8772a9"), ("glue", "83b2073f"), ("phase 1 glue", "e7013f96")],
    },
    Recorded {
        config: "q8five auto",
        kernels: &[
            ONE_ROW_Q8FIVE[0],
            ONE_ROW_Q8FIVE[1],
            ONE_ROW_Q8FIVE[2],
            ONE_ROW_Q8FIVE[3],
            ONE_ROW_Q8FIVE[4],
            ONE_ROW_Q8FIVE[5],
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_union_build moe_shared_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("phase 1 glue", "e7013f96"),
        ],
    },
    // The server's speculative form (`llvq serve`, int8 attention, no phase 1 lever, the fused drafter), its two rows
    // forms (`SpecRows`, `--spec-rows`), recorded at 530d37d4 from the selection functions of `levers.rs`, before
    // the served default moves from shared to wide (`proofs/preregistration-inkling-rows-2026-12-13.md`).
    Recorded {
        config: "served spec shared",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_union_build moe_shared_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &UNITS_SERVED_SPEC,
    },
    Recorded {
        config: "served spec wide",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &UNITS_SERVED_SPEC,
    },
    // The same two forms with the greedy picks on the card (`ServedSpec::device_pick`, `--device-pick on`), recorded
    // before that default moves: the pick kernel and its own unit, every other site and unit as above.
    Recorded {
        config: "served spec shared, device pick",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_union_build moe_shared_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &UNITS_SERVED_SPEC_PICK,
    },
    Recorded {
        config: "served spec wide, device pick",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &UNITS_SERVED_SPEC_PICK,
    },
    // The served wide form with the pick on the card and the commit of a pass in one launch (lead C of
    // `proofs/preregistration-inkling-pass-2026-12-13.md`, `Levers::pass.fused_commit`), recorded on 2026-12-13 from
    // the selection functions of `levers.rs` before the lever is served: one site and one unit more, every other one
    // as above. The served form since the lever was kept (`PassLevers::SERVED`, D19): the test of the served form
    // lands here.
    Recorded {
        config: "served spec wide, device pick, fused commit",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows commit", "ink_ring_commit"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("pick", "eb09c1d8"),
            ("commit", "088b4fa4"),
        ],
    },
    // The same with the two packs of the wide attention rows folded (lead D, `Levers::pass.fold_packs`), recorded on
    // 2026-12-13 from the selection functions before the lever is served: the input read in place, the gate in the
    // projection (`ad_out_rows_q8wg`), one unit more.
    Recorded {
        config: "served spec wide, device pick, fused commit, folded packs",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_products_rows_q8w ad_out_rows_q8wg"),
            ("rows commit", "ink_ring_commit"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("pick", "eb09c1d8"),
            ("commit", "088b4fa4"),
            ("attn rows fold", "d90b85ba"),
        ],
    },
    // A sampled answer of the wide form with speculative sampling's two card levers on (`--sampled-head-q card
    // --sampled-row-p card`), recorded on 2026-12-13 when the levers were added: the device pick off, as every sampled
    // answer has it, and the headq unit (`units::HEADQ_CU`).
    Recorded {
        config: "served spec wide, sampled on the card",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
            ("sampled head q", "hq_draw"),
            ("sampled rows p", "hq_rowstats"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("headq", "91ee1858"),
        ],
    },
    // `--rows-max 16` (2026-12-13), recorded from the selection functions before the lever is served: the kernels of
    // a pass of eight rows or fewer are those above; a pass of nine to sixteen runs the same kernels from the 16-row
    // units (`rows over 8`), which compile after every 8-row unit.
    Recorded {
        config: "served spec wide, device pick, 16 rows",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
            ("rows over 8", "the 16-row units"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("pick", "eb09c1d8"),
            ("attn rows 16", "fa0c069e"),
            ("attn rows q8 16", "8b38c05f"),
            ("glue rows 16 part", "cc8640ea"),
            ("head 16 part", "5f608708"),
        ],
    },
    Recorded {
        config: "served spec wide, device pick, fused commit, folded packs, 16 rows",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_products_rows_q8w ad_out_rows_q8wg"),
            ("rows commit", "ink_ring_commit"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
            ("rows over 8", "the 16-row units"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("pick", "eb09c1d8"),
            ("commit", "088b4fa4"),
            ("attn rows fold", "d90b85ba"),
            ("attn rows 16", "fa0c069e"),
            ("attn rows q8 16", "8b38c05f"),
            ("attn rows fold 16", "f2dc2cc5"),
            ("glue rows 16 part", "cc8640ea"),
            ("head 16 part", "5f608708"),
        ],
    },
    // Stage 1 of the plain step (`docs/plan-noyau-liaison-2026-12-13.md`, `Levers::glue_tree`), recorded on
    // 2026-12-13 from the selection functions before the lever is served: the tree glue on the served plain form
    // (int8 attention alone), then on the served speculative form. The router, the gates and the messages change
    // kernel, a site `glue visit` (and `rows glue visit`) names `pre` and `post_attn`, one unit more.
    Recorded {
        config: "served plain, glue tree",
        kernels: &[
            ONE_ROW_SERVED[0],
            ("glue gates", "gt_gate_down gt_gate_apply"),
            ("glue messages", "gt_msg a visit"),
            ("glue router", "gt_router"),
            ONE_ROW_SERVED[4],
            ("glue visit", "gt_pre gt_post_attn"),
            ONE_ROW_SERVED[5],
        ],
        units: &[("attn", "52fcac0a"), ("attn q8", "bd8772a9"), ("glue", "83b2073f"), ("glue tree", "d329591b")],
    },
    Recorded {
        config: "served spec wide, device pick, glue tree",
        kernels: &[
            ONE_ROW_SERVED[0],
            ("glue gates", "gt_gate_down gt_gate_apply"),
            ("glue messages", "gt_msg a visit"),
            ("glue router", "gt_router"),
            ONE_ROW_SERVED[4],
            ("glue visit", "gt_pre gt_post_attn"),
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "gt_router_rows"),
            ("rows glue visit", "gt_pre_rows gt_msg_rows gt_post_attn_rows gt_gate_down_rows gt_gate_apply_rows"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("glue tree", "d329591b"),
            ("pick", "eb09c1d8"),
        ],
    },
    // The int8 attention four weight rows a warp (`Levers::attn_quad`, `docs/plan-noyau-attention-2026-12-13.md`),
    // recorded on 2026-12-13 from the selection functions before the lever is served: the plain step of the served
    // load, then the served speculative form. The one-row and rows attention sites change and one unit is added;
    // every other site and unit as in the served forms above.
    Recorded {
        config: "q8 plain, attn quad",
        kernels: &[
            ("attn", "ad_products_q8q ad_out_q8q"),
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
        ],
        units: &[("attn", "52fcac0a"), ("attn q8", "bd8772a9"), ("glue", "83b2073f"), ("attn quad", QUAD_UNIT)],
    },
    Recorded {
        config: "served spec wide, device pick, attn quad",
        kernels: &[
            ("attn", "ad_products_q8q ad_out_q8q"),
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8q ad_out_rows_q8q"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_slots_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("pick", "eb09c1d8"),
            ("attn quad", QUAD_UNIT),
        ],
    },
    // The routed experts decoded once for the slots naming them (`Levers::experts_lead`,
    // `docs/plan-noyau-experts-2026-12-14.md`), recorded on 2026-12-14 from the selection functions before the lever
    // is served: the plain step of the served load, then the served speculative form. One site is added (the one-row
    // experts), the rows experts change, and the lead unit is added under rows; every other site and unit as in the
    // served forms above.
    Recorded {
        config: "q8 plain, experts lead",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ("moe experts", "moe_slots_wide moe_union_combine"),
            ONE_ROW_SERVED[5],
        ],
        units: &[("attn", "52fcac0a"), ("attn q8", "bd8772a9"), ("glue", "83b2073f")],
    },
    Recorded {
        config: "served spec wide, device pick, experts lead",
        kernels: &[
            ONE_ROW_SERVED[0],
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ("moe experts", "moe_slots_wide moe_union_combine"),
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8w ad_out_rows_q8w"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_lead_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("pick", "eb09c1d8"),
            ("moe lead", LEAD_UNIT),
        ],
    },
    // The served whole since 2026-12-14 (`options::defaults` at the server's door on CUDA under the fused stack, arm
    // a2 of `docs/mesures/inkling-l4-arrival-2026-12-14.txt`): the int8 attention four weight rows a warp and the
    // experts lead, on the plain step, then on the served speculative form with its fused commit. Composed by hand
    // from the quad, lead and fused-commit entries above, site by site and unit by unit, before the two levers were
    // served.
    Recorded {
        config: "served plain, attn quad, experts lead",
        kernels: &[
            ("attn", "ad_products_q8q ad_out_q8q"),
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ("moe experts", "moe_slots_wide moe_union_combine"),
            ONE_ROW_SERVED[5],
        ],
        units: &[("attn", "52fcac0a"), ("attn q8", "bd8772a9"), ("glue", "83b2073f"), ("attn quad", QUAD_UNIT)],
    },
    Recorded {
        config: "served spec wide, device pick, fused commit, attn quad, experts lead",
        kernels: &[
            ("attn", "ad_products_q8q ad_out_q8q"),
            ONE_ROW_SERVED[1],
            ONE_ROW_SERVED[2],
            ONE_ROW_SERVED[3],
            ONE_ROW_SERVED[4],
            ("moe experts", "moe_slots_wide moe_union_combine"),
            ONE_ROW_SERVED[5],
            ("pick", "pk_first_max"),
            ("rows attn", "ad_pack_rows ad_products_rows_q8q ad_out_rows_q8q"),
            ("rows commit", "ink_ring_commit"),
            ("rows glue router", "glue_router_rows_w"),
            ("rows head", "tv_emb_q4_xf_rows"),
            ("rows moe", "moe_rot_rows moe_lead_wide moe_union_combine"),
            ("rows moe down rotation", "moe_rot"),
        ],
        units: &[
            ("attn", "52fcac0a"),
            ("attn q8", "bd8772a9"),
            ("attn rows", "cc33d1d4"),
            ("draft", "b1702bfa"),
            ("glue", "83b2073f"),
            ("pick", "eb09c1d8"),
            ("commit", "088b4fa4"),
            ("attn quad", QUAD_UNIT),
            ("moe lead", LEAD_UNIT),
        ],
    },
];

/// The prefix of the lead kernels' file (`units::MOE_LEAD_CU`), as `units_are_pinned` holds it.
const LEAD_UNIT: &str = "38ceca89";

/// The prefix of the four-rows-a-warp unit (`units::AttnUnit::Quad`), as `units_are_pinned` holds it.
const QUAD_UNIT: &str = "475adddf";

#[cfg(test)]
mod tests {
    use super::super::units::{attn, glue, glue_rows16, glue_tree, head16, AttnUnit, COMMIT_CU, DRAFT_CU, HEADQ_CU, MOE_LEAD_CU, PICK_CU};
    use super::RECORDED;

    /// Each recorded unit prefix is the one its text hashes to at this commit, and every list is sorted with no
    /// site twice: the recording is well formed before anything is compared with it.
    #[test]
    fn the_recording_names_the_units_compiled_today() {
        for r in &RECORDED {
            for w in r.kernels.windows(2) {
                assert!(w[0].0 < w[1].0, "{}: sites {:?} and {:?} out of order or twice", r.config, w[0].0, w[1].0);
            }
            for &(name, want) in r.units {
                let text = match name {
                    "glue" => glue(false),
                    "phase 1 glue" => glue(true),
                    "glue tree" => glue_tree(),
                    "attn" => attn(AttnUnit::Attn),
                    "attn q8" => attn(AttnUnit::Q8),
                    "attn rows" => attn(AttnUnit::Rows),
                    "draft" => DRAFT_CU.to_string(),
                    "pick" => PICK_CU.to_string(),
                    "commit" => COMMIT_CU.to_string(),
                    "attn rows fold" => attn(AttnUnit::RowsFold),
                    "headq" => HEADQ_CU.to_string(),
                    "attn rows 16" => attn(AttnUnit::Rows16),
                    "attn rows q8 16" => attn(AttnUnit::Q8Rows16),
                    "attn rows fold 16" => attn(AttnUnit::RowsFold16),
                    "glue rows 16 part" => glue_rows16(),
                    "head 16 part" => head16(),
                    "attn quad" => attn(AttnUnit::Quad),
                    "moe lead" => MOE_LEAD_CU.to_string(),
                    other => panic!("{}: unit {other:?} unknown", r.config),
                };
                let got = llvq_artifact::sha256::sha256_hex(text.as_bytes());
                assert!(got.starts_with(want), "{}: {name} unit sha256 {got}, recorded {want}", r.config);
            }
        }
    }
}
