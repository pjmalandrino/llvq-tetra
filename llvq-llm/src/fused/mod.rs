//! Loading the sealed artifact **without decoding it** — the shape a fused
//! kernel needs.
//!
//! ## What this is not
//!
//! [`crate::sealed::load`] rebuilds a model by calling `decode_matrix` on
//! every projection, which materializes 3.63 G weights as f16 tensors. That is
//! correct, it is what every published perplexity refers to, and it throws
//! away the entire point of the format: once decoded, the file occupies as
//! much memory as an f16 checkpoint and runs at exactly its speed. The
//! 2026-08-05 miniature run measured that plainly — 42.7 tok/s against 42.8.
//!
//! This module keeps the weights encoded. It transcodes each lattice matrix
//! to the runtime layout the fused matvec reads, the one `LLVQ_FUSED_LAYOUT`
//! names (see [`FusedLayout`]): `Tetra48` for the three served files, which
//! hold Tetra records, and `Planes14` (the default), `Planes12x`, `Slot32` or
//! `Golay70` for ball files. An int4 record is carried as it is stored. It
//! hands the host tables over. Nothing here touches a GPU: this is the
//! portable half, and it is testable without a card.
//!
//! ## The rotation tables, and why they are here
//!
//! The artifact is quantized in a rotated basis, so a kernel reading the
//! stored weights computes `W' x`, not `W x`. The identity it owes is
//!
//! ```text
//! y = W x = (W Qᵀ)(Q x) = W' · rot(x)
//! ```
//!
//! pinned by `llvq-artifact/tests/fused_path_matches_dense.rs`. A kernel
//! cannot rebuild `Q` from its seed — that would mean porting `SplitMix64` and
//! Gram–Schmidt to the device — so the host builds it once per distinct
//! `(width, seed)` and ships three small tables.
//!
//! Distinct pairs are far fewer than matrices: q/k/v share an activation and
//! therefore a rotation, and so do gate/up. An int4 record is stored in the
//! natural basis and has none. The served Qwen3-4B carries 84 of its 252
//! projections as int4, so its 168 lattice projections share **96** rotations
//! (36 for q/k, 36 for gate/up, one for each of the 24 Tetra `down_proj`);
//! an all-lattice 4B has 144. The tables together weigh under a megabyte.
//!
//! ## The files
//!
//! | file | holds |
//! |---|---|
//! | `layout` | [`FusedLayout`], [`EmbedMode`], the q8 and q4 embedding tables and their footprint |
//! | `host` | one matrix's stream ([`HostStream`], [`FusedMatrix`], [`FusedInt4`]), the side bytes, [`RotationTables`] |
//! | `transcode` | the packers, the Golay70 device tables, [`Transcoder`] |
//! | `kernels` | the kernel text a layout needs, its entry point names, the int4 fixtures |
//! | `group` | the row concatenation ([`FusedGroup`], [`SegPart`]) and [`FusedModel`] |
//! | `load` | [`load`], [`load_with`] and [`FusedSealed`] |
//!
//! Each child imports what it uses by name. This file re-exports only what
//! the rest of the workspace names, plus the types its public signatures carry.

mod group;
mod host;
mod kernels;
mod layout;
mod load;
mod transcode;

pub use group::{
    check_seg_spans, planes_payload_words, segment_matrices, splice_planes14, FusedGroup, FusedModel, SegPart,
};
pub use host::{
    matrix_side_bytes, tail_f16_bits, FusedInt4, FusedMatrix, HostStream, RotKey, RotationTables, ROW_SCALE_BYTES,
    TAIL_BYTES,
};
pub use kernels::{
    check_fuse, check_kinds, emb_kernel_names, int4_synthetic, int4_tileable, int4_wide_unit_names,
    lattice_kind, load_emb_q4_sources, load_int4_sources, load_int4_wide_sources, load_planes_sources,
    matvec_kernel_name, parse_int4_wide_fixture, planes_source_names, rows_kernel_name, seg_kernel_name, serves_kind,
    tetra48_tables, FuseMode, Int4Layout, Int4WideFixture, Tetra48Tables, INT4_HALF_KERNEL_NAME, INT4_KERNEL_NAME,
    INT4_TILE_HALF_KERNEL_NAME, INT4_TILE_KERNEL_NAME, INT4_WIDE_CARD_CASES, INT4_WIDE_FIXTURE, INT4_WIDE_KERNEL_NAME,
    Q4_TILE_CU_EMBED, Q4_WIDE_CU_EMBED,
};
pub use layout::{
    carried_embed_tables, embed_q4, embed_q8, q4_device_bytes, q8_device_bytes, take_embed_tables, take_embed_tables_at,
    EmbedMode, EmbedReport, EmbedTables, FusedLayout, EMBED_GROUP, EMBED_NAME, HEAD_NAME,
};
pub use load::{load, load_with, load_with_reader, FusedSealed, TetraRead, PREALLOC_CAP};
pub use transcode::{golay70_gpu_class_table, golay70_gpu_codewords, Transcoder};

#[cfg(test)]
mod tests;

/// How a rows pass of the routed experts reads its experts (`fused_cuda::FusedRuntime::moe_rows_forward`): chosen
/// by the model's rows levers (`inkling::Levers::moe_rows_path`) and handed to the kernel runtime as an argument.
/// Every path gives the same bits, on the host replay (`llvq-cuda/tests/ink_rows_matches_served.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeRowsPath {
    /// Once a slot: the served `moe_tetra_gu`, then `moe_tetra_down_rows`. The default.
    Slots,
    /// Each expert of the rows' union read once (`moe_union_*`).
    Union,
    /// Every slot in one launch a matrix kind, two output rows a warp (`moe_slots_wide`).
    Wide,
    /// Each union expert read and decoded once for every slot naming it (`moe_shared_wide`).
    Shared,
    /// The wide grid with each expert decoded once for the slots naming it, the first slot leading, found by a
    /// ballot in the kernel (`moe_lead_wide2`, `moe_lead_wide4`, lever `--experts-lead`); a pass of one row stays
    /// on `moe_slots_wide`.
    Lead,
}

impl MoeRowsPath {
    /// The kernels of the path, in launch order, the down rotation apart (`moe_rot` or `moe_rot_p1`).
    pub fn kernels(self) -> &'static str {
        match self {
            MoeRowsPath::Slots => "moe_rot_rows moe_tetra_gu moe_tetra_down_rows",
            MoeRowsPath::Union => "moe_rot_rows moe_union_build moe_union_gu moe_union_down moe_union_combine",
            MoeRowsPath::Wide => "moe_rot_rows moe_slots_wide moe_union_combine",
            MoeRowsPath::Shared => "moe_rot_rows moe_union_build moe_shared_wide moe_union_combine",
            MoeRowsPath::Lead => "moe_rot_rows moe_lead_wide moe_union_combine",
        }
    }
}

/// The most rows one rows pass takes: [`crate::inkling::ROWS_MAX`], defined here so the kernel runtime reads it
/// without the model module (audit S9). The kernels' own copies are checked against it where the model compiles.
pub const ROWS_MAX: usize = 8;

/// The most rows a pass of the 16-row units takes (`--rows-max 16`, `inkling::rows16`): a pass of more than
/// [`ROWS_MAX`] rows runs them, a pass of [`ROWS_MAX`] rows or fewer the 8-row units, whatever the lever says.
pub const ROWS16: usize = 16;

/// The rows unit a call of `t` rows runs: [`ROWS_MAX`] (the 8-row unit) for 1 to 8 rows, [`ROWS16`] (the 16-row unit)
/// for 9 to 16. The pass's bound (`--rows-max`) is not an argument: a pass of 8 rows or fewer runs under
/// `--rows-max 16` the units it runs under `--rows-max 8`. Every site that picks a rows unit (the attention rows, int8
/// and folded; the log scales of the finish; the glue rows; the int4 head) reads this function and nothing else,
/// which `fused::tests::every_rows_unit_site_reads_rows_unit` checks on the sources.
pub const fn rows_unit(t: usize) -> usize {
    if t <= ROWS_MAX {
        ROWS_MAX
    } else {
        ROWS16
    }
}

/// Experts a row routes to, the factor of [`MOE_ROWS_MAX_SLOTS`] (Inkling 2 Mini's `num_experts_per_tok`).
pub const MOE_EXPERTS_A_ROW: usize = 8;

/// Slots a rows call of the routed experts may name: [`ROWS16`] rows of eight experts. The wide and slot paths hold
/// any count up to it; the union paths hold [`ROWS_MAX`] rows (`moe_rows_fit`).
pub const MOE_ROWS_MAX_SLOTS: usize = ROWS16 * MOE_EXPERTS_A_ROW;

/// Slots the lead kernels take (`kernels/moe_lead.cu`, `--experts-lead`): their mask of the slots naming an expert is
/// two ballots of 32.
pub const LEAD_MAX_SLOTS: usize = 64;

/// The group of the lead kernels a rows call of `t` rows of `k` experts runs on the lead path: 2 experts at a time at
/// two rows (`moe_lead_wide2`), 4 above (`moe_lead_wide4`); `None` where the wide kernels run instead, a call of one
/// row or of more slots than [`LEAD_MAX_SLOTS`]. The host side of the choice `fused_cuda::moe_rows` makes.
pub const fn lead_group(t: usize, k: usize) -> Option<u32> {
    if t > 1 && t * k <= LEAD_MAX_SLOTS {
        Some(if t == 2 { 2 } else { 4 })
    } else {
        None
    }
}

/// Whether a rows call of `t` rows of `k` experts fits the routed experts' kernels on `path`, else why. The union
/// table of `moe_rows_step.cu` holds `UNION_MAX_ROWS` (8) slots an expert, so the two paths that build it (`union`,
/// `shared`) take [`ROWS_MAX`] rows at most: a pass of more rows could name one expert from nine slots, and the
/// table would drop the ninth. The wide and slot paths read each slot on its own and take up to
/// [`MOE_ROWS_MAX_SLOTS`] slots.
pub fn moe_rows_fit(path: MoeRowsPath, t: usize, k: usize) -> Result<(), String> {
    if t == 0 || k == 0 {
        return Err(format!("moe rows: {t} rows of {k} experts"));
    }
    if t * k > MOE_ROWS_MAX_SLOTS {
        return Err(format!("moe rows: {t} rows of {k} experts, {} slots, the kernels hold {MOE_ROWS_MAX_SLOTS}", t * k));
    }
    if matches!(path, MoeRowsPath::Union | MoeRowsPath::Shared) && t > ROWS_MAX {
        return Err(format!(
            "moe rows: {t} rows on the {path:?} path, whose union table holds {ROWS_MAX} slots an expert; a pass of more rows runs the wide kernels (--spec-rows wide)"
        ));
    }
    Ok(())
}
