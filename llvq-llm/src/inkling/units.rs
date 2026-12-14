//! The texts of the served NVRTC units of Inkling, on every build: what the CUDA constructors compile
//! (`KernelSource::new` of one part, the joined text), and what `units_are_pinned` hashes on a Mac. The thread counts
//! their defines carry live here too, read by the modules that launch them.

/// Threads of the glue's per-row kernels' threadgroup (`GLUE_TG`).
pub const GLUE_TG: usize = 1024;
/// Threads a threadgroup of the attention's two matrix-vector kernels: 8 SIMD-groups, one weight row each.
pub const MV_TG: usize = 256;
/// Threads a threadgroup of `ad_finish`.
pub const FIN_TG: usize = 128;
/// Widest `wo` input `ad_out_q8` stages in shared memory.
pub const Q8_MAX_DIN: usize = 4096;

#[cfg(any(test, llvq_cuda))]
pub const GLUE_CU: &str = include_str!("../../kernels/ink_glue.cu");
/// Phase 1: the glue levers (`crate::inkling::p1`), appended after `ink_glue.cu` in a unit of their own.
#[cfg(any(test, llvq_cuda))]
const P1_CU: &str = include_str!("../../kernels/ink_p1.cu");
#[cfg(any(test, llvq_cuda))]
pub const ATTN_CU: &str = include_str!("../../kernels/ink_attn.cu");
/// Lever L1: the int8 g64 twins of `ad_products`, `ad_out` and `ad_widen`, appended after `ink_attn.cu`.
#[cfg(any(test, llvq_cuda))]
pub const ATTN_Q8_CU: &str = include_str!("../../kernels/ink_attn_q8.cu");
#[cfg(any(test, llvq_cuda))]
const ATTN_ROWS_CU: &str = include_str!("../../kernels/ink_attn_rows.cu");
#[cfg(any(test, llvq_cuda))]
pub const ATTN_ROWS_Q8_CU: &str = include_str!("../../kernels/ink_attn_rows_q8.cu");
/// Lead D: the output projections of the wide rows with the gate pack folded, appended after the four attention
/// files in a unit of its own (`AttnUnit::RowsFold`).
#[cfg(any(test, llvq_cuda))]
const ATTN_ROWS_FOLD_CU: &str = include_str!("../../kernels/ink_attn_rows_fold.cu");
/// Lever `attn_quad`: the int8 attention rows four weight rows a warp, appended after the int8 rows file in a unit
/// of its own (`AttnUnit::Quad`, `docs/plan-noyau-attention-2026-12-13.md`).
#[cfg(any(test, llvq_cuda))]
const ATTN_QUAD_CU: &str = include_str!("../../kernels/ink_attn_quad.cu");
/// The fused drafter's unit (`draft_cuda::DraftKernels`), the file alone.
#[cfg(any(test, llvq_cuda))]
pub const DRAFT_CU: &str = include_str!("../../kernels/ink_draft.cu");

/// The device pick's unit (`pick_cuda::PickKernel`, lever `Levers::device_pick`), the file alone.
#[cfg(any(test, llvq_cuda))]
pub const PICK_CU: &str = include_str!("../../kernels/ink_pick.cu");

/// The fused commit's unit (`commit_cuda`, lever `Levers::pass.fused_commit`), the file alone.
#[cfg(any(test, llvq_cuda))]
pub const COMMIT_CU: &str = include_str!("../../kernels/ink_commit.cu");
/// Speculative sampling's unit (`headq_cuda`, levers `Levers::sampled_head_q` and `Levers::sampled_row_p`), the file
/// alone.
#[cfg(any(test, llvq_cuda))]
pub const HEADQ_CU: &str = include_str!("../../kernels/ink_headq.cu");

/// The rows glue file, which its unit appends to a rewritten copy of [`GLUE_CU`] (`Glue::rows_kernels`).
#[cfg(any(test, llvq_cuda))]
pub const GLUE_ROWS_CU: &str = include_str!("../../kernels/ink_glue_rows.cu");

/// The int4 head file, the last part of the head unit (`FusedRuntime::upload_head_q4_f32`).
#[cfg(any(test, llvq_cuda))]
pub const HEAD_CU: &str = include_str!("../../kernels/ink_head.cu");

/// The 16-row text of a rows file ([`super::rows16::derive`]); the 8-row files always derive, which
/// `units_are_pinned` checks on every build.
#[cfg(any(test, llvq_cuda))]
pub fn rows16(file: &str, src: &str) -> String {
    super::rows16::derive(file, src).unwrap_or_else(|e| panic!("{e}"))
}

/// The 16-row rows glue file: what the 16-row glue unit appends in place of [`GLUE_ROWS_CU`].
#[cfg(any(test, llvq_cuda))]
pub fn glue_rows16() -> String {
    rows16("ink_glue_rows.cu", GLUE_ROWS_CU)
}

/// The 16-row head file: what the 16-row head unit ends with in place of [`HEAD_CU`].
#[cfg(any(test, llvq_cuda))]
pub fn head16() -> String {
    rows16("ink_head.cu", HEAD_CU)
}
/// Speculative sampling's draws on the card (`headq_cuda`, lever `Levers::sampled_draw`), the file alone.
#[cfg(any(test, llvq_cuda))]
pub const SAMPDRAW_CU: &str = include_str!("../../kernels/ink_sampdraw.cu");

/// The tree-order glue (`Levers::glue_tree`, `--glue-sums tree`), appended after `ink_glue.cu` in a unit of its own.
#[cfg(any(test, llvq_cuda))]
const GLUE_TREE_CU: &str = include_str!("../../kernels/ink_glue_tree.cu");

/// The lead kernels of the routed experts (lever `Levers::experts_lead`, `docs/plan-noyau-experts-2026-12-14.md`):
/// the card appends the file after the rows unit's parts (`fused_cuda::moe_rows`), whose text holds a tile define that
/// depends on the card, so the pin is the file's.
#[cfg(any(test, llvq_cuda))]
pub const MOE_LEAD_CU: &str = include_str!("../../kernels/moe_lead.cu");

/// The glue unit, with the phase 1 kernels after it when `p1` (`Glue::new`, `Glue::p1_kernels`).
#[cfg(any(test, llvq_cuda))]
pub fn glue(p1: bool) -> String {
    let define = format!("#define GLUE_TG {GLUE_TG}u\n");
    let parts: &[&str] = if p1 { &[&define, GLUE_CU, P1_CU] } else { &[&define, GLUE_CU] };
    parts.join("\n")
}

/// The tree-order glue unit (`Glue::tree_kernels`): `ink_glue.cu`, whose helpers it calls, then
/// `ink_glue_tree.cu`, its one-row and rows kernels together. Class B against the served glue.
#[cfg(any(test, llvq_cuda))]
pub fn glue_tree() -> String {
    let define = format!("#define GLUE_TG {GLUE_TG}u\n");
    [define.as_str(), GLUE_CU, GLUE_TREE_CU].join("\n")
}

/// The attention units: `AttnDense::new`, `AttnDense::q8`, the rows unit.
#[cfg(any(test, llvq_cuda))]
#[derive(Debug, Clone, Copy)]
pub enum AttnUnit {
    Attn,
    Q8,
    Rows,
    /// The int8 rows unit and the BF16 rows unit, then the folded output projections (`ink_attn_rows_fold.cu`).
    RowsFold,
    /// [`AttnUnit::Rows`] with the 16-row text of `ink_attn_rows.cu` (`--rows-max 16`).
    Rows16,
    /// The int8 rows unit (`AttnDense::rows_q8_kernels`) with the 16-row text of `ink_attn_rows_q8.cu`.
    Q8Rows16,
    /// [`AttnUnit::RowsFold`] with the 16-row texts of both rows files.
    RowsFold16,
    /// The int8 one-row and rows files, then the four-rows-a-warp kernels (`ink_attn_quad.cu`, lever `attn_quad`).
    Quad,
}

/// The text of an attention unit.
#[cfg(any(test, llvq_cuda))]
pub fn attn(u: AttnUnit) -> String {
    let tg = format!("#define MV_TG {MV_TG}u\n#define FIN_TG {FIN_TG}u\n");
    match u {
        AttnUnit::Attn => [tg.as_str(), ATTN_CU].join("\n"),
        AttnUnit::Q8 => [format!("{tg}#define Q8_MAX_DIN {Q8_MAX_DIN}u\n").as_str(), ATTN_CU, ATTN_Q8_CU].join("\n"),
        AttnUnit::Rows => [tg.as_str(), ATTN_CU, ATTN_ROWS_CU].join("\n"),
        AttnUnit::RowsFold => [
            format!("{tg}#define Q8_MAX_DIN {Q8_MAX_DIN}u\n").as_str(),
            ATTN_CU,
            ATTN_Q8_CU,
            ATTN_ROWS_Q8_CU,
            ATTN_ROWS_CU,
            ATTN_ROWS_FOLD_CU,
        ]
        .join("\n"),
        AttnUnit::Rows16 => [tg.as_str(), ATTN_CU, rows16("ink_attn_rows.cu", ATTN_ROWS_CU).as_str()].join("\n"),
        AttnUnit::Q8Rows16 => [
            format!("{tg}#define Q8_MAX_DIN {Q8_MAX_DIN}u\n").as_str(),
            ATTN_CU,
            ATTN_Q8_CU,
            rows16("ink_attn_rows_q8.cu", ATTN_ROWS_Q8_CU).as_str(),
        ]
        .join("\n"),
        AttnUnit::RowsFold16 => [
            format!("{tg}#define Q8_MAX_DIN {Q8_MAX_DIN}u\n").as_str(),
            ATTN_CU,
            ATTN_Q8_CU,
            rows16("ink_attn_rows_q8.cu", ATTN_ROWS_Q8_CU).as_str(),
            rows16("ink_attn_rows.cu", ATTN_ROWS_CU).as_str(),
            ATTN_ROWS_FOLD_CU,
        ]
        .join("\n"),
        AttnUnit::Quad => [
            format!("{tg}#define Q8_MAX_DIN {Q8_MAX_DIN}u\n").as_str(),
            ATTN_CU,
            ATTN_Q8_CU,
            ATTN_ROWS_Q8_CU,
            ATTN_QUAD_CU,
        ]
        .join("\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::{attn, glue, glue_rows16, glue_tree, head16, AttnUnit, COMMIT_CU, DRAFT_CU, HEADQ_CU, MOE_LEAD_CU, PICK_CU, SAMPDRAW_CU};

    /// No kernel text holds a carriage return: a checkout that wrote CRLF (Windows with `core.autocrlf=true`) would
    /// compile, and hash, other bytes than Linux and macOS. Checks the units embedded here, then every file of the two
    /// kernel directories and of the test fixtures the crate embeds, so a new kernel is covered without an edit.
    /// `.gitattributes` pins LF; a checkout made before it needs a fresh checkout.
    #[test]
    fn no_embedded_text_carries_a_carriage_return() {
        let fix = "check the files out again: .gitattributes pins eol=lf";
        let units = [
            ("glue", glue(true)),
            ("glue tree", glue_tree()),
            ("attn q8", attn(AttnUnit::Q8)),
            ("attn rows", attn(AttnUnit::Rows)),
            ("attn quad", attn(AttnUnit::Quad)),
            ("draft", DRAFT_CU.to_string()),
            ("pick", PICK_CU.to_string()),
            ("commit", COMMIT_CU.to_string()),
            ("headq", HEADQ_CU.to_string()),
            ("sampdraw", SAMPDRAW_CU.to_string()),
            ("moe lead", MOE_LEAD_CU.to_string()),
        ];
        for (name, text) in units {
            assert!(!text.contains('\r'), "{name} unit holds a carriage return: {fix}");
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut seen = 0;
        for dir in ["llvq-llm/kernels", "llvq-cuda/kernels", "llvq-llm/tests/fixtures/dflash2-tiny", "docs/brand/ascii"] {
            for e in std::fs::read_dir(root.join(dir)).unwrap_or_else(|e| panic!("{dir}: {e}")) {
                let p = e.unwrap().path();
                let text = matches!(
                    p.extension().and_then(|x| x.to_str()),
                    Some("cu" | "cuh" | "metal" | "json" | "txt" | "ansi")
                );
                if text {
                    let b = std::fs::read(&p).unwrap();
                    assert!(!b.contains(&b'\r'), "{} holds a carriage return: {fix}", p.display());
                    seen += 1;
                }
            }
        }
        assert!(seen > 100, "only {seen} text files read: the directories moved");
    }

    /// The six served units, then the units of levers off by default (each appended at the end), sha256 of their text as the card logs print it and the journals cite it
    /// (`docs/mesures/inkling-copy-cuda-2026-12-12.txt` line 61): a change to a kernel source, a define or the order
    /// of the parts fails here, on every build, before a card sees it.
    #[test]
    fn units_are_pinned() {
        let units = [
            ("glue", glue(false), "83b2073f"),
            ("phase 1 glue", glue(true), "e7013f96"),
            ("attn", attn(AttnUnit::Attn), "52fcac0a"),
            ("attn q8", attn(AttnUnit::Q8), "bd8772a9"),
            ("attn rows", attn(AttnUnit::Rows), "cc33d1d4"),
            ("draft", DRAFT_CU.to_string(), "b1702bfa"),
            // Lead C of 2026-12-13: a unit of its own, served by `llvq serve` since D19 (`Levers::pass.fused_commit`).
            ("commit", COMMIT_CU.to_string(), "088b4fa4"),
            ("attn rows fold", attn(AttnUnit::RowsFold), "d90b85ba"),
            ("headq", HEADQ_CU.to_string(), "91ee1858"),
            // `--rows-max 16` (2026-12-13): the 16-row texts, units of their own; the glue and head parts are pinned
            // as the files their units end with.
            ("attn rows 16", attn(AttnUnit::Rows16), "fa0c069e"),
            ("attn rows q8 16", attn(AttnUnit::Q8Rows16), "8b38c05f"),
            ("attn rows fold 16", attn(AttnUnit::RowsFold16), "f2dc2cc5"),
            ("glue rows 16 part", glue_rows16(), "cc8640ea"),
            ("head 16 part", head16(), "5f608708"),
            ("sampdraw", SAMPDRAW_CU.to_string(), "cdd8d390"),
            // Stage 1 of the plain step (2026-12-13): the tree-order glue, class B, off by default (`Levers::glue_tree`).
            ("glue tree", glue_tree(), "d329591b"),
            // Lever `attn_quad` of 2026-12-13: a unit of its own, off by default (`Levers::attn_quad`).
            ("attn quad", attn(AttnUnit::Quad), "475adddf"),
            // The experts' lead kernels of 2026-12-14: the file, appended after the rows unit's parts, off by default
            // (`Levers::experts_lead`).
            ("moe lead", MOE_LEAD_CU.to_string(), "38ceca89"),
        ];
        for (name, text, want) in units {
            let got = llvq_artifact::sha256::sha256_hex(text.as_bytes());
            assert!(got.starts_with(want), "{name} unit: sha256 {got}, pinned {want}");
        }
    }
}
