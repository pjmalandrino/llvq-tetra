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

#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub const GLUE_CU: &str = include_str!("../../kernels/ink_glue.cu");
/// Phase 1: the glue levers (`crate::inkling::p1`), appended after `ink_glue.cu` in a unit of their own.
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
const P1_CU: &str = include_str!("../../kernels/ink_p1.cu");
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub const ATTN_CU: &str = include_str!("../../kernels/ink_attn.cu");
/// Lever L1: the int8 g64 twins of `ad_products`, `ad_out` and `ad_widen`, appended after `ink_attn.cu`.
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub const ATTN_Q8_CU: &str = include_str!("../../kernels/ink_attn_q8.cu");
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
const ATTN_ROWS_CU: &str = include_str!("../../kernels/ink_attn_rows.cu");
/// The fused drafter's unit (`draft_cuda::DraftKernels`), the file alone.
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub const DRAFT_CU: &str = include_str!("../../kernels/ink_draft.cu");

/// The device pick's unit (`pick_cuda::PickKernel`, lever `Levers::device_pick`), the file alone.
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub const PICK_CU: &str = include_str!("../../kernels/ink_pick.cu");

/// The glue unit, with the phase 1 kernels after it when `p1` (`Glue::new`, `Glue::p1_kernels`).
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub fn glue(p1: bool) -> String {
    let define = format!("#define GLUE_TG {GLUE_TG}u\n");
    let parts: &[&str] = if p1 { &[&define, GLUE_CU, P1_CU] } else { &[&define, GLUE_CU] };
    parts.join("\n")
}

/// The attention units: `AttnDense::new`, `AttnDense::q8`, the rows unit.
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
#[derive(Debug, Clone, Copy)]
pub enum AttnUnit {
    Attn,
    Q8,
    Rows,
}

/// The text of an attention unit.
#[cfg(any(test, all(target_os = "linux", feature = "cuda")))]
pub fn attn(u: AttnUnit) -> String {
    let tg = format!("#define MV_TG {MV_TG}u\n#define FIN_TG {FIN_TG}u\n");
    match u {
        AttnUnit::Attn => [tg.as_str(), ATTN_CU].join("\n"),
        AttnUnit::Q8 => [format!("{tg}#define Q8_MAX_DIN {Q8_MAX_DIN}u\n").as_str(), ATTN_CU, ATTN_Q8_CU].join("\n"),
        AttnUnit::Rows => [tg.as_str(), ATTN_CU, ATTN_ROWS_CU].join("\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::{attn, glue, AttnUnit, DRAFT_CU};

    /// The six served units, sha256 of their text as the card logs print it and the journals cite it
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
        ];
        for (name, text, want) in units {
            let got = llvq_artifact::sha256::sha256_hex(text.as_bytes());
            assert!(got.starts_with(want), "{name} unit: sha256 {got}, pinned {want}");
        }
    }
}
