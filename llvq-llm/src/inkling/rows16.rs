//! The 16-row forms of the rows kernels (lead of 2026-12-13, `--rows-max 16`): each a text derived from the 8-row
//! file by a few exact edits, so the 8-row units keep their bytes and their hashes, and the 16-row ones are new
//! units of their own (`units::AttnUnit::Rows16` and the others, pinned at the end of `units_are_pinned`).
//!
//! The edits raise each file's own rows bound from 8 to 16 (`ROWS_MAX` of `ink_attn_rows.cu` and
//! `ink_glue_rows.cu`, `Q8_ROWS_MAX` of `ink_attn_rows_q8.cu`, `HEAD_ROWS_MAX` of `ink_head.cu`) and give
//! `ad_finish_rows` sixteen log scales (`tau0..tau15`) where it takes eight. Nothing else moves: every row's sum is
//! the same loop over the same chunks, so row t of a 16-row launch is row t of an 8-row launch, which is the one-row
//! launch's (host replays, `llvq-cuda/tests/ink_rows_matches_served.rs` and `ink_rows_q8_matches_q8.rs`, built from
//! these edits). `ink_attn_rows_fold.cu` reads the bounds of the files before it and needs no edit.
//!
//! Standard library only: the host replays in `llvq-cuda` compile this file by path and apply [`EDITS`] to their copy
//! of the sources, so the text they test is the text the model compiles.

/// The most rows a pass of the 16-row units takes.
pub const ROWS16: usize = 16;

/// The edits that make a file's 16-row text, `(file under the repository root, from, to)`, each applied once and
/// found exactly once.
pub const EDITS: [(&str, &str, &str); 6] = [
    ("llvq-llm/kernels/ink_attn_rows.cu", "#define ROWS_MAX 8u", "#define ROWS_MAX 16u"),
    (
        "llvq-llm/kernels/ink_attn_rows.cu",
        "float tau4, float tau5, float tau6, float tau7)",
        "float tau4, float tau5, float tau6, float tau7,\n    float tau8, float tau9, float tau10, float tau11, float tau12, float tau13, float tau14, float tau15)",
    ),
    (
        "llvq-llm/kernels/ink_attn_rows.cu",
        "{ tau0, tau1, tau2, tau3, tau4, tau5, tau6, tau7 }",
        "{ tau0, tau1, tau2, tau3, tau4, tau5, tau6, tau7,\n                                    tau8, tau9, tau10, tau11, tau12, tau13, tau14, tau15 }",
    ),
    ("llvq-llm/kernels/ink_attn_rows_q8.cu", "#define Q8_ROWS_MAX 8u", "#define Q8_ROWS_MAX 16u"),
    ("llvq-llm/kernels/ink_glue_rows.cu", "#define ROWS_MAX 8u", "#define ROWS_MAX 16u"),
    ("llvq-llm/kernels/ink_head.cu", "#define HEAD_ROWS_MAX 8u", "#define HEAD_ROWS_MAX 16u"),
];

/// The 16-row text of `file` (a path of [`EDITS`], or its last component), from its 8-row text `src`: every edit of
/// that file applied once. An edit whose text is not found exactly once is an error that names it, and so is a file
/// with no edit.
pub fn derive(file: &str, src: &str) -> Result<String, String> {
    let mut out = src.to_string();
    let mut n = 0;
    for (f, from, to) in EDITS {
        if f != file && !f.ends_with(&format!("/{file}")) {
            continue;
        }
        let found = out.matches(from).count();
        if found != 1 {
            return Err(format!("rows16: {from:?} found {found} times in {file}, expected once"));
        }
        out = out.replacen(from, to, 1);
        n += 1;
    }
    if n == 0 {
        return Err(format!("rows16: no edit names {file}"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of `#define NAME <digits>u` in `src`, or `None`.
    fn define(src: &str, name: &str) -> Option<usize> {
        let key = format!("#define {name} ");
        let at = src.find(&key)? + key.len();
        src[at..].split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    }

    /// Each 16-row text holds its bound at 16 where the 8-row file holds 8, sixteen log scales in the finish, and
    /// differs from the 8-row text in the edited lines alone.
    #[test]
    fn the_derived_texts_hold_sixteen_rows_and_nothing_else_moves() {
        let files = [
            ("ink_attn_rows.cu", include_str!("../../kernels/ink_attn_rows.cu"), "ROWS_MAX"),
            ("ink_attn_rows_q8.cu", include_str!("../../kernels/ink_attn_rows_q8.cu"), "Q8_ROWS_MAX"),
            ("ink_glue_rows.cu", include_str!("../../kernels/ink_glue_rows.cu"), "ROWS_MAX"),
            ("ink_head.cu", include_str!("../../kernels/ink_head.cu"), "HEAD_ROWS_MAX"),
        ];
        for (file, src, name) in files {
            let d = derive(file, src).unwrap();
            assert_eq!(define(src, name), Some(8), "{file}");
            assert_eq!(define(&d, name), Some(ROWS16), "{file}");
            // Every line of the 8-row text not named by an edit is in the derived text, in order.
            let edited: Vec<&str> = EDITS.iter().filter(|(f, _, _)| f.ends_with(file)).map(|(_, from, _)| *from).collect();
            let kept: Vec<&str> = src.lines().filter(|l| !edited.iter().any(|e| l.contains(e))).collect();
            let mut it = d.lines();
            for l in kept {
                assert!(it.any(|x| x == l), "{file}: line {l:?} lost");
            }
        }
        let attn = derive("ink_attn_rows.cu", include_str!("../../kernels/ink_attn_rows.cu")).unwrap();
        for i in 0..ROWS16 {
            assert_eq!(attn.matches(&format!("tau{i},")).count() + attn.matches(&format!("tau{i})")).count() + attn.matches(&format!("tau{i} }}")).count(), 2, "tau{i}");
        }
        assert!(!attn.contains("tau16"));
    }

    /// A file with no edit, or an edit not found, is refused by name.
    #[test]
    fn a_missing_site_is_refused() {
        assert!(derive("ink_pick.cu", "x").unwrap_err().contains("no edit"));
        assert!(derive("ink_head.cu", "#define HEAD_ROWS_MAX 16u").unwrap_err().contains("found 0 times"));
    }
}
