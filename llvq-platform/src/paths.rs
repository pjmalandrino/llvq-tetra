//! Windows path forms, judged on the text so a Mac tests them, and what they
//! mean for the model store.
//!
//! llvq opens every file of the store through Rust's std, which on Windows
//! turns a long absolute path into its `\\?\` form itself (UNVERIFIED on a
//! PC: docs/windows.md, the checklist). So a long store path is not refused:
//! it is named, because a program other than llvq opening the store's files
//! may still stop at `MAX_PATH`. A network share is named too: the server
//! maps model files and locks blobs, two things SMB does slowly or loosely.

use crate::Os;

/// The forms a Windows path takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinPath {
    /// `C:\dir`
    Drive,
    /// `\\server\share\dir`
    Unc,
    /// `\\?\C:\dir`
    Verbatim,
    /// `\\?\UNC\server\share\dir`
    VerbatimUnc,
    /// `\\.\device`
    Device,
    /// `C:dir`, relative to the current directory of drive C.
    DriveRelative,
    /// `\dir`, relative to the current drive.
    Rooted,
    /// `dir`
    Relative,
}

/// The form of `s`, read as Windows reads it: `/` and `\` are both separators,
/// except after `\\?\`, where Windows takes the text as it is.
pub fn classify(s: &str) -> WinPath {
    let b = s.as_bytes();
    let sep = |c: u8| c == b'\\' || c == b'/';
    if s.starts_with(r"\\?\") {
        return if b.len() >= 8 && b[4..8].eq_ignore_ascii_case(b"UNC\\") { WinPath::VerbatimUnc } else { WinPath::Verbatim };
    }
    if b.len() >= 4 && sep(b[0]) && sep(b[1]) && b[2] == b'.' && sep(b[3]) {
        return WinPath::Device;
    }
    if b.len() >= 2 && sep(b[0]) && sep(b[1]) {
        return WinPath::Unc;
    }
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return if b.len() >= 3 && sep(b[2]) { WinPath::Drive } else { WinPath::DriveRelative };
    }
    if !b.is_empty() && sep(b[0]) {
        return WinPath::Rooted;
    }
    WinPath::Relative
}

/// `MAX_PATH` is 260 UTF-16 units with the terminating NUL: 259 of text.
pub const MAX_PATH_TEXT: usize = 259;

/// The longest path the store writes below its root, in characters:
/// `\models\sha256-<64 hex>\` (80) and a file name of up to 64. The file names
/// of a set come from its manifest, so 64 is a budget, not a bound
/// (*estimated*; the Inkling set's longest name is under 40).
pub const STORE_SUFFIX: usize = 80 + 64;

/// What the store's root means on `os`: `Err` for a root that cannot hold the
/// store, otherwise the notes to print (none on Unix, and none for an
/// ordinary Windows root).
pub fn store_root_notes(root: &str, os: Os) -> Result<Vec<String>, String> {
    if os == Os::Unix {
        return Ok(Vec::new());
    }
    let kind = classify(root);
    let mut notes = Vec::new();
    match kind {
        WinPath::Device => return Err(format!("store {root}: a device path cannot hold files; set LLVQ_HOME to a directory")),
        WinPath::DriveRelative | WinPath::Rooted | WinPath::Relative => notes.push(format!(
            "store {root}: a relative path, so the store moves with the working directory; set LLVQ_HOME to a full \
             path such as C:\\llvq"
        )),
        WinPath::Unc | WinPath::VerbatimUnc => notes.push(format!(
            "store {root}: a network share; model files are mapped and blobs locked through SMB, slower to load, and \
             a lock may not hold between two machines"
        )),
        WinPath::Drive | WinPath::Verbatim => {}
    }
    let longest = root.encode_utf16().count() + STORE_SUFFIX;
    if longest > MAX_PATH_TEXT && !matches!(kind, WinPath::Verbatim | WinPath::VerbatimUnc) {
        notes.push(format!(
            "store {root}: its paths reach about {longest} characters, over MAX_PATH ({MAX_PATH_TEXT}); llvq opens \
             them in their \\\\?\\ form, another program may not: a shorter LLVQ_HOME avoids it"
        ));
    }
    Ok(notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_form_is_told_apart() {
        for (s, k) in [
            (r"C:\Users\a", WinPath::Drive),
            ("c:/Users/a", WinPath::Drive),
            (r"\\srv\share\x", WinPath::Unc),
            ("//srv/share", WinPath::Unc),
            (r"\\?\C:\x", WinPath::Verbatim),
            (r"\\?\UNC\srv\share", WinPath::VerbatimUnc),
            (r"\\?\unc\srv\share", WinPath::VerbatimUnc),
            ("\\\\?\\é:\\x", WinPath::Verbatim),
            (r"\\.\PhysicalDrive0", WinPath::Device),
            ("C:x", WinPath::DriveRelative),
            ("C:", WinPath::DriveRelative),
            (r"\x", WinPath::Rooted),
            ("x", WinPath::Relative),
            ("", WinPath::Relative),
        ] {
            assert_eq!(classify(s), k, "{s}");
        }
    }

    #[test]
    fn the_store_root_is_judged_on_windows_only() {
        assert_eq!(store_root_notes("rel", Os::Unix), Ok(vec![]));
        assert_eq!(store_root_notes(&"x".repeat(400), Os::Unix), Ok(vec![]));
        assert_eq!(store_root_notes(r"C:\Users\a\AppData\Local\llvq", Os::Windows), Ok(vec![]));
        assert!(store_root_notes(r"\\.\COM1", Os::Windows).is_err());
        let n = store_root_notes(r"\\nas\models\llvq", Os::Windows).unwrap();
        assert!(n.len() == 1 && n[0].contains("network share"), "{n:?}");
        let n = store_root_notes("llvq-store", Os::Windows).unwrap();
        assert!(n.len() == 1 && n[0].contains("relative"), "{n:?}");
    }

    #[test]
    fn a_long_root_is_named_at_the_first_character_over() {
        // The root that just fits, and one more character.
        let fits = format!(r"C:\{}", "a".repeat(MAX_PATH_TEXT - STORE_SUFFIX - 3));
        assert_eq!(fits.len() + STORE_SUFFIX, MAX_PATH_TEXT);
        assert_eq!(store_root_notes(&fits, Os::Windows), Ok(vec![]));
        let over = format!("{fits}b");
        let n = store_root_notes(&over, Os::Windows).unwrap();
        assert!(n.len() == 1 && n[0].contains("MAX_PATH"), "{n:?}");
        // The verbatim form is not limited.
        assert_eq!(store_root_notes(&format!(r"\\?\{over}"), Os::Windows), Ok(vec![]));
        // Characters, not bytes: 100 two-byte characters are 100.
        let accents = format!(r"C:\{}", "é".repeat(MAX_PATH_TEXT - STORE_SUFFIX - 3));
        assert_eq!(store_root_notes(&accents, Os::Windows), Ok(vec![]));
    }
}
