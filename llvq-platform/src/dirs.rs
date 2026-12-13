//! The user's home, the store's default directory and the cache's base.
//!
//! Each answer has a pure form that takes the environment as a lookup and the
//! system as an argument, so the Windows rules are tested on a Mac, and a
//! short form that reads the process environment for the system it was built
//! for. The Unix answers are the ones the code gave before this crate existed,
//! word for word, errors included.

use crate::Os;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

/// The user's home: `HOME` on Unix; `USERPROFILE`, else `HOME`, on Windows,
/// where `HOME` is usually unset. An empty value counts as unset on Windows.
pub fn home_from(lookup: impl Fn(&str) -> Option<OsString>, os: Os) -> Option<PathBuf> {
    match os {
        Os::Unix => lookup("HOME").map(PathBuf::from),
        Os::Windows => nonempty(lookup("USERPROFILE")).or_else(|| nonempty(lookup("HOME"))).map(PathBuf::from),
    }
}

/// [`home_from`] for this process.
pub fn home_dir() -> Option<PathBuf> {
    home_from(crate::env, Os::CURRENT)
}

/// Where the model store lives when `LLVQ_HOME` is unset.
///
/// Unix: `$HOME/.llvq`, else `$USERPROFILE/.llvq`. Windows:
/// `%LOCALAPPDATA%\llvq`, the per-user, non-roaming application directory, so
/// a roaming profile never copies multi-GB models between machines; else
/// `%USERPROFILE%\.llvq`. Both refuse by name when nothing is set.
pub fn data_dir_from(lookup: impl Fn(&str) -> Option<OsString>, os: Os) -> Result<PathBuf, String> {
    match os {
        Os::Unix => lookup("HOME")
            .or_else(|| lookup("USERPROFILE"))
            .map(|h| PathBuf::from(h).join(".llvq"))
            .ok_or_else(|| "no HOME: set LLVQ_HOME".to_string()),
        Os::Windows => {
            if let Some(l) = absolute_windows(lookup("LOCALAPPDATA")) {
                return Ok(join(os, l, "llvq"));
            }
            absolute_windows(lookup("USERPROFILE"))
                .map(|h| join(os, h, ".llvq"))
                .ok_or_else(|| "no LOCALAPPDATA or USERPROFILE: set LLVQ_HOME".to_string())
        }
    }
}

/// [`data_dir_from`] for this process.
pub fn data_dir() -> Result<PathBuf, String> {
    data_dir_from(crate::env, Os::CURRENT)
}

/// The base a cache directory goes under, `llvq/<what>` appended by the
/// caller.
///
/// Unix: `$XDG_CACHE_HOME` when absolute, else `$HOME/.cache` when `HOME` is
/// absolute. Windows: `%LOCALAPPDATA%` when absolute. The error completes the
/// sentence "`<variable>` is unset and ...".
pub fn cache_base_from(lookup: impl Fn(&str) -> Option<OsString>, os: Os) -> Result<PathBuf, String> {
    match os {
        // Absolute on Unix means a leading `/`, judged on the text as `Path::is_absolute` does on a Unix host, so
        // the rule is the same on any host: a Windows host's `is_absolute` refused `/h` (first Windows CI run).
        Os::Unix => match (lookup("XDG_CACHE_HOME"), lookup("HOME")) {
            (Some(x), _) if unix_absolute(&x) => Ok(PathBuf::from(x)),
            (_, Some(h)) if unix_absolute(&h) => Ok(PathBuf::from(h).join(".cache")),
            _ => Err("there is no absolute XDG_CACHE_HOME or HOME to default to".into()),
        },
        Os::Windows => absolute_windows(lookup("LOCALAPPDATA"))
            .map(PathBuf::from)
            .ok_or_else(|| "there is no absolute LOCALAPPDATA to default to".into()),
    }
}

/// [`cache_base_from`] for this process.
pub fn cache_base() -> Result<PathBuf, String> {
    cache_base_from(crate::env, Os::CURRENT)
}

fn unix_absolute(v: &OsStr) -> bool {
    v.as_encoded_bytes().first() == Some(&b'/')
}

fn nonempty(v: Option<OsString>) -> Option<OsString> {
    v.filter(|v| !v.is_empty())
}

/// A Windows path that names a place on its own: `C:\…`, `\\server\share\…`
/// or a `\\?\` form. Judged on the text, so the rule holds on any host.
fn absolute_windows(v: Option<OsString>) -> Option<OsString> {
    v.filter(|v| {
        let s = v.to_string_lossy();
        let b = s.as_bytes();
        let drive = b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/');
        let unc = s.starts_with("\\\\") || s.starts_with("//");
        drive || unc
    })
}

/// `base` and one more component, with the separator of `os`. On a Windows
/// host this is what `PathBuf::join` gives; written out so a Mac tests it.
fn join(os: Os, base: OsString, part: &str) -> PathBuf {
    match os {
        Os::Unix => PathBuf::from(base).join(part),
        Os::Windows => {
            let mut s = base;
            let ends = s.to_string_lossy().ends_with(['\\', '/']);
            if !ends {
                s.push(OsStr::new("\\"));
            }
            s.push(part);
            PathBuf::from(s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<OsString> {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| OsString::from(v))
    }

    #[test]
    fn unix_answers_are_the_ones_before_this_crate() {
        let u = Os::Unix;
        assert_eq!(home_from(env(&[("HOME", "/h"), ("USERPROFILE", "/p")]), u), Some(PathBuf::from("/h")));
        assert_eq!(home_from(env(&[("USERPROFILE", "/p")]), u), None);
        assert_eq!(data_dir_from(env(&[("HOME", "/h")]), u), Ok(PathBuf::from("/h/.llvq")));
        assert_eq!(data_dir_from(env(&[("USERPROFILE", "/p")]), u), Ok(PathBuf::from("/p/.llvq")));
        assert_eq!(data_dir_from(env(&[]), u), Err("no HOME: set LLVQ_HOME".into()));
        assert_eq!(cache_base_from(env(&[("HOME", "/h")]), u), Ok(PathBuf::from("/h/.cache")));
        assert_eq!(cache_base_from(env(&[("XDG_CACHE_HOME", "/x"), ("HOME", "/h")]), u), Ok(PathBuf::from("/x")));
        assert_eq!(cache_base_from(env(&[("XDG_CACHE_HOME", "x"), ("HOME", "/h")]), u), Ok(PathBuf::from("/h/.cache")));
        assert!(cache_base_from(env(&[("HOME", "rel")]), u).unwrap_err().contains("HOME"));
    }

    #[test]
    fn windows_store_goes_to_local_app_data() {
        let w = Os::Windows;
        let full = env(&[("LOCALAPPDATA", r"C:\Users\a\AppData\Local"), ("USERPROFILE", r"C:\Users\a")]);
        assert_eq!(data_dir_from(full, w), Ok(PathBuf::from(r"C:\Users\a\AppData\Local\llvq")));
        assert_eq!(data_dir_from(env(&[("USERPROFILE", r"C:\Users\a")]), w), Ok(PathBuf::from(r"C:\Users\a\.llvq")));
        assert_eq!(data_dir_from(env(&[("LOCALAPPDATA", r"D:\"), ("USERPROFILE", r"C:\u")]), w), Ok(PathBuf::from(r"D:\llvq")));
        // A relative or drive-relative value is not a place: the next one is taken.
        assert_eq!(
            data_dir_from(env(&[("LOCALAPPDATA", "Local"), ("USERPROFILE", r"C:\u")]), w),
            Ok(PathBuf::from(r"C:\u\.llvq"))
        );
        assert_eq!(data_dir_from(env(&[("LOCALAPPDATA", "C:x")]), w), Err("no LOCALAPPDATA or USERPROFILE: set LLVQ_HOME".into()));
        // HOME alone, the Unix variable, does not place the store on Windows.
        assert!(data_dir_from(env(&[("HOME", "/h")]), w).is_err());
        assert_eq!(
            data_dir_from(env(&[("LOCALAPPDATA", r"\\srv\share\u")]), w),
            Ok(PathBuf::from(r"\\srv\share\u\llvq"))
        );
    }

    #[test]
    fn windows_home_and_cache() {
        let w = Os::Windows;
        assert_eq!(home_from(env(&[("USERPROFILE", r"C:\u"), ("HOME", "/h")]), w), Some(PathBuf::from(r"C:\u")));
        assert_eq!(home_from(env(&[("USERPROFILE", ""), ("HOME", "/h")]), w), Some(PathBuf::from("/h")));
        assert_eq!(home_from(env(&[]), w), None);
        assert_eq!(cache_base_from(env(&[("LOCALAPPDATA", r"C:\L")]), w), Ok(PathBuf::from(r"C:\L")));
        // XDG and HOME are Unix conventions; a Windows cache without LOCALAPPDATA is refused by name.
        let e = cache_base_from(env(&[("XDG_CACHE_HOME", "/x"), ("HOME", "/h")]), w).unwrap_err();
        assert!(e.contains("LOCALAPPDATA"), "{e}");
    }
}
