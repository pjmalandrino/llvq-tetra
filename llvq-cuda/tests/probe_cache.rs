//! The probe cache of `tests/common` misses whenever the binary could differ,
//! and only then. A stale hit would make every host gate lie, so each part of
//! the key is mutated here once and must miss: a byte of a header the probe
//! reaches through another header, a define, a flag, a mutant against its
//! parent, and a path that reaches the program text. The rest pins what the
//! cache promises beside that: a copy of the tree at another path hits (that
//! is what lets a rerun reuse its mutants), a comment does not reach the key,
//! a failed compile stores nothing, racing builds of one key end with one
//! entry and no temporary file, a mutant tree is gone once dropped, a panic
//! included, and pruning keeps what was used recently.
//!
//! Every tree edited here is a copy in the temp directory; the kernel text of
//! the repository is only read.

mod common;

use common::{compile_in, key, mutant_tree, prune, repo, scratch, strings};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

const BASE: [&str; 3] = ["-std=c++17", "-O2", "-ffp-contract=off"];
/// The E1v probe: small, quick to compile, and a real chain of kernel headers
/// (`llvq_e1v.cuh` includes `llvq_slot.cuh`).
const SRC: &str = "llvq-cuda/tests/host_e1v.cpp";
/// One byte of `llvq_e1v.cuh` in code the probe runs (`1` to `2`).
const E1V_BYTE: (&str, &str, &str) =
    ("llvq-cuda/kernels/llvq_e1v.cuh", "return (u32)((two >> sh) & (((u64)1 << width) - 1));", "return (u32)((two >> sh) & (((u64)1 << width) - 2));");
/// One byte of `llvq_slot.cuh` in a function the probe never calls (`31` to
/// `30`): clang emits the same binary, and the key still misses, since it is
/// taken on the text, not on the code.
const SLOT_BYTE: (&str, &str, &str) = ("llvq-cuda/kernels/llvq_slot.cuh", "return base + (b & 31u) * stride;", "return base + (b & 30u) * stride;");

fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    v.sort();
    v
}

fn k(root: &Path, args: &[String]) -> String {
    key(root, args, &root.join(SRC)).expect("the E1v probe preprocesses")
}

#[test]
fn the_cache_directory_follows_its_variable() {
    let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|p| p.0 == k).map(|p| p.1.to_string());
    assert_eq!(common::dir_from(env(&[(common::ENV, "off"), ("HOME", "/h")])), Ok(None));
    assert_eq!(common::dir_from(env(&[(common::ENV, "/c/p")])), Ok(Some(PathBuf::from("/c/p"))));
    assert_eq!(common::dir_from(env(&[("HOME", "/h")])), Ok(Some(PathBuf::from("/h/.cache/llvq/host-probes"))));
    assert_eq!(common::dir_from(env(&[("XDG_CACHE_HOME", "/x"), ("HOME", "/h")])), Ok(Some(PathBuf::from("/x/llvq/host-probes"))));
    assert!(common::dir_from(env(&[(common::ENV, " "), ("HOME", "/h")])).unwrap_err().contains("empty"));
    assert!(common::dir_from(env(&[(common::ENV, "rel/dir")])).unwrap_err().contains("absolute"));
    assert!(common::dir_from(env(&[])).unwrap_err().contains("HOME"));
    assert!(common::dir_from(env(&[("HOME", "rel")])).is_err());
}

/// The key of the repository's probe is the key of a copy at another path,
/// and a comment changes nothing: what is keyed is the text clang compiles.
#[test]
fn a_copy_at_another_path_and_a_comment_hit() {
    let args = strings(&BASE);
    let parent = k(&repo(), &args);
    let copy = mutant_tree("cachetest", "copy", &[]);
    assert_eq!(k(&copy, &args), parent, "the same text at another root");
    let comment = mutant_tree("cachetest", "comment", &[("llvq-cuda/kernels/llvq_slot.cuh", "// level values already divided", "// Level values already divided")]);
    assert_eq!(k(&comment, &args), parent, "a comment is not compiled");
}

/// A source two includes above `llvq_e1v.cuh` and three above
/// `llvq_slot.cuh`: a file of the copied tree that includes the E1v probe.
fn wrapper(tree: &Path) -> PathBuf {
    let p = tree.join("llvq-cuda/tests/cache_wrapper.cpp");
    std::fs::write(&p, "#include \"host_e1v.cpp\"\n").unwrap();
    p
}

/// One byte of a header reached through other files, a define, a flag: each
/// misses, and the mutant's binary is never its parent's.
#[test]
fn a_byte_of_a_nested_header_a_define_and_a_flag_each_miss() {
    let cache = scratch("probe_cache_miss");
    let args = strings(&BASE);
    let parent_tree = mutant_tree("cachetest", "parent", &[]);
    let parent = compile_in(&cache, &parent_tree, &args, &wrapper(&parent_tree)).unwrap();
    assert_eq!(parent.file_name().unwrap().to_string_lossy(), key(&parent_tree, &args, &wrapper(&parent_tree)).unwrap());
    // a second build of the same text is the stored file
    assert_eq!(compile_in(&cache, &parent_tree, &args, &wrapper(&parent_tree)).unwrap(), parent);
    assert_eq!(entries(&cache).len(), 1);

    let byte_tree = mutant_tree("cachetest", "byte", &[E1V_BYTE]);
    let byte = compile_in(&cache, &byte_tree, &args, &wrapper(&byte_tree)).unwrap();
    assert_ne!(byte, parent, "a changed byte of llvq_e1v.cuh hit its parent");
    assert_ne!(std::fs::read(&byte).unwrap(), std::fs::read(&parent).unwrap(), "the mutant compiled to its parent's bytes");
    let unread_tree = mutant_tree("cachetest", "unread", &[SLOT_BYTE]);
    let unread = compile_in(&cache, &unread_tree, &args, &wrapper(&unread_tree)).unwrap();
    assert_ne!(unread, parent, "a changed byte of llvq_slot.cuh hit its parent");

    let mut defined = args.clone();
    defined.push("-DLLVQ_PROBE_CACHE_TEST=1".into());
    assert_ne!(k(&parent_tree, &defined), k(&parent_tree, &args), "a define, even an unread one");
    let mut flagged = args.clone();
    flagged[1] = "-O1".into();
    assert_ne!(k(&parent_tree, &flagged), k(&parent_tree, &args), "a flag");
    let flag = compile_in(&cache, &parent_tree, &flagged, &wrapper(&parent_tree)).unwrap();
    assert_ne!(flag, parent);
    assert_eq!(entries(&cache), {
        let mut v = vec![parent, byte, unread, flag];
        v.sort();
        v
    });
}

/// `__FILE__` puts the root into the program text, outside the line markers:
/// two roots then miss each other.
#[test]
fn a_path_in_the_program_text_misses() {
    let (a, b) = (scratch("probe_cache_file_a"), scratch("probe_cache_file_b"));
    for d in [&a, &b] {
        std::fs::write(d.join("f.cpp"), "static const char* f = __FILE__;\nint main() { return f[0] == 0; }\n").unwrap();
    }
    let args = strings(&BASE);
    let (ka, kb) = (key(&a, &args, &a.join("f.cpp")).unwrap(), key(&b, &args, &b.join("f.cpp")).unwrap());
    assert_ne!(ka, kb, "__FILE__ expands to each root's path");
}

/// A refused source stores nothing and leaves no temporary file.
/// An argument the preprocessor does not use does not make the key fail
/// under `-Werror`: `-lm` speaks to the linker, clang says so when it only
/// preprocesses, and the compile, which links, takes it. The first run of the
/// cache on a GitHub runner failed this way on `-c` (2026-11-29).
#[test]
fn an_argument_for_a_later_stage_does_not_fail_the_key_under_werror() {
    let mut args = strings(&BASE);
    args.extend(strings(&["-Werror", "-lm"]));
    let with = key(&repo(), &args, &repo().join(SRC)).expect("the key is taken although -lm is unused by the preprocessor");
    assert_ne!(with, k(&repo(), &strings(&BASE)), "the arguments are still in the key");
    let dir = scratch("laterstage");
    compile_in(&dir, &repo(), &args, &repo().join(SRC)).expect("the compile links with -lm");
    assert_eq!(entries(&dir).len(), 1);
}

#[test]
fn a_failed_compile_is_not_stored() {
    let cache = scratch("probe_cache_fail");
    let src = scratch("probe_cache_fail_src");
    std::fs::write(src.join("bad.cpp"), "int main() { return undeclared_name; }\n").unwrap();
    let e = compile_in(&cache, &src, &strings(&BASE), &src.join("bad.cpp")).unwrap_err();
    assert!(e.contains("undeclared_name"), "{e}");
    assert!(entries(&cache).is_empty(), "{:?}", entries(&cache));
}

/// Four threads build one key into an empty cache: each gets the same stored
/// file, and nothing else is left in the directory.
#[test]
fn racing_builds_of_one_key_end_with_one_entry() {
    let cache = scratch("probe_cache_race");
    let args = strings(&BASE);
    let got: Vec<PathBuf> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4).map(|_| s.spawn(|| compile_in(&cache, &repo(), &args, &repo().join(SRC)).unwrap())).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got.iter().all(|p| p == &got[0]), "{got:?}");
    assert_eq!(entries(&cache), vec![got[0].clone()]);
    assert!(std::fs::metadata(&got[0]).unwrap().len() > 0);
}

/// A mutant tree is deleted when dropped, also when a panic unwinds past it.
#[test]
fn a_mutant_tree_is_gone_once_dropped() {
    let t = mutant_tree("cachetest", "drop", &[]);
    let p = t.path().to_path_buf();
    assert!(p.join(SRC).is_file());
    drop(t);
    assert!(!p.exists());
    let seen = std::sync::Mutex::new(PathBuf::new());
    let r = std::panic::catch_unwind(|| {
        let t = mutant_tree("cachetest", "unwind", &[]);
        *seen.lock().unwrap() = t.path().to_path_buf();
        panic!("a test failing while it holds a mutant tree");
    });
    assert!(r.is_err());
    let p = seen.lock().unwrap().clone();
    assert!(!p.as_os_str().is_empty() && !p.exists(), "{} left behind", p.display());
}

/// Pruning deletes idle entries and old temporary files, then the least
/// recently used entries down to the bound, and never one used within a day.
#[test]
fn pruning_keeps_what_was_used_recently() {
    let dir = scratch("probe_cache_prune");
    let now = SystemTime::now();
    let day = Duration::from_secs(24 * 3600);
    let put = |name: &str, bytes: usize, age: Duration| {
        let p = dir.join(name);
        std::fs::write(&p, vec![0u8; bytes]).unwrap();
        std::fs::File::open(&p).unwrap().set_modified(now - age).unwrap();
    };
    put("idle", 10, 10 * day);
    put(".tmp-1-0-old", 10, 2 * day);
    put(".tmp-1-1-fresh", 10, Duration::from_secs(60));
    put("old_big", 100, 3 * day);
    put("mid", 100, 2 * day);
    put("fresh_big", 100, Duration::from_secs(60));
    prune(&dir, now, 7 * day, 50);
    let names: Vec<String> = entries(&dir).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
    // idle: past max_idle; the old temporary file: past a day; old_big then mid: least recently
    // used while above 50 bytes; fresh_big stays above the bound because it was used within a day
    assert_eq!(names, [".tmp-1-1-fresh", "fresh_big"]);
}
