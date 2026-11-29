//! What the host tests of llvq-cuda share: the cache of compiled probes and the
//! mutant trees. Each test file reaches it with `mod common;` (or a `#[path]`
//! from a test directory), so every function here is used by some files only.
//!
//! The cache. Every host test compiles kernel text as host C++ with `clang++`
//! and runs the result. Compiling is most of a full run's CPU (4,684 s of the
//! 6,396 s of one `pers_matches_served` run, measured by the 2026-11-28 audit),
//! and the same texts were compiled again at every run. [`compile`] stores each
//! probe under a key that covers everything that decides the binary, and
//! returns the stored one when the key is already there:
//!
//! - the compiler: the path `clang++` resolves to on PATH, that file's size and
//!   modification time, its `--version` output, and the driver's own expansion
//!   of a plain compile (`-###`: configuration files, resource directory, the
//!   system include paths), the working directory masked;
//! - the environment variables clang reads to change a compile (the list in
//!   [`CLANG_ENV`]);
//! - every argument, in order, defines and flags alike;
//! - the source after the preprocessor, run by the same compiler with the same
//!   arguments: every file it includes is in that text, at whatever depth,
//!   with the line markers that name each file and say which are system
//!   headers. The tests' sources hold no `__FILE__`, `__DATE__`, `__TIME__`,
//!   `#embed` or `.incbin` (checked 2026-11-28); the first three would be in
//!   the text anyway, and the last two would be the only way for a file to
//!   reach the binary without passing through it.
//!
//! The tree a probe is compiled from (the repository, or a mutant's copy in the
//! temp directory) is written `@ROOT@` in the arguments and in the line markers
//! only, so a mutant compiled again by the next run, from a copy at another
//! path, finds its binary, while a path that reached the program text itself
//! would still change the key. What the key leaves to the compiler's version:
//! the linker, the C runtime objects and the sanitizer runtime clang links
//! statically, which ship with the toolchain. After a toolchain change that
//! keeps clang's version string, delete the cache directory.
//!
//! An entry is written to a temporary name in the cache directory and renamed
//! into place, so two threads or two processes that build the same key race
//! harmlessly, and a probe being executed is never rewritten (the "Text file
//! busy" of 2026-11-28 came from two tests writing one path). A failed compile
//! is never stored.
//!
//! Where: `LLVQ_HOST_PROBE_CACHE`, an absolute directory; unset is
//! `$XDG_CACHE_HOME/llvq/host-probes`, else `~/.cache/llvq/host-probes`, the
//! rule of `LLVQ_MODULE_CACHE`, so a plain rerun of a test binary finds what
//! the last run stored; `off` compiles every probe afresh into a directory of
//! the process under the temp directory, which is left there, as before the
//! cache. Bound: the first compile of a process deletes the entries unused for
//! [`MAX_IDLE`], then the least recently used ones until the directory holds at
//! most [`MAX_BYTES`], sparing any entry used in the last [`IN_USE`] (a test
//! binary may still execute it). A hit refreshes the entry's modification time.

#![allow(dead_code)]

use llvq_artifact::sha256::Sha256;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

/// The variable that moves the cache: a directory, or `off`.
pub const ENV: &str = "LLVQ_HOST_PROBE_CACHE";
/// Entries unused for this long are deleted.
pub const MAX_IDLE: Duration = Duration::from_secs(7 * 24 * 3600);
/// The size the least recently used entries are deleted down to.
pub const MAX_BYTES: u64 = 6 << 30;
/// An entry used this recently is never deleted.
pub const IN_USE: Duration = Duration::from_secs(24 * 3600);
/// The environment variables that change what clang compiles or links.
pub const CLANG_ENV: [&str; 11] = [
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "LIBRARY_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
    "CCC_OVERRIDE_OPTIONS",
    "SDKROOT",
    "MACOSX_DEPLOYMENT_TARGET",
    "SOURCE_DATE_EPOCH",
];
const MISSING: &str = "clang++ is on PATH (hard rule 10: this test fails, it does not skip)";

/// The workspace root.
pub fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("workspace root").to_path_buf()
}

/// The cache directory, `None` for `off`. Unset takes
/// `$XDG_CACHE_HOME/llvq/host-probes`, else `$HOME/.cache/llvq/host-probes`.
/// An empty value, a relative path, and no home to default to are refused by
/// name.
pub fn dir_from(lookup: impl Fn(&str) -> Option<String>) -> Result<Option<PathBuf>, String> {
    match lookup(ENV) {
        Some(v) if v == "off" => Ok(None),
        Some(v) if v.trim().is_empty() => Err(format!("{ENV} is empty: name a directory, or write off, or unset it for the default")),
        Some(v) => {
            let p = PathBuf::from(&v);
            if !p.is_absolute() {
                return Err(format!("{ENV}={v:?}: an absolute directory, so every test binary and working directory shares one cache"));
            }
            Ok(Some(p))
        }
        None => {
            let base = match (lookup("XDG_CACHE_HOME"), lookup("HOME")) {
                (Some(x), _) if Path::new(&x).is_absolute() => PathBuf::from(x),
                (_, Some(h)) if Path::new(&h).is_absolute() => PathBuf::from(h).join(".cache"),
                _ => return Err(format!("{ENV} is unset and there is no absolute XDG_CACHE_HOME or HOME to default to")),
            };
            Ok(Some(base.join("llvq").join("host-probes")))
        }
    }
}

/// Where this process puts its probes.
pub enum Store {
    /// The shared, content-addressed cache.
    Cache(PathBuf),
    /// `off`: a directory of this process, every probe compiled afresh.
    Off(PathBuf),
}

/// The store of this process, read once from the environment.
pub fn store() -> &'static Store {
    static S: OnceLock<Store> = OnceLock::new();
    S.get_or_init(|| match dir_from(|k| std::env::var(k).ok()).unwrap_or_else(|e| panic!("{e}")) {
        Some(d) => Store::Cache(d),
        None => Store::Off(std::env::temp_dir().join(format!("llvq_host_probes_{}", std::process::id()))),
    })
}

/// Compile `source` with `args` (flags and defines, without `-o`), the files
/// coming from the tree at `root`, and return the binary: a stored one when
/// the key is in the cache. `Err` holds clang's diagnostics. A missing
/// `clang++` panics, naming the tool.
pub fn compile(root: &Path, args: &[String], source: &Path) -> Result<PathBuf, String> {
    match store() {
        Store::Cache(dir) => compile_in(dir, root, args, source),
        Store::Off(dir) => {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let out = dir.join(format!("probe_{}", next_serial()));
            run_clang(args, source, &out).map(|()| out)
        }
    }
}

/// [`compile`], panicking with clang's diagnostics and `what` on a refusal.
pub fn compile_ok(root: &Path, args: &[String], source: &Path, what: &str) -> PathBuf {
    compile(root, args, source).unwrap_or_else(|e| panic!("clang++ refused {what}:\n{e}"))
}

/// The arguments as owned strings.
pub fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|a| a.to_string()).collect()
}

/// [`compile`] with the cache at `dir`, whatever the environment says.
pub fn compile_in(dir: &Path, root: &Path, args: &[String], source: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    prune_once(dir);
    let k = key(root, args, source)?;
    let entry = dir.join(&k);
    if entry.is_file() {
        touch(&entry);
        return Ok(entry);
    }
    let tmp = dir.join(format!(".tmp-{}-{}-{k}", std::process::id(), next_serial()));
    match run_clang(args, source, &tmp) {
        Ok(()) => {
            std::fs::rename(&tmp, &entry).map_err(|e| format!("storing {}: {e}", entry.display()))?;
            Ok(entry)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// The key of a probe: 64 hex digits. `Err` holds the preprocessor's
/// diagnostics when it refuses the source.
pub fn key(root: &Path, args: &[String], source: &Path) -> Result<String, String> {
    let root = root.to_string_lossy().into_owned();
    // The preprocessor uses no argument that speaks to a later stage (`-c`,
    // `-l`), and a clang that says so turns it into an error under `-Werror`
    // (the runner's did for `-c` on 2026-11-29, where the same version here
    // did not). That warning is silenced for this call only: the compile keeps
    // every warning the test asked for, and the text does not depend on it.
    let pre = Command::new(&compiler().path)
        .args(args)
        .args(["-Wno-unused-command-line-argument", "-E"])
        .arg(source)
        .output()
        .expect(MISSING);
    if !pre.status.success() {
        return Err(String::from_utf8_lossy(&pre.stderr).into_owned());
    }
    let mut h = Sha256::new();
    let mut field = |b: &[u8]| {
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    };
    field(b"llvq host probe key 1");
    field(&compiler().identity);
    for v in CLANG_ENV {
        field(v.as_bytes());
        field(std::env::var_os(v).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default().as_bytes());
    }
    field(&(args.len() as u64).to_le_bytes());
    for a in args {
        field(mask_root(a, &root).as_bytes());
    }
    field(mask_root(&source.to_string_lossy(), &root).as_bytes());
    field(&mask_markers(&pre.stdout, &root));
    Ok(h.finish())
}

/// `text` with every `<root>/` written `@ROOT@/`.
fn mask_root(text: &str, root: &str) -> String {
    text.replace(&format!("{root}/"), "@ROOT@/")
}

/// The preprocessed text with the root masked in its line markers only
/// (`# <line> "<file>" <flags>`): a path that reached the program text stays.
pub fn mask_markers(pre: &[u8], root: &str) -> Vec<u8> {
    let needle = format!("\"{root}/");
    let mut out = Vec::with_capacity(pre.len());
    for line in pre.split_inclusive(|&b| b == b'\n') {
        let is_marker = line.starts_with(b"# ") && line.get(2).is_some_and(u8::is_ascii_digit);
        match std::str::from_utf8(line) {
            Ok(s) if is_marker && s.contains(&needle) => out.extend_from_slice(s.replace(&needle, "\"@ROOT@/").as_bytes()),
            _ => out.extend_from_slice(line),
        }
    }
    out
}

fn run_clang(args: &[String], source: &Path, out: &Path) -> Result<(), String> {
    let res = Command::new(&compiler().path).args(args).arg(source).arg("-o").arg(out).output().expect(MISSING);
    if res.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&res.stderr).into_owned())
    }
}

fn next_serial() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    N.fetch_add(1, Ordering::Relaxed)
}

struct Compiler {
    path: PathBuf,
    identity: Vec<u8>,
}

/// `clang++` as PATH resolves it, and what identifies it.
fn compiler() -> &'static Compiler {
    static C: OnceLock<Compiler> = OnceLock::new();
    C.get_or_init(|| {
        let path = std::env::var_os("PATH")
            .and_then(|p| std::env::split_paths(&p).map(|d| d.join("clang++")).find(|c| c.is_file()))
            .expect(MISSING);
        let real = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let meta = std::fs::metadata(&real).expect(MISSING);
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
        let version = Command::new(&path).arg("--version").output().expect(MISSING);
        assert!(version.status.success(), "clang++ --version failed: {}", String::from_utf8_lossy(&version.stderr));
        let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
        let driver = Command::new(&path).args(["-###", "-c", "-x", "c++", null, "-o", null]).output().expect(MISSING);
        let cwd = std::env::current_dir().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default();
        let mut identity = format!("{}\0{}\0{}\0{mtime}\0", path.display(), real.display(), meta.len()).into_bytes();
        identity.extend_from_slice(&version.stdout);
        identity.push(0);
        let expansion = String::from_utf8_lossy(&driver.stderr);
        identity.extend_from_slice(if cwd.is_empty() { expansion.into_owned() } else { expansion.replace(&cwd, "@CWD@") }.as_bytes());
        Compiler { path, identity }
    })
}

/// Refresh an entry's modification time: what pruning reads as its last use.
/// Through a read-only handle, which a running executable allows.
fn touch(p: &Path) {
    if let Ok(f) = std::fs::File::open(p) {
        let _ = f.set_modified(SystemTime::now());
    }
}

fn prune_once(dir: &Path) {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| prune(dir, SystemTime::now(), MAX_IDLE, MAX_BYTES));
}

/// Delete the entries of `dir` idle for `max_idle`, temporary files of
/// interrupted compiles older than [`IN_USE`], then the least recently used
/// entries until at most `max_bytes` remain, sparing any entry used within
/// [`IN_USE`] of `now`. Returns nothing: a failed deletion is left for the
/// next process.
pub fn prune(dir: &Path, now: SystemTime, max_idle: Duration, max_bytes: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut kept: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        let Ok(m) = e.metadata() else { continue };
        if !m.is_file() {
            continue;
        }
        let t = m.modified().unwrap_or(now);
        let idle = now.duration_since(t).unwrap_or_default();
        let tmp = e.file_name().to_string_lossy().starts_with(".tmp-");
        if (tmp && idle > IN_USE) || (!tmp && idle > max_idle) {
            let _ = std::fs::remove_file(&p);
        } else if !tmp {
            kept.push((t, m.len(), p));
        }
    }
    let mut total: u64 = kept.iter().map(|k| k.1).sum();
    kept.sort();
    for (t, len, p) in kept {
        if total <= max_bytes {
            break;
        }
        if now.duration_since(t).unwrap_or_default() > IN_USE && std::fs::remove_file(&p).is_ok() {
            total -= len;
        }
    }
}

/// A copy of the sources a host probe reads, deleted when dropped (a panic
/// included), so a run leaves no tree behind in the temp directory.
pub struct Tree(PathBuf);

impl Tree {
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for Tree {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for Tree {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An empty directory in the temp directory, deleted when dropped.
pub fn scratch(tag: &str) -> Tree {
    let tree = Tree(std::env::temp_dir().join(format!("llvq_scratch_{tag}_{}_{}", std::process::id(), next_serial())));
    let _ = std::fs::remove_dir_all(&tree.0);
    std::fs::create_dir_all(&tree.0).unwrap();
    tree
}

/// A copy of `llvq-cuda/kernels`, `llvq-cuda/tests` and `llvq-llm/kernels`
/// (their `.cu`, `.cuh`, `.h`, `.cpp` and `.inc` files) in the temp directory,
/// named after `prefix`, `tag` and the process, with each edit `(file, from,
/// to)` applied exactly once; a count other than one panics, so a mutant whose
/// text did not apply cannot be read as a survivor.
pub fn mutant_tree(prefix: &str, tag: &str, edits: &[(&str, &str, &str)]) -> Tree {
    let tree = Tree(std::env::temp_dir().join(format!("llvq_{prefix}_mutant_{tag}_{}_{}", std::process::id(), next_serial())));
    let _ = std::fs::remove_dir_all(&tree.0);
    for dir in ["llvq-cuda/kernels", "llvq-cuda/tests", "llvq-llm/kernels"] {
        let src = repo().join(dir);
        let dst = tree.0.join(dir);
        std::fs::create_dir_all(&dst).unwrap();
        for e in std::fs::read_dir(&src).unwrap() {
            let p = e.unwrap().path();
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
            if ["cu", "cuh", "h", "cpp", "inc"].contains(&ext) {
                std::fs::copy(&p, dst.join(p.file_name().unwrap())).unwrap();
            }
        }
    }
    for &(file, from, to) in edits {
        let path = tree.0.join(file);
        let text = std::fs::read_to_string(&path).unwrap();
        let n = text.matches(from).count();
        assert_eq!(n, 1, "mutant {tag}: {n} sites for {from:?} in {file}, expected exactly one");
        std::fs::write(&path, text.replacen(from, to, 1)).unwrap();
    }
    tree
}
