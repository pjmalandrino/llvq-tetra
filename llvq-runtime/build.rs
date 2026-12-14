//! The commit the binary is built from, for `/api/version` and `llvq -v`,
//! and the `llvq_cuda` cfg (see `main`).
//! `unknown` outside a git checkout, never a build failure.
//!
//! Cargo reruns this script only when a file it names changes, and it treats a
//! named path that does not exist as always stale. So the script asks git where
//! its files are (`--git-path`) instead of assuming `../.git/HEAD`: in a linked
//! worktree `.git` is a file and HEAD lives under `.git/worktrees/<name>/`, and
//! a missing path would rebuild the crate at every build (PERF-DEV-02). It
//! watches what moves when the commit moves: HEAD, which changes on a checkout,
//! the ref HEAD names, which a commit on the same branch rewrites while HEAD
//! stays `ref: refs/heads/<branch>`, and `packed-refs`. It names only paths that
//! exist; with no git at all it names none, and a second build is a no-op.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Runs git in the package directory; `None` when git is absent or fails.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // `llvq_cuda`: the `cuda` feature on Linux or Windows, the cfg of the same
    // name `llvq-llm/build.rs` sets, so this crate's gates name the backend.
    println!("cargo::rustc-check-cfg=cfg(llvq_cuda)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if matches!(os.as_str(), "linux" | "windows") && std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        println!("cargo::rustc-cfg=llvq_cuda");
    }
    // `GIT_DIR` moves the repository git reads, so a change of it reruns the script.
    println!("cargo:rerun-if-env-changed=GIT_DIR");
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));

    let commit = git(&dir, &["rev-parse", "--short=12", "HEAD"]);
    println!("cargo:rustc-env=LLVQ_BUILD_COMMIT={}", commit.as_deref().unwrap_or("unknown"));
    if commit.is_none() {
        return;
    }

    let mut names = vec!["HEAD".to_string(), "packed-refs".to_string()];
    // Absent on a detached HEAD, where HEAD itself holds the commit.
    if let Some(head_ref) = git(&dir, &["symbolic-ref", "-q", "HEAD"]) {
        names.push(head_ref);
    }
    for name in &names {
        let Some(rel) = git(&dir, &["rev-parse", "--git-path", name]) else { continue };
        // `--git-path` may answer relative to the package directory; `join`
        // keeps an absolute answer as it is.
        let path = dir.join(rel);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        } else if name.starts_with("refs/") {
            // A ref kept only in `packed-refs` has no file of its own until the
            // next commit on it writes one: watch the nearest existing directory
            // above it, whose contents that commit changes. Never above `refs`:
            // the git directory itself changes at every `git status`.
            for parent in path.ancestors().skip(1) {
                if parent.is_dir() {
                    println!("cargo:rerun-if-changed={}", parent.display());
                    break;
                }
                if parent.file_name().is_some_and(|n| n == "refs") {
                    break;
                }
            }
        }
    }
}
