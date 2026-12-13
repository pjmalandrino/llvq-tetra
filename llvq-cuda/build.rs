//! `llvq_cuda`: the targets where this crate carries cudarc and its launchers.
//!
//! Set on Linux and Windows, the two systems of the `[target]` table in
//! `Cargo.toml` that pulls cudarc. Every module, binary and test that needs
//! the driver gates on this cfg rather than on an operating system, so the
//! gate says what it means. On Linux it holds exactly where
//! `target_os = "linux"` held before 2026-12-13. `llvq-llm/build.rs` and
//! `llvq-runtime/build.rs` set the cfg of the same name for their own code,
//! there conditional on the `cuda` feature as well.
//!
//! The script reads only the target. Naming itself in `rerun-if-changed`
//! keeps cargo from rerunning it on every edit of the package.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(llvq_cuda)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if matches!(os.as_str(), "linux" | "windows") {
        println!("cargo::rustc-cfg=llvq_cuda");
    }
}
