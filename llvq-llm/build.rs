//! One cfg for the code both GPU backends of Inkling share: `ink_glue` is set
//! on a macOS build with the `metal` feature and on a Linux build with the
//! `cuda` feature, the two places `inkling::glue` has kernels for.
//!
//! The script reads only the target and the features, never a file. Without a
//! `rerun-if-changed` line cargo would rerun it, and rebuild the library and
//! every target, whenever any file of the package changes, a test file
//! included (PERF-DEV-01). Naming the script itself limits reruns to edits of
//! it. A change of target or of features is still seen: both are part of the
//! unit cargo builds, which runs the script afresh for each.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(ink_glue)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let has = |f: &str| std::env::var_os(format!("CARGO_FEATURE_{f}")).is_some();
    if (os == "macos" && has("METAL")) || (os == "linux" && has("CUDA")) {
        println!("cargo::rustc-cfg=ink_glue");
    }
}
