//! Two cfgs computed from the target and the features, never from a file.
//!
//! `llvq_cuda` names the CUDA backend: the `cuda` feature on a target where
//! `llvq-cuda` carries cudarc, Linux or Windows (`llvq-cuda/build.rs` sets the
//! same cfg for that crate, and the `[target]` table of `Cargo.toml` admits
//! the same two systems). Code gates on the backend, never on the operating
//! system: on Linux it is true exactly where `all(target_os = "linux",
//! feature = "cuda")` was, so the Linux build compiles the same items.
//!
//! `ink_glue` is set where `inkling::glue` has kernels: a macOS build with the
//! `metal` feature, and a build where `llvq_cuda` holds.
//!
//! Without a `rerun-if-changed` line cargo would rerun the script, and rebuild
//! the library and every target, whenever any file of the package changes, a
//! test file included (PERF-DEV-01). Naming the script itself limits reruns to
//! edits of it. A change of target or of features is still seen: both are part
//! of the unit cargo builds, which runs the script afresh for each.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(ink_glue)");
    println!("cargo::rustc-check-cfg=cfg(llvq_cuda)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let has = |f: &str| std::env::var_os(format!("CARGO_FEATURE_{f}")).is_some();
    let cuda = matches!(os.as_str(), "linux" | "windows") && has("CUDA");
    if cuda {
        println!("cargo::rustc-cfg=llvq_cuda");
    }
    if (os == "macos" && has("METAL")) || cuda {
        println!("cargo::rustc-cfg=ink_glue");
    }
}
