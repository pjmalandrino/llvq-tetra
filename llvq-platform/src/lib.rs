//! What the operating system decides for llvq, behind one interface.
//!
//! Since 2026-12-13 no line of model, decode, store or server code names an
//! operating system: a backend is a cfg (`llvq_cuda`, set by the build
//! scripts), and a true system call is a function of this crate.
//! `ops/check_os_gates.py` fails on a system gate anywhere else that its allow
//! list does not give a reason for.
//!
//! | need | here | Unix | Windows |
//! |---|---|---|---|
//! | home, data and cache directories | [`dirs`] | `HOME`, `XDG_CACHE_HOME` | `USERPROFILE`, `LOCALAPPDATA` |
//! | files only the user reads | [`fs::create_private`], [`fs::make_private_dir`] | modes 0600 and 0700 | the inherited ACL of the per-user directory |
//! | which file a path is now | [`fs::file_identity`] | device, inode, ctime | volume serial, file index, change time |
//! | positioned reads | [`fs::read_exact_at`] | `pread` | `ReadFile` at an offset |
//! | a server that outlives its terminal | [`process::detach`] | unchanged | `DETACHED_PROCESS`, own process group |
//! | colour on a console | [`console::ansi_ok`] | always | virtual terminal processing, switched on |
//! | a server the system does not slow down | [`process::keep_full_speed`] | nothing to do | out of power throttling (EcoQoS) |
//! | a store root that works | [`paths::store_root_notes`] | nothing to say | relative, network share, over `MAX_PATH` |
//! | VRAM spilled to system memory | [`vram`] | an allocation error, nothing to do | read before and after load, refused or said |
//!
//! What stays elsewhere, because std or a dependency already carries both
//! systems: file locks (`std::fs::File::lock`, `LockFileEx` on Windows), the
//! Ctrl-C handler (`tokio::signal::ctrl_c`), memory-mapped files (`memmap2`
//! through candle), the free VRAM (`cuMemGetInfo` through cudarc), and the
//! CUDA libraries' names (cudarc).
//!
//! Every Windows branch of this crate has been type-checked against
//! `x86_64-pc-windows-msvc` and never run (docs/windows.md, the checklist).
//! The pure functions, the ones that decide, take the system as an argument
//! ([`Os`]) and their Windows answers are tested on any machine.

pub mod console;
pub mod dirs;
pub mod fs;
pub mod paths;
pub mod process;
pub mod vram;

mod sys;

/// The two families of system the code distinguishes. macOS and Linux are
/// [`Os::Unix`]: where they differ, the difference is a backend (Metal, CUDA),
/// not a system call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    Unix,
    Windows,
}

impl Os {
    /// The system this binary was built for.
    pub const CURRENT: Os = if cfg!(windows) { Os::Windows } else { Os::Unix };
}

/// The process environment, as the pure functions of this crate read it.
pub(crate) fn env(key: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(key)
}
