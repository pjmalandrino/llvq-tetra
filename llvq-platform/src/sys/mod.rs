//! The one place the system is chosen: `unix.rs` or `windows.rs`, the same
//! functions with the same signatures.

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub(crate) use unix::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(crate) use windows::*;
