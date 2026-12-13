//! Unix: std carries every call. These bodies are the code that lived in
//! llvq-runtime, llvq-cuda and llvq-llm before 2026-12-13, moved unchanged.

use crate::console::Stream;
use crate::process::{PowerThrottling, Throttle};
use std::fs::{File, Metadata};
use std::io;
use std::os::unix::fs::{DirBuilderExt, FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::Path;
use std::process::Command;

pub(crate) fn create_private(p: &Path) -> io::Result<File> {
    std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(p)
}

pub(crate) fn make_private_dir(p: &Path) -> io::Result<()> {
    std::fs::DirBuilder::new().recursive(true).mode(0o700).create(p)
}

pub(crate) fn mode_bits(m: &Metadata) -> Option<u32> {
    Some(m.permissions().mode())
}

pub(crate) fn file_identity(_: &Path, m: &Metadata) -> (u64, u64, i64, i64) {
    (m.dev(), m.ino(), m.ctime(), m.ctime_nsec())
}

pub(crate) fn read_exact_at(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    f.read_exact_at(buf, offset)
}

pub(crate) fn symlink_file(target: &Path, link: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

pub(crate) fn detach(cmd: &mut Command) -> &mut Command {
    cmd
}

pub(crate) fn ansi_ok(_: Stream) -> bool {
    true
}

pub(crate) fn keep_full_speed(_: PowerThrottling) -> Throttle {
    Throttle::NotApplicable
}
