//! Windows. Type-checked against `x86_64-pc-windows-msvc`, never run: each
//! function is an UNVERIFIED item of the checklist in docs/windows.md.
//!
//! `unsafe` is allowed here and nowhere else in the crate. Each block is one
//! Win32 call on a handle this module owns for the call's duration (a file
//! std opened, the process's own standard handle) and a struct it allocated
//! on the stack with the size the call is told.
#![allow(unsafe_code)]

use crate::console::Stream;
use crate::process::{PowerThrottling, Throttle};
use std::fs::{File, Metadata};
use std::io;
use std::os::windows::fs::FileExt;
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::Command;
use windows_sys::Win32::Storage::FileSystem::{
    FileBasicInfo, GetFileInformationByHandle, GetFileInformationByHandleEx, BY_HANDLE_FILE_INFORMATION, FILE_BASIC_INFO,
};
use windows_sys::Win32::System::Console::{
    GetConsoleMode, GetStdHandle, SetConsoleMode, ENABLE_VIRTUAL_TERMINAL_PROCESSING, STD_ERROR_HANDLE,
    STD_OUTPUT_HANDLE,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation, PROCESS_POWER_THROTTLING_STATE,
};

pub(crate) fn create_private(p: &Path) -> io::Result<File> {
    std::fs::OpenOptions::new().write(true).create_new(true).open(p)
}

pub(crate) fn make_private_dir(p: &Path) -> io::Result<()> {
    std::fs::create_dir_all(p)
}

pub(crate) fn mode_bits(_: &Metadata) -> Option<u32> {
    None
}

pub(crate) fn file_identity(p: &Path, _: &Metadata) -> (u64, u64, i64, i64) {
    let Ok(f) = File::open(p) else { return (0, 0, 0, 0) };
    let h = f.as_raw_handle();
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `h` is a valid handle owned by `f` for the whole call; `info` is a writable struct of the type the
    // call fills.
    if unsafe { GetFileInformationByHandle(h, &mut info) } == 0 {
        return (0, 0, 0, 0);
    }
    let mut basic: FILE_BASIC_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: as above; the buffer is a FILE_BASIC_INFO and its size is passed.
    let changed = unsafe {
        GetFileInformationByHandleEx(
            h,
            FileBasicInfo,
            (&mut basic as *mut FILE_BASIC_INFO).cast(),
            std::mem::size_of::<FILE_BASIC_INFO>() as u32,
        )
    } != 0;
    let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    (u64::from(info.dwVolumeSerialNumber), index, if changed { basic.ChangeTime } else { 0 }, 0)
}

pub(crate) fn read_exact_at(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    crate::fs::read_exact_with(|b, off| f.seek_read(b, off), buf, offset)
}

pub(crate) fn symlink_file(target: &Path, link: &Path) -> io::Result<()> {
    std::os::windows::fs::symlink_file(target, link)
}

pub(crate) fn detach(cmd: &mut Command) -> &mut Command {
    cmd.creation_flags(crate::process::DETACH_FLAGS)
}

pub(crate) fn ansi_ok(s: Stream) -> bool {
    let which = match s {
        Stream::Stdout => STD_OUTPUT_HANDLE,
        Stream::Stderr => STD_ERROR_HANDLE,
    };
    // SAFETY: GetStdHandle takes a constant and returns the process's own handle, or null or
    // INVALID_HANDLE_VALUE, which the two calls below reject with 0.
    let h = unsafe { GetStdHandle(which) };
    let mut mode = 0u32;
    // SAFETY: `mode` is a writable u32, the type CONSOLE_MODE is.
    if unsafe { GetConsoleMode(h, &mut mode) } == 0 {
        return false;
    }
    if mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0 {
        return true;
    }
    // SAFETY: the same handle, a mode value.
    unsafe { SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0 }
}

pub(crate) fn keep_full_speed(p: PowerThrottling) -> Throttle {
    let state = PROCESS_POWER_THROTTLING_STATE { Version: p.version, ControlMask: p.control_mask, StateMask: p.state_mask };
    // SAFETY: GetCurrentProcess returns a pseudo-handle that needs no closing; `state` lives on the stack for the
    // call and its size is passed.
    let ok = unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&state as *const PROCESS_POWER_THROTTLING_STATE).cast(),
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        )
    };
    match ok {
        0 => Throttle::Failed(format!("SetProcessInformation(ProcessPowerThrottling): {}", io::Error::last_os_error())),
        _ => Throttle::OptedOut,
    }
}
