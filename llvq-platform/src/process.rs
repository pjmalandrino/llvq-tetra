//! Processes: a child that outlives its terminal.

use std::process::Command;

/// `DETACHED_PROCESS`: the child gets no console, so closing the parent's
/// terminal does not end it.
pub const DETACHED_PROCESS: u32 = 0x0000_0008;
/// `CREATE_NEW_PROCESS_GROUP`: a Ctrl-C typed in the parent's console does
/// not reach the child.
pub const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

/// The creation flags [`detach`] sets on Windows.
pub const DETACH_FLAGS: u32 = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;

/// Make `cmd` start a background server that outlives the terminal it was
/// started from (`llvq run` with no server, decision D7).
///
/// Unix: unchanged, as before this crate. Windows: [`DETACH_FLAGS`]. Without
/// them the child shares the parent's console and dies with it. The caller
/// still redirects the three standard streams: a detached child has no
/// console to write to.
pub fn detach(cmd: &mut Command) -> &mut Command {
    crate::sys::detach(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flags_are_the_documented_values() {
        // winbase.h: DETACHED_PROCESS 0x00000008, CREATE_NEW_PROCESS_GROUP 0x00000200. CREATE_NO_WINDOW
        // (0x08000000) is ignored beside DETACHED_PROCESS and is not set.
        assert_eq!(DETACH_FLAGS, 0x208);
    }

    #[cfg(windows)]
    #[test]
    fn the_flags_match_windows_sys() {
        use windows_sys::Win32::System::Threading as t;
        assert_eq!(DETACHED_PROCESS, t::DETACHED_PROCESS);
        assert_eq!(CREATE_NEW_PROCESS_GROUP, t::CREATE_NEW_PROCESS_GROUP);
    }
}
