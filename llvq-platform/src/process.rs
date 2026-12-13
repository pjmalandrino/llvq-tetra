//! Processes: a child that outlives its terminal, and a server Windows does
//! not slow down.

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

/// The three fields of Windows' `PROCESS_POWER_THROTTLING_STATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerThrottling {
    pub version: u32,
    pub control_mask: u32,
    pub state_mask: u32,
}

/// `PROCESS_POWER_THROTTLING_EXECUTION_SPEED`, the EcoQoS bit.
pub const EXECUTION_SPEED: u32 = 0x1;

/// What [`keep_full_speed`] asks: the system stops deciding the execution
/// speed (the bit is in `control_mask`) and the answer is "not throttled"
/// (the bit is clear in `state_mask`). The same bit set in both would ask for
/// EcoQoS, the opposite; a bit clear in `control_mask` hands the choice back
/// to the system's heuristics, which throttle a process with no visible
/// window, as the background server started by `llvq run` is.
pub const FULL_SPEED: PowerThrottling = PowerThrottling { version: 1, control_mask: EXECUTION_SPEED, state_mask: 0 };

/// What [`keep_full_speed`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Throttle {
    /// Unix: no such throttling to opt out of.
    NotApplicable,
    /// Windows accepted [`FULL_SPEED`].
    OptedOut,
    /// Windows refused it; the text says how.
    Failed(String),
}

/// Keep this process out of Windows' power throttling (EcoQoS), which on a
/// hybrid CPU moves a process with no foreground window to the efficient
/// cores and lowers its clock. A no-op on Unix.
pub fn keep_full_speed() -> Throttle {
    crate::sys::keep_full_speed(FULL_SPEED)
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

    #[test]
    fn full_speed_takes_the_choice_and_answers_not_throttled() {
        // Microsoft's example for "always run at full speed": ControlMask = EXECUTION_SPEED, StateMask = 0.
        assert_eq!(FULL_SPEED, PowerThrottling { version: 1, control_mask: 1, state_mask: 0 });
        assert_eq!(FULL_SPEED.state_mask & EXECUTION_SPEED, 0, "the bit set in StateMask asks for EcoQoS");
    }

    #[cfg(windows)]
    #[test]
    fn the_constants_match_windows_sys() {
        use windows_sys::Win32::System::Threading as t;
        assert_eq!(DETACHED_PROCESS, t::DETACHED_PROCESS);
        assert_eq!(CREATE_NEW_PROCESS_GROUP, t::CREATE_NEW_PROCESS_GROUP);
        assert_eq!(EXECUTION_SPEED, t::PROCESS_POWER_THROTTLING_EXECUTION_SPEED);
        assert_eq!(FULL_SPEED.version, t::PROCESS_POWER_THROTTLING_CURRENT_VERSION);
        assert_eq!(std::mem::size_of::<t::PROCESS_POWER_THROTTLING_STATE>(), 12);
    }

    #[cfg(windows)]
    #[test]
    fn this_process_can_opt_out() {
        assert_eq!(keep_full_speed(), Throttle::OptedOut);
    }
}
