//! Consoles: whether ANSI colour codes will be drawn or printed raw.

/// One of the two output streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Stdout,
    Stderr,
}

/// Whether escape sequences written to `s` are drawn as colour.
///
/// Unix: always; whether `s` is a terminal at all is the caller's question.
/// Windows: switches on virtual terminal processing for the console behind
/// `s` and says whether that succeeded. Windows Terminal has it on already; an
/// old console host answers false, and the caller prints plain text.
pub fn ansi_ok(s: Stream) -> bool {
    crate::sys::ansi_ok(s)
}
