//! Host timers of the sampled pass's phases (lever `phases`, `llvq serve --sampled-phases on`, off by default): the
//! drafter's forward, the drafter's `q` and draw, the read of verified rows, the acceptance tests with their `p`, and
//! the residual or final draw. Each timer wraps code that already runs; nothing changes what is computed.
//!
//! The timers are host clocks. A phase that only queues device work ends before the device does it, and that time
//! lands in the next phase that waits for the device (a read back). On the host path every phase ends with a read of a
//! row, so the split is what it says; on the card paths the drafter's forward is queued and its device time is counted
//! in the drafter's `q` (`docs/mesures` journals of the head's `q` say so where they read it).
//!
//! One accumulator a thread: the decode loop of one request runs on one thread, and [`super::engine::drive`] takes the
//! accumulator after each pass into [`super::GenOut::phases`].

use std::cell::Cell;
use std::time::Instant;

/// A phase of a sampled pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The drafter's forward up to its logits (on the host path, read back).
    DraftForward,
    /// The drafter's `q` and the draw of a draft from it.
    DraftQ,
    /// The read of verified rows: a whole row to the host, or the card's statistics of the rows.
    RowsRead,
    /// The acceptance tests and the target's `p` they read.
    Accept,
    /// The draw after the tests: the residual at a rejection, `p`'s draw after a full acceptance or a step.
    Residual,
}

/// Seconds a pass spent in each [`Phase`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Phases {
    pub draft_forward: f64,
    pub draft_q: f64,
    pub rows_read: f64,
    pub accept: f64,
    pub residual: f64,
}

impl Phases {
    /// The sum of the five phases.
    pub fn sum(&self) -> f64 {
        self.draft_forward + self.draft_q + self.rows_read + self.accept + self.residual
    }

    fn slot(&mut self, p: Phase) -> &mut f64 {
        match p {
            Phase::DraftForward => &mut self.draft_forward,
            Phase::DraftQ => &mut self.draft_q,
            Phase::RowsRead => &mut self.rows_read,
            Phase::Accept => &mut self.accept,
            Phase::Residual => &mut self.residual,
        }
    }

    /// Every phase of `self` and `o` added.
    pub fn plus(self, o: &Phases) -> Phases {
        Phases {
            draft_forward: self.draft_forward + o.draft_forward,
            draft_q: self.draft_q + o.draft_q,
            rows_read: self.rows_read + o.rows_read,
            accept: self.accept + o.accept,
            residual: self.residual + o.residual,
        }
    }
}

thread_local! {
    static ROWS: Cell<super::card::RowCounts> = const { Cell::new(super::card::RowCounts { card_accept: 0, card_reject: 0, straddled: 0, host: 0, drawn: 0, draw_host: 0 }) };
    static ON: Cell<bool> = const { Cell::new(false) };
    static ACC: Cell<Phases> = const { Cell::new(Phases { draft_forward: 0.0, draft_q: 0.0, rows_read: 0.0, accept: 0.0, residual: 0.0 }) };
}

/// Time the phases of this thread's passes from now on, or stop. Off by default.
pub fn enable(on: bool) {
    ON.with(|c| c.set(on));
}

/// Whether this thread times its phases.
pub fn enabled() -> bool {
    ON.with(Cell::get)
}

/// Add `sec` seconds to phase `p` of the pass under way.
pub fn add(p: Phase, sec: f64) {
    ACC.with(|c| {
        let mut v = c.get();
        *v.slot(p) += sec;
        c.set(v);
    });
}

/// `f()`, its seconds added to phase `p` when this thread times its phases.
pub fn timed<R>(p: Phase, f: impl FnOnce() -> R) -> R {
    if !enabled() {
        return f();
    }
    let t = Instant::now();
    let r = f();
    add(p, t.elapsed().as_secs_f64());
    r
}

/// Count a test of a sampled pass ([`super::card::RowCounts`]); counted whether or not the phases are timed.
pub fn count_rows(f: impl FnOnce(&mut super::card::RowCounts)) {
    ROWS.with(|c| {
        let mut v = c.get();
        f(&mut v);
        c.set(v);
    });
}

/// The tests counted since the last call, the counts set back to zero.
pub fn take_rows() -> super::card::RowCounts {
    ROWS.with(|c| c.replace(super::card::RowCounts::default()))
}

/// The phases accumulated since the last call, the accumulator set back to zero.
pub fn take() -> Phases {
    ACC.with(|c| c.replace(Phases::default()))
}

/// The line the server prints for one answer when the phases are timed: the passes, then the milliseconds of each phase
/// summed over them, and the rest of the decode (the target's forward, its commit, the loop).
pub fn line(ph: &[Phases], decode_s: f64) -> String {
    let t = ph.iter().fold(Phases::default(), |a, p| a.plus(p));
    let ms = |s: f64| s * 1e3;
    format!(
        "sampled phases: {} passes, ms draft forward {:.2}, draft q {:.2}, rows read {:.2}, accept {:.2}, residual {:.2}, rest {:.2}",
        ph.len(),
        ms(t.draft_forward),
        ms(t.draft_q),
        ms(t.rows_read),
        ms(t.accept),
        ms(t.residual),
        ms(decode_s - t.sum())
    )
}
