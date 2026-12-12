//! The kernel census of the CUDA paths: a count of launches, and, inside a [`scope`] opened with `on`, the time of
//! every kernel on its own (the stream drained before and after each launch, so a step under it is not a step's
//! time). A module of its own so the kernel runtime (`fused_cuda`) charges its launches without reading the model
//! module (audit S9, `docs/archive/audit-code-2026-12-12.md`).
//!
//! The switch is no longer a process-wide flag (audit S8): a model opens a scope from its own configuration
//! (`inkling::Levers::kernel_profile`) around each of its forward calls, and a bench opens one around the calls it
//! times (the drafters of `inkling::spec_cuda`). The scope and the times it charges belong to the calling thread,
//! where candle runs a custom op's launch, so two models, or two threads, never share them. The launch count stays a
//! process counter, as it was.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

static KERNEL_LAUNCHES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static TIMES: RefCell<BTreeMap<&'static str, (u64, f64)>> = const { RefCell::new(BTreeMap::new()) };
}

/// One more launch of a kernel of the CUDA paths (glue, attention, experts, head): what a decode step is bound by
/// on a fast card.
pub fn count_launch() {
    KERNEL_LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

/// The launches counted since the last call.
pub fn take_kernel_launches() -> u64 {
    KERNEL_LAUNCHES.swap(0, Ordering::Relaxed)
}

/// The census on or off on this thread until the scope drops; the state before it comes back then.
#[must_use = "the census is on only while the scope lives"]
pub struct Scope {
    before: bool,
}

/// Open a scope: the census `on` (or off) on this thread until it drops.
pub fn scope(on: bool) -> Scope {
    Scope { before: ON.with(|c| c.replace(on)) }
}

impl Drop for Scope {
    fn drop(&mut self) {
        ON.with(|c| c.set(self.before));
    }
}

/// Whether the census is on on this thread.
pub fn on() -> bool {
    ON.with(Cell::get)
}

/// Drain the stream (`sync`) and start the clock, inside a scope opened with `on`.
pub fn probe_begin(sync: impl FnOnce() -> bool) -> Option<std::time::Instant> {
    if !on() {
        return None;
    }
    sync();
    Some(std::time::Instant::now())
}

/// Drain the stream and charge the time since [`probe_begin`] to `name`.
pub fn probe_end(probe: Option<std::time::Instant>, name: &'static str, sync: impl FnOnce() -> bool) {
    let Some(t) = probe else { return };
    sync();
    charge(name, t.elapsed().as_secs_f64());
}

/// Charge `secs` to `name` inside a scope opened with `on`, with no drain: a host-side span a caller timed itself
/// (the time to queue a section's work).
pub fn probe_charge(name: &'static str, secs: f64) {
    if on() {
        charge(name, secs);
    }
}

fn charge(name: &'static str, secs: f64) {
    TIMES.with(|m| {
        let mut m = m.borrow_mut();
        let e = m.entry(name).or_insert((0, 0.0));
        e.0 += 1;
        e.1 += secs;
    });
}

/// The launches and seconds charged to each kernel on this thread since the last call.
pub fn take_kernel_times() -> Vec<(&'static str, u64, f64)> {
    TIMES.with(|m| std::mem::take(&mut *m.borrow_mut()).into_iter().map(|(k, (n, s))| (k, n, s)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A probe charges only inside a scope opened with `on`; a nested scope restores the outer state when it drops;
    /// another thread sees neither the switch nor the times.
    #[test]
    fn a_scope_is_the_switch_and_belongs_to_its_thread() {
        take_kernel_times();
        assert!(probe_begin(|| true).is_none());
        probe_charge("off", 1.0);
        {
            let _outer = scope(true);
            probe_end(probe_begin(|| true), "on", || true);
            {
                let _inner = scope(false);
                probe_charge("inner off", 1.0);
            }
            probe_charge("on again", 2.0);
            std::thread::spawn(|| {
                assert!(!on());
                probe_charge("other thread", 1.0);
                assert_eq!(take_kernel_times().len(), 0);
            })
            .join()
            .expect("the other thread");
        }
        assert!(!on());
        let names: Vec<&str> = take_kernel_times().into_iter().map(|(n, c, _)| {
            assert_eq!(c, 1);
            n
        }).collect();
        assert_eq!(names, ["on", "on again"]);
    }
}
