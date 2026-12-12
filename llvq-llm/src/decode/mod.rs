//! The decode engine every model shares: what it asks of a model, where drafts come from, how many a pass verifies,
//! and the token gate that keeps the emitted tokens the target's own greedy picks.
//!
//! - [`copy`]: drafts copied from the context (prompt lookup), with the gate that lets them through.
//! - [`auto`]: the rules that choose the drafts of a pass, and the loops that run them.
//! - [`pick`]: the host argmax.

pub mod auto;
pub mod copy;
pub mod pick;

pub use pick::{first_max, host_picks, host_picks_margins};
