//! The silent spill to system memory: what to do when the card's memory is
//! short.
//!
//! On Linux an allocation the card cannot hold fails, and the server says so.
//! On Windows, since driver 536.40, the driver may place it in shared system
//! memory instead and the run goes on over PCIe, many times slower, with no
//! error (the "CUDA - Sysmem Fallback Policy" of the NVIDIA Control Panel,
//! docs/archive/windows-port-2026-12-12.md §3). The server therefore reads
//! the free memory itself, through `cuMemGetInfo`, before and after it loads
//! a model, and these functions decide from that reading. They are pure and
//! tested here; the reading is the caller's, and on Windows it is UNVERIFIED
//! whether `cuMemGetInfo` counts dedicated memory only (docs/windows.md, the
//! checklist).

/// Whether this system's driver spills silently. Off Windows the check is
/// compiled out of the caller's path, so nothing changes there.
pub const SILENT_SYSMEM_FALLBACK: bool = cfg!(windows);

/// The variable that sets [`Policy`], read on Windows only.
pub const ENV: &str = "LLVQ_SYSMEM_CHECK";

/// The control panel setting that turns the spill into an allocation error.
pub const SETTING: &str = "NVIDIA Control Panel > Manage 3D settings > Program Settings > llvq.exe > \
     CUDA - Sysmem Fallback Policy > Prefer No Sysmem Fallback";

/// What a reading that shows a spill does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// The default: a model whose weights do not fit is refused before load.
    Refuse,
    /// Say it and load anyway, for a user who set [`SETTING`] and wants the
    /// driver's own error, or who accepts the slow run.
    Warn,
    /// Read nothing.
    Off,
}

/// The policy from the value of [`ENV`]: unset is [`Policy::Refuse`], any
/// other value than the three names is refused by name.
pub fn policy_from(v: Option<&str>) -> Result<Policy, String> {
    match v.map(str::trim) {
        None | Some("refuse") => Ok(Policy::Refuse),
        Some("warn") => Ok(Policy::Warn),
        Some("off") => Ok(Policy::Off),
        Some(o) => Err(format!("{ENV}={o:?}: refuse (default), warn or off")),
    }
}

/// The card's memory as `cuMemGetInfo` reports it, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    pub free: u64,
    pub total: u64,
}

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Room kept free for what grows beside the model under WDDM, the desktop
/// compositor and other programs' windows: 5 % of the card, at least 256 MiB
/// (*estimated*, no measurement on Windows yet).
pub fn margin(total: u64) -> u64 {
    (total / 20).max(256 * MIB)
}

/// What a served model still allocates after its weights: the KV cache and
/// the activations of a long prompt. 1.5 GiB (*estimated*: Qwen3-4B's f16 KV
/// cache at 8,192 positions is 1.21 GB, *computed* as 2 x 36 layers x 8 heads
/// x 128 x 2 bytes x 8,192). A warning threshold, never a refusal.
pub const HEADROOM_AFTER_LOAD: u64 = 3 * GIB / 2;

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// Before load: do `bytes` of weights fit in the free memory? `Err` refuses
/// the load; `Ok(Some)` is a line to print; `Ok(None)` says nothing.
///
/// Weights larger than the free memory spill for certain: refused under
/// [`Policy::Refuse`], said under [`Policy::Warn`]. Weights that fit but leave
/// less than [`margin`] are said under both.
pub fn before_load(r: Reading, bytes: u64, policy: Policy, what: &str) -> Result<Option<String>, String> {
    if policy == Policy::Off {
        return Ok(None);
    }
    if bytes > r.free {
        let msg = format!(
            "{what}: {:.2} GB of weights and {:.2} GB free of {:.2} GB on the card: the driver would put the rest in \
             system memory and the model would run many times slower. Close what holds the card, or pick a smaller \
             model; with \"{SETTING}\" set, {ENV}=warn lets the driver refuse instead",
            gb(bytes),
            gb(r.free),
            gb(r.total)
        );
        return match policy {
            Policy::Refuse => Err(msg),
            _ => Ok(Some(msg)),
        };
    }
    if bytes + margin(r.total) > r.free {
        return Ok(Some(format!(
            "{what}: {:.2} GB of weights leave {:.2} GB free of {:.2} GB on the card: a long prompt may spill to \
             system memory; \"{SETTING}\" turns that into an error",
            gb(bytes),
            gb(r.free - bytes),
            gb(r.total)
        )));
    }
    Ok(None)
}

/// After load: is there room for what serving still allocates? Never refuses:
/// the need depends on the prompts to come. A line to print, or nothing.
pub fn after_load(r: Reading, headroom: u64, policy: Policy, what: &str) -> Option<String> {
    if policy == Policy::Off || r.free >= headroom + margin(r.total) {
        return None;
    }
    Some(format!(
        "{what}: {:.2} GB free of {:.2} GB on the card after load, under the {:.2} GB a long prompt needs: it may \
         spill to system memory and slow down many times; \"{SETTING}\" turns that into an error",
        gb(r.free),
        gb(r.total),
        gb(headroom + margin(r.total))
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARD: u64 = 16 * GIB;

    #[test]
    fn the_policy_is_read_by_name() {
        assert_eq!(policy_from(None), Ok(Policy::Refuse));
        assert_eq!(policy_from(Some("refuse")), Ok(Policy::Refuse));
        assert_eq!(policy_from(Some(" warn ")), Ok(Policy::Warn));
        assert_eq!(policy_from(Some("off")), Ok(Policy::Off));
        assert!(policy_from(Some("0")).unwrap_err().contains(ENV));
        assert!(policy_from(Some("")).is_err());
    }

    #[test]
    fn the_margin_is_five_percent_with_a_floor() {
        assert_eq!(margin(CARD), CARD / 20);
        assert_eq!(margin(2 * GIB), 256 * MIB);
    }

    #[test]
    fn weights_that_do_not_fit_are_refused_or_said() {
        let r = Reading { free: 5 * GIB, total: CARD };
        let e = before_load(r, 5 * GIB + 1, Policy::Refuse, "m").unwrap_err();
        assert!(e.contains("Prefer No Sysmem Fallback") && e.contains(ENV), "{e}");
        assert!(before_load(r, 5 * GIB + 1, Policy::Warn, "m").unwrap().is_some());
        assert_eq!(before_load(r, 50 * GIB, Policy::Off, "m"), Ok(None));
        // Exactly the free memory spills nothing but leaves no margin: said, not refused.
        assert!(before_load(r, 5 * GIB, Policy::Refuse, "m").unwrap().is_some());
    }

    #[test]
    fn weights_with_room_say_nothing_and_the_margin_is_the_edge() {
        let r = Reading { free: 10 * GIB, total: CARD };
        let edge = r.free - margin(CARD);
        assert_eq!(before_load(r, edge, Policy::Refuse, "m"), Ok(None));
        assert!(before_load(r, edge + 1, Policy::Refuse, "m").unwrap().is_some());
    }

    #[test]
    fn after_load_warns_below_the_headroom_and_never_refuses() {
        let need = HEADROOM_AFTER_LOAD + margin(CARD);
        assert_eq!(after_load(Reading { free: need, total: CARD }, HEADROOM_AFTER_LOAD, Policy::Refuse, "m"), None);
        let w = after_load(Reading { free: need - 1, total: CARD }, HEADROOM_AFTER_LOAD, Policy::Refuse, "m");
        assert!(w.is_some_and(|w| w.contains("after load")));
        assert_eq!(after_load(Reading { free: 0, total: CARD }, HEADROOM_AFTER_LOAD, Policy::Off, "m"), None);
    }

    #[test]
    fn the_headroom_covers_the_4b_kv_cache_at_8k() {
        let kv = 2 * 36 * 8 * 128 * 2 * 8192u64;
        assert_eq!(kv, 1_207_959_552);
        assert!(HEADROOM_AFTER_LOAD > kv);
    }

    #[test]
    fn only_windows_spills_silently() {
        assert_eq!(SILENT_SYSMEM_FALLBACK, cfg!(windows));
    }
}
